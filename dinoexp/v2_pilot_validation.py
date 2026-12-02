"""Rebuild clean streams from saved pixels, verify identities and gate evidence offline."""

from collections import Counter
from itertools import combinations
import math
import shutil

import numpy as np
from PIL import Image
from .core import checked_path
from .local_pairs import sha256
from .multiscene_capture import atomic_json, read_json
from .search_episodes import instance_labels, json_rows
from .v2_pilot_capture import admit
from .v2_matched_controls import PROTOCOL, replay_controls
from .v2_daylight_city import GATE_WIDTHS, audit_gate
from .v2_queries import check_query
from .v2_render_checks import can_reuse_restored, visibility
from .v2_exposure import measure, settings_to_try, stable, verify_settings
from .multicar_capture import placement
from .multicar_descent_orbit import quality


def audit_mine(sites, base, pilot):
    trials = sites.get("placement_trials", [])
    if len(trials) != 2:
        raise ValueError("missing six-car ground trials")
    for key, trial in zip(("main", "reference"), trials, strict=True):
        site = sites[key]
        if (
            len(site["footprints"]) != 6
            or len(trial["objects"]) != 6
            or site["index"] != trial["index"]
        ):
            raise ValueError("mine site and physical trial differ")
        heights = []
        for foot in site["footprints"]:
            samples = foot["samples"]
            if len(samples) != 5 or not np.isfinite([s[:3] for s in samples]).all():
                raise ValueError("incomplete mine ground samples")
            for a, b in combinations(samples, 2):
                slope = math.degrees(math.atan2(abs(a[2] - b[2]), math.dist(a[:2], b[:2])))
                if slope > pilot["max_footprint_slope_deg"]:
                    raise ValueError("excessive mine ground slope")
            heights.extend(s[2] for s in samples)
        if max(heights) - min(heights) > pilot["max_site_relief_m"]:
            raise ValueError("excessive mine ground relief")
        clearance = placement(trial["objects"], base)
        if (
            not math.isclose(clearance, trial["clearance_m"])
            or trial["min_image_margin"] < base["path"]["frame_margin"]
        ):
            raise ValueError("six-car clearance or camera margin mismatch")
    separation = math.dist(sites["main"]["anchor"][:2], sites["reference"]["anchor"][:2])
    if not math.isclose(separation, sites["separation_m"]) or separation < 65:
        raise ValueError("mine separation mismatch")


def audit_exposures(root, config, asset, *, banner_only=False):
    spec, base, pilot = config["v2"], config["base"]["capture"], config["pilot"]
    mine = pilot["scenes"][1]

    def light(key):
        return base["weather"] | spec["weather"][key]

    daylight = base.get("fixed_daylight", False)
    if daylight:
        expected = {key: ("Town10HD_Opt", [{}]) for key in GATE_WIDTHS}
        expected.update({s["id"]: (s["map"], [{}]) for s in pilot["scenes"]})
    else:
        expected = {"banner": (pilot["scenes"][0]["map"], [base["weather"]])}
        expected.update(
            {f"paint_{bp}": (mine["map"], [light(mine["weather"])]) for bp in pilot["fleet"]}
        )
        for scene in pilot["scenes"]:
            main = light(scene["weather"])
            expected[scene["id"]] = (
                scene["map"],
                [main, main | spec["weather"][scene["ref_weather"]]],
            )
    verified = {}
    allowed = list(settings_to_try(pilot["camera_attributes"], pilot["metering"]))
    if banner_only:
        expected = {"banner": expected["banner"]}
    for directory, (map_name, weathers) in expected.items():
        locks = read_json(root / directory / "sensor.json")["locks"]
        if [lock["weather"] for lock in locks] != weathers:
            raise ValueError(f"{directory}: missing or incorrect weather lock")
        for lock in locks:
            key = (map_name, tuple(sorted(lock["weather"].items())))
            if daylight:
                readback = read_json(root / directory / "weather.json")
                if readback["lighting"] != "fixed_daylight" or readback["requested"] is not None:
                    raise ValueError("invalid fixed daylight metadata")
                width = GATE_WIDTHS.get(directory, 1536 if directory == "v2_09" else 1024)
                if (
                    int(lock["actual"]["image_size_x"]) != width
                    or int(lock["actual"]["image_size_y"]) != width * 3 // 4
                ):
                    raise ValueError("unexpected camera resolution")
                key += (width,)
            settings = lock["settings"]
            if settings not in allowed:
                raise ValueError("unapproved exposure settings")
            if lock["map"].rsplit("/", 1)[-1] != map_name:
                raise ValueError("incorrect exposure map")
            verify_settings(lock["actual"], settings)
            filename = checked_path(root, lock["proof"])
            if key in verified:
                if verified[key] != (settings, filename):
                    raise ValueError("a map/weather group changed exposure")
                continue
            proof = read_json(filename)
            passed = [trial for trial in proof["trials"] if trial["passed"]]
            if (
                not proof["passed"]
                or len(passed) != 1
                or proof["weather"] != lock["weather"]
                or proof["map"] != lock["map"]
                or passed[0]["settings"] != settings
                or proof["policy"] != pilot["metering"]
            ):
                raise ValueError("exposure lock lacks a matching measurement")
            verify_settings(passed[0]["actual"], settings)
            samples, frames = [], []
            for row in passed[0]["samples"]:
                stats = measure(
                    asset(row["rgb"], filename.parent), asset(row["instance"], filename.parent)
                )
                if stats != row["stats"]:
                    raise ValueError("exposure statistics differ from saved pixels")
                samples.append(stats)
                frames.append(row["frame"])
            if frames != sorted(set(frames)) or not stable(samples, pilot["metering"]):
                raise ValueError("unstable or incorrectly exposed reference")
            verified[key] = (settings, filename)
    return len(verified)


def asset_reader(root, seen):
    def asset(item, directory=root):
        p = checked_path(directory, item["path"])
        if p not in seen:
            seen[p] = sha256(p)
        if seen[p] != item["sha256"]:
            raise ValueError(f"hash mismatch: {p}")
        with Image.open(p) as im:
            return np.asarray(im).copy()

    return asset


def audit_banner(root, spec, asset, archived_frames=None):
    proofs = read_json(root / "banner.json")
    expected = [
        (f, "scene_07:" + c, g)
        for group, g in (("positive", "rejected"), ("negative", "passed"))
        for f, c in spec["regression"][group]
    ]
    if (
        not proofs["complete"]
        or not proofs["passed"]
        or [(r["frame"], r["uid"], r["expected"]) for r in proofs["cases"]] != expected
    ):
        raise ValueError("incomplete historical regression")
    for row in proofs["cases"]:
        pixels = {k: asset(v, root / "banner") for k, v in row["assets"].items()}
        raw = pixels["raw_mask"] > 0
        if archived_frames is not None:
            frame = archived_frames[row["frame"]]
            with Image.open(frame["objects"][row["uid"]]["mask"]["absolute"]) as im:
                historical = np.asarray(im.convert("L")) > 0
            iou = (raw & historical).sum() / max(1, (raw | historical).sum())
            if frame["rgb_sha256"] != row["source_rgb_sha256"] or not math.isclose(
                iou, row["archived_mask_iou"]
            ):
                raise ValueError("banner does not match the archived vehicle and view")
        keep, qa = visibility(
            pixels["full"],
            pixels["empty"],
            pixels["restored"],
            pixels["empty_repeat"],
            pixels["raw_mask"] > 0,
            spec["visibility"],
        )
        if (
            not row["passed"]
            or not 0.99 <= row["restored_mask_iou"] <= 1
            or not 0.97 <= row["archived_mask_iou"] <= 1
            or qa["status"] != row["expected"]
            or not np.array_equal(keep, pixels["confirmed"] > 0)
        ):
            raise ValueError("cannot reproduce banner gate")
        if row["expected"] == "rejected":
            key = row["frame"] + "/" + row["uid"].split(":")[-1]
            patch = spec["regression"]["occluder_patches_xyxy"][key]
            x, y, X, Y = patch
            area = raw[y:Y, x:X]
            if (
                patch != row["audit"]["occluder_patch_xyxy"]
                or area.size == 0
                or area.mean() < 0.95
                or keep[y:Y, x:X].mean() > spec["regression"]["max_occluder_patch_acceptance"]
            ):
                raise ValueError("occluder patch leaked")


def reuse_banner(source, root, archived_frames):
    source_config = read_json(source / "configuration.json")
    config = read_json(root / "configuration.json")
    if any(source_config[k] != config[k] for k in ("v2", "pilot", "base")):
        raise ValueError("source capture protocol or exposure configuration differs")
    if read_json(source / "run.json").get("gates", {}).get("banner", {}).get("passed") is not True:
        raise ValueError("source did not record a passed banner gate")
    if read_json(source / "archive_audit.json") != read_json(root / "archive_audit.json"):
        raise ValueError("source and current archive inputs differ")
    stage = root / "banner_reuse_validation"
    stage.mkdir()
    shutil.copytree(source / "banner", stage / "banner")
    shutil.copy2(source / "banner.json", stage / "banner.json")
    shutil.copy2(source / "configuration.json", stage / "banner_source_configuration.json")
    seen = {}
    asset = asset_reader(stage, seen)
    audit_exposures(stage, config, asset, banner_only=True)
    audit_banner(stage, config["v2"], asset, archived_frames)
    for p in stage.iterdir():
        p.rename(root / p.name)
    stage.rmdir()
    return dict(
        source=str(source),
        files_verified=len(seen),
        banner_sha256=sha256(root / "banner.json"),
        configuration_sha256=sha256(root / "banner_source_configuration.json"),
    )


def audit_paint(root, spec, pilot, asset):
    paint = read_json(root / "paint.json")
    from run_multicar_v2_pilot import choose_paint, color_score

    if choose_paint(paint["blueprints"], pilot["fleet"]) != paint["chosen"] or not paint["passed"]:
        raise ValueError("paint result mismatch")
    for key, row in paint["blueprints"].items():
        for i, angle in enumerate(spec["resource_probe"]["angles"]):
            data = {}
            for col in ("white", "white_repeat", "green", "blue"):
                a = row["assets"][f"{col}_{angle}"]
                directory = root / ("paint_" + key)
                data[col] = (asset(a["rgb"], directory), asset(a["mask"], directory) > 0)
            if color_score(data, spec["resource_probe"]) != row["measurements"][i]:
                raise ValueError("paint measurement mismatch")
    return paint


def audit(root, log):
    config = read_json(root / "configuration.json")
    spec, base, pilot = config["v2"], config["base"], config["pilot"]
    seen = {}

    asset = asset_reader(root, seen)
    weather_groups = audit_exposures(root, config, asset) if "metering" in pilot else None
    daylight = base["capture"].get("fixed_daylight", False)
    if daylight:
        for gate in GATE_WIDTHS:
            audit_gate(root, gate, spec, asset)
    else:
        audit_banner(root, spec, asset)
    paint = audit_paint(root, spec, pilot, asset)
    if sorted(s["id"] for s in log["scenes"]) != ["v2_01", "v2_09"]:
        raise ValueError("need exactly two pilots")
    splits = {}
    datasets = []
    for s in pilot["scenes"]:
        sid = s["id"]
        d = root / sid
        sc = read_json(d / "scene.json")
        main = sc["objects"]["main"]["objects"]
        ref = sc["objects"]["cross_ref"]["objects"]
        sites = read_json(root / (sid + "_survey.json"))
        if s["map"] == "Mine_01" and "metering" in pilot:
            audit_mine(sites, base, pilot)
        if (
            not sites["passed"]
            or math.dist(sites["main"]["anchor"][:2], sites["reference"]["anchor"][:2]) < 65
        ):
            raise ValueError("reference background too close")

        def signature(pair):
            model, col = pair
            rgb = pilot[paint["chosen"] if col == "accent" else col]
            return pilot["fleet"][model], ",".join(map(str, rgb))

        roster = Counter(
            (o["actual_blueprint"], o["attributes"]["color"].replace(" ", ""))
            for o in main.values()
        )
        # Use the requested color recorded by CARLA (some builds encode an alpha channel).
        roster = Counter((bp, ",".join(col.split(",")[:3])) for bp, col in roster.elements())
        if roster != Counter(map(signature, s["cars"])) or main.keys() != ref.keys():
            raise ValueError("unapproved roster")
        for uid in main:
            if (
                main[uid]["actor_id"] != ref[uid]["actor_id"]
                or main[uid]["actual_blueprint"] != ref[uid]["actual_blueprint"]
                or main[uid]["color"] != ref[uid]["color"]
                or not any(
                    math.dist(ref[uid]["pose"][:2], p[:2]) <= 1 for p in sites["reference"]["poses"]
                )
            ):
                raise ValueError(f"{uid}: same actor was not relocated")
        for j, pair in enumerate(s["donors"]):
            donor = sc["objects"]["donor" + str(j)]["objects"]
            obj = next(iter(donor.values()))
            if signature(pair) != (obj["actual_blueprint"], obj["color"]) or obj["actor_id"] in {
                o["actor_id"] for o in main.values()
            }:
                raise ValueError("absent donor identity or paint mismatch")
        if daylight and sc.get("lighting") != "fixed_daylight":
            raise ValueError("missing fixed daylight scene label")
        if (
            not daylight
            and sc["objects"]["main"]["weather"] == sc["objects"]["cross_ref"]["weather"]
        ):
            raise ValueError("unchanged reference lighting")
        rows = json_rows(d / "frames.jsonl")
        by_id = {r["state_id"]: r for r in rows}
        questions = read_json(d / "queries.json")
        if len(rows) != len(by_id) or len(questions) != len({q["query_id"] for q in questions}):
            raise ValueError("duplicate observation or query")
        counts = admit(rows, questions, list(main), spec, base, pilot, s)
        if counts["errors"]:
            raise ValueError(str(counts["errors"]))
        streams = {u: [] for u in main}
        for row in rows:
            original = asset(dict(path=row["image_path"], sha256=row["rgb_sha256"]))
            protocol = row.get("visibility_protocol")
            if protocol not in ((PROTOCOL,) if daylight else (None, "adjacent_restore_v1")):
                raise ValueError("unknown station visibility protocol")
            median = asset(row["median"])
            masks = asset(row["raw_instance"])
            first = next(iter(row["objects"])).split(":")[-1]
            phase = {"absent_ref": first, "cross_ref": "cross_ref"}.get(row["stage"], "main")
            group = sc["objects"][phase]
            mapping = group["mapping"]
            raw_masks = instance_labels(masks, mapping, [])[0]
            if row["objects"].keys() != raw_masks.keys():
                raise ValueError("instance set mismatch")
            ignore = asset(row["ignore_mask"]) > 0
            before, before_asset = median, row["median"]
            ordered = row["objects"].items()
            if protocol and not daylight:
                ordered = sorted(ordered, key=lambda pair: pair[1]["control_frames"][0][0])
            for uid, o in ordered:
                raw = asset(o["raw_mask"]) > 0
                if not np.array_equal(raw, raw_masks[uid]):
                    raise ValueError("raw mask/calibration mismatch")
                if daylight:
                    camera_width = 1536 if sid == "v2_09" else 1024
                    if raw.shape != (camera_width * 3 // 4, camera_width):
                        raise ValueError("invalid daylight scene resolution")
                    keep, qa = replay_controls(
                        o["attempts"],
                        asset,
                        original,
                        raw,
                        spec["visibility"],
                        group["objects"][uid]["pose"],
                        row["camera_pose"],
                        uid,
                        source_frame=row["burst_frames"][-1],
                    )
                    if qa != o["visibility"] or o["retry_count"] != len(o["attempts"]) - 1:
                        raise ValueError("matched control verdict differs")
                    tier = {
                        "low_probe": "probe",
                        "high_probe": "descent",
                        "cross_ref": "probe",
                        "absent_ref": "probe",
                    }.get(row["stage"], row["stage"])
                    raw_quality = quality(
                        raw,
                        group["objects"][uid]["vertices"],
                        row["camera_pose"],
                        dict(base["capture"], width=raw.shape[1], height=raw.shape[0]),
                        base["quality"],
                        tier,
                    )
                    if raw_quality["eligible"] != o["raw_quality"]["eligible"]:
                        raise ValueError("raw image quality differs")
                    eligible = bool(
                        raw_quality["eligible"]
                        and qa["status"] == "passed"
                        and keep.sum() >= base["quality"]["min_pixels"][tier]
                    )
                    if (
                        eligible != o["quality"]["eligible"]
                        or int(keep.sum()) != o["quality"]["confirmed_pixels"]
                    ):
                        raise ValueError("daylight quality or confirmed area differs")
                else:
                    if o.get("occupied_control") != (before_asset if protocol else None):
                        raise ValueError(
                            "occupied control does not match the preceding verified restore"
                        )
                    inp = {k: asset(v) for k, v in o["comparison"].items()}
                    keep, qa = visibility(
                        before,
                        inp["empty"],
                        inp["restored"],
                        inp["empty_repeat"],
                        raw,
                        spec["visibility"],
                        source=original if protocol else None,
                    )
                    if protocol and can_reuse_restored(o["visibility"]):
                        before, before_asset = inp["restored"], o["comparison"]["restored"]
                    else:
                        before, before_asset = median, row["median"]
                saved = asset(o["mask"]) > 0
                if (
                    o["visibility"].get("reason")
                    == "removal or restore did not reproduce the mask and pose"
                ):
                    if o["visibility"]["status"] != "inconclusive":
                        raise ValueError("failed restore certified as visible")
                    keep = np.zeros_like(raw)
                elif qa["status"] != o["visibility"]["status"]:
                    raise ValueError("visibility status mismatch")
                if not np.array_equal(keep, saved) or np.any(raw & ~keep & ~ignore):
                    raise ValueError("unsupported foreground or incomplete ignore mask")
                if o["quality"]["eligible"]:
                    if not keep.any() or qa["status"] != "passed":
                        raise ValueError("uncertified clean observation")
                    if row["stage"] in spec["assessment"]["writes"]:
                        streams[uid].append(row["state_id"])
        for q in questions:
            check_query(q, list(main))
            row = by_id[q["frame"]]
            uid = q["reference_instance_uid"]
            if (
                row["stage"] in spec["assessment"]["writes"]
                or not row["objects"][uid]["quality"]["eligible"]
                or (row["stage"] == "high_probe" and row["objects"][uid]["elevation"] < 55)
                or q["mask_sha256"] != row["objects"][uid]["mask"]["sha256"]
                or q["rgb_sha256"] != row["rgb_sha256"]
            ):
                raise ValueError("invalid reference asset")
        for preview in sc["sheets"]:
            with Image.open(checked_path(root, preview)) as im:
                im.verify()
        atomic_json(d / "streams.json", streams)
        splits[sid] = s["split"]
        datasets.append(
            dict(
                scene=sid,
                split=s["split"],
                frames=f"{sid}/frames.jsonl",
                queries=f"{sid}/queries.json",
                streams=f"{sid}/streams.json",
            )
        )
    result = dict(complete=True, files_verified=len(seen), scenes=2, human_review="pending")
    if weather_groups is not None:
        result["verified_exposures"] = weather_groups
    atomic_json(root / "splits.json", splits)
    atomic_json(
        root / "dataset_manifest.json",
        dict(
            schema=spec["schema"],
            mode="pilot",
            scenes=datasets,
            assessment=spec["assessment"],
            human_review="pending",
            **({"lighting": "fixed_daylight", "visibility_protocol": PROTOCOL} if daylight else {}),
        ),
    )
    atomic_json(root / "validation.json", result)
    return result
