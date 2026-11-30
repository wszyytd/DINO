"""Rebuild clean streams from saved pixels, verify identities and gate evidence offline."""

from collections import Counter
import math

import numpy as np
from PIL import Image
from .core import checked_path
from .local_pairs import sha256
from .multiscene_capture import atomic_json, read_json
from .search_episodes import instance_labels, json_rows
from .v2_pilot_capture import admit
from .v2_queries import check_query
from .v2_render_checks import visibility


def audit(root, log):
    config = read_json(root / "configuration.json")
    spec, base, pilot = config["v2"], config["base"], config["pilot"]
    seen = {}

    def asset(item, directory=root):
        p = checked_path(directory, item["path"])
        if p not in seen:
            seen[p] = sha256(p)
        if seen[p] != item["sha256"]:
            raise ValueError(f"hash mismatch: {p}")
        with Image.open(p) as im:
            return np.asarray(im).copy()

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
            or qa["status"] != row["expected"]
            or not np.array_equal(keep, pixels["confirmed"] > 0)
        ):
            raise ValueError("cannot reproduce banner gate")
        if row["expected"] == "rejected":
            x, y, X, Y = row["audit"]["occluder_patch_xyxy"]
            if keep[y:Y, x:X].mean() > spec["regression"]["max_occluder_patch_acceptance"]:
                raise ValueError("occluder patch leaked")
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
        if sc["objects"]["main"]["weather"] == sc["objects"]["cross_ref"]["weather"]:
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
            asset(dict(path=row["image_path"], sha256=row["rgb_sha256"]))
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
            for uid, o in row["objects"].items():
                raw = asset(o["raw_mask"]) > 0
                if not np.array_equal(raw, raw_masks[uid]):
                    raise ValueError("raw mask/calibration mismatch")
                inp = {k: asset(v) for k, v in o["comparison"].items()}
                keep, qa = visibility(
                    median,
                    inp["empty"],
                    inp["restored"],
                    inp["empty_repeat"],
                    raw,
                    spec["visibility"],
                )
                saved = asset(o["mask"]) > 0
                if o["visibility"]["status"] == "inconclusive":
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
    atomic_json(root / "splits.json", splits)
    atomic_json(
        root / "dataset_manifest.json",
        dict(
            schema=spec["schema"],
            mode="pilot",
            scenes=datasets,
            assessment=spec["assessment"],
            human_review="pending",
        ),
    )
    atomic_json(root / "validation.json", result)
    return result
