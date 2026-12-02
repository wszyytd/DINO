"""Two approved CARLA pilot layouts. Only measured foreground can enter a clean stream."""

import math
import random
from collections import Counter
from functools import partial
import numpy as np
from PIL import Image

from capture import as_transform
from .core import camera_pose, pose_matches, pose_values
from .dense_capture import occlusion_probe_pose
from .dense_capture import managed_capture
from .multicar_capture import placement
from .multicar_descent_orbit import quality, relative_azimuth, rotation, projected_points
from .multiscene_capture import atomic_json
from .search_capture import save_png, spawn_scene, vehicle_tags
from .search_episodes import append_row, instance_labels, recognition_quality
from .v2_pilot_sites import clearance_survey, mine_camera_check_path, trajectory
from .v2_probe import calibrated_instances, session, crop
from .v2_queries import check_query
from .v2_render_checks import can_reuse_restored, contact_sheet, visibility
from .v2_matched_controls import PROTOCOL, capture_controls
from .v2_noise_check import noise_path, stationary_sequence


def records(geometry):
    result = {}
    for uid, (actor, tf, center, car) in geometry.items():
        vs = [[v.x, v.y, v.z] for v in actor.bounding_box.get_world_vertices(tf)]
        result[uid] = dict(
            **car,
            instance_uid=uid,
            actor_id=actor.id,
            pose=list(pose_values(tf)),
            center=center.tolist(),
            vertices=vs,
            actual_blueprint=actor.type_id,
            attributes=dict(actor.attributes),
        )
    return result


def relocate(carla, world, geo, reference, cfg):
    poses = reference["poses"]
    items = list(geo.items())
    for i, (_, (actor, *_)) in enumerate(items):
        pose = poses[(i + 1) % len(poses)]
        actor.set_transform(as_transform(carla, pose))
        actor.set_simulate_physics(True)
        actor.apply_control(carla.VehicleControl(brake=1, hand_brake=True))
    for _ in range(cfg["settle_ticks"]):
        previous = {uid: pose_values(data[0].get_transform()) for uid, data in items}
        world.tick(cfg["timeout"])
    out = {}
    for i, (uid, (actor, _, _, car)) in enumerate(items):
        tf = actor.get_transform()
        v = actor.get_velocity()
        if not pose_matches(previous[uid], pose_values(tf)) or math.hypot(v.x, v.y, v.z) > 0.1:
            raise ValueError(f"vehicle did not settle at reference site: {uid}")
        actor.set_simulate_physics(False)
        vs = actor.bounding_box.get_world_vertices(tf)
        out[uid] = (
            actor,
            tf,
            np.mean([[v.x, v.y, v.z] for v in vs], axis=0),
            dict(car, requested_pose=poses[(i + 1) % len(poses)]),
        )
    return out


def annotation(
    carla,
    world,
    photo,
    cfg,
    visibility_cfg,
    quality_cfg,
    directory,
    root,
    pose,
    stem,
    full,
    mask,
    obj,
    actor,
    tf,
    mapping,
    tags,
    uid,
    stage,
    *,
    source=None,
):
    if cfg.get("fixed_daylight"):
        confirmed, audit, attempts = capture_controls(
            carla,
            photo,
            pose,
            uid,
            actor,
            tf,
            mapping,
            source,
            mask,
            visibility_cfg,
            directory,
            root,
        )
        record = observation_record(
            mask, confirmed, audit, obj, pose, uid, stage, cfg, quality_cfg, root, directory, stem
        )
        record["attempts"] = attempts
        record["retry_count"] = len(attempts) - 1
        return record, confirmed, None
    hidden = occlusion_probe_pose(pose_values(tf), pose)
    try:
        actor.set_transform(as_transform(carla, hidden))
        empty, removed, m1 = photo(pose, stem + "_empty")
        repeat, _, m2 = photo(pose, stem + "_empty_repeat")
    finally:
        actor.set_transform(tf)
    restored, raw, m3 = photo(pose, stem + "_restored")
    back = instance_labels(raw, mapping, tags)[0][uid]
    remaining = instance_labels(removed, mapping, tags)[0][uid]
    confirmed, audit = visibility(
        full, empty, restored, repeat, mask, visibility_cfg, source=source
    )
    iou = float((mask & back).sum() / max(1, (mask | back).sum()))
    if mask.any() and (
        iou < 0.99
        or remaining.any()
        or not pose_matches(pose_values(actor.get_transform()), obj["pose"])
    ):
        confirmed = np.zeros_like(mask)
        audit.update(
            status="inconclusive", reason="removal or restore did not reproduce the mask and pose"
        )
    measurements = {
        k: save_png(root, directory / (stem + "_" + k + ".png"), im)
        for k, im in (("empty", empty), ("empty_repeat", repeat), ("restored", restored))
    }
    record = observation_record(
        mask,
        confirmed,
        dict(audit, restore_iou=iou),
        obj,
        pose,
        uid,
        stage,
        cfg,
        quality_cfg,
        root,
        directory,
        stem,
    )
    record.update(comparison=measurements, control_frames=[m["burst_frames"] for m in (m1, m2, m3)])
    return record, confirmed, restored


def observation_record(
    mask, confirmed, audit, obj, pose, uid, stage, cfg, quality_cfg, root, directory, stem
):
    # Supplemental check: an empty fail-closed mask always yields ineligible.
    tier_stage = {
        "low_probe": "probe",
        "high_probe": "descent",
        "cross_ref": "probe",
        "absent_ref": "probe",
    }.get(stage, stage)
    q = quality(mask, obj["vertices"], pose, cfg, quality_cfg, tier_stage)
    raw_quality = dict(q)
    confirmed_pixels = int(confirmed.sum())
    if q["eligible"] and (
        audit["status"] != "passed" or confirmed_pixels < quality_cfg["min_pixels"][tier_stage]
    ):
        q.update(eligible=False, quality_tier="occluded_or_weak", recognition_quality="weak")
    measured = recognition_quality(confirmed)
    for key in ("bbox_xyxy", "visible_pixels"):
        q[key] = measured[key]

    def png(suffix, im):
        return save_png(root, directory / (stem + "_" + suffix + ".png"), im)

    ray = (np.asarray(pose[:3]) - obj["center"]) @ rotation(obj["pose"])
    ray = ray / np.linalg.norm(ray)
    return dict(
        instance_uid=uid,
        pose=obj["pose"],
        center=obj["center"],
        body_direction=ray.tolist(),
        azimuth=relative_azimuth(pose, obj["center"], obj["pose"][4]),
        elevation=math.degrees(math.asin(float(np.clip(ray[2], -1, 1)))),
        raw_mask=png("raw_mask", mask.astype("uint8") * 255),
        mask=png("mask", confirmed.astype("uint8") * 255),
        quality=dict(q, confirmed_pixels=confirmed_pixels),
        raw_quality=raw_quality,
        visibility=audit,
    )


def shuffled_cars(scene, v2):
    cars = list(scene["cars"])
    random.Random(v2["seed"] + len(cars)).shuffle(cars)
    return cars


def fit_pair(carla, world, scene, main, ref, base, v2, pilot):
    """Trial-spawn the same six bodies in each approved permutation; record settled geometry."""
    results = []
    cfg = base["capture"]
    cars = shuffled_cars(scene, v2)
    for offset, site in enumerate((main, ref)):
        owned, audit = [], dict(cleanup_errors=[])
        try:
            with managed_capture(world, owned, audit):
                settings = world.get_settings()
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = cfg["fixed_delta"]
                world.apply_settings(settings)
                poses = [site["poses"][(i + offset) % len(cars)] for i in range(len(cars))]
                trials = [
                    dict(
                        identity=chr(65 + i),
                        blueprint=pilot["fleet"][car[0]],
                        color="238,238,238",
                        requested_pose=p,
                    )
                    for i, (car, p) in enumerate(zip(cars, poses, strict=True))
                ]
                try:
                    geo = spawn_scene(
                        carla,
                        world,
                        owned,
                        dict(cfg, candidates=trials),
                        dict(scene_id="fit", layout={}),
                        site["anchor"],
                        actor_poses=poses,
                    )
                except RuntimeError as e:
                    if "could not spawn" in str(e) or "did not settle" in str(e):
                        raise ValueError(str(e)) from e
                    raise
                objs = records(geo)
                gap = placement(objs, base)
                center = np.mean([o["center"] for o in objs.values()], axis=0)
                path = trajectory(center, site["anchor"][4], len(cars), v2, pilot)
                margin = 1.0
                for row in path:
                    if offset and row["stage"] != "low_probe":
                        continue
                    for obj in objs.values():
                        uv = projected_points(obj["vertices"], row["pose"], cfg) / [
                            cfg["width"],
                            cfg["height"],
                        ]
                        margin = min(margin, float(uv.min()), float(1 - uv.max()))
                if margin < base["path"]["frame_margin"]:
                    raise ValueError(
                        f"settled geometry has insufficient image margin: {margin:.3f}"
                    )
                results.append(
                    dict(
                        index=site["index"], objects=objs, clearance_m=gap, min_image_margin=margin
                    )
                )
        finally:
            if audit["cleanup_errors"]:
                raise RuntimeError(str(audit["cleanup_errors"]))
    return results


def scene_run(
    carla,
    world,
    scene,
    survey,
    base,
    v2,
    pilot,
    accent,
    root,
    *,
    camera_check=False,
    noise_check=None,
):
    sid = scene["id"]
    if noise_check is not None and not camera_check:
        raise ValueError("noise comparisons require the bounded mine camera check")
    if camera_check and (sid != "v2_09" or len(scene["cars"]) != 6):
        raise ValueError("the camera check requires the approved six-car mine layout")
    directory = root / (f"native_{base['capture']['width']}" if camera_check else sid)
    directory.mkdir()
    palette = {k: pilot[k] for k in ("white", "green", "blue")}
    palette["accent"] = palette[accent]
    cars = shuffled_cars(scene, v2)

    def register(pair, label, pose):
        model, color = pair
        return dict(
            identity=label,
            blueprint=pilot["fleet"][model],
            color=",".join(map(str, palette[color])),
            requested_pose=pose,
        )

    candidates = [
        register(pair, chr(65 + i), pose)
        for i, (pair, pose) in enumerate(zip(cars, survey["main"]["poses"], strict=True))
    ]
    cfg = dict(base["capture"], candidates=candidates, weather=dict(base["capture"]["weather"]))
    if not cfg.get("fixed_daylight"):
        cfg["weather"].update(v2["weather"][scene["weather"]])
    case = dict(scene_id=sid, layout={})
    rows, questions = [], []
    registry = [sid + ":" + c["identity"] for c in candidates]
    scene_info = dict(
        scene_id=sid,
        split=scene["split"],
        map=scene["map"],
        survey=survey,
        accents=accent,
        status="capturing",
        objects={},
        quality_rule=v2["visibility"],
    )
    if cfg.get("fixed_daylight"):
        scene_info["lighting"] = "fixed_daylight"
    atomic_json(directory / "scene.json", scene_info)
    with session(carla, world, cfg, directory) as (owned, sensors, photo):

        def spawn(cars, site):
            return spawn_scene(
                carla,
                world,
                owned,
                dict(cfg, candidates=cars),
                case,
                site["anchor"],
                actor_poses=[c["requested_pose"] for c in cars],
            )

        def setup(geo, site, phase):
            objs = records(geo)
            if len(objs) > 1:
                placement(objs, base)
            center = np.mean([o["center"] for o in objs.values()], axis=0)
            mapping = calibrated_instances(
                world, carla, sensors, photo, center, site["anchor"], geo, cfg, directory
            )
            tags = vehicle_tags(carla, mapping)
            scene_info["objects"][phase] = dict(
                objects=objs,
                mapping=mapping,
                weather={k: float(getattr(world.get_weather(), k)) for k in cfg["weather"]},
            )
            atomic_json(directory / "scene.json", scene_info)
            return objs, center, mapping, tags

        def shoot(row, geo, setup_info):
            objs, _, mapping, tags = setup_info
            stem, pose, stage = row["state_id"], row["pose"], row["stage"]
            folder = directory / stem
            folder.mkdir()
            first = photo(pose, stem)
            control_photo = photo
            stationary = None
            if noise_check is not None:
                ticks = noise_check["ticks"]
                first, stationary = stationary_sequence(
                    photo, pose, stem, first, mapping, tags, folder, root, ticks
                )
                control_photo = partial(photo, warmup_ticks=ticks)
            full, raw, meta = first
            original = photo.last_rgb
            rgb = save_png(root, folder / "rgb.png", original)
            median = save_png(root, folder / "rgb_median.png", full)
            inst = save_png(root, folder / "instance.png", raw)
            masks, ignore = instance_labels(raw, mapping, tags)
            lanes = {}
            before, before_asset = full, median
            for uid, obj in objs.items():
                actor, tf, *_ = geo[uid]
                record, filtered, restored = annotation(
                    carla,
                    world,
                    control_photo,
                    cfg,
                    v2["visibility"],
                    base["quality"],
                    folder,
                    root,
                    pose,
                    uid.split(":")[-1],
                    before,
                    masks[uid],
                    obj,
                    actor,
                    tf,
                    mapping,
                    tags,
                    uid,
                    stage,
                    source=original,
                )
                if not cfg.get("fixed_daylight"):
                    record["occupied_control"] = before_asset
                    if can_reuse_restored(record["visibility"]):
                        before, before_asset = restored, record["comparison"]["restored"]
                    else:
                        before, before_asset = full, median
                ignore |= masks[uid] & ~filtered
                lanes[uid] = record
            item = dict(
                visibility_protocol=PROTOCOL
                if cfg.get("fixed_daylight")
                else "adjacent_restore_v1",
                state_id=stem,
                stage=stage,
                step=len(rows),
                scene_id=sid,
                split=scene["split"],
                group=scene["map"] + "-" + str(survey["main"]["index"]),
                camera_pose=pose,
                image_path=rgb["path"],
                rgb_sha256=rgb["sha256"],
                median=median,
                raw_instance=inst,
                burst_frames=meta["burst_frames"],
                sensor=meta["rgb"],
                objects=lanes,
                ignore_mask=save_png(root, folder / "ignore.png", ignore.astype("uint8") * 255),
            )
            if stationary is not None:
                item["stationary"] = stationary
            append_row(directory / "frames.jsonl", item)
            rows.append(item)
            print(
                f"{sid} {stem}: {sum(o['quality']['eligible'] for o in lanes.values())}/{len(lanes)} clean",
                flush=True,
            )
            return item

        def query(row, uid, kind):
            q = dict(
                query_id=row["state_id"] + "/" + uid,
                frame=row["state_id"],
                kind=kind,
                reference_instance_uid=uid,
                presence_truth="present" if uid in registry else "absent",
                identifiability="pending_review",
                rgb_sha256=row["rgb_sha256"],
                mask_sha256=row["objects"][uid]["mask"]["sha256"],
            )
            check_query(q, registry)
            questions.append(q)

        main, ref = survey["main"], survey["reference"]
        geo = spawn(candidates, main)
        env = setup(geo, main, "main")
        path = trajectory(env[1], main["anchor"][4], len(candidates), v2, pilot)
        if cfg.get("fixed_daylight") and len(cars) == 6:
            raised = next(
                r for r in mine_camera_check_path(path, env[1]) if r["state_id"] == "orbit_002_up2m"
            )
            path = [
                dict(r, pose=raised["pose"]) if r["state_id"] == "orbit_002" else r for r in path
            ]
        if noise_check is not None:
            path = noise_path(path, env[1], noise_check["candidate"])
        elif camera_check:
            path = mine_camera_check_path(path, env[1])
        clearance_survey(carla, world, path)
        for row in path:
            for obj in env[0].values():
                uv = projected_points(obj["vertices"], row["pose"], cfg) / [
                    cfg["width"],
                    cfg["height"],
                ]
                if min(uv.min(), 1 - uv.max()) < base["path"]["frame_margin"]:
                    raise ValueError(f"{sid}/{row['state_id']}: actual box violates camera margin")
        for row in path:
            item = shoot(row, geo, env)
            if not camera_check and row["stage"] in ("low_probe", "high_probe"):
                for uid, o in item["objects"].items():
                    if o["quality"]["eligible"] and (
                        row["stage"] != "high_probe" or o["elevation"] >= 55
                    ):
                        query(item, uid, row["stage"])
        if camera_check:
            scene_info.update(status="camera_check", frames=len(rows))
            atomic_json(directory / "scene.json", scene_info)
            return rows
        geo = relocate(carla, world, geo, ref, cfg)
        if not cfg.get("fixed_daylight"):
            weather = world.get_weather()
            cfg["weather"].update(v2["weather"][scene["ref_weather"]])
            for k, v in cfg["weather"].items():
                setattr(weather, k, v)
            world.set_weather(weather)
        env = setup(geo, ref, "cross_ref")
        pending = set(registry)
        ref_ring = trajectory(env[1], ref["anchor"][4], len(cars), v2, pilot)
        for row in [r for r in ref_ring if r["stage"] == "low_probe"][::2]:
            item = shoot(
                dict(row, stage="cross_ref", state_id="cross_" + row["state_id"]), geo, env
            )
            for uid in sorted(pending):
                if item["objects"][uid]["quality"]["eligible"]:
                    query(item, uid, "cross_ref")
                    pending.remove(uid)
            if not pending:
                break
        if pending:
            raise ValueError(f"no clean cross-domain view for {sorted(pending)}")
        for actor, tf, *_ in geo.values():
            actor.set_transform(
                as_transform(carla, occlusion_probe_pose(pose_values(tf), ref["anchor"]))
            )
        for j, pair in enumerate(scene["donors"]):
            candidate = register(pair, f"donor{j}", ref["poses"][j])
            donor = spawn([candidate], ref)
            denv = setup(donor, ref, candidate["identity"])
            uid = next(iter(donor))
            required = 2
            for k, angle in enumerate((35, 145, 230, 310, 90, 180)):
                cam = list(camera_pose(denv[1], denv[0][uid]["pose"][4], angle, 30, 13))
                item = shoot(
                    dict(stage="absent_ref", state_id=f"absent_{j}_{k}", pose=cam), donor, denv
                )
                if item["objects"][uid]["quality"]["eligible"]:
                    query(item, uid, "target_absent")
                    required -= 1
                if not required:
                    break
            if required:
                raise ValueError(f"{uid}: insufficient clean absent references")
            actor, tf, *_ = donor[uid]
            actor.set_transform(
                as_transform(carla, occlusion_probe_pose(pose_values(tf), ref["anchor"]))
            )
    stats = admit(rows, questions, registry, v2, base, pilot, scene)
    atomic_json(directory / "quality.json", stats)
    atomic_json(directory / "queries.json", questions)
    sheets = preview(root, directory, rows)
    sheets.insert(
        0,
        reference_preview(
            root, directory, rows, questions, scene_info["objects"]["main"]["objects"]
        ),
    )
    if stats["errors"]:
        scene_info.update(status="quality_failed", sheets=sheets)
        atomic_json(directory / "scene.json", scene_info)
        raise ValueError(" | ".join(stats["errors"]))
    scene_info.update(status="pending_human_review", sheets=sheets)
    atomic_json(directory / "scene.json", scene_info)
    return dict(
        id=sid, split=scene["split"], frames=len(rows), questions=len(questions), sheets=sheets
    )


def admit(rows, questions, ids, v2, base, pilot, scene):
    errors = []
    stats = {}
    path = v2["path"]
    stage_counts = dict(
        descent=len(path["descent_heights_m"]),
        orbit=path["orbit_steps"],
        low_probe=path["low_probe_steps"],
        high_probe=len(path["high_probe_heights_m"]),
    )
    main = [r for r in rows if r["stage"] in stage_counts]
    if Counter(r["stage"] for r in main) != stage_counts or len(
        {tuple(r["camera_pose"][:3]) for r in main}
    ) != len(main):
        errors.append("incomplete or overlapping main/probe stations")
    if len(set(r["rgb_sha256"] for r in rows)) != len(rows):
        errors.append("duplicate source RGB")
    for uid in ids:
        stats[uid] = {}
        for stage in stage_counts:
            batch = [r for r in main if r["stage"] == stage]
            observations = [r["objects"][uid] for r in batch]
            hits = [
                o
                for o in observations
                if o["quality"]["eligible"] and (stage != "high_probe" or o["elevation"] >= 55)
            ]
            angles = sorted(o["azimuth"] % 360 for o in hits)
            gap = (
                max(
                    (b - a for a, b in zip(angles, angles[1:] + [angles[0] + 360], strict=True)),
                    default=360,
                )
                if angles
                else 360
            )
            stats[uid][stage] = dict(
                counts=dict(Counter(o["quality"]["quality_tier"] for o in observations)),
                eligible=len(hits),
                max_azimuth_gap=gap,
            )
            if stage == "high_probe":
                good = len(hits) >= pilot["min_high_clean_per_car"]
            else:
                good = len(hits) >= len(batch) * base["quality"]["min_clean_fraction"] and (
                    stage == "descent" or gap <= base["quality"]["max_clean_gap_deg"]
                )
            if not good:
                errors.append(f"{uid}/{stage}: insufficient clean coverage")
    if len({q["reference_instance_uid"] for q in questions if q["kind"] == "cross_ref"}) != len(
        ids
    ):
        errors.append("missing cross-domain positives")
    if sum(q["kind"] == "target_absent" for q in questions) < 2 * len(scene["donors"]):
        errors.append("missing absent references")
    return dict(cars=stats, errors=errors)


def reference_preview(root, directory, rows, questions, objects):
    by_id = {r["state_id"]: r for r in rows}
    cards = []

    def foreground(row, uid, label):
        with (
            Image.open(root / row["image_path"]) as im,
            Image.open(root / row["objects"][uid]["mask"]["path"]) as fg,
        ):
            rgb = np.array(im)
            mask = np.asarray(fg) > 0
            rgb[~mask] = 0
            tile = Image.fromarray(crop(rgb, mask))
            tile.thumbnail((200, 160))
            cards.append((label, tile))

    for uid in objects:
        writes = [
            r for r in rows if r["stage"] == "orbit" and r["objects"][uid]["quality"]["eligible"]
        ]
        if writes:
            foreground(writes[0], uid, uid + " / main")
        for q in questions:
            if q["kind"] == "cross_ref" and q["reference_instance_uid"] == uid:
                foreground(by_id[q["frame"]], uid, uid + " / relocated")
    for q in questions:
        if q["kind"] == "target_absent":
            foreground(by_id[q["frame"]], q["reference_instance_uid"], "ABSENT / " + q["frame"])
    review = []
    for uid, obj in objects.items():
        if obj["actual_blueprint"] in ("vehicle.dodge.charger", "vehicle.dodgecop.charger"):
            queries = [
                q
                for q in questions
                if q["kind"] == "low_probe" and q["reference_instance_uid"] == uid
            ]
            if queries:
                q = min(
                    queries,
                    key=lambda q: abs(180 - abs(by_id[q["frame"]]["objects"][uid]["azimuth"])),
                )
                review.append(
                    dict(
                        query=q["query_id"],
                        reason="Charger rear; review distinctive cues",
                        identifiability="pending_review",
                    )
                )
                foreground(by_id[q["frame"]], uid, uid + " / review rear")
    atomic_json(directory / "ambiguous_ref_candidates.json", review)
    p = directory / "reference_review.jpg"
    contact_sheet(p, cards, width=215)
    return p.relative_to(root).as_posix()


def preview(root, directory, rows):
    sheets = []
    for stage in ("descent", "orbit", "low_probe", "high_probe", "cross_ref", "absent_ref"):
        cards = []
        for row in rows:
            if row["stage"] != stage:
                continue
            with Image.open(root / row["image_path"]) as im:
                rgb = np.asarray(im.convert("RGB"))
            overview = Image.fromarray(rgb)
            overview.thumbnail((260, 160))
            cards.append((row["state_id"], overview))
            for uid, o in row["objects"].items():
                with Image.open(root / o["raw_mask"]["path"]) as im:
                    raw = np.asarray(im) > 0
                with Image.open(root / o["mask"]["path"]) as im:
                    kept = np.asarray(im) > 0
                img = rgb.copy()
                img[raw & ~kept] = [230, 50, 155]
                tile = Image.fromarray(crop(img, raw) if raw.any() else img)
                tile.thumbnail((185, 135))
                cards.append((uid.split(":")[-1] + " " + o["quality"]["quality_tier"], tile))
        for start in range(0, len(cards), 24):
            p = directory / f"{stage}_{start // 24 + 1:02d}.jpg"
            contact_sheet(p, cards[start : start + 24], width=200)
            sheets.append(p.relative_to(root).as_posix())
    return sheets
