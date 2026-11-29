"""Read-only map inspection and one synchronous CARLA attempt."""

from itertools import combinations
import math

import numpy as np

from .core import pose_matches, pose_values
from .dense_capture import managed_capture
from .multicar_descent_orbit import (
    clean_streams,
    coverage,
    fitted_path,
    mixtures,
    quality,
    relative_azimuth,
    rotation,
)
from .multiscene_capture import atomic_json, now
from .multiscene_plan import seed_for
from .search_capture import (
    calibrate,
    get_pair,
    intrinsics,
    place_camera,
    preflight,
    save_png,
    spawn_scene,
    spawn_sensors,
    vehicle_tags,
)
from .search_episodes import append_row, instance_labels, json_rows, pixel_digest


def static_boxes(carla, world):
    boxes = []
    for plural, singular in (
        ("Buildings", "Building"),
        ("Walls", "Wall"),
        ("Poles", "Pole"),
        ("TrafficLight", "TrafficLights"),
    ):
        tag = next(
            (
                getattr(carla.CityObjectLabel, k)
                for k in (plural, singular)
                if hasattr(carla.CityObjectLabel, k)
            ),
            None,
        )
        if tag is None:
            if plural == "Buildings":
                raise RuntimeError("missing building semantic tag")
            continue
        items = world.get_level_bbs(tag)
        if not items and plural == "Buildings":
            items = [o.bounding_box for o in world.get_environment_objects(tag)]
            if not items:
                raise RuntimeError("map returned no building boxes for camera clearance checks")
        for b in items:
            p, r, e = b.location, b.rotation, b.extent
            box = dict(
                kind=plural, pose=[p.x, p.y, p.z, r.pitch, r.yaw, r.roll], extent=[e.x, e.y, e.z]
            )
            if min(box["extent"]) > 0:
                boxes.append(box)
    return sorted(boxes, key=lambda b: (b["kind"], b["pose"], b["extent"]))


def local_boxes(xy, boxes, radius):
    return [b for b in boxes if math.dist(xy, b["pose"][:2]) <= radius + math.hypot(*b["extent"])]


def inspect_world(carla, world, versions, c, pilot):
    scenes = mixtures(c, pilot)
    if list(versions) != [c["version"]] * 2:
        raise RuntimeError(f"expected CARLA {c['version']} client and server, got {versions}")
    status = preflight(world, c["map"])
    lib = world.get_blueprint_library()
    for bp_id in c["blueprints"].values():
        bp = lib.find(bp_id)
        if bp is None or bp.id != bp_id or not bp.has_attribute("color"):
            raise RuntimeError(f"missing or unpaintable vehicle blueprint {bp_id}")
    boxes = static_boxes(carla, world)
    poses = [list(pose_values(t)) for t in world.get_map().get_spawn_points()]
    lay = c["layout"]
    available = {}
    for i, p in enumerate(poses):
        if not all(map(math.isfinite, p)) or max(abs(p[3]), abs(p[5])) > lay["max_tilt_deg"]:
            continue
        near = local_boxes(p[:2], boxes, c["path"]["max_radius_m"] + 5)
        # OBB distance at working height ranks open areas. Full paths are checked again after settling.
        cam = np.array(p[:3]) + [0, 0, c["path"]["orbit_height_m"]]
        clear = min(
            (
                float(
                    np.linalg.norm(
                        np.maximum(
                            0, np.abs((cam - b["pose"][:3]) @ rotation(b["pose"])) - b["extent"]
                        )
                    )
                )
                for b in near
            ),
            default=50.0,
        )
        available[i] = min(30.0, clear)
    primary = []
    for _ in scenes:
        d = {
            i: min((math.dist(poses[i][:2], poses[j][:2]) for j in primary), default=1e4)
            for i in available
        }
        options = [i for i in available if d[i] >= lay["min_background_distance_m"]]
        if not options:
            raise ValueError("cannot fit all separated background anchors")
        primary.append(
            max(options, key=lambda i: (min(d[i], 100) + 2 * available[i], seed_for(c["seed"], i)))
        )
    slots = [[i] for i in primary]
    for slot in slots:
        i = slot[0]
        opts = sorted(
            available, key=lambda k: (-available[k], math.dist(poses[k][:2], poses[i][:2]), k)
        )
        for k in opts:
            if (
                k not in slot
                and math.dist(poses[k][:2], poses[i][:2]) <= lay["alternate_radius_m"]
                and all(
                    math.dist(poses[k][:2], poses[j][:2]) >= lay["min_background_distance_m"]
                    for other in slots
                    if other is not slot
                    for j in other
                )
            ):
                slot.append(k)
            if len(slot) >= lay["max_attempts"]:
                break
    bg = [
        dict(
            scene_id=f"scene_{j:02d}",
            group=f"{c['map']}-spawn-{slot[0]}",
            split=s["split"],
            anchors=[dict(index=k, pose=poses[k]) for k in slot],
        )
        for j, (s, slot) in enumerate(zip(scenes, slots, strict=True))
    ]
    return dict(
        **status,
        versions=list(versions),
        spawn_count=len(poses),
        checked_blueprints=list(c["blueprints"].values()),
        backgrounds=bg,
    ), boxes


def check_path(path, obstacles, clearance):
    poses = [row["pose"][:3] for row in path["frames"]]
    segments = list(zip(poses, poses[1:], strict=False))
    for stage in ("orbit", "probe"):
        circle = [r["pose"][:3] for r in path["frames"] if r["stage"] == stage]
        segments.append((circle[-1], circle[0]))
    for box in obstacles:
        basis = rotation(box["pose"])
        # The expanded oriented box covers camera clearance and the arc/chord sagitta.
        ext = np.asarray(box["extent"]) + clearance
        for start, end in segments:
            a = (np.asarray(start) - box["pose"][:3]) @ basis
            delta = (np.asarray(end) - start) @ basis
            lo, hi = 0.0, 1.0
            for v, d, e in zip(a, delta, ext, strict=True):
                if abs(d) < 1e-9:
                    if abs(v) > e:
                        break
                else:
                    t0, t1 = sorted(((-e - v) / d, (e - v) / d))
                    lo, hi = max(lo, t0), min(hi, t1)
                    if lo > hi:
                        break
            else:
                raise ValueError(f"camera path intersects {box['kind']} clearance envelope")


def placement(objects, c):
    radii = {}
    for uid, o in objects.items():
        pose = o["pose"]
        if (
            max(abs(pose[3]), abs(pose[5])) > c["layout"]["max_tilt_deg"]
            or abs(pose[2] - o["requested_pose"][2]) > c["layout"]["max_height_drift_m"]
        ):
            raise ValueError(f"{uid}: unstable ground placement")
        radii[uid] = max(math.dist(v[:2], o["center"][:2]) for v in o["vertices"])
    gap = min(
        math.dist(objects[a]["center"][:2], objects[b]["center"][:2]) - radii[a] - radii[b]
        for a, b in combinations(objects, 2)
    )
    if gap < c["layout"]["min_gap_m"]:
        raise ValueError("insufficient vehicle footprint clearance")
    return gap


def save_frame(root, directory, row, scene, c, pixels, raw, metadata):
    cfg = c["capture"]
    masks, ignore = instance_labels(raw, scene["instance_mapping"], scene["vehicle_tags"])
    sid = row["state_id"]
    rgb = save_png(root, directory / "rgb" / (sid + ".png"), pixels)
    inst = save_png(root, directory / "audit" / (sid + "_instance.png"), raw)
    pose = metadata["rgb"]["pose"]
    labels = {}
    for uid, o in scene["objects"].items():
        mask = masks[uid]
        labels[uid] = dict(
            mask=save_png(
                root,
                directory / "labels" / f"{sid}_{uid.split(':')[-1]}.png",
                mask.astype("uint8") * 255,
            ),
            quality=quality(mask, o["vertices"], pose, cfg, c["quality"], row["stage"]),
            azimuth=relative_azimuth(pose, o["center"], o["pose"][4]),
            pose=o["pose"],
            center=o["center"],
        )
    record = dict(
        state_id=sid,
        point_id=sid,
        stage=row["stage"],
        step=row["step"],
        scene_id=scene["case"]["scene_id"],
        group=scene["case"]["group"],
        annotation_validity="valid",
        camera_pose=pose,
        sensor_frame=metadata["rgb"]["frame"],
        sensor_timestamp=metadata["rgb"]["timestamp"],
        image_path=rgb["path"],
        rgb_sha256=rgb["sha256"],
        objects=labels,
        ignore_mask=save_png(
            root, directory / "labels" / (sid + "_ignore.png"), ignore.astype("uint8") * 255
        ),
    )
    metadata["rgb"].update(
        path=rgb["path"], file_sha256=rgb["sha256"], sensor_sha256=pixel_digest(pixels)
    )
    metadata["instance"].update(path=inst["path"], file_sha256=inst["sha256"])
    append_row(directory / "audit" / "observations.jsonl", dict(state_id=sid, **metadata))
    append_row(directory / "frames.jsonl", record)


def capture_attempt(carla, world, c, root, case, boxes):
    directory = root / case["path"]
    for sub in ("rgb", "labels", "audit"):
        (directory / sub).mkdir(parents=True, exist_ok=False)
    cfg = dict(c["capture"], candidates=case["candidates"])
    anchor = case["anchor"]["pose"]
    scene = dict(
        case=case,
        status="capturing",
        started_utc=now(),
        cleanup_errors=[],
        intrinsics=intrinsics(cfg),
    )
    owned = []
    try:
        with managed_capture(world, owned, scene):
            settings = world.get_settings()
            settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = (
                True,
                cfg["fixed_delta"],
                False,
            )
            settings.substepping, settings.max_substep_delta_time, settings.max_substeps = (
                True,
                0.01,
                10,
            )
            world.apply_settings(settings)
            weather = world.get_weather()
            for k, v in cfg["weather"].items():
                setattr(weather, k, v)
            world.set_weather(weather)
            poses = [item["requested_pose"] for item in case["candidates"]]
            geometry = spawn_scene(
                carla, world, owned, cfg, dict(case, layout={}), anchor, actor_poses=poses
            )
            objects = scene["objects"] = {}
            for uid, (actor, tf, center, car) in geometry.items():
                vertices = [[v.x, v.y, v.z] for v in actor.bounding_box.get_world_vertices(tf)]
                objects[uid] = dict(
                    **car,
                    center=center.tolist(),
                    pose=list(pose_values(tf)),
                    vertices=vertices,
                    actual_blueprint=actor.type_id,
                    actor_attributes=dict(actor.attributes),
                )
            scene["clearance_lower_bound_m"] = placement(objects, c)
            path = scene["trajectory"] = fitted_path(objects, anchor[4], c)
            radius = path["orbit_radius_m"] + c["path"]["probe_radius_offset_m"]
            scene["obstacles"] = local_boxes(path["center"][:2], boxes, radius + 3)
            padding = c["layout"]["camera_clearance_m"] + radius * (
                1 - math.cos(math.pi / c["path"]["steps"])
            )
            check_path(path, scene["obstacles"], padding)
            sensors, queues = spawn_sensors(carla, world, owned, cfg)

            def photo(pose, why):
                return get_pair(
                    world, queues, pose, cfg, directory / "audit" / "sensor_retries.jsonl", why
                )

            mapping = calibrate(world, carla, sensors, photo, path["center"], anchor, geometry, cfg)
            scene.update(instance_mapping=mapping, vehicle_tags=vehicle_tags(carla, mapping))
            atomic_json(directory / "scene.json", scene)
            for row in path["frames"]:
                place_camera(carla, sensors, row["pose"])
                pixels, raw, meta = photo(row["pose"], row["state_id"])
                if any(
                    not pose_matches(pose_values(actor.get_transform()), objects[uid]["pose"])
                    for uid, (actor, *_) in geometry.items()
                ):
                    raise ValueError("frozen vehicle moved during capture")
                save_frame(root, directory, row, scene, c, pixels, raw, meta)
        if scene["cleanup_errors"]:
            raise RuntimeError("CARLA restore or actor cleanup failed")
        frames = json_rows(directory / "frames.jsonl")
        report, errors = coverage(frames, objects, c)
        atomic_json(directory / "quality.json", dict(cars=report, errors=errors))
        if errors:
            raise ValueError(" | ".join(errors))
        atomic_json(directory / "streams.json", clean_streams(frames, objects))
        scene["status"] = "captured"
    finally:
        scene["finished_utc"] = now()
        atomic_json(directory / "scene.json", scene)
