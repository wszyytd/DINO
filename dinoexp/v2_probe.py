"""Controlled rendering in an idle CARLA session, preserving the loaded world."""

from contextlib import contextmanager

import numpy as np
from PIL import Image

from capture import as_transform
from .core import camera_pose, pose_matches, pose_values
from .dense_capture import managed_capture, occlusion_probe_pose
from .multiscene_capture import atomic_json, read_json
from .search_capture import calibrate, get_pair, place_camera, preflight, save_png, spawn_sensors
from .search_episodes import instance_labels
from .v2_exposure import WeatherCameras, measure, verify_settings
from .v2_exposure import get_pair as diagnostic_pair
from .v2_render_checks import contact_sheet, paint_response, visibility


@contextmanager
def session(carla, world, cfg, directory):
    owned, audit = [], {"cleanup_errors": []}
    try:
        with managed_capture(world, owned, audit):
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = cfg["fixed_delta"]
            settings.no_rendering_mode = False
            world.apply_settings(settings)
            weather = world.get_weather()
            if cfg.get("fixed_daylight"):
                atomic_json(
                    directory / "weather.json",
                    dict(
                        lighting="fixed_daylight",
                        requested=None,
                        readback={
                            k: float(getattr(weather, k))
                            for k in ("sun_altitude_angle", "sun_azimuth_angle", "cloudiness")
                        },
                    ),
                )
            else:
                for name, value in cfg["weather"].items():
                    setattr(weather, name, value)
                world.set_weather(weather)
            if cfg.get("verify_weather"):
                world.tick(cfg["timeout"])
                applied = world.get_weather()
                actual = {k: float(getattr(applied, k)) for k in cfg["weather"]}
                atomic_json(
                    directory / "weather.json", dict(requested=cfg["weather"], actual=actual)
                )
                if any(
                    not np.isclose(actual[k], v, atol=0.001, rtol=0)
                    for k, v in cfg["weather"].items()
                ):
                    raise ValueError(f"weather readback differs from request: {actual}")
            cameras = None
            if "metering" in cfg:
                cameras = WeatherCameras(carla, world, owned, cfg, directory)
                sensors, queues = cameras.sensors, []
            else:
                sensors, queues = spawn_sensors(carla, world, owned, cfg)
            burst = cfg.get("burst", 1)
            if burst > 1 and cameras is None:
                actual = dict(sensors[0].attributes)
                verify_settings(actual, cfg["camera_attributes"])
                atomic_json(
                    directory / "sensor.json",
                    dict(
                        actual=actual,
                        burst=burst,
                        warmup_ticks=cfg["warmup_ticks"],
                        weather=cfg["weather"],
                    ),
                )

            def photo(pose, tag, *, warmup_ticks=None):
                if cameras is not None:
                    cameras.ensure(pose)
                active_queues = cameras.queues if cameras is not None else queues
                read_pair = diagnostic_pair if cameras is not None else get_pair
                place_camera(carla, sensors, pose)
                first = cfg if warmup_ticks is None else dict(cfg, warmup_ticks=warmup_ticks)
                if warmup_ticks is not None and warmup_ticks < 1:
                    raise ValueError("a synchronized capture requires a positive frame barrier")
                pixels, raw, meta = read_pair(
                    world, active_queues, pose, first, directory / "retries.jsonl", tag
                )
                photo.last_rgb = pixels
                if burst == 1:
                    return pixels, raw, meta
                images, frames = [pixels], [meta["rgb"]["frame"]]
                for _ in range(burst - 1):
                    pixels, raw, meta = read_pair(
                        world,
                        active_queues,
                        pose,
                        dict(cfg, warmup_ticks=1),
                        directory / "retries.jsonl",
                        tag,
                    )
                    images.append(pixels)
                    frames.append(meta["rgb"]["frame"])
                if sorted(set(frames)) != frames:
                    raise ValueError("non-monotonic exposure burst")
                photo.last_rgb = pixels
                meta["burst_frames"] = frames
                return np.partition(np.stack(images), burst // 2, axis=0)[burst // 2], raw, meta

            yield owned, sensors, photo
    finally:
        atomic_json(directory / "cleanup.json", audit)
        if audit["cleanup_errors"]:
            raise RuntimeError(f"CARLA restoration failed: {audit['cleanup_errors']}")


def frozen(carla, world, owned, blueprint, pose):
    tf = as_transform(carla, pose)
    spawn_pose = list(pose)
    spawn_pose[2] += 0.6
    actor = world.try_spawn_actor(blueprint, as_transform(carla, spawn_pose))
    if actor is None:
        raise ValueError("occupied or unsuitable spawn position")
    owned.append(actor)
    actor.set_simulate_physics(False)
    actor.set_transform(tf)
    world.tick(10.0)
    actual = actor.get_transform()
    if not pose_matches(pose_values(actual), pose):
        raise ValueError("cannot reproduce the requested transform")
    vertices = actor.bounding_box.get_world_vertices(actual)
    center = np.mean([[v.x, v.y, v.z] for v in vertices], axis=0)
    return actor, actual, center, {}


def calibrated_instances(world, carla, sensors, photo, center, anchor, geometry, cfg, directory):
    if "metering" not in cfg:
        return calibrate(world, carla, sensors, photo, center, anchor, geometry, cfg)
    samples = {}

    def snapshot(pose, tag):
        image, raw, meta = photo(pose, tag)
        samples[tag] = (photo.last_rgb, raw, meta["rgb"]["frame"])
        return image, raw, meta

    try:
        return calibrate(world, carla, sensors, snapshot, center, anchor, geometry, cfg)
    except (ValueError, TimeoutError) as error:
        # get_pair archives invalid buffers directly. Mapping failures can also
        # occur with valid buffers, e.g. when hiding a car changes no instance ID.
        if samples:
            folder = directory / "failed_frames"
            folder.mkdir(exist_ok=True)
            for tag, (rgb, raw, frame) in samples.items():
                stem = f"{tag}_{frame}"
                stats = measure(rgb, raw)
                print(f"{stem}: {error}; {stats}", flush=True)
                atomic_json(
                    folder / (stem + ".json"),
                    dict(
                        reason=str(error),
                        frame=frame,
                        stats=stats,
                        rgb=save_png(folder, folder / (stem + "_rgb.png"), rgb),
                        instance=save_png(folder, folder / (stem + "_instance.png"), raw),
                    ),
                )
        raise


def crop(rgb, mask):
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("empty vehicle mask")
    x0, y0 = max(0, xs.min() - 8), max(0, ys.min() - 8)
    return rgb[y0 : ys.max() + 9, x0 : xs.max() + 9]


def describe(bp):
    return {
        a.id: dict(
            value=str(a), modifiable=bool(a.is_modifiable), choices=list(a.recommended_values)
        )
        for a in bp
    }


def component_trials(attrs, names):
    found = {}
    for key, attr in attrs.items():
        if attr["modifiable"] and any(part in key.lower() for part in names):
            options = [v for v in attr["choices"] if v != attr["value"]]
            found[key] = options[:1]
    return found


def one_blueprint(carla, world, cfg, rc, bp_id, attrs, directory, anchor, *, score=None):
    colors = rc["paint_colors"]
    can_paint = attrs.get("color", {}).get("modifiable", False)
    controls = component_trials(attrs, rc["component_names"])
    trials = [("white", {}), ("white_repeat", {})]
    if can_paint:
        trials += [(name, {}) for name in colors if name != "white"]
    trials += [(key, {key: options[0]}) for key, options in controls.items() if options]
    images = {a: {} for a in rc["angles"]}
    cards, assets, variants = [], {}, {}
    with session(carla, world, cfg, directory) as (owned, sensors, photo):
        for label, extra in trials:
            bp = world.get_blueprint_library().find(bp_id)
            if can_paint:
                color = colors.get(label, colors["white"])
                bp.set_attribute("color", ",".join(map(str, color)))
            for key, value in extra.items():
                bp.set_attribute(key, value)
            actor, tf, center, _ = frozen(carla, world, owned, bp, anchor)
            mapping = calibrated_instances(
                world,
                carla,
                sensors,
                photo,
                center,
                anchor,
                {"car": (actor, tf, center, {})},
                cfg,
                directory,
            )
            for angle in rc["angles"]:
                pose = camera_pose(center, anchor[4], angle, 22, 12)
                rgb, raw, meta = photo(pose, f"{label}_{angle}")
                mask = instance_labels(raw, mapping, [])[0]["car"]
                stem = f"{label}_{angle}"
                images[angle][label] = (rgb, mask)
                assets[stem] = dict(
                    rgb=save_png(directory, directory / (stem + ".png"), rgb),
                    mask=save_png(
                        directory, directory / (stem + "_mask.png"), mask.astype("uint8") * 255
                    ),
                    sensor=meta["rgb"],
                    attributes=dict(actor.attributes),
                )
                if "burst_frames" in meta:
                    assets[stem]["burst_frames"] = meta["burst_frames"]
                cards.append((stem, crop(rgb, mask)))
            if not actor.destroy():
                raise RuntimeError("failed to remove probe vehicle")
            owned.remove(actor)
            world.tick(cfg["timeout"])
    contact_sheet(directory / "comparison.jpg", cards)
    scores = (
        [(score or paint_response)(views, rc) for views in images.values()] if can_paint else []
    )
    statuses = {row["status"] for row in scores}
    status = next(iter(statuses)) if len(statuses) == 1 else "unverified"
    for key, options in controls.items():
        ratios = []
        if options:
            for views in images.values():
                base, a = views["white"]
                repeat, b = views["white_repeat"]
                changed, c = views[key]
                support = a & b & c
                if support.sum() < rc["min_overlap_pixels"]:
                    continue
                ref = base.astype("int16")
                drift = np.abs(ref - repeat).max(axis=2)
                delta = np.abs(ref - changed).max(axis=2)
                ratios.append(float((delta[support] > drift[support] + 22).mean()))
        variants[key] = dict(
            tested_values=options,
            response_fractions=ratios,
            status="needs_visual_review" if ratios else "unverified",
        )
    return dict(
        paint_status=status if can_paint else "no_color_control",
        angles=rc["angles"],
        measurements=scores,
        assets=assets,
        component_trials=variants,
    )


def catalogue(carla, world, cfg, rc, root, report):
    anchors = world.get_map().get_spawn_points()
    site = rc["anchor_index"]
    if world.get_map().name.rsplit("/", 1)[-1] != rc["benchmark_map"] or site >= len(anchors):
        site = 0
    if not anchors:
        raise ValueError("no spawn points on loaded map")
    anchor = list(pose_values(anchors[site]))
    anchor[2] += 0.35
    report["paint_anchor"] = dict(index=site, pose=anchor)
    for bp in sorted(world.get_blueprint_library().filter("vehicle.*"), key=lambda x: x.id):
        attrs = describe(bp)
        record = dict(id=bp.id, attributes=attrs)
        report["blueprints"].append(record)
        if attrs.get("number_of_wheels", {}).get("value") in ("2", "3"):
            record["paint_status"] = "outside_four_wheel_scope"
        else:
            directory = root / bp.id
            directory.mkdir()
            print(f"Rendering {bp.id}", flush=True)
            try:
                record.update(one_blueprint(carla, world, cfg, rc, bp.id, attrs, directory, anchor))
            except (ValueError, RuntimeError, TimeoutError) as exc:
                record.update(paint_status="unverified", error=str(exc))
                # Abort the inventory if an actor or sensor might still be owned.
                preflight(world, report["active_map"].rsplit("/", 1)[-1])
                if read_json(directory / "cleanup.json")["cleanup_errors"]:
                    raise
        atomic_json(root / "resources.json", report)


def rescale_patch(patch, original_size, rendered_size):
    sx, sy = np.divide(rendered_size, original_size)
    return [
        int(np.floor(patch[0] * sx)),
        int(np.floor(patch[1] * sy)),
        int(np.ceil(patch[2] * sx)),
        int(np.ceil(patch[3] * sy)),
    ]


def banner_regression(carla, world, cfg, v2, root, archive, original_frames, *, control_ticks=None):
    directory = root / "banner"
    directory.mkdir()
    objects = archive["objects"]
    case = archive["case"]
    rows, cards = [], []
    with session(carla, world, cfg, directory) as (owned, sensors, photo):
        geometry = {}
        for uid, car in objects.items():
            bp = world.get_blueprint_library().find(car["blueprint"])
            bp.set_attribute("color", car["color"])
            geometry[uid] = frozen(carla, world, owned, bp, car["pose"])
        center = np.mean([item[2] for item in geometry.values()], axis=0)
        mapping = calibrated_instances(
            world, carla, sensors, photo, center, case["anchor"]["pose"], geometry, cfg, directory
        )
        for group in ("positive", "negative"):
            for frame, label in v2["regression"][group]:
                uid = case["scene_id"] + ":" + label
                pose = original_frames[frame]["camera_pose"]
                actor, tf, *_ = geometry[uid]
                full, raw, meta = photo(pose, frame)
                source = photo.last_rgb if control_ticks is not None else None
                options = {} if control_ticks is None else {"warmup_ticks": control_ticks}
                mask = instance_labels(raw, mapping, [])[0][uid]
                hidden = occlusion_probe_pose(pose_values(tf), pose)
                try:
                    actor.set_transform(as_transform(carla, hidden))
                    empty, removed, m1 = photo(pose, frame + "_empty", **options)
                    repeat, _, m2 = photo(pose, frame + "_empty_repeat", **options)
                finally:
                    actor.set_transform(tf)
                restored, raw_again, m3 = photo(pose, frame + "_restored", **options)
                back = instance_labels(raw_again, mapping, [])[0][uid]
                confirmed, audit = visibility(
                    full, empty, restored, repeat, mask, v2["visibility"], source=source
                )
                iou = float((back & mask).sum() / max(1, (back | mask).sum()))
                historical = original_frames[frame]["objects"][uid]["mask"]
                with Image.open(historical["absolute"]) as im:
                    original_size = im.size
                    if control_ticks is not None and im.size != (mask.shape[1], mask.shape[0]):
                        im = im.resize((mask.shape[1], mask.shape[0]), Image.Resampling.NEAREST)
                    old = np.asarray(im.convert("L")) > 0
                archive_iou = float((old & mask).sum() / max(1, (old | mask).sum()))
                good = iou >= 0.99 and archive_iou >= 0.97
                if control_ticks is not None:
                    good = (
                        good
                        and not instance_labels(removed, mapping, [])[0][uid].any()
                        and pose_matches(pose_values(actor.get_transform()), pose_values(tf))
                    )
                patch = v2["regression"]["occluder_patches_xyxy"].get(f"{frame}/{label}")
                if patch:
                    if control_ticks is not None:
                        patch = rescale_patch(patch, original_size, (mask.shape[1], mask.shape[0]))
                    x0, y0, x1, y1 = patch
                    area = np.s_[y0:y1, x0:x1]
                    fraction = float(confirmed[area].mean())
                    audit.update(occluder_patch_xyxy=patch, occluder_patch_kept=fraction)
                    good = (
                        good
                        and mask[area].mean() >= 0.95
                        and fraction <= v2["regression"]["max_occluder_patch_acceptance"]
                    )
                expected = "rejected" if group == "positive" else "passed"
                stem = f"{frame}_{label}"
                asset = {}
                for key, arr in dict(
                    full=full,
                    empty=empty,
                    restored=restored,
                    empty_repeat=repeat,
                    raw_mask=mask.astype("uint8") * 255,
                    confirmed=confirmed.astype("uint8") * 255,
                ).items():
                    asset[key] = save_png(directory, directory / (stem + "_" + key + ".png"), arr)
                if source is not None:
                    asset["source"] = save_png(
                        directory, directory / (stem + "_source.png"), source
                    )
                overlay = full.copy()
                overlay[mask & ~confirmed] = [255, 40, 170]
                cards += [
                    (stem + " / " + t, crop(img, mask) if mask.any() else img)
                    for t, img in (("RGB", full), ("removed", empty), ("unsupported", overlay))
                ]
                rows.append(
                    dict(
                        frame=frame,
                        uid=uid,
                        expected=expected,
                        audit=audit,
                        restored_mask_iou=iou,
                        archived_mask_iou=archive_iou,
                        passed=bool(good and audit["status"] == expected),
                        source_rgb_sha256=original_frames[frame]["rgb_sha256"],
                        sensor_frames=[m["rgb"]["frame"] for m in (meta, m1, m2, m3)],
                        assets=asset,
                    )
                )
                if "burst_frames" in meta:
                    rows[-1]["burst_frames"] = [m["burst_frames"] for m in (meta, m1, m2, m3)]
                atomic_json(root / "banner.json", dict(passed=False, complete=False, cases=rows))
    contact_sheet(directory / "comparison.jpg", cards)
    result = dict(passed=bool(rows) and all(r["passed"] for r in rows), complete=True, cases=rows)
    atomic_json(root / "banner.json", result)
    return result
