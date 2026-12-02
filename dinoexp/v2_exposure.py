"""Meter a real reference view once per map and weather, then reuse fixed settings."""

from pathlib import Path
from queue import Queue

import numpy as np
from PIL import Image

from .multiscene_capture import atomic_json
from .core import image_quality
from capture import as_transform, find_blueprint
from .dense_capture import next_pair, _rgb, _receive
from .search_capture import frame_metadata, place_camera, save_png, spawn_sensors
from .search_episodes import append_row, check_pair


def get_pair(world, queues, pose, cfg, failures, context, *, metering=False):
    for attempt in range(1, 4):
        try:
            rgb, instance = next_pair(world, queues, pose, cfg)
            metadata = dict(rgb=frame_metadata(rgb, cfg), instance=frame_metadata(instance, cfg))
            check_pair(metadata)
            pixels, raw = _rgb(rgb), _rgb(instance)
            quality = image_quality(Image.fromarray(pixels))
            empty = not raw.any()
            if empty or (quality["near_black"] and not metering):
                reasons = []
                if quality["near_black"]:
                    reasons.append("near-black RGB")
                if empty:
                    reasons.append("empty instance segmentation")
                folder = Path(failures).parent / "failed_frames"
                folder.mkdir(exist_ok=True)
                stem = f"{rgb.frame}_{attempt}"
                Image.fromarray(pixels).save(folder / (stem + "_rgb.png"))
                Image.fromarray(raw).save(folder / (stem + "_instance.png"))
                metrics = dict(
                    rgb_mean=quality["rgb_mean"],
                    rgb_median=float(np.median(pixels)),
                    instance_nonzero_pixels=int(np.count_nonzero(raw.any(axis=2))),
                )
                detail = dict(
                    context=context,
                    attempt=attempt,
                    reasons=reasons,
                    metrics=metrics,
                    frames=metadata,
                    stem=stem,
                )
                append_row(folder / "frames.jsonl", detail)
                message = f"{', '.join(reasons)}: {metrics}; {folder / stem}"
                print(message, flush=True)
                raise ValueError(message)
            return pixels, raw, metadata
        except RuntimeError as error:
            append_row(
                failures,
                dict(
                    context=context,
                    attempt=attempt,
                    error=str(error),
                    phase="synchronized acquisition",
                    retry=False,
                ),
            )
            raise
        except (TimeoutError, ValueError) as error:
            append_row(
                failures,
                dict(
                    context=context,
                    attempt=attempt,
                    error=str(error),
                    annotation_validity="invalid",
                    retry=attempt < 3,
                ),
            )
            if attempt == 3:
                raise


def measure(rgb, instance):
    luma = np.asarray(Image.fromarray(rgb).convert("L"))
    peak = rgb.max(axis=2)
    mean = float(rgb.mean())
    return dict(
        rgb_mean=mean,
        near_black=bool(mean < 1 and (peak <= 2).mean() > 0.99),
        rgb_median=float(np.median(rgb)),
        luma_median=float(np.median(luma)),
        luma_mean=float(luma.mean()),
        clipped_fraction=float((peak >= 250).mean()),
        instance_nonzero_pixels=int(instance.any(axis=2).sum()),
    )


def in_range(stats, policy):
    return (
        policy["median_min"] <= stats["luma_median"] <= policy["median_max"]
        and stats["clipped_fraction"] < policy["max_clipped_fraction"]
        and stats["instance_nonzero_pixels"] > 0
    )


def stable(samples, policy):
    return (
        len(samples) == policy["repeat_samples"]
        and all(in_range(s, policy) for s in samples)
        and all(
            np.ptp([s[key] for s in samples]) <= policy["max_luma_drift"]
            for key in ("luma_mean", "luma_median")
        )
    )


def settings_to_try(base, policy):
    for iso in policy["iso_trials"]:
        yield dict(base, exposure_mode="manual", iso=iso)
    for level in policy["histogram_fixed_levels"]:
        yield dict(
            base, exposure_mode="histogram", exposure_min_bright=level, exposure_max_bright=level
        )


def verify_settings(actual, settings):
    for key, expected in settings.items():
        value = actual.get(key)
        if isinstance(expected, str):
            matches = value is not None and value.lower() == expected
        else:
            matches = value is not None and np.isclose(float(value), expected)
        if not matches:
            raise ValueError(f"RGB sensor setting mismatch: {key}={value}, requested {expected}")


def spawn_rgb(carla, world, owned, cfg, settings, pose):
    bp = find_blueprint(world.get_blueprint_library(), "sensor.camera.rgb")
    attrs = dict(
        image_size_x=cfg["width"],
        image_size_y=cfg["height"],
        fov=cfg["fov"],
        sensor_tick=0,
        **cfg["lens_attributes"],
        **settings,
    )
    for key, value in attrs.items():
        if not bp.has_attribute(key):
            raise ValueError(f"unsupported camera attribute rgb.{key}")
        bp.set_attribute(key, str(value))
    actor = world.spawn_actor(bp, as_transform(carla, pose))
    owned.append(actor)
    queue = Queue(maxsize=24)
    actor.listen(_receive(queue))
    return actor, queue


class WeatherCameras:
    def __init__(self, carla, world, owned, cfg, directory):
        self.carla, self.world, self.owned = carla, world, owned
        self.cfg, self.directory = cfg, directory
        self.sensors, self.queues = [], []
        self.map_name = world.get_map().name
        self.weather = None
        self.history = []

    def install(self, settings, pose):
        if self.sensors:
            actor = self.sensors[0]
            actor.stop()
            if not actor.destroy():
                raise RuntimeError("could not replace metering sensor")
            self.owned.remove(actor)
            self.queues[0] = None
            self.world.tick(self.cfg["timeout"])
            self.sensors[0], self.queues[0] = spawn_rgb(
                self.carla, self.world, self.owned, self.cfg, settings, pose
            )
        else:
            sensors, self.queues = spawn_sensors(
                self.carla, self.world, self.owned, dict(self.cfg, camera_attributes=settings)
            )
            # calibrate holds this list across RGB replacements.
            self.sensors[:] = sensors
        actual = dict(self.sensors[0].attributes)
        verify_settings(actual, settings)
        place_camera(self.carla, self.sensors, pose)
        return actual

    def ensure(self, pose):
        weather = self.cfg["weather"]
        if weather == self.weather:
            return
        cache = self.cfg["_exposure_locks"]
        key = (self.map_name, tuple(sorted(weather.items())))
        reused = key in cache
        if reused:
            lock = cache[key]
            self.install(lock["settings"], pose)
        else:
            lock = self.meter(pose)
            cache[key] = lock
        self.weather = dict(weather)
        actual = dict(self.sensors[0].attributes)
        self.history.append(
            dict(map=self.map_name, weather=self.weather, actual=actual, reused=reused, **lock)
        )
        atomic_json(
            self.directory / "sensor.json",
            dict(
                actual=actual,
                locks=self.history,
                warmup_ticks=self.cfg["warmup_ticks"],
                burst=self.cfg["burst"],
            ),
        )

    def meter(self, pose):
        folder = self.directory / f"exposure_{len(self.history) + 1:02d}"
        folder.mkdir()
        policy = self.cfg["metering"]
        report = dict(
            map=self.map_name,
            weather=dict(self.cfg["weather"]),
            pose=list(pose),
            policy=policy,
            passed=False,
            trials=[],
        )
        filename = folder / "meter.json"
        atomic_json(filename, report)
        remaining = list(settings_to_try(self.cfg["camera_attributes"], policy))
        if self.cfg.get("fixed_daylight"):
            # Start at the previously measured daylight ISO for this map.
            preferred = 38400 if self.map_name.rsplit("/", 1)[-1] == "Mine_01" else 19200
            remaining.sort(key=lambda settings: settings.get("iso") != preferred)
        while remaining:
            settings = remaining.pop(0)
            i = len(report["trials"])
            entry = dict(settings=settings, samples=[], passed=False)
            report["trials"].append(entry)
            atomic_json(filename, report)
            print(f"meter {self.map_name} trial {i + 1}: {settings}", flush=True)
            entry["actual"] = self.install(settings, pose)
            atomic_json(filename, report)
            for j in range(policy["repeat_samples"]):
                sample_cfg = self.cfg
                if j == 0 and "initial_warmup_ticks" in policy:
                    sample_cfg = dict(self.cfg, warmup_ticks=policy["initial_warmup_ticks"])
                rgb, raw, meta = get_pair(
                    self.world,
                    self.queues,
                    pose,
                    sample_cfg,
                    folder / "retries.jsonl",
                    f"meter_{i}_{j}",
                    metering=True,
                )
                stats = measure(rgb, raw)
                entry["samples"].append(
                    dict(
                        frame=meta["rgb"]["frame"],
                        stats=stats,
                        rgb=save_png(folder, folder / f"{i}_{j}_rgb.png", rgb),
                        instance=save_png(folder, folder / f"{i}_{j}_instance.png", raw),
                    )
                )
                atomic_json(filename, report)
                print(
                    f"meter {self.map_name} {i + 1}/{j + 1} {settings['exposure_mode']} "
                    f"median={stats['luma_median']:.0f} clipped={stats['clipped_fraction']:.2%} "
                    f"RGB mean/median={stats['rgb_mean']:.1f}/{stats['rgb_median']:.0f} "
                    f"instance pixels={stats['instance_nonzero_pixels']}",
                    flush=True,
                )
                if not in_range(stats, policy):
                    if stats["near_black"]:
                        reason = "near-black RGB"
                    elif stats["clipped_fraction"] >= policy["max_clipped_fraction"]:
                        reason = "clipped highlights"
                    else:
                        reason = "reference median outside daylight range"
                    entry["reason"] = reason
                    if settings["exposure_mode"] == "manual":
                        too_bright = (
                            stats["clipped_fraction"] >= policy["max_clipped_fraction"]
                            or stats["luma_median"] > policy["median_max"]
                        )
                        remaining = [
                            s
                            for s in remaining
                            if s["exposure_mode"] != "manual"
                            or (
                                s["iso"] < settings["iso"]
                                if too_bright
                                else s["iso"] > settings["iso"]
                            )
                        ]
                    print(f"meter: {reason}", flush=True)
                    break
            frames = [s["frame"] for s in entry["samples"]]
            if frames != sorted(set(frames)):
                raise ValueError("non-monotonic exposure calibration frames")
            if stable([s["stats"] for s in entry["samples"]], policy):
                entry["passed"] = report["passed"] = True
                atomic_json(filename, report)
                return dict(
                    settings=settings, proof=filename.relative_to(self.directory.parent).as_posix()
                )
            entry.setdefault("reason", "repeat luminance drift")
            atomic_json(filename, report)
        raise ValueError(f"no stable fixed exposure within daylight limits; see {filename}")
