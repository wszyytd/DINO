"""Diagnose occupied RGB repeat noise at archived mine stations; stops at diagnostic review."""

import argparse
from pathlib import Path
import tempfile

from capture_multicar_v2 import archive_inputs
from dinoexp.core import camera_pose_matches, checked_path, pose_matches
from dinoexp.local_pairs import sha256
from dinoexp.multiscene_capture import atomic_json, capture_lock, now, read_json
from dinoexp.search_episodes import json_rows
from dinoexp.v2_exposure import verify_settings
from dinoexp.v2_noise_check import measure_row, treatments
from dinoexp.v2_pilot_capture import scene_run
from dinoexp.v2_probe import banner_regression
from run_multicar_v2_mine_camera_check import FOCUS, source_plan
from run_multicar_v2_pilot import ROOT, MapAccess, check_server, restore_map, switch

SHORT = 3
HARD = [s for s in FOCUS if not s.endswith("_repeat")]


def archive(camera):
    run = read_json(camera / "run.json")
    sensor = read_json(camera / "native_1536/sensor.json")
    rows = list(json_rows(camera / "native_1536/frames.jsonl"))
    (lock,) = sensor["locks"]
    proof = read_json(checked_path(camera, lock["proof"]))
    (settings,) = [trial["settings"] for trial in proof["trials"] if trial["passed"]]
    if (
        run["status"] != "awaiting_camera_review"
        or lock["settings"] != settings
        or not proof["passed"]
        or proof["weather"] != lock["weather"]
        or proof["map"] != lock["map"]
        or not lock["map"].endswith("/Mine_01")
        or [r["state_id"] for r in rows] != list(FOCUS)
        or sensor["burst"] != 5
        or sensor["warmup_ticks"] <= SHORT
    ):
        raise ValueError("incomplete camera archive or incompatible exposure lock")
    verify_settings(sensor["actual"], settings)
    return run, sensor, lock, {r["state_id"]: r for r in rows}


def summarize(rows):
    first = [r for r in rows if r["station"] in HARD]
    ids = {r["uid"] for r in first}
    high = {}
    for uid in sorted(ids):
        positions = {}
        for r in rows:
            if (
                r["uid"] == uid
                and r["stage"] == "high_probe"
                and r["clean"]
                and r["elevation"] >= 55
            ):
                positions[tuple(r["pose"][:3])] = r["station"].removesuffix("_repeat")
        high[uid] = sorted(set(positions.values()))
    unstable = [
        f"{r['station']}/{r['uid']}"
        for r in rows
        if r["station"].removesuffix("_repeat") in HARD
        and (r["visibility"] != "passed" or r["mask_iou"] < 0.99)
    ]
    comparable = all(
        r["pose_matched"]
        and abs(r["static_matched_ticks"] - r["removal_ticks"]) <= 3
        and r["mask_iou"] >= 0.99
        for r in rows
    )
    repeated = all(
        {r["uid"] for r in rows if r["station"] == station + suffix} == ids
        for station in HARD
        for suffix in ("", "_repeat")
    )
    taxi_up = [
        r["clean"]
        for r in rows
        if r["station"].removesuffix("_repeat") == "orbit_002_up2m" and r["uid"].endswith(":F")
    ]
    return dict(
        core_clean=sum(r["clean"] for r in first),
        core_n=len(first),
        core_visible=sum(r["visibility"] == "passed" for r in first),
        core_over_15={
            k: sum(r[k] is not None and r[k] > 15 for r in first)
            for k in ("static_short_p95", "static_matched_p95", "removal_p95", "empty_p95")
        },
        high_stations=high,
        unstable=unstable,
        matched_controls=comparable,
        candidate_checks_passed=(
            len(ids) == 6
            and repeated
            and comparable
            and not unstable
            and len(taxi_up) == 2
            and all(taxi_up)
            and all(len(v) >= 3 for v in high.values())
        ),
    )


def write_report(root, log):
    lines = [
        "# 矿区有车复拍对照",
        "",
        "各组首轮均为 7 个配对机位 × 6 车。零风短间隔另复拍这 7 个位置，并补拍其余独立高角机位。",
        "",
        "|组别|实际风速参数|控制预热帧|首轮可见性通过|首轮 clean|P95 超 15 次数（静止短 / 静止等时 / 移车还原 / 空路）|静止与移车对照可比|",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for a in log["arms"]:
        s = a["summary"]
        counts = " / ".join(map(str, s["core_over_15"].values()))
        lines.append(
            f"|{a['name']}|{a['actual_weather']['wind_intensity']:g}|{a['ticks']}|"
            f"{s['core_visible']}/{s['core_n']}|{s['core_clean']}/{s['core_n']}|{counts}|{s['matched_controls']}|"
        )
        if a["candidate"]:
            high = ", ".join(
                f"{uid} {len(stations)}" for uid, stations in s["high_stations"].items()
            )
            lines += [
                "",
                "每车合格的不同高角机位数（仰角 ≥55°）为 " + high + "。",
                "",
                "难机位两轮可见性或静止掩膜未通过：" + (", ".join(s["unstable"]) or "无"),
            ]
    lines += [
        "",
        "同一机位先拍全车静止对照，再逐车移走并还原。每组 pairs.json 给出实际帧差、"
        "同一 3×3 平滑下的静止短间隔、静止等间隔、移车还原、空路 P95，以及正式质检状态。",
        f"横幅各组结果为 {log['banners']}。综合状态为 {log['status']}。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def capture_mine_arm(
    carla, world, base, spec, pilot, scene, sites, paint, root, lock, camera, archived, arm
):
    folder = root / arm["name"]
    folder.mkdir()
    weather = dict(
        lock["weather"],
        wind_intensity=arm["wind"],
        cloudiness=arm.get("cloudiness", lock["weather"]["cloudiness"]),
    )
    weather.update(arm.get("sun", {}))
    # scene_run overlays the named scene weather onto the base sensor settings.
    spec = dict(spec, weather=spec["weather"] | {scene["weather"]: weather})
    key = (world.get_map().name, tuple(sorted(weather.items())))
    cache = {key: dict(settings=lock["settings"], proof=str(camera / lock["proof"]))}
    capture = dict(base["capture"], width=1536, height=1152, weather=weather, _exposure_locks=cache)
    rows = scene_run(
        carla,
        world,
        scene,
        sites,
        dict(base, capture=capture),
        spec,
        pilot,
        paint,
        folder,
        camera_check=True,
        noise_check=arm,
    )
    native = folder / "native_1536"
    info = read_json(native / "scene.json")["objects"]["main"]
    actual = info["weather"]
    if (
        any(abs(actual[k] - v) > 0.001 for k, v in weather.items())
        or read_json(native / "sensor.json")["locks"][0]["settings"] != lock["settings"]
    ):
        raise ValueError("weather or exposure readback differs from treatment")
    baseline = archived["high_probe_001"]["objects"]
    bodies_match = set(info["objects"]) == set(baseline) and all(
        pose_matches(obj["pose"], baseline[uid]["pose"]) for uid, obj in info["objects"].items()
    )
    pairs = []
    for r in rows:
        old = archived.get(r["state_id"].removesuffix("_repeat"))
        matched = bodies_match and (
            old is None or camera_pose_matches(r["camera_pose"], old["camera_pose"])
        )
        pairs.extend(
            dict(obs, pose_matched=matched)
            for obs in measure_row(r, folder, photometry="cloudiness" in arm)
        )
    atomic_json(folder / "pairs.json", pairs)
    return dict(arm, actual_weather=actual, summary=summarize(pairs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("camera_check", type=Path)
    p.add_argument(
        "--pilot-source", type=Path, help="original Pilot if moved from its recorded server path"
    )
    p.add_argument("--v1-root", type=Path, default=ROOT / "data/multicar_descent_orbit_v1")
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    camera = args.camera_check.resolve()
    previous, sensor, lock, archived = archive(camera)
    normal = sensor["warmup_ticks"]
    print(
        f"1536x1152, ISO {lock['settings']['iso']}, 5-frame median; control warmup {normal} vs {SHORT}."
    )
    print(
        "Mine stations:",
        ", ".join(HARD),
        "\nZero-wind short arm repeats all seven and visits all eight high stations.",
    )
    print(
        "Town banner checks: original 1024 cadence and candidate 1536 cadence. Stop at diagnostic report.",
        flush=True,
    )
    if not args.capture:
        return
    import carla
    from capture import connect

    source = args.pilot_source or Path(previous["source"])
    if any(sha256(source / k) != v for k, v in previous["input_hashes"].items()):
        raise ValueError("source Pilot inputs differ from the paired camera archive")
    config, scene, sites, paint = source_plan(source)
    base, spec, pilot = config["base"], config["v2"], config["pilot"]
    cfg = base["capture"]
    if (
        cfg["warmup_ticks"] != normal
        or cfg["burst"] != 5
        or spec["visibility"]["max_control_p95"] != 15
    ):
        raise ValueError("archived visibility protocol changed")
    root = Path(tempfile.mkdtemp(prefix="multicar_v2_noise_check_", dir=ROOT / "out"))
    print("Output:", root, flush=True)
    log = dict(
        status="running",
        started=now(),
        camera=str(camera),
        source=str(source),
        input_hashes=previous["input_hashes"],
        arms=[],
        banners={},
    )
    atomic_json(root / "run.json", log)
    try:
        v1, frames = archive_inputs(args.v1_root, spec, root)
        with capture_lock(ROOT / "data"):
            client, initial, versions = connect(carla, cfg)
            check_server(initial, versions, spec["version"], cfg["timeout"])
            access = MapAccess(
                client,
                lambda: carla.Client(cfg["host"], cfg["port"]),
                cfg["timeout"],
                root / "map_switch.jsonl",
            )
            timeout = pilot["map_load_timeout_seconds"]
            with restore_map(access, timeout):
                world = switch(access, pilot["scenes"][0]["map"], timeout)
                for width, height, ticks in [(1024, 768, normal), (1536, 1152, SHORT)]:
                    folder = root / f"banner_{width}"
                    folder.mkdir()
                    weather = dict(cfg["weather"])
                    if width == 1536:
                        weather["wind_intensity"] = 0.0
                    result = banner_regression(
                        carla,
                        world,
                        dict(cfg, width=width, height=height, weather=weather, _exposure_locks={}),
                        spec,
                        folder,
                        v1,
                        frames,
                        control_ticks=ticks,
                    )
                    log["banners"][str(width)] = len(result["cases"]) == 6 and result["passed"]
                    atomic_json(root / "run.json", log)
                world = switch(access, scene["map"], timeout)
                wind = float(world.get_weather().wind_intensity)
                log["map_default_wind"] = wind
                for arm in treatments(wind, normal, SHORT):
                    log["arms"].append(
                        capture_mine_arm(
                            carla,
                            world,
                            base,
                            spec,
                            pilot,
                            scene,
                            sites,
                            paint,
                            root,
                            lock,
                            camera,
                            archived,
                            arm,
                        )
                    )
                    atomic_json(root / "run.json", log)
        (candidate,) = [a for a in log["arms"] if a["candidate"]]
        passed = all(log["banners"].values()) and candidate["summary"]["candidate_checks_passed"]
        log["status"] = "diagnostic_passed" if passed else "diagnostic_needs_review"
    except BaseException as error:
        log.update(status="interrupted_or_failed", error=str(error))
        raise
    finally:
        atomic_json(root / "run.json", dict(log, finished=now()))
        write_report(root, log)
        print(log["status"], root / "report.md", flush=True)
    if log["status"] == "diagnostic_needs_review":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
