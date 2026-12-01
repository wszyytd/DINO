"""Independent Mine_01 and Town10HD_Opt weather diagnostics. Never starts a Pilot."""

import argparse
from pathlib import Path
from statistics import median
import tempfile
import traceback

from capture_multicar_v2 import archive_inputs
from dinoexp.core import camera_pose_matches
from dinoexp.local_pairs import sha256
from dinoexp.multiscene_capture import atomic_json, capture_lock, now, read_json
from dinoexp.search_capture import preflight
from dinoexp.v2_noise_check import treatments
from dinoexp.v2_probe import banner_regression
from run_multicar_v2_mine_camera_check import source_plan
from run_multicar_v2_noise_check import HARD, SHORT, archive, capture_mine_arm
from run_multicar_v2_pilot import ROOT, MapAccess, check_server, restore_map, switch


def mine_plan(wind, normal, clouds, bright):
    original = [dict(a, cloudiness=clouds) for a in treatments(wind, normal, SHORT)]
    clear = [
        dict(a, name=a["name"].replace("calm", "clear"), cloudiness=0)
        for a in original
        if a["wind"] == 0
    ]
    # Only this supplementary arm changes the sun. The primary cloud pairs share a sun.
    alternate = dict(
        clear[-1],
        name="clear_other_sun",
        candidate=False,
        sun={k: bright[k] for k in ("sun_altitude_angle", "sun_azimuth_angle")},
    )
    # Reverse the cloud order across cadences to avoid always filming clear last.
    return [a for a in original if a["wind"] != 0] + [
        next(a for a in original if a["name"] == "calm_normal"),
        clear[0],
        clear[1],
        next(a for a in original if a["name"] == "calm_short"),
        alternate,
    ]


def city_plan(normal, clouds):
    return [
        dict(
            name=f"banner_{w}_{profile}",
            width=w,
            ticks=ticks,
            cloudiness=cover,
            wind=0.0,
            profile=profile,
        )
        for w, ticks in ((1024, normal), (1536, SHORT))
        for profile, cover in (
            (("original", clouds), ("clear", 0))
            if w == 1024
            else (("clear", 0), ("original", clouds))
        )
    ]


def available(row):
    return (
        row["pose_matched"]
        and row["mask_iou"] >= 0.99
        and abs(row["static_matched_ticks"] - row["removal_ticks"]) <= 3
        and all(row[k] is not None for k in ("static_matched_p95", "removal_p95"))
    )


def score_differences(left, right, *, same_cadence):
    a = {(r["station"], r["uid"]): r for r in left if r["station"] in HARD and available(r)}
    pairs = []
    for r in right:
        other = a.get((r["station"], r["uid"]))
        if other is None or not available(r) or not camera_pose_matches(other["pose"], r["pose"]):
            continue
        if same_cadence and abs(other["removal_ticks"] - r["removal_ticks"]) > 3:
            continue
        pairs.append((other, r))
    result = {"n": len(pairs)}
    for k in ("static_matched_p95", "removal_p95"):
        delta = [y[k] - x[k] for x, y in pairs]
        result[k] = dict(
            median_delta=median(delta) if delta else None,
            lower=sum(d < 0 for d in delta),
            higher=sum(d > 0 for d in delta),
        )
    return result


def capture_city_arm(carla, world, cfg, spec, v1, frames, folder, arm):
    weather = dict(cfg["weather"], wind_intensity=arm["wind"], cloudiness=arm["cloudiness"])
    policy = dict(
        cfg["metering"], iso_trials=[19200], histogram_fixed_levels=[], initial_warmup_ticks=96
    )
    capture = dict(
        cfg,
        width=arm["width"],
        height=arm["width"] * 3 // 4,
        _exposure_locks={},
        verify_weather=True,
        weather=weather,
        metering=policy,
    )
    report = banner_regression(
        carla, world, capture, spec, folder, v1, frames, control_ticks=arm["ticks"]
    )
    cases = [
        dict(
            frame=r["frame"],
            uid=r["uid"],
            expected=r["expected"],
            status=r["audit"]["status"],
            passed=r["passed"],
            p95=r["audit"].get("repeat_p95"),
            kept=r["audit"].get("occluder_patch_kept"),
        )
        for r in report["cases"]
    ]
    return dict(
        arm,
        passed=bool(report["passed"] and len(cases) == 6),
        cases=cases,
        actual_weather=read_json(folder / "banner/weather.json")["actual"],
    )


def stage_capture(stage, carla, world, config, source, camera, args, root, log):
    base, spec, pilot = config["base"], config["v2"], config["pilot"]
    cfg = base["capture"]
    if stage == "mine":
        _, scene, sites, paint = source_plan(source)
        _, sensor, lock, archived = archive(camera)
        if sensor["warmup_ticks"] != cfg["warmup_ticks"] or cfg["burst"] != 5:
            raise ValueError("source Pilot and camera cadence differ")
        wind = float(world.get_weather().wind_intensity)
        plan = mine_plan(
            wind, cfg["warmup_ticks"], lock["weather"]["cloudiness"], spec["weather"]["bright"]
        )
    else:
        v1, frames = archive_inputs(args.v1_root, spec, root)
        plan = city_plan(cfg["warmup_ticks"], cfg["weather"]["cloudiness"])
    log["plans"][stage] = plan
    atomic_json(root / "run.json", log)
    core = {}
    for arm in plan:
        folder = root / arm["name"]
        print(stage, arm, flush=True)
        try:
            if stage == "mine":
                result = capture_mine_arm(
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
                rows = read_json(folder / "pairs.json")
                result["passed"] = result["summary"]["candidate_checks_passed"]
                core[arm["name"]] = [r for r in rows if r["station"] in HARD]
                valid = [r for r in core[arm["name"]] if available(r)]
                result["matched_n"] = len(valid)
                result["removal_minus_static"] = (
                    median([r["removal_p95"] - r["static_matched_p95"] for r in valid])
                    if valid
                    else None
                )
                clipped = [
                    r["foreground_clipped_fraction"]
                    for r in core[arm["name"]]
                    if r["foreground_clipped_fraction"] is not None
                ]
                result["max_foreground_clipped"] = max(clipped, default=None)
                if arm["candidate"]:
                    for uid in result["summary"]["high_stations"]:
                        high = [r for r in rows if r["uid"] == uid and r["stage"] == "high_probe"]
                        if len({tuple(r["pose"][:3]) for r in high}) != 8:
                            raise ValueError(f"{uid}: incomplete eight-station high track")
            else:
                folder.mkdir()
                result = capture_city_arm(carla, world, cfg, spec, v1, frames, folder, arm)
        except (ValueError, TimeoutError) as e:
            result = dict(arm, error=str(e))
            print(f"{arm['name']}: {e}", flush=True)
            log["results"][stage][arm["name"]] = result
            atomic_json(root / "run.json", log)
            # A session with failed cleanup raises RuntimeError and exits this stage.
            preflight(world, "Mine_01" if stage == "mine" else "Town10HD_Opt")
        log["results"][stage][arm["name"]] = result
        atomic_json(root / "run.json", log)
    if stage == "mine":
        contrasts = [
            ("calm_normal", "clear_normal", True),
            ("calm_short", "clear_short", True),
            ("calm_normal", "calm_short", False),
            ("clear_normal", "clear_short", False),
            ("default_normal", "calm_normal", True),
            ("default_short", "calm_short", True),
            ("clear_short", "clear_other_sun", True),
        ]
        log["paired_changes"] = {
            f"{a} → {b}": score_differences(core[a], core[b], same_cadence=same)
            for a, b, same in contrasts
            if a in core and b in core
        }


def run_stages(selected, execute, log):
    for stage in selected:
        try:
            execute(stage)
        except Exception as error:
            log["errors"][stage] = str(error)
            traceback.print_exc()
            print(f"{stage}: {error}", flush=True)
    profiles = {}
    for profile, arm in (("original", "calm_short"), ("clear", "clear_short")):
        checks = []
        if "mine" in selected:
            checks.append(log["results"]["mine"].get(arm, {}).get("passed") is True)
        if "city" in selected:
            checks += [
                log["results"]["city"].get(f"banner_{w}_{profile}", {}).get("passed") is True
                for w in (1024, 1536)
            ]
        profiles[profile] = all(checks)
    log["profile_checks_for_requested_stages"] = profiles
    if log["errors"] or any(
        "error" in a for stage in selected for a in log["results"][stage].values()
    ):
        return "partial_measurements"
    return "checks_passed" if any(profiles.values()) else "needs_review"


def write_report(root, log):
    lines = [
        "# 晴空与原云量实拍对照",
        "",
        f"本次阶段为 {', '.join(log['stages'])}，状态为 {log['status']}。",
    ]
    if log["results"]["mine"]:
        lines += [
            "",
            "## 矿区",
            "",
            "每组首轮 7 个机位 × 6 车。差值为同一机位同一辆车的移车还原 P95 减等间隔静止 P95，再取中位数。",
            "",
            "|组别|云量 / 风速 / 控制预热|可比数|差值|静止 / 还原 P95 超 15 次数|clean|各车前景过曝比例最大值|",
            "|---|---|---:|---:|---|---:|---:|",
        ]
        for a in log["results"]["mine"].values():
            if "error" in a:
                lines.append(f"|{a['name']}|{a['error']}|—|—|—|—|—|")
                continue
            s = a["summary"]
            clip = (
                "—" if a["max_foreground_clipped"] is None else f"{a['max_foreground_clipped']:.1%}"
            )
            lines.append(
                f"|{a['name']}|{a['cloudiness']:g} / {a['wind']:g} / {a['ticks']}|{a['matched_n']}/{s['core_n']}|{a['removal_minus_static']}|"
                f"{s['core_over_15']['static_matched_p95']} / {s['core_over_15']['removal_p95']}|{s['core_clean']}/{s['core_n']}|{clip}|"
            )
        for name, c in log.get("paired_changes", {}).items():
            q = c["removal_p95"]
            lines += [
                "",
                f"{name} 配对 {c['n']}/42。等间隔静止 P95 变化中位数 {c['static_matched_p95']['median_delta']}，"
                f"还原 P95 变化中位数 {q['median_delta']}，降低 {q['lower']} 份，升高 {q['higher']} 份。",
            ]
        for a in log["results"]["mine"].values():
            if a["candidate"] and "summary" in a:
                high = a["summary"]["high_stations"]
                lines += [
                    "",
                    a["name"]
                    + " 高角 clean 独立机位数（仰角 ≥55°）为 "
                    + "，".join(f"{k.split(':')[-1]} {len(v)}/8" for k, v in high.items())
                    + "。",
                ]
    if log["results"]["city"]:
        lines += [
            "",
            "## 城市横幅",
            "",
            "|组别|帧 / 车|预期|实测|重复 P95|横幅块残余|通过|",
            "|---|---|---|---|---:|---:|---|",
        ]
        for a in log["results"]["city"].values():
            if "error" in a:
                lines.append(f"|{a['name']}|{a['error']}|—|—|—|—|否|")
            for c in a.get("cases", []):
                kept = "—" if c["kept"] is None else f"{c['kept']:.2%}"
                lines.append(
                    f"|{a['name']}|{c['frame']}/{c['uid']}|{c['expected']}|{c['status']}|{c['p95']}|{kept}|{c['passed']}|"
                )
    for stage, error in log["errors"].items():
        lines += ["", f"{stage} 中止：{error}"]
    lines += [
        "",
        f"所选阶段分别按天气核验：{log.get('profile_checks_for_requested_stages', {})}。正式 Pilot 需结合两地结果人工判断。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("camera_check", type=Path)
    p.add_argument("--stage", choices=["mine", "city", "both"], default="both")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--pilot-source", type=Path)
    p.add_argument("--v1-root", type=Path, default=ROOT / "data/multicar_descent_orbit_v1")
    args = p.parse_args()
    stages = ["mine", "city"] if args.stage == "both" else [args.stage]
    camera = args.camera_check.resolve()
    previous = read_json(camera / "run.json")
    if "mine" in stages:
        print(
            "Mine first: cloud 52 vs 0, fixed archive ISO, zero wind, warmup 16 vs 3, two eight-station high tracks; supplementary clear sun."
        )
    if "city" in stages:
        print(
            "Town: 1024 and 1536, clouds 10 vs 0 at zero wind, ISO 19200, first meter barrier 96 ticks, three samples, original 3+3 cases."
        )
    if not args.capture:
        if "mine" in stages:
            archive(camera)
        return
    import carla
    from capture import connect

    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="multicar_v2_cloud_check_", dir=out))
    source = args.pilot_source or Path(previous["source"])
    log = dict(
        status="running",
        started=now(),
        stages=stages,
        camera=str(camera),
        source=str(source),
        plans={},
        results={"mine": {}, "city": {}},
        errors={},
    )
    atomic_json(root / "run.json", log)
    print("Output:", root, flush=True)

    def execute(stage):
        expected = previous["input_hashes"]
        for k in expected if stage == "mine" else ("configuration.json",):
            if sha256(source / k) != expected[k]:
                raise ValueError(f"source Pilot input differs: {k}")
        config = read_json(source / "configuration.json")
        cfg, spec, pilot = config["base"]["capture"], config["v2"], config["pilot"]
        if spec["visibility"]["max_control_p95"] != 15 or cfg["burst"] != 5:
            raise ValueError("unexpected source visibility protocol")
        with capture_lock(ROOT / "data"):
            client, initial, versions = connect(carla, cfg)
            check_server(initial, versions, spec["version"], cfg["timeout"])
            access = MapAccess(
                client,
                lambda: carla.Client(cfg["host"], cfg["port"]),
                cfg["timeout"],
                root / f"{stage}_map.jsonl",
            )
            timeout = pilot["map_load_timeout_seconds"]
            with restore_map(access, timeout):
                world = switch(access, "Mine_01" if stage == "mine" else "Town10HD_Opt", timeout)
                stage_capture(stage, carla, world, config, source, camera, args, root, log)

    try:
        log["status"] = run_stages(stages, execute, log)
    except BaseException:
        log["status"] = "interrupted"
        raise
    finally:
        atomic_json(root / "run.json", dict(log, finished=now()))
        write_report(root, log)
        print(log["status"], root / "report.md", flush=True)
    if log["status"] != "checks_passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
