"""Run the three live gates, then the two approved scenes, in a dedicated CARLA 0.10.0 server."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from html import escape
import json
import shutil
from pathlib import Path
import tempfile
import time
from typing import Callable

import numpy as np

from capture_multicar_v2 import archive_inputs
from dinoexp.core import pose_values
from dinoexp.local_pairs import sha256
from dinoexp.multiscene_capture import atomic_json, capture_lock, now, read_json
from dinoexp.search_capture import preflight
from dinoexp.v2_pilot_capture import fit_pair, scene_run, preview
from dinoexp.search_episodes import append_row, json_rows
from dinoexp.v2_pilot_sites import survey
from dinoexp.v2_probe import banner_regression, describe, one_blueprint
from dinoexp.v2_daylight_city import GATE_WIDTHS, capture_gate, audit_gate
from dinoexp.v2_matched_controls import CONTROL_WARMUP, MAX_ATTEMPTS, PROTOCOL
from dinoexp.v2_pilot_validation import asset_reader, audit_paint, audit_mine
from dinoexp.core import checked_path

ROOT = Path(__file__).resolve().parent
V2 = ROOT / "configs/multicar_descent_orbit_v2.json"
PILOT = ROOT / "configs/multicar_v2_pilot_release.json"
GATES = ("banner", "mine_survey", "paint")


def map_name(world):
    return world.get_map().name.rsplit("/", 1)[-1]


def check_server(world, versions, expected, timeout):
    if list(versions) != [expected, expected]:
        raise ValueError(f"expected CARLA {expected} client and server, got {versions}")
    idle = preflight(world, map_name(world))
    first = world.get_snapshot().frame
    last = world.wait_for_tick(timeout).frame
    if last <= first:
        raise RuntimeError(f"CARLA frame did not advance: {first} -> {last}")
    return dict(idle, versions=versions, frames=[first, last])


@dataclass
class MapAccess:
    client: object
    reconnect: Callable
    rpc_timeout: float
    trace: Path | None = None

    def note(self, target, **details):
        row = dict(time=now(), target=target, **details)
        print("[map] " + json.dumps(row, ensure_ascii=False), flush=True)
        if self.trace:
            append_row(self.trace, row)


def switch(access, name, timeout):
    current = access.client.get_world()
    previous = map_name(current)
    preflight(current, previous)
    if previous == name:
        access.note(name, state="already_active", actual=previous)
        return current
    maps = [p for p in access.client.get_available_maps() if p.rsplit("/", 1)[-1] == name]
    if len(maps) != 1:
        raise ValueError(f"expected one installed map named {name}, got {maps}")
    deadline = time.monotonic() + timeout
    access.note(name, state="loading", previous=previous, requested_path=maps[0])
    access.client.set_timeout(timeout)
    try:
        access.client.load_world(maps[0])
    except (RuntimeError, TimeoutError) as error:
        access.note(name, state="load_failed", error=str(error))
        raise RuntimeError(f"load_world({maps[0]}) from {previous} failed: {error}") from error
    finally:
        access.client.set_timeout(access.rpc_timeout)
    last = None
    refresh_at = time.monotonic()
    while (left := deadline - time.monotonic()) > 0:
        try:
            access.client.set_timeout(min(access.rpc_timeout, left))
            world = access.client.get_world()
            world.wait_for_tick(min(1.0, left))
            world = access.client.get_world()
            last = map_name(world)
        except (RuntimeError, TimeoutError) as error:
            last = f"{type(error).__name__}: {error}"
        finally:
            access.client.set_timeout(access.rpc_timeout)
        access.note(name, state="observed", actual=last)
        if last == name:
            break
        # A new World from the same Client can share its cached map.
        if time.monotonic() >= refresh_at:
            access.client = access.reconnect()
            access.client.set_timeout(access.rpc_timeout)
            refresh_at = time.monotonic() + 5
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    else:
        raise TimeoutError(
            f"could not confirm {name} within {timeout}s; last observation: {last}; check CarlaUnreal travel logs"
        )
    preflight(world, name)
    return world


@contextmanager
def restore_map(access, timeout):
    original = access.client.get_world()
    name = map_name(original)
    preflight(original, name)
    settings, weather = original.get_settings(), original.get_weather()
    camera = original.get_spectator().get_transform()
    failure = None
    try:
        yield
    except BaseException as error:
        failure = error
        raise
    finally:
        # Map loads recreate the CARLA episode, including the original spectator.
        try:
            access.client = access.reconnect()
            access.client.set_timeout(access.rpc_timeout)
            world = switch(access, name, timeout)
            world.apply_settings(settings)
            world.set_weather(weather)
            world.get_spectator().set_transform(camera)
        except Exception as restore_error:
            if failure is not None:
                raise RuntimeError(
                    f"{failure}; also failed to restore {name}: {restore_error}"
                ) from restore_error
            raise


def color_score(views, rc):
    masks = [m for _, m in views.values()]
    common = np.logical_and.reduce(masks)
    n = int(common.sum())
    iou = n / max(1, int(np.logical_or.reduce(masks).sum()))
    result = dict(status="measured", iou=iou, pixels=n, green=False, blue=False)
    if iou < rc["min_iou"] or n < rc["min_overlap_pixels"]:
        return result

    def chroma(key, channel):
        t = views[key][0][common].astype("float32")
        return t[:, channel] - (t[:, (channel + 1) % 3] + t[:, (channel + 2) % 3]) * 0.5

    for name, channel in (("green", 1), ("blue", 2)):
        a, b = chroma("white", channel), chroma("white_repeat", channel)
        control = np.abs(a - b)
        delta = chroma(name, channel) - np.maximum(a, b)
        fraction = float(np.mean(delta > np.maximum(rc["min_chroma_gain"], 2 * control)))
        false = float(np.mean(control > rc["min_chroma_gain"]))
        result[name + "_fraction"] = fraction
        result[name + "_white_repeat_false_fraction"] = false
        result[name] = fraction >= rc["min_fraction"] and false <= rc["max_control_fraction"]
    return result


def choose_paint(evidence, fleet):
    if set(evidence) != set(fleet):
        return None
    for color in ("green", "blue"):
        if all(
            len(row.get("measurements", [])) == 2
            and all(v.get(color) is True for v in row["measurements"])
            for row in evidence.values()
        ):
            return color
    return None


def paint_gate(carla, world, cfg, spec, pilot, anchor, root):
    probe = dict(
        spec["resource_probe"],
        paint_colors={k: pilot[k] for k in ("white", "green", "blue")},
        component_names=[],
    )
    records = {}
    for name, bp in pilot["fleet"].items():
        directory = root / ("paint_" + name)
        directory.mkdir()
        attrs = describe(world.get_blueprint_library().find(bp))
        records[name] = one_blueprint(
            carla, world, cfg, probe, bp, attrs, directory, anchor, score=color_score
        )
        atomic_json(root / "paint.json", dict(passed=False, blueprints=records))
    chosen = choose_paint(records, pilot["fleet"])
    result = dict(
        passed=bool(chosen),
        chosen=chosen,
        blueprints=records,
        angles=probe["angles"],
        requested_colors=probe["paint_colors"],
        weather=cfg["weather"],
        anchor=anchor,
    )
    atomic_json(root / "paint.json", result)
    return result


def released(gates):
    return all(gates.get(name, {}).get("passed") is True for name in GATES)


def page(root, log):
    html = [
        '<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>多车试采验收</title>',
        "<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui}img{max-width:100%;height:auto}section{border-top:1px solid #ccc;padding:1rem 0}summary{cursor:pointer}</style>",
        "<h1>多车试采验收</h1>",
        f"<p>{escape(log['status'])}</p>",
    ]
    for name in GATE_WIDTHS:
        if (root / name / "cases.json").is_file():
            html.append(f'<p><a href="{name}/cases.json">{name} · 逐次复验</a></p>')
            if (root / name / "comparison.jpg").is_file():
                html.append(
                    f'<details><summary>{name} · 横幅及干净对照</summary><img src="{name}/comparison.jpg"></details>'
                )
    for key in GATES:
        value = log["gates"].get(key, {})
        html.append(
            f"<p>{key} · {escape(str(value.get('passed', 'pending')))} {escape(value.get('error', ''))}</p>"
        )
    if (root / "banner.json").exists():
        html.append(
            "<table><tr><th>横幅回归</th><th>预期</th><th>实测</th><th>横幅块保留</th></tr>"
        )
        for row in read_json(root / "banner.json")["cases"]:
            qa = row["audit"]
            fraction = qa.get("occluder_patch_kept")
            residual = "—" if fraction is None else f"{fraction:.1%}"
            html.append(
                f"<tr><td>{row['frame']}/{row['uid']}</td><td>{row['expected']}</td><td>{qa['status']}</td><td>{residual}</td></tr>"
            )
        html.append("</table>")
    if (root / "v2_09_survey.json").exists():
        survey_data = read_json(root / "v2_09_survey.json")
        if survey_data.get("passed"):
            html.append(
                f"<p>矿区主场 #{survey_data['main']['index']}，参考场 #{survey_data['reference']['index']}，相距 {survey_data['separation_m']:.1f} 米。</p>"
            )
    if (root / "paint.json").exists():
        colors = read_json(root / "paint.json")
        html.append("<p>六车场用色 · " + escape(str(colors.get("chosen") or "待核实")) + "</p>")
        for model, row in colors.get("blueprints", {}).items():
            ratios = [f"{v.get('green_fraction', 0):.1%}" for v in row.get("measurements", [])]
            html.append(f"<p>{escape(model)} · 绿漆响应面积（35° / 145°） {' / '.join(ratios)}</p>")
    for f in [
        "banner/comparison.jpg",
        *[f"paint_{k}/comparison.jpg" for k in ("charger", "police", "patrol", "taxi", "mini")],
    ]:
        if (root / f).is_file():
            html.append(f'<details><summary>{f}</summary><img loading="lazy" src="{f}"></details>')
    for f in (
        "banner.json",
        "v2_09_survey.json",
        "paint.json",
        "validation.json",
        "dataset_manifest.json",
    ):
        if (root / f).exists():
            html.append(f' <a href="{f}">{f}</a> ')
    for s in log["scenes"]:
        sid = escape(s["id"])
        html.append(
            f'<p><a href="{sid}/quality.json">{sid} 分车质量</a> · <a href="{sid}/queries.json">查询索引</a> · <a href="{sid}/ambiguous_ref_candidates.json">待判歧义图</a></p>'
        )
        html.append(
            f"<section><h2>{escape(s['id'])}</h2><p>{s['frames']} 帧，{s['questions']} 份查询</p>"
        )
        for f in s["sheets"]:
            html.append(
                f'<details><summary>{escape(f)}</summary><img loading="lazy" src="{escape(f)}"></details>'
            )
        html.append("</section>")
    if log.get("error"):
        html.append(f"<p>{escape(log['error'])}</p>")
    if "verified_banner_source" in log:
        html.append(
            f"<p>横幅证据已复核，来源 {escape(log['verified_banner_source']['source'])}</p>"
        )
    if (root / "map_switch.jsonl").is_file():
        html.append('<p><a href="map_switch.jsonl">切图记录</a></p>')
    for proof in sorted(root.glob("*/exposure_*/meter.json")):
        link = escape(proof.relative_to(root).as_posix())
        html.append(f'<p><a href="{link}">曝光标定 · {link}</a></p>')
    for img in sorted(root.rglob("failed_frames/*_rgb.png")):
        link = escape(img.relative_to(root).as_posix())
        raw = link.removesuffix("_rgb.png") + "_instance.png"
        html.append(
            f'<details><summary>失败帧 · {link}</summary><img loading="lazy" src="{link}"><img loading="lazy" src="{raw}"></details>'
        )
    for f in log.get("partial_sheets", []):
        html.append(
            f'<details><summary>未验收 · {escape(f)}</summary><img loading="lazy" src="{escape(f)}"></details>'
        )
    (root / "index.html").write_text("\n".join(html), encoding="utf-8")


def execute(carla, client, versions, spec, pilot, base, v1, root, log):
    if list(versions) != [spec["version"]] * 2:
        raise ValueError(f"expected CARLA 0.10.0 client and server, got {versions}")
    town, mine = pilot["scenes"]
    if [(s["id"], len(s["cars"])) for s in (town, mine)] != [("v2_01", 4), ("v2_09", 6)]:
        raise ValueError("only the approved four- and six-car pilots are supported")
    cfg = base["capture"]
    cfg["_exposure_locks"] = {}

    def record(name, result):
        log["gates"][name] = dict(passed=result["passed"])
        if "error" in result:
            log["gates"][name]["error"] = result["error"]
        atomic_json(root / "run.json", log)
        print(f"{name}: {log['gates'][name]}", flush=True)

    timeout = pilot["map_load_timeout_seconds"]
    with restore_map(client, timeout):
        if "verified_banner_source" in log:
            report = dict(passed=True)
        else:
            world = switch(client, town["map"], timeout)
            archive, frames = archive_inputs(v1, spec, root)
            try:
                report = banner_regression(carla, world, cfg, spec, root, archive, frames)
            except (ValueError, TimeoutError) as e:
                report = dict(passed=False, error=str(e))
        record("banner", report)
        world = switch(client, mine["map"], timeout)
        try:
            sites = survey(
                carla,
                world,
                mine,
                spec,
                pilot,
                root,
                lambda main, ref: fit_pair(carla, world, mine, main, ref, base, spec, pilot),
            )
        except ValueError as e:
            sites = dict(passed=False, error=str(e))
        record("mine_survey", sites)
        if sites["passed"]:
            paint_anchor = sites["main"]["poses"][0]
        else:
            points = world.get_map().get_spawn_points()
            paint_anchor = list(pose_values(points[0])) if points else None
        light = dict(cfg["weather"])
        light.update(spec["weather"][mine["weather"]])
        try:
            if paint_anchor is None:
                raise ValueError("no available Mine_01 paint station")
            paint = paint_gate(
                carla, world, dict(cfg, weather=light), spec, pilot, paint_anchor, root
            )
        except (ValueError, TimeoutError) as e:
            paint = dict(passed=False, error=str(e))
        record("paint", paint)
        if not released(log["gates"]):
            log["status"] = "gates_failed"
            return
        # Stay on Mine for the six-car pilot to avoid an extra map reload.
        for scene in (mine, town):
            world = switch(client, scene["map"], timeout)
            if scene == town:
                sites = survey(carla, world, town, spec, pilot, root)
            log["status"] = "capturing_" + scene["id"]
            atomic_json(root / "run.json", log)
            log["scenes"].append(
                scene_run(carla, world, scene, sites, base, spec, pilot, paint["chosen"], root)
            )
            atomic_json(root / "run.json", log)
    from dinoexp.v2_pilot_validation import audit

    audit(root, log)
    log["status"] = "awaiting_human_review"


def archived_mine(source, root, spec, pilot, base):
    # Accepted survey and paint records from the previously reviewed six-car run.
    expected = {
        "v2_09_survey.json": "043675828d87b34b5adb17f4e9d5fb8ad9aa81a773f63e513d8e4cf648212c27",
        "paint.json": "56140ab752b8fbbdeeac6905f1afca803731eb09267401740a1d9a0aafdab2ef",
    }
    for filename, digest in expected.items():
        shutil.copyfile(source / filename, root / filename)
        if sha256(root / filename) != digest:
            raise ValueError(f"mine evidence differs from reviewed archive: {filename}")
    sites = read_json(root / "v2_09_survey.json")
    audit_mine(sites, base, pilot)
    paint = read_json(root / "paint.json")
    for key, record in paint["blueprints"].items():
        folder = "paint_" + key
        for sample in record["assets"].values():
            for kind in ("rgb", "mask"):
                path = sample[kind]["path"]
                dest = checked_path(root / folder, path)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(checked_path(source / folder, path), dest)
    verified = audit_paint(root, spec, pilot, asset_reader(root, {}))
    return sites, verified["chosen"]


def execute_daylight(carla, access, spec, pilot, base, v1, source, root, log):
    from dinoexp.v2_pilot_validation import audit

    town, mine = pilot["scenes"]
    if [(s["id"], s["map"], len(s["cars"])) for s in (town, mine)] != [
        ("v2_01", "Town10HD_Opt", 4),
        ("v2_09", "Mine_01", 6),
    ]:
        raise ValueError("expected the two approved pilot layouts")
    sites, color = archived_mine(source, root, spec, pilot, base)
    log["gates"].update(
        mine_survey=dict(passed=True, source=str(source)),
        paint=dict(passed=True, source=str(source), chosen=color),
    )
    archive, frames = archive_inputs(v1, spec, root, include_poses=True)
    locks = {1024: {}, 1536: {}}

    def camera(width):
        return dict(
            base["capture"], width=width, height=width * 3 // 4, _exposure_locks=locks[width]
        )

    timeout = pilot["map_load_timeout_seconds"]
    with restore_map(access, timeout):
        world = switch(access, town["map"], timeout)
        for name, width in GATE_WIDTHS.items():
            log["status"] = "checking_" + name
            atomic_json(root / "run.json", log)
            report = capture_gate(name, carla, world, camera(width), spec, archive, frames, root)
            log["gates"][name] = dict(passed=False)
            if not report["passed"]:
                log["gates"]["banner"] = dict(passed=False, error=name)
                log["status"] = "gates_failed"
                atomic_json(root / "run.json", log)
                return
            audit_gate(root, name, spec, asset_reader(root, {}))
            log["gates"][name] = dict(passed=True)
        log["gates"]["banner"] = dict(passed=True)
        for scene, width in ((town, 1024), (mine, 1536)):
            world = switch(access, scene["map"], timeout)
            scene_sites = sites if scene == mine else survey(carla, world, town, spec, pilot, root)
            log["status"] = "capturing_" + scene["id"]
            atomic_json(root / "run.json", log)
            log["scenes"].append(
                scene_run(
                    carla,
                    world,
                    scene,
                    scene_sites,
                    dict(base, capture=camera(width)),
                    spec,
                    pilot,
                    color,
                    root,
                )
            )
            atomic_json(root / "run.json", log)
    audit(root, log)
    log["status"] = "awaiting_human_review"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument(
        "--check-server", action="store_true", help="read-only idle-world and frame check"
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--v1-root", type=Path, default=ROOT / "data/multicar_descent_orbit_v1")
    mode.add_argument("--validate", type=Path, help="recheck both saved pilots offline")
    mode.add_argument(
        "--test-switch",
        choices=["Mine_01", "Town10HD_Opt"],
        help="test an idle map transition and restore the starting map",
    )
    p.add_argument(
        "--reuse-banner",
        type=Path,
        help="legacy option; fixed daylight gates require fresh captures",
    )
    p.add_argument(
        "--mine-source",
        type=Path,
        default=ROOT / "out/multicar_v2_pilot_24iylhkm",
        help="reviewed survey and paint archive; reused offline",
    )
    args = p.parse_args(argv)
    if args.reuse_banner:
        p.error(
            "fixed daylight release requires new city_single_C, city_1024 and city_1536 evidence"
        )
    pilot, spec = read_json(PILOT), read_json(V2)
    base = read_json(ROOT / spec["base_sensor_config"])
    for scene in pilot["scenes"]:
        scene.update(weather="fixed_daylight", ref_weather="fixed_daylight")
    spec["assessment"]["cross_ref"]["changes"] = ["background", "parking_pose"]
    pilot["metering"].update(
        initial_warmup_ticks=96,
        histogram_fixed_levels=[],
        iso_trials=[19200, 38400, 25600, 12800, 51200, 6400, 3200],
    )
    base["capture"].update(
        fixed_daylight=True,
        weather={},
        camera_attributes=dict(pilot["camera_attributes"]),
        warmup_ticks=pilot["warmup_ticks"],
        burst=pilot["burst"],
        metering=pilot["metering"],
    )
    spec["visibility"]["noise_filter"] = pilot["visibility_noise_filter"]
    if args.validate:
        from dinoexp.v2_pilot_validation import audit

        print(audit(args.validate, read_json(args.validate / "run.json")))
        return
    if args.plan:
        print(
            json.dumps(
                dict(
                    lighting="fixed_daylight",
                    protocol=PROTOCOL,
                    control_warmup_ticks=CONTROL_WARMUP,
                    max_static_retries=MAX_ATTEMPTS - 1,
                    city=list(GATE_WIDTHS.items()),
                    scene_order=["v2_01", "v2_09"],
                    stop="awaiting_human_review",
                ),
                indent=2,
            )
        )
        return
    import carla
    from capture import connect

    if args.check_server:
        cfg = base["capture"]
        _, world, versions = connect(carla, cfg)
        print(json.dumps(check_server(world, versions, spec["version"], cfg["timeout"])))
        return
    cfg = base["capture"]

    def map_access(client, trace=None):
        return MapAccess(
            client, lambda: carla.Client(cfg["host"], cfg["port"]), cfg["timeout"], trace
        )

    if args.test_switch:
        with capture_lock(ROOT / "data"):
            client, initial, versions = connect(carla, cfg)
            check_server(initial, versions, spec["version"], cfg["timeout"])
            access = map_access(client)
            timeout = pilot["map_load_timeout_seconds"]
            with restore_map(access, timeout):
                world = switch(access, args.test_switch, timeout)
                print(f"Verified active map: {world.get_map().name}", flush=True)
        return
    (ROOT / "out").mkdir(exist_ok=True)
    if args.output:
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(tempfile.mkdtemp(prefix="multicar_v2_pilot_", dir=ROOT / "out"))
    print(f"Output: {root}", flush=True)
    log = dict(
        gates={},
        scenes=[],
        started=now(),
        status="preparing",
        lighting="fixed_daylight",
        visibility_protocol=PROTOCOL,
    )
    inputs = [
        PILOT,
        V2,
        ROOT / spec["base_sensor_config"],
        Path(__file__),
        ROOT / "capture_multicar_v2.py",
        ROOT / "dinoexp/search_capture.py",
        *sorted((ROOT / "dinoexp").glob("v2_*.py")),
    ]
    atomic_json(
        root / "configuration.json",
        dict(
            pilot=pilot,
            v2=spec,
            base=base,
            hashes={f.relative_to(ROOT).as_posix(): sha256(f) for f in inputs},
        ),
    )
    try:
        with capture_lock(ROOT / "data"):
            client, initial, versions = connect(carla, base["capture"])
            check_server(initial, versions, spec["version"], cfg["timeout"])
            execute_daylight(
                carla,
                map_access(client, root / "map_switch.jsonl"),
                spec,
                pilot,
                base,
                args.v1_root,
                args.mine_source.resolve(),
                root,
                log,
            )
    except BaseException as e:
        log.update(status="failed", error=f"{type(e).__name__}: {e}")
        for scene in pilot["scenes"]:
            directory = root / scene["id"]
            f = directory / "frames.jsonl"
            if f.is_file() and scene["id"] not in {s["id"] for s in log["scenes"]}:
                try:
                    log.setdefault("partial_sheets", []).extend(
                        preview(root, directory, json_rows(f))
                    )
                except (OSError, ValueError) as preview_error:
                    log["preview_error"] = str(preview_error)
        raise
    finally:
        log["finished"] = now()
        atomic_json(root / "run.json", log)
        page(root, log)
        print(root / "index.html", flush=True)
    if log["status"] != "awaiting_human_review":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
