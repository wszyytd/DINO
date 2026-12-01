"""Paired native-resolution check at six archived mine stations. Stops before Pilot collection."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from dinoexp.core import camera_pose_matches, pose_matches
from dinoexp.local_pairs import sha256
from dinoexp.multiscene_capture import atomic_json, capture_lock, now, read_json
from dinoexp.v2_pilot_capture import scene_run
from dinoexp.v2_pilot_validation import audit_mine
from dinoexp.v2_probe import crop
from dinoexp.v2_render_checks import contact_sheet
from run_multicar_v2_pilot import ROOT, MapAccess, check_server, choose_paint, restore_map, switch


SIZES = ((1024, 768), (1536, 1152))
FOCUS = {
    "descent_004": "D",
    "orbit_000": "AE",
    "orbit_002": "EF",
    "orbit_002_up2m": "EF",
    "orbit_005": "BF",
    "low_probe_004": "ABF",
    "high_probe_001": "CD",
    "high_probe_001_repeat": "CD",
}


def source_plan(source):
    config = read_json(source / "configuration.json")
    spec, base, pilot = config["v2"], config["base"], config["pilot"]
    gates = read_json(source / "run.json")["gates"]
    if any(gates[k]["passed"] is not True for k in ("banner", "mine_survey", "paint")):
        raise ValueError("source pilot did not pass its three gates")
    scene = next(s for s in pilot["scenes"] if s["id"] == "v2_09")
    if scene["map"] != "Mine_01" or len(scene["cars"]) != 6 or spec["version"] != "0.10.0":
        raise ValueError("expected the archived six-car Mine_01 Pilot")
    sites = read_json(source / "v2_09_survey.json")
    if not sites["passed"]:
        raise ValueError("source mine survey failed")
    audit_mine(sites, base, pilot)
    paint = read_json(source / "paint.json")
    chosen = choose_paint(paint["blueprints"], pilot["fleet"])
    if not paint["passed"] or chosen not in ("green", "blue") or chosen != paint["chosen"]:
        raise ValueError("source paint evidence differs from its selected color")
    return config, scene, sites, chosen


def result_cell(obj):
    quality, qa = obj["quality"], obj["visibility"]
    status = "clean" if quality["eligible"] else qa["status"] + "/" + quality["quality_tier"]
    return (
        f"{quality['confirmed_pixels']} / {obj['raw_quality']['mask_fill_ratio']:.3f}"
        f" / {qa.get('repeat_p95', '—')} / {status}"
    )


def compare(root, arms):
    first, second = arms
    if any([r["state_id"] for r in arm] != list(FOCUS) for arm in arms):
        raise ValueError("incomplete or misordered camera check")
    locks = [read_json(root / f"native_{w}/sensor.json")["locks"][0] for w, _ in SIZES]
    if any(locks[0][k] != locks[1][k] for k in ("map", "weather", "settings")):
        raise ValueError("paired renders differ in map, weather or exposure")
    report = [
        "# 矿区六车机位实拍对照",
        "",
        "两次原生采样的列依次为确认像素、原始掩膜填充率、重复噪声 P95 和质量状态。"
        "同一高空机位的两次独立拍摄分别列出。配对位姿超出容差时标记为不可比。",
        "",
        "| 机位 | 车 | 1024 × 768 | 1536 × 1152 | 位姿可比 |",
        "|---|---|---|---|---|",
    ]
    cards = []
    for a, b in zip(first, second, strict=True):
        name = a["state_id"]
        if set(a["objects"]) != set(b["objects"]) or len(a["objects"]) != 6:
            raise ValueError("paired frames must contain the same six identities")
        matched = camera_pose_matches(a["camera_pose"], b["camera_pose"]) and all(
            pose_matches(obj["pose"], b["objects"][uid]["pose"])
            for uid, obj in a["objects"].items()
        )
        photos = []
        for row, (w, h) in zip((a, b), SIZES, strict=True):
            with Image.open(root / row["image_path"]) as im:
                if im.size != (w, h):
                    raise ValueError("native camera dimensions differ from requested dimensions")
                photos.append(np.array(im))
        for letter in FOCUS[name]:
            uid = "v2_09:" + letter
            report.append(
                f"| {name} | {letter} | {result_cell(a['objects'][uid])} | "
                f"{result_cell(b['objects'][uid])} | {'是' if matched else '否'} |"
            )
            for photo, row, (width, _) in zip(photos, (a, b), SIZES, strict=True):
                obj = row["objects"][uid]
                with Image.open(root / obj["raw_mask"]["path"]) as im:
                    mask = np.asarray(im) > 0
                image = (
                    crop(photo, mask).copy()
                    if mask.any()
                    else Image.fromarray(photo).resize((230, 172))
                )
                cards.append((f"{name} {letter} {width}", image))
    contact_sheet(root / "comparison.jpg", cards, width=240)
    (root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="original Pilot directory with survey and paint evidence"
    )
    parser.add_argument("--capture", action="store_true", help="perform the bounded live check")
    args = parser.parse_args()
    source = args.source.resolve()
    config, scene, sites, paint = source_plan(source)
    print(f"{scene['map']} site #{sites['main']['index']}, accent={paint}, native sizes={SIZES}")
    print("Stations in each arm:", ", ".join(FOCUS), flush=True)
    if not args.capture:
        return
    import carla
    from capture import connect

    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="multicar_v2_mine_camera_check_", dir=out))
    print("Output:", root, flush=True)
    base, pilot, spec = config["base"], config["pilot"], config["v2"]
    cfg = base["capture"]
    log = dict(
        status="running",
        started=now(),
        source=str(source),
        sizes=SIZES,
        stations=list(FOCUS),
        input_hashes={
            p: sha256(source / p)
            for p in ("configuration.json", "run.json", "v2_09_survey.json", "paint.json")
        },
    )
    atomic_json(root / "run.json", log)
    try:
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
                world = switch(access, scene["map"], timeout)
                locks = {}
                arms = []
                for width, height in SIZES:
                    capture = dict(cfg, width=width, height=height, _exposure_locks=locks)
                    arms.append(
                        scene_run(
                            carla,
                            world,
                            scene,
                            sites,
                            dict(base, capture=capture),
                            spec,
                            pilot,
                            paint,
                            root,
                            camera_check=True,
                        )
                    )
        compare(root, arms)
        log["status"] = "awaiting_camera_review"
    except BaseException as error:
        log.update(status="failed", error=str(error))
        raise
    finally:
        atomic_json(root / "run.json", dict(log, finished=now()))
    print(root / "report.md", flush=True)


if __name__ == "__main__":
    main()
