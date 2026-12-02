"""Inventory and controlled render probe for the two-scene v2 pilot review."""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from dinoexp.core import checked_path
from dinoexp.local_pairs import sha256
from dinoexp.multiscene_capture import atomic_json, capture_lock, now, read_json
from dinoexp.search_episodes import json_rows
from dinoexp.v2_probe import banner_regression, catalogue, crop
from dinoexp.v2_render_checks import contact_sheet

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/multicar_descent_orbit_v2.json"


def plan(c):
    scenes = c["scenes"]
    pilot = [s for s in scenes if s["pilot"]]
    if sorted(s["cars"] for s in pilot) != [4, 6]:
        raise ValueError("pilot must have one four-car and one six-car background")
    if not 10 <= len(scenes) <= 14 or not 2 <= sum(s["cars"] == 6 for s in scenes) <= 3:
        raise ValueError("invalid full design")
    if len({s["scene"] for s in scenes}) != len(scenes):
        raise ValueError("duplicate scene key")
    return dict(
        status="awaiting_render_evidence",
        scenes=len(scenes),
        pilot=pilot,
        allowed_outputs=c["assessment"]["responses"],
    )


def archive_inputs(v1, c, dest, *, include_poses=False):
    spec = c["regression"]
    scene = read_json(v1 / spec["case"] / "scene.json")
    if scene["status"] != "captured" or scene["case"]["scene_id"] != spec["scene"]:
        raise ValueError("wrong scene_07 archive")
    frames = {r["state_id"]: r for r in json_rows(v1 / spec["case"] / "frames.jsonl")}
    cards, evidence = [], []
    for frame, label in spec["positive"] + spec["negative"]:
        row = frames[frame]
        obj = row["objects"][spec["scene"] + ":" + label]
        rgb = checked_path(v1, row["image_path"])
        mask = checked_path(v1, obj["mask"]["path"])
        if sha256(rgb) != row["rgb_sha256"] or sha256(mask) != obj["mask"]["sha256"]:
            raise ValueError(f"{frame}/{label}: v1 hash mismatch")
        obj["mask"]["absolute"] = str(mask)
        with Image.open(rgb) as img, Image.open(mask) as fg:
            binary = np.asarray(fg.convert("L")) > 0
            patch = spec["occluder_patches_xyxy"].get(frame + "/" + label)
            patch_pixels = None
            if patch:
                x, y, x1, y1 = patch
                region = binary[y:y1, x:x1]
                if region.size != (x1 - x) * (y1 - y) or not region.all():
                    raise ValueError(
                        f"{frame}/{label}: reviewed occluder region no longer matches v1 mask"
                    )
                patch_pixels = int(region.sum())
            evidence.append(
                dict(
                    frame=frame,
                    label=label,
                    old_tier=obj["quality"]["quality_tier"],
                    rgb_sha256=row["rgb_sha256"],
                    mask_sha256=obj["mask"]["sha256"],
                    reviewed_patch_xyxy=patch,
                    occluder_pixels_inside_old_mask=patch_pixels,
                )
            )
            if include_poses:
                evidence[-1].update(
                    camera_pose=row["camera_pose"],
                    actor_pose=scene["objects"][spec["scene"] + ":" + label]["pose"],
                )
            cards.append(
                (
                    frame + "/" + label + " v1 " + obj["quality"]["quality_tier"],
                    crop(np.asarray(img.convert("RGB")), binary),
                )
            )
    contact_sheet(dest / "v1_cases.jpg", cards)
    atomic_json(dest / "archive_audit.json", dict(cases=evidence, status="v1_inputs_verified"))
    return scene, frames


def report_md(root, report, banner):
    rows = report["blueprints"]
    text = [
        "# CARLA v2 服务器探测记录",
        "",
        f"状态：{report['status']}。当前地图：{report['active_map']}。",
        "地图清单来自本次服务器调用。只有当前地图实际拍摄；其余地图的开阔度待勘位。",
        "",
    ]
    text.extend("- " + m for m in report["maps"])
    text += [
        "",
        "## 漆色与组件",
        "",
        "| 蓝图 | 漆色判定 | 同款组件实拍 | 证据 |",
        "|---|---|---|---|",
    ]
    for row in rows:
        bp = row["id"]
        asset = root / bp / "comparison.jpg"
        link = f"[拼图]({bp}/comparison.jpg)" if asset.exists() else row.get("error", "—")
        components = ", ".join(row.get("component_trials", {})) or "无已测组件"
        text.append(f"| {bp} | {row.get('paint_status', 'pending')} | {components} | {link} |")
    ids = {r["id"] for r in rows}
    hints = sorted(
        k
        for k in ids
        if any(
            s in k.lower()
            for s in ("cop", "police", "taxi", "ambulance", "fire", "patrol", "rescue")
        )
    )
    text += [
        "",
        "verified 要求红色和蓝色相对白色在两个视角均有方向正确的色度变化，并通过白色复拍对照。",
        "no_measured_response 表示两角均未检出明显变化。unverified 表示证据不足。单独的蓝图 ID 或 actor ID 均不能证明个体级差异。",
        "",
        "需看图核对的车型或变体名称线索：" + (", ".join(hints) or "无") + "。",
        "同款同色的持久差异仅在可复现组件、皮肤或标识经同漆实拍及人工核验后登记。表中阈值和实际属性见 resources.json。",
        "",
        "## 横幅回归",
        "",
    ]
    for pair in report.get("variant_pairs", []):
        link = pair["comparison"]
        label = " / ".join(pair["blueprints"])
        text.insert(
            -2, f"- [{label}]({link})（待人工核对）" if link else f"- {label}（渲染证据不全）"
        )
    if banner.get("cases"):
        text += ["| 原图与车辆 | 预期 | 实测 | 未确认像素 | 对照符合 |", "|---|---|---|---:|---|"]
        for r in banner["cases"]:
            text.append(
                f"| {r['frame']}/{r['uid']} | {r['expected']} | {r['audit']['status']} | "
                f"{r['audit'].get('unconfirmed_fraction', 0):.1%} | {r['passed']} |"
            )
    text += [
        "",
        f"三例遮挡和三例对照全部符合预期：{banner.get('passed', False)}。",
        "[归档 RGB 对照](v1_cases.jpg)",
    ]
    if (root / "banner/comparison.jpg").exists():
        text += ["[本次原图、移车空场与不受支持的掩膜像素](banner/comparison.jpg)"]
    if report.get("error"):
        text += ["", report["error"]]
    text += ["", "待确认实拍车型、变体、遮挡拼图后再配置两场 Pilot。"]
    (root / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def family_comparisons(root, report, cfg):
    """Queue candidate variants for visual review. Same base name alone does not certify a pair."""

    def model_name(row):
        parts = row["id"].lower().split(".")
        return re.sub(r"(police|taxi|ambulance|firetruck|patrolcar|cop|[_-]|\d+$)", "", parts[-1])

    rows = []
    for a, b in combinations(report["blueprints"], 2):
        known = {a["id"], b["id"]} == {"vehicle.dodge.charger", "vehicle.dodgecop.charger"}
        if not known and (not model_name(a) or model_name(a) != model_name(b)):
            continue
        cards = []
        for row in (a, b):
            for angle in cfg["angles"]:
                stem = f"white_{angle}"
                assets = row.get("assets", {}).get(stem)
                if assets:
                    directory = root / row["id"]
                    with (
                        Image.open(directory / assets["rgb"]["path"]) as im,
                        Image.open(directory / assets["mask"]["path"]) as fg,
                    ):
                        cards.append(
                            (
                                row["id"] + " " + str(angle),
                                crop(np.array(im.convert("RGB")), np.asarray(fg) > 0),
                            )
                        )
        sheet = None
        if len(cards) == 2 * len(cfg["angles"]):
            sheet = f"family_{len(rows):02d}.jpg"
            contact_sheet(root / sheet, cards)
        rows.append(
            dict(blueprints=[a["id"], b["id"]], comparison=sheet, status="pending_visual_review")
        )
    atomic_json(root / "variant_review.json", rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["plan", "archive-check", "inventory", "probe"], required=True
    )
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--v1-root", type=Path, default=ROOT / "data/multicar_descent_orbit_v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    c = read_json(args.config)
    design = plan(c)
    if args.stage == "plan":
        print(json.dumps(design, ensure_ascii=False, indent=2))
        return
    if args.output:
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        (ROOT / "out").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="multicar_v2_" + args.stage + "_", dir=ROOT / "out"))
    print(f"Output: {root}", flush=True)
    atomic_json(root / "design.json", design)
    if args.stage == "archive-check":
        archive_inputs(args.v1_root, c, root)
        print("Verified 6 archived RGB/mask pairs; v1_cases.jpg. No live occluder test.")
        return

    import carla
    from capture import connect
    from dinoexp.search_capture import preflight

    base_path = ROOT / c["base_sensor_config"]
    cfg = read_json(base_path)["capture"]
    client, world, versions = connect(carla, cfg)
    report = dict(
        status="inventory",
        versions=versions,
        active_map=world.get_map().name,
        maps=sorted(client.get_available_maps()),
        blueprints=[],
        started=now(),
        config_sha256=sha256(args.config),
        camera_config_sha256=sha256(base_path),
        source_hashes={
            k: sha256(ROOT / k)
            for k in (
                "capture_multicar_v2.py",
                "dinoexp/v2_probe.py",
                "dinoexp/v2_render_checks.py",
            )
        },
    )
    atomic_json(
        root / "inventory.json",
        dict(
            report,
            blueprint_ids=sorted(b.id for b in world.get_blueprint_library().filter("vehicle.*")),
            spawn_points_on_loaded_map=len(world.get_map().get_spawn_points()),
        ),
    )
    if args.stage == "inventory":
        print(root / "inventory.json")
        return
    banner = {}
    try:
        if versions != [c["version"]] * 2:
            raise ValueError(f"expected CARLA {c['version']} client and server, got {versions}")
        with capture_lock(ROOT / "data"):
            report["idle"] = preflight(world, c["resource_probe"]["benchmark_map"])
            archive, frames = archive_inputs(args.v1_root, c, root)
            # Inventory is preserved even if a regression case fails on this installation.
            catalogue(carla, world, cfg, c["resource_probe"], root, report)
            report["variant_pairs"] = family_comparisons(root, report, c["resource_probe"])
            banner = banner_regression(carla, world, cfg, c, root, archive, frames)
            report["restored_idle"] = preflight(world, c["resource_probe"]["benchmark_map"])
            report["status"] = (
                "awaiting_manual_review" if banner["passed"] else "banner_gate_failed"
            )
    except BaseException as error:
        report.update(status="incomplete", error=f"{type(error).__name__}: {error}")
        if (root / "banner.json").is_file():
            banner = read_json(root / "banner.json")
        raise
    finally:
        report["finished"] = now()
        atomic_json(root / "resources.json", report)
        report_md(root, report, banner)
        print(root / "report.md", flush=True)
    if not banner["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
