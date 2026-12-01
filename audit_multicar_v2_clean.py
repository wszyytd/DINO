"""Explain a partial v2 Pilot's clean decisions without starting CARLA or editing the run."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageFilter

from dinoexp.core import checked_path
from dinoexp.local_pairs import sha256
from dinoexp.multiscene_capture import read_json
from dinoexp.search_episodes import json_rows
from dinoexp.v2_render_checks import difference, visibility


STAGES = {
    "descent": "descent",
    "orbit": "orbit",
    "low_probe": "probe",
    "high_probe": "descent",
    "cross_ref": "probe",
}


def other_blockers(raw, audit, min_fill):
    reasons = []
    if not raw["visible_pixels"]:
        reasons.append("absent")
    if raw["touches_boundary"] or raw["projected_in_frame_ratio"] < 1 - 1e-9:
        reasons.append("edge")
    if raw["mask_fill_ratio"] < min_fill:
        reasons.append("fill")
    if audit["status"] != "passed":
        reasons.append(audit["status"])
    return reasons


def groups(rows, rule):
    grouped = defaultdict(list)
    seen = set()
    for row in rows:
        stage, frame = row["stage"], row["state_id"]
        if frame in seen:
            raise ValueError(f"duplicate frame {frame}")
        seen.add(frame)
        if stage == "absent_ref":  # Donor references use their own identity registry.
            continue
        floor = rule["min_pixels"][STAGES[stage]]
        for uid, obj in row["objects"].items():
            raw, final, audit = obj["raw_quality"], obj["quality"], obj["visibility"]
            pixels = raw["visible_pixels"]
            confirmed = final["confirmed_pixels"]
            reasons = other_blockers(raw, audit, rule["min_fill"])
            size = []
            if pixels < floor:
                size.append("raw_px")
            if confirmed < floor:
                size.append("confirmed_px")
            if not 0 <= confirmed <= pixels or (not (reasons or size)) != final["eligible"]:
                raise ValueError(f"{frame}/{uid}: replay differs from archived eligibility or area")
            grouped[stage, uid].append(
                dict(
                    frame=frame,
                    raw=pixels,
                    confirmed=confirmed,
                    fill=raw["mask_fill_ratio"],
                    unknown=audit.get("unconfirmed_fraction"),
                    status=audit["status"],
                    detail=audit.get("reason"),
                    other=reasons,
                    reasons=reasons + size,
                    azimuth=obj["azimuth"] % 360,
                    elevation=obj["elevation"],
                )
            )
    if not grouped:
        raise ValueError("no main or cross-reference observations")
    return grouped


def pixels(root, asset):
    path = checked_path(root, asset["path"])
    if sha256(path) != asset["sha256"]:
        raise ValueError(f"{path}: image hash changed")
    with Image.open(path) as image:
        return np.array(image)


def verify_masks(root, rows):
    for row in rows:
        for uid, obj in row["objects"].items():
            for key, expected in (
                ("raw_mask", obj["raw_quality"]["visible_pixels"]),
                ("mask", obj["quality"]["confirmed_pixels"]),
            ):
                if np.count_nonzero(pixels(root, obj[key])) != expected:
                    raise ValueError(f"{row['state_id']}/{uid}/{key}: pixel count changed")


def noise_parts(images, mask, filtered):
    if filtered:
        images = [np.asarray(Image.fromarray(im).filter(ImageFilter.BoxBlur(1))) for im in images]
    full, empty, restored, repeat = images
    occupied_noise = difference(full, restored)[mask]
    empty_noise = difference(empty, repeat)[mask]
    return [
        float(np.percentile(n, 95))
        for n in (occupied_noise, empty_noise, np.maximum(occupied_noise, empty_noise))
    ]


def rgb_comparisons(root, rows, station_ids, cfg):
    by_id = {row["state_id"]: row for row in rows}
    missing = set(station_ids) - by_id.keys()
    if missing:
        raise ValueError(f"unknown RGB stations: {sorted(missing)}")
    print("\nRGB diagnostic only. Adjacent baseline uses the preceding car's restored image.")
    print(
        "station car occupied_pair_p95 empty_pair_p95 combined_p95 adjacent_repeat_p95 adjacent_status"
    )
    for station in station_ids:
        row = by_id[station]
        full = pixels(root, row["median"])
        before = full
        # JSON object key order is not a capture-order guarantee.
        objects = sorted(row["objects"].items(), key=lambda item: item[1]["control_frames"][0][0])
        for uid, obj in objects:
            comp, saved = obj["comparison"], obj["visibility"]
            empty, restored, repeat = [
                pixels(root, comp[k]) for k in ("empty", "restored", "empty_repeat")
            ]
            mask = pixels(root, obj["raw_mask"]) > 0
            if "repeat_p95" in saved:
                parts = noise_parts(
                    (full, empty, restored, repeat), mask, saved.get("filter") == "box3"
                )
                if not math.isclose(parts[-1], saved["repeat_p95"], abs_tol=1e-6):
                    raise ValueError(f"{station}/{uid}: archived repeat noise differs")
                adjacent = {}
                if before is not None and not saved.get("reason"):
                    _, adjacent = visibility(before, empty, restored, repeat, mask, cfg)
                print(
                    station,
                    uid,
                    *(f"{v:.2f}" for v in parts),
                    adjacent.get("repeat_p95", "—"),
                    adjacent.get("status", "unavailable"),
                )
            before = None if saved.get("reason") else restored


def min_median(items, key):
    values = [r[key] for r in items if r[key] is not None]
    return f"{min(values):g}/{median(values):g}" if values else "—"


def coverage(hits, stage, total, base, pilot):
    if stage == "cross_ref":
        return bool(hits)
    if stage == "high_probe":
        return sum(r["elevation"] >= 55 for r in hits) >= pilot["min_high_clean_per_car"]
    if not hits or len(hits) < total * base["min_clean_fraction"]:
        return False
    angles = sorted(r["azimuth"] for r in hits)
    gap = max(b - a for a, b in zip(angles, angles[1:] + [angles[0] + 360], strict=True))
    return stage == "descent" or gap <= base["max_clean_gap_deg"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scene", choices=("v2_09", "v2_01"), default="v2_09")
    parser.add_argument(
        "--frames", type=Path, help="explicit frames.jsonl for a metadata-only copy"
    )
    parser.add_argument(
        "--rgb-stations",
        nargs="+",
        metavar="STATION",
        help="split repeat noise and compare adjacent controls on archived PNGs",
    )
    parser.add_argument(
        "--verify-masks", action="store_true", help="hash and count saved mask PNGs"
    )
    args = parser.parse_args()
    cfg = read_json(args.run / "configuration.json")
    rule = cfg["base"]["quality"]
    rows = json_rows(args.frames or args.run / args.scene / "frames.jsonl")
    if any(row["scene_id"] != args.scene for row in rows):
        parser.error(f"frame scene differs from {args.scene}")
    grouped = groups(rows, rule)
    if args.verify_masks:
        verify_masks(args.run, rows)
    for name, key in (("paint.json", "chosen"), ("v2_09_survey.json", "separation_m")):
        path = args.run / name
        if path.exists():
            print(f"{key} = {read_json(path).get(key)}")
    print("Values are min/median. P/R/I = passed/rejected/inconclusive.")
    print("Replay columns give clean counts with only the pixel floor changed.")
    print("A * means that this car meets the stage count/angle criteria on the supplied frames.")
    print("1px is a mathematical ceiling. Eligibility uses the saved visibility decisions.")
    print("stage car N raw_px confirmed_px fill unconfirmed(valid/N) P/R/I original 75% 50% 1px")
    details = []
    for stage in STAGES:
        floor = rule["min_pixels"][STAGES[stage]]
        for (_, uid), items in sorted((k, v) for k, v in grouped.items() if k[0] == stage):
            status = Counter(r["status"] for r in items)
            counts = []
            for limit in (floor, math.ceil(floor * 0.75), math.ceil(floor * 0.5), 1):
                hits = [
                    r for r in items if not r["other"] and min(r["raw"], r["confirmed"]) >= limit
                ]
                ok = coverage(hits, stage, len(items), rule, cfg["pilot"])
                counts.append(f"{len(hits)}{'*' if ok else ''}")
            valid = sum(r["unknown"] is not None for r in items)
            status_counts = "/".join(str(status[k]) for k in ("passed", "rejected", "inconclusive"))
            print(
                stage,
                uid,
                len(items),
                *(min_median(items, k) for k in ("raw", "confirmed", "fill")),
                f"{min_median(items, 'unknown')}({valid}/{len(items)})",
                status_counts,
                *counts,
            )
            failures = Counter("+".join(r["reasons"]) for r in items if r["reasons"])
            controls = Counter(r["detail"] for r in items if r["detail"])
            pixel_only = [
                r["frame"] for r in items if r["reasons"] and not r["other"] and r["confirmed"]
            ]
            details.append(
                dict(
                    stage=stage,
                    car=uid,
                    pixel_floor=floor,
                    failed=dict(failures),
                    control_reasons=dict(controls),
                    pixel_only_frames=pixel_only,
                )
            )
    print("\nExclusive failure combinations and frames blocked only by area:")
    for detail in details:
        print(json.dumps(detail, ensure_ascii=False))
    if args.rgb_stations:
        rgb_comparisons(args.run, rows, args.rgb_stations, cfg["v2"]["visibility"])


if __name__ == "__main__":
    main()
