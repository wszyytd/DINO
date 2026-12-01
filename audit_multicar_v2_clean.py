"""Explain a partial v2 Pilot's clean decisions without starting CARLA or editing the run."""

import argparse
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageFilter

from dinoexp.core import checked_path
from dinoexp.local_pairs import sha256
from dinoexp.multiscene_capture import read_json
from dinoexp.search_episodes import json_rows
from dinoexp.v2_render_checks import can_reuse_restored, contact_sheet, difference, visibility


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


def station_controls(root, row):
    full = pixels(root, row["median"])
    before, before_asset = full, row["median"]
    for uid, obj in sorted(
        row["objects"].items(), key=lambda pair: pair[1]["control_frames"][0][0]
    ):
        if (
            row.get("visibility_protocol") == "adjacent_restore_v1"
            and obj["occupied_control"] != before_asset
        ):
            raise ValueError(f"{uid}: adjacent control asset mismatch")
        comp = obj["comparison"]
        empty, restored, repeat = [
            pixels(root, comp[k]) for k in ("empty", "restored", "empty_repeat")
        ]
        mask = pixels(root, obj["raw_mask"]) > 0
        yield uid, obj, full, before, empty, restored, repeat, mask
        if can_reuse_restored(obj["visibility"]):
            before, before_asset = restored, comp["restored"]
        else:
            before, before_asset = full, row["median"]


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
        for uid, obj, full, before, empty, restored, repeat, mask in station_controls(root, row):
            saved = obj["visibility"]
            occupied = before if row.get("visibility_protocol") else full
            if "repeat_p95" in saved:
                parts = noise_parts(
                    (occupied, empty, restored, repeat), mask, saved.get("filter") == "box3"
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


def replay_adjacent(root, rows, cfg):
    """Shadow the new capture rule using archived images, including the original source RGB."""
    from dinoexp.v2_probe import crop

    rule = cfg["base"]["quality"]
    items, cards = [], []
    directory = Path(tempfile.mkdtemp(prefix="multicar_v2_adjacent_", dir=root.resolve().parent))
    print(f"Offline replay: {directory}", flush=True)
    for row in rows:
        stage = row["stage"]
        if stage not in STAGES:
            continue
        photo = pixels(root, dict(path=row["image_path"], sha256=row["rgb_sha256"]))
        for uid, obj, _full, before, empty, restored, repeat, mask in station_controls(root, row):
            raw, saved = obj["raw_quality"], obj["visibility"]
            if np.count_nonzero(mask) != raw["visible_pixels"]:
                raise ValueError(f"{row['state_id']}/{uid}: raw mask area mismatch")
            keep, qa = visibility(
                before, empty, restored, repeat, mask, cfg["v2"]["visibility"], source=photo
            )
            if saved.get("reason") == "removal or restore did not reproduce the mask and pose":
                keep[:] = False
                qa.update(status="inconclusive", reason=saved["reason"])
            floor = rule["min_pixels"][STAGES[stage]]
            count = int(keep.sum())
            blockers = other_blockers(raw, qa, rule["min_fill"])
            if raw["visible_pixels"] < floor:
                blockers.append("raw_px")
            if count < floor:
                blockers.append("confirmed_px")
            eligible = not blockers
            items.append(
                dict(
                    stage=stage,
                    frame=row["state_id"],
                    uid=uid,
                    visibility=qa,
                    old_status=saved["status"],
                    old_clean=obj["quality"]["eligible"],
                    clean=eligible,
                    raw_px=raw["visible_pixels"],
                    confirmed_px=count,
                    blockers=blockers,
                    azimuth=obj["azimuth"] % 360,
                    elevation=obj["elevation"],
                )
            )
            if mask.any() and raw["mask_fill_ratio"] < rule["min_fill"]:
                label = f"{row['state_id']} {uid} fill={raw['mask_fill_ratio']:.3f}"
                cards.append((label, crop(photo, mask).copy()))
        print(f"  {row['state_id']}", flush=True)
    summary = []
    for stage in STAGES:
        for uid in sorted({r["uid"] for r in items if r["stage"] == stage}):
            obs = [r for r in items if (r["stage"], r["uid"]) == (stage, uid)]
            hits = [r for r in obs if r["clean"]]
            gap = azimuth_gap(hits)
            summary.append(
                dict(
                    stage=stage,
                    uid=uid,
                    frames=len(obs),
                    old_clean=sum(r["old_clean"] for r in obs),
                    clean=len(hits),
                    visibility_passed=sum(r["visibility"]["status"] == "passed" for r in obs),
                    max_gap_deg=gap,
                    meets_coverage=coverage(hits, stage, len(obs), rule, cfg["pilot"]),
                    rescued=[r["frame"] for r in hits if not r["old_clean"]],
                    lost=[r["frame"] for r in obs if r["old_clean"] and not r["clean"]],
                )
            )
    if cards:
        contact_sheet(directory / "low_fill.jpg", cards)
    (directory / "replay.json").write_text(
        json.dumps(dict(summary=summary, observations=items), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print("stage car archived_clean replay_clean visibility_passed N max_gap_deg coverage")
    for s in summary:
        print(
            s["stage"],
            s["uid"],
            s["old_clean"],
            s["clean"],
            s["visibility_passed"],
            s["frames"],
            round(s["max_gap_deg"], 1),
            s["meets_coverage"],
        )
    return directory


def min_median(items, key):
    values = [r[key] for r in items if r[key] is not None]
    return f"{min(values):g}/{median(values):g}" if values else "—"


def azimuth_gap(hits):
    angles = sorted(r["azimuth"] % 360 for r in hits)
    if not angles:
        return 360
    return max(b - a for a, b in zip(angles, angles[1:] + [angles[0] + 360], strict=True))


def coverage(hits, stage, total, base, pilot):
    if stage == "cross_ref":
        return bool(hits)
    if stage == "high_probe":
        return sum(r["elevation"] >= 55 for r in hits) >= pilot["min_high_clean_per_car"]
    if not hits or len(hits) < total * base["min_clean_fraction"]:
        return False
    return stage == "descent" or azimuth_gap(hits) <= base["max_clean_gap_deg"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--replay-adjacent",
        action="store_true",
        help="recompute clean masks and per-car coverage from all saved controls into a new report",
    )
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
    if args.replay_adjacent:
        replay_adjacent(args.run, rows, cfg)
        if not args.rgb_stations:
            return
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
