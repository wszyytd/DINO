"""Matched no-motion and removal controls for the bounded Mine_01 camera experiment."""

from functools import partial

import numpy as np
from PIL import Image, ImageFilter

from .v2_pilot_sites import mine_camera_check_path
from .search_capture import save_png
from .search_episodes import instance_labels
from .v2_render_checks import difference


def treatments(wind, normal, short):
    if not np.isfinite(wind) or not 0 <= wind <= 100 or not 1 <= short < normal:
        raise ValueError("invalid wind or cadence contrast")
    winds = [("default", wind), ("calm", 0.0)] if wind else [("calm", 0.0)]
    return [
        dict(
            name=f"{label}_{pace}",
            wind=value,
            ticks=ticks,
            candidate=value == 0 and pace == "short",
        )
        for label, value in winds
        for pace, ticks in (("normal", normal), ("short", short))
    ]


def noise_path(path, center, candidate):
    hard = [
        r for r in mine_camera_check_path(path, center) if not r["state_id"].endswith("_repeat")
    ]
    if not candidate:
        return hard
    repeats = [dict(r, state_id=r["state_id"] + "_repeat") for r in reversed(hard)]
    extra = [r for r in path if r["stage"] == "high_probe" and r["state_id"] != "high_probe_001"]
    return hard + repeats + extra


def stationary_sequence(photo, pose, stem, first, mapping, tags, folder, root, ticks):
    """Three equal-cadence bursts with every actor stationary, then reuse the last as station RGB."""
    shot = partial(photo, warmup_ticks=ticks)
    image, raw, meta = first
    masks = instance_labels(raw, mapping, tags)[0]
    worst_iou = dict.fromkeys(masks, 1.0)
    before = save_png(root, folder / "static_start.png", image)
    frames = [meta["burst_frames"]]
    for i in range(1, 4):
        image, raw, meta = shot(pose, f"{stem}_still_{i}")
        frame_masks = instance_labels(raw, mapping, tags)[0]
        for uid, mask in masks.items():
            other = frame_masks[uid]
            iou = (mask & other).sum() / max(1, (mask | other).sum())
            worst_iou[uid] = min(worst_iou[uid], float(iou))
        frames.append(meta["burst_frames"])
        if i == 1:
            short = save_png(root, folder / "static_first.png", image)
    record = dict(start=before, short=short, frames=frames, min_mask_iou=worst_iou)
    return (image, raw, meta), record


def measure_row(row, root, *, photometry=False):
    """Compute all four P95s with identical filtering, separate from production eligibility."""
    static = row["stationary"]

    def read(asset):
        with Image.open(root / asset["path"]) as im:
            return np.asarray(im.convert("RGB").filter(ImageFilter.BoxBlur(1)))

    def middle(frames):
        return frames[len(frames) // 2]

    def low_high(a, b):
        return difference(read(a), read(b))

    first, last = static["frames"][0], static["frames"][-1]
    short_noise = low_high(static["start"], static["short"])
    stationary_noise = low_high(static["start"], row["median"])
    timeline = {row["median"]["path"]: last}
    out = []
    if photometry:
        with Image.open(root / row["image_path"]) as im:
            clipped = np.asarray(im.convert("RGB")).max(axis=2) >= 250
    for uid, obj in row["objects"].items():
        control, comparison = obj["occupied_control"], obj["comparison"]
        restored = comparison["restored"]
        end = obj["control_frames"][-1]
        elapsed = middle(end) - middle(timeline[control["path"]])
        timeline[restored["path"]] = end
        with Image.open(root / obj["raw_mask"]["path"]) as img:
            mask = np.asarray(img) > 0
        metrics = [
            short_noise,
            stationary_noise,
            low_high(control, restored),
            low_high(comparison["empty"], comparison["empty_repeat"]),
        ]
        quantiles = [float(np.percentile(d[mask], 95)) if mask.any() else None for d in metrics]
        out.append(
            dict(
                station=row["state_id"],
                stage=row["stage"],
                uid=uid,
                pose=row["camera_pose"],
                elevation=obj["elevation"],
                clean=obj["quality"]["eligible"],
                visibility=obj["visibility"]["status"],
                filter=obj["visibility"].get("filter", "none"),
                repeat_p95=obj["visibility"].get("repeat_p95"),
                static_short_ticks=middle(static["frames"][1]) - middle(first),
                static_matched_ticks=middle(last) - middle(first),
                removal_ticks=elapsed,
                mask_iou=static["min_mask_iou"][uid],
                static_short_p95=quantiles[0],
                static_matched_p95=quantiles[1],
                removal_p95=quantiles[2],
                empty_p95=quantiles[3],
            )
        )
        if photometry:
            out[-1]["foreground_clipped_fraction"] = (
                float(clipped[mask].mean()) if mask.any() else None
            )
    return out
