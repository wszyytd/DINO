"""Build directed view labels from the full accepted multiscene grids."""

import json
import math
from collections import Counter

from .core import checked_path
from .region_ab_data import read_json, sha
from .region_geometry import clip_box


LOCATION64_MODELS = {
    "pair0_location1_refA": {"A": "Charger", "B": "Lincoln"},
    "pair1_location1_refA": {"A": "Charger", "B": "Charger"},
    "pair2_location1_refA": {"A": "Lincoln", "B": "Lincoln"},
}


def relative_azimuth(camera, center, yaw):
    dx, dy = camera[0] - center[0], camera[1] - center[1]
    if not all(map(math.isfinite, (dx, dy, yaw))) or (dx == 0 and dy == 0):
        raise ValueError("need a finite, nonzero horizontal camera offset")
    return (math.degrees(math.atan2(dy, dx)) - yaw + 180) % 360 - 180


def _read_states(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"missing or empty state records: {path}")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            row = json.loads(line)
            state = row["state_id"]
            if state in rows:
                raise ValueError(f"duplicate state {state}: {path}")
            rows[state] = row
    return rows


def _scene_samples(root, case, expected_frames, min_pixels):
    directory = checked_path(root, case["path"])
    scene = read_json(directory / "scene.json")
    frames = _read_states(directory / "frames.jsonl")
    audit = _read_states(directory / "audit/observations.jsonl")
    scene_id = case["scene_id"]
    if len(frames) != expected_frames or frames.keys() != audit.keys():
        raise ValueError(f"{scene_id}: frame and audit records must cover the full grid")
    cars = scene["objects"]
    samples, filters = [], Counter()
    for state, row in frames.items():
        if row["scene_id"] != scene_id or row["objects"].keys() != cars.keys():
            raise ValueError(f"{scene_id}/{state}: frame and scene objects differ")
        if row["annotation_validity"] != "valid":
            filters["invalid_annotation"] += len(cars)
            continue
        rgb = audit[state]["rgb"]
        size = [rgb["width"], rgb["height"]]
        for uid, obj in row["objects"].items():
            quality = obj["quality"]
            if not obj["mask"]:
                filters["missing_mask"] += 1
                continue
            if quality["touches_boundary"]:
                filters["touches_boundary"] += 1
                continue
            if quality["visible_pixels"] < min_pixels:
                filters["too_few_visible_pixels"] += 1
                continue
            x0, y0, x1, y1 = quality["bbox_xyxy"]
            dx, dy = .04 * (x1 - x0), .04 * (y1 - y0)
            bbox = clip_box((x0 - dx, y0 - dy, x1 + dx, y1 + dy), size)
            if bbox is None:
                raise ValueError(f"{scene_id}/{state}/{uid}: empty vehicle crop")
            car = cars[uid]
            samples.append(dict(scene=scene_id, frame=state, identity=uid,
                                blueprint=car["blueprint"], background=case["group"],
                                image=row["image_path"], rgb_sha256=rgb["file_sha256"],
                                size=size, bbox=bbox, mask=obj["mask"],
                                azimuth=relative_azimuth(rgb["pose"], car["center"], car["pose"][4])))
    if not samples:
        raise ValueError(f"{scene_id}: no usable vehicle crops")
    ensure_images_available(root, samples)
    counts = dict(scene=scene_id, split=case["split"], background=case["group"], frames=len(frames),
                  eligible=len(samples), eligible_frames=len({s["frame"] for s in samples}),
                  filters=dict(filters))
    return samples, counts


def ensure_images_available(root, samples):
    paths = {path for sample in samples for path in (sample["image"], sample["mask"]["path"])}
    missing = []
    for name in sorted(paths):
        path = checked_path(root, name)
        if not path.is_file() or not path.stat().st_size:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"{len(missing)} eligible RGB or mask files missing/empty, first: {missing[0]}")


def grid_samples(root, min_pixels, *, allow_incomplete_val=False):
    manifest = read_json(root / "dataset_manifest.json")
    if manifest["schema"] != "multiscene_roundtrip_collection_v1" or manifest["status"] != "complete":
        raise ValueError("expected an accepted multiscene capture manifest")
    if min_pixels < 1:
        raise ValueError("min_pixels must be positive")
    expected_frames = manifest["config"]["grid"]["size"] ** 2 * 8
    splits = {"train": [], "val": []}
    backgrounds = {"train": set(), "val": set()}
    scenes, coverage = set(), []
    for case in manifest["cases"]:
        split, scene = case["split"], case["scene_id"]
        if split not in splits or scene in scenes:
            raise ValueError(f"invalid split or duplicate filtered scene: {split}/{scene}")
        if case["group"] in backgrounds["val" if split == "train" else "train"]:
            raise ValueError(f"background occurs in training and validation: {case['group']}")
        scenes.add(scene)
        backgrounds[split].add(case["group"])
        try:
            samples, counts = _scene_samples(root, case, expected_frames, min_pixels)
        except FileNotFoundError as exc:
            if split != "val" or not allow_incomplete_val:
                raise FileNotFoundError(f"{scene}: {exc}") from exc
            coverage.append(dict(scene=scene, split=split, background=case["group"], excluded=str(exc)))
            continue
        splits[split].extend(samples)
        coverage.append(counts)
    if not all(splits.values()):
        raise ValueError("need usable samples in both multiscene splits")
    return splits, coverage


def location64_samples(root):
    manifest_path = root / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    plan = read_json(root / "plan.json")
    if (manifest["schema"] != "fixed_height_auto_cutouts_v1" or manifest["status"] != "complete"
            or plan["dataset_sha256"] != sha(manifest_path)):
        raise ValueError("expected the matching automatic cutouts and plan from experiment 8")
    samples, seen = [], set()
    for route in plan["routes"]:
        if route["group"] != "spawn-64":
            continue
        scene = route["id"]
        if route["split"] != "val" or scene not in LOCATION64_MODELS or scene in seen:
            raise ValueError(f"unexpected location 64 route: {scene}")
        seen.add(scene)
        for sample in route["samples"].values():
            car = sample["identity"].rsplit(":", 1)[-1]
            if not sample["mask"] or car not in LOCATION64_MODELS[scene]:
                raise ValueError(f"unlabeled location 64 crop: {sample['image']}")
            samples.append(dict(sample, scene=scene, vehicle_model=LOCATION64_MODELS[scene][car]))
    if seen != LOCATION64_MODELS.keys():
        raise ValueError("need all three location 64 pairs")
    return samples
