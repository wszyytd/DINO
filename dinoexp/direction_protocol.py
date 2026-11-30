"""Frozen clean-crop corpus, vehicle-frame labels and OSNet replay cohorts."""

import math

import numpy as np

from .core import checked_path
from .multicar_collection import root_hashes, validate_scene
from .osnet_slot_memory import FEATURE_DIM
from .osnet_stream_plan import photo_contract
from .readout_benchmark import padded
from .region_ab_data import read_json, sha
from .search_episodes import json_rows
from .view_direction_readout import body_direction

TRAIN = ("scene_03", "scene_04", "scene_05")
VAL = ("scene_01", "scene_07")
HIGH_DEG = 55
ARCHIVE = {
    "plan.json": "3ed86a85e7761bc7d6e18692ee6ec9ee4810f56a584d250a3f693f70d2e2638d",
    "features.npy": "6e324b696ee376074cb6082a67597d0c65afb884e001b9692fb0fc5d54c95f66",
    "questions.jsonl": "a4f55f0d1fea521b924c01bad1e8a94643655685991f5852da5e26174cf5aea5",
}


def angles(direction):
    x, y, z = direction
    return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))


def mirror_direction(direction):
    x, y, z = direction
    return [x, -y, z]


def read_archive(folder):
    for name, expected in ARCHIVE.items():
        if sha(folder / name) != expected:
            raise ValueError(f"formal OSNet archive differs: {name}")
    plan = read_json(folder / "plan.json")
    meta = read_json(folder / "features.json")
    keys = sorted(plan["samples"])
    if (
        meta["photo_sha256"] != photo_contract(plan)
        or meta["keys"] != keys
        or meta["file_sha256"] != ARCHIVE["features.npy"]
    ):
        raise ValueError("OSNet feature index differs from verified crops")
    vectors = np.load(folder / "features.npy", allow_pickle=False)
    if (
        vectors.dtype != np.float32
        or vectors.shape != (len(keys), FEATURE_DIM)
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("invalid OSNet feature bank")
    return plan, dict(zip(keys, vectors, strict=True))


def load_corpus(root, plan):
    manifest = read_json(root / "dataset_manifest.json")
    hashes = root_hashes(root)
    if (
        hashes != read_json(root / "dataset.sha256.json")
        or hashes["dataset_manifest.json"] != plan["dataset_sha256"]
    ):
        raise ValueError("dataset differs from the archived capture")
    cases = manifest["cases"]
    if sorted(c["scene_id"] for c in cases) != sorted(TRAIN + VAL):
        raise ValueError("expected exactly the five accepted backgrounds")
    split = read_json(root / "splits.json")
    cfg = manifest["config"]
    size = [cfg["capture"]["width"], cfg["capture"]["height"]]
    corpus, pixels, backgrounds = {}, set(), set()
    coverage = {}
    for case in sorted(cases, key=lambda c: c["scene_id"]):
        scene = case["scene_id"]
        expected = "train" if scene in TRAIN else "val"
        if (
            case["split"] != expected
            or split[case["group"]] != expected
            or case["group"] in backgrounds
        ):
            raise ValueError(f"split or background reuse: {scene}")
        backgrounds.add(case["group"])
        _, frame_hashes = validate_scene(root, case, cfg)
        if pixels & frame_hashes:
            raise ValueError("shared decoded source frame between scenes")
        pixels.update(frame_hashes)
        rows = json_rows(checked_path(root, case["path"]) / "frames.jsonl")
        samples = []
        for row in rows:
            frame = row["state_id"]
            for uid, obj in sorted(row["objects"].items()):
                quality = obj["quality"]
                if quality["quality_tier"] != "clean":
                    continue
                key = f"{frame}/{uid}"
                ray = body_direction(row["camera_pose"], obj["center"], obj["pose"])
                tight = quality["bbox_xyxy"]
                sample = dict(
                    key=key,
                    scene=scene,
                    split=expected,
                    group=case["group"],
                    identity=uid,
                    frame=frame,
                    stage=row["stage"],
                    image=row["image_path"],
                    rgb_sha256=row["rgb_sha256"],
                    size=size,
                    mask=obj["mask"],
                    tight=tight,
                    bbox=list(padded(tight, size, 0.04)),
                    azimuth=obj["azimuth"],
                    body_direction=ray,
                )
                if key in corpus:
                    raise ValueError(f"duplicate crop: {key}")
                corpus[key] = sample
                samples.append(sample)
        high = [s for s in samples if angles(s["body_direction"])[1] >= HIGH_DEG]
        coverage[scene] = dict(
            split=expected,
            group=case["group"],
            clean=len(samples),
            source_frames=len({s["frame"] for s in samples}),
            high=len(high),
            high_source_frames=len({s["frame"] for s in high}),
        )
    # Bind the direction head's inputs to the exact queries AND writes for the frozen appearance bank.
    stream_keys = {k for k, s in corpus.items() if s["scene"] == "scene_07"}
    if set(plan["samples"]) != stream_keys:
        raise ValueError("different scene_07 photos for direction and identity")
    for k, old in plan["samples"].items():
        s = corpus[k]
        if any(
            s[field] != old[field]
            for field in ("image", "mask", "rgb_sha256", "bbox", "tight", "identity", "azimuth")
        ) or not np.allclose(s["body_direction"], old["body_direction"], rtol=0, atol=1e-12):
            raise ValueError(f"direction crop differs from OSNet archive: {k}")
    if (sum(coverage[s]["clean"] for s in TRAIN), sum(coverage[s]["high"] for s in TRAIN)) != (
        515,
        48,
    ) or [(coverage[s]["clean"], coverage[s]["high"]) for s in VAL] != [(166, 15), (169, 15)]:
        raise ValueError(f"unexpected clean/high crop counts: {coverage}")
    return corpus, coverage


def replay_folds(plan):
    samples = plan["samples"]
    writes = plan["writes"]
    low = plan["query_ids"]

    def high(k):
        return angles(samples[k]["body_direction"])[1] >= HIGH_DEG

    if len(low) != 70 or any(map(high, low)):
        raise ValueError("expected the official 70 low probes")
    folds = [dict(cohort="low70", held=None, queries=low)]
    for frame in plan["natural"]:
        queries = [key for key in writes[frame].values() if high(key)]
        if queries:
            folds.append(dict(cohort="high15", held=frame, queries=queries))
    if len(folds) != 6 or sum(len(f["queries"]) for f in folds[1:]) != 15:
        raise ValueError("expected 15 high-elevation crops in five distinct source frames")
    for fold in folds:
        held_rgb = {samples[k]["rgb_sha256"] for k in fold["queries"]}
        other_rgb = {
            samples[k]["rgb_sha256"]
            for f, ws in writes.items()
            if f != fold["held"]
            for k in ws.values()
        }
        if other_rgb & held_rgb:
            raise ValueError("query frame leaks into memory")
    return folds
