"""Frozen scene_07 inputs, chronological writes and reusable OSNet foreground features."""

from collections import Counter
import math

import numpy as np

from .osnet_slot_memory import FEATURE_DIM, unit_rows
from .readout_benchmark import orbit_inventory, verify_assets
from .readout_scorers import OSNET_SHA256, osnet_crops
from .region_ab_data import digest_json, read_json, sha, write_json
from .search_episodes import json_rows
from .view_direction_readout import body_direction

REFERENCE = {
    "plan.json": "3be050022c6d04254b336ff6323471170bfa7fd6329fae6902a6b253b45a8701",
    "questions.json": "9f73493c0142840f5e680f7864c0410c98de199af364ae86719193ffca118d47",
    "run.json": "b3112515f7e3cad1e76762a9c1997eb9e252a7d843f8fad73c685fd734c6b173",
}


def make_stream_plan(data, reference, config):
    if any(sha(reference / k) != h for k, h in REFERENCE.items()):
        raise ValueError("expected the verified ylbhpm2o reference")
    prior = read_json(reference / "plan.json")
    ref_rows = read_json(reference / "questions.json")
    case, samples, probes, banks, poses = orbit_inventory(data)
    frames = json_rows(data / case["path"] / "frames.jsonl")
    writes = {}
    for frame in frames:
        fid = frame["state_id"]
        if frame["stage"] != "probe":
            writes[fid] = {}
        for uid, obj in frame["objects"].items():
            key = f"{fid}/{uid}"
            if key not in samples:
                continue
            s = samples[key]
            s["body_direction"] = body_direction(*poses[key])
            if key in prior["samples"]:
                old = prior["samples"][key]
                if any(
                    s[k] != old[k]
                    for k in ("image", "rgb_sha256", "mask", "tight", "identity", "azimuth")
                ) or not np.allclose(
                    s["body_direction"], old["body_direction"], rtol=0, atol=1e-12
                ):
                    raise ValueError(f"crop or geometry differs from archive: {key}")
            if fid in writes:
                q = obj["quality"]
                s["quality"] = math.sqrt(q["visible_pixels"]) * min(1.0, q["mask_fill_ratio"])
                if not math.isfinite(s["quality"]) or s["quality"] <= 0:
                    raise ValueError(f"invalid write quality: {key}")
                writes[fid][uid.rsplit(":", 1)[1]] = key
    natural = list(writes)
    expected_frames = [f"descent_{i:03}" for i in range(7)] + [f"orbit_{i:03}" for i in range(18)]
    truth = [car for _, car in probes]
    query_ids = [key for key, _ in probes]
    if (
        natural != expected_frames
        or len(set(query_ids)) != 70
        or Counter(truth) != dict(A=18, B=18, C=16, D=18)
        or [(r["query"], r["truth"]) for r in ref_rows] != probes
        or {c: len(b) for c, b in banks.items()} != prior["clean_writes"]
        or set(prior["samples"]) - samples.keys()
        or sha(data / "dataset_manifest.json") != prior["dataset_sha256"]
    ):
        raise ValueError("scene or query cohort differs from the frozen protocol")
    wkeys = {k for b in writes.values() for k in b.values()}
    if (
        wkeys != {k for b in banks.values() for k in b}
        or wkeys & set(query_ids)
        or {samples[k]["rgb_sha256"] for k in wkeys} & {samples[k]["rgb_sha256"] for k in query_ids}
    ):
        raise ValueError("write/probe streams differ or share an RGB")
    qdirs = np.array([samples[k]["body_direction"] for k in query_ids])
    for i, car in enumerate(prior["labels"]):
        keys = [cars[car] for cars in writes.values() if car in cars]
        dirs = unit_rows(np.array([samples[k]["body_direction"] for k in keys]))
        selected = [keys[j] for j in np.argmax(qdirs @ dirs.T, axis=1)]
        if selected != [r["spherical"]["gallery"][i]["sample"] for r in ref_rows]:
            raise ValueError(f"unlimited nearest_3d gallery differs for {car}")
    if (
        config["budgets"] != [4, 8]
        or len(config["tail_frames"]) != 8
        or not set(config["tail_frames"]) <= set(natural[-3:])
        or not 0 < config["ema_previous_weight"] < 1
        or not 0 < config["appearance_merge_cosine"] < 1
        or not 0 < config["view_merge_degrees"] < 180
    ):
        raise ValueError("invalid memory protocol")
    plan = dict(
        protocol="scene07_osnet_stream_v1",
        config=config,
        labels=prior["labels"],
        query_ids=query_ids,
        truth=truth,
        natural=natural,
        tail=config["tail_frames"],
        writes=writes,
        samples=samples,
        reference_sha256=REFERENCE,
        dataset_sha256=prior["dataset_sha256"],
        osnet_sha256=OSNET_SHA256,
    )
    verify_assets(data, plan)
    return plan, ref_rows


def photo_contract(plan):
    photos = {
        k: [s["image"], s["rgb_sha256"], s["mask"], s["tight"]] for k, s in plan["samples"].items()
    }
    return digest_json(
        dict(crop="tight_black_foreground_rgb208_v1", osnet=OSNET_SHA256, photos=photos)
    )


def feature_bank(plan, root, folder, *, embed=None, cache=None):
    keys = sorted(plan["samples"])
    contract = photo_contract(plan)
    if cache is None:
        vectors = np.stack(
            [embed(next(osnet_crops(root, plan["samples"][k], ("foreground",)))[1]) for k in keys]
        )
    else:
        meta = read_json(cache / "features.json")
        path = cache / "features.npy"
        if (
            meta["photo_sha256"] != contract
            or meta["keys"] != keys
            or meta["file_sha256"] != sha(path)
        ):
            raise ValueError("feature cache does not match verified photos or payload")
        vectors = np.load(path, allow_pickle=False)
    if (
        vectors.shape != (len(keys), FEATURE_DIM)
        or vectors.dtype != np.float32
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("expected finite L2-normalized float32 OSNet vectors")
    path = folder / "features.npy"
    np.save(path, vectors, allow_pickle=False)
    write_json(
        folder / "features.json", dict(keys=keys, photo_sha256=contract, file_sha256=sha(path))
    )
    return dict(zip(keys, vectors, strict=True))
