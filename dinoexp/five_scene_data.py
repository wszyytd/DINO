"""Verified v1 observation inventory and portable frozen feature cache."""

from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .direction_protocol import TRAIN, VAL, load_corpus, read_archive
from .readout_scorers import OSNET_SHA256, osnet_crops
from .region_ab_data import digest_json, read_json, sha, write_json
from .search_episodes import json_rows

EXCLUDED = frozenset(("orbit_008/scene_07:A", "probe_007/scene_07:B", "probe_008/scene_07:A"))
UNIFORM_RUN = "b3407959b7f7e87b4038dffd5c0c758bd69fc164b1d4a30ec8768b684d27010e"
CACHE_VERSION = "v1_clean847_tight_osnet_padded_dino12_mean_grid_fp16_v1"


def filter_corpus(samples):
    if not EXCLUDED <= samples.keys():
        raise ValueError("missing one of the three known banner observations")
    return {k: s for k, s in sorted(samples.items()) if k not in EXCLUDED}


def inventory(data, archive, direction_run):
    plan, archived = read_archive(archive)
    corpus, _ = load_corpus(data, plan)
    samples = filter_corpus(corpus)
    manifest = read_json(data / "dataset_manifest.json")
    for case in manifest["cases"]:
        for frame in json_rows(data / case["path"] / "frames.jsonl"):
            for uid, obj in frame["objects"].items():
                key = f"{frame['state_id']}/{uid}"
                if key in samples:
                    q = obj["quality"]
                    samples[key]["quality"] = math.sqrt(q["visible_pixels"]) * min(
                        1.0, q["mask_fill_ratio"]
                    )
    if sha(direction_run / "run.json") != UNIFORM_RUN:
        raise ValueError("unexpected uniform direction run")
    source = read_json(direction_run / "run.json")
    files = source["heads"]["uniform"]["artifacts_sha256"]
    for name in ("last.pt", "predictions.json", "questions.jsonl"):
        if sha(direction_run / "uniform" / name) != files[name]:
            raise ValueError(f"uniform archive differs: {name}")
    predicted = {}
    for r in read_json(direction_run / "uniform/predictions.json"):
        k = r["key"]
        if k in EXCLUDED:
            continue
        s = samples[k]
        ray = r["predicted_direction"]
        if (
            s["scene"] not in VAL
            or r["rgb_sha256"] != s["rgb_sha256"]
            or r["body_direction"] != s["body_direction"]
            or k in predicted
            or np.shape(ray) != (3,)
            or not np.isclose(np.linalg.norm(ray), 1)
        ):
            raise ValueError(f"uniform direction/photo mismatch: {k}")
        predicted[k] = ray
    counts = Counter(s["scene"] for s in samples.values())
    probes = Counter(s["scene"] for s in samples.values() if s["stage"] == "probe")
    if (
        [counts[s] for s in (*TRAIN, "scene_07", "scene_01")] != [172, 172, 171, 166, 166]
        or [probes[s] for s in (*TRAIN, "scene_07", "scene_01")] != [72, 72, 72, 68, 69]
        or set(predicted) != {k for k, s in samples.items() if s["scene"] in VAL}
    ):
        raise ValueError(f"unexpected five-scene inventory: {counts}, {probes}")
    return samples, predicted, archived, plan["config"], source


def cache_contract(samples, predicted):
    return digest_json(
        dict(
            version=CACHE_VERSION,
            samples=samples,
            predicted=predicted,
            uniform_run=UNIFORM_RUN,
            osnet=OSNET_SHA256,
        )
    )


def extract(folder, samples, predicted, archived, runtime, embed, data, batch):
    import torch
    from .dense_views import prepare_reference
    from .memory_retention import open_crop
    from .routing_foreground import keys_from_sample

    keys = sorted(samples)
    osnet = np.empty((len(keys), 512), np.float32)
    mean = np.empty((len(keys), 768), np.float32)
    grid = np.empty((len(keys), 16, 768), np.float16)
    size = runtime.cfg["image_size"]
    runtime.view_batch = batch
    with torch.inference_mode():
        for start in range(0, len(keys), batch):
            chunk = keys[start : start + batch]
            photos = []
            for i, k in enumerate(chunk, start):
                s = samples[k]
                if k in archived:
                    osnet[i] = archived[k]
                else:
                    osnet[i] = embed(next(osnet_crops(data, s, ("foreground",)))[1])
                photos.append(prepare_reference(open_crop(data, s, foreground=True), size)[0])
            for i, (k, raw) in enumerate(zip(chunk, runtime.raw(photos), strict=True), start):
                desc = keys_from_sample(runtime, data, samples[k], runtime.tensor(raw))
                mean[i] = desc["foreground_mean"].cpu().numpy()
                grid[i] = desc["foreground_grid"].half().cpu().numpy()
            if start // batch % 25 == 0:
                print(f"Cached {start + len(chunk)}/{len(keys)} crops", flush=True)
    arrays = dict(
        osnet=osnet,
        dino_mean=mean,
        dino_grid=grid,
        uniform=np.asarray([predicted[k] for k in sorted(predicted)], dtype=np.float64),
    )
    for name, a in arrays.items():
        np.save(folder / (name + ".npy"), a, allow_pickle=False)


def read_cache(folder, samples, predicted):
    keys, val_keys = sorted(samples), sorted(predicted)
    meta = read_json(folder / "features.json")
    shapes = dict(
        osnet=(len(keys), 512),
        dino_mean=(len(keys), 768),
        dino_grid=(len(keys), 16, 768),
        uniform=(len(val_keys), 3),
    )
    if (
        meta["contract"] != cache_contract(samples, predicted)
        or meta["observations"] != samples
        or meta["keys"] != keys
        or meta["uniform_keys"] != val_keys
        or set(meta["files"]) != set(shapes)
    ):
        raise ValueError("feature cache inventory mismatch")
    arrays = {}
    for name, shape in shapes.items():
        path = folder / (name + ".npy")
        if sha(path) != meta["files"][name]:
            raise ValueError(f"feature cache payload hash mismatch: {name}")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        dtype = {"uniform": np.float64, "dino_grid": np.float16}.get(name, np.float32)
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"invalid feature tensor: {name}")
        norms = np.linalg.norm(a.astype(np.float32), axis=-1)
        ok = np.isclose(norms, 1, atol=0.001 if name == "dino_grid" else 1e-5, rtol=0)
        if name == "dino_grid":
            ok |= norms == 0
            if not (norms > 0).any(axis=1).all():
                raise ValueError("empty foreground grid")
        if not ok.all():
            raise ValueError(f"invalid vector lengths: {name}")
        arrays[name] = a
    if not np.array_equal(arrays["uniform"], [predicted[k] for k in val_keys]):
        raise ValueError("cached uniform predictions differ from archived head")
    return (
        {n: dict(zip(keys, arrays[n], strict=True)) for n in ("osnet", "dino_mean")},
        dict(zip(val_keys, arrays["uniform"], strict=True)),
    )


def ensure_cache(args, samples, predicted, archived, source):
    if not args.cache.exists():
        from run_experiment8_readout_benchmark import frozen_scorers

        args.cache.parent.mkdir(parents=True, exist_ok=True)
        runtime, embed, versions = frozen_scorers(args, source)
        if runtime.cfg != source["feature_config"]:
            raise ValueError("DINO preprocessing differs from archived direction head")
        with TemporaryDirectory(dir=args.cache.parent, prefix="five_scene_build_") as tmp:
            build = Path(tmp) / "features"
            build.mkdir()
            extract(
                build, samples, predicted, archived, runtime, embed, args.data, args.encode_batch
            )
            write_json(
                build / "features.json",
                dict(
                    version=CACHE_VERSION,
                    versions=versions,
                    observations=samples,
                    dino_preprocessing=runtime.cfg,
                    contract=cache_contract(samples, predicted),
                    keys=sorted(samples),
                    uniform_keys=sorted(predicted),
                    uniform_head_sha256=source["heads"]["uniform"]["artifacts_sha256"]["last.pt"],
                    files={p.stem: sha(p) for p in build.glob("*.npy")},
                ),
            )
            read_cache(build, samples, predicted)
            try:
                build.rename(args.cache)
            except OSError:
                if not args.cache.is_dir():
                    raise
    return read_cache(args.cache, samples, predicted)
