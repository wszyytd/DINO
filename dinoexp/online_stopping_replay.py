"""Five verified v1 scenes; replay the frozen policy with the visible candidate gallery."""

from dataclasses import dataclass, replace

import numpy as np

from .active_view_replay import Archive, replay
from .direction_protocol import TRAIN
from .five_scene_data import EXCLUDED, UNIFORM_RUN, read_cache
from .five_scene_readout import LABELS, fold_plan
from .multicar_descent_orbit import rotation
from .osnet_slot_memory import READS, unit_rows
from .region_ab_data import read_json, sha
from .search_episodes import json_rows


SCENES = (*TRAIN, "scene_07", "scene_01")
# Major pairs locked by the capture design, including standard and police Charger in 07.
TWINS = {"scene_03": "AD", "scene_04": "CD", "scene_05": "BC", "scene_07": "AC", "scene_01": "BC"}
CORE = ("direct_low_orbit", "active_weighted")
ROTATIONS = "direct_low_rotations"
CACHE_SHA = "25bf5e8cd8a7789dd721872f819244ea692f6112422d0446f1033ddd64956224"
DATA_SHA = "80ac06b45b50a5350081d87aea132688d5891925ff825690646795e4c26949bb"
FRAME_SHA = {
    "scene_01": "0d45cdca7c14e7c8f89c51a634b5c5247e32087580ca6d74c5c6ea824b55ec93",
    "scene_03": "8a4fa45f5cf7e70bdb73fb6be061efec48758d7fbe3378a40d06b04d54f1ed30",
    "scene_04": "3e8dc4dbe4a625a6146033a6f817c96bf2a8d99f79378d874b188c79c55b66aa",
    "scene_05": "6ed15348babbd6a699071e5725503e120178d5520b7522888bf154c64fc9951d",
    "scene_07": "fa020073ae718d1aaa079e71f464c48378ed8608b32e3a027c1cddca465d01db",
}


def load_inputs(data, cache, heads, cfg, encoder):
    if not (cache / "features.json").is_file():
        raise FileNotFoundError(
            f"Missing frozen cache {cache}/features.json; restore the server cache"
        )
    if sha(cache / "features.json") != CACHE_SHA or sha(heads / "run.json") != UNIFORM_RUN:
        raise ValueError("expected formal clean847 cache and uniform direction archive")
    if sha(data / "dataset_manifest.json") != DATA_SHA or cfg["view_merge_degrees"] != 22.5:
        raise ValueError("dataset or frozen 3d_fuse merge threshold changed")
    head_sha = read_json(heads / "run.json")["heads"]["uniform"]["artifacts_sha256"]
    predictions_file = heads / "uniform/predictions.json"
    if sha(predictions_file) != head_sha["predictions.json"]:
        raise ValueError("uniform prediction archive changed")
    samples = read_json(cache / "features.json")["observations"]
    predicted = {
        r["key"]: r["predicted_direction"]
        for r in read_json(predictions_file)
        if r["key"] not in EXCLUDED
    }
    vectors, uniform = read_cache(cache, samples, predicted)
    cases = {c["scene_id"]: c for c in read_json(data / "dataset_manifest.json")["cases"]}
    scenes = {}
    for scene in SCENES:
        case = cases[scene]
        path = data / case["path"] / "frames.jsonl"
        if sha(path) != FRAME_SHA[scene]:
            raise ValueError(f"{scene}: camera poses differ from v1")
        sub = {k: s for k, s in samples.items() if s["scene"] == scene}
        stream = fold_plan(sub, cfg)["natural25"]
        frames, queries = stream["writes"], stream["queries"]
        rows = {r["state_id"]: r for r in json_rows(path)}
        xyz = np.array([rows[f]["camera_pose"][:3] for f in frames])
        objects = [rows[frames[0]]["objects"][f"{scene}:{c}"] for c in LABELS]
        world = unit_rows(xyz[:, None, :] - np.array([o["center"] for o in objects]))
        truth = {k: s["body_direction"] for k, s in sub.items()}
        # Only calibration scenes expose oracle station rays to the replay.
        oracle = None
        if scene in TRAIN:
            oracle = np.einsum(
                "fci,cij->fcj", world, np.stack([rotation(o["pose"]) for o in objects])
            )
        observations = []
        for i, f in enumerate(frames):
            observed = []
            for j, c in enumerate(LABELS):
                k = f"{f}/{scene}:{c}"
                if k in sub:
                    if oracle is not None and not np.allclose(oracle[i, j], truth[k], atol=1e-9):
                        raise ValueError(f"body-frame mismatch: {k}")
                    observed.append((j, k, sub[k]["quality"]))
            observations.append(observed)
        if len(observations[0]) != len(LABELS):
            raise ValueError(f"{scene}: incomplete starting gallery")
        dirs = {"truth": truth} if scene in TRAIN else {"uniform": {k: uniform[k] for k in sub}}
        scenes[scene] = Archive(
            frames,
            list(LABELS),
            queries,
            np.array([LABELS.index(sub[k]["identity"].split(":")[-1]) for k in queries]),
            xyz,
            world,
            oracle,
            observations,
            {k: vectors[encoder][k] for k in sub},
            dirs,
            cfg,
        )
    return scenes


@dataclass
class Trace:
    scene: str
    mode: str
    strategy: str
    trial: int
    queries: list
    truth: np.ndarray
    absent: np.ndarray
    routes: np.ndarray
    meters: np.ndarray
    scores: np.ndarray  # episode x step x global A..D; -inf for omitted candidates
    gaps: np.ndarray  # degrees, +inf for omitted candidates

    @property
    def twin(self):
        return np.isin(self.truth, [LABELS.index(c) for c in TWINS[self.scene]])


def gallery(scene, queries, kept):
    # The evaluator chooses the cohort. The policy receives only the remaining cars'
    # observations and geometry, no per-query target ID, missing-car slot or twin flag.
    remap = {old: new for new, old in enumerate(kept)}
    observations = [
        [(remap[c], k, q) for c, k, q in frame if c in remap] for frame in scene.observations
    ]
    oracle = None if scene.oracle_rays is None else scene.oracle_rays[:, kept]
    return replace(
        scene,
        queries=queries,
        truth=None,
        labels=[scene.labels[c] for c in kept],
        world_rays=scene.world_rays[:, kept],
        oracle_rays=oracle,
        observations=observations,
    )


def make_trace(name, scene, strategy, trial=0):
    head = "truth" if name in TRAIN else "uniform"
    planner = "truth" if name in TRAIN else "predicted"
    n, steps = len(scene.queries), len(scene.frames)
    routes = np.empty((2 * n, steps), np.uint8)
    meters = np.empty((2 * n, steps))
    scores = np.full((2 * n, steps, len(LABELS)), -np.inf, np.float32)
    gaps = np.full(scores.shape, np.inf, np.float64)
    for omitted in [None, *range(len(LABELS))]:
        idx = np.arange(n) if omitted is None else np.flatnonzero(scene.truth == omitted)
        if not len(idx):
            continue
        kept = [i for i in range(len(LABELS)) if i != omitted]
        view = gallery(scene, [scene.queries[i] for i in idx], kept)
        rt, mt, sc, gp = replay(view, head, planner, strategy, trial, with_gaps=True)
        dest = idx if omitted is None else idx + n
        routes[dest], meters[dest] = rt, mt
        for local, c in enumerate(kept):
            scores[dest, :, c] = sc[:, :, READS.index("max_cosine"), local]
            gaps[dest, :, c] = gp[:, :, local]
    return Trace(
        name,
        "true/true" if name in TRAIN else "pred/pred",
        strategy,
        trial,
        scene.queries * 2,
        np.tile(scene.truth, 2),
        np.arange(2 * n) >= n,
        routes,
        meters,
        scores,
        gaps,
    )
