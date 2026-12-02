"""Replay discrete, fixed scene_07 photos. A planner only receives public geometry and visited slots."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .direction_protocol import angles, read_archive
from .multicar_descent_orbit import rotation
from .osnet_slot_memory import CarMemory, READS, unit_rows
from .region_ab_data import read_json, sha
from .search_episodes import json_rows

RUN_SHA = "b3407959b7f7e87b4038dffd5c0c758bd69fc164b1d4a30ec8768b684d27010e"
FRAME_SHA = "fa020073ae718d1aaa079e71f464c48378ed8608b32e3a027c1cddca465d01db"
TEMPERATURE = 0.1
SEEDS = tuple(range(10))


@dataclass
class Archive:
    frames: list
    labels: list
    queries: list
    truth: np.ndarray
    xyz: np.ndarray
    world_rays: np.ndarray
    oracle_rays: np.ndarray
    observations: list
    features: dict
    directions: dict
    config: dict


def load_inputs(data, cache, heads):
    plan, features = read_archive(cache)
    if sha(heads / "run.json") != RUN_SHA:
        raise ValueError("expected formal direction run 394fk9_c")
    run = read_json(heads / "run.json")
    if run["status"] != "complete" or sha(data / "dataset_manifest.json") != plan["dataset_sha256"]:
        raise ValueError("incomplete run or different dataset")
    keys = plan["samples"]
    dirs = {"truth": {k: s["body_direction"] for k, s in keys.items()}}
    for head, meta in run["heads"].items():
        path = heads / head / "predictions.json"
        if sha(path) != meta["artifacts_sha256"]["predictions.json"]:
            raise ValueError("prediction hash mismatch")
        dirs[head] = {
            r["key"]: r["predicted_direction"] for r in read_json(path) if r["scene"] == "scene_07"
        }
        if dirs[head].keys() != keys.keys() or not np.allclose(
            np.linalg.norm(list(dirs[head].values()), axis=1), 1
        ):
            raise ValueError("invalid direction keys or predictions")
    (case,) = [
        c for c in read_json(data / "dataset_manifest.json")["cases"] if c["scene_id"] == "scene_07"
    ]
    fp = data / case["path"] / "frames.jsonl"
    if sha(fp) != FRAME_SHA:
        raise ValueError("unexpected scene_07 camera geometry")
    rows = {r["state_id"]: r for r in json_rows(fp)}
    frames, labels = plan["natural"], plan["labels"]
    xyz = np.array([rows[f]["camera_pose"][:3] for f in frames])
    first = [rows[frames[0]]["objects"][f"scene_07:{c}"] for c in labels]
    centers = np.array([o["center"] for o in first])
    world = unit_rows(xyz[:, None, :] - centers)
    oracle = np.einsum("fci,cij->fcj", world, np.stack([rotation(o["pose"]) for o in first]))
    observations = []
    for i, f in enumerate(frames):
        observed = []
        for car, k in plan["writes"][f].items():
            c = labels.index(car)
            if not np.allclose(oracle[i, c], dirs["truth"][k], atol=1e-10, rtol=0):
                raise ValueError("body frame differs from archive")
            observed.append((c, k, keys[k]["quality"]))
        observations.append(observed)
    return Archive(
        frames,
        labels,
        plan["query_ids"],
        np.array([labels.index(c) for c in plan["truth"]]),
        xyz,
        world,
        oracle,
        observations,
        features,
        dirs,
        plan["config"],
    )


def fixed_route(strategy, n, trial=0):
    idx = np.arange(n)
    if strategy == "sequential":
        return idx
    if strategy == "random":
        return np.r_[0, np.random.default_rng(trial).permutation(idx[1:])]
    if strategy in ("direct_low_orbit", "direct_low_rotations"):
        return np.r_[0, np.roll(idx[7:], -trial), idx[1:7]]
    return None


def yaw_vote(world, body):
    # Circular vote for world bearing minus predicted body bearing, weighted by cos(elevation).
    w = complex(*world[:2])
    if abs(w) < 1e-10:
        return 0j
    return w / abs(w) * complex(*body[:2]).conjugate()


def estimated_views(world, votes):
    # Level-body approximation. With zero resultant use the fixed world axes.
    yaw = np.angle(np.where(abs(votes) > 1e-10, votes, 1 + 0j))
    xy = (world[..., 0] + 1j * world[..., 1]) * np.exp(-1j * yaw)
    return np.stack([xy.real, xy.imag, world[..., 2]], axis=-1)


def pick(strategy, available, travel, proposals, centers, references, appearance):
    """All indices refer to unvisited stations; no future pixels, masks or identities of queries."""
    # Sorting establishes deterministic ties: shorter move, then original station index.
    order = np.lexsort((available, travel))
    available = available[order]
    proposals = proposals[order]
    coverage = np.stack(
        [
            np.arccos(np.clip((proposals[:, c] @ cs.T).max(axis=1), -1, 1))
            for c, cs in enumerate(centers)
        ],
        axis=1,
    ).mean(axis=1)
    fallback = int(np.argmax(coverage))
    if strategy == "max_coverage":
        return np.full(len(references), available[fallback])
    if strategy not in ("active_top1", "active_weighted"):
        raise ValueError(strategy)
    gap = np.stack(
        [np.arccos(np.clip((references @ cs.T).max(axis=1), -1, 1)) for cs in centers], axis=1
    )
    future = np.arccos(np.clip(np.einsum("qd,wcd->qwc", references, proposals), -1, 1))
    gain = np.maximum(0, gap[:, None, :] - future)
    possible = gain.max(axis=1) > 1e-9
    if strategy == "active_top1":
        car = np.argmax(np.where(possible, appearance, -np.inf), axis=1)
        utility = gain[np.arange(len(gain)), :, car]
    else:
        prob = np.exp((appearance - appearance.max(axis=1, keepdims=True)) / TEMPERATURE)
        prob /= prob.sum(axis=1, keepdims=True)
        utility = (gain * prob[:, None, :]).sum(axis=2)
    best = np.argmax(utility, axis=1)
    best[utility.max(axis=1) <= 1e-9] = fallback
    return available[best]


def replay(scene, head, planner, strategy, trial=0, *, with_gaps=False):
    n, q = len(scene.frames), len(scene.queries)
    prescribed = fixed_route(strategy, n, trial)
    ref_features = np.stack([scene.features[k] for k in scene.queries])
    ref_read = np.array([scene.directions[head][k] for k in scene.queries])
    plan_source = "truth" if planner == "truth" else head
    ref_plan = np.array([scene.directions[plan_source][k] for k in scene.queries])
    routes = np.empty((q, n), dtype=np.uint8)
    scores = np.empty((q, n, len(READS), len(scene.labels)), dtype=np.float32)
    gaps = np.empty((q, n, len(scene.labels)), dtype=np.float64) if with_gaps else None
    all_ids = np.arange(n)

    def visit(ids, remaining, frame, banks, votes):
        step = n - len(remaining) - 1
        routes[ids, step] = frame
        # Reveal only the chosen frame; score each candidate bank independently.
        for c, k, quality in scene.observations[frame]:
            ray = scene.directions[head][k]
            banks[c].write(scene.features[k], ray, angles(ray)[0], quality)
            if prescribed is None and planner != "truth":
                votes[c] += yaw_vote(scene.world_rays[frame, c], ray)
        columns = [bank.scores(ref_features[ids], ref_read[ids]) for bank in banks]
        for j, reader in enumerate(READS):
            scores[ids, step, j] = np.column_stack([s[reader] for s in columns])
        if with_gaps:
            for c, bank in enumerate(banks):
                cosine = ref_read[ids] @ unit_rows(bank.slots["ray"]).T
                gaps[ids, step, c] = np.rad2deg(np.arccos(np.clip(cosine.max(axis=1), -1, 1)))
        if not len(remaining):
            return
        if prescribed is not None:
            chosen = np.full(len(ids), prescribed[step + 1])
        else:
            proposals = (
                scene.oracle_rays[remaining]
                if planner == "truth"
                else estimated_views(scene.world_rays[remaining], votes)
            )
            centers = [unit_rows(b.slots["ray"]) for b in banks]
            chosen = pick(
                strategy,
                remaining,
                np.linalg.norm(scene.xyz[remaining] - scene.xyz[frame], axis=1),
                proposals,
                centers,
                ref_plan[ids],
                scores[ids, step, 0],
            )
        children = np.unique(chosen)
        for i, next_frame in enumerate(children):
            # Independent episodes with identical prefixes share the exact memory state.
            last = i == len(children) - 1
            visit(
                ids[chosen == next_frame],
                remaining[remaining != next_frame],
                next_frame,
                banks if last else deepcopy(banks),
                votes if last else votes.copy(),
            )

    visit(
        np.arange(q),
        all_ids[1:],
        0,
        [
            CarMemory("3d_fuse", 8, scene.config, feature_dim=ref_features.shape[1])
            for _ in scene.labels
        ],
        np.zeros(len(scene.labels), dtype=complex),
    )
    if not np.all(np.sort(routes, axis=1) == all_ids) or not np.isfinite(scores).all():
        raise ValueError("incomplete route or invalid candidate scores")
    meters = np.zeros((q, n))
    meters[:, 1:] = np.linalg.norm(np.diff(scene.xyz[routes], axis=1), axis=-1).cumsum(axis=1)
    if with_gaps:
        return routes, meters, scores, gaps
    return routes, meters, scores
