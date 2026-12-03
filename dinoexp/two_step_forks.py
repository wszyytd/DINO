"""Exhaustive, photo-only two-move forks from the frozen high-altitude prefix."""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .direction_protocol import TRAIN, angles
from .online_stopping_replay import TWINS, gallery
from .online_stopping_rules import ABSTAIN, Evidence, decide
from .osnet_slot_memory import CarMemory, unit_rows


BUDGET_M = 28.0
MATCH_M = 1.0


@dataclass(frozen=True)
class Node:
    parent: int
    frame: int
    step: int
    meters: float


def route_tree(xyz):
    """Predeclare ordered, distinct endpoints using only 3-D station coordinates."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("invalid station coordinates")
    dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    nodes = [Node(-1, 0, 1, 0.0)]
    for first in range(1, len(xyz)):
        total = dist[0, first] + dist[first]
        seconds = [j for j in range(1, len(xyz)) if j != first and total[j] <= BUDGET_M]
        if seconds:
            parent = len(nodes)
            nodes.append(Node(0, first, 2, dist[0, first]))
            nodes.extend(Node(parent, j, 3, total[j]) for j in seconds)
    return nodes


@dataclass
class ForkReplay:
    scene: str
    nodes: list
    truth: np.ndarray
    absent: np.ndarray
    twin: np.ndarray
    scores: np.ndarray  # node, episode, global candidate; NaN if already stopped
    gaps: np.ndarray
    predictions: np.ndarray  # includes decisions absorbed at earlier nodes
    end_nodes: np.ndarray  # actual last visited node, including for insufficient episodes

    @property
    def leaves(self):
        return np.array([i for i, n in enumerate(self.nodes) if n.step == 3], dtype=int)


def replay_forks(name, scene, nodes, gate):
    if scene.frames[0] != "descent_000" or not any(node.step == 3 for node in nodes):
        raise ValueError("expected a high-altitude root and at least one two-move route")
    count = len(scene.queries)
    truth = np.tile(scene.truth, 2)
    shape = (len(nodes), len(truth))
    scores = np.full((*shape, len(scene.labels)), np.nan, dtype=np.float32)
    gaps = np.full(scores.shape, np.nan)
    predictions = np.full(shape, ABSTAIN, dtype=int)
    end_nodes = np.zeros(shape, dtype=int)
    head = "truth" if name in TRAIN else "uniform"
    # Each gallery has its own banks. All queries with the same gallery and prefix
    # share the writes, but can stop independently.
    for omitted in [None, *range(len(scene.labels))]:
        ids = np.arange(count) if omitted is None else np.flatnonzero(scene.truth == omitted)
        if not len(ids):
            continue
        kept = [c for c in range(len(scene.labels)) if c != omitted]
        view = gallery(scene, [scene.queries[i] for i in ids], kept)
        dest = ids if omitted is None else ids + count
        features = np.stack([view.features[k] for k in view.queries])
        rays = view.directions[head]
        references = np.array([rays[k] for k in view.queries])
        banks_at = {
            -1: [CarMemory("3d_fuse", 8, view.config, feature_dim=features.shape[1]) for _ in kept]
        }
        for i, node in enumerate(nodes):
            if node.parent >= 0:
                predictions[i, dest] = predictions[node.parent, dest]
                end_nodes[i, dest] = end_nodes[node.parent, dest]
            live = predictions[i, dest] == ABSTAIN
            if not live.any():
                continue
            banks = deepcopy(banks_at[node.parent])
            for c, k, quality in view.observations[node.frame]:
                banks[c].write(view.features[k], rays[k], angles(rays[k])[0], quality)
            if node.step < 3:
                banks_at[i] = banks
            ep = dest[live]
            scores[i, ep] = -np.inf
            gaps[i, ep] = np.inf
            ref, directions = features[live], references[live]
            for c, bank in zip(kept, banks, strict=True):
                scores[i, ep, c] = bank.scores(ref, directions)["max_cosine"]
                cosine = (directions @ unit_rows(bank.slots["ray"]).T).max(axis=1)
                gaps[i, ep, c] = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
            evidence = Evidence.from_trace(
                SimpleNamespace(scores=scores[i, ep, None, :], gaps=gaps[i, ep, None, :])
            )
            _, predictions[i, ep] = decide(evidence, gate)
            end_nodes[i, ep] = i

    twins = [scene.labels.index(c) for c in TWINS[name]]
    return ForkReplay(
        name,
        nodes,
        truth,
        np.arange(2 * count) >= count,
        np.isin(truth, twins),
        scores,
        gaps,
        predictions,
        end_nodes,
    )
