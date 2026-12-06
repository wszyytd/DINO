"""Frozen photo reader and first-delivery gate. No unvisited photo enters a policy input."""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
import numpy as np

from .active_view_replay import estimated_views, yaw_vote
from .direction_protocol import angles
from .distance_planner import slot_geometry
from .online_stopping_rules import ABSENT, Evidence, decide
from .osnet_slot_memory import CarMemory, unit_rows


@dataclass(frozen=True)
class Elimination:
    theta: float
    low: float
    drop: float

    def __post_init__(self):
        if self.drop <= 0:
            raise ValueError("a positive elimination margin is required")


def shortlist(score, gap, threshold, near_observed):
    excluded = (
        np.asarray(near_observed, dtype=bool)
        & (gap <= threshold.theta)
        & ((score < threshold.low) | (score.max(axis=-1, keepdims=True) - score > threshold.drop))
    )
    # No evidence of formal absence. Keep all possibilities open if all would be excluded.
    return ~excluded | excluded.all(axis=-1, keepdims=True)


def frozen_decisions(scores, gaps, gate):
    """One decision per batch row at the current observation."""
    data = SimpleNamespace(scores=scores[:, None, :], gaps=gaps[:, None, :])
    return decide(Evidence.from_trace(data), gate)[1]


def decision(score, gap, gate, threshold, near_observed):
    pred = frozen_decisions(score[None], gap[None], gate)[0]
    if pred >= 0:
        return "confirm", (int(pred),)
    if pred == ABSENT:
        return "absent", ()
    ids = np.flatnonzero(shortlist(score, gap, threshold, near_observed))
    ordered = tuple(ids[np.argsort(-score[ids], kind="stable")].tolist())
    return ("shortlist" if len(ids) <= 2 else "continue"), ordered


def classify(kind, ids, goal):
    if kind == "continue":
        return "continue"
    if goal < 0:
        return {
            "absent": "correct_absent",
            "confirm": "false_confirm",
            "shortlist": "pending_absent",
        }[kind]
    if kind == "absent":
        return "false_absent"
    if goal in ids:
        return "correct_deliver"
    return "wrong_confirm" if kind == "confirm" else "wrong_shortlist"


@dataclass
class Public:
    scores: np.ndarray
    gaps: np.ndarray
    slots: np.ndarray
    rays: np.ndarray
    reference: np.ndarray
    views: np.ndarray
    entered: np.ndarray
    near_observed: np.ndarray


class PhotoBook:
    """Private archive evaluator. Per-car prefixes share reads across board permutations."""

    def __init__(self, archive, head):
        self.archive, self.head = archive, head
        self.refs = np.stack([archive.features[k] for k in archive.queries])
        self.ref_rays = np.array([archive.directions[head][k] for k in archive.queries])
        self.node = lru_cache(maxsize=1500)(self._node)

    def _node(self, car, path):
        a = self.archive
        if len(path) == 1:
            if path != (0,):
                raise ValueError("expected descent_000")
            bank = CarMemory("3d_fuse", 8, a.config, feature_dim=self.refs.shape[1])
            vote = 0j
            near_observed = False
        else:
            prev = self.node(car, path[:-1])
            bank, vote = deepcopy(prev[0]), prev[1]
            near_observed = prev[6]
        f = path[-1]
        # Only the requested car's cached observation key may be inspected.
        key = f"{a.frames[f]}/{self.scene_label(car)}"
        if key in a.features:
            quality = next(q for c, k, q in a.observations[f] if c == car and k == key)
            ray = a.directions[self.head][key]
            bank.write(a.features[key], ray, angles(ray)[0], quality)
            vote += yaw_vote(a.world_rays[f, car], ray)
            near_observed = near_observed or f != 0
        scores = bank.scores(self.refs, self.ref_rays)["max_cosine"].astype(np.float32)
        cosine = (self.ref_rays @ unit_rows(bank.slots["ray"]).T).max(axis=1)
        gap = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
        proposals = (
            a.oracle_rays[:, car]
            if self.head == "truth"
            else estimated_views(a.world_rays[:, car], vote)
        )
        return bank, vote, scores, gap, slot_geometry([bank])[0], proposals, near_observed

    def scene_label(self, car):
        return self.archive.queries[0].split("/")[-1].split(":")[0] + ":" + self.archive.labels[car]

    def public(self, kept, query, paths):
        nodes = [self.node(c, p) for c, p in zip(kept, paths, strict=True)]
        return Public(
            np.array([n[2][query] for n in nodes]),
            np.array([n[3][query] for n in nodes]),
            np.stack([n[4] for n in nodes]),
            np.stack([n[5] for n in nodes]),
            self.ref_rays[query],
            np.array([n[0].slots["count"].sum() for n in nodes], float),
            np.array([len(p) > 1 for p in paths]),
            np.array([n[6] for n in nodes]),
        )

    def read(self, kept, query, paths):
        nodes = [self.node(c, p) for c, p in zip(kept, paths, strict=True)]
        return (
            np.array([n[2][query] for n in nodes]),
            np.array([n[3][query] for n in nodes]),
            np.array([n[6] for n in nodes]),
        )


def advance(paths, action):
    car, station = divmod(int(action), 24)
    return paths[:car] + (paths[car] + (station + 1,),) + paths[car + 1 :]
