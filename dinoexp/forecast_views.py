"""Public planning inputs and the separate evaluator for the finite two-step photo menu."""

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .active_view_replay import estimated_views, yaw_vote
from .direction_protocol import angles
from .multicar_descent_orbit import rotation
from .online_stopping_rules import ABSTAIN, ABSENT, Evidence, decide
from .osnet_slot_memory import CarMemory, unit_rows
from .region_ab_data import read_json
from .search_episodes import json_rows
from .two_step_forks import route_tree


@dataclass
class State:
    frame: int
    banks: list
    votes: np.ndarray


@dataclass
class Public:
    xyz: np.ndarray
    proposals: np.ndarray  # analytic station rays given known/estimated orientation
    refs: np.ndarray
    ref_rays: np.ndarray


class Photos:
    """Only the evaluator owns this object. Forecasters receive Public and State."""

    def __init__(self, archive, head):
        self.scene = archive
        self.head = head
        self.refs = np.stack([archive.features[q] for q in archive.queries])
        self.query_dirs = np.array([archive.directions[head][q] for q in archive.queries])

    def reveal(self, previous, frame):
        s = self.scene
        if previous is None:
            banks = [
                CarMemory("3d_fuse", 8, s.config, feature_dim=self.refs.shape[1]) for _ in s.labels
            ]
            votes = np.zeros(len(banks), complex)
        else:
            banks, votes = deepcopy(previous.banks), previous.votes.copy()
        for c, key, quality in s.observations[frame]:
            ray = s.directions[self.head][key]
            banks[c].write(s.features[key], ray, angles(ray)[0], quality)
            votes[c] += yaw_vote(s.world_rays[frame, c], ray)
        return State(frame, banks, votes)

    def public(self, state):
        s = self.scene
        rays = s.oracle_rays if self.head == "truth" else estimated_views(s.world_rays, state.votes)
        return Public(s.xyz, rays, self.refs, self.query_dirs)


def with_truth(archive, name, data, samples):
    """Diagnostic uses static object rotations and public station geometry, never future crop rays."""
    manifest = read_json(Path(data) / "dataset_manifest.json")
    case = next(c for c in manifest["cases"] if c["scene_id"] == name)
    frames = json_rows(Path(data) / case["path"] / "frames.jsonl")
    start = next(row for row in frames if row["state_id"] == archive.frames[0])
    rotations = np.stack(
        [rotation(start["objects"][f"{name}:{c}"]["pose"]) for c in archive.labels]
    )
    rays = np.einsum("fci,cij->fcj", archive.world_rays, rotations)
    truth = {k: samples[k]["body_direction"] for k in archive.features}
    return replace(archive, oracle_rays=rays, directions={**archive.directions, "truth": truth})


@dataclass
class Menu:
    paths: list
    first: np.ndarray
    second: np.ndarray
    first_m: np.ndarray
    total_m: np.ndarray

    @classmethod
    def from_scene(cls, archive, raw=None):
        nodes = route_tree(archive.xyz)
        if raw is not None:
            with np.load(raw, allow_pickle=False) as z:
                for key in ("frame", "parent", "step"):
                    np.testing.assert_array_equal(z[key], [getattr(n, key) for n in nodes])
                np.testing.assert_allclose(
                    z["meters"], [n.meters for n in nodes], atol=1e-8, rtol=0
                )
                np.testing.assert_array_equal(z["frames"], archive.frames)
                np.testing.assert_array_equal(z["queries"], np.tile(archive.queries, 2))
        leaves = [n for n in nodes if n.step == 3]
        paths = [(nodes[n.parent].frame, n.frame) for n in leaves]
        return cls(
            paths,
            np.array([a for a, b in paths]),
            np.array([b for a, b in paths]),
            np.array([nodes[n.parent].meters for n in leaves]),
            np.array([n.meters for n in leaves]),
        )


def bank_read(bank, refs, rays):
    scores = bank.scores(refs, rays)["max_cosine"]
    cosine = (rays @ unit_rows(bank.slots["ray"]).T).max(axis=1)
    return scores, np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def read_state(state, public):
    return np.stack([bank_read(b, public.refs, public.ref_rays) for b in state.banks], axis=-1)


GALLERIES = ("present4", "absent3", "present3")


@dataclass
class CandidateMask:
    query: np.ndarray
    keep: np.ndarray


@dataclass
class Galleries(CandidateMask):
    goal: np.ndarray
    name: np.ndarray


def galleries(truth, n_cars):
    # Rotate evenly among the three distractors within each target identity.
    # Labels select the evaluation cohort only. Model features never contain them.
    n = len(truth)
    q = np.tile(np.arange(n), 3)
    keep = np.ones((3 * n, n_cars), bool)
    keep[n + np.arange(n), truth] = False
    for car in range(n_cars):
        idx = np.flatnonzero(truth == car)
        other = np.delete(np.arange(n_cars), car)
        keep[2 * n + idx, other[np.arange(len(idx)) % len(other)]] = False
    goal = np.tile(truth, 3)
    goal[n : 2 * n] = ABSENT
    return Galleries(q, keep, goal, np.repeat(GALLERIES, n))


def decisions(read, episodes, gate):
    s, g = read[:, episodes.query, :]
    scores = np.where(episodes.keep, s, -np.inf)[:, None, :]
    gaps = np.where(episodes.keep, g, np.inf)[:, None, :]
    return decide(Evidence.from_trace(SimpleNamespace(scores=scores, gaps=gaps)), gate)[1]


@dataclass
class Actual:
    root: np.ndarray
    first: dict
    final: np.ndarray  # route x episode
    step: np.ndarray
    readings: np.ndarray  # one-step menu then two-step menu, score/gap, query, candidate


def revealed_outcomes(photos, menu, episodes, gate):
    """Privileged labels for training calibration / post-selection scoring only."""
    root = photos.reveal(None, 0)

    def read(s):
        return read_state(s, photos.public(s))

    initial = decisions(read(root), episodes, gate)
    first = {}
    final, steps = [], []
    first_reads, second_reads = [], []
    for a in np.unique(menu.first):
        one = photos.reveal(root, a)
        first_reads.append(read(one))
        d1 = np.where(initial != ABSTAIN, initial, decisions(first_reads[-1], episodes, gate))
        first[a] = d1
        for b in menu.second[menu.first == a]:
            second_reads.append(read(photos.reveal(one, b)))
            d2 = decisions(second_reads[-1], episodes, gate)
            final.append(np.where(d1 != ABSTAIN, d1, d2))
            steps.append(np.where(initial != ABSTAIN, 1, np.where(d1 != ABSTAIN, 2, 3)))
    return Actual(
        initial, first, np.stack(final), np.stack(steps), np.stack(first_reads + second_reads)
    )


def audit_oracle(actual, menu, path, episode_count):
    with np.load(path, allow_pickle=False) as z:
        leaves = np.flatnonzero(z["step"] == 3)
        archived = list(zip(z["frame"][z["parent"][leaves]], z["frame"][leaves], strict=True))
        if archived != menu.paths:
            raise ValueError("route order differs from the frozen fork archive")
        np.testing.assert_array_equal(
            actual.final[:, : 2 * episode_count], z["predictions"][leaves]
        )
        np.testing.assert_array_equal(
            actual.step[:, : 2 * episode_count], z["step"][z["end_nodes"][leaves]]
        )
