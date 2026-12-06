"""Prediction diagnostics are computed after the open-loop suffix has been scored."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dinoexp import evidence_world_metrics as metrics
from dinoexp.dispersed_evidence import Elimination
from dinoexp.evidence_memory_lite import EvidenceMemory
from dinoexp.evidence_world_data import State, Sample
from dinoexp.online_stopping_rules import Gate

GATE = Gate("C", 0.85, 0.0, 60.0, 0.55, 45.0)
THRESHOLD = Elimination(45.0, 0.5, 0.15)


def example():
    world = np.repeat(np.array([[0.0, 1.0, 0.0]]), 25, axis=0)
    car = EvidenceMemory.empty(world).write(0, True, [0.0, 1.0, 0.0], 1.0, [0.6])
    after = car.write(1, True, [1.0, 0.0, 0.0], 1.0, [0.8, 0.48])
    state = State((car, car, car), np.array([1.0, 0.0, 0.0]))
    post = State((after, car, car), state.ref)
    present, missing = SimpleNamespace(valid=True), SimpleNamespace(valid=False)
    return Sample(
        state, (0,), (post,), (present,), ("scene_01", 0, "present3", 0), 31.0, 0
    ), Sample(
        state, (0, 1), (post, post), (present, missing), ("scene_01", 0, "present3", 0), 37.0, 0
    )


def test_joint_events_and_slot_quantiles():
    # Neither joint branch permits exclusion. Averaging the score and gap first would.
    scores = np.array([[[0.2, 0.65, 0.6], [0.6, 0.65, 0.6]]])
    gaps = np.array([[[70.0, 80.0, 80.0], [10.0, 80.0, 80.0]]])
    slots = np.repeat(scores[..., None], 8, axis=-1)
    filled = np.zeros_like(slots, bool)
    filled[..., 0] = True
    got = metrics.reduce_branches(
        (slots, filled, scores, gaps, np.ones_like(gaps, bool)),
        np.array([[0.5, 0.5]]),
        np.zeros((1, 2)),
        np.array([0]),
        GATE,
        THRESHOLD,
    )
    assert got["exclude"][0] == 0
    assert got["max_cosine"][0] == pytest.approx(0.4)
    assert got["gap"][0] == 40
    permuted = metrics.slot_quantiles(np.array([[0.2, 0.5], [0.5, 0.2]]), np.ones((2, 2), bool))
    np.testing.assert_array_equal(permuted[0], permuted[1])


def test_pairing_requires_same_prefix_close_distance_and_distinct_event():
    rows = [
        (0, 30.0, True, 0.8),
        (0, 33.0, False, 0.2),
        (0, 35.0, False, 0.8),
        (0, 100.0, True, 0.0),
        (1, 33.0, False, 1.0),
    ]
    result = metrics.ranking(rows)
    assert result["rank_pairs"] == 2
    assert result["rank_prefixes"] == 1
    assert result["rank_win_rate"] == 0.75


def test_second_reveal_changed_against_real_intermediate_missing_by_car(monkeypatch):
    first, two = example()

    def frozen(model, states, actions, visited, gate, threshold, n):
        # No labels, no paths to evaluator or hidden intermediate state.
        assert all(state is first.state for state in states)
        return metrics.deterministic(
            [metrics.reads(state) for state in states],
            np.ones(len(states)),
            visited,
            gate,
            threshold,
        )

    monkeypatch.setattr(metrics, "learned", frozen)
    samples = [first, two, replace(two, actions=(0, 24))]
    rows = metrics.stage1(torch.nn.Identity(), samples, GATE, THRESHOLD, "test")
    by = {(r["method"], r["horizon"], r["subset"]): r for r in rows}
    assert len(by) == 18
    assert by["no_write", 1, "changed"]["n"] == 1
    assert by["no_write", 2, "changed"]["n"] == 0
    assert by["no_write", 2, "all"]["n"] == by["no_write", 2, "missing"]["n"] == 2
    assert by["no_write", 2, "all"]["max_cosine_mae"] == pytest.approx(0.1)
    assert by["geometry_only", 2, "all"]["missing_brier"] == 1.0
    assert by["no_write", 2, "all"]["missing_brier"] == 0.0


def test_learned_two_step_uses_every_first_branch():
    from dinoexp.evidence_world_model import WorldModel

    class Recorded(WorldModel):
        def step(self, state, actions):
            self.batch_sizes.append(len(actions))
            return super().step(state, actions)

    model = Recorded(branches=4)
    model.batch_sizes = []
    first, two = example()
    rows = metrics.stage1(model, (first, two), GATE, THRESHOLD, "test")
    assert model.batch_sizes == [1, 1, 4]
    open_loop = next(
        r
        for r in rows
        if r["method"] == metrics.METHODS[-1] and r["horizon"] == 2 and r["subset"] == "missing"
    )
    assert 0 < open_loop["missing_predicted"] < 1
    assert np.isfinite(open_loop["missing_nll"])
