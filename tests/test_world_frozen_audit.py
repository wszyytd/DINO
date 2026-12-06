from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dinoexp import world_confirm_audit as diagnostic
from dinoexp.dispersed_board import Board, Menu, LAYOUTS
from dinoexp.evidence_world_closed import Planner
from dinoexp.world_near_audit import NearFirstWM
from dinoexp.world_frozen_report import summary_a, summary_b
from test_dispersed_planning import FROZEN, fixture


def test_near_restricts_only_first_zone_only_at_root(monkeypatch):
    _, offsets = fixture()
    board = Board(offsets, LAYOUTS[0])
    root = board.menu([], 300.0)
    inspected = []

    def select(self, method, task, menu, *_):
        assert (method, task) == ("wm_2step", "A")
        inspected.append(menu)
        return menu.first[0]

    monkeypatch.setattr(Planner, "pick", select)
    p = NearFirstWM(None, None, None)
    a = p.pick("near_first_wm_2step", "A", root, None, None, None)
    kept = inspected.pop()
    assert set(kept.first // 24) == {0, 1}
    assert set(kept.last // 24) == {0, 1, 2, 3}
    nonroot = board.menu([a], 200.0)
    p.pick("near_first_wm_2step", "A", nonroot, None, None, None)
    assert inspected.pop() is nonroot


def test_same_branch_gate_keeps_mass_rivals_and_tied_ranks():
    s = np.array([[[0.90, 0.6], [0.84, 0.5], [0.89, 0.96], [0.88, 0.4]]])
    g = np.array([[[85.0, 10.0], [10.0, 12.0], [8.0, 8.0], [12.0, 30.0]]])
    w = np.array([[0.25, 0.25, 0.5, 0.0]])
    m = diagnostic.branch_stats(s, g, w, 0, FROZEN)
    assert m["p_confirm"][0] == 0
    assert m["p_wrong_confirm"][0] == 0.5
    assert m["joint_score"][0] == 0.84 and m["joint_gap"][0] == 10
    assert m["peak_gap"][0] == 85 and m["closest_score"][0] == 0.89
    bounds = diagnostic.rank_bounds(np.array([0.0, 0.25, 0.0, np.nan]))
    assert [a.tolist() for a in bounds] == [[2, 1, 2, 0], [3, 1, 3, 0]]


def test_oracle_first_terminal_absorbs_even_when_second_would_rescue():
    class Photos:
        def read(self, kept, q, paths):
            s = [0.50, 0.90] if paths[0] == (0, 1) else [0.57, 0.65]
            return np.array(s), np.array([15.0, 20.0]), None

        def node(self, car, path):
            assert car == 0 and path == (0, 2, 3)
            return None, None, [0.96], [12.0]

    a = np.array([0, 1, 0, 1])
    menu = Menu(a, np.array([0, 1, 2, 2]), np.array([0, 0, 1, 1], bool), np.ones(4), np.ones(4))
    decisions, second, s, g = diagnostic.oracle_menu(
        Photos(), SimpleNamespace(q=0, kept=(0, 1)), ((0,), (0,)), menu, FROZEN
    )
    assert decisions.tolist() == [1, -1, 1, 0]
    assert second.tolist() == [False, False, False, True]
    assert s[2, 0] == 0.50 and s[3, 0] == 0.96


def test_forecast_preserves_absorbed_mass_and_does_not_cross_branches(monkeypatch):
    class Packed:
        def __init__(self, scores):
            self.s = torch.as_tensor(scores, dtype=torch.float64)

        def take(self, ids):
            return Packed(self.s[ids])

    class Transitions:
        calls = 0

        def step(self, state, actions):
            self.calls += 1
            if self.calls == 1:
                return Packed([[0.9, 0.4], [0.65, 0.4]]), torch.tensor([[0.4, 0.6]])
            assert len(actions) == 1 and torch.allclose(
                state.s, torch.tensor([[0.65, 0.4]], dtype=torch.float64)
            )
            return Packed([[0.92, 0.4], [0.40, 0.9]]), torch.tensor([[0.25, 0.75]])

    monkeypatch.setattr(diagnostic, "pack", lambda states: None)
    monkeypatch.setattr(
        diagnostic, "read", lambda state: (None, state.s, torch.full_like(state.s, 30.0))
    )
    menu = Menu(np.array([0, 0]), np.array([0, 1]), np.array([False, True]), np.ones(2), np.ones(2))
    m = diagnostic.forecast_menu(Transitions(), SimpleNamespace(cars=[0, 1]), menu, 0, FROZEN)
    assert m["p_confirm"] == pytest.approx([0.4, 0.55])
    assert m["p_wrong_confirm"] == pytest.approx([0, 0.45])


@pytest.mark.parametrize("name,goal", [("scene_01", 0), ("scene_07", 0), ("scene_03", -1)])
def test_train_only_and_present_before_read(name, goal):
    with pytest.raises(ValueError, match="03/04/05"):
        diagnostic.diagnose_case(
            SimpleNamespace(replay=SimpleNamespace(name=name)),
            SimpleNamespace(name=name, goal=goal),
            None,
            None,
            None,
        )


def test_diagnosis_selects_before_reveal_and_can_recover_same_first(monkeypatch):
    a, offset = fixture()
    from dinoexp.dispersed_replay import Replay
    from dinoexp.evidence_world_data import Evaluator

    sim = Replay("scene_03", a, offset)
    c = next(c for c in sim.cases() if c.gallery == "present3")
    board = sim.board(c.kept, c.layout)
    root = board.menu([], 300.0)
    i = int(np.flatnonzero(root.two & (root.first == root.first[0]))[0])
    first = int(root.first[0])
    event = []

    def values(*args):
        event.append("select")
        v = np.zeros(len(root.first))
        v[0] = 1
        return v

    def reveal(*args):
        assert event == ["select"]
        event.append("oracle")
        decisions = np.full(len(root.first), -1)
        decisions[i] = c.goal
        s = np.zeros((len(decisions), len(c.kept)))
        return decisions, root.two, s, s

    def forecasts(*args):
        assert event == ["select", "oracle"]
        n = len(root.first)
        return dict(
            p_confirm=np.zeros(n),
            joint_score=np.full(n, 0.83),
            joint_gap=np.full(n, 20.0),
            peak_score=np.full(n, 0.91),
            closest_gap=np.full(n, 10.0),
        )

    monkeypatch.setattr(diagnostic, "suffix_values", values)
    monkeypatch.setattr(diagnostic, "oracle_menu", reveal)
    monkeypatch.setattr(diagnostic, "forecast_menu", forecasts)
    monkeypatch.setattr(
        board, "menu", lambda hist, left: root if not hist else root.subset(root.first < 0)
    )
    p, d = diagnostic.diagnose_case(
        Evaluator(sim),
        c,
        SimpleNamespace(world=None, belief=None, setting=("ratio", 10.0)),
        FROZEN,
        None,
    )
    assert len(p) == 1 and p[0]["first_has_success"] and not p[0]["chosen_route_success"]
    assert p[0]["chosen_first"] == diagnostic.action_name(sim, c, first)
    assert p[0]["menu_all_zero"] and p[0]["best_probability_rank_hi"] == len(root.first)
    assert sum(x["success"] for x in d) == sum(x["chosen"] for x in d) == 1


def test_paired_saved_meters_and_conditional_retention():
    rows = []
    for q, (old, near) in enumerate(
        [("wrong_shortlist", "correct_deliver"), ("correct_deliver", "continue")]
    ):
        row = dict(scene="scene_07", gallery="present3", query=q, replayed=1)
        for tag, outcome, distance, first in (
            ("near", near, 90, 30),
            ("old", old, 110, 70),
            ("direct", old, 85, 35),
        ):
            for field, value in dict(
                good=int(outcome == "correct_deliver"),
                outcome=outcome,
                nonempty=int(outcome != "continue"),
                actual_m=distance,
                first_m=first,
                post_m=distance - first,
                capped_m=distance if outcome == "correct_deliver" else 300,
            ).items():
                row[tag + "_" + field] = value
        rows.append(row)
    r = next(x for x in summary_a(rows, set()) if x["group"] == "all")
    assert (r["gained"], r["lost"]) == (1, 1)
    assert (r["old_retention"], r["near_retention"], r["near_nonempty_rate"]) == (0.5, 1.0, 0.5)
    assert (r["saved_first_m"], r["saved_post_m"], r["saved_actual_m"], r["saved_capped_m"]) == (
        40,
        -20,
        20,
        10,
    )


def test_chosen_suffix_vs_alternative_with_same_first_and_zero_denominators():
    row = dict(
        scene="scene_03",
        gallery="present3",
        success=1,
        success_singles=0,
        success_all_zero=True,
        menu_all_zero=False,
        first_has_success=True,
        chosen_route_success=False,
        best_joint_rank=2,
        best_joint_rank_hi=2,
        best_probability_rank=3,
        best_probability_rank_hi=12,
        best_policy_rank=5,
        best_success_score=0.83,
        best_success_gap=20.0,
        chosen_joint_score=None,
        chosen_joint_gap=None,
    )
    summary = summary_b(
        [row, dict(row, success=0), dict(row, success_singles=1, menu_all_zero=True)]
    )
    full, need = [r for r in summary if r["group"] == "all" and r["gallery"] == "all"]
    assert full["opportunity"] == 2 and need["opportunity"] == 1
    assert full["success_all_zero_rate"] == 1 and full["menu_all_zero_rate"] == 0.5
    assert full["first_has_success_rate"] == 1 and full["chosen_route_success_rate"] == 0
    assert full["opportunity_rate"] == pytest.approx(2 / 3)
