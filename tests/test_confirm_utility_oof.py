from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dinoexp.confirm_utility_oof import (
    rank_routes,
    route_terms,
    fit_precision,
    record_events,
    FourPlanner,
    METHODS,
)
from dinoexp.dispersed_board import Menu
from dinoexp.dispersed_replay import Replay
from dinoexp.evidence_world_data import Evaluator
from dinoexp.evidence_world_confirm_cal import rollout
from dinoexp.evidence_world_heads import Belief
from dinoexp.evidence_world_model import WorldModel
from dinoexp.world_confirm_audit import route_order
from test_dispersed_planning import fixture, FROZEN, ELIM
from test_evidence_world_confirm_cal import Constant


def test_precision_counts_first_real_confirmation_once_and_includes_absent_errors():
    menu = Menu(
        np.array([0, 1, 0, 1]),
        np.array([0, 1, 2, 2]),
        np.array([False, False, True, True]),
        np.ones(4),
        np.ones(4),
    )
    events = {}
    record_events(events, (), menu, np.array([0, -1, 0, 1]), np.array([0, 0, 0, 1], bool))
    repeated = Menu(np.array([2]), np.array([2]), np.array([False]), np.ones(1), np.ones(1))
    record_events(events, (1,), repeated, np.array([1]), np.array([False]))
    assert events == {(0,): 0, (1, 2): 1}
    rows = [
        dict(scene=s, query="p", gallery=g, correct=c, wrong=w)
        for s in ("scene_03", "scene_04")
        for g, c, w in [("present3", 1, 1), ("present4", 2, 0), ("absent3", 0, 1)]
    ]
    result = fit_precision("scene_05", rows)
    assert (result["correct"], result["total"], result["wrong"], result["wrong_absent"]) == (
        6,
        10,
        4,
        2,
    )
    assert result["r"] == 0.6 and result["ci_low"] <= 0.6 <= result["ci_high"]
    with pytest.raises(ValueError):
        fit_precision("scene_04", rows)


@pytest.mark.parametrize("task", ["A", "B"])
def test_route_accounting_matches_frozen_survival_and_only_changes_confirm_reward(task):
    a, offsets = fixture()
    sim = Replay("scene_03", a, offsets)
    case = next(c for c in sim.cases() if c.gallery == "present3")
    paths = ((0,),) * 3
    state = Evaluator(sim).state(case, paths)
    menu = sim.board(case.kept, case.layout).menu([], 300)
    torch.manual_seed(17)
    m = SimpleNamespace(world=WorldModel().eval(), belief=Belief().eval(), setting=("ratio", 10.0))
    cal = Constant(0.12)
    terms = route_terms(m, cal, state, menu, FROZEN, ELIM, task)
    v, p = rollout(m, cal, state, menu.first, menu.last, menu.two, FROZEN, ELIM, task)
    assert np.allclose(terms[:, 0], v, atol=2e-7)
    assert np.allclose(terms[:, 1], p.sum(1), atol=2e-7)
    assert np.all((terms[:, 2] >= 0) & (terms[:, 2] <= terms[:, 1] + 1e-6))
    assert np.array_equal(
        rank_routes("full", menu, terms, 0.98), route_order(menu, v, m.setting)[0]
    )
    for r in (0.2, 0.98):
        delta = 3 * (r * terms[:, 1] - terms[:, 2])
        assert np.array_equal(
            rank_routes("precision_full", menu, terms, r),
            route_order(menu, v + delta, m.setting)[0],
        )
    planner = FourPlanner(m, cal, FROZEN, ELIM, 0.98)
    for method in METHODS:
        action = planner.pick(method, task, menu, None, state, paths)
        assert action == menu.first[rank_routes(method, menu, terms, 0.98)[0]]


def test_distance_and_any_confirm_use_no_target_identity():
    menu = Menu(
        np.array([2, 1, 0]),
        np.array([2, 1, 1]),
        np.array([False, False, True]),
        np.array([10.0, 10.0, 20.0]),
        np.array([10.0, 10.0, 8.0]),
    )
    terms = np.array([[1.0, 0.4, 0.1], [4.0, 0.3, 0.15], [-2.0, 0.9, 0.15]])
    assert rank_routes("distance", menu, terms, 0.99).tolist() == [1, 0, 2]
    assert rank_routes("q_ratio", menu, terms, 0.99).tolist() == [2, 0, 1]


def test_paired_closed_loop_and_report(tmp_path):
    from dinoexp.confirm_utility_report import closed_summary, write_report
    from dinoexp.direction_protocol import TRAIN

    rows = []
    for scene in TRAIN:
        for gallery in ("present3", "present4", "absent3"):
            for layout in range(24):
                for method in METHODS:
                    kind, outcome = "continue", "continue"
                    if method == "precision_full" and layout == 0:
                        kind = "confirm"
                        outcome = "false_confirm" if gallery == "absent3" else "correct_deliver"
                    rows.append(
                        dict(
                            scene=scene,
                            query="p",
                            gallery=gallery,
                            layout=layout,
                            method=method,
                            kind=kind,
                            outcome=outcome,
                            meters=20.0,
                        )
                    )
    summary, pairs = closed_summary(rows)
    wrong = next(p for p in pairs if p["scene"] == "all" and p["gallery"] == "absent3")
    assert (wrong["false_confirm_added"], wrong["false_confirm_removed"]) == (3, 0)
    hit = next(p for p in pairs if p["scene"] == "all" and p["gallery"] == "present3")
    assert hit["correct_confirm_delta"] == 3
    assert len(summary) == 48
    write_report(tmp_path, [], [], {"B": rows}, 0)
    assert (tmp_path / "report.md").is_file() and (tmp_path / "paired_task_b.tsv").is_file()
    with pytest.raises(ValueError, match="unpaired"):
        closed_summary(rows[:-1])


def test_full_query_replay_uses_canonical_prefix_then_all_four_policies(monkeypatch):
    from dinoexp import evidence_world_closed
    from dinoexp.world_confirm_audit import oracle_menu
    import run_experiment8_confirm_utility_oof as runner

    a, offsets = fixture()
    sim = Replay("scene_03", a, offsets)
    c = next(c for c in sim.cases() if c.gallery == "present3" and c.q == 0)
    paths = ((0,),) * 3
    menu = sim.board(c.kept, 0).menu([], 300)
    actual, _, _, _ = oracle_menu(sim.book, c, paths, menu, FROZEN)
    models = SimpleNamespace(
        world=WorldModel().eval(), belief=Belief().eval(), setting=("ratio", 10.0)
    )
    cal = Constant(0.04)
    v, _ = rollout(
        models,
        cal,
        Evaluator(sim).state(c, paths),
        menu.first,
        menu.last,
        menu.two,
        FROZEN,
        ELIM,
        "B",
    )
    rank = route_order(menu, v, models.setting)[0]
    ok = actual == c.goal
    row = dict(
        scene=sim.name,
        query=a.queries[0],
        gallery=c.gallery,
        layout=0,
        prefix="[]",
        moves=0,
        meters=0,
        routes=len(ok),
        success=int(ok.sum()),
        reference_first=str(bool(ok[menu.first == menu.first[rank[0]]].any())),
        reference_suffix=str(bool(ok[rank[0]])),
        reference_rank=str(np.flatnonzero(ok[rank])[0] + 1) if ok.any() else "",
    )
    monkeypatch.setattr(runner, "LAYOUTS", (0,))
    monkeypatch.setattr(evidence_world_closed, "BUDGET", 45.0)
    decisions, closed = runner.run_query(
        (sim.name, a, offsets, 0, models, cal, FROZEN, ELIM, 0.98, [row], ["A", "B"])
    )
    assert (
        len(decisions) == 4
        and next(r for r in decisions if r["method"] == "full")["archived_full_match"]
    )
    for rows in closed.values():
        assert len(rows) == 12 and {r["method"] for r in rows} == set(METHODS)
        assert all(r["meters"] <= 45.00001 for r in rows)
    with pytest.raises(ValueError, match="held training"):
        runner.run_query(("scene_01", a, offsets, 0, models, cal, FROZEN, ELIM, 0.98, [], ["B"]))
