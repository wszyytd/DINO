import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from dinoexp.confirm_direction_ablation import (
    METHODS,
    OFF,
    DirectionPlanner,
    compare,
    without_residual,
)
from dinoexp.confirm_utility_oof import FourPlanner, GALLERIES
from dinoexp.confirm_validation import Q, case_key, index_rows, read_table
from dinoexp.evidence_world_model import action_features, pack
from dinoexp.region_ab_data import read_json
from test_confirm_branch_quality import ScoreCal, setup_replay
from test_confirm_validation import row
from test_dispersed_planning import ELIM, FROZEN


@torch.inference_mode()
def test_only_xyz_changes_at_both_depths_including_missing_parents():
    models, state, menu, _ = setup_replay()
    reference = models.world
    original = {k: v.clone() for k, v in reference.state_dict().items()}
    variant = without_residual(models)
    assert variant.belief is models.belief
    root = pack([state])
    ids = np.flatnonzero(menu.two)[:5]
    first = torch.as_tensor(menu.first[ids])
    second = torch.as_tensor(menu.last[ids]).repeat_interleave(4)
    parents = root.take(np.zeros(len(ids), int))
    for actions in (first, second):
        baseline = reference.branches_for(parents, actions)
        off = variant.world.branches_for(parents, actions)
        # Compare on the same parent. The second depth must use its own updated vote.
        for i in (0, 2, 3):
            assert torch.equal(baseline[i], off[i])
        assert off[0].shape == (len(actions), 4) and torch.all(off[0] > 0)
        rays = normalize(action_features(parents, actions)[:, :3].double(), dim=-1)
        assert torch.equal(off[1], rays[:, None].expand_as(off[1]))
        assert not torch.allclose(off[1], baseline[1])
        children, weights = variant.world.step(parents, actions)
        assert torch.equal(weights, baseline[0])
        for field in ("quality", "near", "rays", "vote", "counts", "gram"):
            assert torch.equal(getattr(children, field)[::4], getattr(parents, field))
        counts = children.counts.sum((1, 2)).reshape(-1, 4)
        assert (counts[:, 1:] == counts[:, :1] + 1).all()
        parents = children
    for model in (reference, variant.world):
        assert all(torch.equal(x, original[k]) for k, x in model.state_dict().items())


def test_frozen_on_policy_and_independent_caches():
    models, state, menu, paths = setup_replay()
    planner = DirectionPlanner(
        {Q: models, OFF: without_residual(models)}, ScoreCal(), FROZEN, ELIM, 0.98
    )
    expected = FourPlanner(models, ScoreCal(), FROZEN, ELIM, 0.98)
    assert planner.pick(OFF, "B", menu, None, state, paths) in menu.first
    assert not planner.policies[Q].cache and planner.policies[OFF].cache
    assert planner.pick(Q, "B", menu, None, state, paths) == expected.pick(
        "q_ratio", "B", menu, None, state, paths
    )
    assert np.array_equal(
        planner.policies[Q].terms("B", menu, state, paths), expected.terms("B", menu, state, paths)
    )
    with pytest.raises(ValueError):
        planner.pick(OFF, "A", menu, None, state, paths)


def cases():
    result = []
    for method in METHODS:
        for g in GALLERIES:
            for i in reversed(range(24)):
                r = row(method, i, g)
                r.update(route="A@orbit_001,B@orbit_005", step=3)
                if i == 1 and method == Q:
                    r.update(
                        route="A@orbit_001,B@orbit_006",
                        meters=60.0,
                        kind="confirm",
                        candidates="B",
                        outcome="false_confirm" if g == "absent3" else "correct_deliver",
                    )
                if i == 0 and method == OFF and g == "present3":
                    r.update(route="C@orbit_001", step=2, kind="absent", outcome="false_absent")
                result.append(r)
    return result, {case_key(r): r["visible"] for r in result}


def test_report_signs_cohorts_forks_and_real_readout_guard():
    rows, expected = cases()
    index = index_rows(rows, METHODS, expected, "B")
    s, q, _, _ = next(iter(expected))
    per_query, diffs, forks = compare(index, {q}, {(s, q)})
    assert len(per_query) == 3 and len(diffs) == 12
    for d in diffs:
        if d["gallery"] == "present3":
            assert d["correct_net"] == 1 and d["false_absent_net"] == -1
            assert d["route_changed"] == 2 and d["first_changed"] == 1
            assert d["saved_capped_m"] == 10.0
            assert d["saved_capped_m_low"] == d["saved_capped_m_high"] == 10.0
        if d["gallery"] == "absent3":
            assert d["false_confirm_net"] == 1 and d["saved_capped_m"] == 0.0
    assert len(forks) == 4
    assert {f["common_prefix"] for f in forks} == {"", "A@orbit_001"}
    assert all(f["next_off"] == "B@orbit_005" for f in forks if f["shared_visits"] == 1)
    index[OFF][s, q, "present4", 2]["meters"] = 99.0
    with pytest.raises(ValueError, match="same real visits"):
        compare(index, {q}, {(s, q)})
    del index[OFF][s, q, "present4", 2]
    with pytest.raises(ValueError, match="unmatched"):
        compare(index, {q}, {(s, q)})


def test_main_preflight_and_archive_guard(tmp_path, monkeypatch):
    import run_experiment8_confirm_direction_ablation as runner

    rows, expected = cases()
    ctl = index_rows(rows, METHODS, expected, "B")[Q]
    s, q, _, _ = next(iter(expected))
    monkeypatch.setattr(
        runner,
        "preflight",
        lambda args: (None, expected, ctl, {q}, {(s, q)}, dict(new_episodes=len(rows))),
    )
    runner.main(["--plan-only", "--output", str(tmp_path / "plan")])
    assert read_json(tmp_path / "plan" / "run.json")["status"] == "preflight"
    monkeypatch.setattr(runner, "replay", lambda *a: [rows])
    out = tmp_path / "run"
    runner.main(["--output", str(out)])
    assert read_json(out / "run.json")["verified_controls"] == 72
    assert len(list(read_table(out / "episodes_task_b.tsv.gz"))) == 144
    assert len(list(read_table(out / "route_forks_task_b.tsv.gz"))) == 4
    report = (out / "report.md").read_text(encoding="utf8")
    assert all(tag in report for tag in ("非盲测", "Mini35", "old14", "4.17%"))
    with pytest.raises(FileExistsError):
        runner.main(["--output", str(out)])
    rows[0]["route"] = "B@other"
    bad = tmp_path / "drift"
    with pytest.raises(ValueError, match="control drift"):
        runner.main(["--output", str(bad)])
    assert read_json(bad / "run.json")["status"] == "control_mismatch"
    assert not (bad / "report.md").exists()
