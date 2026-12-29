from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dinoexp.confirm_branch_quality import (
    BOTH,
    FIXED,
    FIXED_QUALITY,
    METHODS,
    TOP,
    FactorialPlanner,
    ImaginedWorld,
    check_control,
    paired_results,
    write_results,
)
from dinoexp.confirm_utility_oof import FourPlanner, GALLERIES, route_terms
from dinoexp.confirm_validation import Q, case_key, index_rows, read_table
from dinoexp.dispersed_replay import Replay
from dinoexp.evidence_world_data import Evaluator
from dinoexp.evidence_world_heads import Belief
from dinoexp.evidence_world_model import WorldModel, pack
from test_confirm_validation import row
from test_dispersed_planning import ELIM, FROZEN, fixture


def test_strongest_is_local_to_parent_and_does_not_compete_with_missing():
    weights = torch.tensor([[0.72, 0.10, 0.03, 0.15], [0.2, 0.1, 0.4, 0.3], [0.2, 0.3, 0.3, 0.2]])
    rays = torch.arange(27).view(3, 3, 3).double()
    quality = torch.arange(9).view(3, 3).double() + 9
    cosines = torch.arange(81).view(3, 3, 9).double()
    frozen = SimpleNamespace(branches=4, branches_for=lambda *a: (weights, rays, quality, cosines))
    for strongest, fixed in METHODS.values():
        variant = ImaginedWorld(frozen, strongest, fixed)
        w, r, q, c = variant.branches_for(None, None)
        assert torch.equal(w[:, 0], weights[:, 0])
        assert torch.allclose(w.sum(1), torch.ones(3))
        if strongest:
            assert w.shape == (3, 2)
            assert torch.equal(w[:, 1], weights[:, 1:].sum(1))
            assert torch.equal(r[:, 0], rays[range(3), [2, 1, 0]])
            assert torch.equal(c[:, 0], cosines[range(3), [2, 1, 0]])
            expected = quality[range(3), [2, 1, 0]][:, None]
        else:
            assert torch.equal(w, weights) and torch.equal(r, rays) and torch.equal(c, cosines)
            expected = quality
        assert torch.equal(q, torch.full_like(expected, FIXED_QUALITY) if fixed else expected)
    assert quality.max() == 17


def setup_replay():
    archive, offsets = fixture()
    sim = Replay("scene_03", archive, offsets)
    case = next(c for c in sim.cases() if c.gallery == "present3")
    paths = ((0,),) * 3
    state = Evaluator(sim).state(case, paths)
    menu = sim.board(case.kept, case.layout).menu([], 300.0)
    torch.manual_seed(43)
    models = SimpleNamespace(
        world=WorldModel().eval(), belief=Belief().eval(), setting=("ratio", 10.0)
    )
    return models, state, menu, paths


class ScoreCal:
    def predict(self, x):
        return 0.18 * np.exp(-np.abs(x[..., 0] - 0.75) - x[..., 1] / 60.0)


class DenseReference(WorldModel):
    """Independent reference keeps all leaves but gives weaker valid branches zero mass."""

    def __init__(self, world, top, fixed):
        super().__init__()
        self.load_state_dict(world.state_dict())
        self.top = top
        self.fixed = fixed

    def branches_for(self, state, actions):
        w, ray, q, cos = super().branches_for(state, actions)
        if self.top:
            best = w[:, 1:].argmax(1) + 1
            mask = torch.zeros_like(w)
            mask[:, 0] = w[:, 0]
            mask[torch.arange(len(w)), best] = w[:, 1:].sum(1)
            w = mask
        if self.fixed:
            q = torch.full_like(q, FIXED_QUALITY)
        return w, ray, q, cos


def test_recursive_predictions_match_dense_tree_and_frozen_control():
    models, state, menu, paths = setup_replay()
    planner = FactorialPlanner(models, ScoreCal(), FROZEN, ELIM, 0.98)
    assert menu.two.any() and (~menu.two).any()
    assert len({id(p.cache) for p in planner.planners.values()}) == 4
    assert planner.planners[Q].models.world is models.world
    root = pack([state])
    for name, (top, fixed) in METHODS.items():
        ref = SimpleNamespace(
            world=DenseReference(models.world, top, fixed).eval(), belief=models.belief
        )
        expected = route_terms(ref, ScoreCal(), state, menu, FROZEN, ELIM, "B")
        actual = planner.planners[name].terms("B", menu, state, paths)
        np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=1e-6)
        assert planner.pick(name, "B", menu, None, state, paths) in menu.first
    assert planner.pick(Q, "B", menu, None, state, paths) == FourPlanner(
        models, ScoreCal(), FROZEN, ELIM, 0.98
    ).pick("q_ratio", "B", menu, None, state, paths)
    assert torch.equal(root.quality, pack([state]).quality)
    with pytest.raises(ValueError):
        planner.pick(Q, "A", menu, None, state, paths)


@torch.inference_mode()
def test_only_virtual_observation_is_reweighted_and_missing_never_writes():
    models, state, menu, _ = setup_replay()
    root = pack([state])
    action = torch.tensor([int(menu.first[0])])
    frozen = models.world
    for top in (False, True):
        z, w = ImaginedWorld(frozen, top, True).step(root, action)
        for field in ("near", "quality", "counts", "rays", "gram", "vote"):
            assert torch.equal(getattr(z, field)[0], getattr(root, field)[0])
        assert len(z.counts) == w.shape[1] == (2 if top else 4)
        assert (z.counts[1:].sum((1, 2)) == root.counts.sum() + 1).all()
        # Ray votes depend only on the predicted directions, not quality.
        pred, pw = ImaginedWorld(frozen, top, False).step(root, action)
        assert torch.equal(w, pw) and torch.equal(z.vote, pred.vote)
        assert not torch.equal(z.gram, pred.gram)


def data_for_report():
    rows = []
    for m in METHODS:
        for gallery in GALLERIES:
            for layout in reversed(range(24)):
                r = row(m, layout, gallery)
                if m == TOP and layout == 2:
                    r.update(
                        kind="confirm",
                        route="B@orbit_001",
                        meters=60.0,
                        outcome="false_confirm" if gallery == "absent3" else "correct_deliver",
                    )
                if m == FIXED and layout == 0 and gallery != "absent3":
                    r.update(kind="absent", outcome="false_absent")
                rows.append(r)
    expected = {case_key(r): r["visible"] for r in rows}
    return index_rows(rows, METHODS, expected, "B")


def test_pairing_cap_error_types_and_output(tmp_path):
    index = data_for_report()
    _, paired = paired_results(index, set(), set())
    by_key = {(r["method"], r["baseline"], r["gallery"]): r for r in paired if r["group"] == "all"}
    win = by_key[TOP, Q, "present3"]
    assert (win["gained"], win["lost"], win["correct_net"], win["route_changed"]) == (1, 0, 1, 1)
    assert win["saved_capped_m"] == 10.0
    assert by_key[TOP, Q, "absent3"]["false_confirm_net"] == 1
    assert by_key[TOP, Q, "absent3"]["saved_capped_m"] == 0
    assert by_key[FIXED, Q, "present4"]["false_absent_net"] == 1
    write_results(tmp_path, index, set(), set())
    rows = list(read_table(tmp_path / "summary_task_b.tsv"))
    risk = next(r for r in rows if r["gallery"] == "absent3" and r["method"] == TOP)
    assert risk["false_confirm_le_2"] == "False"
    assert float(risk["false_confirm_rate"]) == pytest.approx(1 / 24)
    assert "非盲测" in (tmp_path / "report.md").read_text(encoding="utf8")
    assert len(list(read_table(tmp_path / "paired_by_query_task_b.tsv.gz"))) == 15
    del index[BOTH][next(iter(index[BOTH]))]
    with pytest.raises(ValueError, match="unmatched"):
        paired_results(index, set(), set())


@pytest.mark.parametrize(
    "field,value", [("route", "X"), ("meters", 1.0), ("outcome", "wrong_confirm")]
)
def test_control_requires_same_closed_trace(field, value):
    control = row(Q, 0)
    key = case_key(control)
    check_control({key: control}, {key: dict(control)})
    with pytest.raises(ValueError, match="control drift"):
        check_control({key: dict(control, **{field: value})}, {key: control})


def test_runner_plan_publish_and_fail_closed_on_archive_drift(tmp_path, monkeypatch):
    import run_experiment8_confirm_branch_quality as runner
    from dinoexp.region_ab_data import read_json

    index = data_for_report()
    expected = {key: r["visible"] for key, r in index[Q].items()}
    rows = [dict(r) for by_key in index.values() for r in by_key.values()]
    query = rows[0]["query"]

    def fake_inputs(args):
        return (
            None,
            expected,
            index[Q],
            {query},
            {("scene_01", query)},
            dict(new_episodes=len(rows)),
        )

    monkeypatch.setattr(runner, "preflight", fake_inputs)
    out = tmp_path / "fresh"
    runner.main(["--plan-only", "--output", str(tmp_path / "plan")])
    assert read_json(tmp_path / "plan" / "run.json")["status"] == "preflight"
    monkeypatch.setattr(runner, "replay", lambda *_: [rows])
    runner.main(["--output", str(out)])
    assert read_json(out / "run.json")["verified_controls"] == 72
    assert len(list(read_table(out / "episodes_task_b.tsv.gz"))) == 288
    assert "Mini35" in (out / "report.md").read_text(encoding="utf8")
    interactions = list(read_table(out / "interaction_task_b.tsv"))
    v = next(r for r in interactions if r["group"] == "all" and r["gallery"] == "present3")
    assert int(v["correct_net"]) == -1 and float(v["saved_capped_m"]) == -10
    with pytest.raises(FileExistsError):
        runner.main(["--output", str(out)])
    rows[0]["route"] = "wrong"
    bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="control drift"):
        runner.main(["--output", str(bad)])
    assert not (bad / "report.md").exists()
    assert read_json(bad / "run.json")["status"] == "control_mismatch"
