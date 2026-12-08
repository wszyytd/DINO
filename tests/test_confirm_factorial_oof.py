from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dinoexp import confirm_cal_training
from dinoexp.confirm_event_head import EventHead, action_inputs, examples, fit_head
from dinoexp.confirm_factorial import METHODS, FactorialPlanner, fixed_prefix
from dinoexp.confirm_factorial_report import summarize, write_report
from dinoexp.dispersed_board import Menu
from dinoexp.dispersed_replay import Replay
from dinoexp.evidence_world_data import Evaluator, State
from dinoexp.evidence_world_model import pack
from dinoexp.world_confirm_audit import oracle_menu
from test_dispersed_planning import ELIM, FROZEN, fixture


def one_case():
    archive, offsets = fixture()
    sim = Replay("scene_03", archive, offsets)
    case = next(c for c in sim.cases() if c.gallery == "present3")
    return sim, case


def test_same_sampled_prefixes_weights_and_first_event_labels_as_calibrator(monkeypatch):
    sim, _ = one_case()
    expected = []

    # Intercept the archived sampler's rollout callback, without fitting any model.
    def capture(models, cal, state, first, last, two, gate, threshold, task, observe):
        n = len(state.cars)
        expected.append((first // 24, last // 24, two.copy()))
        # Unique grouping for this callback is unnecessary; use one branch for every route.
        observe(
            np.arange(len(first)),
            np.zeros((len(first), 1, n, 1)),
            np.ones((len(first), 1)),
            np.empty((len(first), 0)),
        )

    monkeypatch.setattr(confirm_cal_training, "rollout", capture)
    groups, counts = confirm_cal_training.examples(sim, None, FROZEN, ELIM)
    rows, ours = examples(sim, FROZEN)
    assert ours == dict(counts)
    for r, (a, b, two) in zip(rows, expected, strict=True):
        np.testing.assert_array_equal(r.cars, np.stack((a, b), axis=1))
        np.testing.assert_array_equal(r.two, two)
    for block in groups:
        n = block.y.shape[1]
        same = [r for r in rows if len(r.state.cars) == n]
        y = torch.cat([r.events for r in same])[:, None] == torch.arange(n)
        np.testing.assert_array_equal(y, block.y)
        np.testing.assert_allclose(torch.cat([r.weights for r in same]), block.weight)


def test_candidate_symmetry_mask_and_fold_isolation():
    sim, c = one_case()
    root = Evaluator(sim).state(c, ((0,),) * 3)
    menu = sim.board(c.kept, c.layout).menu([], 300)
    # Permute the gallery and both public action IDs together.
    perm = np.array([2, 0, 1])
    inverse = np.argsort(perm)

    def remap(x):
        return inverse[x // 24] * 24 + x % 24

    changed = replace(menu, first=remap(menu.first), last=remap(menu.last))
    head = EventHead().eval()

    def probabilities(state, m):
        s = pack([state])
        geo, cars = action_inputs(s, m)
        n = len(cars)
        with torch.no_grad():
            return head(
                head.encoder(s).expand(n, -1, -1),
                s.mask.expand(n, -1),
                geo,
                cars,
                torch.from_numpy(m.two),
            )

    old = probabilities(root, menu)
    new = probabilities(State(tuple(root.cars[i] for i in perm), root.ref), changed)
    torch.testing.assert_close(new[:, :3], old[:, perm])
    assert (new[:, 3] == 0).all() and (new.sum(-1) <= 1).all()
    with pytest.raises(ValueError, match="other two"):
        fit_head("scene_03", [SimpleNamespace(scene="scene_03")])
    with pytest.raises(ValueError, match="03/04/05"):
        fit_head("scene_07", [])


def test_horizon_uses_common_ratio_and_updates_after_real_look():
    sim, c = one_case()
    menu = Menu(
        np.array([0, 1, 0]),
        np.array([0, 1, 1]),
        np.array([False, False, True]),
        np.array([11.0, 10.0, 20.0]),
        np.array([11.0, 10.0, 11.0]),
    )
    root = Evaluator(sim).state(c, ((0,),) * 3)

    class Head:
        def predict(self, state, m):
            after = any(car.near_observed for car in state.cars)
            return np.where(m.two, 0.95, np.where(m.first == int(not after), 0.5, 0.2))

    planner = FactorialPlanner(SimpleNamespace(setting=("ratio", 10.0)), None, Head(), FROZEN, ELIM)
    paths = ((0,),) * 3
    assert planner.choose("direct_1step", menu, root, paths) == 1
    assert planner.choose("direct_2step", menu, root, paths) == 2
    after = ((0, 1), (0,), (0,))
    assert planner.choose("direct_1step", menu, Evaluator(sim).state(c, after), after) == 0


def test_fixed_prefix_separates_preselected_from_true_replanning():
    sim, c = one_case()
    board = sim.board(c.kept, c.layout)
    menu = board.menu([], 300)
    paths = ((0,),) * board.n
    y, *_ = oracle_menu(sim.book, c, paths, menu, FROZEN)
    success = y == c.goal
    first = menu.first[0]
    old = dict(
        prefix="[]",
        first=str(first),
        second="",
        suffix_ok=str(bool(success[0])),
        first_ok=str(bool(success[menu.first == first].any())),
    )
    row = dict(
        prefix="[]",
        query=sim.a.queries[c.q],
        moves=0,
        meters=0,
        routes=len(y),
        success=int(success.sum()),
    )

    class Station:
        gate = FROZEN

        def choose(self, method, menu, state, paths):
            return 0

    got = fixed_prefix(Evaluator(sim), c, Station(), row, old)
    assert [r["method"] for r in got] == list(METHODS)
    assert all((r["preselected_ok"] is None) == r["method"].endswith("1step") for r in got)
    assert all((r["replanned_ok"] is None) == r["method"].endswith("2step") for r in got)
    with pytest.raises(ValueError, match="different legal menu"):
        fixed_prefix(Evaluator(sim), c, Station(), dict(row, success=-1), old)


def test_reports_count_absent_confirmations_and_cap_errors(tmp_path):
    base = dict(
        scene="scene_03",
        query="q",
        gallery="present3",
        layout=0,
        moves=0,
        success=1,
        requires_second=True,
        first_ok=True,
    )
    prefix = [
        dict(
            base,
            method=m,
            preselected_ok=True if m.endswith("2step") else None,
            replanned_ok=True if m.endswith("1step") else None,
        )
        for m in METHODS
    ]
    episodes = [
        dict(
            scene="scene_03",
            query="q",
            gallery="absent3",
            layout=i,
            method=m,
            outcome="false_confirm" if i == 0 else "correct_absent",
            meters=60.0,
        )
        for i in range(24)
        for m in METHODS
    ]
    opp, closed = summarize(prefix, episodes)
    assert closed[0]["false_confirm_rate"] == 1 / 24 and closed[0]["capped_m"] == 70
    assert opp[0]["planned_rate"] is None
    with pytest.raises(ValueError, match="incomplete"):
        summarize(prefix, episodes[:-1])
    present = [
        dict(row, gallery=gallery, outcome="continue" if row["layout"] == 0 else "correct_deliver")
        for gallery in ("present3", "present4")
        for row in episodes
    ]
    write_report(tmp_path, prefix, episodes + present)
    assert (tmp_path / "paired_prefix_deltas.tsv").is_file()
    assert "300 模拟米" in (tmp_path / "report.md").read_text(encoding="utf8")
