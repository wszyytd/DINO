from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from dinoexp.confirm_cal_oof import auc_pairs, diagnose
from dinoexp import confirm_cal_training as calibration
from dinoexp.confirm_cal_training import (
    Block,
    examples,
    fit,
    fold_names,
    losses,
    sample_menu,
    route_probability,
)
from dinoexp.dispersed_board import Board, LAYOUTS
from dinoexp.dispersed_replay import Replay
from dinoexp.evidence_world_confirm_cal import (
    accounts,
    features,
    confirm_shares,
    rollout,
    SoftPlanner,
    FEATURES,
)
from dinoexp.evidence_world_data import Evaluator
from dinoexp.evidence_world_heads import Belief
from dinoexp.evidence_world_model import WorldModel
from dinoexp.evidence_world_policy import suffix_values
from test_dispersed_planning import FROZEN, ELIM, fixture


def test_sampling_has_full_support_and_known_inclusion_weights():
    _, xyz = fixture()
    m = Board(xyz, LAYOUTS[0]).menu([], 300.0)
    # Check which options were offered to the RNG, including routes it did not draw.
    offered = []

    class Recorder:
        def choice(self, group, take, replace):
            assert not replace
            offered.extend(group.tolist())
            return group[-take:]

    for rng in (Recorder(), np.random.default_rng(0)):
        sub, w = sample_menu(m, rng, 2)
        assert len(sub.first) == len(w)
        assert w.sum() == pytest.approx(1.0)
        for mask, full in (
            (~sub.two, ~m.two),
            (
                sub.two & (sub.first // 24 == sub.last // 24),
                m.two & (m.first // 24 == m.last // 24),
            ),
            (
                sub.two & (sub.first // 24 != sub.last // 24),
                m.two & (m.first // 24 != m.last // 24),
            ),
        ):
            assert w[mask].sum() == pytest.approx(full.mean())
    assert sorted(offered) == list(range(len(m.first)))


def test_feature_equivariance_no_labels_and_no_future_photos():
    rng = np.random.default_rng(12)
    v = [rng.uniform(size=(5, 3)) for _ in range(7)]
    ix = [2, 0, 1]

    def make(v):
        return features(*v[:5], (v[5][0], v[6][0]), v[6] > 0.5, 2)

    assert np.array_equal(make([a[:, ix] for a in v]), make(v)[:, ix])
    a, xyz = fixture()

    class RootOnly(dict):
        def __getitem__(self, k):
            assert k.startswith(("probe_", "descent_000/"))
            return super().__getitem__(k)

    sim = Replay("scene_03", replace(a, features=RootOnly(a.features)), xyz)
    c = next(c for c in sim.cases() if c.gallery == "present3")
    paths = ((0,),) * 3
    menu = sim.board(c.kept, c.layout).menu([], 300.0)
    reader = Evaluator(sim)
    bundle = SimpleNamespace(
        world=WorldModel().eval(), belief=Belief().eval(), setting=("ratio", 10.0)
    )
    prob = Constant(0.04)
    picks = [
        SoftPlanner(bundle, prob, FROZEN, ELIM).pick(
            "wm_2step_soft", "B", menu, None, reader.state(replace(c, goal=k), paths), paths
        )
        for k in (-1, 0)
    ]
    assert picks[0] == picks[1]


def test_soft_accounts_conserve_mass_and_pending_absence():
    s = np.array([[0.7, 0.4, 0.2], [0.4, 0.2, 0.3], [0.7, 0.6, 0.4]])
    g = np.array([[20.0, 20.0, 20.0], [20.0, 20.0, 20.0], [130.0, 130.0, 130.0]])
    near = np.ones_like(s, bool)
    belief = np.tile([0.45, 0.2, 0.15, 0.2], (3, 1))
    q = np.array([[0.1, 0.2, 0.1], [0.1, 0.2, 0.1], [0.9, 0.8, 0.3]])
    vec, alive, good, bad, pending, _ = accounts(
        q, s, g, near, belief, FROZEN, ELIM, "A", np.ones(3, bool), 1.0
    )
    assert np.allclose(alive + good + bad + pending, 1.0)
    assert pending[0] == pytest.approx(0.6 * 0.2)
    assert good[1] == pytest.approx(q[1] @ belief[1, :3] + 0.6 * 0.2)
    assert vec[2].sum() == pytest.approx(1.0)
    assert vec[2] == pytest.approx([0.45, 0.4, 0.15])
    assert good[2] == pytest.approx(vec[2] @ belief[2, :3])
    assert bad[2] == pytest.approx(1 - good[2])
    with pytest.raises(ValueError):
        confirm_shares(np.array([[1.2, -0.1]]))


class Constant:
    def __init__(self, p):
        self.p = p

    def predict(self, x):
        return np.full(x.shape[:-1], self.p)


class Hard:
    def __init__(self, gate):
        self.gate = gate

    def predict(self, x):
        s = x[..., 0]
        winner = s.argmax(-1)[:, None] == np.arange(s.shape[1])
        return (
            winner
            & (s >= self.gate.tau_s)
            & (x[..., 1] <= self.gate.theta_max)
            & (x[..., 2] >= self.gate.tau_m)
        ).astype(float)


def test_recursive_mass_and_hard_limit_for_both_tasks():
    a, xyz = fixture()
    sim = Replay("scene_03", a, xyz)
    c = next(c for c in sim.cases() if c.gallery == "present3")
    paths = ((0,),) * 3
    state = Evaluator(sim).state(c, paths)
    menu = sim.board(c.kept, c.layout).menu([], 300.0)
    b = SimpleNamespace(world=WorldModel().eval(), belief=Belief().eval())
    ix = np.r_[np.flatnonzero(~menu.two), np.flatnonzero(menu.two)[:12]]
    f, l, two = menu.first[ix], menu.last[ix], menu.two[ix]
    gate = replace(FROZEN, tau_abs=-2.0, tau_s=0.25)
    for task in "AB":
        ref = suffix_values(b.world, b.belief, state, f, l, two, gate, ELIM, task)
        u, _ = rollout(b, Hard(gate), state, f, l, two, gate, ELIM, task)
        assert u == pytest.approx(ref, abs=3e-6)
    _, p = rollout(b, Constant(0.1), state, f, l, two, gate, ELIM, "B")
    assert np.allclose(p[~two], 0.1)
    assert np.allclose(p[two], 0.1 + 0.7 * 0.1)

    def check_training_tree(ids, x, mass, live):
        prob = route_probability(
            torch.full(x.shape[:-1], 0.1), torch.from_numpy(mass), torch.from_numpy(live)
        )
        assert prob.numpy() == pytest.approx(p[ids], abs=1e-6)

    rollout(b, None, state, f, l, two, gate, ELIM, "B", observe=check_training_tree)
    _, p = rollout(b, Constant(0.5), state, f, l, two, gate, ELIM, "B")
    assert np.allclose(p, 1 / 3)


def test_training_scopes_are_checked_before_replay_and_auc_ties():
    assert set(fold_names("scene_03")) == {"scene_04", "scene_05"}
    with pytest.raises(ValueError):
        fold_names("scene_07")
    with pytest.raises(ValueError):
        examples(SimpleNamespace(name="scene_01"), None, None, None)
    with pytest.raises(ValueError):
        diagnose(SimpleNamespace(name="scene_01"), [], None, None, None, None)
    with pytest.raises(ValueError):
        fit({}, ["scene_07"], (0, 0.01))
    assert auc_pairs(np.array([0.4, 0.5]), np.array([0.2, 0.5])) == pytest.approx((2.5, 4))


def test_lightweight_heads_fit_only_training_blocks_and_serialize():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 4, 3, len(FEATURES))).astype("f")
    weights = np.full((100, 4), 0.25, dtype="f")
    block = Block(
        x,
        weights,
        (x[:, 0, :, 0] > 1.5).astype("f"),
        np.ones(100, dtype="f"),
        np.empty((100, 0), bool),
    )
    for spec in ((0, 0.001), (8, 0.01)):
        cal = fit({"scene_03": [block]}, ["scene_03"], spec, epochs=2)
        assert np.isfinite(losses(cal, [block])).all()
        assert cal.record()["features"] == FEATURES


def test_held_labels_cannot_choose_own_head(monkeypatch):
    calls = []
    held = "scene_05"

    def fit_sentinel(data, names, spec):
        assert held not in names
        calls.append((tuple(names), spec))
        return spec

    monkeypatch.setattr(calibration, "fit", fit_sentinel)

    def loss_sentinel(spec, scene):
        best = calibration.SPECS[-1] if scene == held else calibration.SPECS[0]
        return [float(spec != best), 0.01]

    monkeypatch.setattr(calibration, "losses", loss_sentinel)
    head, diag = calibration.select_fold({s: s for s in calibration.TRAIN}, held)
    assert head == calibration.SPECS[0] and diag["selected"] == 0
    assert diag["outer"][-1][0] < diag["outer"][0][0]
    assert all(any(len(names) == n for names, _ in calls) for n in (1, 2))
