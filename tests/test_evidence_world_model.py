"""Writer/learner and closed-loop protocol regression tests."""

from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_training import ValueHead
from dinoexp.evidence_world_closed import episode, Models, Planner, METHODS_A
from dinoexp.evidence_world_data import Evaluator, State, exploration
from dinoexp.evidence_world_heads import Belief, DirectHead, fit_readouts
from dinoexp.evidence_world_model import WorldModel, pack, virtual_write, fit_world
from dinoexp.evidence_world_policy import utility_accounts, suffix_values
from dinoexp.evidence_memory_lite import EvidenceMemory
from dinoexp.direction_protocol import TRAIN
from test_dispersed_planning import FROZEN, ELIM, fixture


def test_all_planners_only_receive_visited_state_and_public_menu():
    archive, offset = fixture()

    class RootAccess(dict):
        def __getitem__(self, key):
            if not key.startswith(("descent_000/", "probe_")):
                raise AssertionError(f"unvisited image read: {key}")
            return super().__getitem__(key)

    sim = Replay("scene_03", replace(archive, features=RootAccess(archive.features)), offset)
    case = next(c for c in sim.cases([0]) if c.gallery == "present3")
    paths = ((0,),) * len(case.kept)
    reader = Evaluator(sim)
    menu = sim.board(case.kept, case.layout).menu([], 300.0)
    public = sim.book.public(case.kept, case.q, paths)
    bundle = Models(
        WorldModel(),
        Belief(),
        DirectHead(),
        DirectHead(),
        ValueHead(np.zeros(18), np.ones(18), np.zeros((19, 5))),
        ("ratio", 10.0),
    )
    for method in METHODS_A:
        state = reader.state(case, paths)
        planner = Planner(bundle, FROZEN, ELIM)
        selected = planner.pick(method, "A", menu, public, state, paths)
        assert selected in menu.first
        # A gallery's secret target can change without changing a policy input.
        other = replace(case, goal=-1)
        assert selected == Planner(bundle, FROZEN, ELIM).pick(
            method, "A", menu, public, reader.state(other, paths), paths
        )


def test_three_accounts_and_task_b_progress():
    # Only candidate 2 is close enough and weak enough to be dropped.
    scores = np.array([[0.51, 0.5, 0.2]])
    gap = np.array([[90.0, 90.0, 10.0]])
    near = np.ones((1, 3), bool)
    belief = np.array([[0.4, 0.2, 0.1, 0.0, 0.3]])
    terms = (scores, gap, near, belief, FROZEN, ELIM)
    live = np.ones(3, bool)
    stop, good, bad, pending, _ = utility_accounts(*terms, "A", live, 1.0)
    assert stop[0] and (good[0], bad[0], pending[0]) == pytest.approx((0.6, 0.1, 0.3))
    assert not utility_accounts(*terms, "B", live, 1.0)[0][0]
    for score, angle, expected in (
        ([0.9, 0.2, 0.1], [0.0, 0.0, 0.0], 0.4),
        ([0.2, 0.2, 0.1], [0.0, 0.0, 0.0], 0.3),
    ):
        stop, good, bad, pending, _ = utility_accounts(
            np.array([score]), np.array([angle]), near, belief, FROZEN, ELIM, "B", live, 1.0
        )
        assert stop[0] and (good[0], bad[0], pending[0]) == pytest.approx(
            (expected, 1 - expected, 0.0)
        )


def test_b_runs_past_a_shortlist_and_reveals_only_chosen_car(monkeypatch):
    a, offsets = fixture()
    sim = Replay("scene_03", a, offsets)
    case = next(c for c in sim.cases([0]) if c.gallery == "present3")
    reader = Evaluator(sim)

    def gate(scores, gaps, g, threshold, near):
        return ("confirm", (0,)) if near.any() else ("shortlist", (0, 1))

    monkeypatch.setattr("dinoexp.evidence_world_closed.decision", gate)
    planner = SimpleNamespace(
        gate=FROZEN, threshold=ELIM, pick=lambda method, task, menu, *rest: menu.first[0]
    )
    ra, _ = episode(reader, case, planner, "geometry_cross", "A")
    rb, _ = episode(reader, case, planner, "geometry_cross", "B")
    assert (ra["kind"], ra["meters"], ra["step"]) == ("shortlist", 0, 1)
    assert rb["kind"] == "confirm" and rb["step"] == 2 and rb["meters"] > 0
    assert len(rb["route"].split(",")) == 1


def test_virtual_writer_matches_numpy_and_keeps_nonvisited_cars():
    rng = np.random.default_rng(9302)
    world = rng.normal(size=(25, 3))
    world /= np.linalg.norm(world, axis=1, keepdims=True)
    ref = np.array([1.0, 0.0, 0.0])
    lite = EvidenceMemory.empty(world)
    # Eight different directions, then an old-old merge, near-merge and missing.
    deg = [0, 30, 75, 120, 165, 210, 255, 300, 345, 343]
    for station, angle in enumerate(deg):
        ray = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0.0])
        if station == 8:
            ray = np.array([0.0, 0.0, 1.0])
        new = rng.normal(size=10)
        new /= np.linalg.norm(new)
        if station == 0:
            lite = lite.write(0, True, ray, 2.0, [2 * new[0]])
            continue
        state = pack([State((lite, lite, lite), ref)])
        # Sample compatible cosines in the actual Gram span plus its complement.
        d, U = np.linalg.eigh(lite.gram)
        coords = U * np.sqrt(d.clip(0))
        extended = np.pad(coords, ((0, 0), (0, 1)))
        arrival = rng.normal(size=extended.shape[1])
        arrival /= np.linalg.norm(arrival)
        products = extended @ arrival
        q = float(station + 1)
        c = products / np.sqrt(lite.gram.diagonal())
        cos = np.pad(c, (0, 9 - len(c)))[None]
        nxt = virtual_write(
            state,
            torch.tensor([station - 1]),
            torch.tensor([True]),
            torch.tensor(ray[None]),
            torch.tensor([q], dtype=torch.float64),
            torch.tensor(cos),
        )
        lite = lite.write(station, True, ray, q, products * q)
        used = len(lite.counts)
        np.testing.assert_allclose(nxt.gram[0, 0, : used + 1, : used + 1], lite.gram, atol=1e-8)
        np.testing.assert_allclose(nxt.rays[0, 0, :used], lite.rays, atol=1e-10)
        np.testing.assert_allclose(nxt.vote[0, 0], [lite.vote.real, lite.vote.imag], atol=1e-10)
        for f in fields(state):
            if f.name != "ref":
                assert torch.equal(getattr(nxt, f.name)[:, 1:], getattr(state, f.name)[:, 1:])
    assert len(lite.counts) == 8


def test_psd_rollout_missing_no_write_and_permutation():
    a, offsets = fixture()
    sim = Replay("scene_03", a, offsets)
    case = next(c for c in sim.cases([0]) if c.gallery == "present3")
    state = Evaluator(sim).state(case, ((0,),) * 3)
    p = pack([state])
    wm = WorldModel()
    after, w = wm.step(p, torch.tensor([1]))
    for field in fields(p):
        assert torch.equal(getattr(p, field.name)[0], getattr(after, field.name)[0])
    after2, child = wm.step(after, torch.tensor([2]).repeat(w.shape[1]))
    assert torch.linalg.eigvalsh(after2.gram).min().item() >= -1e-8
    assert torch.all(w > 0) and torch.all(child > 0)
    belief = Belief()
    perm = [2, 0, 1]
    with torch.no_grad():
        bp = belief(p)[0]
        swapped = belief(pack([State(tuple(state.cars[i] for i in perm), state.ref)]))[0]
    torch.testing.assert_close(swapped, bp[perm + [3, 4]])
    assert bp[3] == 0 and bp.sum().item() == pytest.approx(1.0)
    v = suffix_values(
        wm,
        belief,
        state,
        np.array([1, 1]),
        np.array([1, 2]),
        np.array([False, True]),
        FROZEN,
        ELIM,
        "B",
    )
    assert len(v) == 2 and np.isfinite(v).all()


def test_isolated_training_and_public_network_boundary():
    torch.set_num_threads(1)
    by = {
        s: exploration(
            Replay(s, *fixture(s)), prefix_steps=(0,), per_kind=1, gate=FROZEN, threshold=ELIM
        )
        for s in TRAIN
    }
    samples = by[TRAIN[0]]
    with pytest.raises(ValueError, match="isolation"):
        fit_world([replace(samples[0], group=("scene_07", 0, "present3", 0))], epochs=1)
    wm = fit_world(samples, epochs=1)
    belief, direct, retrained, diag = fit_readouts(by, FROZEN, ELIM, 1, 12)
    assert all(r["held"] not in r["fit"] for r in diag["belief_oof"])
    assert all(torch.isfinite(p).all() for p in wm.parameters())
    with pytest.raises(ValueError):
        fit_readouts({**by, "scene_01": samples}, FROZEN, ELIM, 1, 12)
    assert {f.name for f in fields(pack([samples[0].state]))} == {
        "mask",
        "near",
        "counts",
        "quality",
        "rays",
        "gram",
        "vote",
        "world",
        "ref",
    }
    shuffled = [replace(s, goal=-1 if s.goal >= 0 else 0) for s in samples]
    independently_fit = fit_world(shuffled, epochs=1)
    for a, b in zip(wm.parameters(), independently_fit.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert isinstance(direct, DirectHead) and isinstance(retrained, DirectHead)
    assert isinstance(belief, Belief)
