import csv
from copy import deepcopy
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from dinoexp.active_view_replay import estimated_views, pick
from dinoexp.direction_protocol import TRAIN
from dinoexp.forecast_models import BINS, fit, forecasts, geometric_centers
from dinoexp.forecast_policy import ALL, ReplayPlanner, best, utility
from dinoexp.forecast_results import hard_queries, winrate
from dinoexp.forecast_views import Menu, Photos, audit_oracle, galleries, revealed_outcomes
from dinoexp.online_stopping_rules import Gate
from dinoexp.two_step_forks import replay_forks, route_tree
from run_experiment8_route_predictors import calibrate, run
from test_online_stopping import toy_scene


GATE = Gate("C", 0.85, 0.0, 60.0, 0.55, 45.0)


def small_scene():
    s = toy_scene()
    # Keep all 25 station IDs for the frozen direct baseline. Restrict the
    # toy menu to nearby orbit_000/001 and a descent frame.
    xyz = np.array([[1000.0 + 100 * i, 0.0, 0.0] for i in range(25)])
    xyz[[0, 1, 7, 8, 9]] = [[0, 0, 0], [0, 0, 4], [5, 0, 0], [-5, 0, 0], [0, 5, 0]]
    return replace(s, xyz=xyz)


@pytest.fixture(scope="module")
def experiment():
    s = small_scene()
    m = Menu.from_scene(s)
    h = fit({k: s for k in TRAIN}, {k: m for k in TRAIN})
    return s, m, h


def test_splits_equal_gallery_training_and_geometry_midpoint(experiment):
    s, m, h = experiment
    ep = galleries(np.repeat(np.arange(4), 6), 4)
    a = ep.keep.reshape(3, 24, 4)
    assert a[0].all() and (a[1:].sum(2) == 3).all()
    assert not a[1, np.arange(24), ep.goal[:24]].any()
    assert a[2, np.arange(24), ep.goal[:24]].all()
    for i in range(4):
        assert np.all((~a[2, i * 6 : i * 6 + 6]).sum(0)[np.arange(4) != i] == 2)
    with pytest.raises(ValueError, match="training scenes"):
        fit({"scene_07": s}, {"scene_07": m})
    with pytest.raises(ValueError, match="exactly"):
        calibrate({"scene_07": s}, {"scene_07": m}, GATE)
    bank = Photos(s, "uniform").reveal(None, 0).banks[0]
    bank.slots["ray"][0] = [1.0, 0.0, 0.0]

    def ray(angle):
        v = np.deg2rad(angle)
        return np.array([np.cos(v), np.sin(v), 0.0])

    mid = geometric_centers(bank, [ray(20)])
    assert len(mid) == 1 and len(geometric_centers(bank, [ray(23)])) == 2
    np.testing.assert_allclose(mid[0] / np.linalg.norm(mid[0]), ray(10))
    assert 0.4 < h.appearance.coef.size / h.evidence.coef.size < 2.5


def test_hidden_frames_do_not_change_root_rank_or_real_banks(experiment):
    s, m, h = experiment
    ep = galleries(s.truth, 4)
    s2 = replace(s, observations=[s.observations[0]] + [[] for _ in s.frames[1:]], oracle_rays=None)
    original = Photos(s, "uniform")
    # Perturb every hidden crop, its quality and measured direction by removing
    # the entire future observation. Even the oracle station rays are unavailable.
    root = original.reveal(None, 0)
    saved = deepcopy(root)

    class RootOnly(Photos):
        def reveal(self, previous, frame):
            assert previous is None and frame == 0
            return super().reveal(previous, frame)

    a = ReplayPlanner(RootOnly(s, "uniform"), m, ep, GATE, h)
    b = ReplayPlanner(RootOnly(s2, "uniform"), m, ep, GATE, h)
    methods = [(n, "open") for n in ("appearance", "evidence", "geometry", "unchanged")]
    x, y = a.run((0.2, 1.0), methods), b.run((0.2, 1.0), methods)
    for key in x:
        np.testing.assert_equal(x[key].rank, y[key].rank)
        np.testing.assert_equal(x[key].route, y[key].route)
    forecasts(root, original.public(root), [(7,), (8,), (7, 8)], h)
    for x, y in zip(saved.banks, root.banks, strict=True):
        np.testing.assert_equal(x.buffer, y.buffer)
    np.testing.assert_equal(root.votes, saved.votes)


def test_distributions_slot_sets_and_omitted_candidate(experiment):
    s, m, h = experiment
    p = Photos(s, "uniform")
    state = p.reveal(None, 0)
    pub = p.public(state)
    ep = galleries(s.truth, 4)
    pred = forecasts(state, pub, [(7,), (8,), (7, 8)], h)
    d = pred["evidence"]
    np.testing.assert_allclose(d.probabilities.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(d.mean, d.probabilities @ BINS, atol=1e-6)
    assert (d.std >= 0).all() and ((d.gap >= 0) & (d.gap <= 180)).all()
    np.testing.assert_equal(pred["unchanged"].mean[0], pred["unchanged"].mean[-1])
    # Neither changing a withheld car nor permuting its neighbors' slot order
    # alters the usable information in the rest of the gallery.
    changed = deepcopy(state)
    changed.banks[0].slots["feature"] *= -1
    out = forecasts(changed, pub, [(7,), (8,), (7, 8)], h)
    omitted = ~ep.keep[:, 0]
    for name in pred:
        args = (ep, GATE, (0.2, 1.0), name == "geometry")
        np.testing.assert_allclose(
            utility(pred[name], *args)[:, omitted], utility(out[name], *args)[:, omitted]
        )
    one = p.reveal(state, 7)
    perm = deepcopy(one)
    for bank in perm.banks:
        bank.slots[:] = bank.slots[::-1].copy()
    q1 = forecasts(one, p.public(one), [(8,)], h)
    q2 = forecasts(perm, p.public(perm), [(8,)], h)
    for name in q1:
        np.testing.assert_allclose(q1[name].mean, q2[name].mean, atol=1e-5)
    np.testing.assert_allclose(pub.proposals, estimated_views(s.world_rays, state.votes))


def test_closed_loop_uses_revealed_first_and_frozen_native_pick(experiment):
    s, m, h = experiment
    p = Photos(s, "uniform")
    ep = galleries(s.truth, 4)
    # A synthetic high threshold keeps both observations live for this structural check.
    keep_open = Gate("C", 1.1, 0, 60.0, -1.1, 45.0)
    runner = ReplayPlanner(p, m, ep, keep_open, h)
    choices = runner.run((0.2, 1.0))
    for method in ("appearance", "evidence", "geometry", "unchanged"):
        joint = choices[method, "open"]
        closed = choices[method, "replan"]
        np.testing.assert_equal(joint.intended, closed.intended)
        np.testing.assert_equal(m.first[joint.route], m.first[closed.route])
        for policy in ("repeat", "replan"):
            ch = choices[method, policy]
            for a in np.unique(m.first[ch.route]):
                observed = p.reveal(p.reveal(None, 0), a)
                frames = m.second[m.first == a]
                predicted = forecasts(observed, p.public(observed), [(b,) for b in frames], h)[
                    method
                ]
                values = utility(predicted, ep, keep_open, (0.2, 1.0), method == "geometry")
                want = frames[best(values, m.total_m[m.first == a], frames)]
                live = m.first[ch.route] == a
                np.testing.assert_equal(m.second[ch.route[live]], want[live])
    root = p.reveal(None, 0)
    pub = p.public(root)
    fs = np.unique(m.first)
    actual = m.first[choices["active_weighted", "native"].route]
    for j, q in enumerate(ep.query):
        k = ep.keep[j]
        banks = [b for b, use in zip(root.banks, k, strict=True) if use]
        f = pub.refs[q : q + 1]
        r = pub.ref_rays[q : q + 1]
        from dinoexp.osnet_slot_memory import unit_rows

        centers = [unit_rows(b.slots["ray"]) for b in banks]
        scores = np.column_stack([b.scores(f, r)["max_cosine"] for b in banks])
        expected = pick(
            "active_weighted",
            fs,
            np.linalg.norm(pub.xyz[fs] - pub.xyz[0], axis=1),
            pub.proposals[fs][:, k],
            centers,
            r,
            scores,
        )
        assert actual[j] == expected[0]
    np.testing.assert_equal(m.first[choices["direct_low_orbit", "native"].route], 7)
    np.testing.assert_equal(m.second[choices["direct_low_orbit", "native"].route], 8)


def test_paired_end_to_end_and_artifacts(experiment, tmp_path):
    s, m, _ = experiment
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("scene_07", "scene_01"):
        rr = replay_forks(name, s, route_tree(s.xyz), GATE)
        np.savez(
            raw / f"{name}.npz",
            predictions=rr.predictions,
            end_nodes=rr.end_nodes,
            frame=[v.frame for v in rr.nodes],
            step=[v.step for v in rr.nodes],
            parent=[v.parent for v in rr.nodes],
        )
    scenes = {name: s for name in (*TRAIN, "scene_07", "scene_01")}
    run(
        scenes,
        {n: s for n in ("scene_07", "scene_01")},
        dict.fromkeys(scenes, m),
        GATE,
        tmp_path,
        tmp_path,
        dict.fromkeys(("scene_07", "scene_01"), set(s.queries)),
        set(s.queries),
    )
    assert set(json.loads((tmp_path / "calibration.json").read_text())["train"]) == set(TRAIN)
    with gzip.open(tmp_path / "episodes.tsv.gz", "rt") as f:
        ep = list(csv.DictReader(f, delimiter="\t"))
    assert len(ep) == len(ALL) * 4 * 3 * len(s.queries)
    assert all(float(r["meters"]) <= 28 and int(r["step"]) in (1, 2, 3) for r in ep)
    with (tmp_path / "summary.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        assert sum(int(r[k]) for k in ("correct", "wrong", "undecided")) == int(r["n"])
    with (tmp_path / "hard20.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == len(ALL) * 4 * len(s.queries)
    assert (tmp_path / "heads.npz").is_file() and (tmp_path / "report.md").is_file()
    with (tmp_path / "forecast_errors.tsv").open() as f:
        errors = list(csv.DictReader(f, delimiter="\t"))
    assert any(r["crps"] and float(r["crps"]) >= 0 for r in errors)
    sr = galleries(s.truth, 4)
    labels = revealed_outcomes(Photos(s, "uniform"), m, sr, GATE)
    audit_oracle(labels, m, raw / "scene_01.npz", len(s.queries))
    np.testing.assert_allclose(
        winrate(np.array([1.0, 1.0, 0.0]), np.array([True, False, False])), (0.75, 2)
    )


def test_locked_challenge():
    p = Path(__file__).resolve().parents[1] / "out/experiment8_two_step_forks_ha0tbioi/raw"
    if not p.exists():
        pytest.skip("optional published fork archive")
    assert len(hard_queries(p / "scene_07.npz")) == 10
    x = hard_queries(p / "scene_01.npz")
    assert len(x) == 10 and "probe_014/scene_01:B" in x


def test_mini_pair_uses_absent_prefix_even_when_present_policy_goes_elsewhere():
    from dinoexp.forecast_policy import Choice
    from dinoexp.forecast_results import scene_results
    from test_two_step_forks import controlled_scene

    scene = controlled_scene()
    menu = Menu.from_scene(scene)
    ep = galleries(scene.truth, 4)
    actual = revealed_outcomes(Photos(scene, "uniform"), menu, ep, GATE)
    n = len(scene.queries)
    # Absent B chooses station 1. Present B chooses station 2 and commits correctly.
    route = np.zeros(3 * n, int)
    route[1] = 1
    choices = {k: Choice(route.copy(), route.copy(), np.zeros((2, 3 * n))) for k in ALL}
    _, _, _, mini = scene_results(
        "scene_01", "pred/pred", scene, menu, ep, actual, choices, set(), {"b"}
    )
    assert len(mini) == len(ALL)
    for row in mini:
        assert row["absent_step"] == 2 and row["absent_m"] == 7
        assert row["present4_same_prefix"] == "false_absent" and row["present4_same_prefix_m"] == 7
        assert row["present4_own_policy"] == "true_commit" and row["present4_own_m"] == 11
        if row["policy"] == "open":
            assert row["present4_committed_plan"] == "false_absent"


def test_archived_real_scene07_primary_outcomes_and_diagnostic_geometry():
    from dinoexp.active_view_replay import load_inputs
    from dinoexp.five_scene_data import EXCLUDED
    from dinoexp.forecast_views import with_truth
    from dinoexp.region_ab_data import read_json
    from run_experiment8_two_step_forks import frozen_gate

    root = Path(__file__).resolve().parents[1]
    out = root / "out"
    data = root / "data/multicar_descent_orbit_v1"
    archive = out / "experiment8_osnet_stream_iy9y5hpn"
    raw = out / "experiment8_two_step_forks_ha0tbioi/raw/scene_07.npz"
    direction = out / "experiment8_predicted_direction_394fk9_c"
    baseline = out / "experiment8_online_stopping_mw_iponb"
    if not all(
        p.is_file()
        for p in (
            raw,
            archive / "features.npy",
            direction / "run.json",
            baseline / "calibration.json",
            data / "dataset_manifest.json",
        )
    ):
        pytest.skip("optional local experiment archives")
    s = load_inputs(data, archive, direction)
    with np.load(raw) as z:
        q = z["queries"][~z["absent"]].tolist()
    s = replace(
        s,
        queries=q,
        truth=s.truth[[s.queries.index(k) for k in q]],
        observations=[[x for x in obs if x[1] not in EXCLUDED] for obs in s.observations],
    )
    menu = Menu.from_scene(s, raw)
    results = revealed_outcomes(
        Photos(s, "uniform"), menu, galleries(s.truth, 4), frozen_gate(baseline)
    )
    audit_oracle(results, menu, raw, len(q))
    assert len(menu.paths) == 148 and len(q) == 68
    diag = with_truth(s, "scene_07", data, read_json(archive / "plan.json")["samples"])
    np.testing.assert_allclose(diag.oracle_rays, s.oracle_rays)


def test_training_free_baselines_and_repeat_never_evaluate_two_move_paths(experiment, monkeypatch):
    import dinoexp.forecast_policy as policy

    s, m, h = experiment
    photos = Photos(s, "uniform")
    ep = galleries(s.truth, 4)
    reference = ReplayPlanner(photos, m, ep, GATE, h).run((0.2, 1.0))
    methods = [
        k for k in ALL if k[0] in ("geometry", "unchanged", "direct_low_orbit", "active_weighted")
    ]
    free = ReplayPlanner(photos, m, ep, GATE, None)
    assert not hasattr(free.episodes, "goal") and not hasattr(free.episodes, "name")
    for k, c in free.run((0.2, 1.0), methods).items():
        np.testing.assert_array_equal(c.route, reference[k].route)
    real = policy.forecasts

    def only_one(state, public, paths, heads, carriers):
        assert all(len(path) == 1 for path in paths)
        return real(state, public, paths, heads, carriers)

    monkeypatch.setattr(policy, "forecasts", only_one)
    methods = [("evidence", "repeat"), ("appearance", "repeat")]
    for k, c in ReplayPlanner(photos, m, ep, GATE, h).run((0.2, 1.0), methods).items():
        np.testing.assert_array_equal(c.route, reference[k].route)
