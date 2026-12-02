import csv
from dataclasses import replace
import gzip
import json

import numpy as np
import pytest

from dinoexp.active_view_replay import Archive, fixed_route, replay
from dinoexp.online_stopping_replay import CORE, SCENES, load_inputs, make_trace
from dinoexp.online_stopping_report import outcomes
from dinoexp.online_stopping_rules import (
    ABSENT,
    ABSTAIN,
    Evidence,
    Gate,
    calibrate,
    decide,
    plausible,
)
from dinoexp.osnet_slot_memory import unit_rows


def toy_scene():
    rng = np.random.default_rng(137)
    frames = [f"descent_{i:03}" for i in range(7)] + [f"orbit_{i:03}" for i in range(18)]
    xyz = rng.normal(size=(25, 3))
    xyz[:, 2] += 3
    world = unit_rows(xyz[:, None] - rng.normal(size=(4, 3)))
    cars = unit_rows(rng.normal(size=(4, 12)).astype("f"))
    features, rays, obs = {}, {}, []
    for i, frame in enumerate(frames):
        observed = []
        for c in range(4):
            key = f"{frame}/{c}"
            features[key] = unit_rows(cars[c] + rng.normal(size=12).astype("f") * 0.15)
            rays[key] = world[i, c]
            observed.append((c, key, 1.0))
        obs.append(observed)
    queries = list("abcd")
    for c, k in enumerate(queries):
        features[k], rays[k] = cars[c], world[8, c]
    return Archive(
        frames,
        list("ABCD"),
        queries,
        np.arange(4),
        xyz,
        world,
        world,
        obs,
        features,
        {"uniform": rays, "truth": rays},
        {"view_merge_degrees": 22.5},
    )


def test_frozen_policy_and_no_omitted_car_in_planner():
    s = toy_scene()
    t = make_trace("scene_01", s, "active_weighted")
    old_rt, old_m, old_scores = replay(s, "uniform", "predicted", "active_weighted")
    np.testing.assert_array_equal(old_rt, t.routes[:4])
    np.testing.assert_allclose(old_m, t.meters[:4])
    np.testing.assert_allclose(old_scores[:, :, 0], t.scores[:4])
    assert np.isneginf(t.scores[4, :, 0]).all() and np.isposinf(t.gaps[4, :, 0]).all()

    # Replace every target A write, its public position rays and all oracle rays.
    # Its reference image remains the same. Absent A must take the identical route.
    features = {k: (-v if k.endswith("/0") else v) for k, v in s.features.items()}
    worlds = s.world_rays.copy()
    worlds[:, 0] *= -1
    obs = [
        [item for item in frame if item[0] != 0 or i == 0] for i, frame in enumerate(s.observations)
    ]
    other = make_trace(
        "scene_01",
        replace(s, features=features, observations=obs, world_rays=worlds, oracle_rays=None),
        "active_weighted",
    )
    for key in ("routes", "meters", "scores", "gaps"):
        np.testing.assert_allclose(getattr(t, key)[4], getattr(other, key)[4])

    # Unvisited photos must not change the first choice or the first evidence.
    future = [s.observations[0]] + [[] for _ in s.frames[1:]]
    other = make_trace(
        "scene_01", replace(s, observations=future, oracle_rays=None), "active_weighted"
    )
    np.testing.assert_array_equal(t.routes[:, :2], other.routes[:, :2])
    np.testing.assert_allclose(t.gaps[:, 0], other.gaps[:, 0])
    np.testing.assert_allclose(t.scores[:, 0], other.scores[:, 0])


def test_absent_same_exogenous_route_and_shared_observations():
    s = toy_scene()
    t = make_trace("scene_03", s, "direct_low_rotations", 4)
    np.testing.assert_array_equal(
        t.routes, np.tile(fixed_route("direct_low_rotations", 25, 4), (8, 1))
    )
    for c in range(4):
        keep = np.arange(4) != c
        np.testing.assert_allclose(t.scores[c][:, keep], t.scores[4 + c][:, keep], atol=1e-6)
        np.testing.assert_allclose(t.gaps[c][:, keep], t.gaps[4 + c][:, keep], atol=1e-9)
    assert (t.meters[:, 0] == 0).all()


def test_missing_frozen_cache_stops_before_opening_other_assets(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing frozen cache"):
        load_inputs(tmp_path, tmp_path, tmp_path, {}, "osnet")
    assert not list(tmp_path.iterdir())


def test_first_hit_absorbs_decision_and_costs_only_prefix():
    top = np.array([[0.7, 0.99, 0.99], [0.2, 0.2, 0.9], [0.65, 0.6, 0.62], [0.2, 0.2, 0.9]])
    e = Evidence(
        top,
        np.array([[0, 2, 2], [1, 1, 0], [0, 0, 0], [2, 1, 0]]),
        np.full_like(top, 0.15),
        np.full_like(top, 10),
        np.array([[20, 20, 20], [80, 25, 20], [20, 20, 20], [120, 120, 20]]),
    )
    g = Gate("C", 0.7, 0.10, 30, 0.3, 30)
    steps, p = decide(e, g)
    assert steps.tolist() == [1, 2, 3, 3]
    assert p.tolist() == [0, ABSENT, ABSTAIN, 0]
    for n in (1, 2):
        shorter = Evidence(**{k: v[:, :n] for k, v in vars(e).items()})
        prefix_steps, prefix = decide(shorter, g)
        stopped = (steps <= n) & (p != ABSTAIN)
        np.testing.assert_array_equal(prefix[stopped], p[stopped])
        np.testing.assert_array_equal(prefix_steps[stopped], steps[stopped])
        assert (prefix[~stopped] == ABSTAIN).all()
    assert ABSENT not in decide(e, Gate("A", 0.7))[1]
    assert decide(e, Gate("B", 0.7, 0.20))[1].tolist() == [ABSTAIN] * 4


def test_twin_false_accept_only_if_substitute_is_the_partner():
    t = make_trace("scene_01", toy_scene(), "direct_low_orbit")
    pred = np.array([0, 0, ABSENT, ABSTAIN, 1, 2, 0, ABSENT])
    assert outcomes(t, pred).tolist() == [
        "true_commit",
        "false_commit",
        "false_absent",
        "insufficient",
        "non_twin_false_accept",
        "twin_false_accept",
        "non_twin_false_accept",
        "true_absent",
    ]
    scores = np.array([[0.7, 0.55, 0.4, -np.inf], [0.7, 0.69, 0.39, -np.inf]])
    gaps = np.array([[10.0, 10.0, 70.0, np.inf], [10.0, 10.0, 20.0, np.inf]])
    assert plausible(scores, gaps, Gate("C", 0.9, 0.1, 30, 0.45, 30)).tolist() == [
        [True, False, True, False],
        [True, True, False, False],
    ]


def test_calibration_excludes_validation_and_uses_episode_error(monkeypatch):
    from dinoexp import online_stopping_rules as rules

    monkeypatch.setattr(rules, "SCORES", (0.2, 0.7, 1.01))
    s = toy_scene()
    train = [make_trace(n, s, r) for n in SCENES[:3] for r in CORE]
    lock = calibrate(train)
    assert len(lock["operating_points"]) == 6
    for op in lock["operating_points"]:
        for r in CORE:
            mistakes = []
            for t in (t for t in train if t.strategy == r):
                _, p = decide(Evidence.from_trace(t), Gate(**op["gate"]))
                target = np.where(t.absent, ABSENT, t.truth)
                mistakes.extend((p != target) & (p != ABSTAIN))
            assert op["risk_by_route"][r] == pytest.approx(np.mean(mistakes))
            assert np.mean(mistakes) <= op["cap"]
    for bad in (replace(train[0], scene="scene_07"), replace(train[0], mode="pred/pred")):
        with pytest.raises(ValueError, match="training scenes"):
            calibrate([bad, *train[1:]])


def test_end_to_end_plots_and_rotation_denominators(tmp_path, monkeypatch):
    from dinoexp import online_stopping_rules as rules
    from run_experiment8_online_stopping import evaluate

    monkeypatch.setattr(rules, "SCORES", (0.7, 1.01))
    monkeypatch.setattr(rules, "MARGINS", (0.0, 0.15))
    monkeypatch.setattr(rules, "ANGLES", (30.0, 180.0))
    monkeypatch.setattr(rules, "LOW_SCORES", (0.25,))
    s = toy_scene()
    evaluate(dict.fromkeys(SCENES, s), tmp_path, "osnet")
    rows = json.loads((tmp_path / "curves.json").read_text(encoding="utf8"))
    for r in rows:
        assert r["correct_rate"] + r["wrong_rate"] + r["insufficient_rate"] == pytest.approx(1)
        if r["strategy"] == "direct_low_rotations":
            assert r["n_trials"] == r["n_queries"] * 18
    assert len(list((tmp_path / "figures").glob("*.png"))) == 14
    for name in ("scene_01", "scene_07"):
        ex = json.loads((tmp_path / f"figures/{name}_example.json").read_text(encoding="utf8"))
        assert ex["rows"][-1]["decision"] != "continue"
        assert ex["rows"][-1]["online_answer"] == ex["answer"]
        assert all(row["online_answer"] == "INSUFFICIENT" for row in ex["rows"][:-1])
        assert all(row["margin"] >= 0 for row in ex["rows"])
    with gzip.open(tmp_path / "episodes.tsv.gz", "rt", encoding="utf8") as f:
        assert len(list(csv.DictReader(f, delimiter="\t"))) == 5 * 8 * 20 * 6
    assert (tmp_path / "report.md").is_file()
