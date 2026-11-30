from dataclasses import replace

import numpy as np
import pytest

from dinoexp.active_view_replay import Archive, estimated_views, fixed_route, pick, replay, yaw_vote
from dinoexp.active_view_metrics import at_budget, macro, outcomes
from dinoexp.osnet_slot_memory import unit_rows


def test_report_keeps_trial_and_query_axes_separate(tmp_path):
    from dinoexp.active_view_metrics import process

    scene = toy()
    outputs = {}
    for strategy, trials in (("direct_low_orbit", [0]), ("sequential", [0]), ("random", [0, 1])):
        rt, mt, sc = map(
            np.stack,
            zip(*(replay(scene, "uniform", "fixed", strategy, t) for t in trials), strict=True),
        )
        outputs["uniform", "fixed", strategy] = (rt, mt, sc, trials)
    summary, phases, distance, _ = process(scene, outputs, tmp_path)
    data = outputs["uniform", "fixed", "random"][2]
    for row in phases:
        if row["strategy"] == "random" and row["reader"] == "max_cosine":
            ids = [0, 2] if row["cohort"] == "AC34" else list(range(4))
            mask = (data[:, :, row["step"] - 1, 0].argmax(axis=-1) == scene.truth)[:, ids]
            assert row["correct"] == pytest.approx(mask.sum(axis=1).mean())
    assert summary and distance


def toy():
    rng = np.random.default_rng(77)
    n = 9
    xyz = rng.normal(size=(n, 3))
    xyz[:, 2] += 3
    centers = rng.normal(size=(4, 3))
    world = unit_rows(xyz[:, None, :] - centers)
    feats = {}
    rays = {}
    observations = []
    for i in range(n):
        seen = []
        for c in range(4):
            k = f"{i}_{c}"
            feats[k] = unit_rows(rng.normal(size=512).astype(np.float32))
            rays[k] = world[i, c]
            seen.append((c, k, 1.0))
        observations.append(seen)
    probes = ["x", "y", "z", "w"]
    for i, k in enumerate(probes):
        feats[k] = feats[f"2_{i}"]
        rays[k] = world[2, i]
    return Archive(
        list(map(str, range(n))),
        list("ABCD"),
        probes,
        np.arange(4),
        xyz,
        world,
        world,
        observations,
        feats,
        {"truth": rays, "uniform": rays},
        dict(view_merge_degrees=22.5),
    )


def test_yaw_and_vertical_weight():
    world = np.array([0.0, 0.6, 0.8])
    body = np.array([0.6, 0.0, 0.8])
    vote = yaw_vote(world, body)
    assert abs(vote) == pytest.approx(0.6)
    np.testing.assert_allclose(
        estimated_views(world[None, None], np.array([vote]))[0, 0], body, atol=1e-10
    )
    assert yaw_vote([1, 0, 0], [0, 0, 1]) == 0
    assert yaw_vote([0, 0, 1], [1, 0, 0]) == 0


def test_pick_and_ties():
    x = np.array([1.0, 0, 0])
    y = np.array([0.0, 1, 0])
    stations = np.array([8, 3])
    costs = np.array([1.0, 3.0])
    proposals = np.array([[y, x], [x, y]])
    current = [x[None], x[None]]
    ref = y[None]
    scores = np.array([[0.1, 0.9]])
    for name in ("active_weighted", "active_top1"):
        assert pick(name, stations, costs, proposals, current, ref, scores).item() == 3
    assert pick("max_coverage", stations, costs, proposals, current, ref, scores).item() == 8
    for name in ("active_weighted", "active_top1"):
        assert pick(name, stations, costs, proposals, current, x[None], scores).item() == 8


def test_direct_random_routes():
    assert fixed_route("direct_low_orbit", 25).tolist() == [0, *range(7, 25), *range(1, 7)]
    assert {fixed_route("direct_low_rotations", 25, k)[1] for k in range(18)} == set(range(7, 25))
    for k in range(10):
        seq = fixed_route("random", 25, k)
        assert seq[0] == 0 and sorted(seq) == list(range(25))
        np.testing.assert_array_equal(seq, fixed_route("random", 25, k))


@pytest.mark.parametrize("strategy", ["active_top1", "active_weighted", "max_coverage"])
def test_online_boundary_and_shared_prefixes(strategy):
    s = toy()
    routes, meters, scores = replay(s, "uniform", "predicted", strategy)
    if strategy == "max_coverage":
        assert np.all(routes == routes[0])
    # Mutate oracle rays, evaluator target IDs and every *unvisited* observation.
    future = [s.observations[0]] + [[] for _ in s.frames[1:]]
    modified = replace(
        s,
        truth=s.truth[::-1],
        oracle_rays=-s.oracle_rays,
        observations=future,
        directions={"uniform": s.directions["uniform"]},
    )
    nxt, _, changed = replay(modified, "uniform", "predicted", strategy)
    np.testing.assert_array_equal(routes[:, :2], nxt[:, :2])
    np.testing.assert_allclose(scores[:, 0], changed[:, 0])
    assert np.all(meters[:, 0] == 0)
    np.testing.assert_allclose(
        np.diff(meters), np.linalg.norm(np.diff(s.xyz[routes], axis=1), axis=-1)
    )
    for i, k in enumerate(s.queries):
        one = replace(s, queries=[k], truth=s.truth[i : i + 1])
        route, _, score = replay(one, "uniform", "predicted", strategy)
        np.testing.assert_array_equal(routes[i], route[0])
        np.testing.assert_allclose(scores[i], score[0], atol=1e-6)
    _, _, oracle_scores = replay(s, "uniform", "truth", strategy)
    np.testing.assert_allclose(oracle_scores, scores, atol=1e-6)


def test_stability_censoring_and_distance():
    pred = np.array([[[0, 1, 0, 0], [1, 1, 1, 0]]])
    scores = np.eye(2)[pred][:, :, :, None, :]
    correct, stable, first = outcomes(scores, np.array([0, 1]))
    np.testing.assert_array_equal(first[0, :, 0], [3, 0])
    np.testing.assert_array_equal(stable[0, :, :, 0], [[0, 0, 1, 1], [0, 0, 0, 0]])
    meters = np.array([[[0, 3, 8, 10], [0, 6, 7, 20]]])
    np.testing.assert_array_equal(at_budget(meters, correct[:, :, :, 0], 6), [[False, True]])
    np.testing.assert_array_equal(at_budget(meters, correct[:, :, :, 0], 25), [[True, False]])
    assert macro(np.array([[1, 1, 0]], dtype=bool), np.array([0, 0, 1])) == 0.5
