from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dinoexp.direction_protocol import TRAIN
from dinoexp.distance_planner import Plan, choose, gaps, projected_write, slot_geometry
from dinoexp.distance_replay import archived, replay_scene, run_query
from dinoexp.distance_report import CORE, NEW, TEST, checkpoint, render, travel
from dinoexp.forecast_views import Photos
from dinoexp.online_stopping_rules import Gate
from dinoexp.osnet_slot_memory import CarMemory
from dinoexp.two_step_fork_report import load_formal_episodes
from run_experiment8_distance_planning import calibrate, select_setting, train_setting
from run_experiment8_two_step_forks import frozen_gate
from test_active_view import toy


def ray(degrees):
    a = np.deg2rad(degrees)
    return np.array([np.cos(a), np.sin(a), 0.0])


MERGE = np.cos(np.deg2rad(22.5))


def test_virtual_slots_match_writer_midpoint_capacity_and_no_real_write():
    bank = CarMemory("3d_fuse", 8, {"view_merge_degrees": 22.5}, feature_dim=2)
    bank.write(np.array([1.0, 0.0]), ray(0), 0, 1.0)
    virtual = slot_geometry([bank])[None]
    # Includes near-angle merge, append, and overflow of a full eight-slot bank.
    directions = [
        ray(20),
        *[ray(i) for i in (40, 85, 130, 175, 220, 265, 310)],
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        ray(82),
    ]
    for i, v in enumerate(directions):
        previous = virtual.copy()
        result = projected_write(virtual, v[None, None], MERGE)
        np.testing.assert_array_equal(virtual, previous)
        virtual = result
        if i == 0:
            assert bank.used == 1 and gaps(virtual, ray(0)).item() == pytest.approx(10.0)
        bank.write(np.array([1.0, 0.0]), v, 0, 1.0)
        np.testing.assert_allclose(virtual[0, 0, : bank.used], bank.slots["ray"], atol=1e-10)
        assert not virtual[0, 0, bank.used :].any()


def test_joint_first_action_differs_from_greedy_and_tiny_gain_cannot_buy_long_hop():
    geometry = np.zeros((1, 8, 3))
    geometry[0, 0] = ray(90)

    def pick(h, x, angles):
        points = np.array(x)
        distance = abs(points[:, None] - points)
        views = np.array([ray(a) for a in angles])[:, None]
        return choose(
            Plan(1.0, h, 4),
            0,
            np.arange(1, len(x)),
            distance,
            views,
            geometry,
            ray(0),
            np.ones(1),
            MERGE,
        )

    assert pick(1, [0, 2, 9], [90, 70, 0]) == 2
    assert pick(2, [0, 2, 9], [90, 70, 0]) == 1
    assert pick(1, [0, 2, 32], [90, 45, 44.9]) == 1


def test_closed_loop_reads_only_selected_frames_and_stops_before_another_reveal(monkeypatch):
    scene = toy()
    plan = Plan(1.0, 3, 3)

    class Logged:
        def __init__(self, original):
            self.original = original
            self.visits = []

        def __getitem__(self, i):
            self.visits.append(i)
            return self.original[i]

    logged = Logged(scene.observations)
    inputs = []

    def record(plan, frame, available, distances, rays, slots, reference, scores, merge_cos):
        inputs.append((slots.copy(), scores.copy()))
        return choose(plan, frame, available, distances, rays, slots, reference, scores, merge_cos)

    monkeypatch.setattr("dinoexp.distance_replay.choose", record)
    photos = Photos(replace(scene, observations=logged, oracle_rays=None), "uniform")
    distances = np.linalg.norm(scene.xyz[:, None] - scene.xyz[None], axis=-1)
    _, _, route, meters = run_query(photos, 0, distances, MERGE, Gate("C", 1.1), plan)
    assert logged.visits == route and sorted(route) == list(range(len(scene.frames)))
    np.testing.assert_allclose(meters[1:], distances[route[:-1], route[1:]].cumsum())
    changed = replace(
        scene,
        observations=[scene.observations[0]] + [[] for _ in scene.frames[1:]],
        truth=scene.truth[::-1],
        oracle_rays=-scene.oracle_rays,
    )
    original_updates = inputs.copy()
    inputs.clear()
    altered = run_query(Photos(changed, "uniform"), 0, distances, MERGE, Gate("C", 1.1), plan)
    assert altered[2][:2] == route[:2]
    np.testing.assert_array_equal(inputs[0][0], original_updates[0][0])
    assert not np.array_equal(inputs[1][0], original_updates[1][0])
    assert not np.array_equal(inputs[1][1], original_updates[1][1])
    logged.visits.clear()
    _, _, route, meters = run_query(photos, 0, distances, MERGE, Gate("C", -1.0), plan)
    assert logged.visits == route == [0] and meters == [0]


def test_gallery_is_omitted_before_planning_and_gating():
    scene = toy()
    rows = replay_scene("scene_01", scene, "distance_one", Gate("C", -1.0), Plan(1.0, 1, 1))
    assert len(rows) == len(scene.queries) * 2
    absent = [r for r in rows if r["gallery"] == "absent"]
    assert all(r["truth"] != r["leader"] and r["answer"] != r["truth"] for r in absent)


def test_risk_budget_and_all_episode_distance():
    with pytest.raises(ValueError, match="03/04/05"):
        train_setting(({"scene_07": None}, None, None, None))
    ok = dict(eligible=True, wrong=2, correct_at_budgets=[2, 3, 4], mean_total_m=90.0)
    unsafe = dict(ok, eligible=False, wrong=3, correct_at_budgets=[9, 9, 9])
    shorter = dict(ok, mean_total_m=87.0)
    assert select_setting([unsafe, ok, shorter]) is shorter
    assert select_setting([dict(unsafe, wrong=4), unsafe]) is unsafe
    rows = [
        dict(step=3, meters=60.0, outcome="true_commit"),
        dict(step=4, meters=80.0, outcome="false_absent"),
        dict(step=25, meters=180.0, outcome="insufficient"),
    ]
    assert [checkpoint(rows, b)["wrong"] for b in (60, 80, None)] == [0, 1, 1]
    assert checkpoint(rows, 60)["undecided"] == 2
    assert travel(rows)["mean_total_m"] == pytest.approx(320 / 3)
    assert travel(rows)["mean_segment_m"] == pytest.approx(320 / 29)


def test_serial_and_process_calibration_freeze_identical_choices(monkeypatch):
    scene = toy()
    training = {
        name: replace(scene, queries=scene.queries[:1], truth=scene.truth[:1]) for name in TRAIN
    }
    settings = [(NEW[0], Plan(1.0, 1, 1)), (NEW[1], Plan(1.0, 2, 3))]
    monkeypatch.setattr("run_experiment8_distance_planning.grid", lambda: settings)
    gate = Gate("C", 1.1)
    serial = calibrate(training, gate, jobs=1)
    assert all(r["n"] == 6 for r in serial["grid"])
    assert calibrate(training, gate, jobs=2) == serial


def test_published_controls_reproduce_distance_audit_and_report(tmp_path):
    baseline = Path(__file__).resolve().parents[1] / "out/experiment8_online_stopping_mw_iponb"
    if not baseline.is_dir():
        pytest.skip("published trace archive unavailable")
    gate = frozen_gate(baseline)
    official = load_formal_episodes(baseline / "episodes.tsv.gz")
    rows = [r for s in TEST for m in CORE for r in archived(baseline, s, m, gate, official)]
    recover = [
        r
        for r in rows
        if r["method"] == "active_weighted"
        and r["gallery"] == "present"
        and r["truth"] != r["leader"]
    ]
    assert len(recover) == 95 and sum(r["twin_first"] for r in recover) == 28
    assert checkpoint(recover, 60)["correct"] == 55
    assert travel(recover)["mean_segment_m"] == pytest.approx(17.96, abs=0.01)
    # Use duplicate controls only as fixtures for report indexing and field coverage.
    fixtures = [
        dict(r, method=new)
        for new, baseline_name in zip(NEW, CORE, strict=True)
        for r in rows
        if r["method"] == baseline_name
    ]
    setting = dict(
        plan=dict(degrees_per_meter=1.0, horizon=2, width=3), eligible=True, wrong=0, n=4
    )
    render(tmp_path, rows + fixtures, dict.fromkeys(NEW, setting))
    assert len((tmp_path / "focus.tsv").read_text(encoding="utf8").splitlines()) == 17
    assert len((tmp_path / "episodes.tsv").read_text(encoding="utf8").splitlines()) == 1097
