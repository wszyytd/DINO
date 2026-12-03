from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dinoexp.active_view_replay import TEMPERATURE
from dinoexp.candidate_weight_replay import (
    CLOSED,
    OPEN,
    calibrate,
    open_choices,
    pick_temperature,
    replan_second,
)
from dinoexp.forecast_models import angular_gap, geometric_centers
from dinoexp.forecast_tail import candidate_weights, geometry_results
from dinoexp.forecast_views import (
    Menu,
    Photos,
    galleries,
    read_state,
    revealed_outcomes,
    with_truth,
)
from dinoexp.online_stopping_replay import load_inputs
from dinoexp.online_stopping_rules import Gate
from dinoexp.region_ab_data import read_json
from run_experiment8_candidate_weights import (
    FOCUS,
    FUTURE,
    METHODS,
    audit_controls,
    evaluate,
    report,
)
from run_experiment8_two_step_forks import frozen_gate
from test_route_predictors import small_scene


LIVE = Gate("C", 1.1, 0, 60.0, -1.1, 45.0)


def test_temperature_and_gallery_mask():
    ep = galleries(np.array([0]), 4)
    score = np.array([[0.9, 0.8, 0.6, 0.3]])
    base = candidate_weights(ep, score, 0.1)
    flat = candidate_weights(ep, score, 0.4)
    equal = candidate_weights(ep, score, None)
    assert np.all(base.max(1) > flat.max(1)) and np.all(flat.max(1) > equal.max(1))
    np.testing.assert_array_equal(flat[~ep.keep], 0)
    np.testing.assert_allclose(flat.sum(1), 1)
    data = [
        dict(temperature=t, n=100, correct=c, wrong=w, meters_sum=100.0)
        for t, c, w in ((0.2, 50, 3), (0.4, 40, 2), (0.8, 35, 0))
    ]
    assert pick_temperature(data) == 0.4
    with pytest.raises(ValueError, match="exactly"):
        calibrate({"scene_01": None}, {}, LIVE)


def test_replan_uses_real_first_only_and_drops_diagnostic_truth():
    scene = small_scene()
    # A different bearing at visited first endpoints changes the accumulated yaw vote.
    uniform = {
        k: (np.roll(v, 1) if k.startswith("orbit_") else v)
        for k, v in scene.directions["uniform"].items()
    }
    scene = replace(scene, directions={**scene.directions, "uniform": uniform})
    ep = galleries(scene.truth, 4)
    menu = Menu.from_scene(scene)
    photos = Photos(scene, "uniform")
    root = photos.reveal(None, 0)
    root_scores = read_state(root, photos.public(root))[0]

    class Watched(Photos):
        def __init__(self):
            super().__init__(scene, "uniform")
            self.seen = []

        def reveal(self, previous, frame):
            assert previous is root
            self.seen.append(frame)
            return super().reveal(previous, frame)

    for oracle in (None, -scene.world_rays):
        watched = Watched()
        initial = open_choices(watched, root, menu, ep, {OPEN: TEMPERATURE}, oracle)[OPEN]
        assert not watched.seen
        closed, weights = replan_second(watched, root, menu, ep, LIVE, initial)
        first = menu.first[initial.route]
        assert sorted(watched.seen) == np.unique(first).tolist()
        np.testing.assert_equal(menu.first[closed.route], first)
        np.testing.assert_equal(closed.intended, initial.route)
        assert not np.allclose(weights, candidate_weights(ep, root_scores, TEMPERATURE))
        for j, q in enumerate(ep.query):
            # Independent one-step calculation from the revealed banks and observed yaw.
            a = first[j]
            state = photos.reveal(root, a)
            pub = photos.public(state)
            scores, gap = read_state(state, pub)
            keep = np.flatnonzero(ep.keep[j])
            s = scores[q, keep]
            w = np.exp((s - s.max()) / 0.1)
            w /= w.sum()
            np.testing.assert_allclose(weights[j, keep], w)
            legal = np.flatnonzero(menu.first == a)

            ranked = []
            for i in legal:
                b = menu.second[i]
                future = [
                    angular_gap(
                        pub.ref_rays[q : q + 1],
                        geometric_centers(state.banks[c], [pub.proposals[b, c]]),
                    )[0]
                    for c in keep
                ]
                ranked.append(
                    (-float(w @ np.maximum(gap[q, keep] - future, 0)), menu.total_m[i], b, i)
                )

            assert closed.route[j] == min(ranked)[-1]
        # A root decision must not purchase any more observations.
        watched.seen.clear()
        stop = Gate("C", -1.1, 0, 181.0, -1.1, 45.0)
        stopped, no_weights = replan_second(watched, root, menu, ep, stop, initial)
        assert not watched.seen and np.isnan(no_weights).all()
        np.testing.assert_equal(stopped.route, initial.route)


def test_focus_and_actual_cost_end_to_end(tmp_path):
    totals, focus = [], []
    for name, numbers in FOCUS.items():
        scene = small_scene()
        queries = [f"probe_{i}/{name}:B" for i in numbers]
        rays = {k: {**v, **{q: v["b"] for q in queries}} for k, v in scene.directions.items()}
        scene = replace(
            scene,
            queries=queries,
            truth=np.ones(len(queries), int),
            directions=rays,
            features={**scene.features, **{q: scene.features["b"] for q in queries}},
        )
        menu = Menu.from_scene(scene)
        e, s, f = evaluate(name, scene, -scene.world_rays, menu, LIVE, 0.4)
        totals.extend(s)
        focus.extend(f)
        for mode in FUTURE:
            groups = {(r["method"], r["query"], r["gallery"]): r for r in e if r["future"] == mode}
            for q in queries:
                for gallery in ("present4", "present3", "absent3"):
                    a, b = (groups[m, q, gallery] for m in (OPEN, CLOSED))
                    assert a["first"] == b["first"] and a["second"] == b["planned_second"]
                    assert b["meters"] <= 28 and b["step"] == 3
        assert len(f) == len(numbers) * len(METHODS) * len(FUTURE)
    report(tmp_path, 0.4, totals, focus)
    assert "013B" in (tmp_path / "report.md").read_text(encoding="utf8")


def test_replan_charges_only_visited_photos(monkeypatch):
    scene = small_scene()
    photos = Photos(scene, "uniform")
    root = photos.reveal(None, 0)
    menu = Menu.from_scene(scene)
    ep = galleries(scene.truth, 4)
    visible = ep.keep.shape[0]
    initial = open_choices(photos, root, menu, ep, {OPEN: TEMPERATURE})[OPEN]
    # Root remains live. On reaching the purchased first photo, present4
    # commits and the other galleries may evaluate only that first's suffixes.
    from dinoexp import candidate_weight_replay as replay

    original = read_state(root, photos.public(root))

    def gate_after_first(read, group, gate):
        at_root = np.array_equal(read, original)
        return np.where((group.keep.sum(1) == 4) & (not at_root), 0, -1)

    monkeypatch.setattr(replay, "decisions", gate_after_first)
    closed, updates = replan_second(photos, root, menu, ep, LIVE, initial)
    assert visible == len(updates)
    assert np.isnan(updates[ep.name == "present4"]).all()
    assert np.isfinite(updates[ep.name != "present4"]).all()
    np.testing.assert_array_equal(
        closed.route[ep.name == "present4"], initial.route[ep.name == "present4"]
    )


def test_published_open_loop_controls_only():
    repo = Path(__file__).resolve().parents[1]
    out = repo / "out"
    cache = out / "experiment8_v1_clean847_features"
    if not (cache / "features.json").is_file():
        pytest.skip("optional clean847 replay archive")
    data = repo / "data/multicar_descent_orbit_v1"
    scenes = load_inputs(
        data,
        cache,
        out / "experiment8_predicted_direction_394fk9_c",
        read_json(repo / "configs/scene07_osnet_memory_v1.json"),
        "osnet",
    )
    gate = frozen_gate(out / "experiment8_online_stopping_mw_iponb")
    samples = read_json(cache / "features.json")["observations"]
    rows = []
    for name in FOCUS:
        scene = scenes[name]
        menu = Menu.from_scene(
            scene, out / "experiment8_two_step_forks_ha0tbioi" / "raw" / f"{name}.npz"
        )
        photos = Photos(scene, "uniform")
        ep = galleries(scene.truth, 4)
        root = photos.reveal(None, 0)
        actual = revealed_outcomes(photos, menu, ep, gate)
        for mode in FUTURE:
            oracle = (
                with_truth(scene, name, data, samples).oracle_rays if mode == "root_true" else None
            )
            ch = open_choices(
                photos, root, menu, ep, {OPEN: TEMPERATURE, "uniform_gain": None}, oracle
            )
            episodes, _ = geometry_results(scene, name, ep, menu, actual, ch)
            rows.extend(dict(future=mode, **r) for r in episodes)
    audit_controls(rows)
