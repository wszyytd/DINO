import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dinoexp.active_view_replay import fixed_route
from dinoexp.online_stopping_replay import CORE, ROTATIONS, SCENES, make_trace
from dinoexp.online_stopping_report import outcomes
from dinoexp.online_stopping_rules import ABSENT, ABSTAIN, Evidence, Gate, decide
from dinoexp.two_step_fork_report import (
    answer_name,
    check_rotations,
    load_formal_episodes,
    paired_routes,
    summarize,
)
from dinoexp.two_step_forks import ForkReplay, Node, replay_forks, route_tree
from run_experiment8_two_step_forks import frozen_gate, main

from test_online_stopping import toy_scene


GATE = Gate("C", 0.85, 0.0, 60, 0.55, 45)


def test_geometry_order_no_revisits_and_hard_3d_boundary():
    xyz = [[0, 0, 0], [0, 0, 12], [0, 0, 28], [0, 0, 28.000001]]
    nodes = route_tree(xyz)
    routes = {(nodes[n.parent].frame, n.frame): n.meters for n in nodes if n.step == 3}
    assert routes == {(1, 2): 28}
    assert len(nodes) == 3
    with pytest.raises(ValueError):
        route_tree([[0, 0, float("nan")]])


def controlled_scene():
    s = toy_scene()
    feats, rays = {}, {}
    for frame, obs in enumerate(s.observations):
        for car, k, _quality in obs:
            # Root has no matching view. At station 1 all cars look unlike B;
            # station 2 supplies a matching view of the true B only.
            feats[k] = np.eye(4, dtype="f")[0 if (frame, car) == (2, 1) else 1]
            rays[k] = np.array([1.0, 0.0, 0.0] if frame else [0.0, 0.0, 1.0])
    for q in s.queries:
        feats[q], rays[q] = np.array([1, 0, 0, 0], dtype="f"), np.array([1.0, 0.0, 0.0])
    # Query A must stop in the common prefix with zero incurred travel.
    feats["a"], rays["a"] = np.array([0, 1, 0, 0], dtype="f"), np.array([0.0, 0.0, 1.0])
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 7.0], [0.0, 0.0, 11.0]])
    return replace(
        s,
        frames=s.frames[:3],
        xyz=xyz,
        features=feats,
        observations=s.observations[:3],
        directions={"uniform": rays, "truth": rays},
    )


def test_absorbing_reveal_and_paired_mini_rescues():
    s = controlled_scene()
    r = replay_forks("scene_01", s, route_tree(s.xyz), GATE)
    first, second = r.leaves  # 0 -> 1 -> 2 and 0 -> 2 -> 1
    assert r.predictions[:, 0].tolist() == [0] * len(r.nodes)
    assert (r.end_nodes[:, 0] == 0).all()
    assert np.isnan(r.scores[1:, 0]).all()
    # B present: first branch falsely rejects at 7 m, even though station 2 would identify B.
    assert r.predictions[first, 1] == ABSENT
    assert r.nodes[r.end_nodes[first, 1]].meters == 7
    assert r.predictions[second, 1] == 1
    assert r.nodes[r.end_nodes[second, 1]].meters == 11
    assert np.isnan(r.scores[r.leaves, 1]).all()
    # B absent: never write/read B itself.
    ep = len(s.queries) + 1
    assert np.isneginf(r.scores[0, ep, 1]) and np.isposinf(r.gaps[0, ep, 1])
    codes = np.stack([outcomes(r, pred) for pred in r.predictions])
    records = {
        ("scene_01", policy, 0, q, g): dict(outcome="insufficient", step=25, meters=100)
        for policy in CORE
        for q in s.queries
        for g in ("present", "absent")
    }
    records["scene_01", "active_weighted", 0, "c", "absent"]["outcome"] = "true_absent"
    rows = [row for row in paired_routes(s, r, codes, records) if row["rescued_mini"]]
    assert [row["query"] for row in rows] == ["b", "b"]
    assert [row["absent_outcome"] for row in rows] == ["true_absent", "true_absent"]
    assert [row["present_outcome"] for row in rows] == ["false_absent", "true_commit"]
    assert rows[0]["planned_m"] == 11 and rows[0]["absent_meters"] == 7
    stats = summarize(s, r, codes, records)
    all_present = next(
        row for row in stats if row["cohort"] == "all" and row["gallery"] == "present"
    )
    assert all_present["n_queries"] == 4 and all_present["n_live"] == 3
    assert all_present["root_correct"] == 1 and all_present["matched_different"] == 0


def test_unvisited_and_missing_observations_are_isolated():
    s = controlled_scene()
    s.observations[2] = [v for v in s.observations[2] if v[0] != 1]
    r = replay_forks("scene_01", s, route_tree(s.xyz), GATE)
    assert r.predictions[r.nodes[r.leaves[1]].parent, 1] == ABSTAIN
    assert r.predictions[r.leaves[1], 1] == ABSENT
    assert r.end_nodes[r.leaves[1], 1] == r.leaves[1]
    # Missing B at station 2 preserves its root view until the next write.
    p = r.nodes[r.leaves[1]].parent
    assert r.gaps[p, 1, 1] == pytest.approx(90)
    assert r.predictions[r.leaves[0], 1] == ABSENT
    # Mutating the omitted car's future features cannot affect the absent gallery.
    feats = dict(s.features)
    for _c, k, _q in s.observations[1]:
        if _c == 1:
            feats[k] = np.array([1, 0, 0, 0], dtype="f")
    other = replay_forks("scene_01", replace(s, features=feats), r.nodes, GATE)
    np.testing.assert_equal(r.scores[:, 5], other.scores[:, 5])
    np.testing.assert_equal(r.end_nodes[:, 5], other.end_nodes[:, 5])


def test_full_cli_with_independent_reference_replay(tmp_path, monkeypatch):
    import run_experiment8_two_step_forks as entry

    s = toy_scene()
    theta = np.arange(18) * 2 * np.pi / 18
    s.xyz = np.vstack(
        (
            np.column_stack([np.zeros(7), np.zeros(7), np.linspace(16, 4, 7)]),
            np.column_stack([15 * np.cos(theta), 15 * np.sin(theta), np.zeros(18)]),
        )
    )
    records = {}
    for policy, trial in [(p, 0) for p in CORE] + [(ROTATIONS, i) for i in range(18)]:
        t = make_trace("scene_01", s, policy, trial)
        step, pred = decide(Evidence.from_trace(t), GATE)
        for name in SCENES:
            code = outcomes(replace(t, scene=name), pred)
            for i, q in enumerate(t.queries):
                k = step[i] - 1
                records[name, policy, trial, q, "absent" if t.absent[i] else "present"] = dict(
                    step=step[i],
                    outcome=code[i],
                    meters=t.meters[i, k],
                    frame=s.frames[t.routes[i, k]],
                    answer=answer_name(s.labels, pred[i]),
                )
    baseline = tmp_path / "formal"
    baseline.mkdir()
    (baseline / "episodes.tsv.gz").write_bytes(b"mock records loaded in memory")
    monkeypatch.setattr(entry, "load_inputs", lambda *_args: dict.fromkeys(SCENES, s))
    monkeypatch.setattr(entry, "frozen_gate", lambda _path: GATE)
    monkeypatch.setattr(entry, "load_formal_episodes", lambda _path: records)
    folder = tmp_path / "result"
    args = ["--out", str(folder), "--baseline", str(baseline)]
    main([*args, "--plan-only"])
    assert not folder.exists()
    main(args)
    assert json.loads((folder / "run.json").read_text())["status"] == "complete"
    with gzip.open(folder / "paired_routes.tsv.gz", "rt", encoding="utf8") as f:
        pairs = list(csv.DictReader(f, delimiter="\t"))
    with (folder / "mini_rescues.tsv").open(encoding="utf8") as f:
        assert list(csv.DictReader(f, delimiter="\t")) == [
            x for x in pairs if x["rescued_mini"] == "1"
        ]
    count = sum(n.step == 3 for n in route_tree(s.xyz))
    assert len(pairs) == len(SCENES) * count * len(s.queries)
    with np.load(folder / "raw/scene_01.npz") as raw:
        assert raw["scores"].shape[1:] == (8, 4)
    assert (folder / "summary.tsv").is_file() and (folder / "report.md").is_file()
    with pytest.raises(FileExistsError):
        main(args)


def test_published_geometry_and_rotation_anchor_when_archives_present():
    root = Path(__file__).resolve().parents[1]
    data = root / "data/multicar_descent_orbit_v1"
    baseline = root / "out/experiment8_online_stopping_mw_iponb"
    if not (data / "dataset_manifest.json").exists() or not (baseline / "episodes.tsv.gz").exists():
        pytest.skip("published v1 archives are optional on CI")
    assert frozen_gate(baseline) == GATE
    records = load_formal_episodes(baseline / "episodes.tsv.gz")
    cases = json.loads((data / "dataset_manifest.json").read_text(encoding="utf8"))["cases"]
    expected = {"scene_01": 122, "scene_03": 157, "scene_04": 157, "scene_05": 148, "scene_07": 148}
    for case in cases:
        poses = [
            json.loads(line)
            for line in (data / case["path"] / "frames.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        xyz = {r["state_id"]: r["camera_pose"][:3] for r in poses}
        frames = [f"descent_{i:03}" for i in range(7)] + [f"orbit_{i:03}" for i in range(18)]
        nodes = route_tree([xyz[f] for f in frames])
        leaves = {(nodes[n.parent].frame, n.frame) for n in nodes if n.step == 3}
        assert len(leaves) == expected[case["scene_id"]]
        assert all(tuple(fixed_route(ROTATIONS, 25, j)[1:3]) in leaves for j in range(18))
    sample = [
        records["scene_01", ROTATIONS, 1, "probe_009/scene_01:C", g] for g in ("absent", "present")
    ]
    assert [r["outcome"] for r in sample] == ["true_absent", "false_absent"]
    assert all(r["step"] == "2" and r["frame"] == "orbit_001" for r in sample)


def test_published_scene01_18_route_oracle_and_same_route_risk():
    baseline = Path(__file__).resolve().parents[1] / "out/experiment8_online_stopping_mw_iponb"
    path = baseline / "raw/scene_01_direct_low_rotations.npz"
    if not path.is_file() or not (baseline / "episodes.tsv.gz").is_file():
        pytest.skip("published scene_01 archive is optional on CI")
    # Rebuild only the 18 archived suffixes from their real scores. This checks the
    # report and joining code independently of synthetic banks and the server cache.
    with np.load(path) as raw:
        n = len(raw["queries"]) // 2
        scene = SimpleNamespace(
            frames=raw["frames"], labels=raw["labels"], queries=raw["queries"][:n]
        )
        scores, gaps, meters, routes = (
            raw[k] for k in ("scores", "gap_degrees", "meters", "routes")
        )
        truth, absent, twin = (raw[k] for k in ("truth", "absent", "truth_twin"))
    nodes, prefix_scores, prefix_gaps = [Node(-1, 0, 1, 0.0)], [scores[0, :, 0]], [gaps[0, :, 0]]
    answers, ends = [], []
    for trial in range(18):
        path_nodes = [0]
        for length in (1, 2, 3):
            k = length - 1
            if k:
                nodes.append(Node(path_nodes[-1], routes[trial, 0, k], length, meters[trial, 0, k]))
                path_nodes.append(len(nodes) - 1)
                prefix_scores.append(scores[trial, :, k])
                prefix_gaps.append(gaps[trial, :, k])
            if k or trial == 0:
                state = SimpleNamespace(
                    scores=scores[trial, :, :length], gaps=gaps[trial, :, :length]
                )
                step, answer = decide(Evidence.from_trace(state), GATE)
                answers.append(answer)
                ends.append(np.array(path_nodes)[step - 1])
    replay = ForkReplay(
        "scene_01",
        nodes,
        truth,
        absent,
        twin,
        np.stack(prefix_scores),
        np.stack(prefix_gaps),
        np.stack(answers),
        np.stack(ends),
    )
    codes = np.stack([outcomes(replay, pred) for pred in answers])
    records = load_formal_episodes(baseline / "episodes.tsv.gz")
    check_rotations(scene, replay, codes, records)
    summary = {(r["gallery"], r["cohort"]): r for r in summarize(scene, replay, codes, records)}
    for key, h1, h2 in [(("present", "all"), 53, 63), (("absent", "twin"), 8, 8)]:
        assert (summary[key]["correct_h1"], summary[key]["correct_h2"]) == (h1, h2)
    saved = [r for r in paired_routes(scene, replay, codes, records) if r["rescued_mini"]]
    assert len({r["query"] for r in saved}) == 7
    unsafe = [r for r in saved if r["present_outcome"] == "false_absent"]
    assert len(unsafe) == 1 and unsafe[0]["query"] == "probe_009/scene_01:C"
    assert unsafe[0]["present_meters"] == pytest.approx(19.609011)
