import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from dinoexp.forecast_views import Public
from dinoexp.online_stopping_rules import ABSENT, ABSTAIN
from run_experiment8_direction_factors import (
    CELLS,
    METHODS,
    SCENES,
    RootPrefix,
    angle_errors,
    main,
    planning_inputs,
)


def test_only_requested_planning_inputs_change():
    base = Public(np.zeros((3, 3)), np.ones((3, 4, 3)), np.zeros((2, 512)), np.ones((2, 3)))
    true_refs, true_stations = -base.ref_rays, -base.proposals
    state = object()
    for ref, future in CELLS:
        public = planning_inputs(base, ref, future, true_refs, true_stations)
        prefix = RootPrefix(state, public)
        assert prefix.reveal(None, 0) is state and prefix.public(state) is public
        assert public.refs is base.refs and public.xyz is base.xyz
        np.testing.assert_equal(public.ref_rays, true_refs if ref == "true" else base.ref_rays)
        np.testing.assert_equal(public.proposals[0], base.proposals[0])
        np.testing.assert_equal(
            public.proposals[1:], (true_stations if future == "true" else base.proposals)[1:]
        )
        with pytest.raises(ValueError, match="common observed root"):
            prefix.reveal(state, 1)
    assert (base.proposals == 1).all()


def test_wrapped_azimuth_and_near_vertical_ray():
    def ray(az, el):
        a, e = np.deg2rad([az, el])
        return np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])

    angles = angle_errors(ray(-179, 80), ray(179, 80))
    assert angles["azimuth_signed"] == pytest.approx(2)
    assert 0 < angles["sphere_error"] < 0.4
    assert angles["pred_elevation"] == pytest.approx(80)
    vertical = angle_errors([0, 0, 1], [1, 0, 0])
    assert vertical["azimuth_error"] is None and vertical["sphere_error"] == pytest.approx(90)


def test_published_tree_and_all_factor_cells(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    out = repo / "out"
    if not all(
        (out / p).exists()
        for p in (
            "experiment8_v1_clean847_features/features.json",
            "experiment8_route_predictors_0d5ayows/heads.npz",
        )
    ):
        pytest.skip("optional published experiment inputs")
    folder = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", ["direction_factors", "--out", str(folder)])
    main()
    with gzip.open(folder / "episodes.tsv.gz", "rt") as f:
        episodes = list(csv.DictReader(f, delimiter="\t"))
    with (folder / "hard20.tsv").open() as f:
        hard = list(csv.DictReader(f, delimiter="\t"))
    assert json.loads((folder / "run.json").read_bytes())["status"] == "complete"
    assert len(episodes) == 137 * 3 * len(CELLS) * len(METHODS) and len(hard) == 160
    assert len({(r["query"], r["method"], r["reference"], r["future"]) for r in hard}) == 160
    with (folder / "summary.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            group = [
                e
                for e in episodes
                if all(
                    e[k] == row[k] for k in ("scene", "method", "reference", "future", "gallery")
                )
            ]
            outcomes = [e["outcome"] for e in group]
            ok = sum(o.startswith("true_") for o in outcomes)
            undecided = outcomes.count("insufficient")
            assert (len(group), ok, len(group) - ok - undecided, undecided) == tuple(
                int(row[k]) for k in ("n", "correct", "wrong", "undecided")
            )
    for scene in SCENES:
        # Independent verification directly against the older fork file, without
        # using the new planner's Actual object, route indexing or stopping code.
        with np.load(out / "experiment8_two_step_forks_ha0tbioi" / "raw" / f"{scene}.npz") as z:
            pred, frames, frame, parent, step = (
                z[k] for k in ("predictions", "frames", "frame", "parent", "step")
            )
            truth, qs, absent, meters = (z[k] for k in ("truth", "queries", "absent", "meters"))
            qi = {(q, bool(a)): i for i, (q, a) in enumerate(zip(qs, absent, strict=True))}
            leaves = np.flatnonzero(step == 3)
            first = frames[frame[parent[leaves]]]
            nodes = {("", ""): 0}
            nodes.update({(frames[frame[i]], ""): i for i in np.flatnonzero(step == 2)})
            nodes.update({(frames[frame[parent[i]]], frames[frame[i]]): i for i in leaves})
            for r in episodes:
                if r["scene"] != scene or r["gallery"] == "present3":
                    continue
                j = qi[r["query"], r["gallery"] == "absent3"]
                node = nodes[r["first"], r["second"]]
                answer = pred[node, j]
                assert float(r["meters"]) == pytest.approx(meters[node])
                assert (r["outcome"] == "insufficient") == bool(answer == ABSTAIN)
                assert r["outcome"].startswith("true_") == bool(
                    answer == (ABSENT if absent[j] else truth[j])
                )
            for r in hard:
                if r["scene"] != scene:
                    continue
                j = qi[r["query"], False]
                assert int(r["viable"]) == int(
                    (pred[leaves[first == r["first"]], j] == truth[j]).any()
                )
                assert int(r["correct"]) == int(
                    pred[nodes[r["first"], r["planned_second"]], j] == truth[j]
                )
