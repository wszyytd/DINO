"""Paired gallery geometry and frozen-score archive checks, without model inference."""

from copy import deepcopy

import numpy as np
import pytest

from dinoexp.multicar_descent_orbit import rotation
from dinoexp.region_ab_data import read_json
from dinoexp.view_direction_readout import (
    METHODS,
    RULES,
    body_direction,
    paired_galleries,
    paired_results,
    scoring_group,
)
import run_experiment8_view_direction as cli


def test_direction_uses_center_and_full_vehicle_rotation():
    pose = [31, 19, 2, 17, 130, -21]
    center = [32, 20, 3]
    ray = np.array([2, -3, 4])
    eye = center + rotation(pose) @ ray
    np.testing.assert_allclose(
        body_direction([*eye, 0, -45, 0], center, pose), ray / np.linalg.norm(ray)
    )
    with pytest.raises(ValueError, match="invalid"):
        body_direction(center, center, pose)


def test_sphere_accounts_for_elevation_wrap_and_stable_bank_order():
    from dinoexp.core import camera_pose

    photos, directions = {}, {}
    for k, az, el in [("q", 179, 20), ("roof", 179, 83), ("rear", -179, 20), ("tie", -179, 20)]:
        photos[k] = {"azimuth": az}
        eye = camera_pose([0, 0, 0], 0, az, el, 4)
        directions[k] = body_direction(eye, [0, 0, 0], [0] * 6)
    galleries = paired_galleries("q", photos, {"A": ["roof", "rear", "tie"]}, directions)
    assert galleries["horizontal"][0]["sample"] == "roof"
    choice = galleries["spherical"][0]
    assert choice["sample"] == "rear" and choice["gap"] == 2
    assert choice["sphere_gap_deg"] < 2


def fixture_scores():
    plan = dict(labels=list("ABCD"), samples={}, questions=[])
    baseline, rows = [], []
    for car, old_pred, new_pred in zip("ABCD", "BBCD", "ACCD", strict=True):
        identity = dict(query="query" + car, truth=car, scene="mock")
        q = dict(identity)
        for rule, pred in zip(RULES, (old_pred, new_pred), strict=True):
            q[rule] = [dict(sample=rule + label, gap=0, sphere_gap_deg=0) for label in "ABCD"]
            scores = {m: [float(k == pred) for k in "ABCD"] for m in METHODS}
            rows.append(dict(identity, gallery=q[rule], scores=scores))
            if rule == "horizontal":
                baseline.append(
                    dict(
                        identity,
                        predictions={"closed": dict.fromkeys(METHODS, pred)},
                        scores=scores,
                    )
                )
        plan["questions"].append(q)
    return plan, rows, baseline


def test_paired_stats_and_archive_drift():
    plan, rows, baseline = fixture_scores()
    inputs = scoring_group(plan)
    assert [r["gallery"] for r in inputs["questions"]] == [r["gallery"] for r in rows]
    paired, summary = paired_results(plan, rows, baseline)
    assert paired[0]["spherical"]["predictions"]["dino_grid"] == "A"
    for d in summary.values():
        assert d["corrected"] == ["queryA"] and d["broken"] == ["queryB"]
        assert d["kept_correct"] == ["queryC", "queryD"] and not d["still_wrong"]
        assert d["spherical"]["macro_recall"] == 0.75
        assert d["spherical"]["confusion"]["B"]["C"] == 1
    invalid = deepcopy(rows)
    invalid[0]["scores"]["osnet_foreground"][0] += 0.02
    with pytest.raises(ValueError, match="horizontal"):
        paired_results(plan, invalid, baseline)
    rows[1]["gallery"] = rows[0]["gallery"]
    with pytest.raises(ValueError, match="gallery differs"):
        paired_results(plan, rows, baseline)


def test_direction_entrypoint(tmp_path, monkeypatch):
    plan, rows, baseline = fixture_scores()
    monkeypatch.setattr(cli, "load_plan", lambda *args: (plan, baseline, {}))
    monkeypatch.setattr(cli, "verify_assets", lambda *args: None)
    monkeypatch.setattr(cli, "frozen_scorers", lambda *args: (None, None, {}))
    monkeypatch.setattr(cli, "score_group", lambda *args, **kwargs: rows)
    folder = tmp_path / "run"
    cli.main(["--output", str(folder)])
    assert read_json(folder / "run.json")["status"] == "complete"
    assert len(read_json(folder / "questions.json")) == 4
    assert "queryA" in (folder / "report.md").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        cli.main(["--output", str(folder)])
