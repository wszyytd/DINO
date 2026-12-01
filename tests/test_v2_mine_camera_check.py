import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from PIL import Image

import run_multicar_v2_mine_camera_check as check
from dinoexp.multiscene_capture import atomic_json, read_json
from dinoexp.v2_pilot_sites import mine_camera_check_path, trajectory
from run_multicar_v2_pilot import PILOT, V2


def test_paired_stations_and_independent_high_repeat():
    center = [5, -7, 2]
    path = trajectory(center, 41, 6, read_json(V2), read_json(PILOT))
    rows = mine_camera_check_path(path, center)
    assert [r["state_id"] for r in rows] == list(check.FOCUS)
    a, b = rows[2]["pose"], rows[3]["pose"]
    assert a[:2] == b[:2] and a[2] + 2 == b[2] and b[4:] == a[4:]
    assert math.isclose(
        b[3], -math.degrees(math.atan2(b[2] - center[2], math.dist(b[:2], center[:2])))
    )
    assert rows[-1]["pose"] == rows[-2]["pose"]
    assert len(path) == 51


def test_report_flags_mismatched_pose_and_uses_actual_native_rgb(tmp_path):
    arms = []
    for i, (w, h) in enumerate(check.SIZES):
        arm = []
        directory = tmp_path / f"native_{w}"
        directory.mkdir()
        atomic_json(
            directory / "sensor.json",
            dict(locks=[dict(map="mine", weather={}, settings={"iso": 100})]),
        )
        Image.new("RGB", (w, h), "gray").save(directory / "rgb.png")
        Image.new("L", (w, h), 255).save(directory / "raw.png")
        obj = dict(
            quality=dict(confirmed_pixels=20, eligible=True),
            visibility=dict(status="passed", repeat_p95=10),
            raw_quality=dict(mask_fill_ratio=0.6),
            pose=[i, 0, 0, 0, 0, 0],
            raw_mask=dict(path=f"native_{w}/raw.png"),
        )
        for name in check.FOCUS:
            arm.append(
                dict(
                    camera_pose=[0] * 6,
                    state_id=name,
                    image_path=f"native_{w}/rgb.png",
                    objects={"v2_09:" + u: obj for u in "ABCDEF"},
                )
            )
        arms.append(arm)
    check.compare(tmp_path, arms)
    assert "| 否 |" in (tmp_path / "report.md").read_text(encoding="utf8")
    assert (tmp_path / "comparison.jpg").is_file()
    arms[1].pop()
    with pytest.raises(ValueError, match="incomplete"):
        check.compare(tmp_path, arms)


def test_live_mode_cannot_call_full_pilot_and_exits_on_failure(tmp_path, monkeypatch):
    import capture

    cfg = dict(host="localhost", port=2000, timeout=5)
    spec = dict(version="0.10.0")
    scene = dict(map="Mine_01")
    pilot = dict(map_load_timeout_seconds=20)
    sites = dict(main=dict(index=0))
    source = tmp_path / "archive"
    source.mkdir()
    for name in ("configuration", "run", "v2_09_survey", "paint"):
        atomic_json(source / (name + ".json"), {})
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(
        check,
        "source_plan",
        lambda _: (dict(base=dict(capture=cfg), pilot=pilot, v2=spec), scene, sites, "blue"),
    )
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace())
    monkeypatch.setattr(capture, "connect", lambda *_: (None, None, ["0.10.0"] * 2))
    monkeypatch.setattr(check, "check_server", lambda *_: None)
    monkeypatch.setattr(check, "switch", lambda *_: None)
    monkeypatch.setattr(check, "restore_map", lambda *_: nullcontext())
    (tmp_path / "data").mkdir()
    states = []

    def sample(carla, world, plan, sites, base, *args, camera_check):
        assert camera_check and plan["map"] == "Mine_01"
        c = base["capture"]
        states.append((c["width"], c["height"], id(c["_exposure_locks"])))
        if len(states) == 2:
            raise RuntimeError("sensor did not settle")
        return []

    monkeypatch.setattr(check, "scene_run", sample)
    monkeypatch.setattr(sys, "argv", ["check", str(source), "--capture"])
    with pytest.raises(RuntimeError, match="did not settle"):
        check.main()
    assert [(w, h) for w, h, _ in states] == list(check.SIZES)
    assert states[0][-1] == states[1][-1]
    assert not (tmp_path / "data/.capture.lock").exists()
    assert read_json(next((tmp_path / "out").glob("*/run.json")))["status"] == "failed"
