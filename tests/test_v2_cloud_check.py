from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from dinoexp.multiscene_capture import read_json
from dinoexp import v2_exposure as exposure
import run_multicar_v2_cloud_check as app
import run_multicar_v2_noise_check as noise
from run_multicar_v2_pilot import PILOT


def test_weather_pairs_and_extra_sun():
    bright = dict(sun_altitude_angle=65, sun_azimuth_angle=42, cloudiness=12)
    arms = {a["name"]: a for a in app.mine_plan(5, 16, 52, bright)}
    for pace in ("normal", "short"):
        a, b = arms[f"clear_{pace}"], arms[f"calm_{pace}"]
        assert (a["cloudiness"], b["cloudiness"]) == (0, 52)
        assert {k: v for k, v in a.items() if k not in ("name", "cloudiness")} == {
            k: v for k, v in b.items() if k not in ("name", "cloudiness")
        }
    assert {n for n, a in arms.items() if a["candidate"]} == {"calm_short", "clear_short"}
    assert arms["clear_other_sun"]["sun"] == dict(sun_altitude_angle=65, sun_azimuth_angle=42)
    assert len(app.mine_plan(0, 16, 52, bright)) == 5
    city = app.city_plan(16, 10)
    assert [(a["width"], a["ticks"], a["cloudiness"], a["wind"]) for a in city] == [
        (1024, 16, 10, 0),
        (1024, 16, 0, 0),
        (1536, 3, 0, 0),
        (1536, 3, 10, 0),
    ]


def test_mine_scene_overlay_and_sensor_key_use_identical_treatment(monkeypatch, tmp_path):
    weather = dict(cloudiness=52, sun_azimuth_angle=305, sun_altitude_angle=32)
    spec = dict(weather={"mine": weather.copy()})
    lock = dict(settings={"iso": 38400}, weather=weather, proof="native_1024/meter.json")
    world = MagicMock()
    world.get_map.return_value.name = "Mine_01"
    arm = dict(cloudiness=0, name="clear_short", wind=0)

    def scene_run(carla, world, scene, sites, base, v2, *args, **kw):
        applied = base["capture"]["weather"] | v2["weather"][scene["weather"]]
        assert applied == dict(weather, cloudiness=0, wind_intensity=0)
        key = ("Mine_01", tuple(sorted(applied.items())))
        assert base["capture"]["_exposure_locks"][key]["settings"] == lock["settings"]
        raise ValueError("checked weather")

    monkeypatch.setattr(noise, "scene_run", scene_run)
    with pytest.raises(ValueError, match="checked weather"):
        noise.capture_mine_arm(
            None,
            world,
            {"capture": {}},
            spec,
            {},
            {"weather": "mine"},
            {},
            "blue",
            tmp_path,
            lock,
            tmp_path,
            {},
            arm,
        )
    assert spec["weather"]["mine"]["cloudiness"] == 52


def test_same_iso_long_first_barrier_then_three_normal_measurements(tmp_path, monkeypatch):
    pilot = read_json(PILOT)
    cfg = dict(
        weather={},
        camera_attributes=pilot["camera_attributes"],
        warmup_ticks=16,
        metering=dict(
            pilot["metering"],
            iso_trials=[19200],
            histogram_fixed_levels=[],
            initial_warmup_ticks=96,
        ),
    )
    camera = exposure.WeatherCameras(None, MagicMock(), [], cfg, tmp_path)
    camera.map_name = "Town10HD_Opt"
    ticks = []

    def take(_, __, ___, cfg, *args, **kwargs):
        ticks.append(cfg["warmup_ticks"])
        image = np.full((8, 8, 3), 100, "uint8")
        return image, image, dict(rgb=dict(frame=sum(ticks)))

    monkeypatch.setattr(camera, "install", lambda settings, pose: dict(settings))
    monkeypatch.setattr(exposure, "get_pair", take)
    result = camera.meter([0] * 6)
    assert (
        result["settings"]["iso"] == 19200 and ticks == [96, 16, 16] and cfg["warmup_ticks"] == 16
    )


def test_compare_true_pairs_and_exclude_pose_and_timing_mismatch():
    row = dict(
        station=app.HARD[0],
        uid="A",
        pose=[0] * 6,
        pose_matched=True,
        mask_iou=1.0,
        static_matched_ticks=51,
        removal_ticks=51,
        removal_p95=22,
        static_matched_p95=10,
    )
    left = [row, dict(row, uid="B"), dict(row, uid="C"), dict(row, uid="D")]
    right = [
        dict(row, removal_p95=12, static_matched_p95=7),
        dict(row, uid="B", pose=[2] * 6),
        dict(row, uid="C", removal_ticks=90, static_matched_ticks=90),
        dict(row, uid="D", mask_iou=0.98),
    ]
    scores = app.score_differences(left, right, same_cadence=True)
    assert scores["n"] == 1 and scores["static_matched_p95"]["median_delta"] == -3
    assert scores["removal_p95"] == dict(lower=1, higher=0, median_delta=-10)
    assert app.score_differences(left, right, same_cadence=False)["n"] == 2


def test_city_arm_passes_requested_weather_and_fixed_exposure_into_real_protocol(
    monkeypatch, tmp_path
):
    from dinoexp.multiscene_capture import atomic_json

    arm = app.city_plan(16, 10)[2]
    cfg = dict(
        weather={"sun_altitude_angle": 60, "cloudiness": 10}, metering=read_json(PILOT)["metering"]
    )

    def banner(carla, world, capture, spec, folder, v1, frames, *, control_ticks):
        assert (capture["width"], capture["height"], control_ticks) == (1536, 1152, 3)
        assert capture["weather"] == dict(cloudiness=0, wind_intensity=0, sun_altitude_angle=60)
        assert capture["verify_weather"] and capture["metering"]["iso_trials"] == [19200]
        assert (
            capture["metering"]["initial_warmup_ticks"] == 96
            and not capture["metering"]["histogram_fixed_levels"]
        )
        (folder / "banner").mkdir()
        atomic_json(folder / "banner/weather.json", dict(actual=capture["weather"]))
        return dict(
            passed=True,
            cases=[
                dict(
                    frame=str(i),
                    uid="A",
                    expected=status,
                    passed=True,
                    audit=dict(status=status, repeat_p95=12),
                )
                for i, status in enumerate(["rejected"] * 3 + ["passed"] * 3)
            ],
        )

    monkeypatch.setattr(app, "banner_regression", banner)
    r = app.capture_city_arm(None, None, cfg, {}, {}, {}, tmp_path, arm)
    assert r["passed"] and r["actual_weather"]["cloudiness"] == 0 and len(r["cases"]) == 6
    assert cfg["weather"]["cloudiness"] == 10


def test_city_meter_failure_preserves_mine_and_runs_other_city_groups(tmp_path, monkeypatch):
    log = dict(results={"mine": {"clear_short": {"passed": True}}, "city": {}}, errors={}, plans={})
    monkeypatch.setattr(app, "archive_inputs", lambda *a: ({}, {}))
    monkeypatch.setattr(app, "preflight", lambda *a: None)

    def capture(carla, world, cfg, spec, v1, frames, folder, arm):
        if arm["name"] == "banner_1024_original":
            raise ValueError("meter did not lock")
        return dict(arm, passed=True)

    monkeypatch.setattr(app, "capture_city_arm", capture)
    cfg = dict(warmup_ticks=16, weather={"cloudiness": 10})
    config = dict(base={"capture": cfg}, pilot={}, v2={})
    app.stage_capture(
        "city", None, None, config, None, None, SimpleNamespace(v1_root=tmp_path), tmp_path, log
    )
    assert log["results"]["mine"]["clear_short"]["passed"]
    assert len(log["results"]["city"]) == 4
    assert log["results"]["city"]["banner_1024_original"]["error"] == "meter did not lock"
    assert log["results"]["city"]["banner_1536_clear"]["passed"]


def test_stages_continue_after_failure_and_never_mix_passing_weathers():
    log = dict(errors={}, results={"mine": {}, "city": {}})
    order = []

    def run(stage):
        order.append(stage)
        if stage == "mine":
            raise RuntimeError("could not capture mine")
        log["results"]["city"] = {f"banner_{w}_clear": dict(passed=True) for w in (1024, 1536)}

    assert app.run_stages(["mine", "city"], run, log) == "partial_measurements"
    assert order == ["mine", "city"]
    log["errors"].clear()
    log["results"]["mine"] = {"calm_short": dict(passed=True), "clear_short": dict(passed=False)}
    assert app.run_stages(order, lambda stage: None, log) == "needs_review"
    log["results"]["mine"]["clear_short"]["passed"] = True
    assert app.run_stages(order, lambda stage: None, log) == "checks_passed"
