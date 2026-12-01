import itertools
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

import run_multicar_v2_pilot as app
from dinoexp import v2_exposure as exposure
from dinoexp.multiscene_capture import read_json
from dinoexp.search_episodes import json_rows
from dinoexp.v2_pilot_validation import audit_exposures
from dinoexp.v2_render_checks import visibility
from dinoexp import v2_probe


@pytest.mark.parametrize(
    "level,instance,reasons",
    [
        (0, 1, ["near-black RGB"]),
        (115, 0, ["empty instance segmentation"]),
        (0, 0, ["near-black RGB", "empty instance segmentation"]),
    ],
)
def test_bad_pair_debugs_both_streams(tmp_path, monkeypatch, level, instance, reasons):
    frames = itertools.count(1)

    def pair(*args):
        n = next(frames)
        return [NS(frame=n, arr=np.full((10, 10, 3), x, np.uint8)) for x in (level, instance)]

    monkeypatch.setattr(exposure, "next_pair", pair)
    monkeypatch.setattr(exposure, "_rgb", lambda frame: frame.arr)
    monkeypatch.setattr(exposure, "frame_metadata", lambda frame, cfg: {"frame": frame.frame})
    monkeypatch.setattr(exposure, "check_pair", lambda _: None)
    with pytest.raises(ValueError, match=reasons[0]):
        exposure.get_pair(None, None, None, {}, tmp_path / "retries.jsonl", "calibration_base")
    folder = tmp_path / "failed_frames"
    rows = json_rows(folder / "frames.jsonl")
    assert len(rows) == 3 and all(r["reasons"] == reasons for r in rows)
    for row in rows:
        assert row["metrics"] == dict(
            rgb_mean=level, rgb_median=level, instance_nonzero_pixels=100 * instance
        )
        for suffix, value in (("rgb", level), ("instance", instance)):
            with Image.open(folder / f"{row['stem']}_{suffix}.png") as im:
                assert np.all(np.array(im) == value)


def test_weather_measurement_reuse_and_offline_pixel_audit(tmp_path, monkeypatch):
    pilot, spec = read_json(app.PILOT), read_json(app.V2)
    base = read_json(app.ROOT / spec["base_sensor_config"])
    policy = dict(pilot["metering"], iso_trials=[100, 400], histogram_fixed_levels=[8])
    pilot["metering"] = policy
    frames = itertools.count(1)

    def spawn(carla, world, owned, cfg):
        sensors = [MagicMock(), MagicMock()]
        settings = cfg["camera_attributes"]
        sensors[0].attributes = {k: str(v) for k, v in settings.items()}
        owned.extend(sensors)
        return sensors, [settings, object()]

    def rgb(carla, world, owned, cfg, settings, pose):
        sensor = MagicMock()
        sensor.attributes = {k: str(v) for k, v in settings.items()}
        owned.append(sensor)
        return sensor, settings

    def get(world, queues, pose, cfg, failures, tag, *, metering):
        settings = queues[0]
        assert metering
        level = 0 if settings["iso"] == 100 else 112
        if world.get_map().name.endswith("Mine_01"):
            level = 110 if settings["exposure_mode"] == "histogram" else 245
        return (
            np.full((12, 12, 3), level, np.uint8),
            np.ones((12, 12, 3), np.uint8),
            dict(rgb=dict(frame=next(frames))),
        )

    monkeypatch.setattr(exposure, "spawn_sensors", spawn)
    monkeypatch.setattr(exposure, "spawn_rgb", rgb)
    monkeypatch.setattr(exposure, "get_pair", get)
    monkeypatch.setattr(exposure, "place_camera", lambda *args: None)
    cfg = dict(
        base["capture"],
        metering=policy,
        burst=5,
        camera_attributes=pilot["camera_attributes"],
        _exposure_locks={},
    )

    def run(name, town, weather_names):
        w = MagicMock()
        w.get_map.return_value.name = "Carla/Maps/" + town
        directory = tmp_path / name
        directory.mkdir()
        cam = exposure.WeatherCameras(None, w, [], cfg, directory)
        for weather in weather_names:
            cfg["weather"] = base["capture"]["weather"] | spec["weather"].get(weather, {})
            segmentation = cam.sensors[1] if cam.sensors else None
            cam.ensure([0] * 6)
            cam.ensure([1] * 6)
            if segmentation is not None:
                assert cam.sensors[1] is segmentation and not segmentation.destroy.called
        assert len(cam.history) == len(weather_names)
        return cam

    town, mine = pilot["scenes"]
    run("banner", town["map"], [None])
    for i, model in enumerate(pilot["fleet"]):
        cam = run("paint_" + model, mine["map"], [mine["weather"]])
        assert cam.history[0]["reused"] == (i > 0)
        assert (
            cam.history[0]["settings"]["exposure_min_bright"]
            == cam.history[0]["settings"]["exposure_max_bright"]
        )
    for s in (mine, town):
        run(s["id"], s["map"], [s["weather"], s["ref_weather"]])

    def asset(record, directory):
        with Image.open(directory / record["path"]) as im:
            return np.array(im)

    config = dict(base=base, pilot=pilot, v2=spec)
    assert audit_exposures(tmp_path, config, asset) == 5
    proof = read_json(tmp_path / "banner/exposure_01/meter.json")
    assert not proof["trials"][0]["passed"]
    sample = proof["trials"][-1]["samples"][0]["rgb"]["path"]
    Image.new("RGB", (12, 12)).save(tmp_path / "banner/exposure_01" / sample)
    with pytest.raises(ValueError, match="statistics differ"):
        audit_exposures(tmp_path, config, asset)


def test_exposure_clipping_and_repeat_drift():
    policy = read_json(app.PILOT)["metering"]
    rgb = np.full((10, 10, 3), 100, np.uint8)
    raw = np.ones_like(rgb)
    good = exposure.measure(rgb, raw)
    assert exposure.stable([good] * 3, policy)
    assert not exposure.stable([good, good, exposure.measure(rgb + 5, raw)], policy)
    rgb[0, :2, 0] = 255
    assert not exposure.in_range(exposure.measure(rgb, raw), policy)


@pytest.mark.parametrize(
    "levels, expected",
    [
        ({25600: 110}, [25600]),
        ({25600: 78, 51200: 158, 38400: 117}, [25600, 51200, 38400]),
        ({25600: 148, 12800: 73, 19200: 102}, [25600, 12800, 19200]),
    ],
)
def test_manual_bracketing_uses_measured_brightness(tmp_path, monkeypatch, levels, expected):
    pilot = read_json(app.PILOT)
    cfg = dict(camera_attributes=pilot["camera_attributes"], metering=pilot["metering"], weather={})
    cam = exposure.WeatherCameras(None, MagicMock(), [], cfg, tmp_path)
    cam.map_name = "Town10HD_Opt"
    attempted = []

    def install(settings, pose):
        attempted.append(settings["iso"])
        assert settings["exposure_mode"] == "manual"
        return {k: str(v) for k, v in settings.items()}

    frames = itertools.count(1)

    def read(*args, **kw):
        rgb = np.full((12, 12, 3), levels[attempted[-1]], np.uint8)
        return rgb, np.ones_like(rgb), {"rgb": {"frame": next(frames)}}

    monkeypatch.setattr(cam, "install", install)
    monkeypatch.setattr(exposure, "get_pair", read)
    assert cam.meter([0] * 6)["settings"]["iso"] == expected[-1]
    assert attempted == expected


def test_read_only_health_check_exercises_actor_rpc_and_new_frame():
    world = MagicMock()
    world.get_map.return_value.name = "Carla/Maps/Town10HD_Opt"
    world.get_settings.return_value.synchronous_mode = False
    world.get_actors.return_value = []
    world.get_snapshot.return_value.frame = 10
    world.wait_for_tick.return_value.frame = 12

    def check():
        return app.check_server(world, ["0.10.0"] * 2, "0.10.0", 5)

    assert check()["frames"] == [10, 12]
    world.tick.assert_not_called()
    world.wait_for_tick.return_value.frame = 10
    with pytest.raises(RuntimeError, match="did not advance"):
        check()
    world.get_actors.side_effect = RuntimeError("std::exception")
    with pytest.raises(RuntimeError, match="std::exception"):
        check()


def test_mapping_failure_preserves_synchronized_pixels(tmp_path, monkeypatch):
    image = np.full((10, 10, 3), 105, np.uint8)
    raw = np.ones_like(image)

    def photo(pose, tag):
        photo.last_rgb = image
        return image, raw, {"rgb": {"frame": 12}}

    def calibrate(world, carla, sensors, snap, *args):
        snap([], "calibration_hidden")
        raise ValueError("ambiguous mapping")

    monkeypatch.setattr(v2_probe, "calibrate", calibrate)
    with pytest.raises(ValueError, match="ambiguous"):
        v2_probe.calibrated_instances(None, None, [], photo, [], [], {}, {"metering": {}}, tmp_path)
    folder = tmp_path / "failed_frames"
    record = read_json(folder / "calibration_hidden_12.json")
    assert record["stats"]["instance_nonzero_pixels"] == 100
    with Image.open(folder / record["rgb"]["path"]) as im:
        np.testing.assert_array_equal(im, image)


def test_spatial_noise_filter_preserves_unsupported_banner_pixels():
    cfg = dict(
        delta_floor=10,
        max_control_p95=15,
        max_unconfirmed_fraction=0.2,
        min_background_pixels=100,
        noise_filter="box3_on_unstable_controls",
    )
    m = np.zeros((64, 64), bool)
    m[8:56, 8:56] = True
    empty = np.full((64, 64, 3), 45, np.uint8)
    full = empty.copy()
    full[m] = 155
    full[20:44, 12:52] = empty[20:44, 12:52]
    restored = full.copy()
    checker = np.indices(m.shape).sum(axis=0) % 2 == 0
    restored[m & checker] += 20
    restored[m & ~checker] -= 20
    keep, qa = visibility(full, empty, restored, empty, m, cfg)
    assert qa["filter"] == "box3" and qa["status"] == "rejected"
    assert not keep[20:44, 12:52].any()
    _, qa = visibility(full, empty, full + 35, empty, m, cfg)
    assert qa["status"] == "inconclusive"
