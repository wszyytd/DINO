from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

import run_multicar_v2_pilot as app
from dinoexp.multiscene_capture import atomic_json, read_json
from dinoexp.search_capture import save_png
from dinoexp.v2_exposure import measure
from dinoexp.v2_pilot_validation import reuse_banner


def client(name):
    c = MagicMock()
    w = c.get_world.return_value
    w.get_map.return_value.name = "Carla/Maps/" + name
    w.get_settings.return_value.synchronous_mode = False
    w.get_actors.return_value = []
    c.get_available_maps.return_value = [
        "/Game/Carla/Maps/Mine_01",
        "/Game/Carla/Maps/Town10HD_Opt",
    ]
    return c


def fake_clock(monkeypatch):
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(app, "time", NS(monotonic=lambda: clock[0], sleep=sleep))


def test_switch_reconnects_once_and_restores_original_map(monkeypatch):
    fake_clock(monkeypatch)
    original, mine, restore = client("Town10HD_Opt"), client("Mine_01"), client("Mine_01")
    restore.load_world.side_effect = lambda _: setattr(
        restore.get_world.return_value.get_map.return_value, "name", "Town10HD_Opt"
    )
    access = app.MapAccess(original, MagicMock(side_effect=[mine, restore]), 15)
    with app.restore_map(access, 5):
        assert app.switch(access, "Mine_01", 5) is mine.get_world.return_value
    original.load_world.assert_called_once_with("/Game/Carla/Maps/Mine_01")
    mine.load_world.assert_not_called()
    mine.get_world.return_value.wait_for_tick.assert_called_once()
    restore.load_world.assert_called_once_with("/Game/Carla/Maps/Town10HD_Opt")
    restore.get_world.return_value.apply_settings.assert_called_once()


def test_switch_times_out_with_last_map(monkeypatch):
    fake_clock(monkeypatch)
    old = client("Town10HD_Opt")
    access = app.MapAccess(old, lambda: old, 15)
    with pytest.raises(TimeoutError, match="Mine_01.*last observation: Town10HD_Opt"):
        app.switch(access, "Mine_01", 2)
    old.load_world.assert_called_once()
    assert old.get_world.return_value.wait_for_tick.call_count > 1


def test_switch_requires_empty_destination(monkeypatch):
    fake_clock(monkeypatch)
    old, target = client("Town10HD_Opt"), client("Mine_01")
    target.get_world.return_value.get_actors.return_value = [NS(type_id="vehicle.test")]
    with pytest.raises(RuntimeError, match="existing actors"):
        app.switch(app.MapAccess(old, lambda: target, 15), "Mine_01", 3)


def test_load_and_cleanup_failures_preserve_both_diagnostics():
    old = client("Town10HD_Opt")
    old.load_world.side_effect = RuntimeError("travel error")
    access = app.MapAccess(old, MagicMock(side_effect=RuntimeError("RPC offline")), 15)
    with pytest.raises(
        RuntimeError, match="Mine_01.*travel error.*restore Town10HD_Opt.*RPC offline"
    ):
        with app.restore_map(access, 3):
            app.switch(access, "Mine_01", 3)


def banner_fixture(source, dest):
    pilot, spec = read_json(app.PILOT), read_json(app.V2)
    base = read_json(app.ROOT / spec["base_sensor_config"])
    cfg = dict(pilot=pilot, v2=spec, base=base)
    folder = source / "banner"
    meter = folder / "exposure_01"
    meter.mkdir(parents=True)
    dest.mkdir()
    patch = [17, 17, 23, 23]
    for key in spec["regression"]["occluder_patches_xyxy"]:
        spec["regression"]["occluder_patches_xyxy"][key] = patch
    for root in (source, dest):
        atomic_json(root / "configuration.json", cfg)
        atomic_json(root / "archive_audit.json", dict(status="v1_inputs_verified"))
    atomic_json(source / "run.json", {"gates": {"banner": {"passed": True}}})
    rgb = np.full((64, 64, 3), 120, np.uint8)
    inst = np.ones_like(rgb)
    settings = dict(pilot["camera_attributes"], iso=12800)
    actual = {k: str(v) for k, v in settings.items()}
    sample = dict(
        rgb=save_png(meter, meter / "rgb.png", rgb),
        instance=save_png(meter, meter / "inst.png", inst),
        stats=measure(rgb, inst),
    )
    common = dict(map="Carla/Maps/Town10HD_Opt", weather=base["capture"]["weather"])
    trial = dict(
        passed=True,
        settings=settings,
        actual=actual,
        samples=[dict(sample, frame=i) for i in range(3)],
    )
    atomic_json(
        meter / "meter.json", dict(**common, passed=True, policy=pilot["metering"], trials=[trial])
    )
    atomic_json(
        folder / "sensor.json",
        dict(
            locks=[
                dict(
                    **common,
                    settings=settings,
                    actual=actual,
                    proof="banner/exposure_01/meter.json",
                )
            ]
        ),
    )
    mask = np.zeros((64, 64), np.uint8)
    mask[16:48, 16:48] = 255
    rows, frames = [], {}
    for group in ("positive", "negative"):
        for frame, label in spec["regression"][group]:
            ref = frames.setdefault(frame, dict(rgb_sha256=frame, objects={}))
            uid = "scene_07:" + label
            confirmed = mask.copy()
            if group == "positive":
                confirmed[:32] = 0
            full = rgb.copy()
            full[confirmed > 0] = 190
            stem = frame + "_" + label
            arrays = dict(
                full=full,
                restored=full,
                empty=rgb,
                empty_repeat=rgb,
                raw_mask=mask,
                confirmed=confirmed,
            )
            assets = {
                k: save_png(folder, folder / (stem + k + ".png"), v) for k, v in arrays.items()
            }
            ref["objects"][uid] = dict(mask=dict(absolute=str(folder / assets["raw_mask"]["path"])))
            rows.append(
                dict(
                    frame=frame,
                    uid=uid,
                    source_rgb_sha256=frame,
                    assets=assets,
                    archived_mask_iou=1,
                    restored_mask_iou=1,
                    passed=True,
                    expected="rejected" if group == "positive" else "passed",
                    audit=dict(occluder_patch_xyxy=patch),
                )
            )
    atomic_json(source / "banner.json", dict(complete=True, passed=True, cases=rows))
    return frames


@pytest.mark.parametrize("fault", [None, "hash", "case", "exposure", "gate", "protocol"])
def test_reuse_needs_pixels_and_exposure_proofs(tmp_path, fault):
    source, dest = tmp_path / "source", tmp_path / "new"
    frames = banner_fixture(source, dest)
    if fault == "hash":
        next((source / "banner").glob("*confirmed.png")).write_bytes(b"damaged")
    elif fault == "case":
        rows = read_json(source / "banner.json")["cases"][:-1]
        atomic_json(source / "banner.json", dict(complete=True, passed=True, cases=rows))
    elif fault == "exposure":
        (source / "banner/exposure_01/rgb.png").write_bytes(b"damaged")
    elif fault == "gate":
        atomic_json(source / "run.json", dict(gates={}))
    elif fault == "protocol":
        cfg = read_json(dest / "configuration.json")
        cfg["v2"]["visibility"]["delta_floor"] = 30
        atomic_json(dest / "configuration.json", cfg)
    if fault:
        with pytest.raises(ValueError):
            reuse_banner(source, dest, frames)
        assert not (dest / "banner.json").exists()
    else:
        result = reuse_banner(source, dest, frames)
        assert result["source"] == str(source) and result["files_verified"] == 38
        assert (dest / "banner.json").read_bytes() == (source / "banner.json").read_bytes()
