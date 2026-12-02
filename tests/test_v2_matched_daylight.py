from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

import run_multicar_v2_pilot as app
from dinoexp import v2_daylight_city as city
from dinoexp.v2_daylight_city import GATE_WIDTHS, grade
from dinoexp.v2_matched_controls import SHOTS, capture_controls, replay_controls
from dinoexp.v2_pilot_validation import asset_reader
from dinoexp.multiscene_capture import atomic_json
from dinoexp.local_pairs import sha256


CFG = dict(
    delta_floor=10,
    max_control_p95=15,
    min_background_pixels=50,
    max_unconfirmed_fraction=0.2,
    noise_filter="box3_on_unstable_controls",
)


def capture_fixture(
    folder,
    static_values,
    *,
    restore=0,
    occluded=False,
    invalid_mask=False,
    empty_noise=0,
    highlight=False,
):
    tf = NS(location=NS(x=0, y=0, z=0), rotation=NS(pitch=0, yaw=0, roll=0))
    carla = NS(Location=NS, Rotation=NS, Transform=lambda loc, rot: NS(location=loc, rotation=rot))
    actor = NS(tf=tf)
    actor.set_transform = lambda value: setattr(actor, "tf", value)
    actor.get_transform = lambda: actor.tf
    pose = [0] * 6
    uid = "scene:B"
    mask = np.zeros((64, 64), bool)
    mask[12:52, 12:52] = True
    source = np.full((*mask.shape, 3), 30, np.uint8)
    source[mask] = 140
    if occluded:
        source[:, :32] = 30
    calls = []

    def photo(camera, tag, *, warmup_ticks):
        assert warmup_ticks == 3 and camera == pose
        number = len(calls) // len(SHOTS)
        shot = SHOTS[len(calls) % len(SHOTS)]
        assert tag.endswith("_" + shot)
        hidden = actor.tf.location.z > 900
        assert hidden == (shot in ("empty", "empty_repeat"))
        raw = np.zeros_like(source)
        if not hidden and not (invalid_mask and shot == "restored"):
            raw[mask] = [10, 17, 0]
        im = source.copy()
        if hidden:
            im[:] = 30 + (empty_noise if shot == "empty_repeat" else 0)
        if shot == "static_start":
            im[mask] += static_values[number]
        if shot == "restored":
            im[mask] += restore
            if highlight:
                im[16:20, 12:52] += 40
        calls.append(tag)
        frames = list(range(10 * len(calls), 10 * len(calls) + 5))
        return im, raw, dict(rgb=dict(pose=pose), burst_frames=frames)

    keep, qa, attempts = capture_controls(
        carla,
        photo,
        pose,
        uid,
        actor,
        tf,
        {uid: dict(ids=[17], tags=[10])},
        source,
        mask,
        CFG,
        folder,
        folder,
    )
    assert actor.tf is tf
    kwargs = dict(
        asset=asset_reader(folder, {}),
        source=source,
        mask=mask,
        cfg=CFG,
        actor_pose=pose,
        camera=pose,
        uid=uid,
        source_frame=0,
    )
    saved, result = replay_controls(attempts, **kwargs)
    assert result == qa and np.array_equal(saved, keep)
    return keep, qa, attempts, kwargs


@pytest.mark.parametrize(
    ("noise", "attempt_count", "expected"),
    [
        ([0], 1, "passed"),
        ([15], 1, "passed"),
        ([17, 0], 2, "passed"),
        ([20, 21, 22], 3, "inconclusive"),
    ],
)
def test_static_only_retries_and_pixel_replay(tmp_path, noise, attempt_count, expected):
    _, qa, attempts, inputs = capture_fixture(tmp_path, noise)
    assert qa["status"] == expected and len(attempts) == attempt_count
    assert len(list(tmp_path.glob("*/result.json"))) == attempt_count
    if attempt_count > 1:
        with pytest.raises(ValueError, match="retry history"):
            replay_controls(attempts[:1], **inputs)
    forged = deepcopy(attempts)
    forged[-1]["audit"]["restore_p85"] = 999
    with pytest.raises(ValueError, match="differs"):
        replay_controls(forged, **inputs)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"restore": 30}, "inconclusive"),
        ({"occluded": True}, "rejected"),
        ({"invalid_mask": True}, "inconclusive"),
        ({"empty_noise": 24}, "inconclusive"),
    ],
)
def test_stable_station_keeps_restore_and_occlusion_failures(tmp_path, args, expected):
    keep, qa, attempts, inputs = capture_fixture(tmp_path, [0], **args)
    assert qa["status"] == expected and len(attempts) == 1
    if args.get("occluded"):
        v = grade(
            inputs["mask"].astype("uint8"), inputs["mask"], keep, qa, expected, [16, 15, 24, 27]
        )
        assert v["passed"] and v["residual"] == 0
    with pytest.raises(ValueError, match="retry history"):
        replay_controls(attempts + attempts, **inputs)


def test_checked_cadence_and_wrong_foreground_hash(tmp_path):
    _, _, attempts, inputs = capture_fixture(tmp_path, [0])
    forged = deepcopy(attempts)
    forged[0]["shots"]["restored"]["frames"] = [
        t + 10 for t in forged[0]["shots"]["restored"]["frames"]
    ]
    with pytest.raises(ValueError, match="differs"):
        replay_controls(forged, **inputs)
    attempts[0]["shots"]["empty"]["rgb"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        replay_controls(attempts, **inputs)


def test_highlight_tail_preserves_good_pixels(tmp_path):
    keep, qa, attempts, _ = capture_fixture(tmp_path, [0], highlight=True)
    assert len(attempts) == 1 and qa["status"] == "passed"
    assert qa["repeat_p95"] > 15 and qa["restore_p85"] <= 15
    assert 0 < keep.sum() < qa["raw_pixels"] and not keep[18, 30]


def test_patch_residual_at_five_percent_and_geometry():
    raw = np.ones((20, 20), bool)
    keep = np.zeros_like(raw)
    keep[0] = True

    def verdict():
        return grade(
            raw.astype("uint8"), raw, keep, {"status": "rejected"}, "rejected", [0, 0, 20, 20]
        )

    assert verdict()["passed"] and verdict()["residual"] == 0.05
    keep[1, 0] = True
    assert not verdict()["passed"]
    keep[:] = False
    assert not grade(
        raw.astype("uint8"), raw, keep, {"status": "inconclusive"}, "rejected", [0, 0, 20, 20]
    )["passed"]


def test_city_triplet_capture_and_offline_validation(tmp_path, monkeypatch):
    spec = app.read_json(app.V2)
    spec["visibility"] = CFG
    world = MagicMock()
    world.get_blueprint_library.return_value.find.side_effect = lambda key: NS(
        key=key, set_attribute=lambda *_: None
    )
    carla = NS(Location=NS, Rotation=NS, Transform=lambda loc, rot: NS(location=loc, rotation=rot))
    actors, mapping, objects, frames, archive_rows = {}, {}, {}, {}, []
    old_masks = {}
    historical = {}
    counter = 0
    from capture import as_transform

    for i, label in enumerate("ABC"):
        uid = "scene_07:" + label
        objects[uid] = dict(blueprint=label, color="128,128,128", pose=[i, 0, 0, 0, 0, 0])
        mapping[uid] = dict(ids=[i + 1], tags=[10])
        mask = np.zeros((48, 64), bool)
        mask[10:38, 4 + 20 * i : 18 + 20 * i] = True
        old_masks[label] = mask
        path = tmp_path / (label + ".png")
        Image.fromarray(mask.astype("uint8") * 255).save(path)
        historical[uid] = dict(mask=dict(absolute=str(path), sha256=sha256(path)))
    patches = {}
    for frame, label, status in city.cases("city_1024", spec):
        pose = frames.setdefault(
            frame,
            dict(
                camera_pose=[len(frames) + 1, 0, 10, -60, 0, 0],
                rgb_sha256=frame,
                objects=historical,
            ),
        )["camera_pose"]
        uid = "scene_07:" + label
        archive_rows.append(
            dict(
                frame=frame,
                label=label,
                mask_sha256=historical[uid]["mask"]["sha256"],
                rgb_sha256=frame,
                camera_pose=pose,
                actor_pose=objects[uid]["pose"],
            )
        )
        if status == "rejected":
            x = 4 + "ABC".index(label) * 20
            patches[frame + "/" + label] = [x + 2, 14, x + 8, 30]
    spec["regression"]["occluder_patches_xyxy"] = patches
    atomic_json(tmp_path / "archive_audit.json", dict(cases=archive_rows))

    def frozen(carla, world, owned, bp, pose):
        tf = as_transform(carla, pose)
        actor = NS(tf=tf)
        actor.set_transform = lambda t: setattr(actor, "tf", t)
        actor.get_transform = lambda: actor.tf
        actors[bp.key] = actor
        return actor, tf, np.asarray(pose[:3]), {}

    def session(carla, world, cfg, directory):
        scale = cfg["width"] // 64

        def photo(pose, tag, **kw):
            nonlocal counter
            raw = np.zeros((48, 64, 3), np.uint8)
            rgb = np.full_like(raw, 30)
            for i, label in enumerate("ABC"):
                if actors[label].tf.location.z < 900:
                    raw[old_masks[label]] = [10, i + 1, 0]
                    rgb[old_masks[label]] = 140
            for key in patches:
                frame, label = key.split("/")
                if frames[frame]["camera_pose"] == pose:
                    x = 4 + "ABC".index(label) * 20
                    rgb[10:38, x : x + 9] = 30
            photo.last_rgb = rgb.repeat(scale, axis=0).repeat(scale, axis=1)
            counter += 10
            return (
                photo.last_rgb,
                raw.repeat(scale, axis=0).repeat(scale, axis=1),
                dict(
                    rgb=dict(frame=counter + 4, pose=pose),
                    burst_frames=list(range(counter, counter + 5)),
                ),
            )

        return nullcontext(([], [], photo))

    monkeypatch.setattr(city, "session", session)
    monkeypatch.setattr(city, "frozen", frozen)
    monkeypatch.setattr(city, "calibrated_instances", lambda *_: mapping)
    archive = dict(objects=objects, case=dict(anchor=dict(pose=[0] * 6)))
    for name, width in (("city_single_C", 64), ("city_1024", 64), ("city_1536", 128)):
        monkeypatch.setitem(GATE_WIDTHS, name, width)
        result = city.capture_gate(
            name, carla, world, dict(width=width), spec, archive, frames, tmp_path
        )
        assert result["passed"] and len(result["cases"]) == (1 if name == "city_single_C" else 6)
        city.audit_gate(tmp_path, name, spec, asset_reader(tmp_path, {}))
        assert (tmp_path / name / "comparison.jpg").is_file()


@pytest.mark.parametrize("stop", [None, *GATE_WIDTHS])
def test_daylight_release_is_ordered_and_bounded(tmp_path, monkeypatch, stop):
    pilot = app.read_json(app.PILOT)
    spec = app.read_json(app.V2)
    base = app.read_json(app.ROOT / spec["base_sensor_config"])
    scene_ids = []
    gates = []
    audited = []
    monkeypatch.setattr(app, "archived_mine", lambda *_: ({"main": "verified"}, "blue"))
    monkeypatch.setattr(app, "restore_map", lambda *_: nullcontext())
    monkeypatch.setattr(app, "switch", lambda *_: object())
    monkeypatch.setattr(app, "archive_inputs", lambda *_, **kw: ({}, {}))
    monkeypatch.setattr(app, "survey", lambda *args: {"main": "town"})

    def attempt(name, carla, world, cfg, *rest):
        gates.append(name)
        assert cfg["width"] == GATE_WIDTHS[name]
        return dict(passed=name != stop)

    monkeypatch.setattr(app, "capture_gate", attempt)
    monkeypatch.setattr(app, "audit_gate", lambda root, name, *args: audited.append(name))

    def scene(carla, world, s, sites, base, *args):
        scene_ids.append((s["id"], base["capture"]["width"], sites["main"]))
        return {"id": s["id"]}

    monkeypatch.setattr(app, "scene_run", scene)
    monkeypatch.setattr("dinoexp.v2_pilot_validation.audit", lambda *_: audited.append("both"))
    log = dict(gates={}, scenes=[])
    app.execute_daylight(None, None, spec, pilot, base, tmp_path, tmp_path, tmp_path, log)
    if stop:
        assert gates == list(GATE_WIDTHS)[: list(GATE_WIDTHS).index(stop) + 1]
        assert audited == gates[:-1] and not scene_ids and log["status"] == "gates_failed"
    else:
        assert audited == [*GATE_WIDTHS, "both"] and log["status"] == "awaiting_human_review"
        assert scene_ids == [("v2_01", 1024, "town"), ("v2_09", 1536, "verified")]
