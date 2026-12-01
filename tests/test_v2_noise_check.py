import numpy as np
import pytest

from dinoexp.multiscene_capture import read_json
from dinoexp.search_capture import save_png
from dinoexp.v2_noise_check import measure_row, noise_path, stationary_sequence, treatments
from dinoexp.v2_pilot_sites import trajectory
from dinoexp.v2_probe import rescale_patch
from run_multicar_v2_noise_check import HARD, summarize
from run_multicar_v2_pilot import PILOT, V2


def test_arms_only_vary_available_factors():
    assert [(a["wind"], a["ticks"]) for a in treatments(8, 16, 3)] == [
        (8, 16),
        (8, 3),
        (0, 16),
        (0, 3),
    ]
    assert [a["candidate"] for a in treatments(0, 16, 3)] == [False, True]
    with pytest.raises(ValueError):
        treatments(2, 16, 0)


def test_different_high_stations_and_gate():
    center = [0.0, 0.0, 0.0]
    path = trajectory(center, 15, 6, read_json(V2), read_json(PILOT))
    assert [r["state_id"] for r in noise_path(path, center, False)] == HARD
    selected = noise_path(path, center, True)
    assert len(selected) == 21
    high = [r for r in selected if r["stage"] == "high_probe"]
    assert len(high) == 9 and len({tuple(r["pose"][:3]) for r in high}) == 8
    rows = [
        dict(
            station=r["state_id"],
            stage=r["stage"],
            pose=r["pose"],
            elevation=61,
            uid="v2_09:" + c,
            clean=True,
            visibility="passed",
            static_matched_ticks=51,
            removal_ticks=51,
            static_short_p95=3,
            static_matched_p95=5,
            removal_p95=7,
            empty_p95=2,
            pose_matched=True,
            mask_iou=1.0,
        )
        for r in selected
        for c in "ABCDEF"
    ]
    assert summarize(rows)["candidate_checks_passed"]
    rows[0]["visibility"] = "inconclusive"
    assert not summarize(rows)["candidate_checks_passed"]
    rows[0]["visibility"] = "passed"
    for r in rows:
        if r["uid"].endswith(":F") and r["stage"] == "high_probe":
            if r["station"] == "high_probe_007":
                r["elevation"] = 54.9
            else:
                r["pose"] = [0.0] * 6
    s = summarize(rows)
    assert not s["candidate_checks_passed"] and len(s["high_stations"]["v2_09:F"]) == 1


def test_stationary_timeline_and_separate_noise(tmp_path, monkeypatch):
    mask = np.ones((8, 8), bool)
    raw = mask.astype("uint8") * 255

    def snapshot(i):
        return (
            np.full((8, 8, 3), i * 2, "uint8"),
            raw,
            {"burst_frames": [i * 10 + j for j in range(5)]},
        )

    def asset(name, pixels):
        return save_png(tmp_path, tmp_path / (name + ".png"), pixels)

    counter = iter(range(1, 4))

    def photo(pose, tag, *, warmup_ticks):
        assert warmup_ticks == 3
        return snapshot(next(counter))

    monkeypatch.setattr(
        "dinoexp.v2_noise_check.instance_labels", lambda *a: ({"A": mask, "B": mask}, None)
    )
    (last, _, meta), stationary = stationary_sequence(
        photo, [0] * 6, "station", snapshot(0), {}, [], tmp_path, tmp_path, 3
    )
    median = asset("median", last)
    a = dict(
        occupied_control=median,
        control_frames=[snapshot(i)[2]["burst_frames"] for i in (4, 5, 6)],
        raw_mask=asset("mask", raw),
        comparison={
            k: asset(k, snapshot(i)[0])
            for k, i in (("restored", 6), ("empty", 4), ("empty_repeat", 5))
        },
        elevation=60,
        quality={"eligible": True},
        visibility={"status": "passed", "repeat_p95": 6},
    )
    b = dict(
        a,
        occupied_control=a["comparison"]["restored"],
        control_frames=[snapshot(i)[2]["burst_frames"] for i in (7, 8, 9)],
        comparison=dict(a["comparison"], restored=asset("b_restored", snapshot(9)[0])),
    )
    result = measure_row(
        dict(
            median=median,
            stationary=stationary,
            stage="high_probe",
            state_id="high",
            objects={"A": a, "B": b},
            camera_pose=[0] * 6,
        ),
        tmp_path,
    )
    assert meta["burst_frames"] == list(range(30, 35))
    for r in result:
        assert (r["static_short_ticks"], r["static_matched_ticks"], r["removal_ticks"]) == (
            10,
            30,
            30,
        )
        assert (
            r["static_short_p95"],
            r["static_matched_p95"],
            r["removal_p95"],
            r["empty_p95"],
        ) == (2, 6, 6, 2)


def test_archived_banner_regions_cover_same_footprint():
    patch = [3, 8, 13, 21]
    assert rescale_patch(patch, (1024, 768), (1024, 768)) == patch
    assert rescale_patch(patch, (1024, 768), (1536, 1152)) == [4, 12, 20, 32]


@pytest.mark.parametrize("bad_removal", [False, True])
def test_banner_six_cases_use_real_source_and_resized_archive(tmp_path, monkeypatch, bad_removal):
    from contextlib import nullcontext
    from unittest.mock import MagicMock
    from PIL import Image
    import dinoexp.v2_probe as probe

    archived = np.zeros((16, 16), "uint8")
    archived[4:12, 4:12] = 255
    old = tmp_path / "old.png"
    Image.fromarray(archived).save(old)
    mask = np.repeat(np.repeat(archived > 0, 2, axis=0), 2, axis=1)
    rgb = np.full((32, 32, 3), 120, "uint8")
    pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    pos = [[f"pos{i}", "A"] for i in range(3)]
    neg = [[f"neg{i}", "A"] for i in range(3)]
    reg = dict(
        positive=pos,
        negative=neg,
        max_occluder_patch_acceptance=0.05,
        occluder_patches_xyxy={f"{name}/A": [4, 4, 8, 12] for name, _ in pos},
    )
    v2 = dict(
        regression=reg,
        visibility=dict(
            min_background_pixels=10,
            delta_floor=10,
            max_control_p95=15,
            max_unconfirmed_fraction=0.2,
        ),
    )
    uid = "town:A"
    frames = {
        name: dict(camera_pose=pose, objects={uid: {"mask": {"absolute": old}}}, rgb_sha256="old")
        for name, _ in pos + neg
    }
    source = dict(
        case=dict(scene_id="town", anchor={"pose": pose}),
        objects={uid: dict(blueprint="car", color="blue", pose=pose)},
    )

    def photo(pose, tag, *, warmup_ticks=None):
        assert warmup_ticks == (3 if "_" in tag else None)
        empty = "_empty" in tag
        img = rgb.copy()
        if empty:
            img[mask] = 65
            if tag.startswith("pos"):
                img[8:24, 8:16] = 120
        photo.last_rgb = img
        raw = np.zeros_like(mask) if empty and not bad_removal else mask
        return img, raw, dict(rgb=dict(frame=1), burst_frames=[1])

    monkeypatch.setattr(probe, "session", lambda *a: nullcontext(([], [], photo)))
    monkeypatch.setattr(probe, "frozen", lambda *a: (MagicMock(), pose, np.zeros(3), {}))
    monkeypatch.setattr(probe, "calibrated_instances", lambda *a: {})
    monkeypatch.setattr(probe, "instance_labels", lambda raw, *a: ({uid: raw}, None))
    monkeypatch.setattr(probe, "pose_values", lambda tf: pose)
    monkeypatch.setattr(probe, "as_transform", lambda _, p: p)
    result = probe.banner_regression(
        None, MagicMock(), {}, v2, tmp_path, source, frames, control_ticks=3
    )
    assert result["passed"] is (not bad_removal)
    assert len(result["cases"]) == 6
    for row in result["cases"]:
        assert (
            row["archived_mask_iou"] == 1.0
            and (tmp_path / "banner" / row["assets"]["source"]["path"]).is_file()
        )
        assert row["audit"]["status"] == row["expected"]
        if row["expected"] == "rejected":
            assert row["audit"]["occluder_patch_kept"] == 0.0
