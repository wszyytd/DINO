import numpy as np
import pytest

from dinoexp.five_scene_readout import (
    LABELS,
    direct_and_kernel,
    fold_plan,
    gallery_trials,
    open_metrics,
    fit_threshold,
    gap_bins,
    build_rows,
    train_lock,
    WIDTHS,
)
from dinoexp.five_scene_data import EXCLUDED, filter_corpus


def test_filter_individual_car_in_shared_frame():
    samples = {k: {} for k in (*EXCLUDED, "orbit_008/scene_07:B", "probe_008/scene_01:A")}
    assert set(filter_corpus(samples)) == {"orbit_008/scene_07:B", "probe_008/scene_01:A"}


def test_kernel_and_direct_score():
    from dinoexp.osnet_slot_memory import CarMemory

    bank = CarMemory("3d_fuse", 8, {"view_merge_degrees": 22.5})
    a, b = np.eye(512, dtype=np.float32)[:2]
    bank.write(a, [1, 0, 0], 0, 1)
    bank.write(b, [0, 1, 0], 90, 1)
    q = np.stack([a, b])
    rays = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    scores, _ = direct_and_kernel(bank, q, rays, (30,))
    for reader, values in bank.scores(q, rays).items():
        np.testing.assert_allclose(scores[reader], values)
    w = np.exp(-0.5 * (90 / 30) ** 2)
    np.testing.assert_allclose(scores[30], w / np.sqrt(1 + w * w), rtol=1e-5)


def test_leave_one_out_and_false_identity():
    scores = [0.6, 0.9, 0.1, 0.2]
    trials = gallery_trials(scores, "A")
    assert len(trials) == 4
    assert all(t["winner"] != t["omitted"] for t in trials)
    assert [(t["winner"], t["score"]) for t in trials if t["absent"]] == [("B", 0.9)]
    m = open_metrics(trials, 0.7)
    assert m["absent_n"] == 1 and m["present_n"] == 3
    assert m["fpr"] == 1 and m["frr"] == pytest.approx(1 / 3)
    assert m["present_wrong_accepted"] == 2
    assert m["balanced_accuracy"] == pytest.approx(1 / 3)
    assert m["identity_balanced_accuracy"] == 0
    assert fit_threshold([0.2, 0.4], [0.6, 0.8]) > 0.4


def test_gap_boundaries():
    assert gap_bins(30) == ["all", "seen_le30"]
    assert gap_bins(45) == ["all"]
    assert gap_bins(60) == ["all", "blind_gt45"]
    assert gap_bins(61) == ["all", "blind_gt45", "blind_gt60"]


def tiny(scene):
    samples, feats = {}, {}
    for stage, n in (("descent", 7), ("orbit", 18), ("probe", 18)):
        for i in range(n):
            frame = f"{stage}_{i:03}"
            for j, car in enumerate(LABELS):
                key = f"{frame}/{scene}:{car}"
                ray = [0, 0, 1] if stage == "descent" else [1, 0, 0]
                samples[key] = dict(
                    key=key,
                    scene=scene,
                    frame=frame,
                    stage=stage,
                    identity=scene + ":" + car,
                    rgb_sha256=scene + frame,
                    body_direction=ray,
                    quality=2.0,
                )
                feats[key] = np.eye(4, dtype=np.float32)[j]
    return samples, feats


def test_no_shared_frames_and_calibration_guard():
    samples, feats = tiny("scene_03")
    cfg = {"view_merge_degrees": 22.5, "tail_frames": ["orbit_017"] * 8}
    folds = fold_plan(samples, cfg)
    assert len(folds["natural25"]["writes"]) == 25
    assert len(folds["natural33"]["writes"]) == 33
    assert all(s.startswith("orbit_") for s in folds["orbit_to_high"]["writes"])
    for fold in folds.values():
        assert set(fold["writes"]).isdisjoint(samples[k]["frame"] for k in fold["queries"])
    rows = build_rows(samples, feats, cfg, "true/true", {}, WIDTHS, "osnet")
    assert all(np.argmax(r["scores"]["max_cosine"]) == LABELS.index(r["truth"]) for r in rows)
    with pytest.raises(ValueError, match="train"):
        train_lock([dict(rows[0], scene="scene_01")])


def test_train_lock_paired_open_report_and_validation_directions(tmp_path):
    import json
    from dinoexp.direction_protocol import TRAIN
    from dinoexp.five_scene_readout import locked_rows
    from dinoexp.five_scene_report import summarize, sensitivity

    cfg = {"view_merge_degrees": 22.5, "tail_frames": ["orbit_017"] * 8}
    rows = []
    for scene in TRAIN:
        s, f = tiny(scene)
        rows += build_rows(s, f, cfg, "true/true", {}, WIDTHS, "osnet")
    lock = train_lock(rows)
    assert lock["width_deg"] == min(WIDTHS)
    assert lock["thresholds"]["osnet"]["geometry"] > 0
    s, f = tiny("scene_01")
    # Rotate all predictions together. The actual coverage bin still uses physical rays.
    pred = {k: np.roll(v["body_direction"], 1) for k, v in s.items()}
    validation = []
    for mode in ("true/true", "pred/pred"):
        validation.extend(
            locked_rows(
                build_rows(s, f, cfg, mode, pred, (lock["width_deg"],), "osnet"), lock["width_deg"]
            )
        )
    assert all(
        r["gap_deg"] == pytest.approx(90) for r in validation if r["task"] == "orbit_to_high"
    )
    summary, pairs = summarize(validation, lock, tmp_path)
    assert all(r["closed"]["correct"] == r["closed"]["n"] for r in summary)
    assert all(r["open"]["balanced_accuracy"] == 1 for r in summary)
    assert all(not p["lost"] and not p["rescued"] for p in pairs + sensitivity(validation))
    example = json.loads((tmp_path / "absent_trials.jsonl").read_text().splitlines()[0])
    assert example["absent"] and example["decision"] == "ABSENT"


def test_cache_roundtrip_and_tamper(tmp_path):
    from dinoexp.five_scene_data import read_cache, cache_contract
    from dinoexp.region_ab_data import sha, write_json

    samples, pred = {"x": {}}, {"x": [1.0, 0.0, 0.0]}
    files = {}
    for name, shape, dtype in (
        ("osnet", (1, 512), "f4"),
        ("dino_mean", (1, 768), "f4"),
        ("dino_grid", (1, 16, 768), "f2"),
        ("uniform", (1, 3), "f8"),
    ):
        a = np.zeros(shape, dtype=dtype)
        a[..., 0] = 1
        path = tmp_path / (name + ".npy")
        np.save(path, a)
        files[name] = sha(path)
    write_json(
        tmp_path / "features.json",
        dict(
            contract=cache_contract(samples, pred),
            observations=samples,
            keys=["x"],
            uniform_keys=["x"],
            files=files,
        ),
    )
    features, directions = read_cache(tmp_path, samples, pred)
    assert features["dino_mean"]["x"].shape == (768,)
    np.testing.assert_array_equal(directions["x"], pred["x"])
    del features, directions  # Release the read-only file mappings before simulating corruption.
    (tmp_path / "osnet.npy").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="payload hash"):
        read_cache(tmp_path, samples, pred)


def test_extract_both_dino_descriptors_with_one_backbone_call(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from dinoexp.five_scene_data import extract
    from dinoexp.region_ab_data import sha

    class FixtureRuntime:
        cfg = {"image_size": 28}
        calls = 0

        def raw(self, pictures):
            self.calls += 1
            return np.ones((len(pictures), 1, 4, 768), dtype=np.float32)

        tensor = staticmethod(torch.from_numpy)

    Image.new("RGB", (18, 16), "blue").save(tmp_path / "rgb.png")
    mask = Image.new("L", (18, 16), 0)
    mask.paste(255, (2, 2, 14, 14))
    mask.save(tmp_path / "mask.png")
    sample = dict(
        image="rgb.png",
        rgb_sha256=sha(tmp_path / "rgb.png"),
        size=[18, 16],
        bbox=[1, 1, 15, 15],
        tight=[2, 2, 14, 14],
        mask=dict(path="mask.png", sha256=sha(tmp_path / "mask.png")),
    )
    samples = {"a": sample, "b": sample}
    embedded = []
    vec = np.zeros(512, dtype=np.float32)
    vec[12] = 1

    def embed(image):
        embedded.append(image.size)
        return vec

    rt = FixtureRuntime()
    extract(tmp_path, samples, {"b": [0.0, 0.0, 1.0]}, {"a": -vec}, rt, embed, tmp_path, 2)
    assert rt.calls == 1 and embedded == [(12, 12)]
    np.testing.assert_array_equal(np.load(tmp_path / "osnet.npy"), [-vec, vec])
    assert np.load(tmp_path / "dino_grid.npy").shape == (2, 16, 768)
    np.testing.assert_allclose(
        np.linalg.norm(np.load(tmp_path / "dino_mean.npy"), axis=-1), 1, atol=1e-5
    )
