import numpy as np
import pytest

from dinoexp.direction_protocol import angles, mirror_direction
from dinoexp.view_direction_readout import body_direction


@pytest.mark.parametrize("camera", [(2, 0, 0), (0, 2, 0), (2, 3, 4), (-2, -3, 4)])
def test_mirror_is_vehicle_sagittal_reflection(camera):
    pose = [0] * 6
    ray = body_direction(camera, [0, 0, 0], pose)
    reflected = body_direction([camera[0], -camera[1], camera[2]], [0, 0, 0], pose)
    np.testing.assert_allclose(mirror_direction(ray), reflected)
    np.testing.assert_allclose(mirror_direction(reflected), ray)
    assert angles(reflected)[1] == pytest.approx(angles(ray)[1])
    assert (angles(ray)[0] + angles(reflected)[0] + 180) % 360 - 180 == pytest.approx(0)


def test_body_angles_include_tilt_and_wrap():
    camera = [0, 2, 5]
    ray = body_direction(camera, [0] * 3, [0, 0, 0, 12, 31, 9])
    az, el = angles(ray)
    assert abs((90 - 31) - az) > 1
    assert 0 < el < 90
    assert angles([-1, 0.001, 0])[0] > 179


def test_augmented_pixels_targets_and_unweighted_control(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from dinoexp import view_heading
    from dinoexp.direction_training import (
        training_data,
        elevation_weights,
        fit,
        predict,
        direction_metrics,
    )
    from dinoexp.region_ab_data import sha

    image = Image.new("RGB", (4, 4))
    mask = Image.new("L", (4, 4))
    image.putpixel((0, 1), (254, 23, 12))
    mask.putpixel((0, 1), 255)
    image.save(tmp_path / "rgb.png")
    mask.save(tmp_path / "mask.png")
    base = dict(
        image="rgb.png",
        rgb_sha256=sha(tmp_path / "rgb.png"),
        bbox=[0, 0, 4, 4],
        size=[4, 4],
        scene="v",
        identity="v:A",
        stage="orbit",
        frame="frame",
        mask=dict(path="mask.png", sha256=sha(tmp_path / "mask.png")),
    )
    source = [
        dict(base, key=str(i), azimuth=az, body_direction=ray)
        for i, (az, ray) in enumerate(
            [
                (90, [0, 1, 0]),
                (0, [1, 0, 0]),
                (0, [0.6, 0, 0.8]),
                (45, [0.36, 0.48, 0.8]),
                (45, [0, 0.6, 0.8]),
                (0, [0, 0, 1]),
            ]
        )
    ]

    class Fake:
        cfg = dict(image_size=4, layers=[12])

    def grid(runtime, photos, masks, size):
        result = []
        for p, m in zip(photos, masks, strict=True):
            ix = m.getbbox()[0]
            assert p.getpixel((ix, 1))[0] > 200
            result.append(torch.full((16, 4), (ix + 1) * 0.1))
        return torch.stack(result)

    monkeypatch.setattr(view_heading, "_encode_batch", grid)
    monkeypatch.setattr(view_heading, "prepare_reference", lambda p, size: (p, True))
    grids, targets = training_data(Fake(), tmp_path, source, 3)
    assert list(grids[:, 0, 0].numpy()) == pytest.approx([0.1, 0.4] * 6)
    np.testing.assert_allclose(targets[::2], [s["body_direction"] for s in source])
    np.testing.assert_allclose(targets[1::2], targets[::2] * torch.tensor([1, -1, 1]))
    weights = elevation_weights(targets, True)
    assert weights[:-2].sum() == pytest.approx(6)
    assert weights[-2:].sum() == pytest.approx(6)
    assert torch.equal(elevation_weights(targets, False), torch.ones(12))
    # One synthetic optimizer update per run, with identical initial weights and order.
    args = dict(epochs=1, batch=12, lr=0.001, seed=7, device="cpu")
    uniform, log = fit(grids, targets, balanced=False, **args)
    balanced, wlog = fit(grids, targets, balanced=True, **args)
    assert log != wlog
    assert uniform.heading[-1].out_features == balanced.heading[-1].out_features == 3
    predictions = predict(uniform, grids[::2], source, batch=2)
    groups = direction_metrics(predictions)
    assert [(g["band"], g["n"]) for g in groups] == [("low", 5), ("high", 1)]
    assert all(0 <= r["sphere_error"] <= 180 for r in predictions)
    assert sum(p.numel() for p in view_heading.ViewHeading(output_dim=3).parameters()) == 57635


def toy_replay():
    from dinoexp.osnet_slot_memory import FEATURE_DIM

    features, samples = {}, {}

    def add(key, ray, channel, car):
        v = np.zeros(FEATURE_DIM, dtype=np.float32)
        v[channel] = 1
        samples[key] = dict(
            body_direction=ray,
            azimuth=angles(ray)[0],
            quality=1.0,
            identity="scene:" + car,
            rgb_sha256=key.split("/")[0],
        )
        features[key] = v

    writes = {}
    for f, ray, channels in (("front", [1, 0, 0], (0, 1)), ("rear", [-1, 0, 0], (1, 0))):
        writes[f] = {}
        for car, channel in zip("AB", channels, strict=True):
            key = f + "/scene:" + car
            add(key, ray, channel, car)
            writes[f][car] = key
    for i, car in enumerate("AB"):
        add("probe/scene:" + car, [1, 0, 0], i, car)
    ids = ["probe/scene:A", "probe/scene:B"]
    plan = dict(
        labels=list("AB"),
        samples=samples,
        natural=["front"] * 6 + ["rear"] * 19,
        tail=["rear"] * 8,
        writes=writes,
        config=dict(view_merge_degrees=22.5, budgets=[4, 8]),
    )
    return plan, features, dict(cohort="low70", held=None, queries=ids)


def test_factorial_writes_reads_and_question_attribution():
    from dinoexp.direction_replay import (
        replay_fold,
        unified_control,
        evaluate_head,
        summaries,
        WRITERS,
    )

    plan, features, fold = toy_replay()
    rays = {k: list(-np.array(s["body_direction"])) for k, s in plan["samples"].items()}
    legacy = [
        r
        for w in WRITERS
        for k in (4, 8)
        for r in replay_fold(plan, features, fold, None, w, k, "legacy")
    ]
    rows = evaluate_head(
        plan, features, [fold], rays, legacy + unified_control(plan, features, [fold])
    )
    metrics, paired = summaries(rows, plan["labels"])

    def picks(reader, step=25):
        return {
            r["condition"]: r["correct"]
            for r in metrics
            if (r["memory"], r["reader"], r["step"]) == ("3d_fuse@8", reader, step)
        }

    assert picks("nearest_3d") == {
        "legacy/true": 2,
        "true/true": 2,
        "pred/true": 0,
        "true/pred": 0,
        "pred/pred": 2,
    }
    assert len(set(picks("max_cosine").values())) == 1
    changes = {
        (r["before"], r["after"]): r
        for r in paired
        if (r["memory"], r["reader"], r["step"]) == ("3d_fuse@8", "nearest_3d", 25)
    }
    assert changes["true/true", "pred/true"]["broken"] == fold["queries"]
    assert changes["pred/true", "pred/pred"]["corrected"] == fold["queries"]
    assert changes["true/true", "pred/pred"]["broken"] == []
    corrupt = dict(rays)
    corrupt[fold["queries"][0]] = [0, 0, 0]
    with pytest.raises(ValueError, match="unit predictions"):
        evaluate_head(plan, features, [fold], corrupt, legacy)


def test_overlapping_held_rgb_and_entire_held_frame():
    from dinoexp.direction_protocol import replay_folds
    from dinoexp.direction_replay import replay_fold

    plan, features, _ = toy_replay()
    # The held frame reoccurs in the tail; exclude every occurrence and both vehicles.
    hold = dict(cohort="high15", held="rear", queries=["rear/scene:A"])
    rows = list(replay_fold(plan, features, hold, None, "3d_fuse", 4, "true"))
    assert {r["frames_written"] for r in rows} == {6}
    assert all(r["slot_indices"] == [0, 0] for r in rows)
    assert all(r["prediction"] == "B" for r in rows)
    natural = [f"d{i}" for i in range(5)]
    writes = {f: {c: f + "/" + c for c in "ABC"} for f in natural}
    samples = {
        key: dict(body_direction=[0, 0, 1], rgb_sha256=f)
        for f, cars in writes.items()
        for key in cars.values()
    }
    ids = [f"p{i}" for i in range(70)]
    samples.update({k: dict(body_direction=[1, 0, 0], rgb_sha256=k) for k in ids})
    actual = dict(natural=natural, writes=writes, samples=samples, query_ids=ids)
    assert [len(f["queries"]) for f in replay_folds(actual)] == [70, 3, 3, 3, 3, 3]
    samples["d1/A"]["rgb_sha256"] = "d0"
    with pytest.raises(ValueError, match="leaks"):
        replay_folds(actual)


def test_two_head_server_entry_with_fake_encoder(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from dinoexp import direction_training, memory_retention_eval, view_heading
    from dinoexp.direction_replay import replay_fold, unified_control, WRITERS
    from dinoexp.region_ab_data import read_json, sha
    from run_experiment8_predicted_direction import train_and_replay

    plan, features, low = toy_replay()
    high = dict(cohort="high15", held="rear", queries=["rear/scene:A", "rear/scene:B"])
    folds = [low, high]
    controls = [
        r
        for w in WRITERS
        for k in (4, 8)
        for f in folds
        for r in replay_fold(plan, features, f, None, w, k, "legacy")
    ]
    controls += unified_control(plan, features, folds)
    corpus = {
        k: dict(s, key=k, frame=k.split("/")[0], stage="orbit", scene="scene_07")
        for k, s in plan["samples"].items()
    }
    corpus["train"] = dict(scene="scene_03")
    runtime = SimpleNamespace(device="cpu", cfg=dict(layers=[12]))
    source = dict(teacher_sha256="a8eb9e1e41ce380a12a26f76d602a7dc9fd9b33ad35f026cd00f5ccef559ed35")
    backbone = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
    monkeypatch.setattr(
        memory_retention_eval, "frozen_runtime", lambda args: (runtime, source, backbone)
    )

    def encode_train(runtime, root, items, batch):
        assert [s["scene"] for s in items] == ["scene_03"]
        return torch.ones(4, 16, 2), torch.tensor([[1.0, 0.0, 0.0]] * 3 + [[0.0, 0.0, 1.0]])

    monkeypatch.setattr(direction_training, "training_data", encode_train)
    monkeypatch.setattr(
        view_heading,
        "encode_grids",
        lambda runtime, root, items, batch: (
            torch.ones(len(items), 16, 2),
            [s["azimuth"] for s in items],
        ),
    )
    monkeypatch.setattr(
        direction_training,
        "latency",
        lambda *args: dict(
            device="fake", head_only=dict(median_ms=1), dino_grid_head=dict(median_ms=2)
        ),
    )
    (tmp_path / "plan.json").write_text("{}")
    args = SimpleNamespace(
        data=tmp_path, source_run=tmp_path, encode_batch=2, epochs=1, batch_size=4, lr=0.001, seed=7
    )
    info = dict(epochs=1, legacy_audit=dict(rows=0, max_abs_score_delta=0))
    train_and_replay(args, tmp_path, info, corpus, plan, features, folds, controls)
    for head in ("uniform", "balanced"):
        d = tmp_path / head
        cp = torch.load(d / "last.pt", map_location="cpu", weights_only=True)
        restored = view_heading.ViewHeading(**cp["model_config"])
        restored.load_state_dict(cp["model_state"])
        assert info["heads"][head]["artifacts_sha256"]["questions.jsonl"] == sha(
            d / "questions.jsonl"
        )
        rows = read_json(d / "scores.json")
        assert len(rows) == 2 * 4 * 2 * 3 * 5
        assert {r["condition"] for r in rows} == {
            "legacy/true",
            "true/true",
            "true/pred",
            "pred/true",
            "pred/pred",
        }
        assert len(read_json(d / "paired.json")) == 2 * 4 * 2 * 3 * 6
    assert "整帧留出高角题" in (tmp_path / "report.md").read_text(encoding="utf8")
