"""Synthetic embeddings, fixed galleries and endpoint comparisons; no CARLA or pretrained model."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dinoexp.osnet_slot_memory import BOUNDED, FEATURE_DIM, SLOT, CarMemory, unit_rows
from dinoexp.osnet_stream_eval import READS, check_reference, phase_tables
from dinoexp.osnet_stream_plan import feature_bank
from dinoexp.region_ab_data import read_json
import run_experiment8_osnet_stream as cli


CFG = read_json(Path(__file__).resolve().parents[1] / "configs/scene07_osnet_memory_v1.json")


def eye(i):
    x = np.zeros(FEATURE_DIM, np.float32)
    x[i] = 1
    return x


def ray(az, el=0):
    a, e = np.deg2rad([az, el])
    return np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])


def test_fifo_ema_and_max_vs_geometric_read():
    fifo = CarMemory("fifo", 2, CFG)
    for i, a in enumerate([0, 90, 180]):
        fifo.write(eye(i), ray(a), a, 1)
    assert np.array_equal(fifo.slots["feature"], [eye(1), eye(2)])
    scores = fifo.scores(eye(1)[None], ray(180)[None])
    assert scores["max_cosine"][0] == 1 and scores["nearest_3d"][0] == 0
    ema = CarMemory("ema", 1, CFG)
    ema.write(eye(0), ray(0), 0, 1)
    ema.write(eye(1), ray(180), 180, 1)
    np.testing.assert_allclose(ema.slots[0]["feature"], unit_rows(0.9 * eye(0) + 0.1 * eye(1)))
    assert ema.used == 1 and ema.storage()["appearance_bytes"] == 2048


def test_same_azimuth_distinct_elevation_and_quality_weighted_fusion():
    for dim in ("2d", "3d"):
        best, fuse = [CarMemory(f"{dim}_{mode}", 4, CFG) for mode in ("best", "fuse")]
        for m in (best, fuse):
            for i, a, e, q in [(0, 179, 75, 2), (1, -179, 25, 4), (2, -178, 25, 1)]:
                m.write(eye(i), ray(a, e), a, q)
        expected = 1 if dim == "2d" else 2
        assert best.used == fuse.used == expected
        np.testing.assert_allclose(best.slots["ray"], fuse.slots["ray"])
        np.testing.assert_allclose(best.slots["bearing"], fuse.slots["bearing"])
        np.testing.assert_equal(best.slots[-1]["feature"], eye(1))
        f = 4 * eye(1) + eye(2) + (2 * eye(0) if dim == "2d" else 0)
        np.testing.assert_allclose(fuse.slots[-1]["feature"], f)


def test_closest_pair_can_be_two_old_slots_and_appearance_ignores_pose():
    mem = CarMemory("3d_best", 2, CFG)
    for i, a in enumerate([0, 40, 140]):
        mem.write(eye(i), ray(a), a, i + 1)
    assert mem.used == 2 and list(mem.slots["count"]) == [2, 1]
    np.testing.assert_equal(mem.slots["feature"], [eye(1), eye(2)])
    x, y = [CarMemory("appearance_cluster", 2, CFG) for _ in range(2)]
    feats = [eye(0), unit_rows(0.7 * eye(0) + 0.7 * eye(1)), eye(2), eye(2)]
    for i, f in enumerate(feats):
        for m, a in ((x, 0), (y, i * 93)):
            m.write(f, ray(a), a, 1 + i)
    assert x.used == y.used == 2 and sum(x.slots["count"]) == 4
    np.testing.assert_equal(x.slots["feature"], y.slots["feature"])
    assert list(x.slots["count"]) == [2, 2]


@pytest.mark.parametrize("writer", BOUNDED)
def test_bounded_state_and_byte_accounting(writer):
    mem = CarMemory(writer, 4, CFG)
    for i in range(25):
        mem.write(eye(i % 7), ray(19 * i, i % 60), 19 * i, 1)
        usage = mem.storage()
        assert 1 <= usage["used"] <= 4
        assert usage["appearance_bytes"] + usage["metadata_bytes"] == mem.used * SLOT.itemsize + 4
        assert usage["allocated_bytes"] == 4 * SLOT.itemsize + 4


@pytest.mark.parametrize("dim", ["2d", "3d"])
def test_best_and_fused_route_the_same_after_eviction_and_repeated_writes(dim):
    best, fused = [CarMemory(f"{dim}_{mode}", 4, CFG) for mode in ("best", "fuse")]
    for i in list(range(25)) + [22, 23, 24] * 3:
        az = i * 20
        for bank in (best, fused):
            bank.write(eye(i % 9), ray(az, 80 if i < 7 else 25), az, 1 + i % 5)
        for field in ("ray", "bearing", "count", "quality"):
            np.testing.assert_equal(best.slots[field], fused.slots[field])
    assert not np.array_equal(best.slots["feature"], fused.slots["feature"])


def test_paired_retention_distinguishes_common_initial_correct():
    ids = list("ABCDE")
    # A and B initially right in both, C only in the left method.
    left = [{"correct_ids": list(s)} for s in ["ABC"] * 7 + ["BC"] * 18 + ["CE"] * 8]
    right = [{"correct_ids": list(s)} for s in ["ABD"] * 7 + ["ADE"] * 18 + ["AB"] * 8]
    results = {
        f"{d}_{s}@4": dict.fromkeys(READS, left if d == "2d" else right)
        for d in ("2d", "3d")
        for s in ("best", "fuse")
    }
    intervals, comparisons = phase_tables(results, dict(query_ids=ids, config=dict(budgets=[4])))
    assert intervals["2d_best@4"]["max_cosine"]["7->25"] == dict(corrected=[], broken=["A"])
    c = comparisons[0]
    assert c["endpoint"] == dict(corrected=list("ADE"), broken=list("BC"))
    assert c["initially_both_correct"] == 2
    assert c["first_only_retained"] == ["B"] and c["second_only_retained"] == ["A"]
    assert c["net_retained"] == 0 and c["net_correct"] == 1
    assert intervals["3d_best@4"]["max_cosine"]["25->33"] == dict(
        corrected=["B"], broken=["D", "E"]
    )
    assert comparisons[1]["initially_both_correct"] == 0 and comparisons[1]["net_retained"] == 0


def fixture_plan():
    labels = list("ABCD")
    frames = [f"descent_{i:03}" for i in range(7)] + [f"orbit_{i:03}" for i in range(18)]
    samples, writes = {}, {}

    def sample(k, i, a):
        samples[k] = dict(
            image=k,
            rgb_sha256=k,
            mask=dict(path=k, sha256=k),
            tight=[0, 0, 3, 3],
            identity=labels[i],
            body_direction=ray(a).tolist(),
            azimuth=a,
            quality=1,
        )

    for step, f in enumerate(frames):
        writes[f] = {}
        for i, c in enumerate(labels):
            if c == "C" and f == "orbit_005":
                continue
            k = f + "/" + c
            sample(k, i, step * 15)
            writes[f][c] = k
    truth, queries = [], []
    for f in range(18):
        for i, c in enumerate(labels):
            if c == "C" and f >= 16:
                continue
            k = f"probe_{f:03}/{c}"
            sample(k, i, 6 + f * 20)
            truth.append(c)
            queries.append(k)
    plan = dict(
        config=CFG,
        natural=frames,
        tail=CFG["tail_frames"],
        writes=writes,
        samples=samples,
        labels=labels,
        query_ids=queries,
        truth=truth,
    )
    reference = [
        dict(spherical={"scores": {"osnet_foreground": [float(x == t) for x in labels]}})
        for t in truth
    ]
    return plan, reference


def test_mock_server_entrypoint_and_cache_integrity(tmp_path, monkeypatch):
    plan, ref = fixture_plan()
    monkeypatch.setattr(cli, "make_stream_plan", lambda *args: (plan, ref))
    monkeypatch.setattr(cli, "prepare_model", lambda *args: None)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(__version__="synthetic"))
    monkeypatch.setattr(
        "dinoexp.osnet_stream_plan.osnet_crops", lambda root, s, crops: iter([("foreground", s)])
    )
    calls = []

    def fake_embed(s):
        calls.append(s["image"])
        return eye(plan["labels"].index(s["identity"]))

    monkeypatch.setattr(cli, "load_osnet", lambda path: fake_embed)
    folder = tmp_path / "run"
    cli.main(["--output", str(folder)])
    assert read_json(folder / "run.json")["status"] == "complete"
    assert sorted(calls) == sorted(plan["samples"])
    history = read_json(folder / "steps.json")
    assert len(history["fifo@4"]["max_cosine"]) == 33 and len(history) == 14
    assert history["unlimited"]["nearest_3d"][24]["storage"]["C"]["used"] == 24
    assert history["unlimited"]["nearest_3d"][-1]["storage"]["C"]["used"] == 32
    assert len((folder / "questions.jsonl").read_text().splitlines()) == 14 * 2 * 33 * 70
    assert len(read_json(folder / "comparisons.json")) == 2 * 4 * 2 * 2
    assert (folder / "curves.png").stat().st_size > 100
    assert "25->33" in (folder / "report.md").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        cli.main(["--output", str(folder)])
    reuse = tmp_path / "reuse"
    reuse.mkdir()
    cached = feature_bank(plan, None, reuse, cache=folder)
    assert list(cached) == sorted(plan["samples"])
    with (folder / "features.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="cache"):
        feature_bank(plan, None, reuse, cache=folder)
    with pytest.raises(ValueError, match="scores differ"):
        check_reference(np.zeros((70, 4)), ref, plan)
