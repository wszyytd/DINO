"""Photo alignment, closed/Null decisions and scorer integration without pretrained inference."""

from copy import deepcopy
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch

from dinoexp.readout_benchmark import evaluate, nearest_gallery, seal_group, verify_assets
from dinoexp.readout_scorers import osnet_input, osnet_crops, score_group
from dinoexp.region_ab_data import sha
from run_experiment8_readout_benchmark import report

import run_experiment8_readout_benchmark as cli
from dinoexp.region_ab_data import read_json


def photos(root):
    samples, qs = {}, []
    labels = list("ABCD")
    for role in ("write", "query"):
        for i, car in enumerate(labels):
            k = role + car
            mask = np.zeros((32, 40), np.uint8)
            mask[7:25, 8:28] = 255
            mask[7:12, 8:12] = 0
            rgb = np.full((32, 40, 3), [123, 32, 87], np.uint8)
            rgb[mask > 0] = [19 + 40 * i, int(role == "query"), 188 - i]
            im, ma = root / (k + ".png"), root / (k + "_mask.png")
            Image.fromarray(rgb).save(im)
            Image.fromarray(mask).save(ma)
            samples[k] = dict(
                identity="scene:" + car,
                image=im.name,
                rgb_sha256=sha(im),
                mask=dict(path=ma.name, sha256=sha(ma)),
                size=[40, 32],
                bbox=[7, 6, 29, 26],
                tight=[8, 7, 28, 25],
                azimuth=0,
            )
    for car in labels:
        qs.append(
            dict(
                scene="scene",
                query="query" + car,
                truth=car,
                gallery=[dict(sample="write" + c, gap=0) for c in labels],
            )
        )
    return seal_group(qs, samples, dict.fromkeys(labels, 1))


def test_nearest_wrap_tie_and_repeated_selection():
    s = {k: dict(azimuth=a) for k, a in [("first", -179), ("second", 177), ("other", 25)]}
    assert nearest_gallery(dict(azimuth=179), s, [["first", "second"], ["other"]]) == [
        dict(sample="first", gap=2),
        dict(sample="other", gap=154),
    ]


def test_openvino_photometry_and_geometry(tmp_path):
    group = photos(tmp_path)
    verify_assets(tmp_path, group)
    s = group["samples"]["queryB"]
    im = dict(osnet_crops(tmp_path, s))
    assert im["tight"].size == im["foreground"].size == (20, 18)
    assert im["loose"].width > 20
    assert im["tight"].getpixel((0, 0)) == (123, 32, 87)
    assert im["foreground"].getpixel((0, 0)) == (0, 0, 0)
    assert im["tight"].getpixel((10, 10)) == im["foreground"].getpixel((10, 10))
    batch = osnet_input(Image.new("RGB", (16, 32), (255, 17, 1)))
    assert batch.shape == (1, 3, 208, 208) and batch.dtype == np.float32
    np.testing.assert_array_equal(batch[0, :, 0, 0], [255, 17, 1])
    (tmp_path / s["image"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="RGB changed"):
        verify_assets(tmp_path, group)


def test_duplicate_rgb_rejected(tmp_path):
    g = photos(tmp_path)
    g["samples"]["writeC"]["rgb_sha256"] = g["samples"]["queryA"]["rgb_sha256"]
    with pytest.raises(ValueError, match="share an RGB"):
        seal_group(g["questions"], g["samples"], dict.fromkeys("ABCD", 1))


class Runtime:
    cfg = dict(image_size=28, layers=[12])

    @staticmethod
    def tensor(x):
        return torch.as_tensor(x)

    def raw(self, pics):
        return np.ones((len(pics), 1, 4, 4), np.float32)

    def reference(self, crop, digest):
        return torch.ones(1, 1, 4, 4), None, np.ones((1, 1), np.float32), np.ones(1, bool)


class Reader:
    def initial_state(self, batch, cars, device, dtype):
        return dict(
            slots=torch.zeros(batch, cars, 1, 1, device=device, dtype=dtype),
            seen=torch.zeros(batch, cars, dtype=torch.bool, device=device),
        )

    def update(self, ops, mask):
        return dict(slots=ops)

    def score(self, refs, valid, state):
        return torch.cat([state["slots"][:, :, 0, 0], torch.full((len(refs), 1), 2.0)], dim=1)


def test_all_scorers_share_gallery_and_only_native_readers_have_null(tmp_path):
    g = photos(tmp_path)
    features = (np.ones((1, 1), np.float32), np.array([True]))
    with patch("dinoexp.evidence_query_prepare.encode_crop", return_value=features):
        rows = score_group(
            g,
            tmp_path,
            Runtime(),
            dict(experiment7=Reader(), epoch100=Reader()),
            lambda crop: np.ones(512, np.float32) / np.sqrt(512),
        )
    assert len(rows) == 4 and len(rows[0]["scores"]) == 7
    assert [r["gallery"] for r in rows] == [q["gallery"] for q in g["questions"]]
    summary = evaluate(g, rows)
    assert summary["closed"]["epoch100"]["correct"] == 1
    assert summary["with_null"]["epoch100"]["correct"] == 0
    assert list(summary["with_null"]) == ["experiment7", "epoch100"]
    assert summary["with_null"]["experiment7"]["confusion"]["A"]["Null"] == 1
    # The street path uses exactly the archived logits and never calls a native model.
    for q in g["questions"]:
        q["archived_readers"] = {"experiment7": [1, 0, 0, 0, 0], "epoch100": [0, 0, 2, 0, 0]}
    archive = score_group(
        g, tmp_path, Runtime(), {}, lambda crop: np.ones(512, np.float32) / np.sqrt(512)
    )
    assert archive[0]["scores"]["epoch100"] == [0, 0, 2, 0, 0]


def test_macro_and_flips_use_both_paired_readers():
    qs = [dict(query=f"q{i}", truth=c) for i, c in enumerate("AAB")]
    rows = [
        dict(
            query=q["query"],
            scores=dict(experiment7=[2, 1, 0], epoch100=[0, 1, 2], osnet_tight=[0, 1]),
        )
        for q in qs
    ]
    rows[0]["scores"]["osnet_tight"] = [1, 0]
    summary = evaluate(dict(labels=["A", "B"], questions=qs), rows)
    m = summary["closed"]["osnet_tight"]
    assert m["macro_recall"] == 0.75 and m["by_car"]["A"]["correct"] == 1
    assert m["vs_reader"]["experiment7"] == {"corrected": ["q2"], "broken": ["q1"]}
    assert m["vs_reader"]["epoch100"] == {"corrected": ["q0"], "broken": []}
    assert rows[2]["predictions"]["with_null"]["epoch100"] == "Null"
    assert "75.00%" in report({"street17": summary})
    invalid = deepcopy(rows)
    invalid[0]["scores"]["osnet_tight"] = [float("nan"), 2]
    with pytest.raises(ValueError, match="invalid"):
        evaluate(dict(labels=["A", "B"], questions=qs), invalid)


def test_street_audit_and_independent_scoring(tmp_path, monkeypatch):
    g = photos(tmp_path)
    for q in g["questions"]:
        q["archived_readers"] = {r: [1, 0, 0, 0, -1] for r in ("experiment7", "epoch100")}
    (tmp_path / "dataset_manifest.json").write_text("{}")
    (tmp_path / "pairs.json").write_text("[]")
    monkeypatch.setattr(
        cli,
        "make_plan",
        lambda args: ({"street17": g}, {"street17": tmp_path}, {"checkpoints": {}}),
    )
    monkeypatch.setattr(
        cli,
        "frozen_scorers",
        lambda *args: (Runtime(), lambda crop: np.ones(512) / np.sqrt(512), {}),
    )
    monkeypatch.setattr(
        "run_experiment8_pose_readout.load_identities",
        lambda *args: pytest.fail("street uses archived Reader logits"),
    )
    args = ["--cohort", "street17", "--pairs", str(tmp_path)]
    cli.main([*args, "--audit-street-assets", "--output", str(tmp_path / "ready")])
    out = tmp_path / "scored"
    cli.main([*args, "--output", str(out)])
    assert len(read_json(out / "summary.json")["street17"]["closed"]) == 7
    assert read_json(out / "run.json")["status"] == "complete"
    (tmp_path / g["samples"]["writeA"]["image"]).unlink()
    (tmp_path / g["samples"]["queryC"]["mask"]["path"]).write_bytes(b"bad")
    out = tmp_path / "incomplete"
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--audit-street-assets", "--output", str(out)])
    assert exc.value.code == 2
    audit = read_json(out / "asset_audit.json")
    assert len(audit["incomplete"]) == 4
    assert len(audit["incomplete"]["queryC"]) == 2
    assert set(read_json(out / "summary.json")["street17"]["closed"]) == {"experiment7", "epoch100"}


def test_entrypoint_records_results_without_overwriting(tmp_path, monkeypatch):
    g = photos(tmp_path)
    (tmp_path / "dataset_manifest.json").write_text("{}")
    record = tmp_path / "native_reader_run.json"
    record.write_text(
        '{"checkpoints":{}, "teacher_sha256":"teacher", "backbone_sha256":"backbone"}'
    )
    monkeypatch.setattr("dinoexp.readout_benchmark.READER_RUN", record)
    monkeypatch.setattr("dinoexp.readout_benchmark.READER_RUN_SHA", sha(record))
    monkeypatch.setattr("dinoexp.readout_benchmark.orbit_group", lambda root: g)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(cli, "prepare_model", lambda *args: None)
    monkeypatch.setattr(cli, "load_osnet", lambda path: lambda crop: np.ones(512) / np.sqrt(512))
    runtime = Runtime()
    runtime.device = torch.device("cpu")
    monkeypatch.setattr(
        "dinoexp.memory_retention_eval.frozen_runtime",
        lambda args: (runtime, {"teacher_sha256": "teacher"}, "backbone"),
    )
    monkeypatch.setattr(
        "run_experiment8_pose_readout.load_identities",
        lambda *args: dict(experiment7=Reader(), epoch100=Reader()),
    )
    monkeypatch.setattr(
        "dinoexp.evidence_query_prepare.encode_crop",
        lambda *args: (np.ones((1, 1), np.float32), np.array([True])),
    )
    out = tmp_path / "out"
    args = [
        "--cohort",
        "scene07",
        "--multicar-data",
        str(tmp_path),
        "--output",
        str(out),
        "--street-data",
        str(tmp_path / "missing"),
        "--pairs",
        str(tmp_path / "missing"),
    ]
    cli.main(args)
    run = read_json(out / "run.json")
    assert run["status"] == "complete" and run["cohorts"] == ["scene07"]
    assert "pairs_sha256" not in run and "native_street_source" not in run
    assert set(read_json(out / "summary.json")) == {"scene07"}
    assert len(read_json(out / "scene07_questions.json")) == 4
    assert len(read_json(out / "summary.json")["scene07"]["closed"]) == 7
    assert "Charger C" in (out / "report.md").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        cli.main(args)
