"""Train paired single-crop direction heads and substitute their XYZ rays in frozen scene_07 memories."""

import argparse
import json
import os
from pathlib import Path

from dinoexp.direction_protocol import (
    ARCHIVE,
    TRAIN,
    VAL,
    HIGH_DEG,
    load_corpus,
    read_archive,
    replay_folds,
)
from dinoexp.direction_replay import evaluate_head, legacy_control, summaries, unified_control
from dinoexp.direction_report import report
from dinoexp.region_ab_data import sha, write_json
from run_experiment8_readout_benchmark import output_folder


def train_and_replay(args, folder, info, corpus, stream, features, folds, controls):
    import torch
    from dinoexp.direction_training import direction_metrics, fit, latency, predict, training_data
    from dinoexp.memory_retention_eval import frozen_runtime
    from dinoexp.view_heading import encode_grids

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    runtime, source, backbone = frozen_runtime(args)
    if (
        backbone != "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
        or source["teacher_sha256"]
        != "a8eb9e1e41ce380a12a26f76d602a7dc9fd9b33ad35f026cd00f5ccef559ed35"
    ):
        raise ValueError("frozen DINOv2 source differs from the direction baseline")
    runtime.view_batch = args.encode_batch
    info.update(
        backbone_sha256=backbone,
        teacher_sha256=source["teacher_sha256"],
        feature_config=runtime.cfg,
        source_plan_sha256=sha(args.source_run / "plan.json"),
        torch_version=str(torch.__version__),
        heads={},
    )
    train = [s for s in corpus.values() if s["scene"] in TRAIN]
    val = [s for s in corpus.values() if s["scene"] in VAL]
    grids, targets = training_data(runtime, args.data, train, args.encode_batch)
    validation, original_angles = encode_grids(runtime, args.data, val, args.encode_batch)
    if original_angles != [s["azimuth"] for s in val]:
        raise ValueError("validation encoding order differs")
    print(
        f"Encoded {len(grids)} train inputs (including mirrors) and {len(validation)} validation crops.",
        flush=True,
    )
    info["status"] = "training"
    write_json(folder / "run.json", info)
    results = {}
    for head in ("uniform", "balanced"):
        model, history = fit(
            grids,
            targets,
            balanced=head == "balanced",
            epochs=args.epochs,
            batch=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=runtime.device,
        )
        d = folder / head
        d.mkdir()
        torch.save(
            dict(
                kind="experiment8_body_direction_xyz_v1",
                model_config=dict(input_dim=model.input_dim, output_dim=3),
                feature_config=runtime.cfg,
                axes=["front", "right", "up"],
                feature_layer=12,
                foreground_grid=[4, 4],
                backbone_sha256=backbone,
                teacher_sha256=source["teacher_sha256"],
                loss_weighting=head,
                epoch=args.epochs,
                model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            ),
            d / "last.pt",
        )
        write_json(d / "train.json", history)
        records = predict(model, validation, val, args.batch_size)
        write_json(d / "predictions.json", records)
        metrics = direction_metrics(records)
        write_json(d / "direction_metrics.json", metrics)
        directions = {
            r["key"]: r["predicted_direction"] for r in records if r["scene"] == "scene_07"
        }
        rows = evaluate_head(stream, features, folds, directions, controls)
        with (d / "questions.jsonl").open("w", encoding="utf8") as out:
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        scores, paired = summaries(rows, stream["labels"])
        write_json(d / "scores.json", scores)
        write_json(d / "paired.json", paired)
        info["heads"][head] = dict(
            parameters=sum(p.numel() for p in model.parameters()),
            parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
            checkpoint_file_bytes=(d / "last.pt").stat().st_size,
            artifacts_sha256={p.name: sha(p) for p in sorted(d.iterdir())},
            latency=latency(runtime, model, args.data, val[0], validation[0]),
        )
        results[head] = metrics, scores, paired
        write_json(folder / "run.json", info)
        print(f"{head}: checkpoint, direction errors and paired memory replay saved.", flush=True)
    (folder / "report.md").write_text(report(info, results), encoding="utf8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument(
        "--archive", type=Path, default=Path("out/experiment8_osnet_stream_iy9y5hpn")
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="audit images, splits, folds and archived raw scores offline",
    )
    parser.add_argument(
        "--output", type=Path, help="fresh directory (auto-generated by default for a full run)"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--source-run", type=Path, default=Path("out/region_sequence_mask_20261112_152736")
    )
    parser.add_argument(
        "--teacher", type=Path, default=Path("out/teacher_grid_fit_e20_retry/last.pt")
    )
    parser.add_argument("--model-repo")
    parser.add_argument("--backbone")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encode-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.encode_batch) < 1 or not 0 < args.lr < float("inf"):
        parser.error("epochs, batches and learning rate must be positive and finite")
    stream, features = read_archive(args.archive)
    corpus, coverage = load_corpus(args.data, stream)
    folds = replay_folds(stream)
    legacy, audit = legacy_control(stream, features, folds, args.archive / "questions.jsonl")
    controls = legacy + unified_control(stream, features, folds)
    gt_scores, gt_pairs = summaries(controls, stream["labels"])
    for scene, stats in coverage.items():
        print(
            f"{scene} ({stats['split']}): {stats['clean']} clean, {stats['high']} high from {stats['high_source_frames']} high frames."
        )
    print(
        f"low70 and high15 (5 whole-frame folds); archived rows {audit['rows']}, max score delta {audit['max_abs_score_delta']:.3g}.",
        flush=True,
    )
    if args.plan_only and args.output is None:
        return
    folder = output_folder(args.output, "experiment8_predicted_direction_")
    print(f"Output: {folder}", flush=True)
    train_n = sum(coverage[s]["clean"] for s in TRAIN)
    train_high = sum(coverage[s]["high"] for s in TRAIN)
    write_json(
        folder / "protocol.json",
        dict(
            coverage=coverage,
            crops=corpus,
            folds=folds,
            labels=stream["labels"],
            steps=[7, 25, 33],
            natural=stream["natural"],
            tail=stream["tail"],
            train=TRAIN,
            val=VAL,
            high_threshold_deg=HIGH_DEG,
            axes=["front", "right", "up"],
            augmentation="reflect RGB and mask horizontally; target (x,-y,z)",
            weights=dict(
                uniform=[1, 1],
                balanced_low_high=[
                    train_n / (2 * (train_n - train_high)),
                    train_n / (2 * train_high),
                ],
            ),
        ),
    )
    write_json(folder / "truth_controls.json", dict(metrics=gt_scores, paired=gt_pairs))
    repo = Path(__file__).resolve().parent
    sources = [
        Path(__file__).name,
        *(
            "dinoexp/" + x + ".py"
            for x in (
                "direction_protocol",
                "direction_training",
                "direction_replay",
                "direction_report",
                "view_heading",
                "view_direction_readout",
                "osnet_slot_memory",
                "routing_foreground",
                "dense_views",
                "region_ab_prepare",
            )
        ),
    ]
    info = dict(
        status="audited",
        archive_sha256=ARCHIVE,
        legacy_audit=audit,
        dataset_sha256=stream["dataset_sha256"],
        protocol_sha256=sha(folder / "protocol.json"),
        truth_controls_sha256=sha(folder / "truth_controls.json"),
        implementation_sha256={k: sha(repo / k) for k in sources},
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        encode_batch=args.encode_batch,
        plan_only=args.plan_only,
    )
    write_json(folder / "run.json", info)
    if args.plan_only:
        return
    try:
        train_and_replay(args, folder, info, corpus, stream, features, folds, controls)
    except Exception as exc:
        write_json(folder / "run.json", dict(info, status="failed", error=str(exc)))
        raise
    write_json(
        folder / "run.json", dict(info, status="complete", report_sha256=sha(folder / "report.md"))
    )
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
