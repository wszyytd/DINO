"""Replay the held-out fixed-capacity sequences using predicted vehicle headings."""

import argparse
import math
import os
from pathlib import Path
from tempfile import mkdtemp

from dinoexp.memory_replay import audit_plan
from dinoexp.region_ab_data import sha, write_json
from run_experiment8_followup import load_writer
from run_experiment8_four_views import experiment_source
from run_experiment8_long import SEED


def load_heading(path, runtime, backbone):
    import torch
    from dinoexp.view_heading import ViewHeading

    digest = sha(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (sha(path) != digest or checkpoint.get("kind") != "experiment8_view_heading_v1"
            or checkpoint.get("backbone_sha256") != backbone or checkpoint.get("feature_config") != runtime.cfg
            or checkpoint.get("feature_layer") != 12 or checkpoint.get("grid_size") != 4
            or checkpoint.get("model_config") != dict(input_dim=runtime.cfg["input_dim"])):
        raise ValueError("heading checkpoint must match the frozen DINOv2 and foreground grid")
    model = ViewHeading(**checkpoint["model_config"]).to(runtime.device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model, digest, checkpoint["epoch"]


def predict_stream_headings(model, writes, probes, encoded):
    import torch
    from dinoexp.view_heading import predict_angles

    observations, _, _, query_keys = encoded
    grids = {key: observations[uid, cam][2].keys["foreground_grid"]
             for uid, samples in writes.items() for cam, key in samples.items()}
    grids.update((probe["query"], keys["foreground_grid"])
                 for probe, keys in zip(probes, query_keys, strict=True))
    # Match the heading head's FP16 grid storage before its FP32 prediction.
    predicted = predict_angles(model, torch.stack(list(grids.values())).to(torch.float16), batch_size=32)
    if not all(map(math.isfinite, predicted)):
        raise ValueError("non-finite heading predictions")
    return dict(zip(grids, predicted, strict=True))


def run(args):
    import torch
    from dinoexp.heading_replay_report import report_heading
    from dinoexp.memory_retention_eval import frozen_runtime
    from dinoexp.pose_prototype_diagnostics import HEADING_MODES, replay_heading
    from dinoexp.prototype_memory import CAPACITY, SEQUENCES, calibrate, encode_stream, select_stream, summarize
    from dinoexp.view_heading import angle_metrics

    baseline, config, plan = experiment_source(args.checkpoints, args.baseline)
    train, val, _, _ = audit_plan(plan, config["dataset_sha256"])
    near = plan["max_query_angle"]
    streams = {r["id"]: select_stream(r, near) for r in val}
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    runtime, source, backbone = frozen_runtime(args)
    if source["teacher_sha256"] != config["teacher_sha256"] or backbone != config["backbone_sha256"]:
        raise ValueError("feature encoders differ from the checkpoint experiment")
    checkpoint = args.checkpoints / "epoch_100"
    model = load_writer(checkpoint, config, SEED, runtime.device, epoch=100)
    heading, heading_sha, heading_epoch = load_heading(args.heading, runtime, backbone)
    if args.output is None:
        Path("out").mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="experiment8_heading_replay_", dir="out"))
    else:
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}", flush=True)
    info = dict(status="running", heading=str(args.heading), heading_sha256=heading_sha, heading_epoch=heading_epoch,
                baseline=str(baseline), source_run=str(args.checkpoints), source_epoch=100, seed=SEED,
                checkpoint_sha256=sha(checkpoint / "last.pt"), teacher_sha256=config["teacher_sha256"],
                plan_sha256=config["plan_sha256"], dataset_sha256=config["dataset_sha256"], backbone_sha256=backbone,
                sequences=SEQUENCES, streams=streams, methods=tuple(HEADING_MODES), capacity=CAPACITY, near_degrees=near)
    write_json(output / "run.json", info)
    root = baseline / "data"
    fit = calibrate(runtime, root, train, near)
    write_json(output / "calibration.json", fit)
    questions, events, predictions = [], [], []
    for route in val:
        rid = route["id"]
        writes, probes = streams[rid]
        encoded = encode_stream(runtime, root, model, route, writes, probes)
        headings = predict_stream_headings(heading, writes, probes, encoded)
        rows, changes = replay_heading(model, route, probes, encoded, fit["threshold"], near, headings)
        questions.extend(rows)
        events.extend(changes)
        predictions.extend(dict(route=rid, sample=key, predicted_azimuth=value, azimuth=route["samples"][key]["azimuth"])
                           for key, value in headings.items())
        print(f"{rid}: {len(changes)} writes, {len(rows)} paired query rows", flush=True)
    summary = summarize(questions, events, methods=tuple(HEADING_MODES))
    write_json(output / "summary.json", summary)
    write_json(output / "writes.json", events)
    write_json(output / "questions.json", questions)
    write_json(output / "headings.json", predictions)
    (output / "report.md").write_text(report_heading(summary, questions, events, near), encoding="utf-8")
    info.update(status="complete", heading_metrics=angle_metrics(
        [p["azimuth"] for p in predictions], [p["predicted_azimuth"] for p in predictions]))
    write_json(output / "run.json", info)
    print(f"Report: {output / 'report.md'}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heading", type=Path, required=True, help="trained heading head checkpoint")
    parser.add_argument("--checkpoints", type=Path, default=Path("out/experiment8_long_6e8fu81r"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--source-run", type=Path, default=Path("out/region_sequence_mask_20261112_152736"))
    parser.add_argument("--teacher", type=Path, default=Path("out/teacher_grid_fit_e20_retry/last.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-repo")
    parser.add_argument("--backbone")
    run(parser.parse_args())
