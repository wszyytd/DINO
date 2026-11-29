"""Run six pose controls and a frozen-feature front/rear diagnostic for experiment 8."""

import argparse
import os
from pathlib import Path
from tempfile import mkdtemp

from dinoexp.memory_replay import audit_plan
from dinoexp.region_ab_data import sha, write_json
from run_experiment8_followup import load_writer
from run_experiment8_four_views import experiment_source
from run_experiment8_long import SEED


def run_pose(output, runtime, root, model, train, val, streams, near):
    from dinoexp.pose_prototype_diagnostics import MODES, replay_pose, report_pose
    from dinoexp.prototype_memory import calibrate, encode_stream, summarize

    output.mkdir()
    fit = calibrate(runtime, root, train, near)
    write_json(output/"calibration.json", fit)
    questions, events = [], []
    for route in val:
        rid = route["id"]
        writes, probes = streams[rid]
        encoded = encode_stream(runtime, root, model, route, writes, probes)
        rows, changes = replay_pose(model, route, probes, encoded, fit["threshold"], near)
        questions.extend(rows)
        events.extend(changes)
        print(f"Pose {rid}: {len(changes)} writes, {len(rows)} paired query rows", flush=True)
    summary = summarize(questions, events, methods=tuple(MODES))
    write_json(output/"questions.json", questions)
    write_json(output/"writes.json", events)
    write_json(output/"summary.json", summary)
    (output/"report.md").write_text(report_pose(summary, questions, near), encoding="utf-8")


def run_opposites(output, runtime, root, train, val, streams, near):
    from dinoexp.opposite_view_diagnostics import LAYERS, fit_gates, report_opposites, score_route, summarize_gates

    if not set(LAYERS).issubset(runtime.cfg["layers"]):
        raise ValueError(f"configured frozen DINOv2 layers must contain {LAYERS}")
    output.mkdir()
    calibration = []
    for route in train:
        if route["split"] != "train" or route["group"] != "spawn-42":
            raise ValueError("front/rear gate calibration requires training location 42")
        writes = {uid: {s["camera_index"]: k for k, s in route["samples"].items()
                        if s["identity"] == uid and s["role"] == "write"} for uid in route["identities"]}
        pairs, _ = score_route(runtime, root, route, writes, [], near)
        calibration.extend(pairs)
    thresholds = fit_gates(calibration)
    train_summary = summarize_gates(calibration, thresholds)
    write_json(output/"calibration.json", dict(thresholds=thresholds, metrics=train_summary, pairs=calibration))
    held_out, reads = [], []
    for route in val:
        rid = route["id"]
        pairs, routed = score_route(runtime, root, route, *streams[rid], near)
        held_out.extend(pairs)
        reads.extend(routed)
        print(f"Opposites {rid}: {len(pairs)} pairs, {len(routed)} query/candidate rankings", flush=True)
    val_summary = summarize_gates(held_out, thresholds)
    write_json(output/"held_out_pairs.json", dict(metrics=val_summary, pairs=held_out))
    write_json(output/"query_rankings.json", reads)
    (output/"report.md").write_text(report_opposites(thresholds, train_summary, val_summary, reads), encoding="utf-8")


def run(args):
    import torch
    from dinoexp.memory_retention_eval import frozen_runtime
    from dinoexp.prototype_memory import CAPACITY, SEQUENCES, select_stream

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
    if args.output is None:
        Path("out").mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="experiment8_prototype_diagnostics_", dir="out"))
    else:
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}", flush=True)
    info = dict(status="running", source_epoch=100, seed=SEED, capacity=CAPACITY, source_run=str(args.checkpoints),
                checkpoint_sha256=sha(checkpoint/"last.pt"), baseline=str(baseline), plan_sha256=config["plan_sha256"],
                dataset_sha256=config["dataset_sha256"], teacher_sha256=config["teacher_sha256"], backbone_sha256=backbone,
                layers=runtime.cfg["layers"], sequences=SEQUENCES, streams=streams, stages={})
    write_json(output/"run.json", info)
    root = baseline/"data"
    if args.stage in ("pose", "all"):
        model = load_writer(checkpoint, config, SEED, runtime.device, epoch=100)
        run_pose(output/"pose", runtime, root, model, train, val, streams, near)
        del model
        info["stages"]["pose"] = "complete"
        write_json(output/"run.json", info)
    if args.stage in ("opposites", "all"):
        run_opposites(output/"opposites", runtime, root, train, val, streams, near)
        info["stages"]["opposites"] = "complete"
    info["status"] = "complete"
    write_json(output/"run.json", info)
    links = {"pose": "位姿体检六组结果", "opposites": "前后反面判重与 B/11 查询"}
    lines = ["# 实验八 · 固定容量诊断", "", *(f"- [{links[s]}]({s}/report.md)" for s in info["stages"]), ""]
    (output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {output/'report.md'}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pose", "opposites", "all"), default="all")
    parser.add_argument("--checkpoints", type=Path, default=Path("out/experiment8_long_6e8fu81r"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--source-run", type=Path, default=Path("out/region_sequence_mask_20261112_152736"))
    parser.add_argument("--teacher", type=Path, default=Path("out/teacher_grid_fit_e20_retry/last.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-repo")
    parser.add_argument("--backbone")
    run(parser.parse_args())
