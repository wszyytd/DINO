"""Compare frozen memories on the three held-out multiscene CARLA roundtrips."""

import argparse
import os
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp

from dinoexp.memory_replay import audit_plan
from dinoexp.memory_retention import angular_gap, build_plan
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_followup import load_writer
from run_experiment8_four_views import experiment_source
from run_experiment8_heading_replay import load_heading
from run_experiment8_long import SEED


SCENES = {"scene_04_00", "scene_05_00", "scene_05_01"}
VARIANT = f"replay_prepost-s{SEED}"
ORIGINAL_PLAN = Path("out/memory_retention_20261117_110524/plan.json")


def experiment7_plan(folder, expected, original):
    copy = folder / "plan.json"
    if copy.is_file() and sha(copy) == expected:
        return read_json(copy)
    if original.is_file() and sha(original) == expected:
        plan = read_json(original)
        if copy.is_file() and read_json(copy) != plan:
            raise ValueError("saved training plan differs from the original")
        return plan
    raise ValueError("cannot verify the recorded training plan hash; provide --experiment7-plan")


def verify_experiment7(folder, original, dataset_hash, capture_cases):
    cfg = read_json(folder / "summary.json")
    if (cfg.get("kind") != "memory_replay_training_v1" or cfg.get("status") != "complete"
            or cfg.get("crop_mode") != "foreground" or cfg.get("dataset_sha256") != dataset_hash
            or VARIANT not in cfg.get("results", {}) or str(SEED) not in cfg.get("source_checkpoints", {})):
        raise ValueError("need the completed seed-7 foreground replay_prepost run on this collection")
    plan = experiment7_plan(folder, cfg["plan_sha256"], original)
    train, val, _, _ = audit_plan(plan, dataset_hash)
    actual = {r["scene"]: (r["split"], r["group"]) for r in plan["routes"]}
    if (len(train) != 8 or len(val) != 3 or {r["scene"] for r in val} != SCENES
            or actual != capture_cases):
        raise ValueError("training plan must have the original eight training layouts and three held-out layouts")
    checkpoint = folder / VARIANT / "last.pt"
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError(f"missing checkpoint {checkpoint}")
    return cfg


def find_experiment7(explicit, original, dataset_hash, capture_cases):
    candidates = ([explicit] if explicit is not None
                  else sorted(Path("out").glob("foreground_memory_*/foreground"), reverse=True))
    errors = []
    for folder in candidates:
        try:
            return folder, verify_experiment7(folder, original, dataset_hash, capture_cases)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            errors.append(f"{folder}: {exc}")
    details = "\n".join(errors) or "No out/foreground_memory_*/foreground directory found."
    raise ValueError(f"No verified experiment 7 checkpoint. Pass --experiment7 <foreground directory>.\n{details}")


def _write_stats(events, write_policies):
    result = {}
    for policy in write_policies:
        admitted = [key for e in events for key in e["admitted"][policy]]
        result[policy] = dict(admitted=len(admitted), methods={})
        for method in events[0]["decisions"][policy]:
            decisions = [d for e in events for d in e["decisions"][policy][method]]
            result[policy]["methods"][method] = dict(
                events=dict(Counter(d["event"] for d in decisions)),
                threshold_comparisons=sum("threshold_disagrees" in d for d in decisions),
                threshold_disagreements=sum(d.get("threshold_disagrees", False) for d in decisions))
    return result


def run(args):
    import torch
    from dinoexp.memory_retention_eval import frozen_runtime
    from dinoexp.multiscene_heading_replay import (METHODS, NEAR, WRITE_POLICIES,
                                                  compare_route, encode_route, heading_summary,
                                                  route_inputs, summarize_scores)
    from dinoexp.multiscene_heading_report import report
    from dinoexp.prototype_memory import CAPACITY

    manifest = args.data / "dataset_manifest.json"
    dataset_hash = sha(manifest)
    capture_cases = {case["scene_id"]: (case["split"], case["group"]) for case in read_json(manifest)["cases"]}
    seven, seven_cfg = find_experiment7(args.experiment7, args.experiment7_plan, dataset_hash, capture_cases)
    baseline, eight_cfg, _ = experiment_source(args.checkpoints, args.baseline)
    plan = build_plan(args.data, "val", False, min_pixels=8192, max_gap=NEAR, novelty_gap=45.)
    routes = plan["routes"]
    if plan["dataset_sha256"] != dataset_hash or len(routes) != len(SCENES) or {r["scene"] for r in routes} != SCENES:
        raise ValueError("expected exactly the three original held-out layouts")
    print(f"Verified experiment 7: {seven}", flush=True)
    for route in routes:
        _, probes = route_inputs(route)
        print(f"{route['scene']}: {len(route['steps'])} steps, {len(probes)} fixed independent queries", flush=True)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    runtime, source, backbone = frozen_runtime(args)
    checkpoints = {"experiment7": (seven / VARIANT, seven_cfg, None),
                   "epoch100": (args.checkpoints / "epoch_100", eight_cfg, 100)}
    models, provenance = {}, {}
    for name, (folder, cfg, epoch) in checkpoints.items():
        if cfg["teacher_sha256"] != source["teacher_sha256"] or cfg["backbone_sha256"] != backbone:
            raise ValueError(f"{name}: frozen teacher/backbone differs from training")
        path = folder / "last.pt"
        digest = sha(path)
        model = load_writer(folder, cfg, SEED, runtime.device, epoch=epoch)
        if sha(path) != digest or (model.config["mode"], model.slots, model.dim) != ("memory", 8, 256):
            raise ValueError(f"{name}: expected an unchanged ordinary 8-slot memory checkpoint")
        models[name] = model.requires_grad_(False)
        provenance[name] = dict(path=str(path), sha256=digest, plan_sha256=cfg["plan_sha256"],
                                epochs=epoch if epoch is not None else cfg["epochs"])
    heading, heading_sha, heading_epoch = load_heading(args.heading, runtime, backbone)
    if args.output is None:
        Path("out").mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="experiment8_multiscene_heading_", dir="out"))
    else:
        output = args.output
        output.mkdir(parents=True, exist_ok=False)

    print(f"Run directory: {output}", flush=True)
    info = dict(status="running", primary="experiment7", seed=SEED, data=str(args.data),
                dataset_sha256=dataset_hash, location64_baseline=str(baseline),
                teacher_sha256=source["teacher_sha256"], backbone_sha256=backbone,
                checkpoints=provenance, heading=dict(path=str(args.heading), sha256=heading_sha, epoch=heading_epoch),
                methods=METHODS, write_policies=WRITE_POLICIES, prototypes_per_car=CAPACITY, near=NEAR)
    write_json(output / "run.json", info)
    write_json(output / "plan.json", plan)
    all_summary, all_angles = {}, []
    for route in routes:
        folder = output / route["scene"]
        folder.mkdir()
        inputs, headings = encode_route(runtime, args.data, heading, route)
        stats = dict(steps=len(route["steps"]), heading=heading_summary(route, headings),
                     n_queries=len(inputs[1]), weights={})
        # Bank membership depends on headings, not on the selected identity checkpoint.
        common_events = None
        for name, model in models.items():
            rows, events = compare_route(model, route, inputs, headings)
            if common_events is None:
                common_events = events
            elif events != common_events:
                raise ValueError(f"{route['scene']}: write decisions differ across identity checkpoints")
            stats["weights"][name] = summarize_scores(rows)
            write_json(folder / f"{name}.json", rows)
        stats["writes"] = _write_stats(common_events, WRITE_POLICIES)
        write_json(folder / "writes.json", common_events)
        all_summary[route["scene"]] = stats
        all_angles.extend(dict(scene=route["scene"], sample=key, identity=route["samples"][key]["identity"],
                               role="query" if key in inputs[1] else "write",
                               boundary=route["samples"][key]["boundary"], predicted_azimuth=value,
                               azimuth=route["samples"][key]["azimuth"],
                               error_deg=angular_gap(value, route["samples"][key]["azimuth"]))
                          for key, value in headings.items())
        print(f"Evaluated {route['scene']}", flush=True)
    write_json(output / "summary.json", all_summary)
    write_json(output / "headings.json", all_angles)
    (output / "report.md").write_text(report(info, all_summary), encoding="utf-8")
    info["status"] = "complete"
    write_json(output / "run.json", info)
    print(f"Report: {output / 'report.md'}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multiscene_roundtrip_20261116_v1"))
    parser.add_argument("--experiment7", type=Path, help="completed experiment 7 foreground output directory")
    parser.add_argument("--experiment7-plan", type=Path, default=ORIGINAL_PLAN)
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
