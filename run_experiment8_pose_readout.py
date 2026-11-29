"""Replay archived CARLA headings with predicted/true routing and both frozen identity checkpoints."""

import argparse
import os
from pathlib import Path
from tempfile import mkdtemp

from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_multiscene_heading import SCENES, SEED


def load_identities(old, device, backbone):
    from dinoexp.multiscene_pose_readout import WEIGHTS
    from run_experiment8_followup import load_writer

    models = {}
    for name in WEIGHTS:
        record = old["checkpoints"][name]
        path = Path(record["path"])
        config_dir = (path.parent.parent if name == "experiment7"
                      else Path(old["location64_baseline"]) / "foreground")
        config = read_json(config_dir / "summary.json")
        if (sha(path) != record["sha256"] or config["plan_sha256"] != record["plan_sha256"]
                or config["teacher_sha256"] != old["teacher_sha256"] or config["backbone_sha256"] != backbone):
            raise ValueError(f"{name}: checkpoint or training provenance differs from the archived run")
        epoch = record["epochs"] if name == "epoch100" else None
        model = load_writer(path.parent, config, SEED, device, epoch=epoch)
        if (model.config["mode"], model.slots, model.dim) != ("memory", 8, 256):
            raise ValueError(f"{name}: expected ordinary memory with 8 slots of dimension 256")
        models[name] = model.requires_grad_(False)
    return models


def run(args):
    import torch
    from dinoexp.multiscene_heading_replay import NEAR, encode_route
    from dinoexp.multiscene_pose_readout import WEIGHTS, plan_selections, score_route, verify_geometry
    from dinoexp.multiscene_pose_report import report, summarize

    source = args.reference
    old = read_json(source / "run.json")
    plan = read_json(source / "plan.json")
    headings = read_json(source / "headings.json")
    routes = plan["routes"]
    if (old["status"] != "complete" or old["near"] != NEAR or old["prototypes_per_car"] != 4
            or old["dataset_sha256"] != plan["dataset_sha256"] or old["seed"] != SEED
            or set(old["checkpoints"]) != set(WEIGHTS) or plan["split"] != "val"
            or len(routes) != len(SCENES) or {r["scene"] for r in routes} != SCENES):
        raise ValueError("expected the completed three-route, paired heading replay")
    designs = {}
    files = ["run.json", "plan.json", "headings.json"]
    for route in routes:
        scene = route["scene"]
        if route["identities"] != [f"{scene}:A", f"{scene}:B"]:
            raise ValueError("candidate order differs from the archived A/B tasks")
        path = f"{scene}/writes.json"
        designs[scene] = plan_selections(route, [h for h in headings if h["scene"] == scene], read_json(source / path))
        files.append(path)
        files.extend(f"{scene}/{weight}.json" for weight in WEIGHTS)
    geometry = verify_geometry(designs)
    if args.output is None:
        Path("out").mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="experiment8_pose_geometry_" if args.geometry_only else "experiment8_pose_readout_",
                              dir="out"))
    else:
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}", flush=True)
    info = dict(status="running", geometry_only=args.geometry_only, source=str(source),
                archive_sha256={name: sha(source / name) for name in files},
                checkpoints=old["checkpoints"], teacher_sha256=old["teacher_sha256"],
                backbone_sha256=old["backbone_sha256"], dataset_sha256=old["dataset_sha256"],
                heading=old["heading"], near=NEAR, geometry=geometry)
    write_json(output / "run.json", info)
    for scene, (queries, steps) in designs.items():
        folder = output / scene
        folder.mkdir()
        write_json(folder / "routing.json", dict(queries=queries, steps=steps))
    print(f"Final both-near counts: {geometry}", flush=True)
    if args.geometry_only:
        write_json(output / "run.json", dict(info, status="geometry_complete"))
        return output

    from dinoexp.memory_retention_eval import frozen_runtime

    data = args.data or Path(old["data"])
    if sha(data / "dataset_manifest.json") != old["dataset_sha256"]:
        raise ValueError("capture manifest differs from the archived replay")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    runtime, feature_source, backbone = frozen_runtime(args)
    if (feature_source["teacher_sha256"], backbone) != (old["teacher_sha256"], old["backbone_sha256"]):
        raise ValueError("frozen encoder differs from the archived run")
    models = load_identities(old, runtime.device, backbone)
    results = {name: [] for name in WEIGHTS}
    info["control_max_abs_logit_delta"] = {}
    for route in routes:
        scene = route["scene"]
        features, _ = encode_route(runtime, data, None, route)
        deltas = info["control_max_abs_logit_delta"][scene] = {}
        for name, model in models.items():
            archive = read_json(source / scene / f"{name}.json")
            rows, deltas[name] = score_route(model, route, features, designs[scene], archive)
            write_json(output / scene / f"{name}.json", rows)
            # Reports compare endpoints. Keep the full timeline on disk.
            limits = {route["steps"][0]["step"], route["steps"][-1]["step"]}
            results[name].extend(r for r in rows if r["step"] in limits)
        print(f"{scene}: both checkpoints scored; maximum control logit differences {deltas}", flush=True)
    summary = summarize(results)
    write_json(output / "summary.json", summary)
    (output / "report.md").write_text(report(summary), encoding="utf-8")
    write_json(output / "run.json", dict(info, status="complete"))
    print(f"Report: {output / 'report.md'}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("out/experiment8_multiscene_heading_1rretja0"))
    parser.add_argument("--data", type=Path, help="override the archived CARLA data root")
    parser.add_argument("--output", type=Path, help="new directory, must not already exist")
    parser.add_argument("--geometry-only", action="store_true", help="verify saved routes and selections without inference")
    parser.add_argument("--source-run", type=Path, default=Path("out/region_sequence_mask_20261112_152736"))
    parser.add_argument("--teacher", type=Path, default=Path("out/teacher_grid_fit_e20_retry/last.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-repo")
    parser.add_argument("--backbone")
    run(parser.parse_args())
