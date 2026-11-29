"""Diagnose same-view identity scores on clean and naturally clipped CARLA prototypes."""

import argparse
import os
from pathlib import Path
from tempfile import mkdtemp

from dinoexp.identity_pair_report import report, write_sheet
from dinoexp.identity_pairs import NATIVE, add_crossed, collect, compare, fixed_gallery_pairs, stats
from dinoexp.region_ab_data import read_json, sha, write_json


def run(args):
    ref = args.reference
    replay = read_json(ref / "run.json")
    if replay["status"] != "complete" or replay["geometry_only"] or replay["near"] != 25:
        raise ValueError("expected the completed dual-checkpoint pose readout")
    source = Path(replay["source"])
    for f in ("run.json", "plan.json"):
        if sha(source / f) != replay["archive_sha256"][f]:
            raise ValueError(f"archived source changed: {f}")
    old = read_json(source / "run.json")
    plan = read_json(source / "plan.json")
    data = args.data or Path(old["data"])
    if (replay["checkpoints"] != old["checkpoints"] or replay["dataset_sha256"] != plan["dataset_sha256"]
            or sha(data / "dataset_manifest.json") != plan["dataset_sha256"]):
        raise ValueError("checkpoint or dataset provenance differs")
    if args.output:
        dest = args.output
        dest.mkdir(parents=True, exist_ok=False)
    else:
        Path("out").mkdir(exist_ok=True)
        dest = Path(mkdtemp(prefix="experiment8_identity_pairs_", dir="out"))
    print(f"Run directory: {dest}", flush=True)
    info = dict(status="running", reference=str(ref), crossed=args.crossed, checkpoints=old["checkpoints"],
                reference_run_sha256=sha(ref / "run.json"), dataset_sha256=plan["dataset_sha256"],
                source_sha256={}, native_max_abs_logit_delta={})
    write_json(dest / "run.json", info)
    if args.crossed:
        import torch
        from dinoexp.memory_retention_eval import frozen_runtime
        from dinoexp.multiscene_heading_replay import encode_route
        from run_experiment8_pose_readout import load_identities

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(4)
        runtime, features, backbone = frozen_runtime(args)
        if (features["teacher_sha256"], backbone) != (old["teacher_sha256"], old["backbone_sha256"]):
            raise ValueError("feature encoder differs from the formal readout")
        models = load_identities(old, runtime.device, backbone)
    selected, sheets = [], {}
    for route in plan["routes"]:
        scene = route["scene"]
        folder = ref / scene
        info["source_sha256"][scene] = {f: sha(folder / f) for f in ("routing.json", "experiment7.json", "epoch100.json")}
        rows = collect(route, folder, replay["near"])
        if args.crossed:
            inputs, _ = encode_route(runtime, data, None, route)
            info["native_max_abs_logit_delta"][scene] = add_crossed(models, route, inputs, rows)
        selected.extend(r for r in rows if r["clean17"] or r["new12"])
        for group, cases in (("clean17", ["clean"]), ("new12", ["pred", "true"])):
            group_rows = [r for r in rows if r[group]]
            if group_rows:
                name = f"{scene}_{group}.png"
                sheets[name] = write_sheet(dest / name, group_rows, cases, data, route["samples"])
    clean = [r for r in selected if r["clean17"]]
    new = [r for r in selected if r["new12"]]
    if (len(clean), len(new), sum(r["car"] == "B" for r in clean), sum(r["car"] == "B" for r in new)) != (17, 12, 6, 4):
        raise ValueError("cohort membership differs from the held-out readout")
    cells = ("7/7", "7/100", "100/7", "100/100") if args.crossed else NATIVE
    clipped = [r for r in new if any(p["boundary"] for p in r["conditions"]["true"]["gallery"])]
    groups = {"干净17": (clean, ("true", "clean")), "新增12": (new, ("pred", "true")),
              "新增中真值选图触边": (clipped, ("pred", "true"))}
    summary = dict(groups={g: {case: {cell: stats(rows, case, cell) for cell in cells} for case in cases}
                           for g, (rows, cases) in groups.items()},
                   fixed_clean_pairs=fixed_gallery_pairs(clean),
                   transitions={g: {cell: compare(rows, *cases, cell) for cell in cells}
                                for g, (rows, cases) in groups.items()})
    write_json(dest / "pairs.json", selected)
    write_json(dest / "summary.json", summary)
    (dest / "report.md").write_text(report(selected, summary, sheets), encoding="utf-8")
    write_json(dest / "run.json", dict(info, status="complete", crop_sheets=sheets))
    print(f"Report: {dest / 'report.md'}", flush=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("out/experiment8_pose_readout_388tmb6f"))
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--crossed", action="store_true", help="score both readout checkpoints on each Writer's frozen slots")
    parser.add_argument("--source-run", type=Path, default=Path("out/region_sequence_mask_20261112_152736"))
    parser.add_argument("--teacher", type=Path, default=Path("out/teacher_grid_fit_e20_retry/last.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-repo")
    parser.add_argument("--backbone")
    run(parser.parse_args())
