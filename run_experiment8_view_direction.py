"""Replay the scene_07 horizontal benchmark and change only its gallery selection metric."""

import argparse
from pathlib import Path

from dinoexp.readout_benchmark import verify_assets
from dinoexp.readout_scorers import score_group
from dinoexp.region_ab_data import sha, write_json
from dinoexp.view_direction_readout import (
    direction_report,
    load_plan,
    paired_results,
    scoring_group,
)
from run_experiment8_readout_benchmark import add_model_args, frozen_scorers, output_folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument(
        "--reference", type=Path, default=Path("out/experiment8_readout_benchmark_gx94oenp")
    )
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="verify geometry, images and the archived horizontal galleries offline",
    )
    add_model_args(parser)
    args = parser.parse_args(argv)
    plan, baseline, reference = load_plan(args.data, args.reference)
    verify_assets(args.data, plan)
    changed = sum(
        a["sample"] != b["sample"]
        for q in plan["questions"]
        for a, b in zip(q["horizontal"], q["spherical"], strict=True)
    )
    print(
        f"scene_07: {len(plan['questions'])} queries, {len(plan['samples'])} verified vehicle photos; "
        f"{changed} of 280 candidate selections changed.",
        flush=True,
    )
    if args.plan_only and not args.output:
        return
    folder = output_folder(args.output, "experiment8_view_direction_")
    write_json(folder / "plan.json", plan)
    print(f"Output: {folder}", flush=True)
    if args.plan_only:
        return
    repo = Path(__file__).resolve().parent
    record = dict(
        status="running",
        plan_sha256=sha(folder / "plan.json"),
        data=str(args.data),
        implementation_sha256={
            f: sha(repo / f)
            for f in [
                "run_experiment8_view_direction.py",
                "run_experiment8_readout_benchmark.py",
                "dinoexp/view_direction_readout.py",
                "dinoexp/readout_scorers.py",
                "dinoexp/readout_benchmark.py",
                "dinoexp/multicar_descent_orbit.py",
                "dinoexp/routing_foreground.py",
            ]
        },
    )
    write_json(folder / "run.json", record)
    try:
        import torch

        runtime, embed, versions = frozen_scorers(args, reference)
        record.update(versions)
        with torch.inference_mode():
            scored = score_group(
                scoring_group(plan), args.data, runtime, None, embed, crops=("foreground",)
            )
        rows, summary = paired_results(plan, scored, baseline)
        write_json(folder / "questions.json", rows)
        write_json(folder / "summary.json", summary)
        (folder / "report.md").write_text(direction_report(summary), encoding="utf8")
    except Exception as exc:
        write_json(folder / "run.json", dict(record, status="failed", error=str(exc)))
        raise
    write_json(folder / "run.json", dict(record, status="complete"))
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
