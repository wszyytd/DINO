"""Replay fixed-capacity OSNet memories on scene_07 with ground-truth viewing directions."""

import argparse
from pathlib import Path

from dinoexp.osnet_slot_memory import SLOT
from dinoexp.osnet_stream_eval import phase_tables, plot_curves, replay, report
from dinoexp.osnet_stream_plan import feature_bank, make_stream_plan
from dinoexp.readout_scorers import load_osnet
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_readout_benchmark import MODEL_FILE, output_folder, prepare_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/scene07_osnet_memory_v1.json"))
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument(
        "--reference", type=Path, default=Path("out/experiment8_view_direction_ylbhpm2o")
    )
    parser.add_argument("--osnet", type=Path, default=Path("models/vehicle-reid-0001") / MODEL_FILE)
    parser.add_argument("--download-osnet", action="store_true")
    parser.add_argument(
        "--feature-cache", type=Path, help="previous run directory with verified features"
    )
    parser.add_argument(
        "--plan-only", action="store_true", help="offline cohort, geometry and image audit"
    )
    parser.add_argument("--output", type=Path, help="new output directory")
    args = parser.parse_args(argv)
    plan, reference = make_stream_plan(args.data, args.reference, read_json(args.config))
    print(
        f"scene_07: {len(plan['query_ids'])} queries, {sum(map(len, plan['writes'].values()))} clean writes, "
        f"{len(plan['natural'])} natural + {len(plan['tail'])} repeated steps, "
        f"K={plan['config']['budgets']}; {SLOT.itemsize} bytes per slot.",
        flush=True,
    )
    if args.plan_only and not args.output:
        return
    folder = output_folder(args.output, "experiment8_osnet_stream_")
    print(f"Output: {folder}", flush=True)
    write_json(folder / "plan.json", plan)
    if args.plan_only:
        return
    repo = Path(__file__).resolve().parent
    info = dict(
        status="running",
        plan_sha256=sha(folder / "plan.json"),
        config_sha256=sha(args.config),
        feature_cache=str(args.feature_cache) if args.feature_cache else None,
        implementation_sha256={
            k: sha(repo / k)
            for k in (
                "run_experiment8_osnet_stream.py",
                "dinoexp/osnet_slot_memory.py",
                "dinoexp/osnet_stream_eval.py",
                "dinoexp/osnet_stream_plan.py",
                "dinoexp/readout_scorers.py",
                "dinoexp/view_direction_readout.py",
                "dinoexp/readout_benchmark.py",
                "dinoexp/memory_retention.py",
            )
        },
    )
    write_json(folder / "run.json", info)
    try:
        embed = None
        if args.feature_cache is None:
            import openvino

            prepare_model(args.osnet, args.download_osnet)
            embed = load_osnet(args.osnet)
            info.update(openvino_version=openvino.__version__, osnet_device="CPU")
        features = feature_bank(plan, args.data, folder, embed=embed, cache=args.feature_cache)
        info["features_sha256"] = sha(folder / "features.npy")
        print(f"{len(features)} frozen OSNet vectors ready. Replaying memories.", flush=True)
        results = replay(plan, features, folder, reference)
        transitions, comparisons = phase_tables(results, plan)
        write_json(folder / "steps.json", results)
        write_json(folder / "transitions.json", transitions)
        write_json(folder / "comparisons.json", comparisons)
        plot_curves(results, plan["config"]["budgets"], folder)
        (folder / "report.md").write_text(
            report(results, transitions, comparisons), encoding="utf8"
        )
    except Exception as exc:
        write_json(folder / "run.json", dict(info, status="failed", error=str(exc)))
        raise
    write_json(folder / "run.json", dict(info, status="complete"))
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
