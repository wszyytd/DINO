"""Two-step, per-car evidence prediction on the frozen clean847 dispersed replay."""

import argparse
from dataclasses import asdict
from pathlib import Path

from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import LAYOUTS
from dinoexp.evidence_world_checks import frozen_baselines, writer_audit, V1_SHA, OLD_TABLE_SHA
from dinoexp.online_stopping_replay import CACHE_SHA, UNIFORM_RUN
from dinoexp.region_ab_data import sha, write_json
from run_experiment8_dispersed_planning import MINI_SHA, TEST, preflight
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_two_step_forks import CALIBRATION_SHA


def prepare(args, folder):
    from dinoexp.evidence_world_closed import METHODS_A, METHODS_B

    if set(TRAIN) & set(TEST) or len(LAYOUTS) != 24:
        raise ValueError("invalid frozen scene or layout split")
    scenes, offsets, gate, mini, cache, head = preflight(args)
    elim, baseline, selected, old = frozen_baselines(args.out_root)
    audit = writer_audit({name: scenes[name] for name in TRAIN})
    sources = [
        Path(__file__),
        *sorted(Path(__file__).parent.glob("dinoexp/evidence_world*.py")),
        Path(__file__).parent / "dinoexp/evidence_memory_lite.py",
        *sorted(Path(__file__).parent.glob("dinoexp/dispersed_*.py")),
    ]
    manifest = dict(
        train=list(TRAIN),
        test=list(TEST),
        layouts=24,
        mode="pred/pred",
        cache_sha=CACHE_SHA,
        uniform_sha=UNIFORM_RUN,
        gate_sha=CALIBRATION_SHA,
        mini35_sha=MINI_SHA,
        old_archive_sha=OLD_TABLE_SHA,
        v1_sha=V1_SHA,
        writer=audit,
        mini35=len(mini),
        old_zero=len(old),
        budget_m=300,
        queries={s: len(a.queries) for s, a in scenes.items()},
        seed=args.seed,
        epochs=args.epochs,
        jobs=args.jobs,
        tasks=["A", "B"],
        methods={"A": METHODS_A, "B": METHODS_B},
        planned_episodes={"A": 137 * 3 * 24 * len(METHODS_A), "B": 137 * 3 * 24 * len(METHODS_B)},
        gate=asdict(gate),
        shortlist=asdict(elim),
        distance_setting=selected["geometry_cross"]["setting"],
        valid_branches=3,
        missing_branches=1,
        max_looks_ahead=2,
        distances="full menu.meters",
        sources={p.name: sha(p) for p in sources},
    )
    write_json(folder / "run.json", dict(manifest, status="preflight_complete"))
    return manifest, (scenes, offsets, gate, mini, cache, head, elim, baseline, selected, old)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument("--out-root", type=Path, default=Path("out"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5, help="fixed training epochs for all folds")
    parser.add_argument("--seed", type=int, default=6179)
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.epochs < 1:
        parser.error("jobs and epochs must be positive")
    folder = output_folder(args.output, "experiment8_evidence_world_model_")
    print("Output:", folder, flush=True)
    manifest = {}
    try:
        manifest, inputs = prepare(args, folder)
        print("Clean847, frozen gates, cohorts and Gram writer verified.", flush=True)
        if args.plan_only:
            return
        write_json(folder / "run.json", dict(manifest, status="running"))
        from dinoexp.evidence_world_experiment import run

        run(args, folder, inputs)
    except BaseException as exc:
        write_json(folder / "run.json", dict(manifest, status="incomplete", error=repr(exc)))
        raise
    write_json(folder / "run.json", dict(manifest, status="complete"))
    print("Report:", folder / "report.md", flush=True)


if __name__ == "__main__":
    main()
