"""Compare frozen and distance-aware closed-loop policies on the 25 archived stations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

from dinoexp.candidate_weight_replay import train_directions
from dinoexp.direction_protocol import TRAIN
from dinoexp.distance_planner import Plan
from dinoexp.distance_replay import archived, replay_scene
from dinoexp.distance_report import CORRECT, NEW, TEST, render, travel
from dinoexp.online_stopping_replay import CACHE_SHA, CORE, UNIFORM_RUN, load_inputs
from dinoexp.online_stopping_report import ERRORS
from dinoexp.region_ab_data import read_json, sha, write_json
from dinoexp.two_step_fork_report import load_formal_episodes
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_two_step_forks import CALIBRATION_SHA, frozen_gate


COSTS = (0.25, 1.0, 3.0)  # degrees of angular gain per meter
TRAIN_BUDGETS = (60, 80, 100)


def grid():
    one, beam = NEW
    return [(one, Plan(cost, 1, 1)) for cost in COSTS] + [
        (beam, Plan(cost, depth, width)) for cost, depth, width in product(COSTS, (2, 3), (3, 6))
    ]


def train_setting(task):
    scenes, gate, method, plan = task
    if set(scenes) != set(TRAIN):
        raise ValueError("calibration requires only 03/04/05")
    rows = [r for s in TRAIN for r in replay_scene(s, scenes[s], method, gate, plan)]
    n = len(rows)
    wrong = sum(r["outcome"] in ERRORS for r in rows)
    correct = [
        sum(r["outcome"] in CORRECT and r["meters"] <= b for r in rows) for b in TRAIN_BUDGETS
    ]
    return dict(
        method=method,
        plan=asdict(plan),
        n=n,
        wrong=wrong,
        eligible=wrong * 100 <= 2 * n,
        correct_at_budgets=correct,
        mean_total_m=travel(rows)["mean_total_m"],
    )


def select_setting(records):
    def rank(r):
        # If no setting is admissible, the least-risk setting is diagnostic only.
        return (
            r["eligible"],
            0 if r["eligible"] else -r["wrong"],
            sum(r["correct_at_budgets"]),
            -r["mean_total_m"],
            -r["wrong"],
        )

    return max(records, key=rank)


def calibrate(scenes, gate, jobs):
    tasks = [(scenes, gate, m, p) for m, p in grid()]

    def collect(results):
        records = []
        for r in results:
            records.append(r)
            print(
                f"Train {r['method']} {r['plan']} wrong={r['wrong']}/{r['n']}"
                f" correct={r['correct_at_budgets']} mean_m={r['mean_total_m']:.2f}",
                flush=True,
            )
        return records

    if jobs == 1:
        records = collect(map(train_setting, tasks))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            records = collect(pool.map(train_setting, tasks))
    lock = {m: select_setting([r for r in records if r["method"] == m]) for m in NEW}
    return dict(
        train=list(TRAIN),
        mode="pred/pred",
        budgets=list(TRAIN_BUDGETS),
        objective="pooled 2% terminal risk per strategy, maximize sum of correct at 60/80/100 m, "
        "then minimize full-episode mean meters, then fewer errors, then grid order. "
        "If none eligible, label minimum-error selection diagnostic only.",
        grid=records,
        selected=lock,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument("--cache", type=Path, default=Path("out/experiment8_v1_clean847_features"))
    parser.add_argument(
        "--direction-run", type=Path, default=Path("out/experiment8_predicted_direction_394fk9_c")
    )
    parser.add_argument(
        "--baseline", type=Path, default=Path("out/experiment8_online_stopping_mw_iponb")
    )
    parser.add_argument("--jobs", type=int, default=1, help="parallel training configurations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    repo = Path(__file__).resolve().parent
    cfg = read_json(repo / "configs/scene07_osnet_memory_v1.json")
    gate = frozen_gate(args.baseline)
    folder = output_folder(args.output, "experiment8_distance_planning_")
    info = dict(
        status="running",
        train=list(TRAIN),
        test=list(TEST),
        mode="pred/pred",
        gate=asdict(gate),
        calibration_sha256=CALIBRATION_SHA,
        cache_sha256=CACHE_SHA,
        direction_sha256=UNIFORM_RUN,
        baseline=str(args.baseline),
        source_sha256={
            p.name: sha(p) for p in [Path(__file__), *(repo / "dinoexp").glob("distance_*.py")]
        },
    )
    write_json(folder / "run.json", info)
    print(f"Output: {folder}", flush=True)
    try:
        scenes = load_inputs(args.data, args.cache, args.direction_run, cfg, "osnet")
        training = train_directions(args.cache, args.direction_run, {s: scenes[s] for s in TRAIN})
        calibration = calibrate(training, gate, args.jobs)
        write_json(folder / "calibration.json", calibration)
        lock = calibration["selected"]
        official = load_formal_episodes(args.baseline / "episodes.tsv.gz")
        rows = []
        for name in TEST:
            for m in CORE:
                rows.extend(archived(args.baseline, name, m, gate, official))
            for m in NEW:
                rows.extend(replay_scene(name, scenes[name], m, gate, Plan(**lock[m]["plan"])))
            print(f"Completed {name}", flush=True)
        render(folder, rows, lock)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(folder / "run.json", dict(info, status="complete", selected=lock))
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
