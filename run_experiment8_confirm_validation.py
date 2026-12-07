"""冻结方案在已使用验证场 07/01 上的双任务配对复测（非盲测）。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import groupby
import multiprocessing
import os
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import torch

from dinoexp.confirm_utility_device import configure_replay
from dinoexp.confirm_validation import (
    COUNTS,
    HASHES,
    NEW,
    WORLD,
    PairedPlanner,
    baselines,
    expected_cases,
    frozen_inputs,
    index_rows,
)
from dinoexp.dispersed_board import BUDGET, LAYOUTS
from dinoexp.dispersed_replay import Replay
from dinoexp.evidence_world_checks import frozen_baselines
from dinoexp.evidence_world_closed import episode
from dinoexp.evidence_world_data import Evaluator
from dinoexp.region_ab_data import read_json, write_json
from run_experiment8_world_frozen_audit import prepare


def preflight(args):
    cal, counts = frozen_inputs(args.out_root)
    config = read_json(args.out_root / WORLD / "calibration.json")
    inputs, meta = prepare(SimpleNamespace(**vars(args), part="a"))
    scenes, offsets, gate, t, models, _, mini = inputs
    _, _, _, old14 = frozen_baselines(args.out_root)
    expected = expected_cases(scenes, offsets)
    if (
        meta["gate"]
        != dict(rule="C", tau_s=0.85, tau_m=0.0, theta_max=60.0, tau_abs=0.55, theta_abs=45.0)
        or (t.theta, t.low, t.drop) != (45, 0.5, 0.15)
        or models.setting != ("ratio", 10.0)
        or config["bad_weight"] != 2
        or config["shrink_or_progress_weight"] != 0.25
        or models.belief.temperature != 1.5
        or BUDGET != 300
        or len(mini) != 35
        or not old14 <= {(s, q) for s, q, _, _ in expected}
    ):
        raise ValueError("changed frozen operating point or validation cohort")
    archived = {task: baselines(args.out_root, expected, task) for task in NEW}
    manifest = dict(
        evaluation="冻结方案在已使用验证场 07/01 上的复测（非盲测）",
        scenes=COUNTS,
        mode="pred/pred",
        layouts=len(LAYOUTS),
        galleries=3,
        episodes_per_method=len(expected),
        new_episodes=sum(map(len, NEW.values())) * len(expected),
        new_methods=NEW,
        archived_methods={t: list(idx) for t, idx in archived.items()},
        precision=counts,
        sha256=HASHES,
        belief_temperature=1.5,
        gate=meta["gate"],
        near_observed_required=True,
        shortlist=meta["threshold"],
        distance=models.setting,
        bad_weight=2.0,
        progress_weight=0.25,
        budget_m=BUDGET,
        mini35=sorted(mini),
        old14=sorted(old14),
        device=args.device,
        jobs=args.jobs,
        cuda_check="all executed first actions against CPU" if args.device == "cuda" else None,
    )
    runtime = (scenes, {s: offsets[s] for s in scenes}, gate, t, models, cal, counts["r"])
    return runtime, expected, archived, mini, old14, manifest


class CheckedPolicy:
    """Compare every CUDA choice to the canonical CPU action, including numerical tie breaks."""

    def __init__(self, primary, reference):
        self.primary, self.reference = primary, reference
        self.gate, self.threshold = primary.gate, primary.threshold
        self.checked_actions = 0
        self.cpu_tie_breaks = 0

    def pick(self, method, task, menu, pub, state, paths):
        args = (method, task, menu, pub, state, paths)
        choice = self.primary.pick(*args)
        if self.reference is not None:
            expected = self.reference.pick(*args)
            self.checked_actions += 1
            if choice != expected:
                self.cpu_tie_breaks += 1
                return expected
        return choice


def init_worker(runtime, device):
    global _worker
    torch.set_num_threads(1)
    scenes, offsets, gate, threshold, cpu_models, cal, r = runtime
    cpu_models.route_batch = 32
    models = configure_replay(deepcopy(cpu_models), "cuda", 192) if device == "cuda" else cpu_models
    readers = {s: Evaluator(Replay(s, a, offsets[s])) for s, a in scenes.items()}
    _worker = (
        readers,
        (models, cal, gate, threshold, r),
        (cpu_models, cal, gate, threshold, r) if device == "cuda" else None,
    )


def run_query(spec):
    scene, query_index, layouts = spec
    readers, params, ref_params = _worker
    reader = readers[scene]
    sim = reader.replay
    cases = (c for c in sim.cases(layouts) if c.q == query_index)
    rows = {task: [] for task in NEW}
    checks = corrections = 0
    for _, chunk in groupby(cases, key=lambda c: (c.q, c.kept, c.gallery)):
        planner = CheckedPolicy(
            PairedPlanner(*params), PairedPlanner(*ref_params) if ref_params else None
        )
        for c in chunk:
            for task, methods in NEW.items():
                for method in methods:
                    row, _ = episode(reader, c, planner, method, task)
                    rows[task].append(row)
        checks += planner.checked_actions
        corrections += planner.cpu_tie_breaks
    return rows, checks, corrections


def replay(runtime, jobs, device):
    specs = [(s, i, range(len(LAYOUTS))) for s, n in COUNTS.items() for i in range(n)]
    if jobs == 1:
        init_worker(runtime, device)
        yield from map(run_query, specs)
    else:
        with ProcessPoolExecutor(
            max_workers=jobs,
            initializer=init_worker,
            initargs=(runtime, device),
            mp_context=multiprocessing.get_context("spawn") if device == "cuda" else None,
        ) as pool:
            yield from pool.map(run_query, specs, chunksize=1)


def main(argv=None):
    from dinoexp.confirm_validation_report import write_reports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument("--out-root", type=Path, default=Path("out"))
    parser.add_argument("--output", type=Path, help="must be a new directory")
    parser.add_argument("--jobs", type=int, help="default: up to 24 CPU workers, 2 CUDA workers")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs is None:
        args.jobs = 2 if args.device == "cuda" else min(24, os.cpu_count() or 1)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    runtime, expected, archived, mini, old14, manifest = preflight(args)
    if args.output is None:
        folder = Path(mkdtemp(prefix="experiment8_confirm_validation_", dir=args.out_root))
    else:
        folder = args.output
        folder.mkdir(parents=True, exist_ok=False)
    print(f"Output: {folder}", flush=True)
    status = "preflight" if args.plan_only else "running"
    write_json(folder / "run.json", dict(manifest, status=status))
    print(
        f"Paired preflight passed: {len(expected)} cases per method, {manifest['new_episodes']} new episodes; r=8472/8629.",
        flush=True,
    )
    if args.plan_only:
        return
    fresh = {task: [] for task in NEW}
    checks = corrections = 0
    for i, (rows, n_checked, n_corrected) in enumerate(replay(runtime, args.jobs, args.device), 1):
        for task in NEW:
            fresh[task].extend(rows[task])
        checks += n_checked
        corrections += n_corrected
        if i % 5 == 0 or i == 137:
            print(f"{i}/137 paired references", flush=True)
    for task, methods in NEW.items():
        archived[task].update(index_rows(fresh.pop(task), methods, expected, task))
    write_reports(folder, archived, mini, old14)
    write_json(
        folder / "run.json",
        dict(
            manifest,
            status="complete",
            cuda_actions_verified=checks,
            cuda_actions_replaced_by_cpu=corrections,
        ),
    )
    print(f"Completed: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
