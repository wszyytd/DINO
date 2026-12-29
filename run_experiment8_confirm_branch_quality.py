"""07/01 已使用验证场上的任务 B 闭环复测，三个有效分支或最强一支 × 预测或固定质量。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import groupby
import os
from pathlib import Path
from tempfile import mkdtemp

import torch

from dinoexp.confirm_branch_quality import (
    FIXED_QUALITY,
    METHODS,
    FactorialPlanner,
    check_control,
    write_results,
)
from dinoexp.confirm_validation import COUNTS, Q, index_rows, read_table
from dinoexp.dispersed_board import LAYOUTS
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_report import table
from dinoexp.evidence_world_closed import episode
from dinoexp.evidence_world_data import Evaluator
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_confirm_validation import preflight as frozen_preflight

SOURCE = "experiment8_confirm_validation_g2tpk530"
CONTROL = f"{SOURCE}/episodes_task_b.tsv.gz"
CONTROL_SHA = "180b106448ea7f63b8ab2a8d45ed70d69ba7cbb92c637644717a4e8b4aada904"


def preflight(args):
    if read_json(args.out_root / SOURCE / "run.json")["status"] != "complete":
        raise ValueError("incomplete g2tpk530 validation run")
    archive_path = args.out_root / CONTROL
    if sha(archive_path) != CONTROL_SHA:
        raise ValueError("g2tpk530 task B control SHA-256 mismatch")
    runtime, expected, _, mini, old14, manifest = frozen_preflight(args)
    models = runtime[4]
    if models.world.branches != 4 or models.world.training or models.belief.training:
        raise ValueError("expected frozen four-branch world and belief in eval mode")
    archived = index_rows(read_table(archive_path), (Q,), expected, "B")[Q]
    manifest.update(
        task="B",
        scorer="q/(planned meters + 10)",
        new_methods={"B": list(METHODS)},
        archived_methods={"B": [Q]},
        sha256={**manifest["sha256"], CONTROL: CONTROL_SHA},
        new_episodes=len(expected) * len(METHODS),
        cells={m: dict(strongest_only=b, fixed_quality=f) for m, (b, f) in METHODS.items()},
        missing_branch="unchanged",
        direction_correction=True,
        fixed_imagined_quality=FIXED_QUALITY,
        fixed_source="scene_03/04/05 median over 8462 valid single-action exploration examples",
        real_quality="observed",
        replay_batch=32,
    )
    return runtime, expected, archived, mini, old14, manifest


def init_worker(runtime):
    global _worker
    torch.set_num_threads(1)
    scenes, offsets, gate, threshold, models, cal, r = runtime
    models.route_batch = 32
    readers = {s: Evaluator(Replay(s, a, offsets[s])) for s, a in scenes.items()}
    _worker = readers, (models, cal, gate, threshold, r)


def run_query(spec):
    scene, query_index, layouts = spec
    readers, params = _worker
    reader = readers[scene]
    cases = (c for c in reader.replay.cases(layouts) if c.q == query_index)
    rows = []
    for _, chunk in groupby(cases, key=lambda c: (c.q, c.kept, c.gallery)):
        planner = FactorialPlanner(*params)
        for case in chunk:
            for method in METHODS:
                row, _ = episode(reader, case, planner, method, "B")
                rows.append(row)
    return rows


def replay(runtime, jobs):
    specs = [(s, i, range(len(LAYOUTS))) for s, n in COUNTS.items() for i in range(n)]
    if jobs == 1:
        init_worker(runtime)
        yield from map(run_query, specs)
    else:
        with ProcessPoolExecutor(
            max_workers=jobs, initializer=init_worker, initargs=(runtime,)
        ) as pool:
            futures = [pool.submit(run_query, spec) for spec in specs]
            for future in as_completed(futures):
                yield future.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument("--out-root", type=Path, default=Path("out"))
    parser.add_argument("--output", type=Path, help="must be a new directory")
    parser.add_argument("--jobs", type=int, default=min(24, os.cpu_count() or 1))
    parser.add_argument("--plan-only", action="store_true")
    parser.set_defaults(device="cpu")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    torch.set_num_threads(1)
    runtime, expected, archived, mini, old14, manifest = preflight(args)
    if args.output is None:
        folder = Path(mkdtemp(prefix="experiment8_confirm_branch_quality_", dir=args.out_root))
    else:
        folder = args.output
        folder.mkdir(parents=True, exist_ok=False)
    print(f"Output: {folder}", flush=True)
    status = "preflight" if args.plan_only else "running"
    write_json(folder / "run.json", dict(manifest, status=status))
    print(
        f"Preflight passed: {len(expected)} paired cases x 4 = {manifest['new_episodes']} episodes.",
        flush=True,
    )
    if args.plan_only:
        return
    rows = []
    total = sum(COUNTS.values())
    for i, part in enumerate(replay(runtime, args.jobs), 1):
        rows.extend(part)
        if i == 1 or i % 5 == 0 or i == total:
            print(f"{i}/{total} paired references, {len(rows)} episodes", flush=True)
    rows.sort(key=lambda a: (a["scene"], a["query"], a["gallery"], a["layout"], a["method"]))
    index = index_rows(rows, METHODS, expected, "B")
    table(folder / "episodes_task_b.tsv.gz", rows)
    try:
        check_control(index[Q], archived)
    except ValueError as exc:
        write_json(folder / "run.json", dict(manifest, status="control_mismatch", error=str(exc)))
        raise
    write_results(folder, index, mini, old14)
    write_json(
        folder / "run.json", dict(manifest, status="complete", verified_controls=len(archived))
    )
    print(
        f"Verified {len(archived)} control episodes. Completed: {folder / 'report.md'}", flush=True
    )


if __name__ == "__main__":
    main()
