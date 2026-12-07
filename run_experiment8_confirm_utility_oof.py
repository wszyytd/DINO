"""Frozen four-way utility comparison, leave one of 03/04/05 out. No evaluation on 07/01."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dinoexp.confirm_cal_training import fold_names
from dinoexp.confirm_utility_oof import (
    METHODS,
    GALLERIES,
    SETTING,
    FourPlanner,
    fit_precision,
    precision_inventory,
    rank_routes,
    route_terms,
)
from dinoexp.confirm_utility_report import opportunity_summary, write_report
from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import BUDGET, LAYOUTS
from dinoexp.dispersed_evidence import advance
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_report import table
from dinoexp.evidence_world_closed import episode
from dinoexp.evidence_world_confirm_cal import Calibrator, FEATURES
from dinoexp.evidence_world_data import Evaluator
from dinoexp.evidence_world_experiment import collect
from dinoexp.region_ab_data import read_json, sha, write_json
from dinoexp.world_confirm_audit import oracle_menu
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_world_confirm_cal import AUDIT, HASHES, make_fold, map_jobs
from run_experiment8_world_frozen_audit import SOURCE, prepare

SOFT = "experiment8_world_confirm_cal_y2dtp8n8"
CAL_SHA = "63b5a435a9f46a887efe4a9e114de64648619774966b55832c27dc4361950681"
PREFIX_SHA = "6ea5d3290336f798bd39e679e3ddfd0172c6548a4a74611422e5745ddc26f2e9"


def read_table(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def key(r):
    return r["scene"], r["query"], r["gallery"], int(r["layout"]), int(r["moves"])


def frozen_calibrators(path):
    cals = {}
    for d in read_json(path)["outer"]:
        held = d["held"]
        if held in cals or set(d["fit"]) != set(fold_names(held)):
            raise ValueError("unexpected archived training split")
        rec = d["calibrator"]
        if tuple(rec["features"]) != FEATURES:
            raise ValueError("different calibrator features")
        cals[held] = Calibrator(
            np.array(rec["center"], "f"),
            np.array(rec["scale"], "f"),
            [np.array(w, "f") for w in rec["weights"]],
            [np.array(b, "f") for b in rec["biases"]],
        )
    if set(cals) != set(TRAIN):
        raise ValueError("missing archived OOF calibrator")
    return cals


def preflight(args):
    soft = args.out_root / SOFT
    artifacts = {
        soft / "calibration.json": CAL_SHA,
        soft / "stage1_oof_prefixes.tsv.gz": PREFIX_SHA,
        args.out_root / AUDIT / "prefixes_b.tsv.gz": HASHES["prefixes_b.tsv.gz"],
    }
    if read_json(soft / "run.json")["status"] != "complete":
        raise ValueError("archived calibration run is incomplete")
    for path, expected in artifacts.items():
        if sha(path) != expected:
            raise ValueError(f"published artifact checksum mismatch: {path}")
    (scenes, offsets, gate, t, bundle, _, _), meta = prepare(
        SimpleNamespace(**vars(args), part="b")
    )
    original = read_json(args.out_root / SOURCE / "calibration.json")
    if (
        set(scenes) != set(TRAIN)
        or bundle.setting != SETTING
        or original["bad_weight"] != 2
        or original["shrink_or_progress_weight"] != 0.25
        or float(bundle.belief.temperature) != 1.5
        or (t.theta, t.low, t.drop) != (45, 0.5, 0.15)
    ):
        raise ValueError("changed frozen operating point")
    cals = frozen_calibrators(soft / "calibration.json")
    archived = read_table(args.out_root / AUDIT / "prefixes_b.tsv.gz")
    control = {key(r): r for r in read_table(soft / "stage1_oof_prefixes.tsv.gz")}
    if (
        len(archived) != 7546
        or len(control) != len(archived)
        or {key(r) for r in archived} != control.keys()
        or {r["scene"] for r in archived} != set(TRAIN)
    ):
        raise ValueError("changed archived prefixes")
    groups = defaultdict(list)
    for r in archived:
        ref = control[key(r)]
        groups[r["scene"], r["query"]].append(
            dict(
                r,
                reference_first=ref["soft_first"],
                reference_suffix=ref["soft_suffix"],
                reference_rank=ref["soft_rank"],
            )
        )
    manifest = dict(
        scenes=list(TRAIN),
        tasks=["B", "A"] if args.include_task_a else ["B"],
        methods=METHODS,
        layouts=len(LAYOUTS),
        direction="pred/pred",
        budget_m=BUDGET,
        gate=meta["gate"],
        shortlist=meta["threshold"],
        distance=SETTING,
        verified={str(p.relative_to(args.out_root)): v for p, v in artifacts.items()},
        source_world=SOURCE,
        source_calibration=SOFT,
        source_prefixes=AUDIT,
        prefix_count=len(archived),
        opportunities=2411,
        requires_second=1472,
        episodes_per_task=sum(len(s.queries) for s in scenes.values())
        * len(GALLERIES)
        * len(LAYOUTS)
        * len(METHODS),
    )
    return scenes, offsets, gate, t, original, cals, groups, manifest


def diagnose(reader, entries, cases, models, cal, gate, t, r):
    sim = reader.replay
    rows = []
    for row in entries:
        if row["scene"] != sim.name or sim.name not in TRAIN:
            raise ValueError("mixed fold in diagnosis")
        c = cases[row["query"], row["gallery"], int(row["layout"])]
        history = json.loads(row["prefix"])
        board = sim.board(c.kept, c.layout)
        paths = ((0,),) * board.n
        src, meters = board.start, 0.0
        for a in history:
            meters += board.cost[src, a]
            paths = advance(paths, a)
            src = a
        if not np.isclose(meters, float(row["meters"])) or len(history) != int(row["moves"]):
            raise ValueError("different prefix")
        menu = board.menu(history, BUDGET - meters)
        terms = route_terms(models, cal, reader.state(c, paths), menu, gate, t, "B")
        orders = {m: rank_routes(m, menu, terms, r) for m in METHODS}
        # No revealed label is available to any of the four rankers.
        actual, _, _, _ = oracle_menu(sim.book, c, paths, menu, gate)
        success = actual == c.goal
        if (
            c.goal < 0
            or len(actual) != int(row["routes"])
            or int(success.sum()) != int(row["success"])
        ):
            raise ValueError("different oracle/menu from published fixed-prefix audit")
        for method, order in orders.items():
            i = order[0]
            first = int(menu.first[i])
            rank = int(np.flatnonzero(success[order])[0] + 1) if success.any() else None
            first_ok = bool(success[menu.first == first].any())
            suffix_ok = bool(success[i])
            match = (
                first_ok == (row["reference_first"] == "True")
                and suffix_ok == (row["reference_suffix"] == "True")
                and rank == (int(row["reference_rank"]) if row["reference_rank"] else None)
            )
            rows.append(
                dict(
                    scene=sim.name,
                    query=row["query"],
                    gallery=c.gallery,
                    layout=c.layout,
                    moves=len(history),
                    prefix=row["prefix"],
                    meters=meters,
                    routes=len(actual),
                    success=int(success.sum()),
                    requires_second=bool(success.any() and not success[~menu.two].any()),
                    method=method,
                    first=first,
                    second=int(menu.last[i]) if menu.two[i] else None,
                    first_ok=first_ok,
                    suffix_ok=suffix_ok,
                    rank=rank,
                    archived_full_match=match if method == "full" else None,
                )
            )
    return rows


def run_query(spec):
    scene, a, offset, q, models, cal, gate, t, r, entries, tasks = spec
    if scene not in TRAIN:
        raise ValueError("closed loop requires held training scene")
    torch.set_num_threads(1)
    sim = Replay(scene, a, offset)
    reader = Evaluator(sim)
    canonical = {(a.queries[c.q], c.gallery, c.layout): c for c in sim.cases() if c.q == q}
    rows = diagnose(reader, entries, canonical, models, cal, gate, t, r)
    episodes = {task: [] for task in tasks}
    # Cache predictions only for one query and exact visible gallery; each layout has its own menu.
    cases = (c for c in sim.cases(range(len(LAYOUTS))) if c.q == q)
    for _, group in groupby(cases, key=lambda c: (c.gallery, c.kept)):
        planner = FourPlanner(models, cal, gate, t, r)
        for c in group:
            for task in tasks:
                for m in METHODS:
                    result, _ = episode(reader, c, planner, m, task)
                    episodes[task].append(result)
    return rows, episodes


def count_triggers(spec):
    scene, archive, offsets, gate = spec
    torch.set_num_threads(1)
    return precision_inventory(Replay(scene, archive, offsets), gate)


def run(args, folder, inputs):
    scenes, offsets, gate, t, original, cals, groups, manifest = inputs
    inventory = []
    jobs = [(s, scenes[s], offsets[s], gate) for s in TRAIN]
    for records in map_jobs(count_triggers, jobs, min(len(TRAIN), args.jobs)):
        inventory.extend(records)
        print("Real confirmation inventory:", records[0]["scene"], flush=True)
    table(folder / "precision_by_reference.tsv", inventory)
    prec = [
        fit_precision(held, [x for x in inventory if x["scene"] in fold_names(held)])
        for held in TRAIN
    ]
    table(folder / "fold_precision.tsv", prec)
    print("Precision counts:", [(p["held"], p["correct"], p["total"]) for p in prec], flush=True)
    data = collect(scenes, offsets, gate, t)
    rows, closed = [], {task: [] for task in manifest["tasks"]}
    fold_files = {}
    for p in prec:
        held = p["held"]
        print("Rebuilding archived world/belief fold:", held, flush=True)
        models = make_fold(data, held, original, SETTING)
        checkpoint = folder / f"fold_{held}.pt"
        torch.save(
            {
                "world": models.world.state_dict(),
                "belief": models.belief.state_dict(),
                "fit": list(fold_names(held)),
                "held": held,
            },
            checkpoint,
        )
        fold_files[checkpoint.name] = sha(checkpoint)
        specs = [
            (
                held,
                scenes[held],
                offsets[held],
                i,
                models,
                cals[held],
                gate,
                t,
                p["r"],
                groups[held, query],
                manifest["tasks"],
            )
            for i, query in enumerate(scenes[held].queries)
        ]
        for i, (part, result) in enumerate(map_jobs(run_query, specs, args.jobs), 1):
            rows.extend(part)
            for task in closed:
                closed[task].extend(result[task])
            if i % 8 == 0:
                print(f"{held} {i}/{len(specs)} reference queries", flush=True)
    if (
        len(rows) != manifest["prefix_count"] * len(METHODS)
        or any(len(v) != manifest["episodes_per_task"] for v in closed.values())
        or sum(r["success"] > 0 for r in rows) != 2411 * len(METHODS)
        or sum(r["requires_second"] for r in rows) != 1472 * len(METHODS)
    ):
        raise ValueError("incomplete fixed-prefix or paired closed-loop population")
    table(folder / "prefix_rankings.tsv.gz", rows)
    for task, records in closed.items():
        table(folder / f"episodes_task_{task.lower()}.tsv.gz", records)
    parity = sum(r["method"] == "full" and not r["archived_full_match"] for r in rows)
    opps = opportunity_summary(rows)
    table(folder / "opportunity_summary.tsv", opps)
    write_report(folder, prec, opps, closed, parity)
    return dict(archived_full_disagreements=parity, fold_sha256=fold_files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument("--out-root", type=Path, default=Path("out"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--include-task-a", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("jobs must be positive")
    torch.set_num_threads(1)
    folder = output_folder(args.output, "experiment8_confirm_utility_oof_")
    print("Output:", folder, flush=True)
    manifest = {}
    try:
        inputs = preflight(args)
        manifest = inputs[-1]
        if args.plan_only:
            write_json(folder / "run.json", dict(manifest, status="preflight_complete"))
            print(
                "Preflight passed:",
                manifest["prefix_count"],
                "prefixes;",
                manifest["episodes_per_task"],
                "episodes per task.",
            )
            return
        write_json(folder / "run.json", dict(manifest, status="running"))
        verification = run(args, folder, inputs)
        write_json(folder / "run.json", dict(manifest, **verification, status="complete"))
        print("Report:", folder / "report.md", flush=True)
    except BaseException as error:
        write_json(folder / "run.json", dict(manifest, status="incomplete", error=repr(error)))
        raise


if __name__ == "__main__":
    main()
