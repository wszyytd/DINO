"""Offline clean847 hidden-photo experiment on the fixed four-corner board."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np

from dinoexp.candidate_weight_replay import train_directions
from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import LAYOUTS, Board
from dinoexp.dispersed_evidence import Elimination
from dinoexp.dispersed_policy import FEATURES
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_report import METHODS, report, table
from dinoexp.dispersed_training import (
    SETTINGS,
    ValueHead,
    calibrate_gate,
    dataset,
    fit_folds,
    gather,
    grade,
    grade_rank,
)
from dinoexp.forecast_views import with_truth
from dinoexp.online_stopping_replay import CACHE_SHA, UNIFORM_RUN, load_inputs
from dinoexp.region_ab_data import read_json, sha, write_json
from dinoexp.search_episodes import json_rows
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_two_step_forks import CALIBRATION_SHA, frozen_gate

TEST = ("scene_07", "scene_01")
MINI_SHA = "055ae5f6ba5b7b841e5a5ffef09087783ffe9720517e099e1d04a468e4dc8659"


def mini_keys(path):
    with path.open(encoding="utf8", newline="") as stream:
        keys = sorted(
            r["query"]
            for r in csv.DictReader(stream, delimiter="\t")
            if r["scene"] == "scene_01"
            and r["method"] == "distance_beam"
            and r["gallery"] == "absent"
            and r["truth"] in ("B", "C")
            and r["outcome"] == "insufficient"
        )
    if hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest() != MINI_SHA:
        raise ValueError("different published Mini35 cohort")
    return set(keys)


def preflight(args):
    out = args.out_root
    cache = out / "experiment8_v1_clean847_features"
    head = out / "experiment8_predicted_direction_394fk9_c"
    gate = frozen_gate(out / "experiment8_online_stopping_mw_iponb")
    mini = mini_keys(out / "experiment8_distance_planning_j_f6nhml" / "episodes.tsv")
    cfg = read_json(Path(__file__).resolve().parent / "configs/scene07_osnet_memory_v1.json")
    scenes = load_inputs(args.data, cache, head, cfg, "osnet")
    if (
        sha(head / "uniform/last.pt")
        != read_json(head / "run.json")["heads"]["uniform"]["artifacts_sha256"]["last.pt"]
    ):
        raise ValueError("uniform checkpoint mismatch")
    offsets = {}
    for entry in read_json(args.data / "dataset_manifest.json")["cases"]:
        name = entry["scene_id"]
        if name not in scenes:
            continue
        a = scenes[name]
        first = next(
            r
            for r in json_rows(args.data / entry["path"] / "frames.jsonl")
            if r["state_id"] == "descent_000"
        )
        centers = np.array([first["objects"][f"{name}:{c}"]["center"] for c in a.labels])
        offsets[name] = a.xyz[None, 1:] - centers[:, None]
        expected = [f"descent_{j:03d}" for j in range(7)] + [f"orbit_{j:03d}" for j in range(18)]
        if a.frames != expected or len(a.queries) != {"scene_01": 69, "scene_07": 68}.get(name, 72):
            raise ValueError(f"wrong station or query inventory: {name}")
        if not np.all(np.isfinite(offsets[name])):
            raise ValueError("invalid local geometry")
        board = Board(offsets[name], LAYOUTS[0])
        assert len(set(board.menu([], 300.0).first)) == 4
    if not mini <= set(scenes["scene_01"].queries):
        raise ValueError("Mini queries missing")
    return scenes, offsets, gate, mini, cache, head


def collect_scene(task):
    name, archive, offsets = task
    return gather(Replay(name, archive, offsets))


def evaluate_task(task):
    name, archive, offset, head, gate, t, settings, model, layouts, diagnostic = task
    if layouts is None and name not in TRAIN:
        raise ValueError("only training scenes may be used for selection")
    sim = Replay(name, archive, offset, head)
    output = []
    for case in sim.cases(layouts):
        for method, setting in settings:
            row = sim.episode(case, method, gate, t, setting, model)
            entries = row.pop("entries")
            if layouts is None:
                row = {k: row[k] for k in ("gallery", "outcome", "meters", "method")}
                row["setting"] = setting
            else:
                row["mode"] = "pred/pred" if head == "uniform" else "true/true"
                errors = (
                    sim.entry_errors(entries, diagnostic)
                    if diagnostic is not None and head == "uniform"
                    else []
                )
                row["entry_errors"] = json.dumps(
                    [(archive.labels[c], archive.frames[f], a, b) for c, f, a, b in errors],
                    separators=(",", ":"),
                )
            output.append(row)
    return output


def freeze(scenes, offsets, gate, mapper, folder):
    if set(scenes) != set(TRAIN):
        raise ValueError("calibration requires exactly 03/04/05")
    logs = [
        l
        for part in mapper(collect_scene, [(s, scenes[s], offsets[s]) for s in TRAIN])
        for l in part
    ]
    reg, diag, folds = fit_folds(logs, gate)
    table(folder / "ranking_diagnostics.tsv", diag)
    gate_grid = calibrate_gate(logs, TRAIN, gate)
    settings = [(METHODS[0], None)] + [(m, p) for m, opts in SETTINGS.items() for p in opts]
    settings.extend(("near_first_geometry", p) for p in SETTINGS["geometry_cross"])
    trials = []
    best = None
    # Validate a single common gate on actual closed-loop training routes of all methods.
    # Try the logging-policy gates in their predeclared training order until all qualify.
    for candidate in sorted(gate_grid, key=grade_rank, reverse=True):
        t = Elimination(**candidate["threshold"])
        tr = dataset(logs, TRAIN, gate, t)
        model = ValueHead.fit(*tr, reg)
        tasks = [
            (s, scenes[s], offsets[s], "uniform", gate, t, settings, model, None, None)
            for s in TRAIN
        ]
        rows = [r for part in mapper(evaluate_task, tasks) for r in part]
        stats = [
            dict(
                method=m,
                setting=p,
                **grade([r for r in rows if r["method"] == m and r["setting"] == p]),
            )
            for m, p in settings
        ]
        selected = select_settings(stats)
        eligible = all(r["eligible"] for r in selected.values())
        idx = len(trials)
        trials.append(dict(gate=asdict(t), settings=stats, eligible=eligible))
        key = (
            eligible,
            min(grade_rank(r)[1] for r in selected.values()),
            -sum(r["capped_m"] for r in selected.values()),
        )
        if best is None or key > best[0]:
            best = key, t, model, selected, idx
        print(f"Training gate {idx + 1}/{len(gate_grid)} {t}, qualified={eligible}", flush=True)
        if eligible:
            break
    key, t, model, selected, idx = best
    cal = dict(
        train=list(TRAIN),
        folds=folds,
        penalty=reg,
        gate_grid=gate_grid,
        policy_grid=trials,
        selected_trial=idx,
        threshold=asdict(t),
        selected=selected,
        eligible=bool(key[0]),
        head=dict(
            features=[f"look_{i}_{k}" for i in (1, 2) for k in FEATURES]
            + ["same_car", "two_looks", "shortlist_size", "near_count"],
            classes=[
                "correct",
                "wrong",
                "safe_shrink_continue",
                "absent_pending",
                "other_continue",
            ],
            center=model.center.tolist(),
            scale=model.scale.tolist(),
            coef=model.coef.tolist(),
        ),
    )
    write_json(folder / "calibration.json", cal)
    return cal, model, diag


def select_settings(stats):
    # Keep the geometric ablation identical after entry. Among jointly safe settings
    # prefer the original geometry policy's grade; if none qualify, rank by worst risk.
    by = {(r["method"], r["setting"]): r for r in stats}

    def shared_rank(p):
        geom = grade_rank(by["geometry_cross", p])
        near = grade_rank(by["near_first_geometry", p])
        return geom[0] and near[0], min(geom[1], near[1]), geom, near

    shared = max(SETTINGS["geometry_cross"], key=shared_rank)
    return {
        m: by[m, shared]
        if m in ("geometry_cross", "near_first_geometry")
        else max((r for r in stats if r["method"] == m), key=grade_rank)
        for m in METHODS
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    p.add_argument(
        "--out-root", type=Path, default=Path("out"), help="directory of frozen artifacts"
    )
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs must be positive")
    folder = output_folder(args.output, "experiment8_dispersed_planning_near_observed_")
    info = dict(
        status="running",
        protocol="near_observed_retest",
        methods=list(METHODS),
        cache_sha=CACHE_SHA,
        uniform_sha=UNIFORM_RUN,
        gate_sha=CALIBRATION_SHA,
        mini_sha=MINI_SHA,
        layouts=len(LAYOUTS),
        train=list(TRAIN),
        test=list(TEST),
        budget=300,
        sources={
            p.name: sha(p)
            for p in [Path(__file__), *(Path(__file__).parent / "dinoexp").glob("dispersed_*.py")]
        },
    )
    write_json(folder / "run.json", info)
    print("Output:", folder, flush=True)
    try:
        scenes, offsets, gate, mini, cache, head = preflight(args)
        info.update(queries={s: len(a.queries) for s, a in scenes.items()}, mini=len(mini))
        print(
            "Verified cache, uniform head, gate, 35 Mini queries, 24 layouts and all 25 stations.",
            flush=True,
        )
        if args.plan_only:
            write_json(folder / "run.json", dict(info, status="preflight_complete"))
            return
        training = train_directions(cache, head, {s: scenes[s] for s in TRAIN})
        pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
        try:
            mapper = pool.map if pool is not None else map
            cal, model, diag = freeze(training, offsets, gate, mapper, folder)
            t = Elimination(**cal["threshold"])
            settings = [(m, cal["selected"][m]["setting"]) for m in METHODS]
            samples = read_json(cache / "features.json")["observations"]
            tasks = []
            for s in TEST:
                diagnostic = with_truth(scenes[s], s, args.data, samples)
                for mode in ("uniform", "truth"):
                    for lo in range(0, len(LAYOUTS), 4):
                        tasks.append(
                            (
                                s,
                                scenes[s] if mode == "uniform" else diagnostic,
                                offsets[s],
                                mode,
                                gate,
                                t,
                                settings,
                                model,
                                tuple(range(lo, lo + 4)),
                                diagnostic if mode == "uniform" else None,
                            )
                        )
            rows = []
            for n, part in enumerate(mapper(evaluate_task, tasks), 1):
                rows.extend(part)
                print(f"Evaluation {n}/{len(tasks)}", flush=True)
            if (
                len(rows)
                != sum(len(scenes[s].queries) for s in TEST) * 3 * len(LAYOUTS) * len(METHODS) * 2
            ):
                raise ValueError("incomplete paired validation run")
            report(folder, rows, mini, diag, cal)
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(
        folder / "run.json",
        dict(info, status="complete", eligible=cal["eligible"], episodes=len(rows)),
    )
    print("Report:", folder / "report.md", flush=True)


if __name__ == "__main__":
    main()
