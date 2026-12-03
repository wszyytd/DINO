"""Train on 03/04/05, then rank the frozen ha0tbioi photo forks on 07/01."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from dinoexp.direction_protocol import TRAIN
from dinoexp.forecast_models import BINS, fit
from dinoexp.forecast_policy import ALL, GRID, LEARNED, MODES, ReplayPlanner
from dinoexp.forecast_results import forecast_errors, hard_queries, report, scene_results, selected
from dinoexp.forecast_views import (
    Menu,
    Photos,
    audit_oracle,
    galleries,
    revealed_outcomes,
    with_truth,
)
from dinoexp.online_stopping_replay import CACHE_SHA, SCENES, UNIFORM_RUN, load_inputs
from dinoexp.online_stopping_rules import ABSTAIN
from dinoexp.region_ab_data import read_json, sha, write_json
from dinoexp.two_step_fork_report import load_formal_episodes
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_two_step_forks import CALIBRATION_SHA, frozen_gate


def calibrate(scenes, menus, gate):
    if set(scenes) != set(TRAIN):
        raise ValueError("calibration requires exactly scenes 03/04/05")
    grid = [
        dict(weight=w, risk=k, correct=0, wrong=0, n=0, meters=0.0, folds={}, by_policy={})
        for w, k in GRID
    ]
    methods = [(m, p) for m in LEARNED for p in MODES]
    for held in TRAIN:
        train = {s: scene for s, scene in scenes.items() if s != held}
        heads = fit(train, {s: menus[s] for s in train})
        scene = scenes[held]
        menu = menus[held]
        ep = galleries(scene.truth, len(scene.labels))
        photos = Photos(scene, "truth")
        runner = ReplayPlanner(photos, menu, ep, gate, heads)
        labels = revealed_outcomes(photos, menu, ep, gate)
        for row, setting in zip(grid, GRID, strict=True):
            choices = runner.run(setting, methods)
            tally = dict(correct=0, wrong=0, n=0, meters=0.0)
            for (method, mode), choice in choices.items():
                pred, _, meters = selected(labels, menu, choice)
                correct = int((pred == ep.goal).sum())
                wrong = int(((pred != ABSTAIN) & (pred != ep.goal)).sum())
                policy = row["by_policy"].setdefault(
                    f"{method}/{mode}", dict(correct=0, wrong=0, n=0)
                )
                policy["correct"] += correct
                policy["wrong"] += wrong
                policy["n"] += len(pred)
                tally["correct"] += correct
                tally["wrong"] += wrong
                tally["n"] += len(pred)
                tally["meters"] += float(meters.sum())
            for key, value in tally.items():
                row[key] += value
            row["folds"][held] = tally
        print(f"Calibrated held-out training scene {held}", flush=True)

    def key(r):
        worst = max(v["wrong"] / v["n"] for v in r["by_policy"].values())
        return (max(0.0, worst - 0.02), -r["correct"], r["wrong"], r["meters"])

    best = min(grid, key=key)
    return (best["weight"], best["risk"]), grid


def write_table(path, rows, fields=None):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def save_heads(path, heads):
    payload = dict(basis=heads.basis, bins=BINS)
    for name in LEARNED:
        model = getattr(heads, name)
        for field in ("coef", "proj", "bias"):
            payload[f"{name}_{field}"] = getattr(model, field)
    np.savez_compressed(path, **payload)


def run(scenes, diagnostic, menus, gate, forks, folder, hard, active25):
    training = {name: scenes[name] for name in TRAIN}
    setting, grid = calibrate(training, {s: menus[s] for s in TRAIN}, gate)
    write_json(
        folder / "calibration.json",
        dict(
            train=list(TRAIN),
            folds="leave one scene out",
            settings=grid,
            selected=dict(geometry_weight=setting[0], uncertainty_penalty=setting[1]),
            objective="worst method/mode excess over 2% out-of-fold errors, then pooled most correct, fewest errors, shortest actual distance",
            gallery_weights="one present4 + one absent3 + one present3 per query",
            methods=list(LEARNED),
            modes=list(MODES),
        ),
    )
    heads = fit(training, {s: menus[s] for s in TRAIN})
    save_heads(folder / "heads.npz", heads)
    params = {k: int(getattr(heads, k).coef.size) for k in LEARNED}
    write_json(
        folder / "model.json",
        dict(
            train=list(TRAIN),
            readout_parameters=params,
            shared_basis_parameters=int(heads.basis.size),
            bins=BINS.tolist(),
            fixed_random_features={
                k: int(getattr(heads, k).proj.size + getattr(heads, k).bias.size) for k in LEARNED
            },
        ),
    )
    episodes = []
    summary = []
    challenge = []
    mini = []
    errors = []
    for name in ("scene_07", "scene_01"):
        menu = menus[name]
        for mode, scene, head in (
            ("pred/pred", scenes[name], "uniform"),
            ("true/true", diagnostic[name], "truth"),
        ):
            ep = galleries(scene.truth, len(scene.labels))
            photos = Photos(scene, head)
            runner = ReplayPlanner(photos, menu, ep, gate, heads)
            choices = runner.run(setting, ALL)
            # Compute privileged route labels only after all test selections are locked.
            actual = revealed_outcomes(photos, menu, ep, gate)
            if head == "uniform":
                audit_oracle(actual, menu, forks / "raw" / f"{name}.npz", len(scene.queries))
            e, s, h, m = scene_results(
                name, mode, scene, menu, ep, actual, choices, hard[name], active25
            )
            episodes.extend(e)
            summary.extend(s)
            challenge.extend(h)
            mini.extend(m)
            _, _, starts, pred, _ = runner.prefix(None)
            errors.extend(forecast_errors(name, mode, pred, actual, menu, ep))
            paths = [(a, -1) for a in starts] + menu.paths
            np.savez_compressed(
                folder / f"{name}_{head}_root_forecasts.npz",
                paths=np.asarray(paths),
                frames=scene.frames,
                labels=scene.labels,
                queries=scene.queries,
                bins=BINS,
                episode_query=ep.query,
                candidate_mask=ep.keep,
                ranking_keys=[f"{m}/{p}" for m, p in ALL],
                root_route_scores=np.stack([choices[k].rank for k in ALL]),
                evidence_prob=pred["evidence"].probabilities,
                evidence_std=pred["evidence"].std.astype("f"),
                evidence_gap=pred["evidence"].gap.astype("f"),
                appearance_score=pred["appearance"].mean.astype("f"),
                appearance_gap=pred["appearance"].gap.astype("f"),
            )
            print(f"{name} {mode}: {len(e)} selected episodes", flush=True)
    write_table(folder / "episodes.tsv.gz", episodes)
    write_table(folder / "summary.tsv", summary)
    write_table(folder / "hard20.tsv", challenge)
    write_table(folder / "forecast_errors.tsv", errors)
    mini_fields = [
        "scene",
        "direction",
        "method",
        "policy",
        "query",
        "first",
        "second",
        "absent_outcome",
        "absent_step",
        "absent_m",
        "committed_second",
    ]
    for g in ("present4", "present3"):
        mini_fields.extend(
            g + "_" + k
            for k in (
                "same_prefix",
                "same_prefix_answer",
                "same_prefix_step",
                "same_prefix_m",
                "own_policy",
                "own_m",
                "committed_plan",
            )
        )
    write_table(folder / "mini_pairs.tsv", mini, mini_fields)
    report(folder / "report.md", summary, challenge, mini)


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
    parser.add_argument(
        "--forks", type=Path, default=Path("out/experiment8_two_step_forks_ha0tbioi")
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parent
    cfg = read_json(repo / "configs/scene07_osnet_memory_v1.json")
    gate = frozen_gate(args.baseline)
    meta = read_json(args.forks / "run.json")
    episodes_file = args.baseline / "episodes.tsv.gz"
    if (
        meta["status"] != "complete"
        or meta["budget_m"] != 28
        or meta["calibration_sha256"] != CALIBRATION_SHA
        or meta["cache_manifest_sha256"] != CACHE_SHA
        or meta["uniform_run_sha256"] != UNIFORM_RUN
        or meta["episodes_sha256"] != sha(episodes_file)
    ):
        raise ValueError("incompatible two-step fork archive")
    scenes = load_inputs(args.data, args.cache, args.direction_run, cfg, "osnet")
    menus = {s: Menu.from_scene(scenes[s], args.forks / "raw" / f"{s}.npz") for s in SCENES}
    samples = read_json(args.cache / "features.json")["observations"]
    val = ("scene_07", "scene_01")
    diagnostic = {s: with_truth(scenes[s], s, args.data, samples) for s in val}
    hard = {s: hard_queries(args.forks / "raw" / f"{s}.npz") for s in val}
    if [len(hard[s]) for s in val] != [10, 10]:
        raise ValueError("expected the locked 10+10 pred/pred challenge")
    records = load_formal_episodes(episodes_file)
    active25 = {
        q
        for q, t in zip(scenes["scene_01"].queries, scenes["scene_01"].truth, strict=True)
        if scenes["scene_01"].labels[t] in "BC"
        and records["scene_01", "active_weighted", 0, q, "absent"]["outcome"] == "insufficient"
    }
    if len(active25) != 34:
        raise ValueError("expected the published 34 Mini absent abstentions")
    print(
        "Menus:",
        {s: len(m.paths) for s, m in menus.items()},
        "challenge:",
        {s: len(hard[s]) for s in val},
    )
    if args.plan_only:
        return
    folder = output_folder(args.out, "experiment8_route_predictors_")
    info = dict(
        status="running",
        cache_manifest_sha256=CACHE_SHA,
        uniform_run_sha256=UNIFORM_RUN,
        calibration_sha256=CALIBRATION_SHA,
        forks_sha256=sha(args.forks / "run.json"),
        raw_sha256={s: sha(args.forks / "raw" / f"{s}.npz") for s in SCENES},
        sources={
            p.name: sha(p)
            for p in [Path(__file__), *sorted((repo / "dinoexp").glob("forecast_*.py"))]
        },
    )
    write_json(folder / "run.json", info)
    print("Output:", folder, flush=True)
    try:
        run(scenes, diagnostic, menus, gate, args.forks, folder, hard, active25)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(folder / "run.json", dict(info, status="complete"))
    print("Report:", folder / "report.md", flush=True)


if __name__ == "__main__":
    main()
