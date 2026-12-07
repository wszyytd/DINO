"""Frozen soft-confirmation experiment on clean847, with scene-isolated calibration."""

import argparse
import csv
import gzip
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dinoexp.confirm_cal_oof import diagnose, summaries
from dinoexp.confirm_cal_training import SPECS, examples, fit, fold_names, select_fold
from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import LAYOUTS
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_report import table
from dinoexp.evidence_world_checks import frozen_baselines
from dinoexp.evidence_world_closed import Models, episode
from dinoexp.evidence_world_confirm_cal import SoftPlanner
from dinoexp.evidence_world_data import Evaluator
from dinoexp.evidence_world_experiment import collect
from dinoexp.evidence_world_heads import DirectHead, belief_examples, fit_belief
from dinoexp.evidence_world_model import fit_world
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_dispersed_planning import TEST
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_world_frozen_audit import SOURCE, prepare as frozen_inputs

AUDIT = "experiment8_world_frozen_audit_4y6o7fn2"
HASHES = {
    "prefixes_b.tsv.gz": "b19e464530821b5f903fa7be28f8b601ab520ed357de74a292d27b0715459368",
    "pairs_a.tsv.gz": "cb76019031ee73a9d61d1c878e2f5bb88b0b5680af0fd4e0a300059af2db910f",
}
B_SHA = "cde56d7cc5054c704f4f6dfdca6effa4398e95d971c8d9a19de15325ca6d9ef9"


def preflight(args):
    audit = args.out_root / AUDIT
    wm = args.out_root / SOURCE
    if read_json(audit / "run.json")["status"] != "complete":
        raise ValueError("incomplete published prefix audit")
    for filename, digest in HASHES.items():
        if sha(audit / filename) != digest:
            raise ValueError(f"changed audit input: {filename}")
    if sha(wm / "episodes_task_b.tsv.gz") != B_SHA:
        raise ValueError("changed task B archive")
    (scenes, offsets, gate, threshold, models, _, mini), base = frozen_inputs(
        SimpleNamespace(**vars(args), part="both")
    )
    original = read_json(wm / "calibration.json")
    saved = torch.load(wm / "models.pt", map_location="cpu", weights_only=True)
    for attr in ("direct_a", "direct_b"):
        head = DirectHead()
        head.load_state_dict(saved[attr], strict=True)
        setattr(models, attr, head.eval().requires_grad_(False))
    if (
        models.setting != ("ratio", 10.0)
        or float(models.belief.temperature) != 1.5
        or (gate.rule, gate.tau_s, gate.tau_m, gate.theta_max, gate.tau_abs, gate.theta_abs)
        != ("C", 0.85, 0, 60, 0.55, 45)
        or (threshold.theta, threshold.low, threshold.drop) != (45, 0.50, 0.15)
        or original["bad_weight"] != 2
        or original["shrink_or_progress_weight"] != 0.25
    ):
        raise ValueError("formal operating point mismatch")
    _, _, _, old14 = frozen_baselines(args.out_root)
    with gzip.open(audit / "prefixes_b.tsv.gz", "rt", encoding="utf8") as stream:
        prefixes = list(csv.DictReader(stream, delimiter="\t"))
    if {r["scene"] for r in prefixes} != set(TRAIN) or len(prefixes) != 7546:
        raise ValueError("unexpected opportunity prefix inventory")
    with gzip.open(audit / "pairs_a.tsv.gz", "rt", encoding="utf8") as stream:
        cohort = sum(
            r["gallery"] == "present3"
            and int(r["replayed"])
            and r["near_route"].split("@", 1)[0] == r["query"].rsplit(":", 1)[-1]
            and int(r["near_crosses"]) > 0
            for r in csv.DictReader(stream, delimiter="\t")
        )
    if cohort != 363:
        raise ValueError("unexpected leave-target cohort")
    manifest = dict(
        source=SOURCE,
        audit=AUDIT,
        artifacts=base["verified_sha256"] | HASHES | {"episodes_task_b.tsv.gz": B_SHA},
        test=list(TEST),
        train=list(TRAIN),
        mode="pred/pred",
        planned_new_episodes_per_task=19728,
        prefixes=len(prefixes),
        counterfactuals=cohort,
        fold_temp=1.5,
        gate=base["gate"],
        shortlist=base["threshold"],
        setting=models.setting,
        jobs=args.jobs,
    )
    return scenes, offsets, gate, threshold, models, mini, old14, original, prefixes, manifest


def map_jobs(function, specs, jobs):
    if jobs == 1:
        yield from map(function, specs)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            yield from pool.map(function, specs, chunksize=1)


def training_block(spec):
    name, a, offset, models, gate, threshold = spec
    torch.set_num_threads(1)
    if name not in TRAIN:
        raise ValueError("evaluation scene in fitting")
    blocks, inventory = examples(Replay(name, a, offset), models, gate, threshold)
    return name, blocks, inventory


def sample_all(names, scenes, offsets, models, gate, t, jobs):
    blocks, inventory = {}, {}
    specs = [(s, scenes[s], offsets[s], models, gate, t) for s in names]
    for s, b, i in map_jobs(training_block, specs, min(jobs, len(names))):
        blocks[s], inventory[s] = b, i
    return blocks, inventory


def make_fold(by_scene, held, original, setting):
    names = fold_names(held)
    data = [s for name in names for s in by_scene[name]]
    recorded = next(r for r in original["folds"] if r["held"] == held)
    if (
        {s.group[0] for s in data} != set(names)
        or set(recorded["fit"]) != set(names)
        or len(data) != recorded["n_fit"]
        or len(by_scene[held]) != recorded["n_held"]
    ):
        raise ValueError("fold training population differs from 626syhml")
    seed, epochs = original["training_seed"], original["epochs"]
    world = fit_world(data, epochs=epochs, seed=seed)
    belief = fit_belief(
        [v for name in names for v in belief_examples(by_scene[name])], seed, epochs
    )
    belief.temperature.fill_(1.5)
    return Models(
        world.eval().requires_grad_(False),
        belief.eval().requires_grad_(False),
        None,
        None,
        None,
        setting,
    )


def train_stage(scenes, offsets, gate, t, models, original, jobs, folder):
    train = {s: scenes[s] for s in TRAIN}
    by_scene = collect(train, offsets, gate, t)
    diagnostics, outer_models, outer_cals = [], {}, {}
    for held in TRAIN:
        print("Reconstructing isolated fold:", held, flush=True)
        fold = make_fold(by_scene, held, original, models.setting)
        outer_models[held] = fold
        blocks, inventory = sample_all(TRAIN, train, offsets, fold, gate, t, jobs)
        outer_cals[held], info = select_fold(blocks, held)
        diagnostics.append(dict(**info, sampling=inventory, calibrator=outer_cals[held].record()))
        del blocks
    del by_scene
    means = np.mean([d["outer"] for d in diagnostics], axis=0)
    ix = min(range(len(SPECS)), key=lambda j: (*means[j], j))
    blocks, inventory = sample_all(TRAIN, train, offsets, models, gate, t, jobs)
    final = fit(blocks, TRAIN, SPECS[ix])
    calibration = dict(
        candidates=SPECS,
        model_selection="scene macro binary NLL, Brier tiebreak",
        fold_selection="inner two-scene calibration CV; held scene unseen by its calibration and encoder",
        validation_scores=means.tolist(),
        outer=diagnostics,
        final_selected=ix,
        final=final.record(),
        final_sampling=inventory,
        temperature=1.5,
        seed=original["training_seed"],
        fold_epochs=original["epochs"],
        cal_epochs=24,
        sampling="six per route-length and same/cross-car stratum, inverse-inclusion weighting; first-passage labels and differentiable two-look survival",
    )
    write_json(folder / "calibration.json", calibration)
    return outer_models, outer_cals, final, calibration


def audit_work(spec):
    name, a, offset, models, cal, gate, t, entries = spec
    torch.set_num_threads(1)
    rows, dist = diagnose(Replay(name, a, offset), entries, models, cal, gate, t)
    return name, rows, dist


def oof_stage(scenes, offsets, folds, cals, gate, t, prefixes, jobs, folder):
    groups = defaultdict(list)
    for r in prefixes:
        groups[r["scene"], r["query"]].append(r)
    specs = [
        (s, scenes[s], offsets[s], folds[s], cals[s], gate, t, entries)
        for (s, _), entries in sorted(groups.items())
    ]
    rows, dist = [], defaultdict(list)
    for i, (s, p, d) in enumerate(map_jobs(audit_work, specs, jobs), 1):
        rows.extend(p)
        for key, values in d.items():
            dist[s, key].append(values)
        if i % 20 == 0:
            print(f"OOF queries {i}/{len(specs)}", flush=True)
    summary, risk = summaries(rows, dist)
    table(folder / "stage1_oof_prefixes.tsv.gz", rows)
    table(folder / "stage1_oof_audit.tsv", summary)
    table(folder / "stage1_probability_groups.tsv", risk)
    return summary, risk


def evaluate_work(spec):
    name, a, offset, models, cal, gate, t, lo, hi = spec
    if name not in TEST:
        raise ValueError("frozen testing requires 07/01")
    torch.set_num_threads(1)
    sim = Replay(name, a, offset)
    reader = Evaluator(sim)
    rows_a, rows_b = [], []
    cases = (c for c in sim.cases(range(len(LAYOUTS))) if lo <= c.q < hi)
    for _, group in groupby(cases, key=lambda c: (c.q, c.gallery, c.kept)):
        planner = SoftPlanner(models, cal, gate, t)
        for c in group:
            for task, methods, dest in (
                ("A", ("wm_2step_soft", "wm_2step_soft_near_first"), rows_a),
                ("B", ("wm_1step_soft", "wm_2step_soft"), rows_b),
            ):
                for method in methods:
                    row, _ = episode(reader, c, planner, method, task)
                    dest.append(row)
    return rows_a, rows_b


def append_calibration(folder, cal, stage, risk):
    lines = [
        "",
        "## 校准与替身风险",
        "",
        "三折均按原配置重建 world、belief；正式测试始终加载原两头。前缀固定在已发表轨迹上，仅用于同状态比较。各外折的校准模型在另外两场内部选择。固定 1.5 温度沿用原实验。",
        "",
        "|留出场|外折所用（宽度，L2）|留出 NLL|留出 Brier|",
        "|---|---|---:|---:|",
    ]
    for d in cal["outer"]:
        i = d["selected"]
        nll, brier = d["outer"][i]
        lines.append(f"|{d['held']}|{SPECS[i]}|{nll:.5f}|{brier:.5f}|")
    lines += [
        "",
        "同折软硬对照使用相同世界模型、门控和动作菜单。首步差为 soft − 同折 hard，95% 区间在场内按参考题成组重抽样，百分数单位为百分点。原档使用最终合训权重。",
        "",
        "|机会范围|首步差及区间（百分点）|整条成功：软 / 同折硬 / 原档|最佳成功名次：软 / 同折硬 / 原档|全零：成功 / 全菜单（原档）|",
        "|---|---:|---|---|---|",
    ]
    for r in stage:
        if r["group"] == "all":
            lines.append(
                f"|{r['subset']}|{100 * (r['soft_first'] - r['hard_first']):+.2f} [{100 * r['first_delta_ci_lo']:+.2f}, {100 * r['first_delta_ci_hi']:+.2f}]|{r['soft_suffix']:.2%} / {r['hard_suffix']:.2%} / {r['archived_suffix']:.2%}|{r['soft_rank_median']:.1f} / {r['hard_rank_median']:.1f} / {r['archived_rank_median']:.1f}|{r['archived_all_zero']:.2%} / {r['archived_menu_zero']:.2%}|"
            )
    lines += [
        "",
        "概率按全部合法菜单统计。成功和访真未确认路线用真车累计确认概率；仅访问替身且未确认真车的路线用实际访问替身中最大的累计确认概率。首次真实停机之后的访问不参与分组。高概率界线预定为 0.5。",
        "",
        "|场景|类别|路线数|均值|中位数|P95|高概率率|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in risk:
        lines.append(
            f"|{r['group']}|{r['category']}|{r['n']}|{r['mean']:.5f}|{r['median']:.5f}|{r['p95']:.5f}|{r['high_rate']:.3%}|"
        )
    lines += [
        "",
        "|场景|机会前缀|有可配对路线的前缀数|同前缀 AUC（前缀等权）|配对等权胜率|",
        "|---|---|---:|---:|---:|",
    ]
    for r in stage:
        lines.append(
            f"|{r['group']}|{r['subset']}|{r['auc_prefixes']}|{r['auc_macro']:.4f}|{r['auc_pair_weighted']:.4f}|"
        )
    lines += [
        "",
        "完整菜单上的候选二元 NLL / Brier 使用路线首次停机的累计概率。替身假阳性率的分母为实际访问、真实规则未确认该替身的路线与候选车配对。",
        "",
        "|场景|NLL|Brier|高概率替身假阳性 / 分母|比率|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in stage:
        if r["subset"] == "within_two":
            lines.append(
                f"|{r['group']}|{r['entire_menu_nll']:.5f}|{r['entire_menu_brier']:.5f}|{r['entire_menu_false_high_n']} / {r['entire_menu_decoy_negatives']}|{r['entire_menu_decoy_false_high_rate']:.3%}|"
            )
    with (folder / "report.md").open("a", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    ap.add_argument("--out-root", type=Path, default=Path("out"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args(argv)
    if args.jobs < 1:
        ap.error("jobs must be positive")
    torch.set_num_threads(1)
    folder = output_folder(args.output, "experiment8_world_confirm_cal_")
    print("Output:", folder, flush=True)
    manifest = {}
    try:
        scenes, offsets, gate, t, models, mini, old, original, prefixes, manifest = preflight(args)
        print("Verified frozen checkpoints, 7,546 fixed prefixes and 363 departures.", flush=True)
        if args.plan_only:
            write_json(folder / "run.json", dict(manifest, status="preflight_complete"))
            return
        from dinoexp.confirm_cal_report import counterfactuals, finish_report

        write_json(folder / "run.json", dict(manifest, status="running"))
        folds, cals, final, calibration = train_stage(
            scenes, offsets, gate, t, models, original, args.jobs, folder
        )
        stage, risk = oof_stage(scenes, offsets, folds, cals, gate, t, prefixes, args.jobs, folder)
        cf = counterfactuals(scenes, offsets, gate, t, args.out_root / AUDIT / "pairs_a.tsv.gz")
        specs = [
            (s, scenes[s], offsets[s], models, final, gate, t, q, q + 1)
            for s in TEST
            for q in range(len(scenes[s].queries))
        ]
        a, b = [], []
        for i, (ra, rb) in enumerate(map_jobs(evaluate_work, specs, args.jobs), 1):
            a.extend(ra)
            b.extend(rb)
            if i % 10 == 0:
                print(f"Frozen queries {i}/{len(specs)}", flush=True)
        if len(a) != 19728 or len(b) != 19728:
            raise ValueError("incomplete frozen evaluation")
        finish_report(folder, args.out_root, scenes, offsets, mini, old, a, b, cf, stage)
        append_calibration(folder, calibration, stage, risk)
        write_json(folder / "run.json", dict(manifest, status="complete"))
        print("Report:", folder / "report.md", flush=True)
    except BaseException as e:
        write_json(folder / "run.json", dict(manifest, status="incomplete", error=repr(e)))
        raise


if __name__ == "__main__":
    main()
