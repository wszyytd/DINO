"""Cross-fit the frozen evidence head on 03/04/05 and diagnose its 0.85 upper tail."""

import argparse
import csv
import gzip
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dinoexp.direction_protocol import TRAIN
from dinoexp.forecast_models import BINS, Ridge, fit
from dinoexp.forecast_policy import MODES, ReplayPlanner
from dinoexp.forecast_results import hard_queries, scene_results, selected
from dinoexp.forecast_tail import (
    calibration_summary,
    diagnose,
    geometry_choices,
    geometry_results,
    rank_summary,
)
from dinoexp.forecast_views import (
    Menu,
    Photos,
    audit_oracle,
    galleries,
    read_state,
    revealed_outcomes,
    with_truth,
)
from dinoexp.online_stopping_replay import CACHE_SHA, UNIFORM_RUN, load_inputs
from dinoexp.region_ab_data import read_json, sha, write_json
from dinoexp.two_step_fork_report import load_formal_episodes
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_route_predictors import write_table
from run_experiment8_two_step_forks import CALIBRATION_SHA, frozen_gate


def report(path, ranks, calib, totals):
    lines = [
        "# 训练场留一折两步上尾诊断",
        "",
        "各场由其余两场拟合。统一使用 true/true 方向和规则 C 的 2% 工作点。",
        "每对路线来自同题、不同首机位，首段与全程各相差至多 1 米。两条路线均须在第一眼后仍未决。",
        "胜率仅计标签不同的路线对，并列计半胜。先按题求胜率，再等权平均。三种候选库共享参考题。",
        "",
        "## 上尾与均值的排序胜率",
        "",
        "target_cross 用真车自身的预测排序真实匹配分是否达到 0.85，只作诊断。"
        "correct_commit 用可见候选的最高预测值排序最终是否认对真车。",
        "",
        "|场景|候选库|标签|有效题 / 全题|有效路线对|上尾|均值|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in ranks:
        rates = ["—" if r[k] is None else f"{r[k]:.3f}" for k in ("tail_win", "mean_win")]
        lines.append(
            f"|{r['scene']}|{r['gallery']}|{r['event']}|{r['informative']} / "
            f"{r['queries']}|{r['pairs']}|{rates[0]}|{rates[1]}|"
        )
    lines += [
        "",
        "## 相似替身的上尾",
        "",
        "下表为三车缺席且参考对象为双胞胎之一时，另一辆双胞胎在所有可达第二观察端点的表现。"
        "预测与实际均按候选读数加权。",
        "",
        "|场景|参考题|候选读数|平均上尾概率|实际跨线率|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in calib:
        if r["gallery"] == "absent3" and r["role"] == "twin":
            lines.append(
                f"|{r['scene']}|{r['queries']}|{r['reads']}|{r['mean_tail']:.3%}|"
                f"{r['actual_rate']:.3%}|"
            )
    lines += [
        "",
        "## 两步开环几何对照",
        "",
        "geometry 是冻结几何规划器。uniform_gain 和 weighted_gain 共用逐车角缺口缩减公式，"
        "分别使用可见候选等权和高空首帧匹配分的 softmax 权重（温度 0.1）。",
        "",
        "|场景|候选库|方法|正确|误判|未决|平均米数|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in totals:
        lines.append(
            f"|{r['scene']}|{r['gallery']}|{r['method']}|{r['correct']}|{r['wrong']}|"
            f"{r['undecided']}|{r['meters']:.2f}|"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def run(scenes, menus, gate, forks, folder):
    if set(scenes) != set(TRAIN) or set(menus) != set(TRAIN):
        raise ValueError("expected only the three training scenes")
    ranks, calib, episodes, totals = [], [], [], []
    for name in TRAIN:
        training = {s: scene for s, scene in scenes.items() if s != name}
        print(f"{name}: fitting on {', '.join(training)}", flush=True)
        heads = fit(training, {s: menus[s] for s in training})
        scene, menu = scenes[name], menus[name]
        ep = galleries(scene.truth, len(scene.labels))
        photos = Photos(scene, "truth")
        planner = ReplayPlanner(photos, menu, ep, gate, heads)
        plain = planner.run((0.2, 1.0), [("geometry", "open")])["geometry", "open"]
        root, public, starts, pred, _ = planner.prefix(None, carriers=("evidence", "geometry"))
        choices = {"geometry": plain}
        choices.update(geometry_choices(menu, ep, *read_state(root, public), pred["geometry"].gap))
        f = pred["evidence"]
        np.savez_compressed(
            folder / f"{name}_held_root.npz",
            paths=[(a, -1) for a in starts] + menu.paths,
            frames=scene.frames,
            queries=scene.queries,
            labels=scene.labels,
            bins=BINS,
            probabilities=f.probabilities,
            gap=f.gap,
        )
        # All root forecasts and route choices are fixed before revealing held-out endpoints.
        actual = revealed_outcomes(photos, menu, ep, gate)
        audit_oracle(actual, menu, forks / "raw" / f"{name}.npz", len(scene.queries))
        r, c = diagnose(scene, name, menu, ep, f, actual, gate.tau_s)
        e, t = geometry_results(scene, name, ep, menu, actual, choices)
        ranks.extend(r)
        calib.extend(c)
        episodes.extend(e)
        totals.extend(t)
    summary, reliability = rank_summary(ranks), calibration_summary(calib)
    for file, rows in (
        ("ranking_by_query.tsv", ranks),
        ("ranking.tsv", summary),
        ("calibration_by_query.tsv", calib),
        ("calibration.tsv", reliability),
        ("geometry_episodes.tsv.gz", episodes),
        ("geometry.tsv", totals),
    ):
        write_table(folder / file, rows)
    report(folder / "report.md", summary, reliability, totals)


def load_frozen_evidence(original):
    with np.load(original / "heads.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["bins"], BINS)
        head = Ridge(z["evidence_proj"].shape[0], len(BINS) + 1)
        head.coef, head.bias, head.proj = (z["evidence_" + k] for k in ("coef", "bias", "proj"))
        return SimpleNamespace(basis=z["basis"], evidence=head)


def frozen_evaluation(archive, gate, args, folder):
    original = args.frozen_eval
    if read_json(original / "run.json")["forks_sha256"] != sha(args.forks / "run.json"):
        raise ValueError("published predictor menu mismatch")
    setting = read_json(original / "calibration.json")["selected"]
    setting = (setting["geometry_weight"], setting["uncertainty_penalty"])
    heads = load_frozen_evidence(original)
    formal = load_formal_episodes(args.baseline / "episodes.tsv.gz")
    samples = read_json(args.cache / "features.json")["observations"]
    episodes, summary, hardrows, mini = [], [], [], []
    cross, val_ranks = [], []
    for name in ("scene_07", "scene_01"):
        scene = archive[name]
        raw = args.forks / "raw" / (name + ".npz")
        menu = Menu.from_scene(scene, raw)
        hard = hard_queries(raw)
        active25 = {
            q
            for q, t in zip(scene.queries, scene.truth, strict=True)
            if name == "scene_01"
            and scene.labels[t] in "BC"
            and formal[name, "active_weighted", 0, q, "absent"]["outcome"] == "insufficient"
        }
        if len(hard) != 10 or (name == "scene_01" and len(active25) != 34):
            raise ValueError("challenge cohort differs from frozen run")
        plans, reveals = {}, {}
        for direction, photos in (
            ("pred/pred", Photos(scene, "uniform")),
            ("true/true", Photos(with_truth(scene, name, args.data, samples), "truth")),
        ):
            ep = galleries(scene.truth, len(scene.labels))
            planner = ReplayPlanner(photos, menu, ep, gate, heads)
            modes = [("evidence", p) for p in MODES]
            choices = planner.run(setting, modes + [("geometry", p) for p in MODES])
            tail = planner.run(setting, modes, evidence_tail=True)
            choices.update({("evidence_tail", p): ch for (_, p), ch in tail.items()})
            root, pub, _, pred, _ = planner.prefix(None, carriers=("evidence", "geometry"))
            weighted = geometry_choices(menu, ep, *read_state(root, pub), pred["geometry"].gap)
            choices.update({(m, "open"): ch for m, ch in weighted.items()})
            actual = revealed_outcomes(photos, menu, ep, gate)
            plans[direction] = choices["evidence_tail", "open"]
            reveals[direction] = actual
            r, _ = diagnose(scene, name, menu, ep, pred["evidence"], actual, gate.tau_s)
            val_ranks.extend(dict(direction=direction, **item) for item in rank_summary(r))
            if direction == "pred/pred":
                audit_oracle(actual, menu, raw, len(scene.queries))
            e, s, h, m = scene_results(
                name, direction, scene, menu, ep, actual, choices, hard, active25
            )
            episodes.extend(e)
            summary.extend(s)
            hardrows.extend(h)
            mini.extend(m)
        # Open-loop route indices can be replayed against either readout with the
        # destination gate's own first-stop time. A closed-loop suffix cannot.
        n = len(scene.queries)
        hard_mask = np.array([q in hard for q in scene.queries])
        for plan_dir, ch in plans.items():
            for read_dir, actual in reveals.items():
                answer, _, _ = selected(actual, menu, ch)
                good = actual.final[:, :n] == scene.truth
                viable = np.array(
                    [
                        good[menu.first == menu.first[route], j].any()
                        for j, route in enumerate(ch.route[:n])
                    ]
                )
                cross.append(
                    dict(
                        scene=name,
                        plan_direction=plan_dir,
                        read_direction=read_dir,
                        hard_n=int(hard_mask.sum()),
                        hard_viable=int((viable & hard_mask).sum()),
                        hard_correct=int(((answer[:n] == scene.truth) & hard_mask).sum()),
                        present4_correct=int((answer[:n] == scene.truth).sum()),
                    )
                )

    # Cross-check every frozen control's decision and visited stations against the published run.
    def key(r):
        return tuple(r[k] for k in ("scene", "direction", "query", "gallery", "method", "policy"))

    def result(r):
        return tuple(r[k] for k in ("outcome", "first", "second"))

    with gzip.open(original / "episodes.tsv.gz", "rt", encoding="utf8") as f:
        expected = {
            key(r): result(r)
            for r in csv.DictReader(f, delimiter="\t")
            if r["method"] in ("geometry", "evidence")
        }
    reproduced = {key(r): result(r) for r in episodes if r["method"] in ("geometry", "evidence")}
    if expected != reproduced:
        raise ValueError("frozen control route/outcome mismatch")
    write_table(folder / "validation_episodes.tsv.gz", episodes)
    write_table(folder / "validation_summary.tsv", summary)
    write_table(folder / "validation_hard20.tsv", hardrows)
    write_table(folder / "validation_tail_ranking.tsv", val_ranks)
    write_table(folder / "validation_cross_readout.tsv", cross)
    with (original / "mini_pairs.tsv").open(encoding="utf8") as f:
        fields = next(csv.reader(f, delimiter="\t"))
    write_table(folder / "validation_mini.tsv", mini, fields)
    with (folder / "report.md").open("a", encoding="utf8") as f:
        f.write(
            "\n## 冻结验证场\n\n"
            "确认项取可见候选的最高「上尾质量 × 原角度软门」，保留原拒识项、几何项、时域折扣和实际停机。"
            "两场共享 137 道参考题、三种候选库。下表为 pred/pred。\n\n"
            "|方法|执行|四车在库正确|三车缺席正确|三车在库正确|合计误判|20 题可行首步 / 认对|\n"
            "|---|---|---:|---:|---:|---:|---:|\n"
        )
        for method, policy in sorted({(r["method"], r["policy"]) for r in summary}):
            rows = [
                r
                for r in summary
                if (r["method"], r["policy"], r["direction"], r["subset"])
                == (method, policy, "pred/pred", "all")
            ]
            cells = [
                sum(r["correct"] for r in rows if r["gallery"] == g)
                for g in ("present4", "absent3", "present3")
            ]
            hard = [
                r
                for r in hardrows
                if (r["method"], r["policy"], r["direction"]) == (method, policy, "pred/pred")
            ]
            f.write(
                f"|{method}|{policy}|{cells[0]}|{cells[1]}|{cells[2]}|{sum(r['wrong'] for r in rows)}|"
                f"{sum(r['chosen_viable_first'] or 0 for r in hard)} / {sum(r['chosen_route_correct'] for r in hard)}|\n"
            )
        f.write(
            "\n## 固定上尾开环路线后交叉替换读出方向\n\n"
            "各格使用同一批 20 道题。选路与读出可分别取预测方向或真值；"
            "读出端沿选定路线执行本格的首次停机。\n\n"
            "|选路方向|读出方向|20 题可行首步|20 题认对|137 题四车在库认对|\n"
            "|---|---|---:|---:|---:|\n"
        )
        for plan, read in sorted({(r["plan_direction"], r["read_direction"]) for r in cross}):
            rows = [r for r in cross if (r["plan_direction"], r["read_direction"]) == (plan, read)]
            counts = [
                sum(r[k] for r in rows) for k in ("hard_viable", "hard_correct", "present4_correct")
            ]
            f.write(
                f"|{plan.split('/')[0]}|{read.split('/')[0]}|{counts[0]}|{counts[1]}|{counts[2]}|\n"
            )


def main():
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
    parser.add_argument(
        "--frozen-eval",
        type=Path,
        metavar="PREDICTOR_RUN",
        help="also apply the fixed tail score on 07/01 using these published heads",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    gate = frozen_gate(args.baseline)
    meta = read_json(args.forks / "run.json")
    if (
        meta["status"] != "complete"
        or meta["budget_m"] != 28
        or meta["cache_manifest_sha256"] != CACHE_SHA
        or meta["uniform_run_sha256"] != UNIFORM_RUN
        or meta["calibration_sha256"] != CALIBRATION_SHA
    ):
        raise ValueError("incompatible fork archive")
    cfg = read_json(repo / "configs/scene07_osnet_memory_v1.json")
    archive = load_inputs(args.data, args.cache, args.direction_run, cfg, "osnet")
    scenes = {s: archive[s] for s in TRAIN}
    menus = {s: Menu.from_scene(scenes[s], args.forks / "raw" / f"{s}.npz") for s in TRAIN}
    folder = output_folder(args.out, "experiment8_tail_diagnostic_")
    print("Output:", folder, flush=True)
    info = dict(
        train=list(TRAIN),
        direction="true/true",
        threshold=gate.tau_s,
        cache_manifest_sha256=CACHE_SHA,
        gate_sha256=CALIBRATION_SHA,
        forks_sha256=sha(args.forks / "run.json"),
        raw_sha256={s: sha(args.forks / "raw" / f"{s}.npz") for s in TRAIN},
        sources={
            p.name: sha(p)
            for p in (Path(__file__), *sorted((repo / "dinoexp").glob("forecast_*.py")))
        },
    )
    if args.frozen_eval:
        info["validation_inputs"] = {
            f: sha(args.frozen_eval / f) for f in ("heads.npz", "calibration.json", "run.json")
        }
    write_json(folder / "run.json", dict(info, status="running"))
    try:
        run(scenes, menus, gate, args.forks, folder)
        if args.frozen_eval:
            frozen_evaluation(archive, gate, args, folder)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(folder / "run.json", dict(info, status="complete"))
    print("Report:", folder / "report.md")


if __name__ == "__main__":
    main()
