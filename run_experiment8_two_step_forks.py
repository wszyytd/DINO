"""From descent_000, reveal every ordered two-move suffix within 28 m using the frozen C/2% gate."""

import argparse
import csv
from dataclasses import asdict
import gzip
from pathlib import Path

from dinoexp.online_stopping_replay import (
    CACHE_SHA,
    DATA_SHA,
    FRAME_SHA,
    SCENES,
    UNIFORM_RUN,
    load_inputs,
)
from dinoexp.online_stopping_report import tsv
from dinoexp.online_stopping_rules import Gate
from dinoexp.region_ab_data import read_json, sha, write_json
from dinoexp.two_step_fork_report import PAIR_FIELDS, load_formal_episodes, write_scene
from dinoexp.two_step_forks import BUDGET_M, MATCH_M, replay_forks, route_tree
from run_experiment8_readout_benchmark import output_folder


CALIBRATION_SHA = "2463fd7fc9f90c03e6fc8b0d8a837143c26af13f3e6fdb45e8d347b6dd4623e2"


def frozen_gate(baseline):
    path = baseline / "calibration.json"
    if sha(path) != CALIBRATION_SHA:
        raise ValueError("expected the published mw_iponb calibration.json")
    (gate,) = [
        op["gate"]
        for op in read_json(path)["operating_points"]
        if op["cap"] == 0.02 and op["gate"]["rule"] == "C"
    ]
    return Gate(**gate)


def write_report(folder, summary, mini, n_hard):
    lines = [
        "# 两步分岔的事后上限",
        "",
        "高空首帧之后最多再看两眼。每条路线的计划总长 ≤28 米，两段均为机位间三维直线距离。"
        "每眼只用真实观测更新，首次触发规则 C 即停。缺席指候选库缺席。",
        "",
        "表中“能正确”指该题至少有一路正确停机。首帧已停单列，其余成绩以首帧未决回合为分母。"
        "“匹配可变”要求两路首机位不同、第一段与总长均相差 ≤1 米，且正确／误判／未决类别有变化。"
        "“第二眼分开”进一步要求两路第一眼后都未决。",
        "",
        "|场景|子集|候选库|完整路线|首帧已停|可分岔回合|一眼能正确|两眼能正确|匹配可变|第二眼分开|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"|{r['scene']}|{r['cohort']}|{r['gallery']}|{r['n_routes']}|"
            f"{r['root_correct'] + r['root_wrong']}|{r['n_live']}|{r['correct_h1']}|"
            f"{r['correct_h2']}|{r['matched_different']}|{r['matched_split_second']}|"
        )
    lines += [
        "",
        "## scene_01 灰色 Mini 配对",
        "",
        f"正式主动路线在第 25 步仍未决的 {n_hard} 道 B/C 缺席题中，有 **{mini['queries']}** 道"
        f"至少可以用一条路线正确拒识，共 {mini['routes']} 个题目与计划路线组合。"
        f"同题在库时，至少一路认对的有 {mini['any_paired_correct']} 道，至少一路仍未决的有 "
        f"{mini['any_paired_insufficient']} 道，至少一路误判的有 {mini['any_paired_error']} 道。"
        f"三个集合允许重叠。所有救回路线都导致在库误判的有 {mini['only_paired_errors']} 道。",
        "",
        "- [Mini 救回路线与在库结局](mini_rescues.tsv) 每个有序计划一行。若提前停机，"
        "不同计划可共享实际访问前缀。两个回合各自记录答案、最后一步、实际机位与米数。",
        "- [全部路线配对](paired_routes.tsv.gz) 包含五场全部题目和路线，包括原主动路线已正确拒识的题。",
        "- [分母与上限](summary.tsv) 包含全菜单及米数匹配的变化机会、两条既有基线在同一预算和"
        "时域内的实得成绩，以及相对每条基线可额外做对或由误判转未决的题数。",
        "- [逐前缀证据](raw/) 每场一份 NPZ。节点沿 parent 回溯，frame 为机位索引，step 从 1 起算。"
        "scores 与 gap_degrees 按节点、回合、A–D 排列。全 NaN 表示该回合已在祖先停机；"
        "缺席车在活跃行中为负无穷分和正无穷角。end_nodes 保存实际最后访问节点，"
        "predictions 中 -1 为未决、-2 为缺席、非负值为候选编号。",
        "",
        "已逐题核对五场 18 个归档环绕起点在相同时域内的首次决定。"
        "事后择优使用隐藏帧和答案，仅用于估计离散机位上的选择机会。",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")


def evaluate(scenes, trees, gate, records, folder):
    (folder / "raw").mkdir()
    summary = []
    with (
        gzip.open(folder / "paired_routes.tsv.gz", "wt", encoding="utf8", newline="") as full,
        (folder / "mini_rescues.tsv").open("w", encoding="utf8", newline="") as filtered,
    ):
        pairs, rescues = [csv.DictWriter(f, PAIR_FIELDS, delimiter="\t") for f in (full, filtered)]
        pairs.writeheader()
        rescues.writeheader()
        for name in SCENES:
            replay = replay_forks(name, scenes[name], trees[name], gate)
            rows, stats = write_scene(folder, scenes[name], replay, records, pairs, rescues)
            summary.extend(rows)
            if name == "scene_01":
                mini = stats
            print(f"{name}: {len(replay.leaves)} routes checked", flush=True)
    tsv(folder / "summary.tsv", summary)
    n_hard = sum(
        records["scene_01", "active_weighted", 0, q, "absent"]["outcome"] == "insufficient"
        for q, c in zip(scenes["scene_01"].queries, scenes["scene_01"].truth, strict=True)
        if scenes["scene_01"].labels[c] in ("B", "C")
    )
    write_report(folder, summary, mini, n_hard)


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
        "--out", type=Path, help="new output directory (default: unique directory in out/)"
    )
    parser.add_argument(
        "--plan-only", action="store_true", help="verify inputs and enumerate geometry"
    )
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    config = read_json(root / "configs/scene07_osnet_memory_v1.json")
    gate = frozen_gate(args.baseline)
    scenes = load_inputs(args.data, args.cache, args.direction_run, config, "osnet")
    episodes = args.baseline / "episodes.tsv.gz"
    records = load_formal_episodes(episodes)
    trees = {name: route_tree(scene.xyz) for name, scene in scenes.items()}
    for name, nodes in trees.items():
        print(
            f"{name}: {len(scenes[name].queries)} paired queries, "
            f"{sum(n.step == 3 for n in nodes)} routes within {BUDGET_M:g} m"
        )
    if args.plan_only:
        return
    folder = output_folder(args.out, "experiment8_two_step_forks_")
    print(f"Output: {folder}", flush=True)
    info = dict(
        status="running",
        gate=asdict(gate),
        cap=0.02,
        budget_m=BUDGET_M,
        match_tolerance_m=MATCH_M,
        cache=str(args.cache),
        cache_manifest_sha256=CACHE_SHA,
        encoder="osnet",
        writer="3d_fuse@8",
        reader="max_cosine",
        dataset_sha256=DATA_SHA,
        frames_sha256=FRAME_SHA,
        uniform_run_sha256=UNIFORM_RUN,
        baseline=str(args.baseline),
        calibration_sha256=CALIBRATION_SHA,
        episodes_sha256=sha(episodes),
        sources={
            p.name: sha(p)
            for p in [
                Path(__file__),
                root / "dinoexp/two_step_forks.py",
                root / "dinoexp/two_step_fork_report.py",
            ]
        },
    )
    write_json(folder / "run.json", info)
    try:
        evaluate(scenes, trees, gate, records, folder)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(folder / "run.json", dict(info, status="complete"))
    print(f"Report: {folder / 'report.md'}")


if __name__ == "__main__":
    main()
