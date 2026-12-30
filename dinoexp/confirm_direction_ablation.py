"""Paired task B replay. Disable only the learned XYZ residual in imagined arrivals."""

from collections import defaultdict
from copy import copy, deepcopy
from statistics import mean

import numpy as np

from .confirm_utility_oof import FourPlanner, GALLERIES
from .confirm_validation import Q
from .confirm_validation_report import cohorts, md_table, paired_query, pct
from .dispersed_report import table
from .evidence_world_report import GROUPS, summarize

OFF = Q + "_no_direction_residual"
METHODS = (Q, OFF)
BOOTSTRAPS = 10000
SEED = 8701


def _zero_residual(module, inputs, raw):
    # WorldModel.branches_for packs each valid arrival as XYZ, log-quality and
    # ten appearance coordinates. Keep the original normalization and fallback.
    if raw.ndim != 2 or raw.shape[1] != 3 * 14:
        raise ValueError("unexpected world arrival format")
    result = raw.reshape(-1, 3, 14).clone()
    result[..., :3] = 0
    return result.reshape_as(raw)


def without_residual(models):
    """Make one private inference copy per worker. Keep the original weights intact."""
    world = models.world
    if world.branches != 4 or world.arrival.out_features != 42 or world.training:
        raise ValueError("expected frozen world with three valid observation branches")
    variant = copy(models)
    variant.world = deepcopy(world)
    # Fires at both depths for every parent. The live writer never calls this head.
    variant.world.arrival.register_forward_hook(_zero_residual)
    return variant


class DirectionPlanner:
    def __init__(self, variants, cal, gate, threshold, r):
        self.gate, self.threshold = gate, threshold
        self.policies = {m: FourPlanner(variants[m], cal, gate, threshold, r) for m in METHODS}

    def pick(self, method, task, menu, pub, state, paths):
        if task != "B" or method not in METHODS:
            raise ValueError("only the task B direction pair is supported")
        return self.policies[method].pick("q_ratio", task, menu, pub, state, paths)


def _fork(on, off):
    """Compare completed visits, ignoring any last incomplete leg."""
    a, b = [x["route"].split(",") if x["route"] else [] for x in (on, off)]
    n = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    return dict(
        shared_visits=n,
        common_prefix=",".join(a[:n]),
        next_on=a[n] if n < len(a) else "",
        next_off=b[n] if n < len(b) else "",
        outcome_on=on["outcome"],
        outcome_off=off["outcome"],
        meters_on=on["meters"],
        meters_off=off["meters"],
    )


def _intervals(part):
    # Resample reference questions, keeping 24 paired layouts together, within scene.
    rng = np.random.default_rng(SEED)
    draws = np.zeros((BOOTSTRAPS, 2))
    for scene in sorted({r["scene"] for r in part}):
        values = np.array(
            [
                [100 * r["correct_net"] / r["n_episodes"], r["saved_capped_m"]]
                for r in part
                if r["scene"] == scene
            ]
        )
        picks = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
        draws += values[picks].sum(axis=1)
    low, high = np.percentile(draws / len(part), [2.5, 97.5], axis=0)
    return dict(
        correct_pp_low=low[0],
        correct_pp_high=high[0],
        saved_capped_m_low=low[1],
        saved_capped_m_high=high[1],
    )


def compare(index, mini, old14):
    on, off = index[Q], index[OFF]
    queries = paired_query("B", Q, OFF, on, off)
    groups = defaultdict(list)
    forks = []
    totals = (
        "gained",
        "lost",
        "correct_net",
        "route_changed",
        "first_changed",
        "outcome_changed",
        "wrong_confirm_net",
        "false_absent_net",
        "false_confirm_net",
    )
    for row in queries:
        s, q, g = row["scene"], row["query"], row["gallery"]
        row.update({key: 0 for key in totals[3:]})
        for i in range(row["n_episodes"]):
            key = s, q, g, i
            a, b = on[key], off[key]
            changed = a["route"] != b["route"]
            if changed:
                fork = _fork(a, b)
                row["route_changed"] += 1
                row["first_changed"] += fork["shared_visits"] == 0
                forks.append(dict(scene=s, query=q, gallery=g, layout=i, **fork))
            elif (
                a["outcome"] != b["outcome"]
                or a["candidates"] != b["candidates"]
                or abs(a["meters"] - b["meters"]) > 1e-6
            ):
                raise ValueError(f"same real visits but different readout or distance: {key}")
            row["outcome_changed"] += a["outcome"] != b["outcome"]
            for event in ("wrong_confirm", "false_absent", "false_confirm"):
                row[event + "_net"] += (a["outcome"] == event) - (b["outcome"] == event)
        for group in cohorts(s, q, mini, old14):
            groups[group, g].append(row)
    diffs = []
    for (group, g), part in groups.items():
        count = sum(r["n_episodes"] for r in part)
        values = {key: sum(r[key] for r in part) for key in totals}
        diffs.append(
            dict(
                task="B",
                group=group,
                gallery=g,
                method=Q,
                baseline=OFF,
                n_queries=len(part),
                n_episodes=count,
                **values,
                correct_pp=100 * values["correct_net"] / count,
                saved_actual_m=mean(r["saved_actual_m"] for r in part),
                saved_capped_m=mean(r["saved_capped_m"] for r in part),
                **_intervals(part),
            )
        )
    return queries, diffs, forks


def write_results(folder, index, mini, old14):
    stats = summarize([row for m in METHODS for row in index[m].values()], "B", mini, old14)
    queries, diffs, forks = compare(index, mini, old14)
    table(folder / "summary_task_b.tsv", stats)
    table(folder / "paired_task_b.tsv", diffs)
    table(folder / "paired_by_query_task_b.tsv.gz", queries)
    if forks:
        table(folder / "route_forks_task_b.tsv.gz", forks)
    by_key = {(r["group"], r["gallery"], r["method"]): r for r in stats}
    lines = [
        "# 任务 B · 未来观测方向修正的闭环消融",
        "",
        "07/01 为已使用验证场（非盲测）。两组均为 pred/pred，原版逐回合复现 g2tpk530。"
        "三有效分支、无观测分支、预测质量、信念头、软确认校准器和规则 C 全部冻结。",
        "",
        "关闭组在每个想象父状态上把三个有效分支的三维方向残差置零，"
        "使用该状态的归一化几何来向。第二眼从各自更新后的临时八槽展开。"
        "两组都按 q/(计划米数+10) 选路，执行第一步，使用真实观测更新后再决策。",
        "",
        "在库正确为唯一认对，缺席正确为正确拒识。误判和未决均按 300 米封顶。"
        "米数为模拟端点距离。每题先平均 24 个摆位，再按参考题平均。",
        "",
        "配对增、失分别为仅开对、仅关对。净增与误判差为开减关，省米为关减开。"
        "改路比较已到达的机位序列。区间在各场内按题配对重采样 10,000 次，"
        "取 95% 百分位区间，仅反映现有两场内的题目差异。Mini35 和旧 14 题允许重叠。",
        "",
    ]
    for group in GROUPS:
        if (group, "present3", Q) not in by_key:
            continue
        base = by_key[group, "present3", Q]
        lines.append(f"## {group} · {base['n_queries']} 题，每组每库 {base['n_episodes']} 回合")
        main = []
        for g in GALLERIES:
            for m in METHODS:
                v = by_key[group, g, m]
                risk = v["false_confirm_le_2"]
                main.append(
                    [
                        g,
                        "开" if m == Q else "关",
                        v["correct_n"],
                        pct(v["correct_rate"]),
                        v["wrong_confirm_n"],
                        v["false_absent_n"],
                        v["false_confirm_n"],
                        pct(v["false_confirm_rate"]),
                        "—" if risk is None else ("是" if risk else "否"),
                        v["continue_n"],
                        f"{v['actual_m']:.2f}",
                        f"{v['capped_m']:.2f}",
                    ]
                )
        md_table(
            lines,
            [
                "库型",
                "修正",
                "正确",
                "正确率",
                "错认",
                "误缺席",
                "缺席误确认",
                "误确认率",
                "≤2%",
                "未决",
                "实走米",
                "封顶米",
            ],
            main,
        )
        delta = []
        for g in GALLERIES:
            d = next(r for r in diffs if r["group"] == group and r["gallery"] == g)
            delta.append(
                [
                    g,
                    d["first_changed"],
                    d["route_changed"],
                    d["gained"],
                    d["lost"],
                    d["correct_net"],
                    d["wrong_confirm_net"],
                    d["false_absent_net"],
                    d["false_confirm_net"],
                    f"{d['correct_pp']:+.2f} [{d['correct_pp_low']:+.2f}, {d['correct_pp_high']:+.2f}]",
                    f"{d['saved_capped_m']:+.2f} [{d['saved_capped_m_low']:+.2f}, {d['saved_capped_m_high']:+.2f}]",
                ]
            )
        md_table(
            lines,
            [
                "库型",
                "改首步",
                "改路",
                "增",
                "失",
                "净增正确",
                "Δ错认",
                "Δ误缺席",
                "Δ缺席误确认",
                "正确率差（百分点）",
                "封顶省米",
            ],
            delta,
        )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
