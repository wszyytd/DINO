"""Paired fixed-prefix and closed-loop summaries for the task-B 2x2."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .confirm_factorial import METHODS
from .confirm_utility_oof import GALLERIES
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET, LAYOUTS
from .dispersed_report import table


def paired(records, fields):
    index = defaultdict(dict)
    for r in records:
        key = tuple(r[k] for k in fields)
        if r["method"] in index[key]:
            raise ValueError("duplicate paired record")
        index[key][r["method"]] = r
    if not index or any(set(row) != set(METHODS) for row in index.values()):
        raise ValueError("incomplete paired records")
    return index


def hit_rate(pairs, method, field):
    vals = [pair[method][field] for pair in pairs if pair[method][field] is not None]
    return (sum(vals), mean(vals)) if vals else (None, None)


def display_hit(row, field):
    if row[field] is None:
        return "—"
    return f"{row[field]} ({row[field + '_rate']:.2%})"


CONTRASTS = (
    ("direct_2step", "direct_1step"),
    ("wm_2step", "wm_1step"),
    ("wm_2step", "direct_2step"),
    ("wm_1step", "direct_1step"),
)


def paired_delta(records, a, b, measure):
    """Pool paired differences, resampling whole references within each held scene."""
    clusters = defaultdict(lambda: np.zeros(2))
    for key, methods in records:
        clusters[key[:2]] += (measure(methods[a]) - measure(methods[b]), 1)
    draws = np.zeros((2000, 2))
    rng = np.random.default_rng(6179)
    for scene in TRAIN:
        vals = np.array([v for (s, _), v in clusters.items() if s == scene])
        if len(vals):
            draws += vals[rng.integers(0, len(vals), (len(draws), len(vals)))].sum(1)
    total, n = sum(clusters.values())
    lo, hi = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
    return dict(n=int(n), net=total, mean=total / n, ci_low=lo, ci_high=hi)


def summarize(prefixes, episodes):
    p = paired(prefixes, ("scene", "query", "gallery", "layout", "moves"))
    e = paired(episodes, ("scene", "query", "gallery", "layout"))
    layouts = defaultdict(set)
    for scene, query, gallery, layout in e:
        layouts[scene, query, gallery].add(layout)
    if any(ids != set(range(len(LAYOUTS))) for ids in layouts.values()):
        raise ValueError("missing closed-loop layouts")
    opps, closed = [], []
    for group in ("all", *TRAIN):
        eligible = [v for k, v in p.items() if group == "all" or k[0] == group]
        for subset in ("within_two", "requires_second"):
            key = "success" if subset == "within_two" else subset
            hits = [v for v in eligible if v[METHODS[0]][key]]
            if not hits:
                continue
            for m in METHODS:
                f, fr = hit_rate(hits, m, "first_ok")
                s, sr = hit_rate(hits, m, "preselected_ok")
                r, rr = hit_rate(hits, m, "replanned_ok")
                opps.append(
                    dict(
                        scene=group,
                        subset=subset,
                        method=m,
                        all_prefixes=len(eligible),
                        n=len(hits),
                        first=f,
                        first_rate=fr,
                        planned=s,
                        planned_rate=sr,
                        adapted=r,
                        adapted_rate=rr,
                    )
                )
        for gallery in GALLERIES:
            matches = [
                v for k, v in e.items() if k[2] == gallery and (group == "all" or k[0] == group)
            ]
            if not matches:
                continue
            for m in METHODS:
                rows = [v[m] for v in matches]
                n = len(rows)
                counts = Counter(r["outcome"] for r in rows)
                allowed = (
                    {"correct_absent", "false_confirm", "continue"}
                    if gallery == "absent3"
                    else {"correct_deliver", "wrong_confirm", "false_absent", "continue"}
                )
                if not set(counts) <= allowed:
                    raise ValueError("unexpected task B outcome")
                good = ("correct_deliver", "correct_absent")
                closed.append(
                    dict(
                        scene=group,
                        gallery=gallery,
                        method=m,
                        n=n,
                        correct_confirm=counts["correct_deliver"],
                        correct_confirm_rate=counts["correct_deliver"] / n
                        if gallery != "absent3"
                        else None,
                        wrong_id=counts["wrong_confirm"],
                        false_absent=counts["false_absent"],
                        correct_absent=counts["correct_absent"],
                        false_confirm=counts["false_confirm"],
                        false_confirm_rate=counts["false_confirm"] / n
                        if gallery == "absent3"
                        else None,
                        undecided=counts["continue"],
                        actual_m=mean(r["meters"] for r in rows),
                        capped_m=mean(
                            r["meters"] if r["outcome"] in good else BUDGET for r in rows
                        ),
                    )
                )
    return opps, closed


def write_report(folder, prefixes, episodes):
    opps, closed = summarize(prefixes, episodes)
    table(folder / "opportunity_summary.tsv", opps)
    table(folder / "summary_task_b.tsv", closed)
    differences, prefix_diffs = [], []
    prefix_index = paired(prefixes, ("scene", "query", "gallery", "layout", "moves"))
    for subset in ("success", "requires_second"):
        hits = [(key, row) for key, row in prefix_index.items() if row[METHODS[0]][subset]]
        if not hits:
            continue
        for a, b in CONTRASTS:
            metrics = ["first_ok"]
            if a.endswith("2step") and b.endswith("2step"):
                metrics.append("preselected_ok")
            for metric in metrics:
                change = paired_delta(hits, a, b, lambda r, k=metric: int(r[k]))
                prefix_diffs.append(
                    dict(
                        subset="within_two" if subset == "success" else subset,
                        metric=metric,
                        compared=a,
                        baseline=b,
                        **change,
                    )
                )
    if prefix_diffs:
        table(folder / "paired_prefix_deltas.tsv", prefix_diffs)
    episode_index = paired(episodes, ("scene", "query", "gallery", "layout"))
    for gallery in GALLERIES:
        by = {r["method"]: r for r in closed if r["scene"] == "all" and r["gallery"] == gallery}
        matches = [(key, rows) for key, rows in episode_index.items() if key[2] == gallery]
        for a, b in CONTRASTS:
            cost = paired_delta(
                matches,
                a,
                b,
                lambda r: (
                    r["meters"] if r["outcome"] in ("correct_deliver", "correct_absent") else BUDGET
                ),
            )
            differences.append(
                dict(
                    gallery=gallery,
                    compared=a,
                    baseline=b,
                    capped_m_ci_low=cost["ci_low"],
                    capped_m_ci_high=cost["ci_high"],
                    **{
                        k: by[a][k] - by[b][k]
                        for k in ("correct_confirm", "correct_absent", "false_confirm", "capped_m")
                    },
                )
            )
    table(folder / "paired_deltas.tsv", differences)
    lines = [
        "# 任务 B · 预测方式与前瞻步数的三场留一对照",
        "",
        "四组均按任一候选首次触发规则 C 确认的概率除以（计划米数 + 10）排序。"
        "直接头对完整合法菜单分层采样，标签包含错认，概率由共享候选头读出。"
        "每折只训练一个直接头，一步与两步共用权重。世界模型沿用同折预测器与校准器。",
        "",
        "wm_2step 复用已完成的 p08smoam/q_ratio。固定前缀上的动作与成功标签逐条重新核对。"
        "全部闭环只执行第一步，重新读取真实观测后再选路。",
        "",
        "## 同一前缀的机会与选路",
        "",
        "可行首步表示该首步在原预算内至少有一条正确后续（包括首步直接正确确认）。"
        "预选成功按出发前选定的整条路线揭晓；单步组改报收到第一眼后再选第二眼的成功率。",
        "",
        "|前缀子集|方法|有机会 / 全部前缀|可行首步|预选路线成功|看第一眼后重选成功|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in opps:
        if r["scene"] == "all":
            lines.append(
                f"|{r['subset']}|{r['method']}|{r['n']} / {r['all_prefixes']}|"
                f"{display_hit(r, 'first')}|{display_hit(r, 'planned')}|{display_hit(r, 'adapted')}|"
            )
    lines.extend(
        [
            "",
            "## 闭环结果",
            "",
            "每题 24 个摆位，按题平均再汇总与此处等权均程等价。正确确认或正确报缺席取实走里程，"
            "其余按 300 模拟米计。缺席误确认率以全部缺席回合为分母。",
            "",
            "|题型|方法|回合|认对|认错车|在库误缺席|正确拒识|缺席误确认|未决|实走米|封顶米|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in closed:
        if r["scene"] == "all":
            false = (
                "—"
                if r["false_confirm_rate"] is None
                else f"{r['false_confirm']} ({r['false_confirm_rate']:.2%})"
            )
            lines.append(
                f"|{r['gallery']}|{r['method']}|{r['n']}|{r['correct_confirm']}|{r['wrong_id']}|"
                f"{r['false_absent']}|{r['correct_absent']}|{false}|{r['undecided']}|"
                f"{r['actual_m']:.2f}|{r['capped_m']:.2f}|"
            )
    lines.extend(
        [
            "",
            "各留出场的相同指标见 opportunity_summary.tsv 与 summary_task_b.tsv。"
            "paired_deltas.tsv 与 paired_prefix_deltas.tsv 给出同方法跨时域、同时域跨模型的差值。"
            "里程差、可行首步率差和两步预选成功率差附 95% 区间，按场内参考题整组重抽样。",
        ]
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
