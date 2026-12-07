"""Paired opportunity and closed-loop reports, with references as bootstrap clusters."""

from collections import Counter, defaultdict
import numpy as np

from .confirm_utility_oof import METHODS, GALLERIES
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET, LAYOUTS
from .dispersed_report import table


def opportunity_summary(rows):
    out = []
    for group in ("all", *TRAIN):
        for subset in ("within_two", "requires_second"):
            eligible = [
                r
                for r in rows
                if r["success"]
                and (group == "all" or r["scene"] == group)
                and (subset == "within_two" or r["requires_second"])
            ]
            for method in METHODS:
                hits = [r for r in eligible if r["method"] == method]
                if not hits:
                    continue
                f = sum(r["first_ok"] for r in hits)
                s = sum(r["suffix_ok"] for r in hits)
                out.append(
                    dict(
                        scene=group,
                        subset=subset,
                        method=method,
                        n=len(hits),
                        first=f,
                        first_rate=f / len(hits),
                        suffix=s,
                        suffix_rate=s / len(hits),
                        median_rank=float(np.median([r["rank"] for r in hits])),
                    )
                )
    return out


def outcome_flags(row):
    outcome = row["outcome"]
    return (
        outcome == "correct_deliver" and row["kind"] == "confirm",
        outcome == "wrong_confirm",
        outcome == "false_confirm",
        outcome == "false_absent",
        outcome == "correct_absent",
        outcome in ("correct_deliver", "correct_absent"),
    )


def closed_summary(rows):
    out, pairs = [], []
    for group in ("all", *TRAIN):
        for gallery in GALLERIES:
            part = [
                r
                for r in rows
                if r["gallery"] == gallery and (group == "all" or group == r["scene"])
            ]
            indexed = defaultdict(dict)
            for row in part:
                key = (row["scene"], row["query"], row["layout"])
                run = indexed[row["method"]]
                if key in run:
                    raise ValueError("duplicate paired episode")
                run[key] = row
            keys = indexed["q_ratio"].keys()
            if not keys or any(indexed[m].keys() != keys for m in METHODS):
                raise ValueError("unpaired closed-loop episodes")
            layouts = defaultdict(set)
            for scene, query, layout in keys:
                layouts[scene, query].add(layout)
            if any(ids != set(range(len(LAYOUTS))) for ids in layouts.values()):
                raise ValueError("missing paired layouts")
            for method in METHODS:
                values = indexed[method].values()
                cnt = Counter(r["outcome"] for r in values)
                n = len(values)
                correct = sum(
                    r["outcome"] == "correct_deliver" and r["kind"] == "confirm" for r in values
                )
                capped = np.mean(
                    [
                        r["meters"]
                        if r["outcome"] in ("correct_deliver", "correct_absent")
                        else BUDGET
                        for r in values
                    ]
                )
                out.append(
                    dict(
                        scene=group,
                        gallery=gallery,
                        method=method,
                        n=n,
                        correct_confirm=correct,
                        correct_confirm_rate=correct / n,
                        wrong_id=cnt["wrong_confirm"],
                        false_absent=cnt["false_absent"],
                        correct_absent=cnt["correct_absent"],
                        false_confirm=cnt["false_confirm"],
                        false_confirm_rate=cnt["false_confirm"] / n,
                        undecided=cnt["continue"],
                        correct_shortlist=cnt["correct_deliver"] - correct,
                        wrong_shortlist=cnt["wrong_shortlist"],
                        pending_absent=cnt["pending_absent"],
                        mean_m=float(np.mean([r["meters"] for r in values])),
                        capped_m=float(capped),
                    )
                )
            # Pair first, then compare rates. Include offsetting new errors and corrections.
            labels = (
                "correct_confirm",
                "wrong_id",
                "false_confirm",
                "false_absent",
                "correct_absent",
                "correct_any",
            )
            changes = {k: [0, 0] for k in labels}
            clusters = defaultdict(lambda: defaultdict(lambda: np.zeros(3)))
            for key in keys:
                old = outcome_flags(indexed["q_ratio"][key])
                new = outcome_flags(indexed["precision_full"][key])
                for k, a, b in zip(labels, old, new, strict=True):
                    changes[k][0] += int(b and not a)
                    changes[k][1] += int(a and not b)
                clusters[key[0]][key[1]] += [
                    int(new[0]) - int(old[0]),
                    int(new[2]) - int(old[2]),
                    1,
                ]
            rng = np.random.default_rng(6179)
            boot = np.zeros((2000, 3))
            for q in clusters.values():
                a = np.array(list(q.values()))
                boot += a[rng.integers(len(a), size=(len(boot), len(a)))].sum(1)
            ci = np.quantile(boot[:, :2] / boot[:, 2, None], [0.025, 0.975], axis=0)
            p = dict(scene=group, gallery=gallery, n=len(keys))
            for k, (gain, loss) in changes.items():
                p.update({k + "_added": gain, k + "_removed": loss, k + "_delta": gain - loss})
            for i, k in enumerate(("correct_confirm", "false_confirm")):
                p[k + "_rate_delta_ci_low"], p[k + "_rate_delta_ci_high"] = ci[:, i]
            pairs.append(p)
    return out, pairs


def write_report(folder, precision, opps, closed, parity):
    lines = [
        "# 训练三场留一 · 四种确认估值",
        "",
        "同一前缀排路使用原档轨迹，在所有方法选定路线后揭晓完整菜单。闭环独立从首帧开始，每眼真实更新后重选。所有里程均为模拟米数，预算 300 米。",
        "",
        "distance 按整条计划里程排序，正距离下通常选择一步；q_ratio 用任一候选首次确认的累计概率除以（计划米数 + 10）。full 沿用软确认完整估值，precision_full 仅替换其确认收益中的条件精准率。",
        "",
        "## 每折确认精准率",
        "",
        "在另两场的三类题上各用一个固定摆位。沿与身份无关的探索轨迹，在深度 0、1、2、4、8 的存活前缀枚举所有合法后续。只统计动作后首次真实确认，同一题型、摆位与实际动作序列去重。r 是这些触发事件上的合并比例。主区间在场内按参考题成组重抽样，附 Wilson 事件区间。",
        "",
        "|留出场|拟合场|正确 / 总确认|误确认（其中缺席）|r|95% 成组区间|95% Wilson|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for p in precision:
        lines.append(
            f"|{p['held']}|{p['fit']}|{p['correct']} / {p['total']}|{p['wrong']}（{p['wrong_absent']}）|{p['r']:.2%}|{p['ci_low']:.2%}–{p['ci_high']:.2%}|{p['wilson_low']:.2%}–{p['wilson_high']:.2%}|"
        )
    lines += [
        "",
        "## 同前缀排路",
        "",
        f"与上轮留一 full 的首步可行、整条成功、最佳成功路线名次逐前缀比对，有差异的前缀数为 {parity}。",
        "",
        "|场|范围|估值|机会数|首步可行|整条成功|最佳成功名次中位数|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for s in opps:
        lines.append(
            f"|{s['scene']}|{s['subset']}|{s['method']}|{s['n']}|{s['first']}（{s['first_rate']:.2%}）|{s['suffix']}（{s['suffix_rate']:.2%}）|{s['median_rank']:g}|"
        )
    must_two = {
        s["method"]: s for s in opps if s["scene"] == "all" and s["subset"] == "requires_second"
    }
    if must_two:
        simple, full = must_two["q_ratio"], must_two["precision_full"]
        lines += [
            "",
            f"在 {full['n']} 个必须两眼的前缀中，第四组相对第二组，选中可行首步变化 {full['first'] - simple['first']:+d} 个，选中整条成功路线变化 {full['suffix'] - simple['suffix']:+d} 个。",
        ]
    for task, rows in closed.items():
        summary, pairs = closed_summary(rows)
        table(folder / f"summary_task_{task.lower()}.tsv", summary)
        table(folder / f"paired_task_{task.lower()}.tsv", pairs)
        overall = {p["gallery"]: p for p in pairs if p["scene"] == "all"}
        delta = [overall[g]["correct_confirm_delta"] for g in ("present3", "present4")]
        wrong = [overall[g]["wrong_id_delta"] for g in ("present3", "present4")]
        false = overall["absent3"]["false_confirm_delta"]
        lines += [
            "",
            f"## 任务 {task} · 留出场闭环",
            "",
            f"任务 {task} 中，第四组相对第二组，三车与四车在库正确唯一确认分别变化 {delta[0]:+d}、{delta[1]:+d} 回合，在库错认分别变化 {wrong[0]:+d}、{wrong[1]:+d} 回合。三车缺席误确认变化 {false:+d} 回合。",
        ]
        lines += [
            "",
            "每题 24 种摆位，同一行计数的单位为回合。完整分场结果见汇总表。",
            "",
            "|题型|估值|回合|正确唯一确认|在库错认 / 误报缺席|缺席正确 / 误确认|正确短名单 / 错名单 / 缺席待核|未决|实走 / 封顶米|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in summary:
            if s["scene"] == "all":
                lines.append(
                    f"|{s['gallery']}|{s['method']}|{s['n']}|{s['correct_confirm']}（{s['correct_confirm_rate']:.2%}）|{s['wrong_id']} / {s['false_absent']}|{s['correct_absent']} / {s['false_confirm']}|{s['correct_shortlist']} / {s['wrong_shortlist']} / {s['pending_absent']}|{s['undecided']}|{s['mean_m']:.2f} / {s['capped_m']:.2f}|"
                )
        lines += [
            "",
            "**第四组减第二组，同题同摆位配对**",
            "",
            "|场|题型|多认对 / 少认对（净）|新增 / 消除在库错认|新增 / 消除缺席误确认|",
            "|---|---|---:|---:|---:|",
        ]
        for p in pairs:
            lines.append(
                f"|{p['scene']}|{p['gallery']}|{p['correct_confirm_added']} / {p['correct_confirm_removed']}（{p['correct_confirm_delta']:+d}）|{p['wrong_id_added']} / {p['wrong_id_removed']}|{p['false_confirm_added']} / {p['false_confirm_removed']}|"
            )
    lines += [
        "",
        "三场结果衡量冻结特征、方向头和交卷门控下的折外选路表现；24 个摆位共享同一参考题。总错误数持平时仍应查看新增及消除的配对误认。",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
