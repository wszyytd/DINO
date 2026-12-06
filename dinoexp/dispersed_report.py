"""Query-paired reports. Counts at a budget are original-query equivalents across layouts."""

from collections import defaultdict
from statistics import mean
import csv
import gzip
import json
import numpy as np
from .dispersed_board import BUDGET, LAYOUTS

METHODS = ("nearest_patrol", "geometry_cross", "value_predictor")
BUDGETS = (60, 100, 150, 200, 300)


def table(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def measure(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["scene"], r["query"]].append(r)
    count = len(by)
    if not count or any(
        len(group) != len(LAYOUTS) or {x["layout"] for x in group} != set(range(len(LAYOUTS)))
        for group in by.values()
    ):
        raise ValueError("require all 24 paired layouts for each original reference")
    present = rows[0]["gallery"] != "absent3"

    def per_query(fn):
        return sum(mean(fn(r) for r in rr) for rr in by.values())

    good = per_query(lambda r: r["outcome"] == "correct_deliver")
    deliver = per_query(lambda r: r["kind"] in ("confirm", "shortlist"))
    wrong = per_query(lambda r: r["outcome"] == "false_confirm")
    res = dict(
        n_queries=count,
        n_layouts=len(LAYOUTS),
        correct_list_eq=good if present else None,
        retention=good / deliver if present and deliver else None,
        delivery_rate=deliver / count if present else None,
        correct_rate=good / count if present else None,
        false_confirm_rate=wrong / count if not present else None,
        wrong_confirm_absent_eq=wrong if not present else None,
        pending_absent_eq=per_query(lambda r: r["outcome"] == "pending_absent")
        if not present
        else None,
        correct_absent_eq=per_query(lambda r: r["outcome"] == "correct_absent")
        if not present
        else None,
        undecided_eq=per_query(lambda r: r["kind"] == "continue"),
        capped_m=per_query(lambda r: r["meters"] if r["outcome"] == "correct_deliver" else BUDGET)
        / count
        if present
        else None,
        actual_m=per_query(lambda r: r["meters"]) / count,
        crosses=per_query(lambda r: r["crosses"]) / count,
    )
    for b in BUDGETS:
        res[f"correct_by_{b}m_eq"] = (
            per_query(lambda r, b=b: r["outcome"] == "correct_deliver" and r["meters"] <= b)
            if present
            else None
        )
    return res


def pairs(rows):
    by = defaultdict(dict)
    for r in rows:
        if r["method"] in METHODS[1:]:
            by[r["scene"], r["query"], r["layout"]][r["method"]] = r
    diffs = defaultdict(list)
    for (s, q, _), methods in by.items():
        a, b = [methods[k] for k in METHODS[1:]]

        def cost(r):
            return r["meters"] if r["outcome"] == "correct_deliver" else BUDGET

        diffs[s, q].append(cost(b) - cost(a))
    if any(len(x) != len(LAYOUTS) for x in diffs.values()):
        raise ValueError("unpaired ablation")
    d = np.array([mean(x) for x in diffs.values()])
    return float(d.mean()), int((d < -1e-8).sum()), int((d > 1e-8).sum()), len(d)


def percent(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def report(folder, rows, mini, diagnostics, cal):
    def ismini(r):
        return r["scene"] == "scene_01" and r["query"] in mini

    table(folder / "episodes.tsv.gz", rows)
    table(folder / "mini35.tsv", [r for r in rows if ismini(r)])
    summary = []
    lines = [
        "# 分散多车离线回放",
        "",
        "## 训练场留一验证的动作排序",
        "",
        "每个前缀内比较能正确交付或安全缩小名单的后续路线与错误交付或未取得进展的路线，平局计半胜。缺席待核实名单单列，不进入胜负对。"
        "下表按有可比路线的前缀等权。正则系数按三折选优，成绩是选参诊断。",
        "",
        "|留出场|选定正则|有效 / 全部前缀|可比路线对|排序胜率|",
        "|---|---:|---:|---:|---:|",
    ]
    for fold in cal["folds"]:
        s = fold["held"]
        ds = [r for r in diagnostics if r["scene"] == s and r["penalty"] == cal["penalty"]]
        rates = [r["win_rate"] for r in ds if r["pairs"]]
        lines.append(
            f"|{s}|{cal['penalty']}|{len(rates)} / {len(ds)}|{sum(r['pairs'] for r in ds)}|{percent(mean(rates) if rates else None)}|"
        )
    lines += [
        "",
        "## 三车在库与三车缺席",
        "",
        "条件保留率的分母为已交付非空名单的在库题，唯一确认按单车计。"
        "误交、误报缺席和未交付的在库题按 300 模拟米计。待核实名单按首次交付锁定。"
        "每题先平均 24 种摆位，表中缺席题数为等效原题数。",
        "",
        "训练闭环质量检查："
        + ("达标。" if cal["eligible"] else "无共同达标工作点，以下仅作诊断。"),
        "",
    ]
    for mode in ("pred/pred", "true/true"):
        lines += [
            "",
            "### " + mode,
            "",
            "|场景 / 子集|策略|在库 n|保留率|非空交付率|全部正确率|封顶均程 m|缺席误确认率|缺席待核实 / 正确缺席|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for group in ("合计", "scene_07", "scene_01", "Mini35"):
            sub = [
                r
                for r in rows
                if r["mode"] == mode
                and (group == "合计" or r["scene"] == group or (group == "Mini35" and ismini(r)))
            ]
            for m in METHODS:
                rec = {}
                for gallery in ("present3", "absent3", "present4"):
                    a = measure([r for r in sub if r["method"] == m and r["gallery"] == gallery])
                    summary.append(dict(mode=mode, group=group, method=m, gallery=gallery, **a))
                    rec[gallery] = a
                a, b = rec["present3"], rec["absent3"]
                lines.append(
                    f"|{group}|{m}|{a['n_queries']}|{percent(a['retention'])}|{percent(a['delivery_rate'])}|{percent(a['correct_rate'])}|{a['capped_m']:.2f}|{percent(b['false_confirm_rate'])}|{b['pending_absent_eq']:.2f} / {b['correct_absent_eq']:.2f}|"
                )
    table(folder / "summary.tsv", summary)
    lines += [
        "",
        "## 预测版与几何版逐题配对",
        "",
        "先在同一参考题、同一摆位上相减，再在题内平均。负值表示预测版消耗较少。",
        "",
        "|方向|场景 / 子集|候选库|封顶均程差 m|省 / 增 / 持平题数|",
        "|---|---|---|---:|---:|",
    ]
    for mode in ("pred/pred", "true/true"):
        for group in ("合计", "scene_07", "scene_01", "Mini35"):
            for g in ("present3", "present4"):
                sub = [
                    r
                    for r in rows
                    if r["mode"] == mode
                    and r["gallery"] == g
                    and (
                        group == "合计" or r["scene"] == group or (group == "Mini35" and ismini(r))
                    )
                ]
                d, win, lose, n = pairs(sub)
                lines.append(f"|{mode}|{group}|{g}|{d:+.2f}|{win} / {lose} / {n - win - lose}|")
    lines += [
        "",
        "## 四车在库与预算曲线",
        "",
        "以下为预测方向、两场合计。各预算列为正确交付等效题数。",
        "",
        "|候选库|策略|n|60 m|100 m|150 m|200 m|300 m|实走均程 m|平均跨区次数|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["mode"] == "pred/pred" and r["group"] == "合计":
            cells = [r["gallery"], r["method"], str(r["n_queries"])]
            cells += [
                "—" if r[f"correct_by_{b}m_eq"] is None else f"{r[f'correct_by_{b}m_eq']:.2f}"
                for b in BUDGETS
            ]
            lines.append(
                "|" + "|".join([*cells, f"{r['actual_m']:.2f}", f"{r['crosses']:.2f}"]) + "|"
            )
    lines += [
        "",
        "## 各车首次进区的航向纠偏",
        "",
        "按预测方向实际首次进区事件统计同一次访问前后的水平误差。"
        "次数含摆位重复，仅作为访问加权诊断。",
        "",
        "|场景|策略|车|进区次数|进区前 / 后平均误差|平均改善|",
        "|---|---|---|---:|---:|---:|",
    ]
    entries = defaultdict(list)
    for r in rows:
        if r["mode"] == "pred/pred":
            for car, _, before, after in json.loads(r["entry_errors"]):
                entries[r["scene"], r["method"], car].append((before, after))
    for (s, m, c), v in sorted(entries.items()):
        a, b = np.mean(v, axis=0)
        lines.append(f"|{s}|{m}|{c}|{len(v)}|{a:.2f}° / {b:.2f}°|{a - b:+.2f}°|")
    lines += [
        "",
        "真值方向列同时替换参考、写入和选路方向；门控、预测器与距离设置均沿用训练锁定值。"
        "核心归因以三车对三车和实测质量为准。",
        "",
        "[校准记录](calibration.json) · [全部预算与移动](summary.tsv) · [逐题逐摆位](episodes.tsv.gz) · [Mini 难例](mini35.tsv) · [逐前缀排序](ranking_diagnostics.tsv)",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")
