"""Query-paired reports. Counts at a budget are original-query equivalents across layouts."""

from collections import defaultdict
from statistics import mean
import csv
import gzip
import json
import numpy as np
from .dispersed_board import BUDGET, LAYOUTS

BASELINES = ("geometry_cross", "near_first_geometry")
METHODS = ("nearest_patrol", *BASELINES, "value_predictor")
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
    for stage in ("before_entry", "after_entry"):
        res[f"miss_{stage}"] = sum(r["miss_stage"] == stage for r in rows) if present else None
        res[f"wrong_shortlist_{stage}"] = (
            sum(r["miss_stage"] == stage and r["outcome"] == "wrong_shortlist" for r in rows)
            if present
            else None
        )
    for b in BUDGETS:
        res[f"correct_by_{b}m_eq"] = (
            per_query(lambda r, b=b: r["outcome"] == "correct_deliver" and r["meters"] <= b)
            if present
            else None
        )
    return res


def paired_deltas(rows, baseline):
    by = defaultdict(dict)
    for r in rows:
        if r["method"] in (baseline, "value_predictor"):
            methods = by[r["scene"], r["query"], r["layout"]]
            if r["method"] in methods:
                raise ValueError("duplicate paired episode")
            methods[r["method"]] = r["meters"] if r["outcome"] == "correct_deliver" else BUDGET
    diffs = defaultdict(dict)
    for (s, q, layout), costs in by.items():
        if len(costs) != 2:
            raise ValueError("missing paired method")
        diffs[s, q][layout] = costs["value_predictor"] - costs[baseline]
    if not diffs or any(set(x) != set(range(len(LAYOUTS))) for x in diffs.values()):
        raise ValueError("unpaired ablation")
    return {key: mean(x.values()) for key, x in diffs.items()}


def pairs(rows, baseline="geometry_cross"):
    d = np.array(list(paired_deltas(rows, baseline).values()))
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
        "07/01 为定位 0 米首帧短名单问题后的已知问题复测。独立盲测留给后续新采的城市和矿区分散数据。",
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
                    f"|{group}|{m}|{a['n_queries']}|{percent(a['retention'])}|{percent(a['delivery_rate'])}|{percent(a['correct_rate'])}|{a['capped_m']:.2f}|{100 * b['false_confirm_rate']:.3f}%|{b['pending_absent_eq']:.2f} / {b['correct_absent_eq']:.2f}|"
                )
    table(folder / "summary.tsv", summary)
    lines += [
        "",
        "## 在库名单质量与漏真车次数",
        "",
        "次数按原题 × 摆位计。0 米指尚未进区；进区后从首次到达算起。"
        "全部漏真车含错交名单、错认及在库误报缺席，另列仅由短名单造成的次数。未决单列于汇总表。",
        "",
        "|方向|场景 / 子集|候选库|策略|保留率|非空交付率|封顶均程 m|全部漏真车（0 米 / 进区后）|仅短名单漏真车（0 米 / 进区后）|",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["gallery"] != "absent3":
            lines.append(
                f"|{r['mode']}|{r['group']}|{r['gallery']}|{r['method']}|{percent(r['retention'])}|"
                f"{percent(r['delivery_rate'])}|{r['capped_m']:.2f}|{r['miss_before_entry']} / "
                f"{r['miss_after_entry']}|{r['wrong_shortlist_before_entry']} / {r['wrong_shortlist_after_entry']}|"
            )
    lines += [
        "",
        "## 预测版与几何版逐题配对",
        "",
        "先在同一参考题、同一摆位上相减，再在题内平均。负值表示预测版消耗较少。",
        "",
        "|方向|场景 / 子集|候选库|value_predictor − geometry_cross 封顶均程差 m|省 / 增 / 持平|value_predictor − near_first_geometry 封顶均程差 m|省 / 增 / 持平|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    query_rows = []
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
                cells = [mode, group, g]
                for baseline in BASELINES:
                    d, win, lose, n = pairs(sub, baseline)
                    cells += [f"{d:+.2f}", f"{win} / {lose} / {n - win - lose}"]
                lines.append("|" + "|".join(cells) + "|")
                if group == "合计":
                    geom, near = [paired_deltas(sub, b) for b in BASELINES]
                    for (scene, query), delta in geom.items():
                        query_rows.append(
                            dict(
                                mode=mode,
                                scene=scene,
                                query=query,
                                gallery=g,
                                mini35=query in mini,
                                value_minus_geometry_cross_m=delta,
                                value_minus_near_first_geometry_m=near[scene, query],
                            )
                        )
    table(folder / "paired_queries.tsv", query_rows)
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
        "[校准记录](calibration.json) · [全部预算与移动](summary.tsv) · [逐题配对差值](paired_queries.tsv) · [逐题逐摆位](episodes.tsv.gz) · [Mini 难例](mini35.tsv) · [逐前缀排序](ranking_diagnostics.tsv)",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")
