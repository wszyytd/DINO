"""Paired outcomes for a fixed 24-layout validation repeat; signed savings are baseline minus new."""

from collections import defaultdict
from statistics import mean

from .confirm_utility_oof import GALLERIES
from .confirm_validation import AGAINST, FULL, NEAR, NEW, Q, case_key
from .dispersed_board import BUDGET, LAYOUTS
from .dispersed_report import table
from .evidence_world_report import GROUPS, summarize

CASE = ("scene_01", "probe_012/scene_01:B", 16)


def correct(row):
    return row["outcome"] in ("correct_deliver", "correct_absent")


def cap(row):
    return float(row["meters"]) if correct(row) else BUDGET


def cohorts(scene, query, mini, old14):
    yield "all"
    yield scene
    if scene == "scene_01" and query in mini:
        yield "Mini35"
    if (scene, query) in old14:
        yield "old14"


def paired_query(task, method, baseline, left, right):
    """Left is the new method, right its archived control. Never pair by row position."""
    by_query = defaultdict(list)
    if left.keys() != right.keys():
        raise ValueError("unmatched episode keys")
    for key, row in left.items():
        base = right[key]
        if row["visible"] != base["visible"]:
            raise ValueError("different visible cars")
        by_query[key[:3]].append((row, base))
    records = []
    for (scene, query, gallery), pairs in sorted(by_query.items()):
        if len(pairs) != len(LAYOUTS) or {int(a["layout"]) for a, _ in pairs} != set(
            range(len(LAYOUTS))
        ):
            raise ValueError("missing paired layouts")
        gained = sum(correct(a) and not correct(b) for a, b in pairs)
        lost = sum(not correct(a) and correct(b) for a, b in pairs)
        records.append(
            dict(
                task=task,
                method=method,
                baseline=baseline,
                scene=scene,
                query=query,
                gallery=gallery,
                n_episodes=len(pairs),
                gained=gained,
                lost=lost,
                correct_net=gained - lost,
                saved_actual_m=mean(float(b["meters"]) - float(a["meters"]) for a, b in pairs),
                saved_capped_m=mean(cap(b) - cap(a) for a, b in pairs),
            )
        )
    return records


def stats_and_pairs(task, index, mini, old14):
    rows = [r for by_key in index.values() for r in by_key.values()]
    summary = summarize(rows, task, mini, old14)
    by_stat = {(s["group"], s["gallery"], s["method"]): s for s in summary}
    # Preserve the published delivered-episode denominator; additionally expose equal-reference retention.
    delivery = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in rows:
        scene, query, gallery, _ = case_key(row)
        if gallery == "absent3":
            continue
        for group in cohorts(scene, query, mini, old14):
            pair = delivery[group, gallery, row["method"]][scene, query]
            pair[0] += row["outcome"] == "correct_deliver"
            pair[1] += row["kind"] in ("shortlist", "confirm")
    for key, s in by_stat.items():
        per_ref = [ok / n for ok, n in delivery[key].values() if n]
        s["delivered_queries"] = len(per_ref) if s["gallery"] != "absent3" else None
        s["retention_query_macro"] = mean(per_ref) if per_ref else None
        s["unique_stop_rate"] = (
            s["correct_confirm_n"] + s["wrong_confirm_n"] + s["false_confirm_n"]
        ) / s["n_episodes"]
    query_rows, diffs = [], []
    for method in NEW[task]:
        for baseline in AGAINST[task]:
            qrows = paired_query(task, method, baseline, index[method], index[baseline])
            query_rows.extend(qrows)
            buckets = defaultdict(list)
            for q in qrows:
                for group in cohorts(q["scene"], q["query"], mini, old14):
                    buckets[group, q["gallery"]].append(q)
            for (group, gallery), group_rows in buckets.items():
                d = dict(
                    task=task,
                    group=group,
                    gallery=gallery,
                    method=method,
                    baseline=baseline,
                    n_queries=len(group_rows),
                    n_episodes=len(group_rows) * len(LAYOUTS),
                )
                for k in ("gained", "lost", "correct_net"):
                    d[k] = sum(row[k] for row in group_rows)
                for k in ("saved_actual_m", "saved_capped_m"):
                    d[k] = mean(row[k] for row in group_rows)
                for prefix, policy in (("new", method), ("base", baseline)):
                    s = by_stat[group, gallery, policy]
                    for metric in (
                        "retention",
                        "retention_query_macro",
                        "nonempty_rate",
                        "correct_rate",
                    ):
                        d[f"{prefix}_{metric}"] = s[metric]
                    d[f"{prefix}_absent_false_confirm_rate"] = by_stat[group, "absent3", policy][
                        "false_confirm_rate"
                    ]
                diffs.append(d)
    return rows, summary, query_rows, diffs


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def md_table(lines, headers, values):
    lines += ["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in values)
    lines.append("")


def report_task(lines, task, stats, diffs):
    lines += [f"## 任务 {task} " + ("唯一确认" if task == "B" else "两车短名单"), ""]
    for group in GROUPS:
        lines += [f"### {group}", ""]
        part = sorted(
            (s for s in stats if s["group"] == group),
            key=lambda s: (GALLERIES.index(s["gallery"]), s["method"]),
        )
        if task == "A":
            headers = [
                "库",
                "方法",
                "题 / 回合",
                "正确数 / 率",
                "保留率 / 按题保留率",
                "非空交付率",
                "唯一确认停机率",
                "错名单 / 错认 / 误缺席 / 未决",
                "缺席误确认数 / 率",
                "缺席待核实名单数",
                "实走 / 封顶 m",
            ]
            values = [
                (
                    s["gallery"],
                    s["method"],
                    f"{s['n_queries']} / {s['n_episodes']}",
                    f"{s['correct_n']} / {pct(s['correct_rate'])}",
                    f"{pct(s['retention'])} / {pct(s['retention_query_macro'])}",
                    pct(s["nonempty_rate"]),
                    pct(s["unique_stop_rate"]),
                    f"{s['wrong_shortlist_n']} / {s['wrong_confirm_n']} / {s['false_absent_n']} / {s['continue_n']}",
                    f"{s['false_confirm_n']} / {pct(s['false_confirm_rate'])}",
                    s["pending_absent_n"],
                    f"{s['actual_m']:.2f} / {s['capped_m']:.2f}",
                )
                for s in part
            ]
        else:
            headers = [
                "库",
                "方法",
                "题 / 回合",
                "正确唯一确认数 / 率",
                "错认 / 误缺席",
                "未决数 / 率",
                "缺席正确拒识数 / 率",
                "缺席误确认数 / 率",
                "实走 / 封顶 m",
            ]
            values = [
                (
                    s["gallery"],
                    s["method"],
                    f"{s['n_queries']} / {s['n_episodes']}",
                    f"{s['correct_confirm_n']} / {pct(s['correct_confirm_rate'])}",
                    f"{s['wrong_confirm_n']} / {s['false_absent_n']}",
                    f"{s['continue_n']} / {pct(s['undecided_rate'])}",
                    f"{s['correct_absent_n']} / {pct(s['correct_absent_rate'])}",
                    f"{s['false_confirm_n']} / {pct(s['false_confirm_rate'])}",
                    f"{s['actual_m']:.2f} / {s['capped_m']:.2f}",
                )
                for s in part
            ]
        md_table(lines, headers, values)
        lines.append("同题、同库、同摆位配对。正省米数表示新方法更短。")
        md_table(
            lines,
            [
                "库",
                "新方法",
                "对照",
                "净增正确回合（得 / 失）",
                "实走 / 封顶省米",
                "保留率 新 / 对照",
                "非空交付率 新 / 对照",
                "缺席误确认率 新 / 对照",
            ],
            [
                (
                    d["gallery"],
                    d["method"],
                    d["baseline"],
                    f"{d['correct_net']:+d}（{d['gained']} / {d['lost']}）",
                    f"{d['saved_actual_m']:+.2f} / {d['saved_capped_m']:+.2f}",
                    f"{pct(d['new_retention'])} / {pct(d['base_retention'])}",
                    f"{pct(d['new_nonempty_rate'])} / {pct(d['base_nonempty_rate'])}",
                    f"{pct(d['new_absent_false_confirm_rate'])} / {pct(d['base_absent_false_confirm_rate'])}",
                )
                for d in diffs
                if d["group"] == group
            ],
        )


def write_reports(folder, indices, mini, old14):
    lines = [
        "# 冻结方案在已使用验证场 07/01 上的复测（非盲测）",
        "",
        "每题先平均 24 个摆位，再按参考题等权汇总。总回合数保留重复摆位，不能当作独立题数。"
        "任务 B 成功为正确唯一确认或正确报缺席。任务 A 在库也接受含真车的短名单。"
        "缺席待核实名单单列。封顶均程将错误、待核实和未决按 300 米计。",
        "",
        "保留率沿用归档口径，为在库非空交付中含真车的比例。另列逐题条件保留率，"
        "只平均有非空交付的题。全部正确率与非空交付率的分母都是全部回合。"
        "安全门槛为在库保留率 ≥95%（任务 A）和缺席误确认率 ≤2%。交付率以实际差值比较。",
        "",
        "两任务共用冻结世界模型、确认校准器、规则 C 和 300 米预算。"
        "条件确认精准率来自训练三场的 8,472 / 8,629 次真实确认事件。",
        "",
    ]
    details, cases = [], []
    for task in ("B", "A"):
        rows, stats, qs, ds = stats_and_pairs(task, indices[task], mini, old14)
        suffix = "task_" + task.lower()
        table(folder / f"episodes_{suffix}.tsv.gz", rows)
        table(folder / f"summary_{suffix}.tsv", stats)
        table(folder / f"paired_{suffix}.tsv", ds)
        table(folder / f"paired_by_query_{suffix}.tsv.gz", qs)
        details.append((task, stats, ds))
        cases.extend(
            dict(task=task, **r) for r in rows if (r["scene"], r["query"], r["layout"]) == CASE
        )
    lines += [
        "## 两项主问题的全卷配对结果",
        "",
        "每行的两个数依次对应三车在库、四车在库。缺席误确认使用同一批三车缺席回合。",
    ]
    for task, _, ds in details:
        top = {(d["method"], d["baseline"], d["gallery"]): d for d in ds if d["group"] == "all"}
        for m in (Q,) if task == "B" else (FULL, NEAR):
            for base in (
                ("geometry_cross", "near_first_geometry", "direct_8slot", "direct_8slot_retrained")
                if task == "B"
                else ("value_predictor_v1", "direct_8slot")
            ):
                three, four = (top[m, base, g] for g in ("present3", "present4"))
                message = (
                    f"- 任务 {task}，{m} 对 {base}。净增正确回合 {three['correct_net']:+d} / {four['correct_net']:+d}，"
                    f"每题封顶省米 {three['saved_capped_m']:+.2f} / {four['saved_capped_m']:+.2f}。"
                    f"缺席误确认 {pct(three['new_absent_false_confirm_rate'])}（对照 {pct(three['base_absent_false_confirm_rate'])}）。"
                )
                if task == "A":
                    message += (
                        f"保留率 {pct(three['new_retention'])} / {pct(four['new_retention'])}"
                        f"（对照 {pct(three['base_retention'])} / {pct(four['base_retention'])}），"
                        f"交付率 {pct(three['new_nonempty_rate'])} / {pct(four['new_nonempty_rate'])}"
                        f"（对照 {pct(three['base_nonempty_rate'])} / {pct(four['base_nonempty_rate'])}）。"
                    )
                lines.append(message)
    for task, stats, ds in details:
        lines.append("")
        report_task(lines, task, stats, ds)
    cases.sort(key=lambda r: (r["task"], r["gallery"], r["method"]))
    table(folder / "case_012b_layout16.tsv", cases)
    lines += [
        "## scene_01 / 012B，摆位 16",
        "",
        "路线按真实到站顺序列出。0 米结束写为起点停机。未到达的途中航段计入实走米数。",
    ]
    md_table(
        lines,
        ["任务", "库", "方法", "结局", "交付车号", "观察步", "实走 m", "到站路线"],
        [
            (
                r["task"],
                r["gallery"],
                r["method"],
                r["outcome"],
                r["candidates"] or "—",
                r["step"],
                f"{r['meters']:.2f}",
                r["route"].replace(",", " → ") or "起点停机",
            )
            for r in cases
        ],
    )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
