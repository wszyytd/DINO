"""Paired query-level results and same-observation false-absence attribution."""

from collections import Counter, defaultdict
import csv
import json

import numpy as np

from .dispersed_board import BUDGET, LAYOUTS
from .dispersed_evidence import frozen_decisions
from .dispersed_report import table
from .online_stopping_rules import ABSENT, Gate


OUTCOMES = (
    "correct_deliver",
    "wrong_shortlist",
    "wrong_confirm",
    "false_absent",
    "correct_absent",
    "false_confirm",
    "pending_absent",
    "continue",
)
GROUPS = ("all", "scene_07", "scene_01", "Mini35", "old14")


def episode_key(row):
    return (
        row.get("mode", "pred/pred"),
        row["scene"],
        row["query"],
        row["gallery"],
        int(row["layout"]),
        row["method"],
    )


def _layout_groups(rows):
    grouped = defaultdict(dict)
    for row in rows:
        key = row["scene"], row["query"]
        layout = int(row["layout"])
        if layout in grouped[key]:
            raise ValueError(f"duplicate episode for {key}, layout {layout}")
        grouped[key][layout] = row
    if any(set(v) != set(range(len(LAYOUTS))) for v in grouped.values()):
        raise ValueError("each reference requires exactly the 24 paired layouts")
    return grouped


def _measure(rows, task):
    grouped = _layout_groups(rows)
    present = rows[0]["gallery"] != "absent3"
    counts = Counter()
    sums = Counter()
    for layouts in grouped.values():
        query_sums = Counter()
        for row in layouts.values():
            kind, outcome = row["kind"], row["outcome"]
            if outcome not in OUTCOMES or (task == "B" and kind == "shortlist"):
                raise ValueError(f"unexpected task {task} terminal {kind}/{outcome}")
            success = outcome in ("correct_deliver", "correct_absent")
            meters = float(row["meters"])
            if not 0 <= meters <= BUDGET + 1e-6:
                raise ValueError("episode meters outside the budget")
            counts[outcome] += 1
            counts["correct_confirm"] += int(kind == "confirm" and outcome == "correct_deliver")
            counts["correct_shortlist"] += int(kind == "shortlist" and outcome == "correct_deliver")
            counts["nonempty"] += int(kind in ("shortlist", "confirm"))
            query_sums["actual_m"] += meters
            query_sums["capped_m"] += meters if success else BUDGET
            query_sums["crosses"] += int(row["crosses"])
        for key, value in query_sums.items():
            sums[key] += value / len(layouts)

    n = len(rows)
    stats = {
        f"{name}_n": counts[name]
        for name in (*OUTCOMES, "correct_confirm", "correct_shortlist", "nonempty")
    }
    correct = counts["correct_deliver"] if present else counts["correct_absent"]
    retention = (
        counts["correct_deliver"] / counts["nonempty"] if present and counts["nonempty"] else None
    )
    absent_risk = counts["false_confirm"] / n if not present else None
    return dict(
        n_queries=len(grouped),
        n_layouts=len(LAYOUTS),
        n_episodes=n,
        **stats,
        correct_n=correct,
        correct_rate=correct / n,
        retention=retention,
        retention_ge_95=None if retention is None else retention >= 0.95,
        nonempty_rate=counts["nonempty"] / n,
        correct_confirm_rate=counts["correct_confirm"] / n if present else None,
        false_confirm_rate=absent_risk,
        false_confirm_le_2=None if absent_risk is None else absent_risk <= 0.02,
        wrong_confirm_rate=counts["wrong_confirm"] / n if present else None,
        false_absent_rate=counts["false_absent"] / n if present else None,
        correct_absent_rate=counts["correct_absent"] / n if not present else None,
        pending_absent_rate=counts["pending_absent"] / n if not present else None,
        undecided_rate=counts["continue"] / n,
        **{key: total / len(grouped) for key, total in sums.items()},
    )


def summarize(rows, task, mini, old14):
    groups = defaultdict(list)
    paired = defaultdict(lambda: defaultdict(set))
    for row in rows:
        mode, scene, query, gallery, layout, method = episode_key(row)
        paired[mode][method].add((scene, query, gallery, layout))
        cohorts = ["all", scene]
        if scene == "scene_01" and query in mini:
            cohorts.append("Mini35")
        if (scene, query) in old14:
            cohorts.append("old14")
        for cohort in cohorts:
            groups[mode, cohort, method, gallery].append(row)
    for by_method in paired.values():
        expected = next(iter(by_method.values()))
        if any(cases != expected for cases in by_method.values()):
            raise ValueError("methods have different evaluation cases")
    return [
        dict(
            task=task,
            mode=mode,
            group=group,
            method=method,
            gallery=gallery,
            **_measure(group_rows, task),
        )
        for (mode, group, method, gallery), group_rows in sorted(groups.items())
    ]


def _decoded(value):
    return json.loads(value) if isinstance(value, str) else value


def prefix_audit(rows, audits, gate):
    """Reapply C, match false-absence episodes one-to-one, compare visits to exact prefixes."""
    expected = Counter(episode_key(r) for r in rows if r["outcome"] == "false_absent")
    if Counter(episode_key(r) for r in audits) != expected:
        raise ValueError("false-absence audit rows do not match task B episodes")
    methods = sorted({r["method"] for r in rows})
    by_prefix = defaultdict(list)
    for row in audits:
        mode, scene, query, gallery, _, _ = episode_key(row)
        prefix = json.dumps(_decoded(row["prefix"]), sort_keys=True, separators=(",", ":"))
        by_prefix[mode, scene, query, gallery, prefix].append(row)
    fields = [
        "mode",
        "scene",
        "query",
        "gallery",
        "prefix",
        "scores",
        "gaps",
        "gate_recheck",
        "reached_n",
        "matched_methods",
        "matched_layouts",
        "method",
        "arrivals_n",
        "arrived_layouts",
    ]
    output = []
    for (mode, scene, query, gallery, prefix), hits in sorted(by_prefix.items()):
        scores = np.asarray([_decoded(r["scores"]) for r in hits], dtype=np.float32)
        gaps = np.asarray([_decoded(r["gaps"]) for r in hits], dtype=float)
        if not np.allclose(scores, scores[0], atol=1e-6, rtol=0) or not np.allclose(
            gaps, gaps[0], atol=1e-6, rtol=0
        ):
            raise ValueError("same reference and observed prefix produced different evidence")
        decisions = frozen_decisions(scores, gaps, gate)
        if not np.all(decisions == ABSENT) or any(
            str(r["replay_decision"]).lower() != "absent" for r in hits
        ):
            raise ValueError("a recorded false absence disagrees with frozen rule C")
        arrivals = defaultdict(list)
        for r in hits:
            arrivals[r["method"]].append(int(r["layout"]))
        for method in methods:
            indices = arrivals.get(method, [])
            output.append(
                dict(
                    mode=mode,
                    scene=scene,
                    query=query,
                    gallery=gallery,
                    prefix=prefix,
                    scores=json.dumps(scores[0].tolist()),
                    gaps=json.dumps(gaps[0].tolist()),
                    gate_recheck="absent",
                    reached_n=len(hits),
                    matched_methods=len(arrivals),
                    matched_layouts=len({int(r["layout"]) for r in hits}),
                    method=method,
                    arrivals_n=len(indices),
                    arrived_layouts=json.dumps(sorted(indices)),
                )
            )
    return fields, output


def _percentage(value):
    return "—" if value is None or not np.isfinite(value) else f"{100 * value:.2f}%"


def _metric(value):
    return "—" if value is None or not np.isfinite(value) else f"{value:.4f}"


def _markdown(headers, rows):
    lines = ["|" + "|".join(headers) + "|", "|" + "|".join("---" for _ in headers) + "|"]
    return lines + ["|" + "|".join(str(cell).replace("|", "\\|") for cell in r) + "|" for r in rows]


def build_report(folder, rows_a, rows_b, audits, stage_rows, mini, old14, calibration):
    a = summarize(rows_a, "A", mini, old14)
    b = summarize(rows_b, "B", mini, old14)
    fields, states = prefix_audit(rows_b, audits, Gate(**calibration["gate"]))
    for task, episodes, summary in (("a", rows_a, a), ("b", rows_b, b)):
        table(folder / f"episodes_task_{task}.tsv.gz", episodes)
        table(folder / f"summary_task_{task}.tsv", summary)
    with (folder / "false_absent_prefix_audit.tsv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        writer.writerows(states)

    lines = [
        "# 两步感知型世界模型的分散多车回放",
        "",
        "03/04/05 用于训练与留一验证，07/01 是已知场景上的冻结复测。距离为离散机位之间的模拟米数。"
        "每个回合只执行选定路线的第一步，到站后用真实照片更新。第二步开环预测在读到中间照片之前完成。",
        "",
        "## 下一眼证据的预测",
        "",
        "只计终点被访问的车辆。槽分用已占槽得分分布的分位数比较，一步和开环两步分别评估。"
        "排序在同题同前缀、同路线长度、总里程相差 ≤5 米的路线间比较，目标事件是实际被访问车被确认或被排除。"
        "胜率按可比较前缀等权，平局半胜。",
        "",
        *_markdown(
            [
                "评测",
                "场景",
                "步数",
                "访问子集",
                "模型",
                "n",
                "槽分 / 最高分 MAE",
                "角度 MAE °",
                "确认 / 排除 Brier",
                "缺图 Brier",
                "可比路线对",
                "前缀胜率",
            ],
            [
                [
                    r["split"],
                    r["scene"],
                    r["horizon"],
                    r["subset"],
                    r["method"],
                    r["n"],
                    f"{_metric(r['slot_score_mae'])} / {_metric(r['max_cosine_mae'])}",
                    _metric(r["gap_mae_deg"]),
                    f"{_metric(r['confirm_brier'])} / {_metric(r['exclude_brier'])}",
                    _metric(r["missing_brier"]),
                    r["rank_pairs"],
                    _percentage(r["rank_prefix_mean"]),
                ]
                for r in stage_rows
            ],
        ),
        "",
        f"[第一关明细](stage1_prediction.tsv) 共 {len(stage_rows)} 行，另列事件发生率、预测概率与 NLL。",
        "",
        "## 闭环交付",
        "",
        "同一参考题先在 24 种摆位内平均，再按题等权。计数列均为题 × 摆位的回合数。"
        "在库保留率的分母为交付非空结果的在库回合。非空交付率、全部正确率和各类错误率以对应候选库全部回合为分母。"
        "实程含所有回合。封顶均程在正确交付时取实程，其余取 300 米。缺席回合只有正确报缺席可计入该项成功。",
        "",
        "任务 A 在库要求真车保留率 ≥95%，缺席要求误确认率 ≤2%。"
        "旧 18 维 ValueHead 在近观门控、pred/pred、两场合计下的任务 A 封顶均程是三车 84.47 米、四车 196.21 米。",
        "任务 B 继续回放直至规则 C 触发或预算耗尽。direct_8slot 在任务 B 用训练三场重训的版本是额外强对照。",
    ]
    if "parameters" in calibration:
        sizes = calibration["parameters"]
        lines += [
            "",
            f"世界模型 {sizes['world']:,} 个参数，共享身份信念头 {sizes['belief']:,} 个。"
            f"相同八槽输入的直接结局头 {sizes['direct_a']:,} 个参数。"
            f"两个任务共用同一份世界模型与信念头权重，信念温度 {calibration['temperature']:g} "
            "由训练三场的折外真实状态校准。每次规划按菜单全程计费。",
            "",
            "下表按同题同摆位计算。正值表示两步世界模型节省的封顶米数。"
            "比较里程时须同时核对同库的保留率、缺席误确认率和交付率。",
            "",
        ]
        deltas = []
        for task, summary in (("A", a), ("B", b)):
            indexed = {(r["group"], r["gallery"], r["method"]): r for r in summary}
            for group in ("all", "Mini35", "old14"):
                for gallery in ("present3", "present4", "absent3"):
                    wm = indexed.get((group, gallery, "wm_2step"))
                    if wm is None:
                        continue
                    for method in (
                        "value_predictor_v1",
                        "direct_8slot",
                        "direct_8slot_retrained",
                        "wm_1step",
                    ):
                        baseline = indexed.get((group, gallery, method))
                        if baseline:
                            deltas.append(
                                [
                                    task,
                                    group,
                                    gallery,
                                    method,
                                    f"{baseline['capped_m'] - wm['capped_m']:.2f}",
                                    wm["correct_n"] - baseline["correct_n"],
                                ]
                            )
        lines += _markdown(
            ["任务", "题组", "候选库", "比较策略", "每题节省 m", "净增正确回合"], deltas
        )
    for task, records in (("A", a), ("B", b)):
        for mode in sorted({r["mode"] for r in records}):
            for group in GROUPS:
                sub = [r for r in records if r["mode"] == mode and r["group"] == group]
                if not sub:
                    continue
                lines += ["", f"### 任务 {task} · {mode} · {group}", ""]
                present = [r for r in sub if r["gallery"] != "absent3"]
                if task == "A":
                    header = [
                        "策略",
                        "在库",
                        "题 / 回合",
                        "真车保留率",
                        "非空交付率",
                        "全部正确率",
                        "错名单 / 错认 / 误缺席 / 未决",
                        "封顶 / 实程 m",
                    ]
                    body = [
                        [
                            r["method"],
                            r["gallery"],
                            f"{r['n_queries']} / {r['n_episodes']}",
                            _percentage(r["retention"]),
                            _percentage(r["nonempty_rate"]),
                            _percentage(r["correct_rate"]),
                            f"{r['wrong_shortlist_n']} / {r['wrong_confirm_n']} / {r['false_absent_n']} / {r['continue_n']}",
                            f"{r['capped_m']:.2f} / {r['actual_m']:.2f}",
                        ]
                        for r in present
                    ]
                else:
                    header = [
                        "策略",
                        "在库",
                        "题 / 回合",
                        "正确唯一确认率",
                        "错认数",
                        "误报缺席数",
                        "未决率",
                        "封顶 / 实程 m",
                    ]
                    body = [
                        [
                            r["method"],
                            r["gallery"],
                            f"{r['n_queries']} / {r['n_episodes']}",
                            _percentage(r["correct_confirm_rate"]),
                            r["wrong_confirm_n"],
                            r["false_absent_n"],
                            _percentage(r["undecided_rate"]),
                            f"{r['capped_m']:.2f} / {r['actual_m']:.2f}",
                        ]
                        for r in present
                    ]
                lines += _markdown(header, body)
                lines += [""]
                lines += _markdown(
                    [
                        "策略",
                        "缺席回合",
                        "正确报缺席率",
                        "误确认数 / 率",
                        "待核实名单数",
                        "未决率",
                        "封顶 / 实程 m",
                    ],
                    [
                        [
                            r["method"],
                            r["n_episodes"],
                            _percentage(r["correct_absent_rate"]),
                            f"{r['false_confirm_n']} / {_percentage(r['false_confirm_rate'])}",
                            r["pending_absent_n"],
                            _percentage(r["undecided_rate"]),
                            f"{r['capped_m']:.2f} / {r['actual_m']:.2f}",
                        ]
                        for r in sub
                        if r["gallery"] == "absent3"
                    ],
                )
    unique = {(r["mode"], r["scene"], r["query"], r["gallery"], r["prefix"]) for r in states}
    lines += [
        "",
        "## 任务 B 的在库误报缺席",
        "",
        f"共 {len(audits)} 次误报，覆盖 {len(unique)} 个不同的同题同库已观察前缀。"
        "逐条用真实分数、缺口与冻结规则 C 复核。表中到达数为 0 表示该策略未走到这个前缀。"
        "同一前缀允许多个摆位共用。[各策略的到达次数和门控复核](false_absent_prefix_audit.tsv)",
        "",
        "[任务 A 汇总](summary_task_a.tsv) · [任务 B 汇总](summary_task_b.tsv) · "
        "[任务 A 逐回合](episodes_task_a.tsv.gz) · [任务 B 逐回合](episodes_task_b.tsv.gz)",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
