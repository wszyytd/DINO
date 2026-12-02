"""Three-cohort tables and question-level evidence for the frozen readouts."""

from collections import defaultdict
import json
from statistics import mean
import numpy as np

from .five_scene_readout import (
    COHORTS,
    LABELS,
    READERS,
    READS,
    gap_bins,
    gallery_trials,
    open_metrics,
)
from .region_ab_data import write_json


def winner(r, reader):
    return LABELS[int(np.argmax(r["scores"][reader]))]


def closed_summary(rows, reader):
    matrix = {c: dict.fromkeys(LABELS, 0) for c in LABELS}
    for r in rows:
        matrix[r["truth"]][winner(r, reader)] += 1
    recalls = [m[c] / sum(m.values()) for c, m in matrix.items() if sum(m.values())]
    return dict(
        n=len(rows),
        correct=sum(matrix[c][c] for c in LABELS),
        macro_recall=mean(recalls),
        confusion=matrix,
    )


def compare(rows, base, new):
    gained, lost = [], []
    for r in rows:
        old, now = winner(r, base) == r["truth"], winner(r, new) == r["truth"]
        if old != now:
            (gained if now else lost).append(r["query"])
    return dict(n=len(rows), rescued=gained, lost=lost)


def history(rows, archive_file):
    tasks = {7: "descent7", 25: "natural25", 33: "natural33"}
    current = {
        (r["task"], r["mode"], r["query"]): r
        for r in rows
        if r["encoder"] == "osnet" and r["scene"] == "scene_07" and r["task"] in tasks.values()
    }
    details = []
    with archive_file.open(encoding="utf8") as f:
        for line in f:
            old = json.loads(line)
            if (
                old["cohort"] != "low70"
                or old["memory"] != "3d_fuse@8"
                or old["condition"] not in ("true/true", "pred/pred")
            ):
                continue
            task = tasks[old["step"]]
            r = current.get((task, old["condition"], old["query"]))
            if r is None:
                continue
            reader = old["reader"]
            difference = float(np.max(np.abs(np.array(old["scores"]) - r["scores"][reader])))
            if old["step"] == 7 and difference > 1e-5:
                raise ValueError("unaffected scene_07 descent baseline differs from archive")
            details.append(
                dict(
                    task=task,
                    mode=r["mode"],
                    reader=reader,
                    query=r["query"],
                    truth=r["truth"],
                    archive_prediction=old["prediction"],
                    new_prediction=winner(r, reader),
                    max_abs_score_difference=difference,
                )
            )
    groups = defaultdict(list)
    for d in details:
        groups[(d["task"], d["mode"], d["reader"])].append(d)
    if len(groups) != 12 or any(
        len({d["query"] for d in g}) != 68 or len(g) != 68 for g in groups.values()
    ):
        raise ValueError("expected 68 paired historical questions per step/mode/direct reader")
    summary = [
        dict(
            task=t,
            mode=m,
            reader=r,
            n=len(g),
            archive_correct=sum(d["archive_prediction"] == d["truth"] for d in g),
            recomputed_correct=sum(d["new_prediction"] == d["truth"] for d in g),
        )
        for (t, m, r), g in groups.items()
    ]
    return dict(summary=summary, details=details)


def sensitivity(rows):
    keyed = {(r["scene"], r["encoder"], r["task"], r["mode"], r["query"]): r for r in rows}
    groups = defaultdict(list)
    for r in rows:
        if r["mode"] != "pred/pred":
            continue
        s, e, t, k = r["scene"], r["encoder"], r["task"], r["query"]
        actual = keyed[s, e, t, "true/true", k]
        for reader in READERS:
            groups[s, e, t, reader].append(
                (k, winner(actual, reader) == r["truth"], winner(r, reader) == r["truth"])
            )
    return [
        dict(
            scene=s,
            encoder=e,
            task=t,
            reader=reader,
            n=len(g),
            rescued=[k for k, a, b in g if b and not a],
            lost=[k for k, a, b in g if a and not b],
        )
        for (s, e, t, reader), g in groups.items()
    ]


def summarize(rows, lock, folder):
    groups = defaultdict(list)
    for r in rows:
        cohort = next(c for c, scenes in COHORTS.items() if r["scene"] in scenes)
        groups[(r["encoder"], r["task"], r["mode"], cohort)].append(r)
    summary, paired = [], []
    with (folder / "absent_trials.jsonl").open("w", encoding="utf8") as out:
        for (encoder, task, mode, cohort), group in groups.items():
            group_id = dict(encoder=encoder, task=task, mode=mode, cohort=cohort)
            for reader in READERS:
                threshold = lock["thresholds"][encoder][reader]
                trials = []
                for r in group:
                    bank_trials = gallery_trials(r["scores"][reader], r["truth"])
                    trials.extend(bank_trials)
                    for t in bank_trials:
                        decision = t["winner"] if t["score"] >= threshold else "ABSENT"
                        out.write(
                            json.dumps(
                                dict(
                                    **group_id,
                                    reader=reader,
                                    query=r["query"],
                                    scene=r["scene"],
                                    threshold=threshold,
                                    decision=decision,
                                    **t,
                                ),
                                separators=(",", ":"),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                summary.append(
                    dict(
                        **group_id,
                        reader=reader,
                        closed=closed_summary(group, reader),
                        open=open_metrics(trials, threshold),
                    )
                )
            for bin_name in ("all", "seen_le30", "blind_gt45", "blind_gt60"):
                sub = [r for r in group if bin_name in gap_bins(r["gap_deg"])]
                for base in READS:
                    paired.append(
                        dict(
                            **group_id,
                            base=base,
                            gap_bin=bin_name,
                            **compare(sub, base, "geometry"),
                        )
                    )
    with (folder / "questions.jsonl").open("w", encoding="utf8") as out:
        for r in rows:
            out.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    write_json(folder / "summary.json", summary)
    write_json(folder / "paired.json", paired)
    write_json(folder / "direction_sensitivity.json", sensitivity(rows))
    return summary, paired


def table(entries, fields, cell):
    piv = defaultdict(dict)
    for e in entries:
        piv[tuple(e[k] for k in fields)][e["cohort"]] = cell(e)
    lines = [
        "| " + " / ".join(fields) + " | 训练场 03/04/05 | 已调参验证场 07 | 首次盲测验证场 01 |",
        "|---|---:|---:|---:|",
    ]
    for key, values in sorted(piv.items()):
        lines.append(
            "| " + " / ".join(key) + " | " + " | ".join(values.get(c, "—") for c in COHORTS) + " |"
        )
    return lines


def render(folder, summary, paired, old, lock):
    def closed(e):
        m = e["closed"]
        return f"{m['correct']}/{m['n']} · {m['macro_recall']:.1%}"

    def rejection(e):
        m = e["open"]
        return (
            f"{m['false_accept']}/{m['absent_n']} ({m['fpr']:.1%}) · "
            f"{m['false_reject']}/{m['present_n']} ({m['frr']:.1%}) · "
            f"{m['balanced_accuracy']:.1%} · {m['identity_balanced_accuracy']:.1%}"
        )

    def flips(e):
        return f"+{len(e['rescued'])} / −{len(e['lost'])} ({e['n']})"

    fields = ("encoder", "task", "mode", "reader")
    lines = [
        "# 五场 v1 冻结读出对照",
        "",
        f"每车 8 槽，核宽 {lock['width_deg']}°。OSNet 每槽 512 维，DINOv2 前景均值每槽 768 维。"
        "两种编码器各自使用相同的写入和查询集合。",
        "",
        "## 四车在库识别",
        "",
        "每格依次为答对数/题数、四车宏召回。训练场只跑真值方向。",
        "",
        *table(summary, fields, closed),
        "",
        "## 留一车候选库拒识",
        "",
        "依次为缺席误认数/缺席数（FPR）、在库误拒数/在库数（FRR）、"
        "在库/缺席二分类平衡准确率、含身份的五类宏召回。各读出阈值见 calibration.json。",
        "",
        *table(summary, fields, rejection),
        "",
        "## 几何插值相对直读的逐题变化",
        "",
        "每格为救回 / 损失（分母）。>60° 是 >45° 的子集。题号见 paired.json。",
        "",
        *table(paired, ("encoder", "task", "mode", "base", "gap_bin"), flips),
        "",
        "## scene_07 同一批 68 题的历史核对",
        "",
        "旧归档和本轮使用相同 68 题，本轮写入也剔除了 orbit_008/A。",
        "",
        "| 阶段 | 方向 | 直读 | 归档答对 | 重算答对 |",
        "|---|---|---|---:|---:|",
    ]
    for d in old["summary"]:
        lines.append(
            f"| {d['task']} | {d['mode']} | {d['reader']} | {d['archive_correct']}/68 | {d['recomputed_correct']}/68 |"
        )
    lines.extend(
        [
            "",
            "方向替换的逐题救回与损失见 direction_sensitivity.json。",
            "高角查询来自扣掉整段下降后的下降轨。ABSENT 只表示候选库缺席。",
            "",
        ]
    )
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")
