"""Tables and plots for the discrete viewpoint replay."""

import csv
import gzip

from .active_view_metrics import STEPS
from .osnet_slot_memory import READS

ORDER = (
    "sequential",
    "direct_low_orbit",
    "direct_low_rotations",
    "random",
    "max_coverage",
    "active_top1",
    "active_weighted",
)


def write_report(folder, summary, steps, cases):
    indexed = {
        (r["head"], r["planner"], r["strategy"], r["cohort"], r["reader"], r["step"]): r
        for r in steps
    }
    lines = [
        "# scene_07 主动选点回放",
        "",
        "首帧为 descent_000，第 1 次观察累计 0 米。每回合看 25 个不同机位，每车 8 槽，四选一。"
        "A/C 子集保留全部四辆候选。两种读法共用同一条路线，主动选点用当前 max_cosine 的四车得分。",
        "",
        "表中各步为答对数 / 自此稳定答对数。稳定要求持续正确至第 25 步。"
        "稳定步数和米数在末步正确的回合上计算，节省量仅比较两条路线末步都正确的同题。正数表示比 direct_low_orbit 省。"
        "固定路线的规划口径共用一行。随机路线列 10 个种子均值，低空轮换列 18 个不同起始落点均值。",
        "",
    ]
    for cohort in ("all70", "AC34"):
        for head in ("uniform", "balanced", "truth"):
            for reader in READS:
                lines.extend(
                    [
                        f"## {cohort} · {head} 写读 · {reader}",
                        "",
                        "| 策略 | 规划方向 | "
                        + " | ".join(map(str, STEPS))
                        + " | 稳定步均值 / 中位 | 稳定均距 m | 共同比对题数 | 省步 / 省米 |",
                        "|---|---|" + "---:|" * (len(STEPS) + 4),
                    ]
                )
                for s in summary:
                    if (s["cohort"], s["head"], s["reader"]) != (cohort, head, reader):
                        continue
                    p = s["planner"]
                    name = s["strategy"]
                    sequence = [indexed[head, p, name, cohort, reader, i] for i in STEPS]
                    vals = [f"{a['correct']:g}/{a['stable']:g}" for a in sequence]
                    lines.append(
                        f"| {name} | {p} | "
                        + " | ".join(vals)
                        + f" | {s['stable_step_mean']:.2f} / {s['stable_step_median']:g} | "
                        f"{s['stable_m_mean']:.1f} | {s['paired_resolved_per_trial']:g} | {s['steps_saved_vs_direct']:+.2f} / {s['meters_saved_vs_direct']:+.1f} |"
                    )
                lines.append("")
    lines.extend(
        [
            "## 预测规划比真值规划晚稳定的实例",
            "",
            "同一预测头写读、同一策略内取稳定延迟最大的一题，末步仍错优先计为第 26 步，表内以“未稳定”标记。",
            "",
            "| 头、策略、读法 | 题号 | 首次分路步 | 预测 / 真值机位 | 预测 / 真值稳定步 |",
            "|---|---|---:|---|---|",
        ]
    )
    for r in cases:
        lines.append(
            f"| {r['head']} {r['strategy']} {r['reader']} | {r['query']} | {r['first_different_step']} | "
            f"{r['predicted_view']} / {r['truth_plan_view']} | {r['predicted_first_stable'] or '未稳定'} / {r['truth_plan_first_stable'] or '未稳定'} |"
        )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with gzip.open(folder / "paired.tsv.gz", "rt", encoding="utf8") as f:
        details = list(csv.DictReader(f, delimiter="\t"))
    lines = [
        "# 白色 Charger A/C 四选一 · 相对固定低空环绕的逐题变化",
        "",
        "每行均比较同一方向头、读法、第 t 次观察。距离列为 34 题内策略 / 固定路线的平均累计三维直线米数。"
        "简写 003A 对应 probe_003/scene_07:A。每题的精确距离与机位见 observations.tsv.gz。"
        "轮换低空起点和随机路线的逐次配对详见 paired.tsv.gz。",
        "",
        "| 写读头 | 规划 | 策略 | 读法 | 观察次数 | 答对 / 稳定 | 基线答对 / 稳定 | 当步救回 | 当步损失 | 稳定救回 | 稳定损失 | 平均累计米数 策略 / 固定 |",
        "|---|---|---|---|---:|---:|---:|---|---|---|---|---:|",
    ]

    def compact(v):
        return ", ".join(q.split("/")[0][6:] + q[-1] for q in v.split()) or "—"

    for d in details:
        h, p, s, co, r = (d[k] for k in ("head", "planner", "strategy", "cohort", "read"))
        i = int(d["step"])
        if co != "AC34" or i not in (1, 2, 3, 5, 7) or d["trial"] != "0":
            continue
        a = indexed[h, p, s, co, r, i]
        b = indexed[h, "fixed", "direct_low_orbit", co, r, i]
        lines.append(
            f"| {h} | {p} | {s} | {r} | {i} | {a['correct']:g} / {a['stable']:g} | {b['correct']:g} / {b['stable']:g} | "
            + (
                "分试次 | 分试次 | 分试次 | 分试次"
                if s in ("direct_low_rotations", "random")
                else " | ".join(
                    compact(d[k])
                    for k in ("corrected", "broken", "stable_corrected", "stable_broken")
                )
            )
            + f" | {a['mean_m']:.2f} / {b['mean_m']:.2f} |"
        )
    (folder / "paired_ac.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def plots(folder, steps, distances):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for cohort, denom in (("all70", 70), ("AC34", 34)):
        for axis in ("step", "meters"):
            fig, axes = plt.subplots(
                3, 2, figsize=(13, 10), sharex=True, sharey=True, layout="constrained"
            )
            for row, head in enumerate(("uniform", "balanced", "truth")):
                for col, reader in enumerate(READS):
                    ax = axes[row, col]
                    src = steps if axis == "step" else distances
                    filtered = [
                        r
                        for r in src
                        if r["cohort"] == cohort and r["reader"] == reader and r["head"] == head
                    ]
                    for ix, policy in enumerate(ORDER):
                        for planner in ("fixed", "predicted", "truth"):
                            group = [
                                r
                                for r in filtered
                                if r["strategy"] == policy and r["planner"] == planner
                            ]
                            if group:
                                matched_truth = planner == "truth" and head != "truth"
                                ax.plot(
                                    [r[axis] for r in group],
                                    [
                                        100
                                        * (
                                            r["correct"] / denom
                                            if axis == "step"
                                            else r["accuracy"]
                                        )
                                        for r in group
                                    ],
                                    label=policy + (" (true plan)" if matched_truth else ""),
                                    color=f"C{ix}",
                                    linestyle="--" if matched_truth else "-",
                                    linewidth=1.4,
                                    drawstyle="steps-post",
                                )
                    ax.set(title=f"{head} / {reader}", ylim=(0, 102))
                    if axis == "meters":
                        ax.set_xlim(0, max(r["meters"] for r in filtered))
                    ax.grid(alpha=0.2)
                    if col == 0:
                        ax.set_ylabel("Correct (%)")
                    if row == 2:
                        ax.set_xlabel(
                            "Observations" if axis == "step" else "Cumulative 3D distance (m)"
                        )
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8)
            fig.suptitle(f"scene_07 / {cohort}")
            fig.savefig(folder / f"{cohort}_{axis}.png", dpi=140)
            plt.close(fig)
