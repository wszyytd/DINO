"""Episode-level outcomes, rotation averages, online curves and auditable examples."""

import csv
from itertools import product

import numpy as np

from .five_scene_readout import LABELS
from .online_stopping_replay import CORE, TWINS
from .online_stopping_rules import ABSENT, Evidence, Gate, decide, plausible
from .region_ab_data import write_json


CHECKPOINTS = (3, 5, 7, 10, 25)
OUTCOMES = (
    "true_commit",
    "false_commit",
    "false_absent",
    "true_absent",
    "twin_false_accept",
    "non_twin_false_accept",
)
ERRORS = ("false_commit", "false_absent", "twin_false_accept", "non_twin_false_accept")
EPISODE_FIELDS = (
    "scene",
    "strategy",
    "trial",
    "rule",
    "cap",
    "query",
    "truth",
    "truth_twin",
    "gallery",
    "outcome",
    "answer",
    "step",
    "meters",
    "frame",
)


def tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def outcomes(t, pred):
    result = np.full(len(pred), "insufficient", dtype="U22")
    assigned = pred >= 0
    result[~t.absent & assigned & (pred == t.truth)] = "true_commit"
    result[~t.absent & assigned & (pred != t.truth)] = "false_commit"
    result[(~t.absent) & (pred == ABSENT)] = "false_absent"
    result[t.absent & (pred == ABSENT)] = "true_absent"
    result[t.absent & assigned] = "non_twin_false_accept"
    partners = [LABELS.index(c) for c in TWINS[t.scene]]
    twin_substitute = t.twin & np.isin(pred, partners) & (pred != t.truth)
    result[t.absent & assigned & twin_substitute] = "twin_false_accept"
    return result


def save_trace(folder, traces, frames):
    first = traces[0]
    np.savez_compressed(
        folder / f"{first.scene}_{first.strategy}.npz",
        frames=np.array(frames),
        labels=np.array(LABELS),
        queries=np.array(first.queries),
        truth=first.truth,
        absent=first.absent,
        truth_twin=first.twin,
        trials=[t.trial for t in traces],
        routes=np.stack([t.routes for t in traces]),
        meters=np.stack([t.meters for t in traces]),
        scores=np.stack([t.scores for t in traces]),
        gap_degrees=np.stack([t.gaps for t in traces]),
    )


def summarize(traces, lock, frames, episode_writer):
    t = traces[0]
    trials = len(traces)
    groups = [Evidence.from_trace(trace) for trace in traces]
    meters = np.concatenate([trace.meters for trace in traces])
    rows = []
    for op in lock["operating_points"]:
        gate = Gate(**op["gate"])
        times, values = [], []
        for trace, e in zip(traces, groups, strict=True):
            steps, pred = decide(e, gate)
            code = outcomes(trace, pred)
            times.append(steps)
            values.append(code)
            for j, (k, p) in enumerate(zip(steps, pred, strict=True)):
                episode_writer.writerow(
                    (
                        t.scene,
                        t.strategy,
                        trace.trial,
                        gate.rule,
                        op["cap"],
                        trace.queries[j],
                        LABELS[trace.truth[j]],
                        int(trace.twin[j]),
                        "absent" if trace.absent[j] else "present",
                        code[j],
                        LABELS[p] if p >= 0 else ("ABSENT" if p == ABSENT else "INSUFFICIENT"),
                        k,
                        trace.meters[j, k - 1],
                        frames[trace.routes[j, k - 1]],
                    )
                )
        times, codes = np.concatenate(times), np.concatenate(values)
        for cohort, missing in product(("all", "twin"), (False, True)):
            mask = t.absent == missing
            if cohort == "twin":
                mask &= t.twin
            n = int(mask.sum())
            if not n:
                continue
            mask = np.tile(mask, trials)
            horizon, which, distance = times[mask], codes[mask], meters[mask]
            for k in range(1, distance.shape[1] + 1):
                stopped = (horizon <= k) & (which != "insufficient")
                end = np.minimum(horizon, k)
                travel = distance[np.arange(len(end)), end - 1]
                counts = {name: int(np.sum(stopped & (which == name))) for name in OUTCOMES}
                correct = counts["true_commit"] + counts["true_absent"]
                error = sum(counts[s] for s in ERRORS)
                denom = n * trials
                rows.append(
                    dict(
                        scene=t.scene,
                        mode=t.mode,
                        strategy=t.strategy,
                        rule=gate.rule,
                        cap=op["cap"],
                        cohort=cohort,
                        gallery="absent" if missing else "present",
                        step=k,
                        n_queries=n,
                        n_offsets=trials,
                        n_trials=denom,
                        **counts,
                        insufficient=denom - correct - error,
                        correct_rate=correct / denom,
                        wrong_rate=error / denom,
                        insufficient_rate=(denom - correct - error) / denom,
                        stopped_mean_step=float(end[stopped].mean()) if stopped.any() else None,
                        stopped_mean_m=float(travel[stopped].mean()) if stopped.any() else None,
                        budget_mean_step=float(end.mean()),
                        budget_mean_m=float(travel.mean()),
                    )
                )
    return rows


def plot_curves(folder, rows, scene, rule, cap):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(9, 9), sharex=True, sharey=True)
    for panel, (cohort, gallery) in zip(
        axes, product(("all", "twin"), ("present", "absent")), strict=True
    ):
        for ax, strategy in zip(panel, CORE, strict=True):
            selected = [
                r
                for r in rows
                if (r["scene"], r["rule"], r["cap"], r["cohort"], r["gallery"], r["strategy"])
                == (scene, rule, cap, cohort, gallery, strategy)
                and r["step"] <= 15
            ]
            for key, color in (
                ("correct", "#1265a1"),
                ("wrong", "#bd3930"),
                ("insufficient", "#626b73"),
            ):
                ax.step(
                    [r["step"] for r in selected],
                    [r[key + "_rate"] for r in selected],
                    where="post",
                    color=color,
                    label=key,
                )
            ax.set_title(f"{cohort} / target {gallery} (n={selected[0]['n_queries']})", fontsize=10)
            ax.set(xlim=(1, 15), ylim=(-0.025, 1.025), xticks=(1, 3, 5, 7, 10, 15))
            ax.grid(alpha=0.2)
    for ax, strategy in zip(axes[0], CORE, strict=True):
        ax.set_title(strategy + "\n" + ax.get_title())
    for ax in axes[-1]:
        ax.set_xlabel("Observations")
    for ax in axes[:, 0]:
        ax.set_ylabel("Fraction of all episodes")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", fontsize=8)
    fig.suptitle(f"{scene} | rule {rule} | training error cap {cap:.0%}")
    fig.tight_layout(rect=(0, 0.035, 1, 0.955))
    fig.savefig(folder / f"{scene}_{rule}_{round(100 * cap)}pct.png", dpi=145)
    plt.close(fig)


def example(folder, trace, frames, gate, cap):
    import matplotlib.pyplot as plt

    evidence = Evidence.from_trace(trace)
    steps, pred = decide(evidence, gate)
    ids = np.flatnonzero(trace.twin & ~trace.absent)
    # Deterministic illustration, with a real abstention/failure fallback.
    good = ids[pred[ids] == trace.truth[ids]]
    later = good[steps[good] > 1]
    j = int((later if len(later) else good if len(good) else ids)[0])
    count = steps[j]
    scores, gaps = trace.scores[j, :count], trace.gaps[j, :count]
    suspects = plausible(scores, gaps, gate)
    status = outcomes(trace, pred)[j]
    p = pred[j]
    answer = LABELS[p] if p >= 0 else ("ABSENT" if p == ABSENT else "INSUFFICIENT")
    rows = []
    for i, (sc, gp, remaining) in enumerate(zip(scores, gaps, suspects, strict=True)):
        rows.append(
            dict(
                step=i + 1,
                frame=frames[trace.routes[j, i]],
                meters=float(trace.meters[j, i]),
                leader=LABELS[evidence.winner[j, i]],
                margin=float(evidence.margin[j, i]),
                leader_gap_deg=float(evidence.winner_gap[j, i]),
                suspects="".join(c for c, keep in zip(LABELS, remaining, strict=True) if keep),
                decision=status if i + 1 == count else "continue",
                online_answer=answer if i + 1 == count else "INSUFFICIENT",
                **{f"score_{c}": float(v) for c, v in zip(LABELS, sc, strict=True)},
                **{f"gap_deg_{c}": float(v) for c, v in zip(LABELS, gp, strict=True)},
            )
        )
    title = f"{trace.scene} | {trace.queries[j]} | {status}"
    base = folder / f"{trace.scene}_example"
    write_json(
        base.with_suffix(".json"),
        dict(
            query=trace.queries[j],
            cap=cap,
            gate=vars(gate),
            answer=answer,
            truth=LABELS[trace.truth[j]],
            rows=rows,
        ),
    )
    tsv(base.with_suffix(".tsv"), rows)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, height_ratios=(2, 2, 1.4))
    x = np.arange(1, count + 1)
    for c, label in enumerate(LABELS):
        axes[0].plot(x, scores[:, c], ".-", label=label)
        axes[1].plot(x, gaps[:, c], ".-")
        axes[2].scatter(x[suspects[:, c]], np.full(suspects[:, c].sum(), c), s=20, color=f"C{c}")
    axes[0].axhline(gate.tau_s, linestyle=":", color="grey")
    axes[1].axhline(gate.theta_max, linestyle=":", color="grey")
    axes[0].legend(ncol=4)
    for ax, label in zip(
        axes, ("Cosine score", "Nearest slot (degrees)", "Plausible IDs"), strict=True
    ):
        ax.set_ylabel(label)
        ax.axvline(count, color="black", alpha=0.35)
    axes[2].set(
        yticks=range(4), yticklabels=LABELS, ylim=(-0.5, 3.5), xlabel="Visited station (in order)"
    )
    axes[2].set_xticks(x, [r["frame"] for r in rows], rotation=70, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(base.with_suffix(".png"), dpi=145)
    plt.close(fig)
    return dict(
        scene=trace.scene,
        query=trace.queries[j],
        result=str(status),
        step=int(count),
        frame=rows[-1]["frame"],
    )


def checkpoint_series(selected, key, groups):
    return " / ".join(
        f"{100 * np.mean([selected[g, k][key] for g in groups]):.1f}" for k in CHECKPOINTS
    )


def report(folder, encoder, rows, lock, examples):
    text = [
        "# 五场在线停机与候选身份排除",
        "",
        f"冻结 {encoder}、每车八槽三维融合、最大余弦读出及原有路线。"
        "在库四车，缺席时先移除真车再独立运行三车规划。两种回合各占一半。"
        "缺席指候选库缺席。每题从 descent_000 开始，首次触发即停止，第 25 步仍无结论记为弃权。",
        "",
        "## 训练场锁定的工作点",
        "",
        "03/04/05 使用真值写读与规划。每场 72 份查询。"
        "整回合误判包含错认、误报缺席和缺席误认。两个主路线分别受同一误判上限约束，各规则共用跨路线阈值。"
        "验证场全部使用 uniform 预测方向。2% / 5% 指训练约束，验证误判率以实测为准。",
        "",
        "|规则|上限|最高分下限|分差下限|领先车角度上限|缺席分数/角度上限|训练误判 direct / active|",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for op in lock["operating_points"]:
        g, risk = op["gate"], op["risk_by_route"]
        absent = "关闭" if g["tau_abs"] is None else f"{g['tau_abs']:.2f} / {g['theta_abs']:.0f}°"
        text.append(
            f"|{g['rule']}|{op['cap']:.0%}|{g['tau_s']:.3f}|{g['tau_m']:.3f}|"
            f"{g['theta_max']:.0f}°|{absent}|{risk[CORE[0]]:.1%} / {risk[CORE[1]]:.1%}|"
        )
    text += [
        "",
        "## 验证场在线结果",
        "",
        "下表为规则 C。在库列是已正确确认身份的比例，缺席列是已正确报告 ABSENT 的比例。"
        "各格依次为第 3、5、7、10、25 步。误判率按在库、缺席等权统计。"
        "规则 A、B 只允许确认身份，未触发会继续观察。完整分项与 18 个低空起点均值见 [逐步统计](curves.tsv)。",
        "",
        "|场景 / 子集|上限|路线|在库正确 %|缺席正确 %|合计误判 %|末步未决 %|已停平均步 / 米|",
        "|---|---:|---|---|---|---|---:|---|",
    ]
    for scene, cohort, cap, strategy in product(
        ("scene_07", "scene_01"), ("all", "twin"), (0.05, 0.02), CORE
    ):
        selected = {
            (r["gallery"], r["step"]): r
            for r in rows
            if (r["scene"], r["cohort"], r["cap"], r["strategy"], r["rule"])
            == (scene, cohort, cap, strategy, "C")
        }

        both = ("present", "absent")
        ends = [selected[g, 25] for g in both]
        undecided = np.mean([r["insufficient_rate"] for r in ends])
        weights = [r["n_trials"] - r["insufficient"] for r in ends]
        cost = "—"
        if sum(weights):
            step, meter = [
                sum(w * (r[key] or 0) for w, r in zip(weights, ends, strict=True)) / sum(weights)
                for key in ("stopped_mean_step", "stopped_mean_m")
            ]
            cost = f"{step:.2f} / {meter:.1f}"
        text.append(
            f"|{scene} / {cohort}|{cap:.0%}|{strategy}|{checkpoint_series(selected, 'correct_rate', ('present',))}|"
            f"{checkpoint_series(selected, 'correct_rate', ('absent',))}|{checkpoint_series(selected, 'wrong_rate', both)}|"
            f"{100 * undecided:.1f}|{cost}|"
        )
    text += [
        "",
        "![scene_07 规则 C，2% 工作点](figures/scene_07_C_2pct.png)",
        "",
        "![scene_01 规则 C，2% 工作点](figures/scene_01_C_2pct.png)",
        "",
        "## 规则与起点对照",
        "",
        "验证全卷第 25 步。每格为正确终止率 / 误判率，余下为弃权。两类回合等权。轮换列为 18 个起点的均值。",
        "",
        "|场景|训练上限|规则|直接低空|主动加权|低空起点轮换|",
        "|---|---:|---|---|---|---|",
    ]
    final = [r for r in rows if r["step"] == 25 and r["cohort"] == "all"]
    for scene, cap, rule in product(("scene_07", "scene_01"), (0.05, 0.02), "ABC"):
        cells = []
        for route in (*CORE, "direct_low_rotations"):
            pair = [
                r
                for r in final
                if (r["scene"], r["cap"], r["rule"], r["strategy"]) == (scene, cap, rule, route)
            ]
            cells.append(
                " / ".join(
                    f"{np.mean([r[key] for r in pair]):.1%}"
                    for key in ("correct_rate", "wrong_rate")
                )
            )
        text.append("|" + "|".join((scene, f"{cap:.0%}", rule, *cells)) + "|")
    text += [
        "",
        "## 双胞胎回合",
        "",
        "两例均固定为主动路线、规则 C、训练上限 2%。每场按题号选第一道第 2 步起正确停机的困难在库题，其次选任一正确题。"
        "若全部未确认，展示第一道困难题的实际结局。黑线是终止帧。疑似集合可重新进入，不参与写入和选点。",
    ]
    for ex in examples:
        text += [
            "",
            f"{ex['query']}，第 {ex['step']} 步 {ex['frame']}，结果 {ex['result']}。",
            "",
            f"![逐步证据](figures/{ex['scene']}_example.png)",
        ]
    text += [
        "",
        "## 数据与分母",
        "",
        "数据库最终统计保留 03/04/05、已调参 07 和既有读出盲测场 01 的场景标识。"
        "01 已被查看过，五场为同地图的不同背景。相邻探针与起点轮换不作为新的独立场景。",
        "",
        "[阈值及校准目标](calibration.json) · [曲线 JSON](curves.json) · "
        "[逐回合首次决策](episodes.tsv.gz) · [原始回放字段](protocol.json)。"
        "均值同时提供仅已停机和所有回合实际消耗两种口径。后者在未决时累计到当前预算。",
    ]
    (folder / "report.md").write_text("\n".join(text) + "\n", encoding="utf8")
