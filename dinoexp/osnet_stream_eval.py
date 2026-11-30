"""Score the same independent probes after each write and compare paired decisions."""

import json
from statistics import mean

import numpy as np

from .osnet_slot_memory import BOUNDED, READS, CarMemory


def flips(before, after, ids):
    return {
        "corrected": [k for k in ids if k not in before and k in after],
        "broken": [k for k in ids if k in before and k not in after],
    }


def memory_specs(plan):
    for k in plan["config"]["budgets"]:
        for writer in BOUNDED:
            yield f"{writer}@{k}", writer, k
    yield "ema@1", "ema", 1
    yield "unlimited", "unlimited", None


def check_reference(values, reference, plan):
    archived = np.asarray([r["spherical"]["scores"]["osnet_foreground"] for r in reference])
    if not np.allclose(values, archived, rtol=0, atol=1e-4):
        raise ValueError("step 25 unlimited nearest_3d candidate scores differ from ylbhpm2o")
    if [plan["labels"][i] for i in np.argmax(values, axis=1)] != plan["truth"]:
        raise ValueError("step 25 unlimited nearest_3d failed to reproduce all 70 predictions")


def replay(plan, features, folder, reference):
    ids, truth, labels = plan["query_ids"], plan["truth"], plan["labels"]
    samples = plan["samples"]
    query_features = np.stack([features[k] for k in ids])
    rays = np.array([samples[k]["body_direction"] for k in ids])
    frames = plan["natural"] + plan["tail"]
    results = {}
    with (folder / "questions.jsonl").open("w", encoding="utf8") as detail:
        for name, writer, capacity in memory_specs(plan):
            banks = {}
            for car in labels:
                size = capacity or sum(car in plan["writes"][f] for f in frames)
                banks[car] = CarMemory(writer, size, plan["config"])
            history = {r: [] for r in READS}
            for step, frame in enumerate(frames, 1):
                for car, k in plan["writes"][frame].items():
                    s = samples[k]
                    banks[car].write(features[k], s["body_direction"], s["azimuth"], s["quality"])
                reads = [banks[c].scores(query_features, rays) for c in labels]
                storage = {c: banks[c].storage() for c in labels}
                for reader in READS:
                    scores = np.column_stack([v[reader] for v in reads])
                    pred = [labels[i] for i in np.argmax(scores, axis=1)]
                    if name == "unlimited" and reader == "nearest_3d" and step == 25:
                        check_reference(scores, reference, plan)
                    matrix = {c: dict.fromkeys(labels, 0) for c in labels}
                    correct_ids = []
                    for k, t, p, v in zip(ids, truth, pred, scores, strict=True):
                        matrix[t][p] += 1
                        if t == p:
                            correct_ids.append(k)
                        row = dict(
                            memory=name,
                            reader=reader,
                            step=step,
                            frame=frame,
                            query=k,
                            truth=t,
                            prediction=p,
                            scores=v.tolist(),
                        )
                        detail.write(json.dumps(row, separators=(",", ":")) + "\n")
                    curve = history[reader]
                    change = (
                        flips(set(curve[-1]["correct_ids"]), set(correct_ids), ids)
                        if curve
                        else None
                    )
                    curve.append(
                        dict(
                            step=step,
                            frame=frame,
                            correct=len(correct_ids),
                            correct_ids=correct_ids,
                            macro_recall=mean(
                                row[c] / sum(row.values()) for c, row in matrix.items()
                            ),
                            confusion=matrix,
                            vs_previous=change,
                            storage=storage,
                        )
                    )
            results[name] = history
    return results


INTERVALS = ((7, 25), (25, 33))


def phase_tables(results, plan):
    ids = plan["query_ids"]
    transitions = {}
    for name, readers in results.items():
        transitions[name] = {}
        for reader, curve in readers.items():
            transitions[name][reader] = {
                f"{a}->{b}": flips(
                    set(curve[a - 1]["correct_ids"]), set(curve[b - 1]["correct_ids"]), ids
                )
                for a, b in INTERVALS
            }
    comparisons = []
    for k in plan["config"]["budgets"]:
        for left, right in [
            ("2d_best", "3d_best"),
            ("2d_fuse", "3d_fuse"),
            ("2d_best", "2d_fuse"),
            ("3d_best", "3d_fuse"),
        ]:
            for reader in READS:
                first, second = f"{left}@{k}", f"{right}@{k}"
                x, y = results[first][reader], results[second][reader]
                for a, b in INTERVALS:
                    xa, ya, xb, yb = (
                        set(v["correct_ids"]) for v in (x[a - 1], y[a - 1], x[b - 1], y[b - 1])
                    )
                    common = [q for q in ids if q in xa and q in ya]
                    endpoints = flips(xb, yb, ids)
                    retained = flips(xb, yb, common)
                    comparisons.append(
                        dict(
                            first=first,
                            second=second,
                            reader=reader,
                            start=a,
                            end=b,
                            first_correct=len(xb),
                            second_correct=len(yb),
                            net_correct=len(yb) - len(xb),
                            endpoint=endpoints,
                            initially_both_correct=len(common),
                            first_only_retained=retained["broken"],
                            second_only_retained=retained["corrected"],
                            net_retained=len(retained["corrected"]) - len(retained["broken"]),
                        )
                    )
    return transitions, comparisons


def format_ids(ids):
    return f"{len(ids)}（{'、'.join(ids)}）" if ids else "0"


def report(results, transitions, comparisons):
    lines = [
        "# scene_07 固定 OSNet 的流式记忆对照",
        "",
        "70 份低空独立查询。第 7 步为下降结束，第 25 步为自然流末步，第 33 步为单侧重复回放结束。",
        "",
        "| 记忆 | 读出 | 第 7 步 答对 / 平衡准确率 | 第 25 步 | 第 33 步 |",
        "|---|---|---:|---:|---:|",
    ]
    for name, reads in results.items():
        for reader, curve in reads.items():
            cells = [
                f"{curve[i - 1]['correct']}/70 · {curve[i - 1]['macro_recall']:.2%}"
                for i in (7, 25, 33)
            ]
            lines.append(f"| {name} | {reader} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## 每车记忆的字节数",
            "",
            "数组按同一槽格式分配。占用范围为该步四辆车中的最小值至最大值。",
            "",
            "| 记忆 | 预分配字节 / 车 | 自然流末步占用（外观 + 元数据） | 尾随末步占用（外观 + 元数据） |",
            "|---|---:|---:|---:|",
        ]
    )

    def span(values):
        return str(min(values)) if min(values) == max(values) else f"{min(values)}–{max(values)}"

    for name, reads in results.items():
        curve = reads["max_cosine"]
        capacity = span([s["allocated_bytes"] for s in curve[-1]["storage"].values()])
        cells = []
        for index in (24, 32):
            store = list(curve[index]["storage"].values())
            cells.append(
                " + ".join(
                    span([s[key] for s in store]) for key in ("appearance_bytes", "metadata_bytes")
                )
            )
        lines.append(f"| {name} | {capacity} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## 同一读出下的配对差值",
            "",
            "差值为右侧方案减左侧方案。“多保住”只计阶段起点双方都答对的查询。各题 ID 见 comparisons.json。",
            "",
            "| 左 → 右 | 读出 | 阶段 | 末步差几题 | 右独对 / 左独对 | 起点共同答对 | 多保住几题 |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for c in comparisons:
        e = c["endpoint"]
        lines.append(
            f"| {c['first']} → {c['second']} | {c['reader']} | {c['start']}→{c['end']} | "
            f"{c['net_correct']:+d} | {len(e['corrected'])} / {len(e['broken'])} | "
            f"{c['initially_both_correct']} | {c['net_retained']:+d} |"
        )
    lines.extend(
        [
            "",
            "### 策略间差异的逐题清单",
            "",
            "| 左 → 右 | 读出 | 阶段 | 末步右独对 | 末步左独对 | 仅右保住 | 仅左保住 |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for c in comparisons:
        cells = [
            c["endpoint"]["corrected"],
            c["endpoint"]["broken"],
            c["second_only_retained"],
            c["first_only_retained"],
        ]
        lines.append(
            f"| {c['first']} → {c['second']} | {c['reader']} | {c['start']}→{c['end']} | "
            + " | ".join(format_ids(x) for x in cells)
            + " |"
        )
    lines.extend(
        [
            "",
            "## 分阶段改对与改错的题号",
            "",
            "| 记忆 | 读出 | 阶段 | 原错改对 | 原对改错 |",
            "|---|---|---|---|---|",
        ]
    )
    for name, readers in transitions.items():
        for reader, periods in readers.items():
            for interval, change in periods.items():
                lines.append(
                    f"| {name} | {reader} | {interval} | {format_ids(change['corrected'])} | {format_ids(change['broken'])} |"
                )
    lines.extend(["", "![各步答对数和平衡准确率](curves.png)", ""])
    return "\n".join(lines)


def plot_curves(results, budgets, folder):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(14, 12), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 2, sharex=True)
    for row, (k, reader) in enumerate((k, r) for k in budgets for r in READS):
        for col, (metric, title) in enumerate(
            (("correct", "correct / 70"), ("macro_recall", "macro recall"))
        ):
            ax = axes[row, col]
            for name in [*(f"{w}@{k}" for w in BOUNDED), "ema@1", "unlimited"]:
                curve = results[name][reader]
                ax.plot(
                    [s["step"] for s in curve],
                    [s[metric] for s in curve],
                    label=name.split("@")[0],
                    lw=1.5,
                )
            for step in (7, 25):
                ax.axvline(step, color="grey", ls=":", lw=1)
            ax.set(
                title=f"K={k}   {reader}   |   {title}",
                ylim=(0, 71 if col == 0 else 1.02),
                xticks=(1, 7, 13, 19, 25, 29, 33),
            )
            ax.grid(alpha=0.2)
            if row == 3:
                ax.set_xlabel("write step")
    axes[0, 0].legend(fontsize=8, ncol=4)
    fig.savefig(folder / "curves.png", dpi=140)
