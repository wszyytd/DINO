"""Summarize identity retention and view coverage in the heading replay."""

from collections import defaultdict

from .four_view_memory import VIEWS
from .prototype_memory import retention_tables


HEADING_REPLACEMENTS = ("heading_keep_older", "heading_keep_spread")


def _query_name(row):
    return f"{row['view']} {row['query'].rsplit(':', 1)[-1]}"


def _near(gap, near):
    return gap is not None and gap <= near


def _camera_names(cameras):
    return ", ".join(f"{camera:02d}" for camera in cameras) or "—"


def _readout(score):
    cameras = _camera_names(pick["camera"] for pick in score["selected"])
    decision = {"target": "对", "other": "错车", "null": "无匹配"}[score["decision"]]
    return f"{decision} ({cameras})"


def report_heading(summary, rows, events, near):
    by_step = defaultdict(list)
    final_steps = {}
    for row in rows:
        key = row["route"], row["sequence"]
        step = row["step"]
        by_step[(*key, step)].append(row)
        final_steps[key] = max(step, final_steps.get(key, step))

    lines = ["# 实验八 · 预测朝向与固定四格记忆", "",
             "复用地点 64 的两条交替写入序列、独立查询照片和第 100 轮 Writer、Reader。",
             f"预测朝向组以 {near:g}° 为同车判重阈值，查询时按预测角差从两辆车的记忆里各选一份原型。",
             "满仓遇到新方向时，两种腾位规则都先在五份原型中找到角差最小的一对。"
             "保留较早组移除该对中后来的原型。删夹心组移除该对中距离另外三份原型更近的一份。",
             "真实方位用于位姿对照和覆盖统计。身份成绩由同一个 Reader 打分。",
             "", "## 身份成绩", ""]
    lines.extend(retention_tables(summary))
    lines.extend(["", f"## 末步方向覆盖（真实角差 ≤ {near:g}°）", "",
                  "每个单元格统计某方向两道查询中，两辆候选车的记忆里都存有近图的题数。"
                  "最后两列检查实际选到的原型是否也够近，以及这些题有多少认对。",
                  "", "| 车辆组 | 序列 | 方法 | 正车头 | 左前侧 | 左后侧 | 正车尾 | 两车都读近图 | 读近图中判对 |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for item in summary:
        group, sequence, method = item["route"], item["sequence"], item["method"]
        last = by_step[group, sequence, final_steps[group, sequence]]
        near_reads = [r["scores"][method] for r in last
                      if all(_near(p["angle_gap"], near) for p in r["scores"][method]["selected"])]
        coverage = []
        for view, _, _ in VIEWS:
            scores = [r["scores"][method] for r in last if r["view"] == view]
            covered = sum(all(_near(gap, near) for gap in s["closest_available_gaps"]) for s in scores)
            coverage.append(f"{covered}/{len(scores)}" if scores else "—")
        correct = sum(s["decision"] == "target" for s in near_reads)
        lines.append("| " + " | ".join([
            group, sequence, method, *coverage, f"{len(near_reads)}/{len(last)}",
            f"{correct}/{len(near_reads)}" if near_reads else "—",
        ]) + " |")

    lines.extend(["", "## 两种预测朝向腾位规则判定不同的末步题", "",
                  "括号内按候选车 A、B 的顺序列出 Reader 实际读取的机位。",
                  "", "| 车辆组 | 序列 | 查询 | 保留较早 | 删夹心 |",
                  "| --- | --- | --- | --- | --- |"])
    disagreements = []
    for (group, sequence), step in final_steps.items():
        for row in by_step[group, sequence, step]:
            older, spread = (row["scores"][method] for method in HEADING_REPLACEMENTS)
            if older["decision"] != spread["decision"]:
                disagreements.append(
                    f"| {group} | {sequence} | {_query_name(row)} | {_readout(older)} | {_readout(spread)} |")
    lines.extend(disagreements or ["| — | — | 无 | — | — |"])

    lines.extend(["", "## 每次预测朝向腾位后的覆盖变化", "",
                  "只统计本次写入的候选车。新增和丢失指该车记忆对指定查询是否跨过近图阈值，"
                  "由真实角差计算。写入图和查询图分开记录。",
                  "", "| 车辆组 | 序列 | 步 | 写入候选 | 方法 | 写入 / 移除 | 该车剩余机位 | 新增近图的查询 | 失去近图的查询 |",
                  "| --- | --- | ---: | --- | --- | --- | --- | --- | --- |"])
    evictions = []
    for row in events:
        for method in HEADING_REPLACEMENTS:
            event = row["writes"][method]
            if "evicted_camera" not in event:
                continue
            group, sequence, step = row["route"], row["sequence"], row["step"]
            candidates = by_step[group, sequence, step][0]["candidates"]
            bank = event["banks"][candidates.index(row["identity"])]
            gains, losses = [], []
            for change in event["coverage_changes"]:
                (gains if _near(change["after_gap"], near) else losses).append(_query_name(change))
            car = row["identity"].rsplit(":", 1)[-1]
            evictions.append(
                f"| {group} | {sequence} | {step} | {car} | {method} | "
                f"{row['camera']:02d} / {event['evicted_camera']:02d} | {_camera_names(bank)} | "
                f"{'、'.join(gains) or '—'} | {'、'.join(losses) or '—'} |")
    lines.extend(evictions or ["| — | — | — | — | 无 | — | — | — | — |"])
    lines.extend(["", "逐步原型状态和覆盖变化见 writes.json。每道题的选图、实际角差及原始身份分见 questions.json。", ""])
    return "\n".join(lines)
