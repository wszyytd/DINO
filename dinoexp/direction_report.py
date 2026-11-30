"""Readable paired identity outcomes, with full query IDs in the machine-readable audit."""


def _qid(key):
    frame, identity = key.split("/")
    return f"{frame}/{identity.rsplit(':', 1)[1]}"


def report(info, results):
    lines = [
        "# 实验八 · 单图车身三维方向与有限槽记忆",
        "",
        f"两套方向头共用冻结 DINOv2 网格、初始化、镜像训练样本与批次顺序。"
        f"训练 {info['epochs']} 轮，使用末轮权重。高角阈值为 55°。",
        "",
        f"旧方位角重放通过 {info['legacy_audit']['rows']} 条归档记录比对，"
        f"四候选分数最大绝对差为 {info['legacy_audit']['max_abs_score_delta']:.2g}。",
        "",
        "真值来自车体前、右、上三轴。条件按“写入方向 / 查询方向”排列。"
        "旧归档沿用世界水平投影减车辆 yaw。替换写入方向会同时影响分槽和存入的槽中心。"
        "路由索引为各候选库的局部编号。实例归属、干净掩膜、写入质量和 OSNet 外观向量均固定。",
    ]
    lines.extend(
        [
            "",
            "## 均匀与平衡加权的直接对照",
            "",
            "三维夹角的均值和 P90 按验证场景与真值仰角分开计算，单位为度。",
            "",
            "| 场景 | 仰角 | 裁图 | 均匀均值 / P90 | 加权均值 / P90 |",
            "|---|---|---:|---:|---:|",
        ]
    )

    def error_table(head):
        return {(m["scene"], m["band"]): m for m in results[head][0]}

    uniform, balanced = error_table("uniform"), error_table("balanced")
    for (scene, band), before in uniform.items():
        after = balanced[scene, band]
        errors = [m["sphere_error"] for m in (before, after)]
        lines.append(
            f"| {scene} | {band} | {before['n']} | "
            + " | ".join(f"{e['mean']:.1f} / {e['p90']:.1f}" for e in errors)
            + " |"
        )
    for head, (direction, metrics, paired) in results.items():
        h = info["heads"][head]
        timing = h["latency"]
        lines.extend(
            [
                "",
                f"## {head} 方向头",
                "",
                f"预测头 {h['parameters']:,} 个参数，FP32 参数占 {h['parameter_bytes']:,} 字节。"
                f"单图中位耗时为仅头 {timing['head_only']['median_ms']:.2f} ms，"
                f"含 DINOv2 和前景网格 {timing['dino_grid_head']['median_ms']:.2f} ms。"
                f"计时自已解码的前景裁图开始，设备为 {timing['device']}。",
                "",
                "### 单图方向误差",
                "",
                "表中三项误差均按均值 / 中位数 / P90 / 最大值列出，单位为度。反向计数阈值为 135°。",
                "",
                "| 场景 | 仰角 | 裁图 / 原图 | 三维夹角 | 水平方位 | 仰角 | 水平 / 三维反向 |",
                "|---|---|---:|---|---|---|---|",
            ]
        )
        for m in direction:
            displays = [
                " / ".join(f"{m[key][x]:.1f}" for x in ("mean", "median", "p90", "max"))
                for key in ("sphere_error", "azimuth_error", "elevation_error")
            ]
            lines.append(
                f"| {m['scene']} | {m['band']} | {m['n']} / {m['frames']} | "
                + " | ".join(displays)
                + f" | {m['azimuth_opposite_135']} / {m['sphere_opposite_135']} |"
            )
        for cohort, title in (("low70", "70 道独立低角题"), ("high15", "15 道整帧留出高角题")):
            lines.extend(
                [
                    "",
                    f"### {title}",
                    "",
                    "各格为答对数和 macro recall。步号沿用原时间轴。高角每折在 7、25、33 步分别写入 6、24、32 帧。",
                    "",
                    "| 记忆 | 读法 | 步 | 旧归档规则 | 真/真 | 预/真 | 真/预 | 预/预 |",
                    "|---|---|---:|---|---|---|---|---|",
                ]
            )
            table = {}
            for m in metrics:
                if m["cohort"] == cohort:
                    table.setdefault((m["memory"], m["reader"], m["step"]), {})[m["condition"]] = (
                        f"{m['correct']}/{m['n']} ({m['macro_recall']:.1%})"
                    )
            for (memory, reader, step), cells in sorted(table.items()):
                lines.append(
                    f"| {memory} | {reader} | {step} | "
                    + " | ".join(
                        cells[c]
                        for c in ("legacy/true", "true/true", "pred/true", "true/pred", "pred/pred")
                    )
                    + " |"
                )
            lines.extend(
                [
                    "",
                    "#### 逐题变化",
                    "",
                    "下表列出发生改判的对照。其余对照均为改对 0、改错 0。"
                    "先替换写入与先替换查询两条路径分别计算，同一道题可出现在多行。",
                    "",
                    "| 记忆 | 读法 | 步 | 前 → 后 | 救回 | 损失 |",
                    "|---|---|---:|---|---|---|",
                ]
            )
            for d in paired:
                if d["cohort"] != cohort or not (d["corrected"] or d["broken"]):
                    continue
                corrected, broken = [
                    ", ".join(map(_qid, d[k])) or "—" for k in ("corrected", "broken")
                ]
                lines.append(
                    f"| {d['memory']} | {d['reader']} | {d['step']} | {d['before']} → {d['after']} | "
                    f"{len(d['corrected'])} · {corrected} | {len(d['broken'])} · {broken} |"
                )
    return "\n".join(lines) + "\n"
