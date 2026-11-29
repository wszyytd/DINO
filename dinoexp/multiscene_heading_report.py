"""Human-readable report for paired multiscene memory replays."""


def _ratio(n, total):
    return f"{n}/{total}" if n is not None and total else "—"


def report(info, scenes):
    lines = ["# 实验八 · CARLA 留出往返路线的固定四格记忆", "",
             "实验七多场景前景权重为主评，实验八第 100 轮为对照。两套权重共享冻结特征、朝向预测和独立查询。",
             f"四格按预测角差 {info['near']:g}° 判重，真实角度用于测量朝向误差和近图覆盖。",
             "每步写入后复问固定查询。返程重复照片只触发查询。统计包括目标方向尚未经过的步数。",
             "截边对照只改变是否写入该车的裁图。图像前景来自 CARLA 真值实例掩膜。",
             "", "## 复用权重", ""]
    for name, record in info["checkpoints"].items():
        lines.append(f"- {name} · {record['epochs']} 轮 · {record['path']}")
    lines.extend(["", "## 单图朝向误差", "",
                  "| 场景 | 裁图 | 车辆 | 数量 | 平均误差 | 中位误差 | ≤25° | ≥135° |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    groups = {"write_clear": "写入候选未截边", "write_boundary": "写入候选截边", "query_clear": "查询未截边"}
    for scene, stats in scenes.items():
        for row in stats["heading"]:
            n = row["n"]
            fields = ([f"{row['mae_deg']:.2f}°", f"{row['median_deg']:.2f}°",
                       _ratio(row["within_25"], n), _ratio(row["opposite_135"], n)] if n else ["—"] * 4)
            lines.append("| " + " | ".join([scene, groups[row["role"]], row["candidate"].rsplit(":", 1)[-1],
                                              str(n), *fields]) + " |")
    lines.extend(["", "## 身份判定和近图覆盖", "",
                  "末步每张查询计一次。全程分母按步数重复计算同一批查询。",
                  "历史近图统计实际放行写入的照片。递归 8 槽没有可单独定位的原型，因此库内覆盖与读近图留空。",
                  "库内覆盖和读近图都要求两台候选车达到真实角差 ≤25°。",
                  "末步失去近图指曾经覆盖、末步失去覆盖的独立查询数。",
                  "", "| 场景 | 权重 | 写入 | 方法 | 全程答对 | 末步答对 | 末步历史近图 | 末步库内覆盖 | "
                  "末步读近图 | 读近图时答对 | 末步失去近图 |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for scene, stats in scenes.items():
        for name, variants in stats["weights"].items():
            for policy, methods in variants.items():
                for method, values in methods.items():
                    full, last = values["all_steps"], values["final"]
                    n, read = last["n"], last["both_read_near"]
                    lost = values["lost_coverage_final"]
                    fields = [scene, name, policy, method, _ratio(full["correct"], full["n"]),
                              *(_ratio(last[k], n) for k in ("correct", "both_history_near", "both_have_near",
                                                            "both_read_near")),
                              _ratio(last["correct_with_near_read"], read), str(lost) if lost is not None else "—"]
                    lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "## 写入与腾位", "",
                  "判重分歧按同一对实际比较的原型统计，预测角差和真实角差落在 25° 的不同侧时记一次。",
                  "", "| 场景 | 写入策略 | 放行裁图数 | 方法 | 收进空位或全存 | 保持旧原型 | 满仓替换 | "
                  "满仓拒收 | 判重分歧 |",
                  "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"])
    for scene, stats in scenes.items():
        for policy, group in stats["writes"].items():
            for method, counts in group["methods"].items():
                events = counts["events"]
                fields = [scene, policy, str(group["admitted"]), method,
                          *(str(events.get(k, 0)) for k in ("opened", "kept", "replaced_redundant", "rejected_full")),
                          _ratio(counts["threshold_disagreements"], counts["threshold_comparisons"])]
                lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "各场景的逐步身份分数、实际选图和真实角差见场景目录下的 experiment7.json、epoch100.json。"
                  "两套权重共用的逐步写入和腾位见 writes.json，独立查询来源见 plan.json。", ""])
    return "\n".join(lines)
