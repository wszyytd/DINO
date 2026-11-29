"""Paired identity results on the same scene/query keys, pooled and by scene."""

from statistics import mean

from .multiscene_pose_readout import BASELINE, CASES, WEIGHTS, WRITE_POLICIES


def paired(rows):
    """Each item contains (car, before, after) for one matched question."""
    def counts(part):
        before = sum(a["decision"] == "target" for _, a, _ in part)
        after = sum(b["decision"] == "target" for _, _, b in part)
        gained = sum(a["decision"] != "target" and b["decision"] == "target" for _, a, b in part)
        delta = [b["margin"] - a["margin"] for _, a, b in part
                 if a["margin"] is not None and b["margin"] is not None]
        return dict(n=len(part), before=before, after=after, gained=gained, lost=before+gained-after,
                    net=after-before, wrong_car=sum(b["decision"] == "other" for _, _, b in part),
                    no_match=sum(b["decision"] == "null" for _, _, b in part),
                    margin_delta_n=len(delta), mean_margin_delta=mean(delta) if delta else None)
    result = counts(rows)
    cars = {c: counts([r for r in rows if r[0] == c]) for c in "AB"}
    result["cars"] = cars
    for endpoint in ("before", "after"):
        result["balanced_" + endpoint] = (mean(s[endpoint]/s["n"] for s in cars.values())
                                          if all(s["n"] for s in cars.values()) else None)
    return result


def endpoints(rows):
    pairs = {}
    for r in rows:
        key = r["scene"], r["query"]
        if key not in pairs:
            pairs[key] = (r, r)
        else:
            first, last = pairs[key]
            if r["step"] <= last["step"] or r["car"] != first["car"]:
                raise ValueError(f"unordered or inconsistent query: {key}")
            pairs[key] = first, r
    return pairs


def summarize(results):
    ends = {weight: endpoints(results[weight]) for weight in WEIGHTS}
    keys = ends[WEIGHTS[0]].keys()
    if ends[WEIGHTS[1]].keys() != keys:
        raise ValueError("checkpoint question sets differ")
    output = {}
    for group in ("pooled", *sorted({s for s, _ in keys})):
        subset = [k for k in keys if group == "pooled" or k[0] == group]
        groups = output[group] = {}
        for policy in WRITE_POLICIES:
            conditions = groups[policy] = {}
            for case in (*CASES, "recurrent"):
                weights = conditions[case] = {}
                for weight in WEIGHTS:
                    changes, routing = [], []
                    for key in subset:
                        first, last = ends[weight][key]
                        scores = last["scores"][policy]
                        after = scores[case]
                        changes.append((last["car"], first["scores"][policy][case], after))
                        if case in BASELINE:
                            routing.append((last["car"], scores[BASELINE[case]], after))
                    stats = weights[weight] = dict(first_to_final=paired(changes))
                    if routing:
                        stats["routing"] = paired(routing)
                        near = [r for r in routing if r[2]["both_near"]]
                        stats["near"] = paired(near)
                        stats["newly_near"] = paired([r for r in near if not r[1]["both_near"]])
                        stats["stayed_near"] = paired([r for r in near if r[1]["both_near"]])
                cross = []
                for key in subset:
                    a, b = (ends[w][key][1] for w in WEIGHTS)
                    if (a["step"], a["car"]) != (b["step"], b["car"]):
                        raise ValueError(f"checkpoint endpoints differ: {key}")
                    cross.append((a["car"], a["scores"][policy][case], b["scores"][policy][case]))
                weights["experiment7_to_epoch100"] = paired(cross)
    return output


def ratio(s, which="after"):
    return f"{s[which]}/{s['n']}"


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def report(summary):
    lines = ["# 真实方位选图与双权重身份复评", "",
             "A 为普通白车，B 为警车。平衡准确率取两车各自召回率的算术平均。有一类为空时记为 —。",
             "full 为全存。four 为四格保留较早，后缀先写后读，p 为预测角，t 为真实角。"
             "recurrent 为原正式运行保存的递归 8 槽对照。首步和末步逐题配对。",
             "近图要求实际选中的两车原型对查询均在真实角差 25° 内。改对和改错均在同一批题上计算。"
             "分差为目标车分数减另一辆车分数。逐题三个分数和选图分别见各场景的权重文件与 routing.json。"]
    for group, policies in summary.items():
        lines.extend(["", f"## {group}", ""])
        for policy, conditions in policies.items():
            lines.extend([f"### {policy}", "",
                          "| 条件 | 权重 | 首步→末步 | 净增 | 改对/改错 | A 首→末（改对/改错） | B 首→末（改对/改错） | 平衡准确率 首→末 | 错车/无匹配 | 双近图答对 |",
                          "|---|---|---|---:|---|---|---|---|---|---|"])
            for case, weights in conditions.items():
                for w in WEIGHTS:
                    stats = weights[w]
                    s = stats["first_to_final"]
                    near = ratio(stats["near"]) if "near" in stats else "—"
                    a, b = s["cars"]["A"], s["cars"]["B"]
                    lines.append(f"| {case} | {w} | {ratio(s, 'before')} → {ratio(s)} | {s['net']:+d} | "
                                 f"{s['gained']}/{s['lost']} | {ratio(a, 'before')} → {ratio(a)}（{a['gained']}/{a['lost']}） | "
                                 f"{ratio(b, 'before')} → {ratio(b)}（{b['gained']}/{b['lost']}） | "
                                 f"{pct(s['balanced_before'])} → {pct(s['balanced_after'])} | "
                                 f"{s['wrong_car']}/{s['no_match']} | {near} |")
            lines.extend(["", "下表以同权重、同写入政策的全预测条件为起点，两辆车分别计算改对/改错。",
                          "", "| 条件 | 权重 | 末步题组 | 答对 前→后 | A 改对/改错 | B 改对/改错 | A 后 | B 后 | 平衡准确率 前→后 | 平均分差变化 |",
                          "|---|---|---|---|---|---|---|---|---|---:|"])
            for case in CASES:
                if BASELINE[case] == case:
                    continue
                for w in WEIGHTS:
                    for label, field in (("全部", "routing"), ("实际双近图", "near"),
                                         ("新增双近图", "newly_near"), ("持续双近图", "stayed_near")):
                        s = conditions[case][w][field]
                        a, b = s["cars"]["A"], s["cars"]["B"]
                        delta = s["mean_margin_delta"]
                        margin = "—" if delta is None else f"{delta:+.3f}"
                        lines.append(f"| {case} | {w} | {label} | {ratio(s, 'before')} → {ratio(s)} | "
                                     f"{a['gained']}/{a['lost']} | {b['gained']}/{b['lost']} | "
                                     f"{ratio(a)} | {ratio(b)} | {pct(s['balanced_before'])} → "
                                     f"{pct(s['balanced_after'])} | {margin} |")
            if group == "pooled":
                lines.extend(["", "同一批末步题从实验七切换到第 100 轮，两套权重使用相同选图。", "",
                              "| 条件 | 总改对/改错 | A 改对/改错 | B 改对/改错 | 平衡准确率 七→百 |",
                              "|---|---|---|---|---|"])
                for case, weights in conditions.items():
                    s = weights["experiment7_to_epoch100"]
                    a, b = s["cars"]["A"], s["cars"]["B"]
                    lines.append(f"| {case} | {s['gained']}/{s['lost']} | {a['gained']}/{a['lost']} | "
                                 f"{b['gained']}/{b['lost']} | {pct(s['balanced_before'])} → {pct(s['balanced_after'])} |")
            lines.append("")
    return "\n".join(lines) + "\n"
