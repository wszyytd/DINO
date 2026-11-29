"""Test local and intermediate-layer signals for rejecting opposite vehicle views."""

from itertools import combinations

import torch

from .dense_views import prepare_reference
from .memory_retention import angular_gap, open_crop
from .prototype_memory import angle_label, choose_threshold
from .routing_foreground import foreground_keys, sample_patch_weights, spatial_cosines


LAYERS = (3, 6, 9, 12)
METHODS = ("grid", "bottom4", "layer3", "layer6", "layer9")


def bottom_cell_cosines(probes, bank, fallback, k=4):
    common = probes.any(dim=-1)[:, None] & bank.any(dim=-1)[None, :]
    count = common.sum(dim=-1).clamp(max=k)
    cosines = torch.einsum("qgd,kgd->qkg", probes, bank)
    ranked = cosines.masked_fill(~common, torch.inf).sort(dim=-1).values[..., :k]
    ignored = torch.arange(ranked.shape[-1], device=ranked.device) >= count[..., None]
    value = ranked.masked_fill(ignored, 0).sum(dim=-1) / count.clamp_min(1)
    return torch.where(count > 0, value, fallback)


def describe(runtime, root, sample):
    crop = open_crop(root, sample, foreground=True)
    prepared, _ = prepare_reference(crop, runtime.cfg["image_size"])
    raw = runtime.tensor(runtime.raw([prepared])[0])
    weights = sample_patch_weights(runtime, root, sample)
    return {layer: foreground_keys(raw[runtime.cfg["layers"].index(layer)], weights) for layer in LAYERS}


def similarities(probes, bank):
    results = {}
    for layer in LAYERS:
        q, k = ([r[layer] for r in features] for features in (probes, bank))
        q_mean, k_mean = (torch.stack([d["foreground_mean"] for d in items]) for items in (q, k))
        q_grid, k_grid = (torch.stack([d["foreground_grid"] for d in items]) for items in (q, k))
        fallback = q_mean @ k_mean.T
        method = "grid" if layer == 12 else f"layer{layer}"
        results[method] = spatial_cosines(q_grid, k_grid, fallback).cpu()
        if layer == 12:
            results["bottom4"] = bottom_cell_cosines(q_grid, k_grid, fallback).cpu()
    return results


@torch.inference_mode()
def score_route(runtime, root, route, writes, probes, max_gap):
    samples = route["samples"]
    query_features = [describe(runtime, root, samples[p["query"]]) for p in probes]
    writes_out, reads_out = [], []
    for uid, images in writes.items():
        cams = list(images)
        stored = [describe(runtime, root, samples[images[cam]]) for cam in cams]
        scores = similarities(stored, stored)
        for i, j in combinations(range(len(cams)), 2):
            a, b = (samples[images[cams[index]]] for index in (i, j))
            gap = angular_gap(a["azimuth"], b["azimuth"])
            writes_out.append(dict(route=route["id"], identity=uid, cameras=[cams[i], cams[j]], gap=gap,
                                   label=angle_label(gap, max_gap), scores={m: s[i, j].item() for m, s in scores.items()}))
        if probes:
            scores = similarities(query_features, stored)
            for i, p in enumerate(probes):
                score = {m: dict(zip(cams, s[i].tolist(), strict=True)) for m, s in scores.items()}
                reads_out.append(dict(route=route["id"], candidate=uid, query=p["query"],
                                      expected_camera=p["write_camera"], scores=score))
    return writes_out, reads_out


def fit_gates(rows):
    def values(rows, method, label):
        return [r["scores"][method] for r in rows if r["label"] == label]

    threshold, _ = choose_threshold(values(rows, "grid", "duplicate"), values(rows, "grid", "novel"))
    retained = [r for r in rows if r["scores"]["grid"] >= threshold]
    result = {"grid": threshold}
    for method in METHODS[1:]:
        duplicate, novel = (values(retained, method, label) for label in ("duplicate", "novel"))
        result[method] = choose_threshold(duplicate, novel)[0] if duplicate and novel else None
    return result


def summarize_gates(rows, thresholds):
    bins = {
        "duplicate": [r for r in rows if r["label"] == "duplicate"],
        "other": [r for r in rows if r["label"] == "novel" and r["gap"] < 135],
        "opposite": [r for r in rows if r["label"] == "novel" and r["gap"] >= 135],
    }
    result = {}
    for method, cutoff in thresholds.items():
        stats = {}
        for label, entries in bins.items():
            stats[f"{label}_n"] = len(entries)
            stats[f"{label}_merged"] = sum(r["scores"]["grid"] >= thresholds["grid"]
                                           and (cutoff is None or r["scores"][method] >= cutoff) for r in entries)
        result[method] = stats
    return result


def report_opposites(thresholds, train_summary, val_summary, reads):
    lines = ["# 实验八 · 前后反面零训练诊断", "",
             "写入端先过第 12 层 4×4 平均阈值，再过第二道分数。两道阈值均用地点 42 的原写入图对确定。",
             "bottom4 取第 12 层最不相似的四个共有格的余弦平均。中间层沿用 4×4 共有格平均。", "",
             "| 地点 | 第二道分数 | 阈值 | 近角度正确去重 ↑ | 反面误合 ↓ | 其他新视角误合 ↓ |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for label, stats in ((42, train_summary), (64, val_summary)):
        for method, cutoff in thresholds.items():
            cell = [f"{stats[method][c+'_merged']}/{stats[method][c+'_n']}" for c in ("duplicate", "opposite", "other")]
            lines.append("| " + " | ".join([str(label), method, f"{cutoff:.5f}" if cutoff is not None else "放行", *cell]) + " |")
    lines.extend(["", "## 全存读取选图", "",
                  "直接用每种分数为两辆车各自排序。只统计选图，所有写入照片都在库中。", "",
                  "| 组 | 分数 | 方向命中（每题两车各选一次） |",
                  "| --- | --- | ---: |"])
    for route in sorted({r["route"] for r in reads}):
        group = [r for r in reads if r["route"] == route]
        for method in METHODS:
            hit = sum(max(r["scores"][method], key=r["scores"][method].__getitem__) == r["expected_camera"] for r in group)
            lines.append(f"| {route} | {method} | {hit}/{len(group)} |")
    lines.extend(["", "## B/11 车尾专查", "",
                  "| 组 | 候选车 | 分数 | 12 | 22 | 23 | 12 超过反面最大值 | 全库首选 |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for r in reads:
        if r["query"].endswith(":B/11"):
            for method in METHODS:
                scores = r["scores"][method]
                delta = scores[12] - max(scores[22], scores[23])
                cells = [r["route"], r["candidate"].rsplit(":", 1)[-1], method,
                         *(f"{scores[c]:.3f}" for c in (12, 22, 23)), f"{delta:+.3f}",
                         f"{max(scores, key=scores.__getitem__):02}"]
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([*lines, ""])
