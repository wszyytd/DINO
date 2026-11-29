"""Separate capacity and angle routing failures with simulator pose diagnostics."""

from itertools import combinations

import torch

from .memory_retention import angular_gap, score_pair
from .prototype_memory import CAPACITY, SEQUENCES, read_banks, retention_tables, score_selected, update_bank


# The first four share the full-bank refusal policy. The last two isolate capacity.
MODES = {
    "grid_write_grid_read": ("grid", "grid"),
    "pose_write_grid_read": ("pose", "grid"),
    "grid_write_pose_read": ("grid", "pose"),
    "pose_write_pose_read": ("pose", "pose"),
    "pose_replace_pose_read": ("pose_replace", "pose"),
    "unlimited_pose_read": ("unlimited", "pose"),
}
HEADING_MODES = {
    "grid_write_grid_read": ("grid", "grid"),
    "heading_refuse": ("heading", "heading"),
    "heading_keep_older": ("heading_replace", "heading"),
    "heading_keep_spread": ("heading_spread", "heading"),
    "unlimited_heading": ("unlimited", "heading"),
    "pose_replace_pose_read": ("pose_replace", "pose"),
    "pose_keep_spread": ("pose_spread", "pose"),
}


def update_pose_bank(bank, incoming, angles, near, *, replace=False, prefer_spread=False):
    def gap(a, b):
        return angular_gap(angles[a.camera], angles[b.camera])

    result = dict(camera=incoming.camera)
    if bank:
        closest = min(bank, key=lambda p: gap(p, incoming))
        result.update(previous_camera=closest.camera, nearest_gap=gap(closest, incoming))
        if result["nearest_gap"] <= near:
            return dict(result, event="kept")
    if len(bank) < CAPACITY:
        bank.append(incoming)
        return dict(result, event="opened")
    if not replace:
        return dict(result, event="rejected_full")

    choices = [*bank, incoming]
    i, j = min(combinations(range(len(choices)), 2), key=lambda pair: gap(choices[pair[0]], choices[pair[1]]))
    result.update(redundant_pair=[choices[i].camera, choices[j].camera], pair_gap=gap(choices[i], choices[j]))
    evict = j
    if prefer_spread:
        other = [p for k, p in enumerate(choices) if k not in (i, j)]
        # In the closest pair, keep the observation farther from the remaining views.
        distances = [min(gap(choices[k], p) for p in other) for k in (i, j)]
        evict = i if distances[0] < distances[1] else j
        result["pair_distances_to_rest"] = distances
    if evict == len(bank):
        return dict(result, event="rejected_full")
    removed = bank.pop(evict)
    bank.append(incoming)
    return dict(result, event="replaced_redundant", evicted_camera=removed.camera)


def read_pose(model, banks, angles, query_angles, reference, valid):
    slots, selected = [], []
    for bank, poses in zip(banks, angles, strict=True):
        picks = [min(bank, key=lambda p, a=a: angular_gap(a, poses[p.camera])) for a in query_angles]
        slots.append(torch.stack([p.slots for p in picks]))
        selected.append([dict(camera=p.camera) for p in picks])
    return score_selected(model, reference, valid, slots), list(zip(*selected, strict=True))


@torch.inference_mode()
def replay_pose(model, route, probes, encoded, threshold, near):
    return _replay(model, route, probes, encoded, threshold, near, MODES)


@torch.inference_mode()
def replay_heading(model, route, probes, encoded, threshold, near, headings):
    return _replay(model, route, probes, encoded, threshold, near, HEADING_MODES, headings)


def _closest_gaps(bank, poses, query_angles):
    return [min((angular_gap(a, poses[p.camera]) for p in bank), default=None) for a in query_angles]


def _coverage_changes(before, after, probes, near):
    changes = []
    for old, new, probe in zip(before, after, probes, strict=True):
        if (old is not None and old <= near) != (new is not None and new <= near):
            changes.append(dict(query=probe["query"], view=probe["view"], before_gap=old, after_gap=new))
    return changes


def _replay(model, route, probes, encoded, threshold, near, modes, headings=None):
    observations, reference, valid, query_keys = encoded
    ids = route["identities"]
    angles = [{s["camera_index"]: s["azimuth"] for s in route["samples"].values() if s["identity"] == uid}
              for uid in ids]
    query_angles = [p["query_azimuth"] for p in probes]
    write_names = tuple(dict.fromkeys(write for write, _ in modes.values()))
    routing = {"pose": (angles, query_angles)}
    if headings is not None:
        bank_headings = [dict() for _ in ids]
        for key, predicted in headings.items():
            sample = route["samples"][key]
            bank_headings[ids.index(sample["identity"])][sample["camera_index"]] = predicted
        routing["heading"] = (bank_headings, [headings[p["query"]] for p in probes])
    rows, events = [], []
    for sequence, orders in SEQUENCES.items():
        banks = {name: [[], []] for name in write_names}
        arrivals = [(j, cam) for frame in zip(*orders, strict=True) for j, cam in enumerate(frame)]
        for step, (idx, cam) in enumerate(arrivals, 1):
            uid = ids[idx]
            incoming = observations[uid, cam][2]
            decisions = {}
            for write in write_names:
                pair = banks[write]
                bank = pair[idx]
                if headings is not None:
                    before = _closest_gaps(bank, angles[idx], query_angles)
                if write in ("grid", "unlimited"):
                    event = update_bank(bank, incoming, "keep" if write == "grid" else "unlimited", threshold)
                else:
                    role, _, eviction = write.partition("_")
                    event = update_pose_bank(bank, incoming, routing[role][0][idx], near,
                                             replace=bool(eviction), prefer_spread=eviction == "spread")
                if headings is not None:
                    after = _closest_gaps(bank, angles[idx], query_angles)
                    event["coverage_changes"] = _coverage_changes(before, after, probes, near)
                decisions[write] = dict(event, banks=[[p.camera for p in bank] for bank in pair])
            writes = {name: decisions[write] for name, (write, _) in modes.items()}
            events.append(dict(route=route["id"], sequence=sequence, step=step, identity=uid, camera=cam, writes=writes))
            if step == 1:
                continue
            reads = {}
            for name, (write, read) in modes.items():
                pair = banks[write]
                if read == "grid":
                    logits, picked = read_banks(model, pair, reference, valid, query_keys)
                else:
                    used_angles, used_queries = routing[read]
                    logits, picked = read_pose(model, pair, used_angles, used_queries, reference, valid)
                coverage = list(zip(*(_closest_gaps(bank, poses, query_angles)
                                      for bank, poses in zip(pair, angles, strict=True)), strict=True))
                reads[name] = logits.cpu().tolist(), picked, coverage
            for i, probe in enumerate(probes):
                label = ids.index(probe["identity"])
                row = {}
                for name, (logits, pick, coverage) in reads.items():
                    selected = [dict(value, angle_gap=angular_gap(query_angles[i], pose[value["camera"]]))
                                for value, pose in zip(pick[i], angles, strict=True)]
                    read = modes[name][1]
                    if headings is not None and read != "grid":
                        used_angles, used_queries = routing[read]
                        for value, pose in zip(selected, used_angles, strict=True):
                            value["routing_gap"] = angular_gap(used_queries[i], pose[value["camera"]])
                    row[name] = dict(score_pair(logits[i], [True, True], label), logits=logits[i], selected=selected,
                                     closest_available_gaps=list(coverage[i]))
                rows.append(dict(route=route["id"], sequence=sequence, step=step, identity=probe["identity"],
                                 view=probe["view"], query=probe["query"], candidates=ids, scores=row))
    return rows, events


def report_pose(summary, rows, near):
    lines = ["# 实验八 · 位姿拆分诊断", "",
             "前四组用相同的满仓拒收规则，分别交换写入判重与读取选图。后两组分别允许腾位和全存。",
             "位姿读取用查询车的真实车身相对角，为两辆候选车各选圆周角差最小的原型。",
             "位姿腾位在新图和四张旧图中取角差最小的一对，保留较早的原型。",
             "四方向已写是观察时点。原型是否保留四个方向，见覆盖表。"]
    lines.extend(retention_tables(summary))
    lines.extend(["", f"## 最终覆盖与读取（两车均在 {near:g}° 内）", "",
                  "| 组 | 序列 | 方法 | 两车库里都有近图 | 两车都读近图 | 两车都读近图且认对 |",
                  "| --- | --- | --- | ---: | ---: | ---: |"])
    for item in summary:
        cases = [r["scores"][item["method"]] for r in rows if
                 (r["route"], r["sequence"], r["step"]) == (item["route"], item["sequence"], 20)]
        covered = sum(max(c["closest_available_gaps"]) <= near for c in cases)
        matched = [c for c in cases if all(p["angle_gap"] <= near for p in c["selected"])]
        correct = sum(c["decision"] == "target" for c in matched)
        correct_cell = f"{correct}/{len(matched)}" if matched else "—"
        lines.append(f"| {item['route']} | {item['sequence']} | {item['method']} | "
                     f"{covered}/{len(cases)} | {len(matched)}/{len(cases)} | {correct_cell} |")
    return "\n".join([*lines, ""])
