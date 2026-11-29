"""Select galleries once for both checkpoints, then score the matched questions."""

import math

import torch

from .memory_retention import score_pair
from .multiscene_heading_replay import NEAR, WRITE_POLICIES, route_inputs, score_prototypes, select_prototypes
from .pose_prototype_diagnostics import update_pose_bank
from .prototype_memory import Prototype


# (bank name, read angle); full storage has no write-angle decision.
CASES = {
    "full_pred": ("full", "pred"), "full_true": ("full", "true"),
    "four_pp": ("pred", "pred"), "four_pt": ("pred", "true"),
    "four_tp": ("true", "pred"), "four_tt": ("true", "true"),
}
BASELINE = {case: "full_pred" if bank == "full" else "four_pp" for case, (bank, _) in CASES.items()}
ARCHIVE = {"full_pred": "unlimited", "four_pp": "keep_older"}
WEIGHTS = ("experiment7", "epoch100")


def plan_selections(route, heading_rows, events):
    writes, probes = route_inputs(route)
    ids, samples = route["identities"], route["samples"]
    keys = set(writes + probes)
    pred = {r["sample"]: r["predicted_azimuth"] for r in heading_rows}
    if len(heading_rows) != len(keys) or pred.keys() != keys:
        raise ValueError(f"{route['scene']}: saved heading keys differ from plan")
    actual = {k: samples[k]["azimuth"] for k in keys}
    for r in heading_rows:
        k = r["sample"]
        if (r["azimuth"] != actual[k] or not math.isfinite(pred[k])
                or r["identity"] != samples[k]["identity"] or r["boundary"] != samples[k]["boundary"]
                or r["role"] != ("write" if k in writes else "query")):
            raise ValueError(f"{k}: inconsistent archived heading")
    angles = {"pred": pred, "true": actual}
    entries = {k: Prototype(i, i, {}, None) for i, k in enumerate(writes)}
    write_angles = {name: [values[k] for k in writes] for name, values in angles.items()}
    banks = {p: {name: [[], []] for name in ("full", "pred", "true")} for p in WRITE_POLICIES}
    timeline = []
    for step, event in zip(route["steps"], events, strict=True):
        if (step["step"], step["frame"]) != (event["step"], event["frame"]):
            raise ValueError("archived write timeline differs from plan")
        frame = dict(step=step["step"], frame=step["frame"], policies={})
        for policy in WRITE_POLICIES:
            admitted = [step["writes"][uid]["sample"] for uid in ids if uid in step["writes"]]
            if policy == "skip_boundary":
                admitted = [k for k in admitted if not samples[k]["boundary"]]
            if admitted != event["admitted"][policy]:
                raise ValueError(f"{route['scene']} step {step['step']}: different admitted writes")
            bank = banks[policy]
            for k in admitted:
                car = ids.index(samples[k]["identity"])
                bank["full"][car].append(entries[k])
                for name, values in write_angles.items():
                    update_pose_bank(bank[name][car], entries[k], values, NEAR, replace=True)
            members = {name: [[writes[e.camera] for e in b] for b in pair] for name, pair in bank.items()}
            archived = event["banks"][policy]
            if members["pred"] != archived["keep_older"] or members["full"] != archived["unlimited"]:
                raise ValueError("predicted-write gallery differs from the original run")
            picks = {case: select_prototypes(probes, samples, members[name], angles[read])
                     for case, (name, read) in CASES.items()}
            frame["policies"][policy] = dict(banks=members, picks=picks)
        timeline.append(frame)
    return probes, timeline


def both_near(pair):
    return all(p is not None and p["angle_gap"] <= NEAR for p in pair)


def verify_geometry(designs):
    counts = {}
    for policy in WRITE_POLICIES:
        counts[policy] = {case: sum(both_near(pair) for _, steps in designs.values()
                                    for pair in steps[-1]["policies"][policy]["picks"][case])
                          for case in CASES}
    expected = dict(full_pred=15, full_true=27, four_pp=6, four_pt=10, four_tp=7, four_tt=22)
    if sum(len(probes) for probes, _ in designs.values()) != 36 or counts["all"] != expected:
        raise ValueError(f"geometry differs from the held-out reference: {counts}")
    return counts


@torch.inference_mode()
def score_route(model, route, features, design, archived_rows):
    probes, steps = design
    observations, refs = features
    writes, _ = route_inputs(route)
    ids = route["identities"]
    targets = [ids.index(route["samples"][q]["identity"]) for q in probes]
    tokens, mask = [torch.stack(items) for items in zip(*(observations[k] for k in writes), strict=True)]
    slots = model.update(tokens[:, None], mask[:, None])["slots"][:, 0]
    slots_by_key = dict(zip(writes, slots, strict=True))
    queries, valid = [torch.stack(items) for items in zip(*(refs[q] for q in probes), strict=True)]
    archive = {(r["step"], r["query"]): r for r in archived_rows}
    if len(archive) != len(archived_rows) or len(archive) != len(steps) * len(probes):
        raise ValueError("archived step/query coverage differs")
    cache, rows = {}, []
    max_delta = 0.
    for step in steps:
        batch = [dict(scene=route["scene"], step=step["step"], frame=step["frame"], query=q,
                      identity=ids[t], car="AB"[t], scores={}) for q, t in zip(probes, targets, strict=True)]
        for policy, selection in step["policies"].items():
            for row in batch:
                row["scores"][policy] = {}
            for case, picks in selection["picks"].items():
                # The Reader sees only slots and masks. Identical ordered picks give identical inputs.
                key = tuple(tuple(p["sample"] if p else None for p in pair) for pair in picks)
                if key not in cache:
                    logits, seen = score_prototypes(model, queries, valid, picks, slots_by_key)
                    if not torch.isfinite(logits).all():
                        raise ValueError(f"nonfinite Reader output at step {step['step']}")
                    cache[key] = [dict(score_pair(v, s, t), logits=v, seen=s)
                                  for v, s, t in zip(logits.tolist(), seen.tolist(), targets, strict=True)]
                for row, pair, score in zip(batch, picks, cache[key], strict=True):
                    row["scores"][policy][case] = dict(score, both_near=both_near(pair))
                    if case in ARCHIVE:
                        original = archive[row["step"], row["query"]]
                        ref = original["scores"][policy][ARCHIVE[case]]
                        if (original["identity"] != row["identity"] or original["frame"] != row["frame"]
                                or ref["selected"] != pair or ref["seen"] != score["seen"]
                                or ref["decision"] != score["decision"]):
                            raise ValueError(f"archived control differs: {row['query']}, {row['step']}, {policy}, {case}")
                        max_delta = max(max_delta, *(abs(x-y) for x, y in zip(ref["logits"], score["logits"], strict=True)))
            for row in batch:
                control = archive[row["step"], row["query"]]["scores"][policy]["recurrent"]
                row["scores"][policy]["recurrent"] = dict(control, both_near=None)
        rows.extend(batch)
    return rows, max_delta
