"""Paired heading-based memory replays on natural held-out CARLA routes."""

import math

import torch

from .dense_views import prepare_reference
from .evidence_query_data import pixel_hash
from .evidence_query_prepare import encode_crop
from .memory_retention import angular_gap, open_crop, score_pair
from .pose_prototype_diagnostics import update_pose_bank
from .prototype_memory import Prototype
from .routing_foreground import keys_from_sample
from .view_heading import angle_metrics, predict_angles


NEAR = 25.
METHODS = ("keep_older", "keep_spread", "recurrent", "unlimited")
WRITE_POLICIES = ("all", "skip_boundary")


def route_inputs(route):
    writes = [w for step in route["steps"] for w in step["writes"].values()]
    samples = route["samples"]
    write_keys = [w["sample"] for w in writes]
    queries = list(dict.fromkeys(w["independent"] for w in writes if w["independent"] is not None))
    allowed = {samples[key]["identity"] for key in queries}
    if len(write_keys) != len(set(write_keys)) or allowed != set(route["identities"]):
        raise ValueError(f"{route['id']}: need distinct writes and independent queries for both cars")
    if ({samples[key]["rgb_sha256"] for key in queries} & {samples[key]["rgb_sha256"] for key in write_keys}
            or any(samples[key]["boundary"] for key in queries)):
        raise ValueError(f"{route['id']}: query RGB overlap with writes or clipped query")
    return write_keys, queries


@torch.inference_mode()
def encode_route(runtime, root, model, route):
    write_keys, queries = route_inputs(route)
    observations, references, grids = {}, {}, {}
    for key in (*write_keys, *queries):
        sample = route["samples"][key]
        crop = open_crop(root, sample, foreground=True)
        if key in write_keys:
            tokens, valid = encode_crop(runtime, crop, "observations")
            observations[key] = runtime.tensor(tokens), runtime.tensor(valid)
            if model is not None:
                photo = prepare_reference(crop, runtime.cfg["image_size"])[0]
                raw = runtime.tensor(runtime.raw([photo])[0])
        else:
            raw, _, tokens, valid = runtime.reference(crop, pixel_hash(crop))
            raw = raw[0]
            references[key] = runtime.tensor(tokens), runtime.tensor(valid)
        if model is not None:
            grids[key] = keys_from_sample(runtime, root, sample, raw)["foreground_grid"]
    if model is None:  # Saved headings can be replayed without a second heading inference.
        return (observations, references), {}
    values = predict_angles(model, torch.stack(list(grids.values())).to(torch.float16), batch_size=32)
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{route['id']}: non-finite heading predictions")
    return (observations, references), dict(zip(grids, values, strict=True))


def heading_summary(route, headings):
    samples = route["samples"]
    writes, queries = route_inputs(route)
    groups = {
        "write_clear": [k for k in writes if not samples[k]["boundary"]],
        "write_boundary": [k for k in writes if samples[k]["boundary"]],
        "query_clear": queries,
    }
    result = {}
    for label, keys in groups.items():
        for candidate in ("both", *route["identities"]):
            subset = [key for key in keys if candidate == "both" or samples[key]["identity"] == candidate]
            result[label, candidate] = (angle_metrics([samples[k]["azimuth"] for k in subset],
                                                     [headings[k] for k in subset]) if subset else {"n": 0})
    return [dict(role=role, candidate=uid, **stats) for (role, uid), stats in result.items()]


def _minimum_gaps(probes, samples, histories):
    return [[min((angular_gap(samples[q]["azimuth"], samples[k]["azimuth"]) for k in history), default=None)
             for history in histories] for q in probes]


def select_prototypes(probes, samples, keys_by_bank, headings):
    selections = []
    for q in probes:
        pair = []
        for keys in keys_by_bank:
            if not keys:
                pair.append(None)
                continue
            key = min(keys, key=lambda k, q=q: angular_gap(headings[q], headings[k]))
            pair.append(dict(sample=key, angle_gap=angular_gap(samples[q]["azimuth"], samples[key]["azimuth"]),
                             routing_gap=angular_gap(headings[q], headings[key])))
        selections.append(pair)
    return selections


def score_prototypes(model, refs, valids, selections, slots_by_key):
    state = model.initial_state(len(selections), len(selections[0]), refs.device, refs.dtype)
    slots, seen = state["slots"].clone(), state["seen"].clone()
    for i, pair in enumerate(selections):
        for j, pick in enumerate(pair):
            if pick is not None:
                slots[i, j] = slots_by_key[pick["sample"]]
                seen[i, j] = True
    return model.score(refs, valids, dict(state, slots=slots, seen=seen)), seen


def _read_prototypes(model, refs, valids, probes, samples, banks, write_keys, headings):
    keys_by_bank = [[write_keys[p.camera] for p in bank] for bank in banks]
    selections = select_prototypes(probes, samples, keys_by_bank, headings)
    slots_by_key = {write_keys[p.camera]: p.slots for bank in banks for p in bank}
    logits, seen = score_prototypes(model, refs, valids, selections, slots_by_key)
    return logits, seen, selections, _minimum_gaps(probes, samples, keys_by_bank)


def _update_prototypes(bank, incoming, pred, actual, write_keys, method):
    key = write_keys[incoming.camera]
    if method == "unlimited":
        bank.append(incoming)
        return dict(event="opened", sample=key)
    raw = update_pose_bank(bank, incoming, pred, NEAR, replace=True, prefer_spread=method == "keep_spread")
    decision = {k: v for k, v in raw.items() if k not in ("camera", "previous_camera", "evicted_camera", "redundant_pair")}
    decision["sample"] = key
    if "previous_camera" in raw:
        previous = raw["previous_camera"]
        true_gap = angular_gap(actual[incoming.camera], actual[previous])
        decision.update(nearest_sample=write_keys[previous], true_gap_to_selected=true_gap,
                        threshold_disagrees=(raw["nearest_gap"] <= NEAR) != (true_gap <= NEAR))
    if "evicted_camera" in raw:
        decision["evicted_sample"] = write_keys[raw["evicted_camera"]]
    if "redundant_pair" in raw:
        decision["redundant_pair"] = [write_keys[p] for p in raw["redundant_pair"]]
    return decision


@torch.inference_mode()
def compare_route(model, route, features, headings):
    observations, reference = features
    samples, ids = route["samples"], route["identities"]
    write_keys, probes = route_inputs(route)
    cam_idx = {sample: i for i, sample in enumerate(write_keys)}
    pred = {cam_idx[k]: headings[k] for k in write_keys}
    actual = {cam_idx[k]: samples[k]["azimuth"] for k in write_keys}
    prototype_banks = tuple(method for method in METHODS if method != "recurrent")
    refs, valids = [torch.stack(values) for values in zip(*(reference[k] for k in probes), strict=True)]
    target = [ids.index(samples[k]["identity"]) for k in probes]
    ops, obs_valid = [torch.stack(values) for values in zip(*(observations[k] for k in write_keys), strict=True)]
    # Each prototype is written from empty memory once, shared across write conditions.
    single_slots = model.update(ops[:, None], obs_valid[:, None])["slots"][:, 0]
    protos = {k: Prototype(i, i, {}, single_slots[i]) for k, i in cam_idx.items()}
    banks = {policy: {m: [[], []] for m in prototype_banks} for policy in WRITE_POLICIES}
    histories = {policy: [[], []] for policy in WRITE_POLICIES}
    states = {policy: model.initial_state(1, 2, refs.device, refs.dtype) for policy in WRITE_POLICIES}
    rows, events = [], []
    for step in route["steps"]:
        pairs = [(i, step["writes"][uid]["sample"]) for i, uid in enumerate(ids) if uid in step["writes"]]
        event = dict(step=step["step"], frame=step["frame"], observed=[k for _, k in pairs],
                     admitted={}, banks={}, decisions={})
        scores = {p: {} for p in WRITE_POLICIES}
        for policy in WRITE_POLICIES:
            admitted = [(i, k) for i, k in pairs if policy == "all" or not samples[k]["boundary"]]
            event["admitted"][policy] = [k for _, k in admitted]
            if admitted:
                frame = ops.new_zeros((1, 2, *ops.shape[1:]))
                mask = obs_valid.new_zeros((1, 2, *obs_valid.shape[1:]))
                for i, key in admitted:
                    frame[0, i], mask[0, i] = observations[key]
                    histories[policy][i].append(key)
                states[policy] = model.update(frame, mask, states[policy])
            event["decisions"][policy] = {
                method: [_update_prototypes(banks[policy][method][i], protos[k], pred, actual, write_keys, method)
                         for i, k in admitted] for method in prototype_banks}
            event["banks"][policy] = {method: [[write_keys[p.camera] for p in bank] for bank in pair]
                                      for method, pair in banks[policy].items()}
            history_gaps = _minimum_gaps(probes, samples, histories[policy])
            for method in METHODS:
                if method == "recurrent":
                    state = {k: v.expand(len(probes), *v.shape[1:]) for k, v in states[policy].items()}
                    logits, seen = model.score(refs, valids, state), state["seen"]
                    selections, bank_gaps = [None]*len(probes), [None]*len(probes)
                else:
                    logits, seen, selections, bank_gaps = _read_prototypes(
                        model, refs, valids, probes, samples, banks[policy][method], write_keys, headings)
                if not torch.isfinite(logits).all():
                    raise ValueError(f"{route['id']}: non-finite score in {policy}/{method}")
                scores[policy][method] = [dict(score_pair(v, s, label), seen=s, logits=v, history_gaps=h,
                                                selected=pick, bank_gaps=g)
                                          for v, s, label, h, pick, g in zip(
                                              logits.tolist(), seen.tolist(), target, history_gaps,
                                              selections, bank_gaps, strict=True)]
        events.append(event)
        for i, q in enumerate(probes):
            rows.append(dict(step=step["step"], frame=step["frame"], query=q, identity=samples[q]["identity"],
                             scores={p: {m: s[i] for m, s in methods.items()} for p, methods in scores.items()}))
    return rows, events


def _near(gaps):
    return all(g is not None and g <= NEAR for g in gaps)


def _counts(scores, method):
    correct = [s["decision"] == "target" for s in scores]
    near_read = ([all(p is not None and p["angle_gap"] <= NEAR for p in s["selected"]) for s in scores]
                 if method != "recurrent" else None)
    return dict(n=len(scores), correct=sum(correct), both_seen=sum(all(s["seen"]) for s in scores),
                both_history_near=sum(_near(s["history_gaps"]) for s in scores),
                both_have_near=sum(_near(s["bank_gaps"]) for s in scores) if near_read is not None else None,
                both_read_near=sum(near_read) if near_read is not None else None,
                correct_with_near_read=sum(n and c for n, c in zip(near_read, correct, strict=True))
                if near_read is not None else None)


def summarize_scores(rows):
    final_step = rows[-1]["step"]
    summaries = {}
    for policy in WRITE_POLICIES:
        summaries[policy] = {}
        for method in METHODS:
            all_rows = [r["scores"][policy][method] for r in rows]
            last = [r for r in rows if r["step"] == final_step]
            final = {r["query"]: r["scores"][policy][method] for r in last}
            ever_covered = {r["query"] for r, s in zip(rows, all_rows, strict=True)
                            if s["bank_gaps"] is not None and _near(s["bank_gaps"])}
            summaries[policy][method] = dict(
                all_steps=_counts(all_rows, method), final=_counts(list(final.values()), method),
                final_by_identity={uid: _counts([final[r["query"]] for r in last if r["identity"] == uid], method)
                                   for uid in sorted({r["identity"] for r in last})},
                lost_coverage_final=(sum(not _near(final[q]["bank_gaps"]) for q in ever_covered)
                                     if method != "recurrent" else None))
    return summaries
