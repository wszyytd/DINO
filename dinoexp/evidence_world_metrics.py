"""Open-loop diagnostics on the car visited by the final action of a sampled route."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

from .dispersed_evidence import frozen_decisions, shortlist
from .distance_planner import gaps, projected_write
from .dispersed_policy import MERGE


METHODS = ("no_write", "geometry_only", "evidence_world_model")
SUBSETS = ("all", "changed", "missing")
CALIPER_M = 5.0
EPS = 1e-6
# For 1..8 occupied slots, the empirical quantile function is constant on each interval.
EDGES = np.unique(np.concatenate([np.arange(n + 1) / n for n in range(1, 9)]))
MID = (EDGES[1:] + EDGES[:-1]) / 2
WIDTH = np.diff(EDGES)


def slot_quantiles(scores, occupied):
    """Erase insertion-order differences without discarding newly opened slots."""
    vals = np.sort(np.where(occupied, scores, np.inf), axis=-1)
    count = np.sum(occupied, axis=-1)
    if np.any(count == 0):
        raise ValueError("visited candidate has no occupied slots")
    index = (count[..., None] * MID).astype(int)
    return np.take_along_axis(vals, index, axis=-1)


def reads(state):
    slots = np.zeros((len(state.cars), 8))
    occupied = np.zeros_like(slots, dtype=bool)
    for i, mem in enumerate(state.cars):
        used = len(mem.counts)
        occupied[i, :used] = True
        slots[i, :used] = mem.scores
    return (
        slots,
        occupied,
        np.asarray([c.max_cosine for c in state.cars]),
        np.asarray([c.gap(state.ref) for c in state.cars]),
        np.asarray([c.near_observed for c in state.cars]),
    )


def geometry(state, actions, original):
    """Use the same nominal ray mass, centroid update and overflow as geometry_cross."""
    slots, occupied, scores, initial_gaps, initial_near = original
    gap, near = initial_gaps.copy(), initial_near.copy()
    shapes = {}
    for action in actions:
        car, offset = divmod(action, 24)
        if car not in shapes:
            mem = state.cars[car]
            mass = np.linalg.norm(mem.rays, axis=1).sum() / mem.counts.sum()
            shapes[car] = np.zeros((1, 8, 3))
            shapes[car][0, : len(mem.counts)] = mem.rays / mass
        ray = state.cars[car].views[offset + 1]
        shapes[car] = projected_write(shapes[car], ray[None], MERGE)
        gap[car] = gaps(shapes[car], state.ref)[0]
        near[car] = True
    return slots, occupied, scores, gap, near


def reduce_branches(arrays, weights, missing, visited, gate, threshold):
    """Apply each event to a complete branch before averaging probabilities."""
    slots, occupied, score, gap, near = arrays  # [batch, branches, candidates, ...]
    batch, branches, cars = score.shape
    index = np.arange(batch)[:, None], np.arange(branches)[None, :], visited[:, None]
    confirmed = frozen_decisions(
        score.reshape(-1, cars).astype(np.float32), gap.reshape(-1, cars), gate
    ).reshape(batch, branches)
    excluded = ~shortlist(score.astype(np.float32), gap, threshold, near)[index]
    hit = confirmed == visited[:, None]
    quantiles = slot_quantiles(slots[index], occupied[index])

    def average(x):
        return (weights * x).sum(axis=1)

    return dict(
        slot=(weights[..., None] * quantiles).sum(axis=1),
        max_cosine=average(score[index]),
        gap=average(gap[index]),
        confirm=average(hit),
        exclude=average(excluded),
        missing=average(missing),
        decisive=average(hit | excluded),
    )


def deterministic(rows, missing, visited, gate, threshold):
    arrays = [np.stack(x)[:, None] for x in zip(*rows, strict=True)]
    w = np.ones((len(visited), 1))
    return reduce_branches(arrays, w, w * missing[:, None], visited, gate, threshold)


def learned(model, states, actions, visited, gate, threshold, n):
    from .evidence_world_model import pack, read

    with torch.inference_mode():
        packed = pack(states)
        device = next(model.parameters()).device
        act = torch.as_tensor(actions, dtype=torch.long, device=device)
        branch, weight = model.step(packed, act[:, 0])
        if act.shape[1] == 2:
            count = weight.shape[1]
            branch, child = model.step(branch, act[:, 1].repeat_interleave(count))
            weight = (weight[:, :, None] * child.reshape(len(states), count, -1)).flatten(1)
        count = weight.shape[1]
        # Both transitions use the same network. Child index zero is the missing branch.
        last_width = child.shape[1] if act.shape[1] == 2 else count
        missing = np.broadcast_to(np.arange(count) % last_width == 0, (len(states), count))
        slot, scores, gaps_now = read(branch)
        arrays = []
        for field in (slot, branch.counts > 0, scores, gaps_now, branch.near):
            val = field[:, :n].detach().cpu().numpy()
            arrays.append(val.reshape(len(states), count, *val.shape[1:]))
        weights = weight.detach().cpu().numpy().astype(float)
        if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1.0, atol=1e-5):
            raise ValueError("invalid rollout probabilities")
        return reduce_branches(arrays, weights, missing, visited, gate, threshold)


def ranking(records):
    """Discordant endpoint events at the same prefix and within a fixed 5-m caliper."""
    groups = defaultdict(list)
    for group, meters, event, prob in records:
        groups[group].append((meters, event, prob))
    pairs, credit = 0, 0.0
    rates = []
    for routes in groups.values():
        local_pairs, wins = 0, 0.0
        for (ma, ea, pa), (mb, eb, pb) in combinations(routes, 2):
            if ea == eb or abs(ma - mb) > CALIPER_M:
                continue
            diff = (pa - pb) if ea else (pb - pa)
            local_pairs += 1
            wins += 0.5 if abs(diff) < 1e-7 else float(diff > 0)
        if local_pairs:
            rates.append(wins / local_pairs)
            credit += wins
            pairs += local_pairs
    return dict(
        rank_pairs=pairs,
        rank_wins=credit,
        rank_prefixes=len(rates),
        rank_win_rate=credit / pairs if pairs else None,
        rank_prefix_mean=float(np.mean(rates)) if rates else None,
    )


def metrics(pred, truth):
    errors = dict(
        slot_score_mae=np.sum(abs(pred["slot"] - truth["slot"]) * WIDTH, axis=-1),
        max_cosine_mae=abs(pred["max_cosine"] - truth["max_cosine"]),
        gap_mae_deg=abs(pred["gap"] - truth["gap"]),
    )
    for key in ("confirm", "exclude", "missing"):
        label, p = truth[key], np.clip(pred[key], 0, 1)
        errors[key + "_rate"] = label
        errors[key + "_predicted"] = p
        errors[key + "_brier"] = (p - label) ** 2
        errors[key + "_nll"] = -np.log(np.clip(np.where(label > 0, p, 1 - p), EPS, 1))
    return errors


def stage1(model, samples, gate, threshold, split):
    """Evaluate one-step singles and joint two-step suffixes independently.

    Slot error integrates absolute error of mean predicted occupied-slot quantiles.
    The changed subset covers an occupied-slot count, score, or minimum-gap change
    on the last reveal. Labels, including sensor validity, are evaluator-side only.
    """
    if not samples:
        raise ValueError("empty prediction evaluation")
    model.eval()
    buckets = defaultdict(list)
    for sample in samples:
        buckets[sample.group[0], len(sample.actions), len(sample.state.cars)].append(sample)
    sums, counts, records = (
        defaultdict(lambda: defaultdict(float)),
        defaultdict(int),
        defaultdict(list),
    )
    all_keys = set()
    for (scene, horizon, n), group in buckets.items():
        for start in range(0, len(group), 48):
            batch = group[start : start + 48]
            visited = np.asarray([s.actions[-1] // 24 for s in batch])
            initial = [reads(s.state) for s in batch]
            predicted = learned(
                model,
                [s.state for s in batch],
                [s.actions for s in batch],
                visited,
                gate,
                threshold,
                n,
            )
            fake = [geometry(s.state, s.actions, r) for s, r in zip(batch, initial, strict=True)]
            ones = np.ones(len(batch))
            predictions = (
                deterministic(initial, ones, visited, gate, threshold),
                deterministic(fake, 1 - ones, visited, gate, threshold),
                predicted,
            )
            # The policy and the two-step rollout above have completed before grading.
            missing = np.array([not s.obs[-1].valid for s in batch])
            final = [reads(s.after[-1]) for s in batch]
            truth = deterministic(final, missing, visited, gate, threshold)
            prev = initial if horizon == 1 else [reads(s.after[-2]) for s in batch]
            changed = []
            for c, stop, before in zip(visited, final, prev, strict=True):
                old, new = before[0][c, before[1][c]], stop[0][c, stop[1][c]]
                changed.append(
                    len(old) != len(new)
                    or np.max(abs(old - new)) > EPS
                    or abs(stop[3][c] - before[3][c]) > EPS
                )
            masks = (np.ones(len(batch), bool), np.array(changed), missing)
            for method, pred in zip(METHODS, predictions, strict=True):
                err = metrics(pred, truth)
                for subset, mask in zip(SUBSETS, masks, strict=True):
                    key = scene, horizon, subset, method
                    all_keys.add(key)
                    counts[key] += int(mask.sum())
                    for name, values in err.items():
                        sums[key][name] += float(values[mask].sum())
                    for i in np.flatnonzero(mask):
                        records[key].append(
                            (
                                batch[i].group,
                                batch[i].meters,
                                truth["decisive"][i],
                                pred["decisive"][i],
                            )
                        )
    result = []
    for key in sorted(all_keys):
        scene, horizon, subset, method = key
        n = counts[key]
        result.append(
            dict(
                split=split,
                scene=scene,
                horizon=horizon,
                subset=subset,
                method=method,
                n=n,
                **{k: v / n if n else None for k, v in sums[key].items()},
                **ranking(records[key]),
            )
        )
    return result
