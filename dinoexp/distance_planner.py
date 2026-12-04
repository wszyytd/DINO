"""Finite station-menu lookahead. Inputs contain only geometry and observed evidence."""

from dataclasses import dataclass

import numpy as np

from .active_view_replay import TEMPERATURE


@dataclass(frozen=True)
class Plan:
    degrees_per_meter: float
    horizon: int
    width: int

    def __post_init__(self):
        if not np.isfinite(self.degrees_per_meter) or self.degrees_per_meter <= 0:
            raise ValueError("distance cost must be positive")
        if self.horizon not in (1, 2, 3) or self.width < 1:
            raise ValueError("invalid beam dimensions")


def slot_geometry(banks):
    """Use the observed resultant lengths to estimate one future write's typical mass."""
    geometry = np.zeros((len(banks), 8, 3))
    for c, bank in enumerate(banks):
        sums = bank.slots["ray"]
        mass = np.linalg.norm(sums, axis=1).sum() / bank.slots["count"].sum()
        geometry[c, : len(sums)] = sums / mass
    return geometry


def centers(slots):
    length = np.linalg.norm(slots, axis=-1, keepdims=True)
    return np.divide(slots, length, out=np.zeros_like(slots), where=length > 0)


def projected_write(before, rays, merge_cos):
    """Batch hypothetical ray sums [route, car, 8, 3]. Empty trailing slots are zero."""
    after = before.copy()
    slots = after.reshape(-1, 8, 3)
    incoming = rays.reshape(-1, 3)
    unit = centers(slots)
    filled = np.any(slots != 0, axis=-1)
    used = filled.sum(axis=1)
    sim = np.where(filled, np.einsum("nki,ni->nk", unit, incoming), -np.inf)
    idx = np.arange(len(slots))
    near = sim.argmax(axis=1)
    merge = sim[idx, near] >= merge_cos
    slots[idx[merge], near[merge]] += incoming[merge]
    append = ~merge & (used < 8)
    slots[idx[append], used[append]] = incoming[append]

    # Match CarMemory's nine-way closest-pair overflow and insertion-order tie break.
    full = idx[~merge & (used == 8)]
    if len(full):
        nine = np.concatenate((unit[full], incoming[full, None]), axis=1)
        left, right = np.triu_indices(9, k=1)
        closest = (nine @ nine.swapaxes(1, 2))[:, left, right].argmax(axis=1)
        for row, a, b in zip(full, left[closest], right[closest], strict=True):
            if b == 8:
                slots[row, a] += incoming[row]
            else:
                slots[row, a] += slots[row, b]
                slots[row, b:-1] = slots[row, b + 1 :]
                slots[row, -1] = incoming[row]
    return after


def gaps(slots, reference):
    occupied = np.any(slots != 0, axis=-1)
    cosine = np.where(occupied, centers(slots) @ reference, -np.inf).max(axis=-1)
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def choose(plan, frame, available, distances, rays, slots, reference, scores, merge_cos):
    """Expand without repeats, rank signed terminal gap reduction minus full path length."""
    weight = np.exp((scores - scores.max()) / TEMPERATURE)
    weight /= weight.sum()
    initial = gaps(slots, reference)
    beam_slots = slots[None]
    ends = np.array([frame])
    lengths = np.zeros(1)
    paths = np.empty((1, 0), dtype=int)
    for _ in range(min(plan.horizon, len(available))):
        valid = ~(paths[:, :, None] == available[None, None, :]).any(axis=1)
        parents, column = np.nonzero(valid)
        actions = available[column]
        travel = lengths[parents] + distances[ends[parents], actions]
        projected = projected_write(beam_slots[parents], rays[actions], merge_cos)
        gain = (initial - gaps(projected, reference)) @ weight
        utility = gain - plan.degrees_per_meter * travel
        # Equal scores prefer less travel, then deterministic expansion order.
        keep = np.lexsort((np.arange(len(actions)), travel, -utility))[: plan.width]
        ends, lengths, beam_slots = actions[keep], travel[keep], projected[keep]
        paths = np.column_stack((paths[parents[keep]], ends))
    return int(paths[0, 0])
