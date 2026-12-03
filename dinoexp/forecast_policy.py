"""Rank admissible photo suffixes before the evaluator reveals the next endpoint."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .active_view_replay import TEMPERATURE, fixed_route, pick
from .forecast_models import CARRIERS, forecasts, tail_mass
from .forecast_views import CandidateMask, decisions, read_state
from .online_stopping_rules import ABSTAIN
from .osnet_slot_memory import unit_rows


LEARNED = ("appearance", "evidence")
MODES = ("open", "replan", "repeat")
ALL = [(m, p) for m in ("geometry", *LEARNED, "unchanged") for p in MODES] + [
    ("direct_low_orbit", "native"),
    ("active_weighted", "native"),
]
GRID = tuple(product((0.0, 0.2), (0.0, 1.0)))


def logistic(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def utility(
    forecast, episodes, gate, setting, geometry=False, rows=slice(None), *, upper_tail=False
):
    weight, risk = setting
    q, keep = episodes.query, episodes.keep
    gap = forecast.gap[rows][:, q, :]
    worst = np.where(keep, gap, 0.0).max(-1)
    coverage = 1.0 - (worst + np.where(keep, gap, 0.0).sum(-1) / keep.sum(-1)) / 360.0
    if geometry:
        return coverage
    mu = np.where(keep, forecast.mean[rows][:, q, :], -np.inf)
    sigma = forecast.std[rows][:, q, :]
    if upper_tail:
        probability = tail_mass(forecast.probabilities[rows], gate.tau_s)[:, q]
        commit = np.where(keep, probability * logistic((gate.theta_max - gap) / 10.0), 0).max(-1)
    else:
        winner = mu.argmax(-1)[..., None]
        top = np.take_along_axis(mu - risk * sigma, winner, -1)[..., 0]
        g = np.take_along_axis(gap, winner, -1)[..., 0]
        commit = logistic((top - gate.tau_s) / 0.05) * logistic((gate.theta_max - g) / 10.0)
    reject = logistic((gate.tau_abs - (mu + risk * sigma).max(-1)) / 0.05) * logistic(
        (gate.theta_abs - worst) / 10.0
    )
    return (1.0 - weight) * np.maximum(commit, reject) + weight * coverage


def best(scores, cost, ids):
    # Sort only public tie breakers. Return one action/route row index per episode.
    order = np.lexsort((ids, cost))
    return order[np.argmax(scores[order], axis=0)]


def native_scores(method, state, pub, frames, episodes):
    frames = np.asarray(frames)
    travel = np.linalg.norm(pub.xyz[frames] - pub.xyz[state.frame], axis=1)
    if method == "direct_low_orbit":
        priority = np.argsort(fixed_route("direct_low_orbit", len(pub.xyz)))
        return np.broadcast_to(-priority[frames, None], (len(frames), len(episodes.query)))
    # The frozen pick() uses appearance-weighted angular gain, or novelty when
    # no action improves a gap. Its returned best is checked for every cohort.
    centers = [unit_rows(b.slots["ray"]) for b in state.banks]
    s, gap_degrees = read_state(state, pub)
    gap = np.deg2rad(gap_degrees)
    angular = np.arccos(
        np.clip(np.einsum("qd,acd->aqc", pub.ref_rays, pub.proposals[frames]), -1, 1)
    )
    gain = np.maximum(0.0, gap[None] - angular)
    novelty = np.stack(
        [
            np.arccos(np.clip((pub.proposals[frames, c] @ r.T).max(1), -1, 1))
            for c, r in enumerate(centers)
        ],
        axis=1,
    )
    out = np.empty((len(frames), len(episodes.query)))
    for keep in np.unique(episodes.keep, axis=0):
        mask = (episodes.keep == keep).all(1)
        q = episodes.query[mask]
        appearance = s[q][:, keep].astype(np.float32)
        w = np.exp((appearance - appearance.max(1, keepdims=True)) / TEMPERATURE)
        w /= w.sum(1, keepdims=True)
        values = (gain[:, q][:, :, keep] * w).sum(-1)
        fallback = values.max(0) <= 1e-9
        values[:, fallback] = novelty[:, keep].mean(1)[:, None]
        ids = np.flatnonzero(keep)
        chosen = pick(
            "active_weighted",
            frames,
            travel,
            pub.proposals[frames][:, keep],
            [centers[i] for i in ids],
            pub.ref_rays[q],
            appearance,
        )
        # Resolve near-ties with the authoritative frozen selector.
        top = values.max(0)
        positions = {f: i for i, f in enumerate(frames)}
        values[[positions[f] for f in chosen], np.arange(len(q))] = np.nextafter(top, np.inf)
        out[:, mask] = values
    return out


@dataclass
class Choice:
    route: np.ndarray
    intended: np.ndarray
    rank: np.ndarray


class ReplayPlanner:
    """Each cached planning table belongs to exactly one observed prefix."""

    def __init__(self, photos, menu, episodes, gate, heads):
        self.photos, self.menu, self.gate = photos, menu, gate
        self.episodes = CandidateMask(episodes.query, episodes.keep)
        self.heads = heads
        self.root = photos.reveal(None, 0)
        self.starts, self.parent_index = np.unique(menu.first, return_inverse=True)
        self.cache = {}

    def prefix(self, a, joint=True, carriers=CARRIERS):
        key = (a, joint and a is None, tuple(sorted(carriers)))
        if key not in self.cache:
            initial = a is None
            state = self.root if initial else self.photos.reveal(self.root, a)
            pub = self.photos.public(state)
            frames = self.starts if initial else self.menu.second[self.menu.first == a]
            paths = [(f,) for f in frames]
            if initial and joint:
                paths += self.menu.paths
            pred = forecasts(state, pub, paths, self.heads, carriers)
            self.cache[key] = (
                state,
                pub,
                frames,
                pred,
                decisions(read_state(state, pub), self.episodes, self.gate),
            )
        return self.cache[key]

    def run(self, setting, methods=ALL, *, evidence_tail=False):
        menu, ep = self.menu, self.episodes
        carriers = tuple(sorted({m for m, p in methods if p != "native"}))
        joint = any(p in ("open", "replan") for _, p in methods)
        state, pub, starts, pred, root_hit = self.prefix(None, joint, carriers)
        n = len(starts)
        first_cost = np.linalg.norm(pub.xyz[starts] - pub.xyz[state.frame], axis=1)
        # Commit all root choices before accessing any first endpoint.
        choices = {}
        for method, mode in methods:
            if mode == "native":
                one = native_scores(method, state, pub, starts, ep)
            else:
                u = utility(
                    pred[method],
                    ep,
                    self.gate,
                    setting,
                    method == "geometry",
                    rows=slice(n) if mode == "repeat" else slice(None),
                    upper_tail=evidence_tail and method == "evidence",
                )
                one, two = u[:n], u[n:]
            rank = one[self.parent_index]
            if mode in ("open", "replan"):
                # A late predicted gain is discounted. An early high utility
                # is retained even if a later hypothetical write would weaken it.
                gain = np.maximum(0.0, two - rank)
                if method != "geometry":
                    # Absorb a forecast first-passage decision only in imagination.
                    # Actual commitment always uses the chosen real photograph.
                    first_decisions = np.stack(
                        [
                            decisions(
                                np.stack((pred[method].mean[i], pred[method].gap[i])), ep, self.gate
                            )
                            for i in range(n)
                        ]
                    )
                    gain = np.where(first_decisions[self.parent_index] == ABSTAIN, gain, 0.0)
                rank = rank + 0.95 * gain
                order = np.lexsort((menu.second, menu.total_m, menu.first, menu.first_m))
                selected = order[np.argmax(rank[order], axis=0)]
            else:
                first = starts[best(one, first_cost, starts)]
                selected = np.empty(len(first), int)
                for a in np.unique(first):
                    idx = np.flatnonzero(menu.first == a)
                    selected[first == a] = idx[np.argmin(menu.total_m[idx])]
            choices[method, mode] = Choice(selected.copy(), selected.copy(), rank)
        for a in starts:
            pending = {}
            for key, choice in choices.items():
                if key[1] != "open":
                    live = (root_hit == ABSTAIN) & (menu.first[choice.route] == a)
                    if live.any():
                        pending[key] = live
            if not pending:
                continue
            state, pub, frames, pred, hit = self.prefix(a, False, carriers)
            idx = np.flatnonzero(menu.first == a)
            for (method, mode), selected in pending.items():
                live = selected & (hit == ABSTAIN)
                if not live.any():
                    continue
                values = (
                    native_scores(method, state, pub, frames, ep)
                    if mode == "native"
                    else utility(
                        pred[method],
                        ep,
                        self.gate,
                        setting,
                        method == "geometry",
                        upper_tail=evidence_tail and method == "evidence",
                    )
                )
                local = best(values[:, live], menu.total_m[idx], frames)
                choices[method, mode].route[live] = idx[local]
        return choices
