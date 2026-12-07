"""Candidate-symmetric confirmation hazards. Only imaginary policy accounts are changed."""

from dataclasses import dataclass, replace
import numpy as np
import torch

from .dispersed_board import STATIONS
from .dispersed_evidence import frozen_decisions, shortlist
from .online_stopping_rules import ABSTAIN
from .dispersed_policy import best_action
from .evidence_world_model import pack, read
from .evidence_world_policy import utility_accounts

FEATURES = (
    "score",
    "gap",
    "margin",
    "near",
    "views",
    "belief",
    "before_score",
    "before_gap",
    "delta_score",
    "delta_gap",
    "visited",
    "depth",
)


@dataclass
class Calibrator:
    center: np.ndarray
    scale: np.ndarray
    weights: list
    biases: list

    def predict(self, x):
        y = (x - self.center) / self.scale
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=True):
            y = np.tanh(y @ w + b)
        logits = (y @ self.weights[-1] + self.biases[-1])[..., 0]
        return np.exp(-np.logaddexp(0.0, -logits))

    def record(self):
        return dict(
            features=FEATURES,
            center=self.center.tolist(),
            scale=self.scale.tolist(),
            weights=[w.tolist() for w in self.weights],
            biases=[b.tolist() for b in self.biases],
        )


def features(scores, gaps, near, views, belief, before, visited, depth):
    n = scores.shape[-1]
    rival = np.where(np.eye(n, dtype=bool), -np.inf, scores[..., None, :]).max(-1)
    old_s, old_g = (np.broadcast_to(x, scores.shape) for x in before)
    return np.stack(
        (
            scores,
            gaps,
            scores - rival,
            near,
            views,
            belief,
            old_s,
            old_g,
            scores - old_s,
            gaps - old_g,
            visited,
            np.full_like(scores, depth),
        ),
        axis=-1,
    ).astype(np.float32)


def confirm_shares(q):
    if not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("invalid candidate confirmation probability")
    return q / np.maximum(1.0, q.sum(-1, keepdims=True))


def accounts(q, scores, gaps, near, beliefs, gate, threshold, task, live, entropy):
    """Return conf vector, survival mass, terminal GOOD/BAD/PENDING and conditional live progress."""
    q = confirm_shares(q)
    remain = np.maximum(0, 1 - q.sum(1))
    stop, good, bad, pending, progress = utility_accounts(
        scores,
        gaps,
        near,
        beliefs,
        replace(gate, tau_s=float("inf")),
        threshold,
        task,
        live,
        entropy,
    )
    cand = beliefs[:, : q.shape[1]]
    return (
        q,
        remain * (~stop),
        (q * cand).sum(1) + remain * good,
        (q * (1 - cand)).sum(1) + remain * bad,
        remain * pending,
        progress,
    )


def state_features(packed, belief, before, n, visited, depth):
    _, s, g = read(packed)
    s, g = s[:, :n].numpy(), g[:, :n].numpy()
    near = packed.near[:, :n].numpy()
    b = belief(packed).numpy()
    x = features(s, g, near, packed.counts[:, :n].sum(-1).numpy(), b[:, :n], before, visited, depth)
    return x, (s, g, near, b)


def arrival(model, belief, parents, actions, before, n, first, depth):
    z, w = model.step(parents, torch.as_tensor(actions, dtype=torch.long))
    visited = np.arange(n) == (actions[:, None] // STATIONS)
    if depth == 2:
        visited |= np.arange(n) == (first[:, None] // STATIONS)
    x, readout = state_features(z, belief, before, n, np.repeat(visited, w.shape[1], axis=0), depth)
    return z, w.numpy(), x, readout


def leaf_values(cal, x, readout, context):
    q, survive, good, bad, _, progress = accounts(cal.predict(x), *readout, *context)
    terminal_reward = good - 2 * bad
    return q, survive, terminal_reward, terminal_reward + survive * 0.25 * progress


@torch.inference_mode()
def rollout(models, cal, state, first, last, two, gate, threshold, task, *, observe=None):
    """Route expectations. Optional observer records pre-label features for calibration."""
    root = pack([state])
    _, s, g = read(root)
    n = len(state.cars)
    before = s[0, :n].numpy(), g[0, :n].numpy()
    live = shortlist(*before, threshold, root.near[0, :n].numpy())
    belief = models.belief(root)[0].numpy()
    entropy = -(belief * np.log(belief.clip(1e-12))).sum()
    context = gate, threshold, task, live, entropy
    starts, inv = np.unique(first, return_inverse=True)
    z, w, x, r = arrival(
        models.world,
        models.belief,
        root.take(np.zeros(len(starts), int)),
        starts,
        before,
        n,
        None,
        1,
    )
    m = w.shape[1]
    if observe is not None:
        if cal is not None or task != "B":
            raise ValueError("calibration observer requires the common rule C confirmation task")
        singles = np.flatnonzero(~two)
        root_x = x.reshape(len(starts), m, n, -1)
        can_continue = (
            frozen_decisions(r[0].astype(np.float32), r[1], replace(gate, tau_s=float("inf")))
            == ABSTAIN
        ).reshape(-1, m)
        observe(singles, root_x[inv[singles]], w[inv[singles]], np.empty((len(singles), 0), bool))
    if cal is not None:
        q, alive, term, one = leaf_values(cal, x, r, context)
        q = q.reshape(-1, m, n)
        alive, term, one = (v.reshape(-1, m) for v in (alive, term, one))
        value = (w * one).sum(1)[inv]
        probs = (w[..., None] * q).sum(1)[inv]
    for lo in range(0, len(two), 32):
        ri = lo + np.flatnonzero(two[lo : lo + 32])
        if not len(ri):
            continue
        p = inv[ri]
        # Store the full latent tree for fitting: current model parameters determine
        # each parent's survival weight in the differentiable first-passage loss.
        if cal is None:
            ii, jj = np.indices((len(ri), m)).reshape(2, -1)
        else:
            ii, jj = np.nonzero(alive[p] > 0)
            value[ri] = (w[p] * term[p]).sum(1)
        if not len(ii):
            continue
        parents = p[ii]
        _, cw, cx, cr = arrival(
            models.world,
            models.belief,
            z.take(parents * m + jj),
            last[ri[ii]],
            before,
            n,
            first[ri[ii]],
            2,
        )
        if observe is not None:
            observe(
                ri,
                np.concatenate((root_x[p], cx.reshape(len(ri), m * m, n, -1)), axis=1),
                np.column_stack((w[p], (w[p, :, None] * cw.reshape(-1, m, m)).reshape(-1, m * m))),
                can_continue[p],
            )
        if cal is not None:
            cq, _, _, cv = leaf_values(cal, cx, cr, context)
            survival = w[parents, jj] * alive[parents, jj]
            np.add.at(value, ri[ii], survival * (cw * cv.reshape(-1, m)).sum(1))
            np.add.at(
                probs, ri[ii], survival[:, None] * (cw[..., None] * cq.reshape(-1, m, n)).sum(1)
            )
    if cal is not None:
        return value, probs


class SoftPlanner:
    def __init__(self, models, cal, gate, threshold):
        self.models, self.cal, self.gate, self.threshold = models, cal, gate, threshold
        self.cache = {}

    def pick(self, method, task, menu, pub, state, paths):
        if method == "wm_2step_soft_near_first" and menu.start_zone_m is not None:
            distance = menu.start_zone_m[menu.first // STATIONS]
            menu = menu.subset(distance == distance.min())
        if method == "wm_1step_soft":
            menu = menu.subset(~menu.two)
        cache = self.cache.setdefault((paths, task), {})
        ids = menu.first * 97 + np.where(menu.two, menu.last + 1, 0)
        missing = np.fromiter((int(i) not in cache for i in ids), bool, len(ids))
        if missing.any():
            v, _ = rollout(
                self.models,
                self.cal,
                state,
                menu.first[missing],
                menu.last[missing],
                menu.two[missing],
                self.gate,
                self.threshold,
                task,
            )
            if not np.isfinite(v).all():
                raise ValueError("nonfinite soft utility")
            cache.update(zip(ids[missing], v, strict=True))
        return best_action(menu, np.array([cache[i] for i in ids]), self.models.setting)
