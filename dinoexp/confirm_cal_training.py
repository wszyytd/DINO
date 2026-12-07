"""Calibration samples from complete public menus, with route-level binary labels."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
import numpy as np
import torch
from torch import nn
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET
from .dispersed_evidence import advance, frozen_decisions
from .evidence_world_data import Evaluator
from .evidence_world_confirm_cal import Calibrator, FEATURES, rollout
from .online_stopping_rules import ABSTAIN
from .world_confirm_audit import oracle_menu

# Fixed before test. Width zero is L2 logistic, width 8 adds one tanh layer.
SPECS = ((0, 0.001), (0, 0.01), (8, 0.001), (8, 0.01))


def fold_names(held):
    if held not in TRAIN:
        raise ValueError("held scene must be 03/04/05")
    return tuple(s for s in TRAIN if s != held)


def validate_sources(names):
    if not names or not set(names) <= set(TRAIN):
        raise ValueError("calibration uses training scenes only")


def sample_menu(menu, rng, per_kind=6):
    """All legal routes are eligible before reveal. Return inverse inclusion weights / |menu|."""
    same = menu.first // 24 == menu.last // 24
    ids, weights = [], []
    for mask in (~menu.two, menu.two & same, menu.two & ~same):
        group = np.flatnonzero(mask)
        if len(group):
            take = min(len(group), per_kind)
            ids.extend(rng.choice(group, take, replace=False))
            weights.extend([len(group) / (take * len(menu.first))] * take)
    return menu.subset(np.asarray(ids, int)), np.array(weights)


@dataclass
class Block:
    x: np.ndarray  # route, latent branch, candidate, public feature
    mass: np.ndarray  # route, latent branch
    y: np.ndarray  # route, candidate
    weight: np.ndarray  # sampling weights
    parent_live: np.ndarray  # two-step routes: parent eligible after non-confirm terminals


def route_probability(q, mass, parent_live):
    """Differentiate through the same scaled hazards and absorbing tree used to plan."""
    q = q / q.sum(-1, keepdim=True).clamp_min(1.0)
    m = parent_live.shape[1]
    if not m:
        return (mass[..., None] * q).sum(1)
    first = q[:, :m]
    alive = (1 - first.sum(-1)).clamp_min(0) * parent_live
    leaves = (mass[:, m:, None] * q[:, m:]).reshape(len(q), m, m, -1)
    return (mass[:, :m, None] * first + alive[..., None] * leaves.sum(2)).sum(1)


def examples(sim, models, gate, threshold):
    validate_sources([sim.name])
    reader = Evaluator(sim)
    groups = defaultdict(list)
    inventory = defaultdict(int)
    for i, case in enumerate(sim.cases()):
        rng = np.random.default_rng(6179 + i)
        board = sim.board(case.kept, case.layout)
        history, paths, spent = [], ((0,),) * board.n, 0.0
        for depth in range(9):
            s, g, _ = sim.book.read(case.kept, case.q, paths)
            if frozen_decisions(s[None], g[None], gate)[0] != ABSTAIN:
                break
            menu = board.menu(history, BUDGET - spent)
            singles = np.flatnonzero(~menu.two)
            if not len(singles):
                break
            if depth in (0, 1, 2, 4, 8):
                sampled, weights = sample_menu(menu, rng)
                inventory["prefixes"] += 1
                inventory["menu_routes"] += len(menu.first)
                inventory["sampled"] += len(weights)
                observed = []
                rollout(
                    models,
                    None,
                    reader.state(case, paths),
                    sampled.first,
                    sampled.last,
                    sampled.two,
                    gate,
                    threshold,
                    "B",
                    observe=lambda *args, records=observed: records.append(args),
                )
                decisions, _, _, _ = oracle_menu(sim.book, case, paths, sampled, gate)
                for ids, x, p, live in observed:
                    if not len(ids):
                        continue
                    y = decisions[ids, None] == np.arange(board.n)
                    groups[(p.shape[1], board.n)].append((x, p, y, weights[ids], live))
                    inventory["labelled_routes"] += len(ids)
                    inventory["real_confirm"] += int(y.sum())
            # A public, reproducible exploration policy independent of all fitted weights.
            if history:
                stay = menu.first[singles] // 24 == history[-1] // 24
                options = singles[stay if depth % 3 != 2 else ~stay]
                if len(options):
                    singles = options
            choices = singles[np.argsort(menu.meters[singles], kind="stable")[:6]]
            a = int(menu.first[rng.choice(choices)])
            spent += board.cost[history[-1] if history else board.start, a]
            history.append(a)
            paths = advance(paths, a)
    blocks = [
        Block(*(np.concatenate(column).astype(np.float32) for column in zip(*rows, strict=True)))
        for rows in groups.values()
    ]
    return blocks, dict(inventory)


def scaling(blocks):
    total, mu, sq = 0.0, np.zeros(len(FEATURES)), np.zeros(len(FEATURES))
    for b in blocks:
        # Each route has unit total candidate/branch weight before survey weighting.
        w = (b.weight[:, None] * b.mass) / (b.x.shape[2] * b.mass.sum(1, keepdims=True))
        mu += np.einsum("rl,rlcf->f", w, b.x, dtype=float)
        sq += np.einsum("rl,rlcf->f", w, b.x**2, dtype=float)
        total += b.weight.sum(dtype=float)
    mu /= total
    return mu.astype("f"), np.sqrt(np.maximum(sq / total - mu**2, 1e-6)).astype("f")


def fit(data, names, spec, epochs=24):
    validate_sources(names)
    blocks = list(chain.from_iterable(data[s] for s in names))
    center, scale = scaling(blocks)
    width, penalty = spec
    torch.manual_seed(6179)
    net = (
        nn.Sequential(nn.Linear(len(FEATURES), width), nn.Tanh(), nn.Linear(width, 1))
        if width
        else nn.Sequential(nn.Linear(len(FEATURES), 1))
    )
    nn.init.constant_(net[-1].bias, -4.0)
    opt = torch.optim.Adam(net.parameters(), lr=0.008)
    rng = np.random.default_rng(6179)
    total = sum(b.weight.sum() for b in blocks)
    rows = sum(len(b.y) for b in blocks)
    # Mix block sizes by interleaving shuffled minibatches. Weight every sampled route
    # by its known inclusion probability, never balance by the revealed class.
    for _ in range(epochs):
        batches = []
        for b in blocks:
            order = rng.permutation(len(b.y))
            batches.extend((b, order[j : j + 192]) for j in range(0, len(order), 192))
        for j in rng.permutation(len(batches)):
            b, ix = batches[j]
            x = torch.from_numpy((b.x[ix] - center) / scale)
            q = net(x).squeeze(-1).sigmoid()
            prob = route_probability(
                q, torch.from_numpy(b.mass[ix]), torch.from_numpy(b.parent_live[ix])
            ).clamp(1e-7, 1 - 1e-7)
            loss = nn.functional.binary_cross_entropy(
                prob, torch.from_numpy(b.y[ix]), reduction="none"
            ).mean(1)
            objective = (loss * torch.from_numpy(b.weight[ix])).sum() * (rows / total) / 192
            objective += penalty * sum(p.square().mean() for p in net.parameters() if p.ndim > 1)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
    layers = [m for m in net if isinstance(m, nn.Linear)]
    return Calibrator(
        center,
        scale,
        [m.weight.detach().numpy().T.copy() for m in layers],
        [m.bias.detach().numpy().copy() for m in layers],
    )


def losses(cal, blocks):
    total, nll, brier = 0.0, 0.0, 0.0
    for b in blocks:
        for lo in range(0, len(b.y), 256):
            sl = slice(lo, lo + 256)
            p = route_probability(
                torch.from_numpy(cal.predict(b.x[sl])),
                torch.from_numpy(b.mass[sl]),
                torch.from_numpy(b.parent_live[sl]),
            ).numpy()
            y, w = b.y[sl], b.weight[sl]
            p = p.astype(float).clip(1e-12, 1 - 1e-12)
            nll += w @ (-(y * np.log(p) + (1 - y) * np.log1p(-p))).mean(1)
            brier += w @ ((p - y) ** 2).mean(1)
            total += w.sum(dtype=float)
    return [float(nll / total), float(brier / total)]


def select_fold(data, held):
    names = fold_names(held)
    if set(data) != set(TRAIN):
        raise ValueError("expected separate train/validation blocks for each training scene")
    inner, outer, heads = [], [], []
    for spec in SPECS:
        inner.append(
            np.mean(
                [losses(fit(data, [names[1 - i]], spec), data[s]) for i, s in enumerate(names)],
                axis=0,
            ).tolist()
        )
        cal = fit(data, names, spec)
        outer.append(losses(cal, data[held]))
        heads.append(cal)
    ix = min(range(len(SPECS)), key=lambda j: (*inner[j], j))
    return heads[ix], dict(held=held, fit=list(names), inner=inner, outer=outer, selected=ix)
