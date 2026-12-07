"""Four frozen scorers on identical one/two-look menus in the training-scene audit."""

from collections import defaultdict
from math import sqrt

import numpy as np
import torch

from .confirm_cal_training import fold_names
from .confirm_utility_device import device_arrival, move_packed
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET, STATIONS
from .dispersed_evidence import advance, frozen_decisions, shortlist
from .evidence_world_confirm_cal import arrival, leaf_values
from .evidence_world_model import pack, read
from .online_stopping_rules import ABSTAIN
from .world_confirm_audit import oracle_menu, route_order

METHODS = ("distance", "q_ratio", "full", "precision_full")
SETTING = ("ratio", 10.0)
GALLERIES = ("present3", "present4", "absent3")


def leaf_terms(cal, x, readout, context, weights):
    q, alive, terminal, value = leaf_values(cal, x, readout, context)
    b = readout[-1][:, : q.shape[1]]
    # These two moments keep the same first-passage probabilities under either reward.
    moments = np.stack((q.sum(1), (q * b).sum(1)), axis=1)

    def terms(u):
        return np.column_stack((u, moments)).reshape(*weights.shape, 3)

    return alive.reshape(weights.shape), terms(terminal), terms(value)


@torch.inference_mode()
def route_terms(models, cal, state, menu, gate, threshold, task):
    """Return original utility, P(any real C confirm), E[sum_c q_c b_c] on the imagined tree."""
    root = pack([state])
    _, scores, gaps = read(root)
    n = len(state.cars)
    before = scores[0, :n].numpy(), gaps[0, :n].numpy()
    live = shortlist(*before, threshold, root.near[0, :n].numpy())
    device = getattr(models, "route_device", None)
    forward = arrival
    if device is not None:
        root = move_packed(root, device)
        forward = device_arrival
    belief = models.belief(root)[0].cpu().numpy()
    context = gate, threshold, task, live, -(belief * np.log(belief.clip(1e-12))).sum()
    starts, inv = np.unique(menu.first, return_inverse=True)
    first, w, x, readout = forward(
        models.world,
        models.belief,
        root.take(np.zeros(len(starts), int)),
        starts,
        before,
        n,
        None,
        1,
    )
    alive, terminal, value = leaf_terms(cal, x, readout, context, w)
    out = (w[..., None] * value).sum(1)[inv]
    # For two looks the live parent's progress is replaced by its child's return.
    absorbed = (w[..., None] * terminal).sum(1)
    out[menu.two] = absorbed[inv[menu.two]]
    batch_size = getattr(models, "route_batch", 32)
    for lo in range(0, len(menu.two), batch_size):
        routes = lo + np.flatnonzero(menu.two[lo : lo + batch_size])
        i, j = np.nonzero(alive[inv[routes]] > 0)
        if not len(i):
            continue
        ids = routes[i]
        p = inv[ids]
        _, cw, cx, cr = forward(
            models.world,
            models.belief,
            first.take(p * w.shape[1] + j),
            menu.last[ids],
            before,
            n,
            menu.first[ids],
            2,
        )
        _, _, child = leaf_terms(cal, cx, cr, context, cw)
        mass = w[p, j] * alive[p, j]
        np.add.at(out, ids, mass[:, None] * (cw[..., None] * child).sum(1))
    if not np.isfinite(out).all():
        raise ValueError("nonfinite route expectations")
    return out


def rank_routes(method, menu, terms, r):
    if method == "distance":
        return np.lexsort((menu.last, menu.first, menu.two, menu.meters))
    old, q, qb = terms.T
    if method == "q_ratio":
        return np.lexsort((menu.last, menu.first, menu.two, menu.meters, -q / (menu.meters + 10.0)))
    if method == "precision_full":
        if not 0 <= r <= 1:
            raise ValueError("invalid conditional precision")
        # At each reachable confirmation, replace q(3b-2) with q(3r-2).
        old = old + 3 * (r * q - qb)
    elif method != "full":
        raise ValueError(method)
    return route_order(menu, old, SETTING)[0]


class FourPlanner:
    """Cache only public predictions within one reference/gallery, across layouts and scorers."""

    def __init__(self, models, cal, gate, threshold, r):
        if models.setting != SETTING:
            raise ValueError("distance setting differs from the frozen policy")
        self.models, self.cal, self.gate, self.threshold, self.r = models, cal, gate, threshold, r
        self.cache = {}

    def terms(self, task, menu, state, paths):
        cache = self.cache.setdefault((task, paths), {})
        ids = menu.first * (4 * STATIONS + 1) + np.where(menu.two, menu.last + 1, 0)
        missing = np.fromiter((k not in cache for k in ids), bool, len(ids))
        if missing.any():
            values = route_terms(
                self.models, self.cal, state, menu.subset(missing), self.gate, self.threshold, task
            )
            cache.update(zip(ids[missing], values.tolist(), strict=True))
        return np.array([cache[k] for k in ids])

    def pick(self, method, task, menu, pub, state, paths):
        terms = None if method == "distance" else self.terms(task, menu, state, paths)
        return int(menu.first[rank_routes(method, menu, terms, self.r)[0]])


def record_events(events, history, menu, decisions, second):
    # When the first photo stops, all nominal second actions represent that same event.
    for i in np.flatnonzero((decisions >= 0) & (~menu.two | second)):
        path = (*history, int(menu.first[i]))
        if second[i]:
            path += (int(menu.last[i]),)
        car = int(decisions[i])
        if events.setdefault(path, car) != car:
            raise ValueError("inconsistent first-passage event")


def precision_inventory(sim, gate):
    """Complete menus at fixed neutral prefixes; one canonical layout per reference/gallery."""
    if sim.name not in TRAIN:
        raise ValueError("precision fitting only accepts training scenes")
    rows = []
    for k, c in enumerate(sim.cases()):
        rng = np.random.default_rng(6179 + k)
        board = sim.board(c.kept, c.layout)
        history, paths, spent, events = [], ((0,),) * board.n, 0.0, {}
        for step in range(9):
            s, g, _ = sim.book.read(c.kept, c.q, paths)
            if frozen_decisions(s[None], g[None], gate)[0] != ABSTAIN:
                break
            menu = board.menu(history, BUDGET - spent)
            singles = np.flatnonzero(~menu.two)
            if not len(singles):
                break
            if step in (0, 1, 2, 4, 8):
                actual, second, _, _ = oracle_menu(sim.book, c, paths, menu, gate)
                record_events(events, history, menu, actual, second)
            if history:
                stay = menu.first[singles] // STATIONS == history[-1] // STATIONS
                options = singles[stay if step % 3 != 2 else ~stay]
                if len(options):
                    singles = options
            choices = singles[np.argsort(menu.meters[singles], kind="stable")[:6]]
            pick = int(rng.choice(choices))
            action = int(menu.first[pick])
            history.append(action)
            spent += menu.meters[pick]
            paths = advance(paths, action)
        correct = sum(car == c.goal for car in events.values())
        rows.append(
            dict(
                scene=sim.name,
                query=sim.a.queries[c.q],
                gallery=c.gallery,
                layout=c.layout,
                correct=correct,
                wrong=len(events) - correct,
            )
        )
    return rows


def fit_precision(held, rows):
    names = fold_names(held)
    if {x["scene"] for x in rows} != set(names):
        raise ValueError("r must be fitted on exactly the other two scenes")
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros(2, dtype=int)))
    wrong_absent = 0
    for row in rows:
        counts[row["scene"]][row["query"]] += [row["correct"], row["wrong"]]
        if row["gallery"] == "absent3":
            if row["correct"]:
                raise ValueError("an absent confirmation cannot be correct")
            wrong_absent += row["wrong"]
    for name in names:
        if {x["gallery"] for x in rows if x["scene"] == name} != set(GALLERIES):
            raise ValueError("missing precision gallery")
    correct = sum(x["correct"] for x in rows)
    wrong = sum(x["wrong"] for x in rows)
    total = correct + wrong
    if not total:
        raise ValueError("no observed C confirmations in fitting pair")
    r = correct / total
    # Reference-cluster bootstrap preserves correlations among menus, galleries and poses.
    rng = np.random.default_rng(6179)
    draws = np.zeros((4000, 2))
    for group in counts.values():
        x = np.array(list(group.values()))
        draws += x[rng.integers(len(x), size=(len(draws), len(x)))].sum(1)
    supported = draws.sum(1) > 0
    ci = np.quantile(draws[supported, 0] / draws[supported].sum(1), [0.025, 0.975])
    # Wilson interval also remains informative when every observed event is correct.
    z = 1.959963984540054
    center = (r + z * z / (2 * total)) / (1 + z * z / total)
    width = z * sqrt(r * (1 - r) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return dict(
        held=held,
        fit=",".join(names),
        correct=correct,
        total=total,
        wrong=wrong,
        wrong_absent=wrong_absent,
        r=r,
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        wilson_low=max(0.0, center - width),
        wilson_high=min(1.0, center + width),
    )
