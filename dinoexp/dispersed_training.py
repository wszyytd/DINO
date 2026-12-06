"""Train-scene-only hidden-photo labels, first-delivery calibration and grouped validation."""

from dataclasses import asdict, dataclass
from itertools import product
import numpy as np

from .direction_protocol import TRAIN
from .dispersed_board import BUDGET
from .dispersed_evidence import (
    Elimination,
    advance,
    classify,
    decision,
    frozen_decisions,
    shortlist,
)
from .online_stopping_rules import ABSENT
from .dispersed_policy import GOOD, BAD, SHRINK, PENDING, OTHER, fill_progress, path_inputs

GATES = [Elimination(*x) for x in product((30.0, 45.0, 60.0), (0.35, 0.5), (0.15, 0.3))]
PENALTIES = (0.005, 0.05, 0.5)
SETTINGS = {
    "geometry_cross": [("linear", 0.02), ("linear", 0.15), ("ratio", 10.0), ("ratio", 50.0)],
    "value_predictor": [("linear", 0.0005), ("linear", 0.003), ("ratio", 10.0), ("ratio", 50.0)],
}


@dataclass
class Sample:
    step: int
    X: np.ndarray
    first: np.ndarray
    second: np.ndarray
    two: np.ndarray


@dataclass
class Log:
    case: object
    reads: list
    meters: list
    samples: list


def gather(replay):
    if replay.name not in TRAIN:
        raise ValueError("training data must come from 03/04/05")
    logs = []
    # Exactly one layout and one logged trajectory per original query/gallery.
    for case in replay.cases():
        rng = np.random.default_rng(5317 + case.q * 17 + len(logs))
        board = replay.board(case.kept, case.layout)
        paths = ((0,),) * board.n
        hist = []
        samples = []
        reads = []
        costs = [0.0]
        while True:
            pub = replay.book.public(case.kept, case.q, paths)
            reads.append((pub.scores, pub.gaps, pub.near_observed))
            menu = board.menu(hist, BUDGET - costs[-1])
            if not len(menu.first):
                break
            if len(hist) in (0, 1, 2, 3, 5, 8, 12):
                same = board.car[menu.first] == board.car[menu.last]
                ids = []
                for mask in (~menu.two, menu.two & same, menu.two & ~same):
                    options = np.flatnonzero(mask)
                    ids.extend(rng.choice(options, min(8, len(options)), replace=False))
                trial = menu.subset(np.sort(ids))
                X, _ = path_inputs(pub, trial)
                first = []
                second = []
                for a, b, two in zip(trial.first, trial.last, trial.two, strict=True):
                    after = advance(paths, a)
                    r = replay.book.read(case.kept, case.q, after)
                    first.append(r)
                    second.append(
                        replay.book.read(case.kept, case.q, advance(after, b)) if two else r
                    )
                samples.append(
                    Sample(len(hist), X, np.asarray(first), np.asarray(second), trial.two)
                )
            singles = np.flatnonzero(~menu.two)
            # Alternate a local look and an inter-zone move; other prefixes sample low-cost alternatives.
            if hist:
                stay = board.car[menu.first[singles]] == board.car[hist[-1]]
                pool = singles[stay if len(hist) % 3 != 2 else ~stay]
                if len(pool):
                    singles = pool
            pool = singles[np.argsort(menu.meters[singles], kind="stable")[:6]]
            i = int(rng.choice(pool))
            act = int(menu.first[i])
            hist.append(act)
            paths = advance(paths, act)
            costs.append(costs[-1] + menu.meters[i])
        logs.append(Log(case, reads, costs, samples))
    return logs


def training_only(logs, names):
    names = set(names)
    if not names or not names <= set(TRAIN) or {l.case.name for l in logs} != names:
        raise ValueError("scene isolation violation")


def first_stop(log, gate, threshold):
    for k, (s, g, near) in enumerate(log.reads):
        kind, ids = decision(s.astype(np.float32), g, gate, threshold, near)
        if kind != "continue":
            return k, classify(kind, ids, log.case.goal)
    return len(log.reads), "continue"


def grade(rows):
    present = [r for r in rows if r["gallery"] != "absent3"]
    absent = [r for r in rows if r["gallery"] == "absent3"]
    good = sum(r["outcome"] == "correct_deliver" for r in present)
    delivered = sum(r["outcome"] not in ("continue", "false_absent") for r in present)
    fa = sum(r["outcome"] == "false_confirm" for r in absent)
    retention = good / delivered if delivered else 0.0
    risk = fa / len(absent)
    return dict(
        eligible=retention >= 0.95 and risk <= 0.02,
        retention=retention,
        delivery=delivered / len(present),
        false_confirm_rate=risk,
        present_n=len(present),
        absent_n=len(absent),
        good=good,
        delivered=delivered,
        false_confirm=fa,
        capped_m=sum(r["meters"] if r["outcome"] == "correct_deliver" else BUDGET for r in present)
        / len(present),
    )


def grade_rank(g):
    return (
        g["eligible"],
        -max(0, 0.95 - g["retention"]) - max(0, g["false_confirm_rate"] - 0.02),
        -g["capped_m"],
        g["delivery"],
    )


def calibrate_gate(logs, names, gate):
    training_only(logs, names)
    grid = []
    for t in GATES:
        rows = []
        for log in logs:
            k, out = first_stop(log, gate, t)
            rows.append(
                dict(
                    gallery=log.case.gallery,
                    outcome=out,
                    meters=(log.meters[k] if k < len(log.reads) else BUDGET),
                )
            )
        grid.append(dict(threshold=asdict(t), **grade(rows)))
    return grid


def batch_result(reads, goal, gate, t):
    # Vectorized form of decision()/classify(), including CONFIRM priority.
    s, g = reads[:, 0].astype(np.float32), reads[:, 1]
    w = frozen_decisions(s, g, gate)
    confirm = w >= 0
    absent = w == ABSENT
    live = shortlist(s, g, t, reads[:, 2])
    small = live.sum(axis=1) <= 2
    cls = np.full(len(s), OTHER)
    if goal >= 0:
        cls[small] = np.where(live[small, goal], GOOD, BAD)
    else:
        cls[small] = PENDING
    cls[absent] = GOOD if goal < 0 else BAD
    cls[confirm] = np.where(w[confirm] == goal, GOOD, BAD)
    return cls, live


def dataset(logs, names, gate, threshold):
    training_only(logs, names)
    X = []
    y = []
    groups = []
    for log in logs:
        stop, _ = first_stop(log, gate, threshold)
        for sample in log.samples:
            if sample.step >= stop:
                continue
            s, g, near = log.reads[sample.step]
            s = s.astype(np.float32)
            initial = shortlist(s, g, threshold, near)
            a, live_a = batch_result(sample.first, log.case.goal, gate, threshold)
            b, live_b = batch_result(sample.second, log.case.goal, gate, threshold)
            use_b = (a == OTHER) & sample.two
            cls = np.where(use_b, b, a)
            live = np.where(use_b[:, None], live_b, live_a)
            shrink = (
                (cls == OTHER) & (live.sum(axis=1) < initial.sum()) & (~live | initial).all(axis=1)
            )
            if log.case.goal >= 0:
                shrink &= live[:, log.case.goal]
            cls[shrink] = SHRINK
            X.append(fill_progress(sample.X, s, g, threshold, near))
            y.append(cls)
            groups.append((log.case.name, log.case.q, log.case.gallery, sample.step, len(cls)))
    return np.vstack(X), np.concatenate(y), groups


class ValueHead:
    def __init__(self, center, scale, coef):
        self.center, self.scale, self.coef = map(np.asarray, (center, scale, coef))

    def predict(self, X):
        z = (X - self.center) / self.scale
        v = z @ self.coef[:-1] + self.coef[-1]
        p = np.exp(v - v.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    @classmethod
    def fit(cls, X, y, groups, penalty):
        # Each prefix contributes equal total weight regardless of sampled branching.
        w = np.concatenate([np.full(n, 1 / n) for *_, n in groups])
        w /= w.sum()
        mu = w @ X
        scale = np.sqrt(w @ ((X - mu) ** 2))
        scale[scale < 1e-6] = 1.0
        z = np.column_stack(((X - mu) / scale, np.ones(len(y))))
        target = np.eye(5)[y]
        coef = np.zeros((z.shape[1], 5))
        lipschitz = 0.5 * np.linalg.eigvalsh((z.T * w) @ z)[-1] + penalty
        for _ in range(220):
            logits = z @ coef
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            grad = z.T @ (w[:, None] * (p - target))
            grad[:-1] += penalty * coef[:-1]
            coef -= grad / lipschitz
            if np.abs(grad).max() < 1e-6:
                break
        return cls(mu, scale, coef)


def ranking(model, data):
    X, y, groups = data
    p = model.predict(X)
    value = p[:, GOOD] + p[:, SHRINK]
    rows = []
    start = 0
    for name, q, g, k, n in groups:
        score = value[start : start + n]
        lab = y[start : start + n]
        start += n
        pos = score[np.isin(lab, [GOOD, SHRINK])]
        neg = score[np.isin(lab, [BAD, OTHER])]
        pairs = len(pos) * len(neg)
        d = pos[:, None] - neg
        rows.append(
            dict(
                scene=name,
                query_index=q,
                gallery=g,
                prefix=k,
                pairs=pairs,
                pending=int((lab == PENDING).sum()),
                wins=float((d > 0).sum() + 0.5 * (d == 0).sum()),
                win_rate=float(((d > 0) + 0.5 * (d == 0)).mean()) if pairs else None,
            )
        )
    return rows


def fit_folds(logs, gate):
    training_only(logs, TRAIN)
    diagnostics = []
    fold_info = []
    for held in TRAIN:
        names = [s for s in TRAIN if s != held]
        fit = [l for l in logs if l.case.name != held]
        test = [l for l in logs if l.case.name == held]
        grid = calibrate_gate(fit, names, gate)
        th = Elimination(**max(grid, key=grade_rank)["threshold"])
        tr = dataset(fit, names, gate, th)
        va = dataset(test, [held], gate, th)
        for reg in PENALTIES:
            model = ValueHead.fit(*tr, reg)
            diagnostics.extend(dict(**r, penalty=reg) for r in ranking(model, va))
        fold_info.append(dict(held=held, fit=names, threshold=asdict(th)))

    def rank(reg):
        # Equal weight per held-out scene, then per evaluable prefix.
        means = []
        for scene in TRAIN:
            scores = [
                r["win_rate"]
                for r in diagnostics
                if r["scene"] == scene and r["penalty"] == reg and r["pairs"]
            ]
            if scores:
                means.append(np.mean(scores))
        return np.mean(means) if means else -1.0

    reg = max(PENALTIES, key=rank)
    return reg, diagnostics, fold_info
