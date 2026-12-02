"""First-passage decisions. Labels are only used to calibrate and audit the decisions."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .direction_protocol import TRAIN
from .online_stopping_replay import CORE


ABSTAIN, ABSENT = -1, -2
CAPS = (0.05, 0.02)
# Fixed search space, including an explicit no-commit gate for infeasible operating points.
SCORES = (*np.round(np.arange(0.35, 0.96, 0.025), 3).tolist(), 1.01)
MARGINS = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30)
ANGLES = (15.0, 30.0, 45.0, 60.0, 90.0, 180.0)
LOW_SCORES = (0.25, 0.35, 0.45, 0.55)
ABS_ANGLES = (30.0, 45.0, 60.0)


@dataclass(frozen=True)
class Gate:
    rule: str
    tau_s: float
    tau_m: float = 0.0
    theta_max: float = 180.0
    tau_abs: float | None = None
    theta_abs: float | None = None


@dataclass
class Evidence:
    top: np.ndarray
    winner: np.ndarray
    margin: np.ndarray
    winner_gap: np.ndarray
    worst_gap: np.ndarray

    @classmethod
    def from_trace(cls, trace):
        scores, gaps = trace.scores, trace.gaps
        winner = scores.argmax(axis=-1)
        top = scores.max(axis=-1)
        second = np.partition(scores, -2, axis=-1)[:, :, -2]
        if not np.isfinite(second).all():
            raise ValueError("at least two observed candidates required")
        return cls(
            top,
            winner,
            top - second,
            np.take_along_axis(gaps, winner[:, :, None], axis=-1)[:, :, 0],
            np.where(np.isfinite(scores), gaps, 0).max(axis=-1),
        )


def first_hit(eligible):
    """Zero-based first crossing; the horizon is a sentinel for no crossing."""
    return np.where(eligible.any(axis=1), eligible.argmax(axis=1), eligible.shape[1])


def commit_time(e, gate):
    accept = e.top >= gate.tau_s
    if gate.rule in ("B", "C"):
        accept &= e.margin >= gate.tau_m
    if gate.rule == "C":
        accept &= e.winner_gap <= gate.theta_max
    return first_hit(accept)


def absent_time(e, gate):
    if gate.tau_abs is None:
        return np.full(len(e.top), e.top.shape[1])
    # Every candidate must have nearby evidence, and even the best score must be low.
    return first_hit((e.top < gate.tau_abs) & (e.worst_gap <= gate.theta_abs))


def first_decision(winner, commit, reject):
    horizon = winner.shape[1]
    first = np.minimum(commit, reject)
    idx = np.minimum(first, horizon - 1)
    decision = np.where(commit <= reject, winner[np.arange(len(winner)), idx], ABSENT)
    return idx + 1, np.where(first == horizon, ABSTAIN, decision)


def decide(e, gate):
    return first_decision(e.winner, commit_time(e, gate), absent_time(e, gate))


def plausible(scores, gaps, gate):
    """Descriptive per-step set only. Membership can recover and never prunes the planner."""
    present = np.isfinite(scores)
    if gate.rule == "C":
        behind = scores.max(axis=-1, keepdims=True) - scores > gate.tau_m
        present &= ~(behind & (gaps <= gate.theta_max))
    if gate.tau_abs is None:
        return present
    return present & ~((scores < gate.tau_abs) & (gaps <= gate.theta_abs))


def calibrate(traces):
    expected = {(s, r) for s in TRAIN for r in CORE}
    if (
        len(traces) != len(expected)
        or {(t.scene, t.strategy) for t in traces} != expected
        or any(t.mode != "true/true" or t.trial != 0 for t in traces)
    ):
        raise ValueError(
            "calibration requires precisely the three training scenes and two core routes"
        )
    # Concatenate within each route. Each query has one present and one absent episode.
    evs = [Evidence.from_trace(t) for t in traces]
    e = Evidence(
        **{f: np.concatenate([getattr(v, f) for v in evs]) for f in Evidence.__annotations__}
    )
    target = np.concatenate([np.where(t.absent, ABSENT, t.truth) for t in traces])
    route = np.concatenate([np.repeat(t.strategy, len(t.truth)) for t in traces])
    parts = [route == r for r in CORE]
    for t in traces:
        if sorted(np.array(t.queries)[t.absent]) != sorted(np.array(t.queries)[~t.absent]):
            raise ValueError("unpaired training episodes")
    horizon = e.top.shape[1]
    absent_options = {(None, None): np.full(len(target), horizon)}
    for low, angle in product(LOW_SCORES, ABS_ANGLES):
        absent_options[low, angle] = first_hit((e.top < low) & (e.worst_gap <= angle))
    results = []
    for rule in "ABC":
        best = {}
        for score, margin, angle in product(
            SCORES, MARGINS if rule != "A" else (0.0,), ANGLES if rule == "C" else (180.0,)
        ):
            base = Gate(rule, score, margin, angle)
            commit = commit_time(e, base)
            for (low, abs_angle), reject in absent_options.items():
                if low is not None and (rule != "C" or low >= score):
                    continue
                steps, pred = first_decision(e.winner, commit, reject)
                correct = pred == target
                wrong = (pred != ABSTAIN) & ~correct
                risks = [float(wrong[p].mean()) for p in parts]
                worst = max(risks)
                # Maximize definitive, correct decisions (both present and absent), then
                # prefer earlier correct answers, fewer mistakes, then first grid choice.
                key = (
                    int(correct.sum()),
                    int((horizon + 1 - steps[correct]).sum()),
                    -int(wrong.sum()),
                )
                for cap in CAPS:
                    if worst > cap or (cap in best and key <= best[cap][0]):
                        continue
                    gate = Gate(rule, score, margin, angle, low, abs_angle)
                    best[cap] = (
                        key,
                        dict(
                            cap=cap,
                            gate=asdict(gate),
                            train_n=len(target),
                            correct=key[0],
                            wrong=int(wrong.sum()),
                            risk_by_route=dict(zip(CORE, risks, strict=True)),
                        ),
                    )
        results.extend(best[cap][1] for cap in CAPS)
    return dict(
        train_scenes=list(TRAIN),
        train_mode="true/true",
        routes=list(CORE),
        objective="maximize correct terminal decisions, then earlier correct decisions, then fewer errors",
        risk="(wrong identity + false ABSENT + absent false accept) / all paired episodes, per core route",
        grid=dict(
            scores=SCORES,
            margins=MARGINS,
            angles=ANGLES,
            low_scores=LOW_SCORES,
            absent_angles=ABS_ANGLES,
            disabled_absent=True,
        ),
        operating_points=results,
    )
