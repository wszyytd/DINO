"""Leave-one-scene-out diagnostics on the frozen two-observation menu."""

from types import SimpleNamespace

import numpy as np

from .active_view_replay import TEMPERATURE
from .forecast_models import tail_mass
from .forecast_policy import Choice
from .forecast_results import selected, winrate
from .forecast_views import GALLERIES
from .online_stopping_replay import TWINS
from .online_stopping_report import outcomes
from .online_stopping_rules import ABSTAIN
from .two_step_forks import MATCH_M


def candidate_weights(ep, scores, temperature):
    if temperature is None:
        return ep.keep / ep.keep.sum(axis=1, keepdims=True)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    masked = np.where(ep.keep, scores[ep.query], -np.inf)
    weight = np.exp((masked - masked.max(axis=1, keepdims=True)) / temperature)
    return weight / weight.sum(axis=1, keepdims=True)


def weighted_angular_gain(ep, current_gap, gaps, weights):
    return (np.maximum(current_gap[ep.query] - gaps[:, ep.query], 0.0) * weights).sum(axis=-1)


def geometry_choices(menu, ep, root_score, root_gap, gaps, *, temperatures=None):
    """Score at the common root, using only current matches and virtual slot angles."""
    # The equal-weight gain control isolates the weighting change. Frozen geometry
    # additionally penalizes the worst remaining gap and is evaluated separately.
    starts, parent = np.unique(menu.first, return_inverse=True)
    order = np.lexsort((menu.second, menu.total_m, menu.first, menu.first_m))
    choices = {}
    if temperatures is None:
        temperatures = {"uniform_gain": None, "weighted_gain": TEMPERATURE}
    for method, temperature in temperatures.items():
        weights = candidate_weights(ep, root_score, temperature)
        values = weighted_angular_gain(ep, root_gap, gaps, weights)
        first = values[: len(starts)][parent]
        rank = first + 0.95 * np.maximum(values[len(starts) :] - first, 0.0)
        route = order[np.argmax(rank[order], axis=0)]
        choices[method] = Choice(route, route.copy(), rank)
    return choices


def matched_pairs(menu):
    return np.where(
        np.triu(
            (menu.first[:, None] != menu.first)
            & (np.abs(menu.first_m[:, None] - menu.first_m) <= MATCH_M)
            & (np.abs(menu.total_m[:, None] - menu.total_m) <= MATCH_M),
            1,
        )
    )


def diagnose(scene, name, menu, ep, forecast, actual, threshold):
    """Score terminal forecasts only when both first observations left the query live."""
    nfirst = len(np.unique(menu.first))
    tail = tail_mass(forecast.probabilities[nfirst:], threshold)
    mean = forecast.mean[nfirst:]
    cross = actual.readings[nfirst:, 0] >= threshold
    twins = [scene.labels.index(c) for c in TWINS[name]]
    candidates = np.arange(len(scene.labels))
    left, right = matched_pairs(menu)
    ranks, calibration = [], []
    for j, q in enumerate(ep.query):
        truth = scene.truth[q]
        keep = ep.keep[j]
        live = actual.step[:, j] == 3
        both = live[left] & live[right]
        pairs = left[both], right[both]
        attrs = dict(scene=name, query=scene.queries[q], gallery=ep.name[j])
        t, m = tail[:, q], mean[:, q]
        # The true identity is used only in the evaluator. max_visible is a
        # deployable score and can give the highest tail to a substitute.
        if keep[truth]:
            for event, good, p, mu in (
                ("target_cross", cross[:, q, truth], t[:, truth], m[:, truth]),
                (
                    "correct_commit",
                    actual.final[:, j] == truth,
                    t[:, keep].max(1),
                    m[:, keep].max(1),
                ),
            ):
                w, count = winrate(p, good, pairs)
                w_mean, _ = winrate(mu, good, pairs)
                ranks.append(
                    dict(
                        **attrs,
                        event=event,
                        live_pairs=int(both.sum()),
                        discordant_pairs=count,
                        tail_win=w,
                        mean_win=w_mean,
                    )
                )
        twin = np.isin(candidates, twins) & (truth in twins) & (candidates != truth)
        for role, mask in (
            ("target", candidates == truth),
            ("twin", twin),
            ("other", (candidates != truth) & ~twin),
        ):
            used = keep & mask
            if not np.any(used) or not np.any(live):
                continue
            prob = t[live][:, used].ravel()
            observed = cross[live, q][:, used].ravel()
            calibration.append(
                dict(
                    **attrs,
                    role=role,
                    reads=len(prob),
                    crossings=int(observed.sum()),
                    tail_sum=float(prob.sum()),
                    brier_sum=float(np.square(prob - observed).sum()),
                    below_reads=int((~observed).sum()),
                    below_tail_sum=float(prob[~observed].sum()),
                )
            )
    return ranks, calibration


def rank_summary(rows):
    result = []
    for key in sorted({(r["scene"], r["gallery"], r["event"]) for r in rows}):
        group = [r for r in rows if (r["scene"], r["gallery"], r["event"]) == key]
        informative = [r for r in group if r["discordant_pairs"]]
        result.append(
            dict(
                scene=key[0],
                gallery=key[1],
                event=key[2],
                queries=len(group),
                informative=len(informative),
                pairs=sum(r["discordant_pairs"] for r in informative),
                **{
                    k: float(np.mean([r[k] for r in informative])) if informative else None
                    for k in ("tail_win", "mean_win")
                },
            )
        )
    return result


def calibration_summary(rows):
    result = []
    for key in sorted({(r["scene"], r["gallery"], r["role"]) for r in rows}):
        rs = [r for r in rows if (r["scene"], r["gallery"], r["role"]) == key]
        n = sum(r["reads"] for r in rs)
        neg = sum(r["below_reads"] for r in rs)
        result.append(
            dict(
                scene=key[0],
                gallery=key[1],
                role=key[2],
                queries=len(rs),
                reads=n,
                crossings=sum(r["crossings"] for r in rs),
                actual_rate=sum(r["crossings"] for r in rs) / n,
                mean_tail=sum(r["tail_sum"] for r in rs) / n,
                tail_below=sum(r["below_tail_sum"] for r in rs) / neg if neg else None,
                brier=sum(r["brier_sum"] for r in rs) / n,
            )
        )
    return result


def geometry_results(scene, name, ep, menu, actual, choices):
    truth = scene.truth[ep.query]
    cohort = SimpleNamespace(
        scene=name,
        truth=truth,
        absent=ep.name == "absent3",
        twin=np.isin(truth, [scene.labels.index(c) for c in TWINS[name]]),
    )
    episodes, totals = [], []
    for method, choice in choices.items():
        answer, step, meters = selected(actual, menu, choice)
        code = outcomes(cohort, answer)
        ok = answer == ep.goal
        first = menu.first[choice.route]
        second = menu.second[choice.route]
        for j, q in enumerate(ep.query):
            episodes.append(
                dict(
                    scene=name,
                    gallery=ep.name[j],
                    query=scene.queries[q],
                    method=method,
                    outcome=code[j],
                    step=int(step[j]),
                    meters=float(meters[j]),
                    first=scene.frames[first[j]] if step[j] > 1 else "",
                    second=scene.frames[second[j]] if step[j] > 2 else "",
                )
            )
        for gallery in GALLERIES:
            mask = ep.name == gallery
            totals.append(
                dict(
                    scene=name,
                    gallery=gallery,
                    method=method,
                    n=int(mask.sum()),
                    correct=int(ok[mask].sum()),
                    wrong=int(((answer != ABSTAIN) & ~ok & mask).sum()),
                    undecided=int(((answer == ABSTAIN) & mask).sum()),
                    meters=float(meters[mask].mean()),
                )
            )
    return episodes, totals
