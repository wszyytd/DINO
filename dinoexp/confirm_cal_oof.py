"""Complete-menu, fixed-prefix outer-fold evaluation; identities enter after both choices."""

from collections import defaultdict
import json
import numpy as np
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET
from .dispersed_evidence import advance
from .evidence_world_confirm_cal import rollout
from .evidence_world_data import Evaluator
from .evidence_world_policy import suffix_values
from .world_confirm_audit import oracle_menu, route_order

CLASSES = ("correct_confirm", "visited_target_without_correct_confirm", "only_visited_decoys")
HIGH = 0.5


def auc_pairs(positives, negatives):
    if not len(positives) or not len(negatives):
        return 0.0, 0
    n = np.sort(negatives)
    wins = 0.5 * (
        np.searchsorted(n, positives, side="left") + np.searchsorted(n, positives, side="right")
    )
    return float(wins.sum()), len(n) * len(positives)


def diagnose(sim, entries, models, cal, gate, threshold):
    if sim.name not in TRAIN or any(r["scene"] != sim.name for r in entries):
        raise ValueError("outer diagnosis accepts training scenes only")
    cases = {(sim.a.queries[c.q], c.gallery, c.layout): c for c in sim.cases() if c.goal >= 0}
    reader = Evaluator(sim)
    rows, dist = [], defaultdict(list)
    for r in entries:
        c = cases[r["query"], r["gallery"], int(r["layout"])]
        history = json.loads(r["prefix"])
        paths = ((0,),) * len(c.kept)
        board = sim.board(c.kept, c.layout)
        src, spent = board.start, 0.0
        for a in history:
            spent += board.cost[src, a]
            paths = advance(paths, a)
            src = a
        if not np.isclose(spent, float(r["meters"])):
            raise ValueError("archived prefix geometry mismatch")
        menu = board.menu(history, BUDGET - spent)
        state = reader.state(c, paths)
        soft, prob = rollout(
            models, cal, state, menu.first, menu.last, menu.two, gate, threshold, "B"
        )
        hard = suffix_values(
            models.world,
            models.belief,
            state,
            menu.first,
            menu.last,
            menu.two,
            gate,
            threshold,
            "B",
        )
        order, _ = route_order(menu, soft, models.setting)
        hard_order, _ = route_order(menu, hard, models.setting)
        actual, second, _, _ = oracle_menu(sim.book, c, paths, menu, gate)
        success = actual == c.goal
        if len(order) != int(r["routes"]) or success.sum() != int(r["success"]):
            raise ValueError("different full menu or oracle from frozen audit")
        f = menu.first // 24
        l = menu.last // 24
        visited_true = (f == c.goal) | (second & (l == c.goal))
        ix = np.arange(len(f))
        visit_p = np.maximum(prob[ix, f], np.where(second, prob[ix, l], 0))
        pos = prob[success, c.goal]
        missed = prob[~success & visited_true, c.goal]
        neg = visit_p[~success & ~visited_true]
        for label, arr in zip(CLASSES, (pos, missed, neg), strict=True):
            if len(arr):
                dist[label].append(arr.astype(np.float32))
        wins, count = auc_pairs(pos, neg)
        candidates = np.arange(len(c.kept))
        labels = actual[:, None] == candidates
        predicted = prob.astype(float).clip(1e-12, 1 - 1e-12)
        visited = (f[:, None] == candidates) | (second[:, None] & (l[:, None] == candidates))
        decoy_negative = visited & (candidates != c.goal) & ~labels
        row = dict(
            scene=sim.name,
            query=r["query"],
            gallery=c.gallery,
            layout=c.layout,
            moves=len(history),
            routes=len(order),
            success=int(success.sum()),
            requires_second=bool(success.any() and not (success & ~menu.two).any()),
            auc_wins=wins,
            auc_pairs=count,
            auc=wins / count if count else None,
            candidate_events=int(labels.size),
            nll_sum=float(-np.where(labels, np.log(predicted), np.log1p(-predicted)).sum()),
            brier_sum=float(((predicted - labels) ** 2).sum()),
            decoy_negative=int(decoy_negative.sum()),
            decoy_false_high=int(((prob >= HIGH) & decoy_negative).sum()),
        )
        for name, ranking in (("soft", order), ("hard", hard_order)):
            chosen = ranking[0]
            row[name + "_first"] = bool(success[menu.first == menu.first[chosen]].any())
            row[name + "_suffix"] = bool(success[chosen])
            row[name + "_rank"] = (
                int(np.flatnonzero(success[ranking])[0] + 1) if success.any() else None
            )
        row.update(
            archived_first=r["first_has_success"] == "True",
            archived_suffix=r["chosen_route_success"] == "True",
            archived_rank=int(r["best_policy_rank"]) if success.any() else None,
            archived_all_zero=r["success_all_zero"] == "True",
            archived_menu_zero=r["menu_all_zero"] == "True",
            soft_all_zero=bool(success.any() and np.all(pos == 0)),
            soft_menu_zero=bool(np.all(prob[:, c.goal] == 0)),
        )
        rows.append(row)
    return rows, {k: np.concatenate(v) for k, v in dist.items()}


def paired_change(hits, draws=2000):
    """Prefix-weighted difference; resample whole references within each scene."""
    clusters = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    for r in hits:
        clusters[r["scene"]][r["query"]] += (int(r["soft_first"]) - int(r["hard_first"]), 1)
    rng = np.random.default_rng(6179)
    sample = np.zeros((draws, 2))
    for group in clusters.values():
        a = np.array(list(group.values()))
        sample += a[rng.integers(0, len(a), size=(draws, len(a)))].sum(1)
    return np.quantile(sample[:, 0] / sample[:, 1], [0.025, 0.975]).tolist()


def summaries(rows, dist):
    if (
        len(rows) != 7546
        or sum(r["success"] > 0 for r in rows) != 2411
        or sum(r["requires_second"] for r in rows) != 1472
    ):
        raise ValueError("unexpected opportunity cohort")
    result, risk = [], []
    for group in ("all", *TRAIN):
        part = [r for r in rows if group == "all" or r["scene"] == group]
        for subset in ("within_two", "requires_second"):
            hits = [
                r for r in part if r["success"] and (subset == "within_two" or r["requires_second"])
            ]
            line = dict(group=group, subset=subset, n=len(hits), live_prefixes=len(part))
            event_count = sum(r["candidate_events"] for r in part)
            for k in ("nll", "brier"):
                line["entire_menu_" + k] = sum(r[k + "_sum"] for r in part) / event_count
            negatives = sum(r["decoy_negative"] for r in part)
            line["entire_menu_false_high_n"] = sum(r["decoy_false_high"] for r in part)
            line["entire_menu_decoy_negatives"] = negatives
            line["entire_menu_decoy_false_high_rate"] = line["entire_menu_false_high_n"] / negatives
            for key in (
                "soft_first",
                "hard_first",
                "archived_first",
                "soft_suffix",
                "hard_suffix",
                "archived_suffix",
                "soft_all_zero",
                "soft_menu_zero",
                "archived_all_zero",
                "archived_menu_zero",
            ):
                line[key] = float(np.mean([r[key] for r in hits]))
            for label in ("soft", "hard", "archived"):
                line[label + "_rank_median"] = float(np.median([r[label + "_rank"] for r in hits]))
            line["rank_median"] = line["soft_rank_median"]
            line["first_delta_ci_lo"], line["first_delta_ci_hi"] = paired_change(hits)
            line["paired_first_gained"] = sum(r["soft_first"] and not r["hard_first"] for r in hits)
            line["paired_first_lost"] = sum(r["hard_first"] and not r["soft_first"] for r in hits)
            auc = [r for r in hits if r["auc_pairs"]]
            line["auc_prefixes"] = len(auc)
            line["auc_macro"] = float(np.mean([r["auc"] for r in auc])) if auc else None
            line["auc_pair_weighted"] = (
                sum(r["auc_wins"] for r in auc) / sum(r["auc_pairs"] for r in auc) if auc else None
            )
            result.append(line)
        for label in CLASSES:
            values = np.concatenate(
                [
                    a
                    for (s, k), lst in dist.items()
                    if k == label and (s == group or group == "all")
                    for a in lst
                ]
            )
            risk.append(
                dict(
                    group=group,
                    category=label,
                    n=len(values),
                    mean=float(values.mean(dtype=float)),
                    median=float(np.median(values)),
                    p95=float(np.quantile(values, 0.95)),
                    high_rate=float((values >= HIGH).mean()),
                    high_threshold=HIGH,
                )
            )
    return result, risk
