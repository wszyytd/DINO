"""Matched horizon/predictor policies and fixed-prefix evaluation for task B."""

import json

import numpy as np
import torch

from .confirm_utility_oof import FourPlanner
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET, LAYOUTS, STATIONS, Menu
from .dispersed_evidence import advance
from .dispersed_replay import Replay
from .evidence_world_closed import episode
from .evidence_world_data import Evaluator
from .online_stopping_rules import ABSTAIN
from .world_confirm_audit import oracle_menu

METHODS = ("direct_1step", "direct_2step", "wm_1step", "wm_2step")


class FactorialPlanner:
    def __init__(self, models, cal, direct, gate, threshold):
        self.world = FourPlanner(models, cal, gate, threshold, r=1.0)
        self.direct = direct
        self.direct_cache = {}
        self.gate, self.threshold = gate, threshold

    def choose(self, method, menu, state, paths):
        if method not in METHODS:
            raise ValueError(method)
        ids = np.flatnonzero(~menu.two) if method.endswith("1step") else np.arange(len(menu.two))
        legal = menu.subset(ids)
        if method.startswith("wm_"):
            q = self.world.terms("B", legal, state, paths)[:, 1]
        else:
            cache = self.direct_cache.setdefault(paths, {})
            keys = legal.first * (4 * STATIONS + 1) + np.where(legal.two, legal.last + 1, 0)
            missing = np.fromiter((k not in cache for k in keys), bool, len(keys))
            if missing.any():
                predicted = self.direct.predict(state, legal.subset(missing))
                cache.update(zip(keys[missing], predicted.tolist(), strict=True))
            q = np.array([cache[k] for k in keys])
        if not np.isfinite(q).all() or np.any((q < -1e-6) | (q > 1 + 1e-6)):
            raise ValueError("invalid first-confirmation probability")
        order = np.lexsort(
            (legal.last, legal.first, legal.two, legal.meters, -q / (legal.meters + 10.0))
        )
        return int(ids[order[0]])

    def pick(self, method, task, menu, pub, state, paths):
        if task != "B":
            raise ValueError("task B only")
        return int(menu.first[self.choose(method, menu, state, paths)])


def archived_choice(menu, row):
    first = int(row["first"])
    second = row["second"]
    mask = (menu.first == first) & (
        (menu.two & (menu.last == int(second))) if second != "" else ~menu.two
    )
    matches = np.flatnonzero(mask)
    if len(matches) != 1:
        raise ValueError("archived world-model route missing from common menu")
    return int(matches[0])


def fixed_prefix(reader, case, planner, record, archived):
    history = json.loads(record["prefix"])
    board = reader.replay.board(case.kept, case.layout)
    paths, spent, src = ((0,),) * board.n, 0.0, board.start
    for action in history:
        spent += board.cost[src, action]
        paths = advance(paths, action)
        src = action
    if (
        not np.isclose(spent, float(record["meters"]))
        or len(history) != int(record["moves"])
        or record["prefix"] != archived["prefix"]
        or case.goal < 0
    ):
        raise ValueError("different fixed prefix")
    menu = board.menu(history, BUDGET - spent)
    state = reader.state(case, paths)
    choices = {m: planner.choose(m, menu, state, paths) for m in METHODS[:-1]}
    choices["wm_2step"] = archived_choice(menu, archived)
    # Choices are final before revealing any counterfactual labels.
    actual, _, _, _ = oracle_menu(reader.replay.book, case, paths, menu, planner.gate)
    success = actual == case.goal
    if len(actual) != int(record["routes"]) or int(success.sum()) != int(record["success"]):
        raise ValueError("different legal menu or first-C labels")
    rows = []
    for method, i in choices.items():
        first = int(menu.first[i])
        first_ok = bool(success[menu.first == first].any())
        single = method.endswith("1step")
        adapted = None
        next_action = None
        if single:
            adapted = bool(success[i])
            suffixes = np.flatnonzero(menu.two & (menu.first == first))
            if actual[i] == ABSTAIN and len(suffixes):
                # Exactly the originally affordable children; price only the remaining leg.
                actions = menu.last[suffixes]
                leg = board.cost[first, actions]
                next_menu = Menu(actions, actions, np.zeros(len(actions), bool), leg, leg)
                after = advance(paths, first)
                j = planner.choose(method, next_menu, reader.state(case, after), after)
                next_action = int(actions[j])
                adapted = bool(success[suffixes[j]])
        elif method == "wm_2step" and (
            first_ok != (archived["first_ok"] == "True")
            or bool(success[i]) != (archived["suffix_ok"] == "True")
        ):
            raise ValueError("archived world result disagrees with fresh oracle")
        rows.append(
            dict(
                scene=case.name,
                query=record["query"],
                gallery=case.gallery,
                layout=case.layout,
                moves=len(history),
                prefix=record["prefix"],
                routes=len(actual),
                success=int(success.sum()),
                requires_second=bool(success.any() and not success[~menu.two].any()),
                method=method,
                first=first,
                first_ok=first_ok,
                planned_second=int(menu.last[i]) if menu.two[i] else None,
                preselected_ok=None if single else bool(success[i]),
                replanned_second=next_action,
                replanned_ok=adapted,
            )
        )
    return rows


def evaluate_query(spec):
    held, archive, offsets, q, models, cal, direct, gate, threshold, entries = spec
    if held not in TRAIN:
        raise ValueError("expected a held training scene")
    torch.set_num_threads(1)
    sim = Replay(held, archive, offsets)
    reader = Evaluator(sim)
    canonical = {(c.gallery, c.layout): c for c in sim.cases() if c.q == q}
    planners = {}

    def get_planner(case):
        if case.kept not in planners:
            planners[case.kept] = FactorialPlanner(models, cal, direct, gate, threshold)
        return planners[case.kept]

    rows, episodes = [], []
    for record, archived in entries:
        if (record["scene"], record["query"]) != (held, archive.queries[q]):
            raise ValueError("mixed held-out reference")
        case = canonical[record["gallery"], int(record["layout"])]
        rows.extend(fixed_prefix(reader, case, get_planner(case), record, archived))
    cases = (c for c in sim.cases(range(len(LAYOUTS))) if c.q == q)
    for case in cases:
        for method in METHODS[:-1]:
            episodes.append(episode(reader, case, get_planner(case), method, "B")[0])
    return rows, episodes
