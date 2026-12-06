"""Frozen-policy evaluation. The simulator alone can request the chosen real photo."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch

from .dispersed_board import BUDGET, LAYOUTS
from .dispersed_evidence import advance, classify, decision
from .dispersed_policy import best_action, choose
from .dispersed_replay import Replay
from .evidence_world_data import Evaluator
from .evidence_world_heads import fit_readouts
from .evidence_world_policy import direct_values, suffix_values

BASE = ("geometry_cross", "near_first_geometry", "value_predictor_v1")
METHODS_A = (*BASE, "direct_8slot", "wm_1step", "wm_2step")
METHODS_B = (*METHODS_A, "direct_8slot_retrained")


@dataclass
class Models:
    world: object
    belief: object
    direct_a: object
    direct_b: object
    baseline: object
    setting: tuple

    def checkpoint(self):
        return {
            name: getattr(self, name).state_dict()
            for name in ("world", "belief", "direct_a", "direct_b")
        }


def fit_heads(by_scene, world, gate, threshold, baseline, selected, args):
    belief, a, b, diag = fit_readouts(by_scene, gate, threshold, args.epochs, args.seed)
    operating_points = {
        tuple(selected[m]["setting"])
        for m in ("geometry_cross", "near_first_geometry", "value_predictor")
    }
    if len(operating_points) != 1:
        raise ValueError("expected the identical published distance operating point")
    setting = operating_points.pop()
    models = Models(world, belief, a, b, baseline, setting)
    for net in (world, belief, a, b):
        net.eval().requires_grad_(False)
    diag.update(
        parameters={
            name: sum(p.numel() for p in getattr(models, name).parameters())
            for name in ("world", "belief", "direct_a", "direct_b")
        },
        branches=world.branches,
        distance=setting,
        training_seed=args.seed,
        epochs=args.epochs,
        bad_weight=2.0,
        shrink_or_progress_weight=0.25,
        distance_source="shared train-selected operating point of frozen v1 baselines",
        task_b_progress="entropy decrease / log(number of hypotheses)",
        task_b_direct_transfer="use frozen A weights and the A ranking formula",
    )
    return models, diag


class Planner:
    """Public interface, local to a single reference and visible gallery across layouts."""

    def __init__(self, models, gate, threshold):
        self.models, self.gate, self.threshold = models, gate, threshold
        self.cache = {}

    def pick(self, method, task, menu, pub, state, paths):
        m = self.models
        if method in BASE:
            key = "value_predictor" if method == "value_predictor_v1" else method
            return choose(key, menu, pub, self.threshold, m.setting, m.baseline)
        if method == "wm_1step":
            menu = menu.subset(~menu.two)
        direct = method.startswith("direct_")
        # Evidence values are independent of layout costs. Distances and tie-breaking
        # are always recomputed with this layout's entire legal menu.
        scorer = method if direct else ("world", task)
        values = self.cache.setdefault((scorer, paths), {})
        ids = menu.first * 97 + np.where(menu.two, menu.last + 1, 0)
        missing = np.array([int(r) not in values for r in ids], bool)
        if missing.any():
            a, b, two = menu.first[missing], menu.last[missing], menu.two[missing]
            if direct:
                head = m.direct_b if method == "direct_8slot_retrained" else m.direct_a
                prediction = direct_values(
                    head, state, a, b, two, reward_shrink=method != "direct_8slot_retrained"
                )
            else:
                prediction = suffix_values(
                    m.world, m.belief, state, a, b, two, self.gate, self.threshold, task
                )
            if not np.all(np.isfinite(prediction)):
                raise FloatingPointError("nonfinite menu utility")
            values.update(zip(ids[missing].tolist(), prediction.tolist(), strict=True))
        return best_action(menu, np.array([values[i] for i in ids]), m.setting)


def episode(reader, case, planner, method, task):
    sim = reader.replay
    board = sim.board(case.kept, case.layout)
    paths, history = ((0,),) * board.n, []
    meters, crosses, unfinished_m = 0.0, 0, 0.0
    unfinished = ""

    def name(action):
        return f"{sim.a.labels[case.kept[board.car[action]]]}@{sim.a.frames[board.frame[action]]}"

    while True:
        pub = sim.book.public(case.kept, case.q, paths)
        kind, ids = decision(
            pub.scores, pub.gaps, planner.gate, planner.threshold, pub.near_observed
        )
        if task == "B" and kind == "shortlist":
            kind = "continue"
        if kind != "continue":
            break
        menu = board.menu(history, BUDGET - meters)
        origin, _, _, options = board.available(history)
        if not len(menu.first):
            if len(options) and meters < BUDGET:
                dest = int(options[board.cost[origin, options].argmin()])
                unfinished, unfinished_m = name(dest), BUDGET - meters
                meters = BUDGET
            break
        state = None if method in BASE else reader.state(case, paths)
        action = planner.pick(method, task, menu, pub, state, paths)
        meters += board.cost[origin, action]
        crosses += int(bool(history) and board.car[action] != board.car[origin])
        history.append(action)
        paths = advance(paths, action)
    outcome = classify(kind, ids, case.goal)
    row = dict(
        mode="pred/pred",
        scene=case.name,
        query=sim.a.queries[case.q],
        gallery=case.gallery,
        layout=case.layout,
        method=method,
        kind=kind,
        outcome=outcome,
        meters=float(meters),
        crosses=crosses,
        step=len(history) + 1,
        visible=",".join(sim.a.labels[c] for c in case.kept),
        candidates=",".join(sim.a.labels[case.kept[c]] for c in ids) if kind != "continue" else "",
        route=",".join(name(x) for x in history),
        unfinished_destination=unfinished,
        unfinished_m=unfinished_m,
    )
    audit = None
    if task == "B" and outcome == "false_absent":
        audit = dict(
            **row,
            prefix=paths,
            scores=pub.scores.tolist(),
            gaps=pub.gaps.tolist(),
            replay_decision=kind,
        )
    return row, audit


def evaluate_chunk(spec):
    name, archive, offsets, models, gate, threshold, start, end = spec
    torch.set_num_threads(1)
    sim = Replay(name, archive, offsets)
    reader = Evaluator(sim)
    a, b, audits = [], [], []
    cases = (case for case in sim.cases(range(len(LAYOUTS))) if start <= case.q < end)
    for _, group in groupby(cases, key=lambda c: (c.q, c.kept, c.gallery)):
        planner = Planner(models, gate, threshold)
        for case in group:
            for task, methods, store in (("A", METHODS_A, a), ("B", METHODS_B, b)):
                for method in methods:
                    row, audit = episode(reader, case, planner, method, task)
                    store.append(row)
                    if audit is not None:
                        audits.append(audit)
    return a, b, audits


def evaluate_all(scenes, offsets, models, gate, threshold, jobs):
    specs = [
        (name, scenes[name], offsets[name], models, gate, threshold, start, start + 2)
        for name in ("scene_07", "scene_01")
        for start in range(0, len(scenes[name].queries), 2)
    ]
    a, b, audits = [], [], []
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    try:
        mapper = pool.map if pool else map
        for i, (ra, rb, hits) in enumerate(mapper(evaluate_chunk, specs), 1):
            a.extend(ra)
            b.extend(rb)
            audits.extend(hits)
            print(f"Closed-loop batches {i}/{len(specs)}", flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    n = sum(len(scenes[s].queries) for s in ("scene_07", "scene_01")) * 3 * len(LAYOUTS)
    if len(a) != n * len(METHODS_A) or len(b) != n * len(METHODS_B):
        raise ValueError("incomplete paired replay")
    return a, b, audits
