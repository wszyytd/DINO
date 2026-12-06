"""Archive-bound episodes, gallery construction and first-delivery accounting."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from .active_view_replay import yaw_vote
from .forecast_views import galleries
from .dispersed_board import Board, BUDGET, LAYOUTS
from .dispersed_evidence import PhotoBook, advance, decision, classify
from .dispersed_policy import choose


@dataclass(frozen=True)
class Case:
    name: str
    q: int
    gallery: str
    kept: tuple
    goal: int  # evaluator only; never included in the policy API
    layout: int


class Replay:
    def __init__(self, name, archive, offsets, head="uniform"):
        self.name = name
        self.a = archive
        self.book = PhotoBook(archive, head)
        self.offsets = offsets
        self.board = lru_cache(maxsize=120)(self._board)
        self.ep = galleries(archive.truth, 4)

    def _board(self, kept, layout):
        return Board(self.offsets[list(kept)], [LAYOUTS[layout][c] for c in kept])

    def cases(self, layouts=None):
        for n, q in enumerate(self.ep.query):
            kept = tuple(np.flatnonzero(self.ep.keep[n]).tolist())
            goal = kept.index(self.ep.goal[n]) if self.ep.goal[n] >= 0 else -1
            for layout in layouts if layouts is not None else (int(q) % len(LAYOUTS),):
                yield Case(self.name, int(q), str(self.ep.name[n]), kept, goal, layout)

    def episode(self, case, method, gate, threshold, setting, model):
        board = self.board(case.kept, case.layout)
        history = []
        paths = ((0,),) * board.n
        meters = 0.0
        crossings = 0
        entries = []
        partial = ""
        partial_m = 0.0
        while True:
            pub = self.book.public(case.kept, case.q, paths)
            kind, ids = decision(pub.scores, pub.gaps, gate, threshold, pub.near_observed)
            if kind != "continue":
                break
            menu = board.menu(history, BUDGET - meters)
            if not len(menu.first):
                origin, _, _, options = board.available(history)
                if len(options) and meters < BUDGET:
                    # Start the shortest legal unfinished leg; stop in transit without a write.
                    dest = int(options[board.cost[origin, options].argmin()])
                    partial = f"{self.a.labels[case.kept[board.car[dest]]]}@{self.a.frames[board.frame[dest]]}"
                    partial_m = BUDGET - meters
                    meters = BUDGET
                break
            nxt = choose(method, menu, pub, threshold, setting, model)
            origin = history[-1] if history else board.start
            meters += float(board.cost[origin, nxt])
            local = int(board.car[nxt])
            if history and board.car[origin] != local:
                crossings += 1
            if len(paths[local]) == 1:
                entries.append((case.kept[local], int(board.frame[nxt])))
            history.append(nxt)
            paths = advance(paths, nxt)
        labels = self.a.labels
        outcome = classify(kind, ids, case.goal)
        miss_stage = ""
        if outcome in ("wrong_shortlist", "wrong_confirm", "false_absent"):
            miss_stage = "after_entry" if history else "before_entry"
        return dict(
            scene=case.name,
            query=self.a.queries[case.q],
            gallery=case.gallery,
            layout=case.layout,
            visible=",".join(labels[c] for c in case.kept),
            reference_identity=labels[self.a.truth[case.q]],
            method=method,
            kind=kind,
            outcome=outcome,
            miss_stage=miss_stage,
            step=1 + len(history),
            meters=meters,
            crosses=crossings,
            candidates=",".join(labels[case.kept[i]] for i in ids),
            route=",".join(
                f"{labels[case.kept[board.car[x]]]}@{self.a.frames[board.frame[x]]}"
                for x in history
            ),
            unfinished_destination=partial,
            unfinished_m=partial_m,
            entries=entries,
        )

    def entry_errors(self, entries, truth_archive):
        """Post-hoc only. Compare the same car's accumulated yaw estimate before/after entry."""
        result = []
        for car, f in entries:
            world = self.a.world_rays[0, car]
            truth = yaw_vote(world, truth_archive.oracle_rays[0, car])

            result.append(
                (
                    car,
                    f,
                    yaw_error(self.book.node(car, (0,))[1], truth),
                    yaw_error(self.book.node(car, (0, f))[1], truth),
                )
            )
        return result


def yaw_error(vote, truth):
    yaw = np.angle(vote) if abs(vote) > 1e-10 else 0.0
    return float(abs(np.rad2deg(np.angle(np.exp(1j * (yaw - np.angle(truth)))))))
