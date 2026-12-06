"""Paired root-only intervention on the published task A wm_2step episodes."""

import csv
import gzip
from itertools import groupby

from .dispersed_board import LAYOUTS, STATIONS
from .evidence_world_closed import Planner, episode


class NearFirstWM(Planner):
    def pick(self, method, task, menu, pub, state, paths):
        if method != "near_first_wm_2step" or task != "A":
            raise ValueError("the root intervention is defined only for task A wm_2step")
        if menu.start_zone_m is not None:
            distances = menu.start_zone_m[menu.first // STATIONS]
            menu = menu.subset(distances == distances.min())
        return super().pick("wm_2step", task, menu, pub, state, paths)


def archived_pairs(path):
    result = {}
    with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["method"] not in ("wm_2step", "direct_8slot"):
                continue
            if row["mode"] != "pred/pred":
                raise ValueError("unexpected direction protocol")
            key = (row["scene"], row["query"], row["gallery"], int(row["layout"]))
            pair = result.setdefault(key, {})
            if row["method"] in pair:
                raise ValueError(f"duplicate archived episode {key}")
            pair[row["method"]] = row
    if len(result) != 137 * 3 * len(LAYOUTS) or any(len(p) != 2 for p in result.values()):
        raise ValueError("incomplete original comparison")
    return result


def first_leg(sim, case, row):
    board = sim.board(case.kept, case.layout)
    if not row["route"]:
        return float(row["unfinished_m"]), True
    car, frame = row["route"].split(",", 1)[0].split("@")
    c = case.kept.index(sim.a.labels.index(car))
    a = c * STATIONS + sim.a.frames.index(frame) - 1
    public = board.menu([], 300.0)
    if a not in public.first:
        raise ValueError("archived first visit not on root menu")
    return float(board.cost[board.start, a]), bool(
        board.start_zone_m[c] == board.start_zone_m[public.first // STATIONS].min()
    )


def near_cases(reader, cases, models, gate, threshold, original):
    sim = reader.replay
    results = []
    for _, group in groupby(cases, key=lambda c: (c.q, c.gallery, c.kept)):
        planner = NearFirstWM(models, gate, threshold)
        for case in group:
            key = case.name, sim.a.queries[case.q], case.gallery, case.layout
            pair = original[key]
            old = pair["wm_2step"]
            direct = pair["direct_8slot"]
            old_first, near = first_leg(sim, case, old)
            # Removing competitors preserves the deterministic winner, including ties.
            if near:
                new = dict(old, method="near_first_wm_2step")
            else:
                new, _ = episode(reader, case, planner, "near_first_wm_2step", "A")
            new_first, valid = first_leg(sim, case, new)
            if not valid:
                raise AssertionError("near-first intervention left the near side")
            direct_first, _ = first_leg(sim, case, direct)
            row = dict(
                scene=key[0], query=key[1], gallery=key[2], layout=key[3], replayed=int(not near)
            )
            for label, r, first in (
                ("old", old, old_first),
                ("near", new, new_first),
                ("direct", direct, direct_first),
            ):
                good = r["outcome"] in ("correct_deliver", "correct_absent")
                total = float(r["meters"])
                row.update(
                    {
                        f"{label}_{k}": v
                        for k, v in dict(
                            first_m=first,
                            actual_m=total,
                            post_m=total - first,
                            capped_m=total if good else 300.0,
                            good=int(good),
                            nonempty=int(r["kind"] in ("confirm", "shortlist")),
                            kind=r["kind"],
                            outcome=r["outcome"],
                            route=r["route"],
                            candidates=r["candidates"],
                            step=int(r["step"]),
                            crosses=int(r["crosses"]),
                        ).items()
                    }
                )
            results.append(row)
    return results
