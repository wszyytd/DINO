"""Retrospective confirmation opportunities on live training-scene WM prefixes."""

import json
import numpy as np
import torch

from .direction_protocol import TRAIN
from .dispersed_board import BUDGET, STATIONS
from .dispersed_evidence import advance, frozen_decisions
from .dispersed_policy import best_action
from .evidence_world_model import pack, read
from .evidence_world_policy import suffix_values
from .online_stopping_rules import ABSTAIN


def route_order(menu, value, setting):
    form, c = setting
    utility = value / (menu.meters + c) if form == "ratio" else value - c * menu.meters
    priority = np.where(value > 1e-9, utility, -np.inf) if (value > 1e-9).any() else utility
    order = np.lexsort((menu.last, menu.first, menu.two, menu.meters, -priority))
    if menu.first[order[0]] != best_action(menu, value, setting):
        raise AssertionError("formal first-action mismatch")
    return order, utility


def oracle_menu(book, case, paths, menu, gate):
    """Reveal only in the evaluator, after fixing the choice. Absorb at the first C terminal."""
    starts, inv = np.unique(menu.first, return_inverse=True)
    parents = [advance(paths, a) for a in starts]
    reads = [book.read(case.kept, case.q, p) for p in parents]
    s, g = (np.stack([r[k] for r in reads])[inv] for k in (0, 1))
    decisions = frozen_decisions(s, g, gate)
    second = menu.two & (decisions == ABSTAIN)
    for i in np.flatnonzero(second):
        car, station = divmod(int(menu.last[i]), STATIONS)
        p = parents[inv[i]][car] + (station + 1,)
        node = book.node(case.kept[car], p)
        s[i, car], g[i, car] = node[2][case.q], node[3][case.q]
    if second.any():
        decisions[second] = frozen_decisions(s[second], g[second], gate)
    return decisions, second, s, g


def branch_stats(scores, gaps, weights, target, gate):
    """All inputs describe the same reachable leaf. No mixing of angles and scores across leaves."""
    b, leaves, n = scores.shape
    pred = frozen_decisions(
        scores.reshape(-1, n).astype(np.float32), gaps.reshape(-1, n), gate
    ).reshape(b, leaves)
    s, g = scores[:, :, target], gaps[:, :, target]
    f32 = scores.astype(np.float32)
    rival = np.delete(f32, target, axis=2).max(2)
    margin = f32[:, :, target] - rival
    winning = (f32.argmax(2) == target) & (margin >= gate.tau_m)
    eligible = winning & (g <= gate.theta_max) & (weights > 0)
    if not np.allclose(weights.sum(1), 1.0, rtol=0, atol=2e-6):
        raise ValueError("branch mass mismatch")
    row = np.arange(b)
    result = dict(
        p_confirm=((pred == target) * weights).sum(1),
        p_wrong_confirm=(((pred >= 0) & (pred != target)) * weights).sum(1),
    )
    for label, mask, criterion in (
        ("joint", eligible, s),
        ("peak", weights > 0, s),
        ("closest", weights > 0, -g),
    ):
        col = np.where(mask, criterion, -np.inf).argmax(1)
        for name, array in (("score", s), ("gap", g), ("mass", weights), ("margin", margin)):
            result[f"{label}_{name}"] = np.where(mask.any(1), array[row, col], np.nan)
    return result


@torch.inference_mode()
def forecast_menu(model, state, menu, goal, gate):
    """Goal indexes the evaluator's output statistics; neither transition receives it."""
    starts, inv = np.unique(menu.first, return_inverse=True)
    z, w = model.step(pack([state] * len(starts)), torch.from_numpy(starts))
    n = len(state.cars)
    _, s, g = read(z)
    m = w.shape[1]
    s, g, w = s[:, :n].numpy(), g[:, :n].numpy(), w.numpy().astype(float)
    stopped = frozen_decisions(s.astype(np.float32), g, gate).reshape(w.shape) != ABSTAIN
    s, g = s.reshape(-1, m, n), g.reshape(-1, m, n)
    chunks = []
    for start in range(0, len(inv), 48):
        sel = slice(start, start + 48)
        parent = inv[sel]
        size = len(parent)
        # A stopped parent (and each single-look route) is represented by one leaf.
        scores = np.broadcast_to(s[parent, :, None, :], (size, m, m, n)).copy()
        gaps = np.broadcast_to(g[parent, :, None, :], scores.shape).copy()
        mass = np.zeros((size, m, m))
        mass[:, :, 0] = w[parent]
        ii, jj = np.nonzero(menu.two[sel, None] & ~stopped[parent])
        if len(ii):
            child, cw = model.step(
                z.take(parent[ii] * m + jj), torch.from_numpy(menu.last[sel][ii])
            )
            _, cs, cg = read(child)
            scores[ii, jj] = cs[:, :n].numpy().reshape(-1, m, n)
            gaps[ii, jj] = cg[:, :n].numpy().reshape(-1, m, n)
            mass[ii, jj] = w[parent[ii], jj, None] * cw.numpy()
        chunks.append(
            branch_stats(
                scores.reshape(size, -1, n),
                gaps.reshape(size, -1, n),
                mass.reshape(size, -1),
                goal,
                gate,
            )
        )
    return {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}


def rank_bounds(values, tol=0.0):
    """Descending tied ranks; unqualified branches receive no rank."""
    finite = np.isfinite(values)
    v = np.sort(values[finite])
    low = np.zeros(len(values), int)
    high = low.copy()
    low[finite] = 1 + len(v) - np.searchsorted(v, values[finite] + tol, side="right")
    high[finite] = len(v) - np.searchsorted(v, values[finite] - tol, side="left")
    return low, high


def action_name(sim, case, action):
    c, f = divmod(int(action), STATIONS)
    return sim.a.labels[case.kept[c]] + "@" + sim.a.frames[f + 1]


def diagnose_case(reader, case, models, gate, threshold):
    sim = reader.replay
    if sim.name not in TRAIN or case.name != sim.name or case.goal < 0:
        raise ValueError("B confirmation diagnostics require a present gallery in 03/04/05")
    board = sim.board(case.kept, case.layout)
    history, paths, meters = [], ((0,),) * board.n, 0.0
    prefixes, details = [], []
    while True:
        scores, gaps, _ = sim.book.read(case.kept, case.q, paths)
        if frozen_decisions(scores[None], gaps[None], gate)[0] != ABSTAIN:
            break
        menu = board.menu(history, BUDGET - meters)
        if not len(menu.first):
            break
        state = reader.state(case, paths)
        v = suffix_values(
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
        order, utility = route_order(menu, v, models.setting)
        chosen = order[0]
        action = int(menu.first[chosen])
        actual, second, end_s, end_g = oracle_menu(sim.book, case, paths, menu, gate)
        success = actual == case.goal
        key = dict(
            scene=case.name,
            query=sim.a.queries[case.q],
            gallery=case.gallery,
            layout=case.layout,
            moves=len(history),
            target=sim.a.labels[case.kept[case.goal]],
        )
        row = dict(
            **key,
            prefix=json.dumps(history, separators=(",", ":")),
            meters=meters,
            routes=len(v),
            success=int(success.sum()),
            success_singles=int((success & ~menu.two).sum()),
            success_on_second=int((success & second).sum()),
            chosen_first=action_name(sim, case, action),
            chosen_suffix_second=action_name(sim, case, menu.last[chosen])
            if menu.two[chosen]
            else "",
            chosen_route_success=bool(success[chosen]),
            first_has_success=bool(success[menu.first == action].any()),
            success_all_zero=None,
            menu_all_zero=None,
            best_joint_rank=None,
            best_joint_rank_hi=None,
            best_probability_rank=None,
            best_probability_rank_hi=None,
            best_policy_rank=None,
            positive_successes=None,
            positive_routes=None,
            best_success_score=None,
            best_success_gap=None,
            chosen_joint_score=None,
            chosen_joint_gap=None,
        )
        if success.any():
            forecast = forecast_menu(models.world, state, menu, case.goal, gate)
            p = forecast["p_confirm"]
            jlo, jhi = rank_bounds(forecast["joint_score"], 1e-7)
            slo, shi = rank_bounds(forecast["peak_score"], 1e-7)
            glo, ghi = rank_bounds(-forecast["closest_gap"], 1e-7)
            plo, phi = rank_bounds(p)
            policy_rank = np.argsort(order) + 1
            eligible = success & (jlo > 0)
            if eligible.any():
                ix = np.where(eligible, forecast["joint_score"], -np.inf).argmax()
                row.update(
                    best_success_score=forecast["joint_score"][ix],
                    best_success_gap=forecast["joint_gap"][ix],
                )
            if jlo[chosen]:
                row.update(
                    chosen_joint_score=forecast["joint_score"][chosen],
                    chosen_joint_gap=forecast["joint_gap"][chosen],
                )
            row.update(
                success_all_zero=bool(np.all(p[success] == 0)),
                menu_all_zero=bool(np.all(p == 0)),
                best_joint_rank=int(jlo[success & (jlo > 0)].min())
                if (jlo[success] > 0).any()
                else None,
                best_joint_rank_hi=int(jhi[success & (jhi > 0)].min())
                if (jhi[success] > 0).any()
                else None,
                best_probability_rank=int(plo[success].min()),
                best_probability_rank_hi=int(phi[success].min()),
                best_policy_rank=int(policy_rank[success].min()),
                positive_successes=int((success & (p > 0)).sum()),
                positive_routes=int((p > 0).sum()),
            )
            # Keep every oracle success, the actual selected suffix and the highest pre-gate route.
            retain = success.copy()
            retain[chosen] = True
            if (jlo == 1).any():
                retain[np.flatnonzero(jlo == 1)[0]] = True
            for i in np.flatnonzero(retain):
                details.append(
                    dict(
                        **key,
                        first=action_name(sim, case, menu.first[i]),
                        second=action_name(sim, case, menu.last[i]) if menu.two[i] else "",
                        route_m=menu.meters[i],
                        chosen=bool(i == chosen),
                        success=bool(success[i]),
                        real_target_score=end_s[i, case.goal],
                        real_target_gap=end_g[i, case.goal],
                        revealed_looks=2 if second[i] else 1,
                        **{
                            k: float(a[i]) if np.isfinite(a[i]) else None
                            for k, a in forecast.items()
                        },
                        peak_rank_lo=slo[i],
                        peak_rank_hi=shi[i],
                        closest_gap_rank_lo=glo[i],
                        closest_gap_rank_hi=ghi[i],
                        pre_rank_lo=jlo[i] or None,
                        pre_rank_hi=jhi[i] or None,
                        p_rank_lo=plo[i],
                        p_rank_hi=phi[i],
                        utility=utility[i],
                        policy_rank=policy_rank[i],
                    )
                )
        prefixes.append(row)
        origin = history[-1] if history else board.start
        meters += board.cost[origin, action]
        history.append(action)
        paths = advance(paths, action)
    return prefixes, details
