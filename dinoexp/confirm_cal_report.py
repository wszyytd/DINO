"""Paired closed-loop results and the retrospective A363 local-confirmation oracle."""

import csv
import gzip
from collections import defaultdict
from statistics import mean

import numpy as np

from .dispersed_board import BUDGET, LAYOUTS, STATIONS
from .dispersed_evidence import advance, decision, frozen_decisions, shortlist
from .dispersed_replay import Replay
from .dispersed_report import table
from .evidence_world_report import summarize
from .online_stopping_rules import ABSTAIN

SOURCE = "experiment8_evidence_world_model_626syhml"
AUDIT = "experiment8_world_frozen_audit_4y6o7fn2"
OLD_A = ("wm_2step", "wm_2step_near_first", "direct_8slot", "value_predictor_v1")
OLD_B = (
    "wm_1step",
    "wm_2step",
    "direct_8slot",
    "direct_8slot_retrained",
    "geometry_cross",
    "near_first_geometry",
)
NEW_A = ("wm_2step_soft", "wm_2step_soft_near_first")
NEW_B = ("wm_1step_soft", "wm_2step_soft")
EPISODE = (
    "scene query gallery layout method mode kind outcome meters crosses step visible "
    "candidates route unfinished_destination unfinished_m"
).split()


def _read(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def _key(row):
    return row["scene"], row["query"], row["gallery"], int(row["layout"])


def _sim_cases(scenes, offsets):
    sims = {name: Replay(name, scenes[name], offsets[name]) for name in ("scene_01", "scene_07")}
    cases = {
        (name, sim.a.queries[c.q], c.gallery, c.layout): c
        for name, sim in sims.items()
        for c in sim.cases(range(len(LAYOUTS)))
    }
    return sims, cases


def _token(sim, case, action):
    c, i = divmod(int(action), STATIONS)
    return sim.a.labels[case.kept[c]] + "@" + sim.a.frames[i + 1]


def _action(sim, case, token):
    car, station = token.split("@")
    return case.kept.index(sim.a.labels.index(car)) * STATIONS + sim.a.frames.index(station) - 1


def _local_confirmations(sim, case, paths, menu, gate, threshold):
    """Eligible unique one/two-look successes, absorbing at every real task A terminal."""
    if not len(menu.first):
        return []
    first, inv = np.unique(menu.first, return_inverse=True)
    after = [advance(paths, int(a)) for a in first]
    reads = [sim.book.read(case.kept, case.q, p) for p in after]
    s, g, near = (np.stack([v[k] for v in reads]) for k in range(3))
    accept = frozen_decisions(s, g, gate)
    live = (accept == ABSTAIN) & (shortlist(s, g, threshold, near).sum(axis=1) > 2)
    # A first-look success is counted once, through its single-look menu entry.
    hits = [int(i) for i in np.flatnonzero(~menu.two & (accept[inv] == case.goal))]
    expand = np.flatnonzero(menu.two & live[inv])
    if len(expand):
        ss, gg = s[inv[expand]].copy(), g[inv[expand]].copy()
        car = case.goal
        for j, i in enumerate(expand):
            candidate, station = divmod(int(menu.last[i]), STATIONS)
            if candidate != car:
                raise ValueError("cross-zone suffix in local oracle")
            child = sim.book.node(case.kept[car], after[inv[i]][car] + (station + 1,))
            ss[j, car], gg[j, car] = child[2][case.q], child[3][case.q]
        hits.extend(expand[frozen_decisions(ss, gg, gate) == car].tolist())
    return hits


def counterfactuals(scenes, offsets, gate, threshold, pairs_path):
    sims, cases = _sim_cases(scenes, offsets)
    rows = []
    for r in _read(pairs_path):
        if r["gallery"] != "present3" or r["replayed"] != "1" or int(r["near_crosses"]) == 0:
            continue
        sim = sims[r["scene"]]
        case = cases[_key(r)]
        moves = [_action(sim, case, t) for t in r["near_route"].split(",")]
        if moves[0] // STATIONS != case.goal:
            continue
        leave = next(i for i, a in enumerate(moves) if a // STATIONS != case.goal)
        history = moves[:leave]
        board = sim.board(case.kept, case.layout)
        paths = ((0,),) * board.n
        spent = 0.0
        prev = board.start
        for a in history:
            spent += board.cost[prev, a]
            paths = advance(paths, a)
            s, g, near = sim.book.read(case.kept, case.q, paths)
            if decision(s, g, gate, threshold, near)[0] != "continue":
                raise ValueError("historical trajectory passed a task A terminal")
            prev = a
        menu = board.menu(history, BUDGET - spent)
        if moves[leave] not in menu.first:
            raise ValueError("unexpected historical exit/budget")
        local = menu.subset(
            (menu.first // STATIONS == case.goal) & (menu.last // STATIONS == case.goal)
        )
        hits = _local_confirmations(sim, case, paths, local, gate, threshold)
        best = (
            min(hits, key=lambda i: (local.meters[i], local.two[i], local.first[i], local.last[i]))
            if hits
            else None
        )
        remaining = float(r["near_actual_m"]) - spent
        suffix_cost = float(local.meters[best]) if hits else None
        saved = remaining - suffix_cost if hits else None
        best_actions = (
            ([local.first[best]] + ([local.last[best]] if local.two[best] else [])) if hits else []
        )
        rows.append(
            dict(
                scene=case.name,
                query=r["query"],
                gallery=case.gallery,
                layout=case.layout,
                target=sim.a.labels[case.kept[case.goal]],
                departure_prefix=",".join(_token(sim, case, a) for a in history),
                next_old_action=_token(sim, case, moves[leave]),
                depart_m=float(spent),
                remaining_budget_m=BUDGET - spent,
                hard_first_m=float(r["near_first_m"]),
                hard_actual_m=float(r["near_actual_m"]),
                hard_post_m=float(r["near_post_m"]),
                hard_outcome=r["near_outcome"],
                hard_kind=r["near_kind"],
                local_menu_routes=len(local.first),
                local_correct_one=sum(not local.two[i] for i in hits),
                local_correct_two=sum(bool(local.two[i]) for i in hits),
                opportunity=bool(hits),
                shortest_local_suffix=",".join(_token(sim, case, a) for a in best_actions),
                shortest_local_m=suffix_cost,
                forced_confirm_saved_m=saved,
                oracle_saved_m=max(0.0, saved) if hits else 0.0,
            )
        )
    if len(rows) != 363 or len({_key(r) for r in rows}) != 363:
        raise ValueError("expected the 363 published departure prefixes")
    return rows


def _compare_departures(cf, soft_a):
    soft = {_key(r): r for r in soft_a if r["method"] == "wm_2step_soft_near_first"}
    output = []
    for r in cf:
        s = soft[_key(r)]
        history = r["departure_prefix"].split(",")
        route = s["route"].split(",") if s["route"] else []
        same = route[: len(history)] == history
        local = bool(route) and all(t.split("@")[0] == r["target"] for t in route)
        local_confirm = local and s["kind"] == "confirm" and s["outcome"] == "correct_deliver"
        output.append(
            dict(
                **r,
                soft_route=s["route"],
                soft_outcome=s["outcome"],
                soft_kind=s["kind"],
                same_departure_prefix=same,
                soft_local_confirm=local_confirm,
                soft_local_confirm_from_prefix_in_2=same
                and local_confirm
                and 1 <= len(route) - len(history) <= 2,
                soft_actual_m=s["meters"],
                soft_actual_saved_m=r["hard_actual_m"] - float(s["meters"]),
                soft_post_m=s["post_m"],
                soft_post_saved_m=r["hard_post_m"] - float(s["post_m"]),
            )
        )
    return output


def _raw_episode(row, method, r):
    """Project the earlier near-first audit onto the common published episode columns."""
    return dict(
        row,
        method=method,
        kind=r["near_kind"],
        outcome=r["near_outcome"],
        meters=r["near_actual_m"],
        crosses=r["near_crosses"],
        step=r["near_step"],
        candidates=r["near_candidates"],
        route=r["near_route"],
    )


def _merged_task(out_root, task, fresh, sims, cases, mini, old14):
    path = out_root / SOURCE / f"episodes_task_{task.lower()}.tsv.gz"
    old_methods, new_methods = (OLD_A, NEW_A) if task == "A" else (OLD_B, NEW_B)
    rows = [r for r in _read(path) if r["method"] in old_methods and r["mode"] == "pred/pred"]
    if task == "A":
        baseline = {_key(r): r for r in rows if r["method"] == "wm_2step"}
        for r in _read(out_root / AUDIT / "pairs_a.tsv.gz"):
            old = baseline[_key(r)]
            if r["old_route"] != old["route"] or r["old_outcome"] != old["outcome"]:
                raise ValueError("archived task A pairing mismatch")
            rows.append(_raw_episode(old, "wm_2step_near_first", r))
    rows.extend(fresh)
    seen = defaultdict(set)
    clean = []
    first_legs = {}
    for r in rows:
        key = _key(r)
        m = r["method"]
        if key in seen[m] or r["mode"] != "pred/pred":
            raise ValueError(f"duplicate episode or wrong direction protocol: {key}/{m}")
        seen[m].add(key)
        # Only columns archived for every method are exported.
        v = {k: r[k] for k in EPISODE if k not in ("unfinished_destination", "unfinished_m")}
        for k in ("layout", "step", "crosses"):
            v[k] = int(v[k])
        v["meters"] = float(v["meters"])
        name, _, _, layout = key
        sim, case = sims[name], cases[key]
        first_token = r["route"].partition(",")[0]
        if first_token:
            address = (name, case.kept, layout, first_token)
            if address not in first_legs:
                board = sim.board(case.kept, layout)
                first = _action(sim, case, first_token)
                if first not in board.landing[board.n]:
                    raise ValueError("unrecognised initial station")
                first_legs[address] = float(board.cost[board.start, first])
            first_m = first_legs[address]
        else:
            first_m = v["meters"]
        v.update(
            first_m=first_m,
            post_m=v["meters"] - first_m,
            capped_m=v["meters"]
            if v["outcome"] in ("correct_absent", "correct_deliver")
            else BUDGET,
        )
        clean.append(v)
    expected = set(cases)
    if set(seen) != set(old_methods + new_methods) or any(
        keys != expected for keys in seen.values()
    ):
        raise ValueError(f"incomplete paired task {task} galleries or methods")
    stats = summarize(clean, task, mini, old14)
    grouped = defaultdict(list)
    for r in clean:
        groups = ["all", r["scene"]]
        if r["scene"] == "scene_01" and r["query"] in mini:
            groups.append("Mini35")
        if (r["scene"], r["query"]) in old14:
            groups.append("old14")
        for group in groups:
            grouped[group, r["gallery"], r["method"]].append(r)
    for s in stats:
        part = grouped[s["group"], s["gallery"], s["method"]]
        s.update(first_m=mean(r["first_m"] for r in part), post_m=mean(r["post_m"] for r in part))
    paired = []
    for (group, gallery, method), part in grouped.items():
        if method not in new_methods:
            continue
        by_key = {_key(r): r for r in part}
        for base in (*old_methods, *[m for m in new_methods if m != method]):
            pairs = [(b, by_key[_key(b)]) for b in grouped[group, gallery, base]]
            correct = lambda x: x["outcome"] in ("correct_deliver", "correct_absent")
            win = sum(not correct(b) and correct(s) for b, s in pairs)
            lost = sum(correct(b) and not correct(s) for b, s in pairs)
            paired.append(
                dict(
                    task=task,
                    group=group,
                    gallery=gallery,
                    method=method,
                    baseline=base,
                    episodes=len(pairs),
                    correct_gained=win,
                    correct_lost=lost,
                    correct_net=win - lost,
                    net_query_equiv=(win - lost) / len(LAYOUTS),
                    **{
                        "saved_" + k: mean(b[k] - s[k] for b, s in pairs)
                        for k in ("meters", "post_m", "first_m", "capped_m", "crosses")
                    },
                )
            )
    return clean, stats, paired


def _fmt(v):
    return "—" if v is None else f"{v:.2f}"


def _pc(v):
    return "—" if v is None else f"{v:.2%}"


def _task_table(lines, stats):
    lines.extend(
        [
            "",
            "|组|题型|策略|正确 / 回合|在库正确唯一确认率|在库误认 / 误报缺席 / 错名单|缺席正确拒识 / 误确认|缺席误确认率|非空交付率|在库保留率|未决率|首站后均米|实走 / 封顶均米|",
            "|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for s in stats:
        pr = s["gallery"] != "absent3"
        wrong = (
            f"{s['wrong_confirm_n']} / {s['false_absent_n']} / {s['wrong_shortlist_n']}"
            if pr
            else "—"
        )
        absent = "—" if pr else f"{s['correct_absent_n']} / {s['false_confirm_n']}"
        lines.append(
            "|"
            + "|".join(
                (
                    s["group"],
                    s["gallery"],
                    s["method"],
                    f"{s['correct_n']} / {s['n_episodes']}",
                    _pc(s["correct_confirm_rate"]),
                    wrong,
                    absent,
                    _pc(s["false_confirm_rate"]),
                    _pc(s["nonempty_rate"]),
                    _pc(s["retention"]),
                    _pc(s["undecided_rate"]),
                    _fmt(s["post_m"]),
                    f"{s['actual_m']:.2f} / {s['capped_m']:.2f}",
                )
            )
            + "|"
        )


def finish_report(
    folder, out_root, scenes, offsets, mini, old14, rows_a, rows_b, cf, stage_summary
):
    """Publish episode-paired evidence, the 363-prefix ledger, and both safety accounts."""
    sims, cases = _sim_cases(scenes, offsets)
    lines = [
        "# 冻结世界模型的软确认概率复测",
        "",
        "规则 C 只在真实观测上交卷。校准器只影响想象分支的估值。里程均为离散机位图上的模拟米数。",
        "",
        "## 第一关 · 三训练场留一",
        "",
        "比较在相同已观察前缀上的首步选择。soft 与 hard 为相同折内模型；原档为 4y6o7fn2 中使用三场合训权重的结果。百分比分母为至少有一条真实确认路线的前缀数。",
        "",
        "|组|机会范围|有机会的前缀|可行首步（soft / 折内 hard / 原档）|soft 整条路线成功|成功路线全零|整菜单全零|最佳成功路线效用名次中位数|",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in stage_summary:
        lines.append(
            "|"
            + "|".join(
                (
                    r["group"],
                    r["subset"],
                    str(r["n"]),
                    " / ".join(_pc(r[k]) for k in ("soft_first", "hard_first", "archived_first")),
                    _pc(r["soft_suffix"]),
                    _pc(r["soft_all_zero"]),
                    _pc(r["soft_menu_zero"]),
                    _fmt(r["rank_median"]),
                )
            )
            + "|"
        )
    lines.extend(
        [
            "",
            "## 第二关 · 07/01 冻结闭环",
            "",
            "每组同题同摆位比较，137 道参考题各有 24 个摆位。已知问题复测。正确回合在在库时要求交付包含真车，缺席时要求正式判 ABSENT。"
            "在库保留率以非空交付为分母，缺席误确认率以全部缺席回合为分母。错误、未决及缺席待核实按 300 m 封顶。",
            "",
        ]
    )
    special = []
    for task, new in (("A", rows_a), ("B", rows_b)):
        clean, stats, paired = _merged_task(out_root, task, new, sims, cases, mini, old14)
        table(folder / f"summary_task_{task.lower()}.tsv", stats)
        table(folder / f"episodes_task_{task.lower()}.tsv.gz", clean)
        table(folder / f"paired_task_{task.lower()}.tsv", paired)
        task_name = "A 两车短名单" if task == "A" else "B 唯一确认"
        lines.extend(["", f"### 任务 {task_name}"])
        _task_table(lines, [s for s in stats if s["group"] in ("all", "Mini35", "old14")])
        lines.extend(
            [
                "",
                "|全卷配对|题型|对照|新增 / 失去正确回合|首站后省米|实走省米|封顶省米|",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for p in paired:
            if p["group"] != "all" or p["baseline"] not in ("wm_2step", "wm_2step_near_first"):
                continue
            lines.append(
                f"|{p['method']}|{p['gallery']}|{p['baseline']}|{p['correct_gained']} / {p['correct_lost']}|{p['saved_post_m']:.2f}|{p['saved_meters']:.2f}|{p['saved_capped_m']:.2f}|"
            )
        special.extend(
            dict(task=task, **r)
            for r in clean
            if r["query"] == "probe_012/scene_01:B"
            and r["scene"] == "scene_01"
            and r["layout"] == 16
        )
        if task == "A":
            cf = _compare_departures(cf, clean)
    if not special:
        raise ValueError("missing scene_01 012B layout 16")
    table(folder / "case_012b_layout16.tsv", special)
    lines += [
        "",
        "### scene_01 · 012B · 摆位 16",
        "",
        "|任务|题型|策略|决定|结局|候选|实走 / 首站后米|",
        "|---|---|---|---|---|---|---|",
    ]
    for r in special:
        lines.append(
            f"|{r['task']}|{r['gallery']}|{r['method']}|{r['kind']}|{r['outcome']}|{r['candidates']}|{r['meters']:.2f} / {r['post_m']:.2f}|"
        )
    table(folder / "task_a_363_counterfactual.tsv", cf)
    n = len(cf)
    hits = sum(r["opportunity"] for r in cf)
    one = sum(r["local_correct_one"] > 0 for r in cf)
    oracle = sum(r["oracle_saved_m"] for r in cf)
    actual = sum(r["soft_post_saved_m"] for r in cf)
    same = sum(r["same_departure_prefix"] for r in cf)
    confirm = sum(r["soft_local_confirm"] for r in cf)
    matched = sum(r["soft_local_confirm_from_prefix_in_2"] for r in cf)
    lines += [
        "",
        "## 任务 A · 363 个已知离区前缀",
        "",
        f"近侧版首站改飞真车后首次离开该区的 {n} 个原回合中，离区前留在本区最多再看两眼，有 {hits}/{n}（{hits / n:.2%}）个可在真实任务 A 门控下唯一确认真车，其中 {one} 个一眼可确认，{hits - one} 个必须两眼。"
        "第一眼报短名单、缺席或错误身份就终止该路线。",
        "",
        f"对有机会的回合取最短真实确认路线；按事后可选择保留原走法计算，最多节省 {oracle:.2f} m。"
        f"折合每个离区回合 {oracle / n:.2f} m、摊回 3,288 个三车在库回合 {oracle / 3288:.2f} m，与原先首站后多走的 15.80 m 同分母。",
        "",
        f"新版软确认近侧版在同题同摆位的 {n} 个回合中，首站至终止始终留在真车区并正确唯一确认 {confirm} 次。"
        f"其中有 {same} 个新回合实际到达相同离区前缀，随后留在该区最多再看两眼并确认 {matched} 次。"
        f"对全部 {n} 回合计入改路、错误及未决后，首站后实走净省 {actual / n:.2f} m/回合，摊回全卷 {actual / 3288:.2f} m/回合。"
        f"这批回合全程实走净省 {mean(r['soft_actual_saved_m'] for r in cf):.2f} m/回合。",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")
