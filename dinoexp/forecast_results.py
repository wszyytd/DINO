"""Paired episode accounting and held-out-route diagnostics. Oracle inputs stay on this side."""

from collections import Counter
from types import SimpleNamespace

import numpy as np

from .forecast_models import BINS
from .forecast_policy import ALL
from .forecast_views import GALLERIES
from .online_stopping_replay import TWINS
from .online_stopping_report import ERRORS, outcomes
from .online_stopping_rules import ABSENT, ABSTAIN
from .two_step_fork_report import answer_name


def hard_queries(path):
    with np.load(path, allow_pickle=False) as z:
        pred, step, truth = z["predictions"], z["step"], z["truth"]
        h1 = (pred[step == 2] == truth).any(0)
        h2 = (pred[step == 3] == truth).any(0)
        return set(z["queries"][(~z["absent"]) & ~h1 & h2 & (pred[0] == ABSTAIN)])


def selected(actual, menu, choice):
    col = np.arange(len(choice.route))
    pred = actual.final[choice.route, col]
    step = actual.step[choice.route, col]
    meters = np.choose(
        step - 1, [np.zeros(len(col)), menu.first_m[choice.route], menu.total_m[choice.route]]
    )
    return pred, step, meters


def winrate(scores, good, matched=None):
    if matched is None:
        diff = scores[good, None] - scores[None, ~good]
    else:
        a, b = matched
        informative = good[a] != good[b]
        a, b = a[informative], b[informative]
        diff = np.where(good[a], scores[a] - scores[b], scores[b] - scores[a])
    ties = np.isclose(diff, 0.0, rtol=0.0, atol=1e-12)
    wins = int(((diff > 0) & ~ties).sum())
    return (float((wins + ties.sum() / 2) / diff.size) if diff.size else None, int(diff.size))


def forecast_errors(name, mode, pred, actual, menu, ep):
    """Evaluate root predictions only where that gallery reaches the observation."""
    starts = np.unique(menu.first)
    live = np.stack(
        [actual.root == ABSTAIN for _ in starts] + [actual.first[a] == ABSTAIN for a in menu.first]
    )
    score, angle = np.moveaxis(actual.readings, 1, 0)
    h = np.r_[np.ones(len(starts), int), np.full(len(menu.paths), 2)]
    rows = []
    for gallery in GALLERIES:
        group = np.flatnonzero(ep.name == gallery)
        q = ep.query[group]
        for depth in (1, 2):
            mask = live[:, group, None] & (h[:, None, None] == depth) & ep.keep[group]
            idx, local, car = np.where(mask)
            qi = q[local]
            truth = score[idx, qi, car]
            for method in ("appearance", "evidence", "unchanged"):
                f = pred[method]
                mean = f.mean[idx, qi, car]
                gap = f.gap[idx, qi, car]
                row = dict(
                    scene=name,
                    direction=mode,
                    gallery=gallery,
                    horizon=depth,
                    method=method,
                    n_candidate_reads=len(idx),
                    score_mae=None,
                    gap_mae_degrees=None,
                    mean_sigma=None,
                    interval80_coverage=None,
                    crps=None,
                )
                if len(idx):
                    row.update(
                        score_mae=float(np.abs(mean - truth).mean()),
                        gap_mae_degrees=float(np.abs(gap - angle[idx, qi, car]).mean()),
                    )
                    if method == "evidence":
                        probability = f.probabilities[idx, qi, car]
                        cdf = probability.cumsum(-1)
                        lo, hi = (BINS[(cdf >= v).argmax(-1)] for v in (0.1, 0.9))
                        absolute = (probability * np.abs(BINS - truth[:, None])).sum(-1)
                        half_pair_distance = (cdf[:, :-1] * (1.0 - cdf[:, :-1])) @ np.diff(BINS)
                        row.update(
                            mean_sigma=float(f.std[idx, qi, car].mean()),
                            interval80_coverage=float(((lo <= truth) & (truth <= hi)).mean()),
                            crps=float((absolute - half_pair_distance).mean()),
                        )
                rows.append(row)
    return rows


def scene_results(name, mode, scene, menu, ep, actual, choices, hard, active25):
    episodes, summary, challenge, mini = [], [], [], []
    n = len(scene.queries)
    truth = scene.truth[ep.query]
    twin = np.isin(truth, [scene.labels.index(k) for k in TWINS[name]])
    cohort = SimpleNamespace(scene=name, truth=truth, absent=ep.name == "absent3", twin=twin)
    matched = np.where(
        np.triu(
            (menu.first[:, None] != menu.first)
            & (np.abs(menu.first_m[:, None] - menu.first_m) <= 1)
            & (np.abs(menu.total_m[:, None] - menu.total_m) <= 1),
            1,
        )
    )
    selections = {key: selected(actual, menu, c) for key, c in choices.items()}
    for (method, policy), choice in choices.items():
        attr = dict(scene=name, direction=mode, method=method, policy=policy)
        pred, step, meters = selections[method, policy]
        codes = outcomes(cohort, pred)
        ok = pred == ep.goal
        first_pred = np.where(step <= 2, pred, ABSTAIN)
        first_codes = outcomes(cohort, first_pred)
        first_meters = np.where(step == 1, 0.0, menu.first_m[choice.route])
        is_joint = policy in ("open", "replan")
        for j, qidx in enumerate(ep.query):
            q = scene.queries[qidx]
            r = choice.route[j]
            intended = choice.intended[j]
            row = dict(
                **attr,
                query=q,
                gallery=ep.name[j],
                truth=scene.labels[truth[j]],
                candidates="".join(c for c, k in zip(scene.labels, ep.keep[j], strict=True) if k),
                twin=int(twin[j]),
                answer=answer_name(scene.labels, pred[j]),
                outcome=codes[j],
                step=int(step[j]),
                meters=float(meters[j]),
                first=scene.frames[menu.first[r]] if step[j] > 1 else "",
                second=scene.frames[menu.second[r]] if step[j] > 2 else "",
                planned_second=scene.frames[menu.second[intended]]
                if is_joint and step[j] > 1
                else "",
            )
            episodes.append(row)
            if j < n and q in hard:
                good = actual.final[:, j] == truth[j]
                auc, pairs = winrate(choice.rank[:, j], good)
                mauc, mpairs = winrate(choice.rank[:, j], good, matched)
                firsts, first_index = np.unique(menu.first, return_inverse=True)
                good_first = np.array([good[menu.first == a].any() for a in firsts])
                first_value = np.array([choice.rank[menu.first == a, j].max() for a in firsts])
                fauc, _ = winrate(first_value, good_first)
                viable = good_first[first_index]
                live_first = np.array([actual.first[a][j] == ABSTAIN for a in firsts])[first_index]
                lft, rgt = matched
                decisive = (
                    live_first[lft]
                    & live_first[rgt]
                    & ((good[lft] & ~viable[rgt]) | (good[rgt] & ~viable[lft]))
                )
                dauc, dpairs = winrate(choice.rank[:, j], good, (lft[decisive], rgt[decisive]))
                challenge.append(
                    dict(
                        **attr,
                        query=q,
                        winning_routes=int(good.sum()),
                        rank_win=auc,
                        rank_pairs=pairs,
                        matched_win=mauc,
                        matched_pairs=mpairs,
                        first_rank_win=fauc,
                        decisive_matched_win=dauc,
                        decisive_matched_pairs=dpairs,
                        chosen_viable_first=int(good[menu.first == menu.first[r]].any())
                        if step[j] > 1
                        else None,
                        chosen_route_correct=int(ok[j]),
                        first=row["first"],
                        second=row["second"],
                    )
                )
            if (
                name == "scene_01"
                and ep.name[j] == "absent3"
                and twin[j]
                and pred[j] == ABSENT
                and q in active25
            ):
                # Compare identical actual visited prefixes; a myopic early stop has no selected suffix.
                paid = int(step[j])
                prefix_pred = (
                    actual.root
                    if paid == 1
                    else actual.first[menu.first[r]]
                    if paid == 2
                    else actual.final[r]
                )
                prefix_step = np.minimum(actual.step[r], paid)
                prefix_m = np.choose(prefix_step - 1, [0.0, menu.first_m[r], menu.total_m[r]])
                prefix_codes = outcomes(cohort, prefix_pred)
                shared = dict(
                    **attr,
                    query=q,
                    first=row["first"],
                    second=row["second"],
                    absent_outcome=codes[j],
                    absent_step=paid,
                    absent_m=float(meters[j]),
                    committed_second=(
                        scene.frames[menu.second[r]]
                        if policy == "open" and paid > 1
                        else row["second"]
                    ),
                )
                for g, i in (("present4", qidx), ("present3", 2 * n + qidx)):
                    shared.update(
                        {
                            f"{g}_same_prefix": prefix_codes[i],
                            f"{g}_same_prefix_answer": answer_name(scene.labels, prefix_pred[i]),
                            f"{g}_same_prefix_step": int(prefix_step[i]),
                            f"{g}_same_prefix_m": float(prefix_m[i]),
                            f"{g}_own_policy": codes[i],
                            f"{g}_own_m": float(meters[i]),
                        }
                    )
                    # For a committed open-loop plan the other gallery may use the second photo.
                    if policy == "open" and paid > 1:
                        shared[f"{g}_committed_plan"] = outcomes(cohort, actual.final[r])[i]
                    else:
                        shared[f"{g}_committed_plan"] = prefix_codes[i] if paid == 3 else ""
                mini.append(shared)
        geo = selections["geometry", "open"][0] == ep.goal
        geo_closed = selections["geometry", "replan"][0] == ep.goal
        repeat = selections.get((method, "repeat"))
        for gallery in GALLERIES:
            for subset in ("all", "twin"):
                mask = (ep.name == gallery) & (twin if subset == "twin" else True)
                count = Counter(codes[mask])
                first_count = Counter(first_codes[mask])
                total = int(mask.sum())
                base = dict(
                    **attr,
                    gallery=gallery,
                    subset=subset,
                    n=total,
                    correct=int(ok[mask].sum()),
                    wrong=sum(count[k] for k in ERRORS),
                    undecided=count["insufficient"],
                    **{k: count[k] for k in ERRORS},
                    meters_sum=float(meters[mask].sum()),
                    meters_mean=float(meters[mask].mean()) if total else None,
                    steps_mean=float(step[mask].mean()) if total else None,
                    first_correct=int((first_pred[mask] == ep.goal[mask]).sum()),
                    first_wrong=sum(first_count[k] for k in ERRORS),
                    first_undecided=first_count["insufficient"],
                    first_meters_mean=float(first_meters[mask].mean()) if total else None,
                )
                for label, ref in (
                    ("geometry2_open", geo),
                    ("geometry2_replan", geo_closed),
                    ("repeat", None if repeat is None else repeat[0] == ep.goal),
                ):
                    base[f"net_vs_{label}"] = (
                        None if ref is None else int(ok[mask].sum() - ref[mask].sum())
                    )
                summary.append(base)
    return episodes, summary, challenge, mini


def report(path, summary, challenge, mini):
    lines = [
        "# 两步路线预测与真实回放",
        "",
        "下表是 uniform 方向、全卷、两次后续观察且计划总长 ≤28 米的成绩。每格为正确／误判／未决，括号内是全部回合实际平均米数。",
        "",
        "|场景|方法|选路|四车在库|三车缺席|三车在库|",
        "|---|---|---|---|---|---|",
    ]
    for name in ("scene_07", "scene_01"):
        for method, policy in ALL:
            rows = {
                r["gallery"]: r
                for r in summary
                if (r["scene"], r["direction"], r["method"], r["policy"], r["subset"])
                == (name, "pred/pred", method, policy, "all")
            }
            cells = [
                f"{r['correct']}/{r['wrong']}/{r['undecided']}（{r['meters_mean']:.1f} m）"
                for r in (rows[k] for k in GALLERIES)
            ]
            lines.append("|" + "|".join([name, method, policy, *cells]) + "|")
    lines += [
        "",
        "## 两步预测的净增题数",
        "",
        "每格依次为相对同一执行方式的纯几何两步、相对本预测器重复单步的正确数之差。分母为各场各库的全卷。",
        "",
        "|场景|预测器|执行|四车在库|三车缺席|三车在库|",
        "|---|---|---|---:|---:|---:|",
    ]
    for name in ("scene_07", "scene_01"):
        for method in ("appearance", "evidence"):
            for policy in ("open", "replan"):
                rs = {
                    r["gallery"]: r
                    for r in summary
                    if (r["scene"], r["direction"], r["method"], r["policy"], r["subset"])
                    == (name, "pred/pred", method, policy, "all")
                }
                cells = [
                    f"{rs[g]['net_vs_geometry2_' + policy]:+d} / {rs[g]['net_vs_repeat']:+d}"
                    for g in GALLERIES
                ]
                lines.append("|" + "|".join([name, method, policy, *cells]) + "|")
    lines += [
        "",
        "## 二十道在库题",
        "",
        "先按题计算所有成功路线与失败路线之间的排序胜率，再对题等权平均。并列计半胜。最后两列分别统计选择可成功首机位的题数和实际认对题数。",
        "",
        "|方法|选路|有效题|平均排序胜率|选中可行首机位|实际认对|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for method, policy in ALL:
        rs = [
            r
            for r in challenge
            if (r["direction"], r["method"], r["policy"]) == ("pred/pred", method, policy)
        ]
        valid = [r["rank_win"] for r in rs if r["rank_win"] is not None]
        mean = f"{np.mean(valid):.3f}" if valid else "—"
        lines.append(
            f"|{method}|{policy}|{len(valid)}|{mean}|{sum((r['chosen_viable_first'] or 0) for r in rs)}/{len(rs)}|{sum(r['chosen_route_correct'] for r in rs)}/{len(rs)}|"
        )
    lines += [
        "",
        "[逐题排序与命中](hard20.tsv) · [全卷、双胞胎、错误分项与净增](summary.tsv) · [全部首次停机](episodes.tsv.gz) · [Mini 救回与在库配对](mini_pairs.tsv) · [各时域的分数、角度与分布误差](forecast_errors.tsv) · [训练场路线评分校准](calibration.json)",
        "",
        "open 在高空锁定整条路线。replan 使用相同的联合评分选第一步，真实更新后重选后继。repeat 两次都只评下一眼。native 保留原基线规则，在同一菜单中选择可行后继。"
        "确定性运行的逐题实际命中为 0 或 1。true/true 诊断、三车在库删车记录和真实行程均见明细。",
        "",
        f"Mini 配对表共有 {len(mini)} 条方法／执行方式／方向模式／参考题记录。分母按独立参考题计算。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf8")
