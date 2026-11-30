"""Paired per-question audits, right-censored stability and accuracy at equal travel budgets."""

import csv
import gzip
from pathlib import Path

import numpy as np

from .osnet_slot_memory import READS

STEPS = (1, 2, 3, 4, 5, 7, 10, 15, 25)


def outcomes(scores, truth):
    correct = scores.argmax(axis=-1) == truth[None, :, None, None]
    stable = np.logical_and.accumulate(correct[:, :, ::-1, :], axis=2)[:, :, ::-1, :]
    first = np.where(stable.any(axis=2), stable.argmax(axis=2) + 1, 0)
    return correct, stable, first


def at_budget(meters, correct, budget):
    # Count observations completed at or before budget, including the free start.
    index = (meters <= budget).sum(axis=-1) - 1
    return np.take_along_axis(correct, index[:, :, None], axis=2)[:, :, 0]


def macro(correct, truth):
    return np.mean([correct[:, truth == c].mean(axis=(0, 1)) for c in np.unique(truth)], axis=0)


def process(scene, outputs, folder):
    """Compare each seed to the matched-head fixed direct route on the same references."""
    from contextlib import ExitStack

    summary = []
    phases = []
    curves = []
    cases = []
    max_m = max(values[1].max() for values in outputs.values())
    budgets = np.arange(0, int(np.ceil(max_m / 5)) * 5 + 1, 5)
    with ExitStack() as stack:

        def writer(name, fields):
            f = stack.enter_context(gzip.open(folder / name, "wt", encoding="utf8", newline=""))
            w = csv.writer(f, delimiter="\t")
            w.writerow(fields.split())
            return w

        pairs = writer(
            "paired.tsv.gz",
            "head planner strategy trial cohort read step corrected broken stable_corrected stable_broken",
        )
        episodes = writer(
            "episodes.tsv.gz",
            "head planner strategy trial read query truth first_stable stable_m direct_first_stable direct_stable_m path total_m",
        )
        steps_detail = writer(
            "observations.tsv.gz",
            "head planner strategy trial query step viewpoint cumulative_m direct_m max_prediction nearest_prediction",
        )
        for (head, planner, strategy), (routes, meters, scores, trials) in outputs.items():
            direct = outputs[head, "fixed", "direct_low_orbit"]
            sequential = outputs[head, "fixed", "sequential"]
            _, _, seq_first = outcomes(sequential[2], scene.truth)
            correct, stable, first = outcomes(scores, scene.truth)
            dc, ds, df = outcomes(direct[2], scene.truth)
            order = scores.argmax(axis=-1)
            for t, trial in enumerate(trials):
                for j, q in enumerate(scene.queries):
                    for i, frame in enumerate(routes[t, j]):
                        steps_detail.writerow(
                            (
                                head,
                                planner,
                                strategy,
                                trial,
                                q,
                                i + 1,
                                scene.frames[frame],
                                round(meters[t, j, i], 4),
                                round(direct[1][0, j, i], 4),
                                *(scene.labels[idx] for idx in order[t, j, i]),
                            )
                        )
            for r, reader in enumerate(READS):
                fs = first[:, :, r]
                ds_first = df[:, :, r]

                def at_stable(paths, starts):
                    value = np.take_along_axis(
                        paths, np.maximum(starts - 1, 0)[:, :, None], axis=2
                    )[:, :, 0]
                    return np.where(starts > 0, value, np.nan)

                stable_m = at_stable(meters, fs)
                direct_m = at_stable(direct[1], ds_first)
                seq_m = at_stable(sequential[1], seq_first[:, :, r])
                for t, trial in enumerate(trials):
                    for j, q in enumerate(scene.queries):
                        episodes.writerow(
                            (
                                head,
                                planner,
                                strategy,
                                trial,
                                reader,
                                q,
                                scene.labels[scene.truth[j]],
                                fs[t, j],
                                round(stable_m[t, j], 4),
                                ds_first[0, j],
                                round(direct_m[0, j], 4),
                                " ".join(scene.frames[x] for x in routes[t, j]),
                                round(meters[t, j, -1], 4),
                            )
                        )
                for cohort, idx in (
                    ("all70", np.arange(len(scene.queries))),
                    (
                        "AC34",
                        np.where(
                            np.isin(scene.truth, [scene.labels.index("A"), scene.labels.index("C")])
                        )[0],
                    ),
                ):
                    meta = dict(
                        head=head, planner=planner, strategy=strategy, cohort=cohort, reader=reader
                    )
                    y = scene.truth[idx]
                    ids = np.array(scene.queries)[idx]
                    c = correct[..., r][:, idx, :]
                    st = stable[..., r][:, idx, :]
                    m = meters[:, idx]
                    base = dc[..., r][:, idx, :]
                    bst = ds[..., r][:, idx, :]
                    fc = fs[:, idx]
                    fm = stable_m[:, idx]
                    both = (fc > 0) & (ds_first[:, idx] > 0)
                    seq_steps = seq_first[..., r][:, idx]
                    seq_both = (fc > 0) & (seq_steps > 0)

                    def avg(values):
                        return float(np.mean(values)) if values.size else None

                    def med(values):
                        return float(np.median(values)) if values.size else None

                    summary.append(
                        dict(
                            **meta,
                            trials=len(trials),
                            queries=len(idx),
                            resolved_per_trial=float((fc > 0).sum(axis=1).mean()),
                            unresolved_per_trial=float((fc == 0).sum(axis=1).mean()),
                            stable_step_mean=avg(fc[fc > 0]),
                            stable_step_median=med(fc[fc > 0]),
                            stable_m_mean=avg(fm[fc > 0]),
                            stable_m_median=med(fm[fc > 0]),
                            paired_resolved_per_trial=float(both.sum(axis=1).mean()),
                            steps_saved_vs_direct=avg((ds_first[:, idx] - fc)[both]),
                            meters_saved_vs_direct=avg((direct_m[:, idx] - fm)[both]),
                            paired_resolved_vs_sequential=float(seq_both.sum(axis=1).mean()),
                            steps_saved_vs_sequential=avg((seq_steps - fc)[seq_both]),
                            meters_saved_vs_sequential=avg((seq_m[:, idx] - fm)[seq_both]),
                        )
                    )
                    recall = macro(c, y)
                    for i in range(c.shape[2]):
                        phases.append(
                            dict(
                                **meta,
                                step=i + 1,
                                correct=float(c[:, :, i].sum(axis=1).mean()),
                                stable=float(st[:, :, i].sum(axis=1).mean()),
                                macro_recall=float(recall[i]),
                                mean_m=float(m[:, :, i].mean()),
                                observations=i + 1,
                            )
                        )
                        if i + 1 in STEPS:
                            for t, trial in enumerate(trials):
                                masks = (
                                    c[t, :, i] & ~base[0, :, i],
                                    base[0, :, i] & ~c[t, :, i],
                                    st[t, :, i] & ~bst[0, :, i],
                                    bst[0, :, i] & ~st[t, :, i],
                                )
                                pairs.writerow(
                                    (
                                        head,
                                        planner,
                                        strategy,
                                        trial,
                                        cohort,
                                        reader,
                                        i + 1,
                                        *(" ".join(ids[x]) for x in masks),
                                    )
                                )
                    for b in budgets:
                        a = at_budget(m, c, b)
                        curves.append(
                            dict(
                                **meta,
                                meters=int(b),
                                accuracy=float(a.mean()),
                                macro_recall=float(macro(a, y)),
                            )
                        )
            # Biggest paired stability delay of predicted planning vs true planning (same scorer).
            if planner == "predicted" and strategy in ("active_top1", "active_weighted"):
                o_routes, o_meters, o_scores, _ = outputs[head, "truth", strategy]
                _, _, oracle = outcomes(o_scores, scene.truth)
                for r, reader in enumerate(READS):
                    delta = np.where(first[0, :, r] > 0, first[0, :, r], 26) - np.where(
                        oracle[0, :, r] > 0, oracle[0, :, r], 26
                    )
                    j = int(np.argmax(delta))
                    if delta[j] > 0:
                        path = routes[0, j]
                        opath = o_routes[0, j]
                        diff = np.flatnonzero(path != opath)
                        i = int(diff[0])
                        cases.append(
                            dict(
                                head=head,
                                strategy=strategy,
                                reader=reader,
                                query=scene.queries[j],
                                predicted_first_stable=int(first[0, j, r]),
                                truth_plan_first_stable=int(oracle[0, j, r]),
                                first_different_step=i + 1,
                                predicted_view=scene.frames[path[i]],
                                truth_plan_view=scene.frames[opath[i]],
                                predicted_m=float(meters[0, j, i]),
                                truth_plan_m=float(o_meters[0, j, i]),
                            )
                        )
    return summary, phases, curves, cases


def save_table(path, rows):
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
