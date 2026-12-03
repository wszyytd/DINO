"""Report query-level headroom and pair every route with its present/absent replay."""

import csv
import gzip
from itertools import product

import numpy as np

from .active_view_replay import fixed_route
from .online_stopping_replay import CORE, ROTATIONS
from .online_stopping_report import ERRORS, outcomes
from .online_stopping_rules import ABSENT, ABSTAIN
from .two_step_forks import BUDGET_M, MATCH_M


PAIR_FIELDS = [
    "scene",
    "query",
    "truth",
    "first",
    "second",
    "first_m",
    "planned_m",
    "active25_absent",
    "rescued_mini",
] + [
    f"{gallery}_{field}"
    for gallery in ("absent", "present")
    for field in ("outcome", "answer", "step", "frame", "meters")
]


def load_formal_episodes(path):
    records = {}
    with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["rule"] != "C" or float(row["cap"]) != 0.02:
                continue
            key = (row["scene"], row["strategy"], int(row["trial"]), row["query"], row["gallery"])
            if key in records:
                raise ValueError(f"duplicate formal episode: {key}")
            records[key] = row
    return records


def budget_outcome(record):
    if int(record["step"]) <= 3 and float(record["meters"]) <= BUDGET_M:
        return record["outcome"]
    return "insufficient"


def episode_keys(scene):
    return [(q, g) for g in ("present", "absent") for q in scene.queries]


def answer_name(labels, pred):
    if pred == ABSTAIN:
        return "INSUFFICIENT"
    return "ABSENT" if pred == ABSENT else labels[pred]


def check_rotations(scene, replay, codes, records):
    """Every published orbit offset fits the formal v1 budget. Check both galleries."""
    frames = scene.frames
    by_route = {
        (replay.nodes[node.parent].frame, node.frame): i
        for i, node in enumerate(replay.nodes)
        if node.step == 3
    }
    for trial in range(18):
        route = fixed_route(ROTATIONS, len(frames), trial)
        leaf = by_route[tuple(route[1:3])]
        for ep, (query, gallery) in enumerate(episode_keys(scene)):
            row = records[replay.scene, ROTATIONS, trial, query, gallery]
            actual = replay.nodes[replay.end_nodes[leaf, ep]]
            ok = codes[leaf, ep] == budget_outcome(row)
            if codes[leaf, ep] == "insufficient":
                ok &= actual.step == 3 and actual == replay.nodes[leaf]
            else:
                ok &= (
                    int(row["step"]) == actual.step
                    and row["frame"] == frames[actual.frame]
                    and row["answer"] == answer_name(scene.labels, replay.predictions[leaf, ep])
                    and abs(float(row["meters"]) - actual.meters) < 1e-6
                )
            if not ok:
                raise ValueError(
                    f"formal replay mismatch: {replay.scene} {trial} {query} {gallery}"
                )


def paired_routes(scene, replay, codes, records):
    n = len(scene.queries)
    for leaf in replay.leaves:
        second = replay.nodes[leaf]
        first = replay.nodes[second.parent]
        for i, query in enumerate(scene.queries):
            active = records[replay.scene, "active_weighted", 0, query, "absent"]["outcome"]
            rescue = (
                replay.scene == "scene_01"
                and replay.twin[i]
                and active == "insufficient"
                and codes[leaf, n + i] == "true_absent"
            )
            row = dict(
                scene=replay.scene,
                query=query,
                truth=scene.labels[replay.truth[i]],
                first=scene.frames[first.frame],
                second=scene.frames[second.frame],
                first_m=first.meters,
                planned_m=second.meters,
                active25_absent=active,
                rescued_mini=int(rescue),
            )
            for ep, gallery in [(n + i, "absent"), (i, "present")]:
                end = replay.nodes[replay.end_nodes[leaf, ep]]
                row.update(
                    {
                        f"{gallery}_outcome": codes[leaf, ep],
                        f"{gallery}_answer": answer_name(
                            scene.labels, replay.predictions[leaf, ep]
                        ),
                        f"{gallery}_step": end.step,
                        f"{gallery}_frame": scene.frames[end.frame],
                        f"{gallery}_meters": end.meters,
                    }
                )
            yield row


def summarize(scene, replay, codes, records):
    """Count each query once within each gallery and cohort, regardless of suffix count."""
    leaves = replay.leaves
    nodes = replay.nodes
    parents = np.array([nodes[i].parent for i in leaves])
    first_m = np.array([nodes[i].meters for i in parents])
    total_m = np.array([nodes[i].meters for i in leaves])
    comparable = (
        (parents[:, None] != parents)
        & (np.abs(first_m[:, None] - first_m) <= MATCH_M)
        & (np.abs(total_m[:, None] - total_m) <= MATCH_M)
    )
    left, right = np.where(np.triu(comparable, k=1))
    # All errors are one category for outcome-change counts. Full error subtypes
    # and the accepted identity remain in the paired route table.
    correct = np.isin(codes, ["true_commit", "true_absent"])
    wrong = np.isin(codes, ERRORS)
    kind = correct.astype(np.int8) - wrong.astype(np.int8)
    final = kind[leaves]
    live = codes[0] == "insufficient"
    h1 = correct[np.unique(parents)].any(axis=0)
    h2 = correct[leaves].any(axis=0)
    metrics = dict(
        correct_h1=h1,
        correct_h2=h2,
        new_correct_h2=h2 & ~h1,
        any_wrong=wrong[leaves].any(axis=0),
        all_insufficient=(final == 0).all(axis=0),
        different_outcomes=(final.max(axis=0) != final.min(axis=0)),
        matched_different=(final[left] != final[right]).any(axis=0),
        matched_split_second=(
            (final[left] != final[right]) & (kind[parents[left]] == 0) & (kind[parents[right]] == 0)
        ).any(axis=0),
    )
    for strategy in CORE:
        baseline = np.array(
            [
                budget_outcome(records[replay.scene, strategy, 0, q, g])
                for q, g in episode_keys(scene)
            ]
        )
        baseline_correct = np.isin(baseline, ["true_commit", "true_absent"])
        metrics[f"{strategy}_correct"] = baseline_correct
        metrics[f"{strategy}_wrong"] = np.isin(baseline, ERRORS)
        metrics[f"gain_over_{strategy}"] = h2 & ~baseline_correct
        metrics[f"error_to_undecided_{strategy}"] = np.isin(baseline, ERRORS) & (final == 0).any(
            axis=0
        )
    rows = []
    for cohort, absent in product(("all", "twin"), (False, True)):
        mask = replay.absent == absent
        if cohort == "twin":
            mask &= replay.twin
        forks = mask & live
        rows.append(
            dict(
                scene=replay.scene,
                cohort=cohort,
                gallery="absent" if absent else "present",
                n_queries=int(mask.sum()),
                root_correct=int(correct[0, mask].sum()),
                root_wrong=int(wrong[0, mask].sum()),
                n_live=int(forks.sum()),
                n_routes=len(leaves),
                n_matched_pairs=len(left),
                **{k: int(v[forks].sum()) for k, v in metrics.items()},
            )
        )
    return rows


def write_scene(folder, scene, replay, records, pairs, rescues):
    codes = np.stack([outcomes(replay, pred) for pred in replay.predictions])
    check_rotations(scene, replay, codes, records)
    nodes = replay.nodes
    np.savez_compressed(
        folder / "raw" / f"{replay.scene}.npz",
        frames=scene.frames,
        labels=scene.labels,
        queries=np.tile(scene.queries, 2),
        truth=replay.truth,
        absent=replay.absent,
        parent=[n.parent for n in nodes],
        frame=[n.frame for n in nodes],
        step=[n.step for n in nodes],
        meters=[n.meters for n in nodes],
        scores=replay.scores,
        gap_degrees=replay.gaps,
        predictions=replay.predictions,
        end_nodes=replay.end_nodes,
    )
    saved, paired_errors, paired_correct, paired_unresolved = set(), set(), set(), set()
    rescue_count = 0
    for row in paired_routes(scene, replay, codes, records):
        pairs.writerow(row)
        if row["rescued_mini"]:
            rescues.writerow(row)
            rescue_count += 1
            saved.add(row["query"])
            if row["present_outcome"] in ERRORS:
                paired_errors.add(row["query"])
            elif row["present_outcome"] == "true_commit":
                paired_correct.add(row["query"])
            else:
                paired_unresolved.add(row["query"])
    mini = dict(
        routes=rescue_count,
        queries=len(saved),
        any_paired_error=len(paired_errors),
        any_paired_correct=len(paired_correct),
        any_paired_insufficient=len(paired_unresolved),
        only_paired_errors=len(saved - paired_correct - paired_unresolved),
    )
    return summarize(scene, replay, codes, records), mini
