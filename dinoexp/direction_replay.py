"""Paired direction-source substitutions with the original OSNet slot implementation."""

from collections import defaultdict
import json
from statistics import mean

import numpy as np

from .direction_protocol import angles
from .osnet_slot_memory import CarMemory, READS, unit_rows
from .osnet_stream_eval import flips

STEPS = (7, 25, 33)
WRITERS = ("2d_fuse", "3d_fuse")
PAIRS = (
    ("legacy/true", "true/true"),
    ("true/true", "pred/true"),
    ("true/true", "true/pred"),
    ("true/true", "pred/pred"),
    ("pred/true", "pred/pred"),
    ("true/pred", "pred/pred"),
)


def replay_fold(plan, features, fold, predicted, writer, capacity, write, steps=STEPS):
    samples = plan["samples"]
    ids = fold["queries"]
    qfeatures = np.stack([features[k] for k in ids])
    labels = plan["labels"]
    reads = {"true": np.array([samples[k]["body_direction"] for k in ids])}
    if predicted is not None:
        reads["pred"] = np.array([predicted[k] for k in ids])
    banks = [CarMemory(writer, capacity, plan["config"]) for _ in labels]
    frames_written = 0
    for step, frame in enumerate(plan["natural"] + plan["tail"], 1):
        if frame != fold["held"]:
            frames_written += 1
            for car, key in plan["writes"][frame].items():
                s = samples[key]
                ray = predicted[key] if write == "pred" else s["body_direction"]
                bearing = s["azimuth"] if write == "legacy" else angles(ray)[0]
                banks[labels.index(car)].write(features[key], ray, bearing, s["quality"])
        if step not in steps:
            continue
        previous_max = None
        for read, rays in reads.items():
            columns = [bank.scores(qfeatures, rays) for bank in banks]
            # Indices are local to this write condition and candidate.
            nearest = np.column_stack(
                [np.argmax(rays @ unit_rows(b.slots["ray"]).T, axis=1) for b in banks]
            )
            best = np.column_stack(
                [np.argmax(qfeatures @ unit_rows(b.slots["feature"]).T, axis=1) for b in banks]
            )
            for reader in READS:
                scores = np.column_stack([c[reader] for c in columns])
                if reader == "max_cosine":
                    if previous_max is not None and not np.array_equal(previous_max, scores):
                        raise ValueError("direction-free max_cosine changed with query direction")
                    previous_max = scores
                slots = best if reader == "max_cosine" else nearest
                predictions = np.argmax(scores, axis=1)
                for i, k in enumerate(ids):
                    yield dict(
                        cohort=fold["cohort"],
                        held_frame=fold["held"],
                        step=step,
                        frames_written=frames_written,
                        memory=f"{writer}@{capacity}",
                        condition=f"{write}/{read}",
                        reader=reader,
                        query=k,
                        truth=samples[k]["identity"].rsplit(":", 1)[1],
                        prediction=labels[predictions[i]],
                        scores=scores[i].tolist(),
                        slot_indices=slots[i].tolist(),
                    )


def legacy_control(plan, features, folds, archive_questions):
    archived = {}
    with archive_questions.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            if row["memory"].split("@")[0] in WRITERS:
                key = (row["memory"], row["reader"], row["step"], row["query"])
                if key in archived:
                    raise ValueError("duplicate archive row")
                archived[key] = row
    n = len(archived)
    peak = 0.0
    endpoints = []
    for fold in folds:
        low = fold["cohort"] == "low70"
        for writer in WRITERS:
            for k in plan["config"]["budgets"]:
                rows = replay_fold(
                    plan, features, fold, None, writer, k, "legacy", range(1, 34) if low else STEPS
                )
                for row in rows:
                    if low:
                        old = archived.pop(
                            (row["memory"], row["reader"], row["step"], row["query"])
                        )
                        err = float(np.max(np.abs(np.asarray(row["scores"]) - old["scores"])))
                        if (
                            old["truth"] != row["truth"]
                            or old["prediction"] != row["prediction"]
                            or err > 1e-5
                        ):
                            raise ValueError(
                                f"legacy archive reproduction failed: {row['query']}, step {row['step']}"
                            )
                        peak = max(peak, err)
                    if row["step"] in STEPS:
                        endpoints.append(row)
    if archived or n != 4 * 2 * 33 * 70:
        raise ValueError("legacy archive question coverage differs")
    return endpoints, dict(rows=n, max_abs_score_delta=peak)


def unified_control(plan, features, folds):
    return [
        row
        for fold in folds
        for writer in WRITERS
        for k in plan["config"]["budgets"]
        for row in replay_fold(plan, features, fold, None, writer, k, "true")
    ]


def evaluate_head(plan, features, folds, directions, controls):
    # Use only the model output for each individual crop. Geometry/quality metadata
    # for evaluating clean cohorts and assigning known identities is held fixed.
    if directions.keys() != plan["samples"].keys():
        raise ValueError("missing or extra predicted direction for scene_07")
    predicted = np.array(list(directions.values()))
    if predicted.shape != (len(directions), 3) or not np.allclose(
        np.linalg.norm(predicted, axis=1), 1, atol=1e-5, rtol=0
    ):
        raise ValueError("expected finite unit predictions")
    rows = list(controls)
    for fold in folds:
        for writer in WRITERS:
            for k in plan["config"]["budgets"]:
                for write in ("true", "pred"):
                    rows.extend(
                        r
                        for r in replay_fold(plan, features, fold, directions, writer, k, write)
                        if r["condition"] != "true/true"
                    )
    return rows


def summaries(rows, labels):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["cohort"], r["memory"], r["reader"], r["step"], r["condition"])
        if r["query"] in groups[key]:
            raise ValueError(f"duplicate question in {key}")
        groups[key][r["query"]] = r
    metrics, paired = [], []
    for (cohort, memory, reader, step, condition), questions in sorted(groups.items()):
        group = dict(cohort=cohort, memory=memory, reader=reader, step=step)
        matrix = {c: dict.fromkeys(labels, 0) for c in labels}
        for r in questions.values():
            matrix[r["truth"]][r["prediction"]] += 1
        correct = {q for q, r in questions.items() if r["truth"] == r["prediction"]}
        previous_step = {25: 7, 33: 25}.get(step)
        change = None
        if previous_step is not None:
            earlier = groups[cohort, memory, reader, previous_step, condition]
            if earlier.keys() != questions.keys():
                raise ValueError("query cohort changed between phase endpoints")
            earlier_correct = {q for q, r in earlier.items() if r["truth"] == r["prediction"]}
            change = dict(
                from_step=previous_step, **flips(earlier_correct, correct, sorted(questions))
            )
        metrics.append(
            dict(
                **group,
                condition=condition,
                correct=len(correct),
                n=len(questions),
                confusion=matrix,
                vs_previous_checkpoint=change,
                macro_recall=mean(
                    row[c] / sum(row.values()) for c, row in matrix.items() if sum(row.values())
                ),
            )
        )
        for before, after in PAIRS:
            if condition != after:
                continue
            ref = groups[cohort, memory, reader, step, before]
            if ref.keys() != questions.keys() or any(
                ref[k]["truth"] != questions[k]["truth"] for k in ref
            ):
                raise ValueError("paired cohorts differ")
            correct_before = {q for q, r in ref.items() if r["truth"] == r["prediction"]}
            paired.append(
                dict(
                    **group,
                    before=before,
                    after=after,
                    **flips(correct_before, correct, sorted(questions)),
                )
            )
    return metrics, paired
