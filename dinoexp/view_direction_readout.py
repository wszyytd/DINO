"""Paired horizontal and body-frame spherical galleries for the scene_07 benchmark."""

import math
from statistics import mean

import numpy as np

from .memory_retention import angular_gap
from .multicar_descent_orbit import rotation
from .readout_benchmark import nearest_gallery, orbit_inventory, seal_group
from .region_ab_data import read_json, sha

METHODS = ("osnet_foreground", "dino_grid")
RULES = ("horizontal", "spherical")
REFERENCE_FILES = {
    "run.json": "024e07f134e7108ec6db3d1537b7547bf204cb80ece7b2cc6ff3bd6455b87694",
    "plan.json": "a597bf6f6c1a0539e2fc070aeadb5175520a0f3b251c21369df1bb28725a264f",
    "scene07_questions.json": "ee6aee21562a00970003058342b9245a21533f98659aa005d751ab597c6275e3",
}


def body_direction(camera, center, pose):
    # Row-vector inverse rotation, as in the original CARLA box projection.
    ray = (np.asarray(camera[:3]) - center) @ rotation(pose)
    length = np.linalg.norm(ray)
    if not np.isfinite(length) or length == 0:
        raise ValueError("invalid camera-to-vehicle geometry")
    return (ray / length).tolist()


def sphere_gap(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def paired_galleries(query, samples, banks, directions):
    photo = samples[query]
    horizontal = nearest_gallery(photo, samples, banks.values())
    spherical = []
    for keys in banks.values():
        key = min(keys, key=lambda k: sphere_gap(directions[query], directions[k]))
        spherical.append(
            dict(sample=key, gap=angular_gap(photo["azimuth"], samples[key]["azimuth"]))
        )
    for pick in horizontal + spherical:
        pick["sphere_gap_deg"] = sphere_gap(directions[query], directions[pick["sample"]])
    return dict(horizontal=horizontal, spherical=spherical)


def load_plan(root, reference):
    for name, expected in REFERENCE_FILES.items():
        if sha(reference / name) != expected:
            raise ValueError(f"expected the completed gx94oenp reference: {name}")
    run = read_json(reference / "run.json")
    if sha(root / "dataset_manifest.json") != run["dataset_sha256"]["scene07"]:
        raise ValueError("dataset differs from the reference benchmark")
    archive = read_json(reference / "plan.json")["groups"]["scene07"]
    baseline = read_json(reference / "scene07_questions.json")
    case, samples, probes, banks, poses = orbit_inventory(root)
    directions = {key: body_direction(*pose) for key, pose in poses.items()}
    labels = archive["labels"]
    if list(banks) != labels or {c: len(b) for c, b in banks.items()} != archive["clean_writes"]:
        raise ValueError("clean write banks changed")
    expected = dict(A=18, B=18, C=16, D=18)
    paired, selected = [], {}
    questions = {rule: [] for rule in RULES}
    for (query, car), old, scores in zip(probes, archive["questions"], baseline, strict=True):
        galleries = paired_galleries(query, samples, banks, directions)
        identity = dict(query=query, scene=case["scene_id"], truth=car)
        old_gallery = [dict(sample=p["sample"], gap=p["gap"]) for p in galleries["horizontal"]]
        if dict(identity, gallery=old_gallery) != old or any(
            scores[k] != v for k, v in old.items()
        ):
            raise ValueError(f"query or horizontal gallery changed for {query}")
        paired.append(dict(identity, **galleries))
        for rule in RULES:
            questions[rule].append(dict(identity, gallery=galleries[rule]))
    for rule in RULES:
        group = seal_group(questions[rule], samples, expected)
        if rule == "horizontal" and group["samples"] != archive["samples"]:
            raise ValueError("reference image, mask, or crop metadata changed")
        selected.update(group["samples"])
    plan = dict(
        protocol="scene07_body_direction_v1",
        labels=labels,
        questions=paired,
        samples={k: dict(v, body_direction=directions[k]) for k, v in sorted(selected.items())},
        clean_writes=archive["clean_writes"],
        reference=str(reference),
        reference_sha256=REFERENCE_FILES,
        dataset_sha256=run["dataset_sha256"]["scene07"],
    )
    return plan, baseline, run


def scoring_group(plan):
    # Adjacent rows share the query. The encoder visits the union of all photos once.
    return dict(
        samples=plan["samples"],
        questions=[
            dict(query=q["query"], scene=q["scene"], truth=q["truth"], gallery=q[rule])
            for q in plan["questions"]
            for rule in RULES
        ],
    )


def paired_results(plan, scores, baseline):
    labels = plan["labels"]
    rows = []
    matrices = {
        m: {rule: {c: dict.fromkeys(labels, 0) for c in labels} for rule in RULES} for m in METHODS
    }
    scores = iter(scores)
    for q, archived in zip(plan["questions"], baseline, strict=True):
        if (archived["query"], archived["truth"]) != (q["query"], q["truth"]):
            raise ValueError("reference score rows differ from plan")
        results = {}
        for rule in RULES:
            r = next(scores)
            if any(q[k] != r[k] for k in ("query", "truth", "scene")) or q[rule] != r["gallery"]:
                raise ValueError("scored gallery differs from plan")
            results[rule] = dict(gallery=q[rule], scores={}, predictions={})
            for m in METHODS:
                values = r["scores"][m]
                if len(values) != len(labels) or not all(map(math.isfinite, values)):
                    raise ValueError(f"invalid {m} score for {q['query']}")
                pred = labels[int(np.argmax(values))]
                if rule == "horizontal" and (
                    pred != archived["predictions"]["closed"][m]
                    or not np.allclose(values, archived["scores"][m], rtol=0, atol=1e-4)
                ):
                    raise ValueError(f"horizontal {m} scores differ from gx94oenp for {q['query']}")
                results[rule]["scores"][m] = values
                results[rule]["predictions"][m] = pred
                matrices[m][rule][q["truth"]][pred] += 1
        rows.append(dict(query=q["query"], truth=q["truth"], **results))
    if next(scores, None) is not None:
        raise ValueError("extra score rows")
    summary = {}
    for m in METHODS:
        metrics = {}
        for rule, mat in matrices[m].items():
            counts = {c: mat[c][c] for c in labels}
            metrics[rule] = dict(
                correct=sum(counts.values()),
                by_car=counts,
                confusion=mat,
                macro_recall=mean(counts[c] / sum(mat[c].values()) for c in labels),
            )
        flips = dict(corrected=[], broken=[], still_wrong=[], kept_correct=[])
        for r in rows:
            before, after = (r[rule]["predictions"][m] == r["truth"] for rule in RULES)
            if before:
                kind = "kept_correct" if after else "broken"
            else:
                kind = "corrected" if after else "still_wrong"
            flips[kind].append(r["query"])
        summary[m] = dict(**metrics, **flips)
    return rows, summary


def direction_report(summary):
    lines = [
        "# scene_07 水平方位与三维观察方向选图",
        "",
        "每题从同一批 clean 写入中为 A 警车、B Lincoln、C 普通 Charger、D Mini 各选一张。",
        "",
        "| 打分方式 | 原型选择 | A /18 | B /18 | C /16 | D /18 | 总答对 /70 | 平衡准确率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, data in summary.items():
        for rule in RULES:
            v = data[rule]
            cars = " | ".join(str(v["by_car"][k]) for k in "ABCD")
            lines.append(f"| {m} | {rule} | {cars} | {v['correct']} | {v['macro_recall']:.2%} |")
    for m, data in summary.items():
        lines.extend(["", f"## {m}", ""])
        for label, group, total in [
            ("原错改对", "corrected", len(data["corrected"]) + len(data["still_wrong"])),
            ("原对改错", "broken", data["horizontal"]["correct"]),
        ]:
            ids = "、".join(data[group]) or "无"
            lines.append(f"- {label} {len(data[group])}/{total}。{ids}")
        for rule in RULES:
            lines.extend(
                [
                    "",
                    f"### {rule}",
                    "",
                    "| 真车 / 预测 | A | B | C | D |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for k, row in data[rule]["confusion"].items():
                lines.append(f"| {k} | " + " | ".join(str(row[c]) for c in "ABCD") + " |")
    return "\n".join(lines) + "\n"
