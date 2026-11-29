"""Terminal-step identity comparisons using the galleries actually scored in the pose replay."""

from collections import defaultdict
from itertools import product
from math import isclose, isfinite
from statistics import median

from .memory_retention import angular_gap
from .region_ab_data import read_json

CHECKPOINTS = {"experiment7": "7", "epoch100": "100"}
CONDITIONS = {"pred": ("all", "full_pred"), "true": ("all", "full_true"),
              "clean": ("skip_boundary", "full_true")}
NATIVE = ("7/7", "100/100")


def describe(logits):
    if len(logits) != 3 or not all(map(isfinite, logits)):
        raise ValueError("expected three finite identity logits")
    return {"A": logits[0], "B": logits[1], "null": logits[2], "A-B": logits[0]-logits[1],
            "prediction": ("A", "B", "null")[max(range(3), key=logits.__getitem__)]}


def collect(route, folder, near):
    samples = route["samples"]
    routing = read_json(folder / "routing.json")
    step = routing["steps"][-1]
    queries = routing["queries"]
    if (step["step"], step["frame"]) != (route["steps"][-1]["step"], route["steps"][-1]["frame"]):
        raise ValueError("routing and plan endpoints differ")
    rows = []
    for i, q in enumerate(queries):
        if samples[q]["boundary"]:
            raise ValueError(f"unexpected boundary query {q}")
        car = route["identities"].index(samples[q]["identity"])
        row = dict(scene=route["scene"], query=q, car="AB"[car], conditions={})
        for name, (policy, mode) in CONDITIONS.items():
            picks = step["policies"][policy]["picks"][mode][i]
            gallery = []
            for uid, pick in zip(route["identities"], picks, strict=True):
                key = pick["sample"]
                sample = samples[key]
                gap = angular_gap(samples[q]["azimuth"], sample["azimuth"])
                if (not isclose(gap, pick["angle_gap"]) or sample["identity"] != uid
                        or (policy == "skip_boundary" and sample["boundary"])):
                    raise ValueError(f"{q}: gallery/geometry mismatch")
                gallery.append(dict(sample=key, gap=gap, boundary=sample["boundary"]))
            row["conditions"][name] = dict(gallery=gallery, near=all(p["gap"] <= near for p in gallery), scores={})
        cond = row["conditions"]
        row["clean17"] = cond["clean"]["near"]
        row["new12"] = cond["true"]["near"] and not cond["pred"]["near"]
        rows.append(row)
    for path, label in CHECKPOINTS.items():
        final = [r for r in read_json(folder / f"{path}.json") if r["step"] == step["step"]]
        by_query = {r["query"]: r for r in final}
        if len(final) != len(queries) or set(by_query) != set(queries):
            raise ValueError("archived endpoints differ from selection order")
        for row in rows:
            r = by_query[row["query"]]
            if r["car"] != row["car"] or r["scene"] != route["scene"]:
                raise ValueError("wrong identity or scene")
            for name, (policy, mode) in CONDITIONS.items():
                condition, score = row["conditions"][name], r["scores"][policy][mode]
                values = describe(score["logits"])
                if (not all(score["seen"]) or score["both_near"] != condition["near"]
                        or (values["prediction"] == row["car"]) != (score["decision"] == "target")):
                    raise ValueError(f"{row['query']}: mismatched score record")
                condition["scores"][f"{label}/{label}"] = values
    return rows


def add_crossed(models, route, features, rows):
    import torch
    from .multiscene_heading_replay import route_inputs, score_prototypes

    writes, probes = route_inputs(route)
    if probes != [r["query"] for r in rows]:
        raise ValueError("query order differs from the native inference batch")
    observations, references = features
    ops, mask = [torch.stack(t) for t in zip(*(observations[k] for k in writes), strict=True)]
    refs, valid = [torch.stack(t) for t in zip(*(references[q] for q in probes), strict=True)]
    max_err = {}
    with torch.inference_mode():
        for w, writer in models.items():
            slots = writer.update(ops[:, None], mask[:, None])["slots"][:, 0]
            bank = dict(zip(writes, slots, strict=True))
            for r, reader in models.items():
                combination = f"{CHECKPOINTS[w]}/{CHECKPOINTS[r]}"
                for case in CONDITIONS:
                    selections = [row["conditions"][case]["gallery"] for row in rows]
                    logits, seen = score_prototypes(reader, refs, valid, selections, bank)
                    if not seen.all():
                        raise ValueError("expected both endpoint candidates")
                    for row, raw in zip(rows, logits.tolist(), strict=True):
                        scores = row["conditions"][case]["scores"]
                        values = describe(raw)
                        if w == r:
                            old = scores[combination]
                            err = max(abs(old[k]-values[k]) for k in ("A", "B", "null"))
                            max_err[w] = max(max_err.get(w, 0.), err)
                            if values["prediction"] != old["prediction"] or not all(
                                isclose(old[k], values[k], abs_tol=1e-4, rel_tol=1e-5) for k in ("A", "B", "null")
                            ):
                                raise ValueError(f"native control differs at {row['query']}, {case}, {w}: {err}")
                        else:
                            scores[combination] = values
    return max_err


def stats(rows, case, combination):
    cars = {}
    for c in "AB":
        scores = [r["conditions"][case]["scores"][combination] for r in rows if r["car"] == c]
        cars[c] = dict(n=len(scores), correct=sum(s["prediction"] == c for s in scores),
                       median_A_minus_B=median(s["A-B"] for s in scores) if scores else None)
    ba = sum(v["correct"]/v["n"] for v in cars.values())/2 if all(v["n"] for v in cars.values()) else None
    return dict(cars=cars, balanced=ba)


def fixed_gallery_pairs(clean):
    groups = defaultdict(lambda: {"A": [], "B": []})
    for row in clean:
        key = (row["scene"], *(p["sample"] for p in row["conditions"]["clean"]["gallery"]))
        groups[key][row["car"]].append(row)
    pairs = []
    for (scene, a, b), group in groups.items():
        for qa, qb in product(group["A"], group["B"]):
            sa, sb = (r["conditions"]["clean"]["scores"] for r in (qa, qb))
            pairs.append(dict(scene=scene, gallery=[a, b], query_A=qa["query"], query_B=qb["query"],
                              margins={k: [v["A-B"], sb[k]["A-B"]] for k, v in sa.items()}))
    return pairs


def compare(rows, before, after, combination):
    transitions = []
    for row in rows:
        x, y = (row["conditions"][k] for k in (before, after))
        a, b = x["scores"][combination], y["scores"][combination]
        switched = [p["sample"] != q["sample"] for p, q in zip(x["gallery"], y["gallery"], strict=True)]
        for i, car in enumerate("AB"):
            if not switched[i] and not isclose(a[car], b[car], abs_tol=1e-4, rel_tol=1e-5):
                raise ValueError(f"fixed candidate score changed: {row['query']} {car}")
        transitions.append(dict(scene=row["scene"], query=row["query"], car=row["car"], switched=switched,
                                delta_A=b["A"]-a["A"], delta_B=b["B"]-a["B"],
                                before=a["prediction"], after=b["prediction"]))
    return transitions
