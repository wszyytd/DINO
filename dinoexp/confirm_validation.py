"""Locked policies and the episode-level contract for the reused 07/01 validation set."""

import csv
import gzip
from collections import Counter

import numpy as np

from .confirm_utility_oof import FourPlanner, GALLERIES
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET, LAYOUTS, STATIONS
from .dispersed_replay import Replay
from .evidence_world_confirm_cal import Calibrator, FEATURES
from .evidence_world_report import OUTCOMES
from .region_ab_data import read_json, sha

WORLD = "experiment8_evidence_world_model_626syhml"
SOFT = "experiment8_world_confirm_cal_y2dtp8n8"
OOF = "experiment8_confirm_utility_oof_p08smoam"
HASHES = {
    f"{WORLD}/models.pt": "9d7cb44f91f07defdab0bda8c56a2539dd4093a06f23ca35ec4c20f7cb98514b",
    f"{WORLD}/calibration.json": "f0b9ab73c827f1ef82604f9624bd493ff2a1e2840d95e8c2cf3d8b7c46c14244",
    f"{WORLD}/episodes_task_a.tsv.gz": "910088ab17dd639189135a2e2e7528bd8c7223816d73ab91b179b1af9f551473",
    f"{WORLD}/episodes_task_b.tsv.gz": "cde56d7cc5054c704f4f6dfdca6effa4398e95d971c8d9a19de15325ca6d9ef9",
    f"{SOFT}/calibration.json": "63b5a435a9f46a887efe4a9e114de64648619774966b55832c27dc4361950681",
    f"{SOFT}/episodes_task_a.tsv.gz": "e7a66d187b49ae14a9c583d2ad2a5afe669f2fe4823682653ac7cc1d453a1ca7",
    f"{SOFT}/episodes_task_b.tsv.gz": "f4c2f95ba201fe530f74837bb70cb3f727c5b9ad3c224b6a7d0acf2e8e918578",
    f"{OOF}/precision_by_reference.tsv": "a6cb8b53a4f891bcc3cb2ad7a9b8373894e00e76ef15f1b66ac77b52a5e7da1f",
}
COUNTS = {"scene_07": 68, "scene_01": 69}
Q = "wm_2step_q_ratio"
FULL = "wm_2step_precision_full"
NEAR = "wm_2step_precision_full_near_first"
NEW = {"A": (FULL, NEAR), "B": (Q, FULL)}
COMMON = ("geometry_cross", "near_first_geometry", "value_predictor_v1", "direct_8slot", "wm_2step")
ARCHIVED = {
    "A": (*COMMON, "wm_2step_soft"),
    "B": (*COMMON, "direct_8slot_retrained", "wm_2step_soft"),
}
AGAINST = {
    "A": ("value_predictor_v1", "direct_8slot", "near_first_geometry", "wm_2step"),
    "B": (
        "geometry_cross",
        "near_first_geometry",
        "direct_8slot",
        "direct_8slot_retrained",
        "wm_2step",
    ),
}
FIELDS = "mode scene query gallery layout method kind outcome meters crosses step visible candidates route".split()


def read_table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def frozen_inputs(root):
    for rel, expected in HASHES.items():
        if sha(root / rel) != expected:
            raise ValueError(f"SHA-256 mismatch: {rel}")
    record = read_json(root / SOFT / "calibration.json")["final"]
    if tuple(record["features"]) != FEATURES:
        raise ValueError("different soft confirmation features")
    cal = Calibrator(
        np.array(record["center"], "f"),
        np.array(record["scale"], "f"),
        [np.array(w, "f") for w in record["weights"]],
        [np.array(b, "f") for b in record["biases"]],
    )
    events = pooled_precision(read_table(root / OOF / "precision_by_reference.tsv"))
    return cal, events


def pooled_precision(rows):
    # Each upstream record already counts distinct first-passage events for a reference/gallery.
    seen, counts = set(), Counter()
    for row in rows:
        key = row["scene"], row["query"], row["gallery"]
        if key in seen or key[0] not in TRAIN or key[2] not in GALLERIES:
            raise ValueError(f"duplicate or unexpected precision record: {key}")
        seen.add(key)
        correct, wrong = int(row["correct"]), int(row["wrong"])
        if min(correct, wrong) < 0 or (key[2] == "absent3" and correct):
            raise ValueError("invalid first-passage event counts")
        counts.update(
            correct=correct, wrong=wrong, absent_wrong=wrong if key[2] == "absent3" else 0
        )
    inventory = Counter((scene, gallery) for scene, _, gallery in seen)
    if (counts["correct"], counts["wrong"]) != (8472, 157) or any(
        inventory[s, g] != 72 for s in TRAIN for g in GALLERIES
    ):
        raise ValueError("unexpected pooled precision inventory")
    return dict(**counts, total=8629, r=8472 / 8629, records=len(seen))


class PairedPlanner(FourPlanner):
    def pick(self, method, task, menu, pub, state, paths):
        if method not in NEW[task]:
            raise ValueError(f"unregistered task/method: {task}/{method}")
        if method == NEAR and menu.start_zone_m is not None:
            distance = menu.start_zone_m[menu.first // STATIONS]
            menu = menu.subset(distance == distance.min())
        return super().pick(
            "q_ratio" if method == Q else "precision_full", task, menu, pub, state, paths
        )


def case_key(row):
    return row["scene"], row["query"], row["gallery"], int(row["layout"])


def expected_cases(scenes, offsets):
    if {name: len(a.queries) for name, a in scenes.items()} != COUNTS or len(LAYOUTS) != 24:
        raise ValueError("different validation reference inventory")
    expected = {}
    for name, a in scenes.items():
        for c in Replay(name, a, offsets[name]).cases(range(len(LAYOUTS))):
            key = name, a.queries[c.q], c.gallery, c.layout
            if key in expected:
                raise ValueError(f"duplicate evaluation case {key}")
            expected[key] = ",".join(a.labels[i] for i in c.kept)
    if len(expected) != 9864:
        raise ValueError("incomplete 137 x 3 x 24 validation set")
    return expected


def index_rows(rows, methods, expected, task):
    index = {m: {} for m in methods}
    for row in rows:
        method = row["method"]
        if method not in index:
            continue
        key = case_key(row)
        if (
            row["mode"] != "pred/pred"
            or expected.get(key) != row["visible"]
            or key in index[method]
        ):
            raise ValueError(f"direction, visible gallery or episode key mismatch: {method}/{key}")
        r = {k: row[k] for k in FIELDS}
        r["meters"] = float(r["meters"])
        for k in ("layout", "step", "crosses"):
            r[k] = int(r[k])
        if (
            not 0 <= r["meters"] <= BUDGET + 1e-6
            or r["outcome"] not in OUTCOMES
            or (task == "B" and r["kind"] == "shortlist")
        ):
            raise ValueError(f"invalid terminal episode {key}")
        index[method][key] = r
    if any(rows_by_key.keys() != expected.keys() for rows_by_key in index.values()):
        raise ValueError(f"incomplete paired {task} archive")
    return index


def baselines(root, expected, task):
    name = f"episodes_task_{task.lower()}.tsv.gz"
    world_methods = tuple(m for m in ARCHIVED[task] if m != "wm_2step_soft")
    original = index_rows(read_table(root / WORLD / name), world_methods, expected, task)
    # The soft-calibration archive copied these controls; verify their common fields for every case.
    overlap = (
        ("direct_8slot", "wm_2step", "value_predictor_v1")
        if task == "A"
        else (
            "geometry_cross",
            "near_first_geometry",
            "direct_8slot",
            "direct_8slot_retrained",
            "wm_2step",
        )
    )
    soft = index_rows(read_table(root / SOFT / name), (*overlap, "wm_2step_soft"), expected, task)
    for method in overlap:
        if original[method] != soft[method]:
            raise ValueError(f"disagreeing archived controls: {task}/{method}")
    original["wm_2step_soft"] = soft["wm_2step_soft"]
    return original
