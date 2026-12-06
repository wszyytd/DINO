"""Frozen artifact and writer checks run before fitting any parameters."""

import csv
import gzip
from pathlib import Path

import numpy as np

from .direction_protocol import TRAIN, angles
from .dispersed_evidence import Elimination
from .dispersed_training import ValueHead
from .evidence_memory_lite import EvidenceMemory
from .osnet_slot_memory import CarMemory, unit_rows
from .active_view_replay import yaw_vote, estimated_views
from .region_ab_data import read_json, sha

V1 = "experiment8_dispersed_planning_near_observed_r7yesxdk"
V1_SHA = "b77166a64daba841fe96d3657021094ac279ddae5b25deca4eca855f615ce574"
OLD_TABLE_SHA = "f45bc0cdf1316f87fbb7c4f65a2cb632dfb53eaa8f37ebf32b1eaddd181aa167"


def frozen_baselines(root):
    path = Path(root) / V1 / "calibration.json"
    old = Path(root) / "experiment8_dispersed_planning_d93xlalw" / "episodes.tsv.gz"
    if sha(path) != V1_SHA or sha(old) != OLD_TABLE_SHA:
        raise ValueError("published v1 calibration or original 0-m cohort archive changed")
    cal = read_json(path)
    if set(cal["train"]) != set(TRAIN):
        raise ValueError("unexpected v1 fit scenes")
    with gzip.open(old, "rt", encoding="utf8", newline="") as f:
        old14 = {
            (r["scene"], r["query"])
            for r in csv.DictReader(f, delimiter="\t")
            if r["mode"] == "pred/pred"
            and r["method"] == "value_predictor"
            and r["gallery"] == "present3"
            and r["outcome"] == "wrong_shortlist"
            and float(r["meters"]) == 0
        }
    if len(old14) != 14:
        raise ValueError("original zero-metre cohort mismatch")
    head = ValueHead(*(cal["head"][k] for k in ("center", "scale", "coef")))
    return Elimination(**cal["threshold"]), head, cal["selected"], old14


def writer_audit(scenes):
    if set(scenes) != set(TRAIN):
        raise ValueError("writer audit expects the three training archives")
    maxima = {k: 0.0 for k in ("score", "max_cosine", "gap_deg", "vote", "estimated_views")}
    valid = missing = 0
    for archive in scenes.values():
        for car, label in enumerate(archive.labels):
            query = archive.queries[car]
            ref = archive.features[query]
            rays = archive.directions["truth"]
            ref_ray = rays[query]
            world = archive.world_rays[:, car]
            lite = EvidenceMemory.empty(world)
            lite.gram[0, 0] = np.dot(ref.astype(float), ref.astype(float))
            bank = CarMemory("3d_fuse", 8, archive.config, feature_dim=len(ref))
            vote = 0j
            for i, fr in enumerate(archive.frames):
                key = fr + "/" + query.split("/")[-1].split(":")[0] + ":" + label
                if key in archive.features:
                    quality = next(
                        q for c, k, q in archive.observations[i] if c == car and k == key
                    )
                    unit = archive.features[key]
                    weighted = (unit * np.float32(quality)).astype(float)
                    vectors = np.vstack((ref, bank.slots["feature"])).astype(float)
                    lite = lite.write(
                        i, True, rays[key], quality, vectors @ weighted, weighted @ weighted
                    )
                    bank.write(unit, rays[key], angles(rays[key])[0], quality)
                    vote += yaw_vote(world[i], rays[key])
                    valid += 1
                else:
                    lite = lite.write(i, False)
                    missing += 1
                scores = ref @ unit_rows(bank.slots["feature"]).T
                gap = np.rad2deg(
                    np.arccos(np.clip((ref_ray @ unit_rows(bank.slots["ray"]).T).max(), -1, 1))
                )
                errors = (
                    np.max(abs(lite.scores - scores)),
                    abs(lite.max_cosine - scores.max()),
                    abs(lite.gap(ref_ray) - gap),
                    abs(lite.vote - vote),
                    np.max(abs(lite.views - estimated_views(world, vote))),
                )
                for k, err in zip(maxima, errors, strict=True):
                    maxima[k] = max(maxima[k], float(err))
    if max(maxima.values()) >= 1e-6:
        raise ValueError(f"clean847 writer audit failed: {maxima}")
    return dict(max_abs=maxima, observed=valid, missing=missing)
