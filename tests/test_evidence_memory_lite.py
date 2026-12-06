"""Stepwise reference-vector oracle for the query-relative Gram writer."""

from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from dinoexp.active_view_replay import estimated_views, yaw_vote
from dinoexp.candidate_weight_replay import train_directions
from dinoexp.direction_protocol import TRAIN, angles
from dinoexp.dispersed_evidence import Elimination, decision
from dinoexp.evidence_memory_lite import EvidenceMemory
from dinoexp.osnet_slot_memory import CarMemory, unit_rows
from run_experiment8_dispersed_planning import preflight


def reveal(memory, bank, station, ref, ray, feature, quality):
    if feature is None:
        return memory.write(station, False)
    old = np.vstack((ref, bank.slots["feature"])).astype(np.float64)
    weighted = (feature.astype("f") * np.float32(quality)).astype(np.float64)
    result = memory.write(station, True, ray, quality, old @ weighted, weighted @ weighted)
    bank.write(feature, ray, angles(ray)[0], quality)
    return result


def check_memory(errors, memory, bank, ref, ref_ray, vote, near):
    def check(name, actual, expected):
        error = float(np.max(np.abs(actual - expected)))
        errors[name] = max(errors[name], error)
        assert error < 1e-6, (name, error)

    score = unit_rows(bank.slots["feature"]) @ ref
    gap = np.degrees(np.arccos(np.clip(unit_rows(bank.slots["ray"]) @ ref_ray, -1, 1)))
    check("slot_cosine", memory.scores, score)
    check("max_cosine", memory.max_cosine, bank.scores(ref[None], ref_ray[None])["max_cosine"][0])
    check("slot_angle_deg", memory.angles(ref_ray), gap)
    check("gap_deg", memory.gap(ref_ray), gap.min())
    check("vote", memory.vote, vote)
    check("estimated_ray", memory.views, estimated_views(memory.world_rays, vote))
    check("quality", memory.quality, bank.slots["quality"])
    check("ray_sum", memory.rays, bank.slots["ray"])
    assert memory.near_observed == near
    np.testing.assert_array_equal(memory.counts, bank.slots["count"])
    assert memory.gram.shape == (1 + bank.used,) * 2
    np.testing.assert_allclose(memory.gram, memory.gram.T, atol=1e-12, rtol=0)
    assert np.linalg.eigvalsh(memory.gram)[0] >= -1e-6
    return score.max(), gap.min()


def test_writes_merge_old_slots_and_preserve_missing_observation():
    # After a close fusion of 0 and 1 degrees the next seven views fill the bank.
    # At 290 degrees the closest pair consists of two previous slots.
    az = np.deg2rad([0, 1, 24, 60, 100, 140, 180, 220, 255, 290])
    rays = np.column_stack((np.cos(az), np.sin(az), np.zeros(len(az))))
    ref = np.eye(10, dtype="f")[0]
    bank = CarMemory("3d_fuse", 8, dict(view_merge_degrees=22.5), feature_dim=len(ref))
    mem = EvidenceMemory.empty(rays)
    errors = defaultdict(float)
    vote = 0j
    for j, ray in enumerate(rays):
        feature = np.eye(10, dtype="f")[j]
        mem = reveal(mem, bank, j, ref, ray, feature, 0.8)
        vote += yaw_vote(rays[j], ray)
        check_memory(errors, mem, bank, ref, rays[-1], vote, j != 0)
        if j == 0:
            assert mem.write(1, False) is mem
            assert not mem.near_observed
        if j == 1:
            assert mem.counts.tolist() == [2]
        if j == 8:
            assert bank.used == 8
    assert mem.counts.tolist() == [3, 1, 1, 1, 1, 1, 1, 1]
    assert mem.scores.argmax() != mem.angles(rays[-1]).argmin()
    assert mem.write(1, False) is mem


def test_clean847_recursively_matches_frozen_readout_and_delivery():
    root = Path(__file__).resolve().parents[1]
    if not (root / "out/experiment8_v1_clean847_features/features.json").exists():
        pytest.skip("clean847 archive is required for the real-photo oracle")
    scenes, _, gate, _, cache, head = preflight(
        Namespace(out_root=root / "out", data=root / "data/multicar_descent_orbit_v1")
    )
    training = train_directions(cache, head, {name: scenes[name] for name in TRAIN})
    threshold = Elimination(45, 0.50, 0.15)
    errors = defaultdict(float)
    writes = gates = 0
    for archive in training.values():
        for query in archive.queries[::23]:
            ref = archive.features[query]
            ref_ray = archive.directions["uniform"][query]
            banks = [CarMemory("3d_fuse", 8, archive.config) for _ in archive.labels]
            memories = [
                EvidenceMemory.empty(archive.world_rays[:, car]) for car in range(len(banks))
            ]
            votes = [0j] * len(banks)
            near = np.zeros(len(banks), bool)
            for station, observations in enumerate(archive.observations):
                by_car = {car: (key, q) for car, key, q in observations}
                scores, gaps = [], []
                for car, bank in enumerate(banks):
                    key, q = by_car.get(car, (None, None))
                    ray = archive.directions["uniform"].get(key)
                    mem = reveal(
                        memories[car], bank, station, ref, ray, archive.features.get(key), q
                    )
                    if key is not None:
                        votes[car] += yaw_vote(archive.world_rays[station, car], ray)
                        near[car] |= station != 0
                    score, gap = check_memory(
                        errors, mem, bank, ref, ref_ray, votes[car], near[car]
                    )
                    scores.append(score)
                    gaps.append(gap)
                    memories[car] = mem
                    writes += 1
                observed = decision(np.array(scores), np.array(gaps), gate, threshold, near)
                imagined = decision(
                    np.array([m.max_cosine for m in memories], dtype=np.float32),
                    np.array([m.gap(ref_ray) for m in memories]),
                    gate,
                    threshold,
                    np.array([m.near_observed for m in memories]),
                )
                assert observed == imagined
                gates += 1
    print(f"clean847 oracle: {writes} car-prefixes, {gates} gates; maxima {dict(errors)}")
