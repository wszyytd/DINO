import importlib.util
import unittest

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("requires PyTorch")

import torch

from dinoexp.evidence_memory import EvidenceMatcher
from dinoexp.pose_prototype_diagnostics import HEADING_MODES, replay_heading, update_pose_bank
from test_gallery_reader import fixture
from test_prototype_memory import prototype


class HeadingReplayTests(unittest.TestCase):
    def test_spread_evicts_the_crowded_old_prototype_and_keeps_duplicates(self):
        angles = {0: 0., 22: -34., 20: -62., 16: -123., 12: 179., 23: -8.}
        bank = [prototype(camera, ix, 0) for ix, camera in enumerate((0, 22, 20, 16))]
        tail = prototype(12, 3, 0)
        older = update_pose_bank(bank.copy(), tail, angles, 25., replace=True)
        spread = update_pose_bank(bank, tail, angles, 25., replace=True, prefer_spread=True)
        self.assertEqual(older["evicted_camera"], 20)
        self.assertEqual(spread["evicted_camera"], 22)
        self.assertEqual([p.camera for p in bank], [0, 20, 16, 12])
        duplicate = update_pose_bank(bank, prototype(23, 0, 0), angles, 25., replace=True, prefer_spread=True)
        self.assertEqual(duplicate["event"], "kept")

    def test_heading_decisions_use_predictions_and_coverage_uses_ground_truth(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        route, probes, _, _ = fixture("val")
        model = EvidenceMatcher(dim=12, heads=3, slots=8).eval()
        write_angles = {0: 0., 23: -8., 2: 20., 22: -34., 20: -62.,
                        16: -123., 17: -115., 12: 179., 13: 169., 14: 159.}
        observations = {}
        for uid in route["identities"]:
            for cam, angle in write_angles.items():
                route["samples"].setdefault(f"{uid}/{cam:02}", dict(identity=uid, camera_index=cam))
                route["samples"][f"{uid}/{cam:02}"]["azimuth"] = angle
                observations[uid, cam] = (None, None, prototype(cam, cam % 4, cam))
        for p in probes:
            p["query_azimuth"] = write_angles[p["write_camera"]]
            route["samples"][p["query"]]["azimuth"] = p["query_azimuth"]
        keys = [prototype(p["write_camera"], p["position"]-1, 0).keys for p in probes]
        encoded = observations, torch.randn(8, 4, 12), torch.ones(8, 4, dtype=torch.bool), keys
        heads = {key: s["azimuth"] for key, s in route["samples"].items()}
        front = next(p for p in probes if p["view"] == "正车头" and p["identity"].endswith(":A"))
        heads[front["query"]] = 180.
        rows, events = replay_heading(model, route, probes, encoded, .8, 25., heads)
        last = next(r for r in rows if r["sequence"] == "repeat_after_four" and r["step"] == 20
                    and r["query"] == front["query"])
        self.assertEqual(tuple(last["scores"]), tuple(HEADING_MODES))
        result = last["scores"]["heading_keep_older"]
        self.assertEqual([p["camera"] for p in result["selected"]], [12, 12])
        self.assertTrue(all(p["angle_gap"] == 179. and p["routing_gap"] == 1. for p in result["selected"]))
        self.assertEqual(result["closest_available_gaps"], [0., 0.])
        self.assertTrue(any(
            m["event"] == "replaced_redundant" and m["coverage_changes"]
            for event in events for m in [event["writes"]["heading_keep_spread"]]
        ))
        heads[f"{route['identities'][0]}/23"] = 95.
        _, changed = replay_heading(model, route, probes, encoded, .8, 25., heads)
        after_four = next(e for e in changed if e["sequence"] == "repeat_after_four" and e["step"] == 9)
        self.assertEqual(after_four["writes"]["heading_refuse"]["event"], "rejected_full")
        self.assertEqual(after_four["writes"]["pose_replace_pose_read"]["event"], "kept")
