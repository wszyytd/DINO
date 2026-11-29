import importlib.util
import unittest

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("requires PyTorch")

import torch

from dinoexp.opposite_view_diagnostics import bottom_cell_cosines, summarize_gates
from dinoexp.pose_prototype_diagnostics import MODES, replay_pose, update_pose_bank
from test_prototype_memory import prototype


class PrototypeDiagnosticTests(unittest.TestCase):
    def test_pose_keep_and_replacement_retain_the_other_direction(self):
        bank = [prototype(0, 0, 1), prototype(23, 0, 2), prototype(20, 1, 3), prototype(16, 2, 4)]
        tail = prototype(12, 3, 5)
        angles = {0: 0., 23: -28., 20: -70., 16: -125., 12: -180.}
        self.assertEqual(update_pose_bank(bank, tail, angles, 25.)["event"], "rejected_full")
        swapped = update_pose_bank(bank, tail, angles, 25., replace=True)
        self.assertEqual(swapped["evicted_camera"], 23)
        self.assertEqual([p.camera for p in bank], [0, 20, 16, 12])
        duplicate = prototype(11, 3, 6)
        self.assertEqual(update_pose_bank(bank, duplicate, angles | {11: 168.}, 25.)["event"], "kept")

    def test_bottom_cells_ignore_unshared_cells_and_fall_back_when_empty(self):
        probes = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [0., 0.]]])
        bank = torch.tensor([[[1., 0.], [-1., 0.], [0., 0.], [0., 1.]],
                             [[0., 0.], [0., 0.], [0., 0.], [1., 0.]]])
        fallback = torch.tensor([[.4, .6]])
        torch.testing.assert_close(bottom_cell_cosines(probes, bank, fallback, k=1), torch.tensor([[-1., .6]]))
        torch.testing.assert_close(bottom_cell_cosines(probes, bank, fallback, k=4), torch.tensor([[0., .6]]))

    def test_second_gate_cannot_admit_a_pair_rejected_by_grid(self):
        rows = [
            {"gap": 20., "label": "duplicate", "scores": {"grid": .9, "bottom4": .9}},
            {"gap": 160., "label": "novel", "scores": {"grid": .9, "bottom4": .2}},
            {"gap": 65., "label": "novel", "scores": {"grid": .5, "bottom4": .9}},
        ]
        stats = summarize_gates(rows, {"grid": .7, "bottom4": .5})
        self.assertEqual((stats["grid"]["opposite_merged"], stats["bottom4"]["opposite_merged"]), (1, 0))
        self.assertEqual((stats["bottom4"]["duplicate_merged"], stats["bottom4"]["other_merged"]), (1, 0))

    def test_pose_and_grid_readers_share_the_same_writes_in_each_control(self):
        from dinoexp.evidence_memory import EvidenceMatcher
        from dinoexp.prototype_memory import replay
        from test_gallery_reader import fixture

        torch.manual_seed(11)
        torch.set_num_threads(1)
        model = EvidenceMatcher(dim=12, heads=3, slots=8).eval()
        route, probes, _, _ = fixture("val")
        directions = {0: 0, 23: 0, 2: 0, 22: 0, 20: 1, 16: 2, 17: 2, 12: 3, 13: 3, 14: 3}
        evidence = {}
        for uid in route["identities"]:
            for cam, axis in directions.items():
                route["samples"].setdefault(f"{uid}/{cam:02}", dict(identity=uid, camera_index=cam, azimuth=cam*15))
                evidence[uid, cam] = torch.randn(3, 12), torch.ones(3, dtype=torch.bool), prototype(cam, axis, cam)
        keys = [prototype(p["write_camera"], p["position"]-1, 0).keys for p in probes]
        encoded = evidence, torch.randn(8, 4, 12), torch.ones(8, 4, dtype=torch.bool), keys
        old_rows, _ = replay(model, route, probes, encoded, .8)
        rows, events = replay_pose(model, route, probes, encoded, .8, 25.)
        for old, row in zip(old_rows, rows, strict=True):
            self.assertEqual(tuple(row["scores"]), tuple(MODES))
            self.assertEqual(old["scores"]["keep"]["logits"], row["scores"]["grid_write_grid_read"]["logits"])
            pose = row["scores"]["unlimited_pose_read"]
            self.assertEqual(pose["closest_available_gaps"], [p["angle_gap"] for p in pose["selected"]])
        for event in events:
            self.assertEqual(event["writes"]["grid_write_grid_read"], event["writes"]["grid_write_pose_read"])
            self.assertEqual(event["writes"]["pose_write_grid_read"], event["writes"]["pose_write_pose_read"])
