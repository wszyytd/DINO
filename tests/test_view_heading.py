import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("requires PyTorch")

import torch
from PIL import Image

from dinoexp.view_heading import (
    ViewHeading, angle_metrics, crop_variants, encode_grids, fit_heading, heading_targets, rear_rankings,
)
from dinoexp.view_heading_data import grid_samples, relative_azimuth


class ViewHeadingTests(unittest.TestCase):
    def test_directed_azimuth_and_mirror_label(self):
        self.assertAlmostEqual(relative_azimuth([0, 5], [0, 0], 90), 0)
        self.assertAlmostEqual(relative_azimuth([0, -5], [0, 0], 90), -180)
        angles = heading_targets([60, -60, 180])
        torch.testing.assert_close(angles[1], angles[0] * torch.tensor([-1, 1]))
        torch.testing.assert_close(angles[2], torch.tensor([0., -1.]))

    def test_flip_moves_both_pixels_and_mask_before_encoding(self):
        image = Image.new("RGB", (4, 3))
        mask = Image.new("L", (4, 3))
        image.putpixel((0, 1), (30, 60, 90))
        mask.putpixel((0, 1), 255)
        self.assertEqual(len(list(crop_variants(image, mask, 65, False))), 1)
        _, (mirror, mirror_mask, angle) = crop_variants(image, mask, 65, True)
        self.assertEqual((mirror.getpixel((3, 1)), mirror_mask.getpixel((3, 1)), angle),
                         ((30, 60, 90), 255, -65))

    def test_unit_predictions_wraparound_and_flip_errors(self):
        model = ViewHeading(input_dim=6)
        grid = torch.randn(4, 16, 6)
        out = model(grid)
        torch.testing.assert_close(out.norm(dim=-1), torch.ones(4))
        self.assertFalse(torch.allclose(out, model(grid.flip(1))))
        result = angle_metrics([179., 0., 10., -60.], [-179., 35., -90., 120.])
        self.assertAlmostEqual(result["mae_deg"], (2 + 35 + 100 + 180) / 4)
        self.assertEqual((result["within_25"], result["opposite_135"]), (1, 1))

    def test_mirrored_encoding_and_head_fit_on_synthetic_grids(self):
        class ToyBackbone:
            cfg = dict(image_size=56, layers=[12])
            tensor = staticmethod(torch.as_tensor)

            def raw(self, pictures):
                self.batch_sizes.append(len(pictures))
                return torch.rand(len(pictures), 1, 16, 6)

        runtime = ToyBackbone()
        runtime.batch_sizes = []
        mask = Image.new("L", (20, 20), color=255)
        sample = dict(azimuth=30, image="photo.png", bbox=(0, 0, 20, 20), mask={"path": "mask.png"})
        with (patch("dinoexp.view_heading.open_crop", return_value=Image.new("RGB", (20, 20))),
              patch("dinoexp.view_heading.Image.open", return_value=mask)):
            grids, angles = encode_grids(runtime, Path("."), [sample] * 2, 3, hflip=True)
        self.assertEqual(runtime.batch_sizes, [3, 1])
        self.assertEqual(grids.shape, (4, 16, 6))
        self.assertEqual(angles, [30, -30, 30, -30])
        model = ViewHeading(input_dim=6)
        with patch("builtins.print"):
            history = fit_heading(model, grids, angles, (grids[:2], angles[:2]),
                                  epochs=1, batch_size=2, lr=.001, seed=7)
        self.assertEqual(history[0]["multiscene_val"]["n"], 2)
        self.assertLessEqual(history[0]["train_loss"], 2.)

    def test_real_grid_loader_keeps_usable_frames_outside_route_and_checks_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [dict(scene_id=s, split=s, group=s, path=s) for s in ("train", "val")]
            manifest = dict(schema="multiscene_roundtrip_collection_v1", status="complete",
                            cases=cases, config={"grid": {"size": 1}})
            for case in cases:
                scene = case["scene_id"]
                folder = root / scene
                (folder / "audit").mkdir(parents=True)
                (folder / "img.png").write_bytes(b"rgb")
                (folder / "mask.png").write_bytes(b"mask")
                (folder / "scene.json").write_text(json.dumps({
                    "objects": {"car": {"center": [0, 0], "pose": [0] * 5, "blueprint": "charger"}}
                }))
                frames, audit = [], []
                for k in range(8):
                    obj = dict(mask=dict(path=f"{scene}/mask.png", sha256="mask"),
                               quality=dict(touches_boundary=k == 0, visible_pixels=99 if k == 1 else 200,
                                            bbox_xyxy=[10, 10, 30, 30]))
                    frames.append(dict(state_id=f"view{k}", scene_id=scene,
                                       annotation_validity="valid", image_path=f"{scene}/img.png",
                                       objects={"car": obj}))
                    audit.append(dict(state_id=f"view{k}", rgb=dict(
                        width=50, height=50, pose=[0, -5], file_sha256=f"{scene}{k}")))
                for name, rows in (("frames.jsonl", frames), ("audit/observations.jsonl", audit)):
                    (folder / name).write_text("\n".join(json.dumps(row) for row in rows))
            (root / "dataset_manifest.json").write_text(json.dumps(manifest))
            samples, coverage = grid_samples(root, 100)
            self.assertEqual([s["frame"] for s in samples["train"]], [f"view{k}" for k in range(2, 8)])
            self.assertEqual(samples["train"][0]["azimuth"], -90)
            self.assertEqual(coverage[0]["frames"], 8)
            (root / "val" / "img.png").write_bytes(b"")
            with self.assertRaisesRegex(FileNotFoundError, "val"):
                grid_samples(root, 100)
            with self.assertRaisesRegex(ValueError, "both multiscene splits"):
                grid_samples(root, 100, allow_incomplete_val=True)
            manifest["cases"][1]["group"] = "train"
            (root / "dataset_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "background"):
                grid_samples(root, 100)

    def test_rear_ranking_keeps_candidate_banks_separate_and_uses_stream_roles(self):
        records = [dict(scene="pair2_location1_refA", identity=uid, camera_index=cam,
                        role="write" if cam == 11 else "query", predicted_azimuth=angle)
                   for uid, cam, angle in (("car:B", 11, 160), ("car:B", 12, -179),
                                           ("car:B", 22, -26), ("car:B", 23, -16),
                                           ("car:A", 12, 30), ("car:A", 22, 160), ("car:A", 23, 50))]
        other, result = rear_rankings(records)
        self.assertFalse(other["rear_beats_opposites"])
        self.assertEqual(other["nearest_write"], 22)
        self.assertTrue(result["rear_beats_opposites"])
        self.assertEqual(result["nearest_write"], 12)
        self.assertEqual(result["gaps_deg"][12], 21)
