"""Offline simulator double: exercise real calibration, frame writing, admission and resume."""

from contextlib import ExitStack
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from capture_multicar_descent_orbit import CONFIG
from recover_multicar_descent_orbit import prepare, replace_sites
from dinoexp.core import pose_values
from dinoexp.multicar_capture import capture_attempt, check_path, inspect_world, placement
from dinoexp.multicar_collection import audit, collect, files, validate, root_hashes
from dinoexp.multicar_descent_orbit import (
    clip,
    coverage,
    dry_plan,
    hull,
    make_case,
    projected_points,
    quality,
    relative_azimuth,
    rotation,
    template,
)
from dinoexp.multicar_preview import preview
from dinoexp.multiscene_capture import atomic_json, capture_lock, read_json
from dinoexp.search_capture import intrinsics


class Location:
    def __init__(self, x=0, y=0, z=0):
        self.x, self.y, self.z = x, y, z


class Rotation:
    def __init__(self, pitch=0, yaw=0, roll=0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Transform:
    def __init__(self, location, rotation=None):
        self.location, self.rotation = location, rotation or Rotation()


class Box:
    def __init__(self):
        self.extent = Location(2, 0.9, 0.7)
        self.location = Location(9999, 9999, 5)
        self.rotation = Rotation()

    def get_world_vertices(self, tf):
        pose = pose_values(tf)
        local = np.array(list(product((-2.0, 2.0), (-0.9, 0.9), (0.0, 1.4))))
        return [Location(*v) for v in local @ rotation(pose).T + pose[:3]]


class Car:
    def __init__(self, bp, tf, index):
        self.id, self.type_id, self.tf = index, bp.id, tf
        self.attributes, self.bounding_box, self.alive = dict(bp.attrs), Box(), True

    def get_transform(self):
        return self.tf

    def set_transform(self, tf):
        self.tf = tf

    def get_velocity(self):
        return Location()

    def set_simulate_physics(self, on):
        self.frozen = not on

    def apply_control(self, ctl):
        pass

    def destroy(self):
        self.alive = False
        return True


class BP:
    def __init__(self, key):
        self.id, self.attrs = key, {}

    def has_attribute(self, k):
        return True

    def set_attribute(self, k, v):
        self.attrs[k] = v


class World:
    def __init__(self):
        self.settings = NS(synchronous_mode=False, no_rendering_mode=False)
        self.weather = NS(sun_altitude_angle=12)
        self.actors = []
        self.counter = 0
        self.missing = None
        self.map = NS(
            name="Town10HD_Opt",
            get_spawn_points=lambda: [
                Transform(Location(90 * i + j, 0, 0)) for i in range(9) for j in (0, 6)
            ],
        )

    def get_map(self):
        return self.map

    def get_settings(self):
        return deepcopy(self.settings)

    def apply_settings(self, s):
        self.settings = s

    def get_weather(self):
        return deepcopy(self.weather)

    def set_weather(self, w):
        self.weather = w

    def get_actors(self):
        return [a for a in self.actors if a.alive]

    def get_blueprint_library(self):
        return NS(find=lambda k: None if k == self.missing else BP(k))

    def get_level_bbs(self, tag):
        return [Box()] if tag == "building" else []

    def try_spawn_actor(self, bp, tf):
        car = Car(bp, tf, len(self.actors) + 1)
        self.actors.append(car)
        return car

    def tick(self, timeout):
        self.counter += 1
        return self.counter


API = NS(
    Location=Location,
    Rotation=Rotation,
    Transform=Transform,
    VehicleControl=NS,
    CityObjectLabel=NS(Buildings="building"),
)


def fake_photo(world, queues, pose, cfg, failures, context):
    # Physical box projections, non-actor-ID instance codes, stable removal/restoration.
    width, height = cfg["width"], cfg["height"]
    raw = Image.new("RGB", (width, height), (1, 0, 0))
    draw = ImageDraw.Draw(raw)
    actors = sorted(
        world.get_actors(),
        key=lambda a: -np.linalg.norm(np.array(pose_values(a.tf)[:3]) - pose[:3]),
    )
    for actor in actors:
        if actor.tf.location.z > 100:
            continue
        verts = [[v.x, v.y, v.z] for v in actor.bounding_box.get_world_vertices(actor.tf)]
        poly = hull(projected_points(verts, pose, cfg))
        draw.polygon(poly, fill=(10, actor.id + 20, 0))
    frame = world.tick(1)
    pixels = np.array(raw)
    pixels[0, 0] = [frame % 256, frame // 256, 1]
    cam = dict(
        width=width,
        height=height,
        pose=list(pose),
        frame=frame,
        timestamp=frame * 0.05,
        intrinsics=intrinsics(cfg),
    )
    return pixels, np.asarray(raw), dict(rgb=dict(cam), instance=dict(cam))


class MulticarTests(unittest.TestCase):
    def setUp(self):
        self.c = read_json(CONFIG)
        self.c["capture"].update(width=160, height=120, settle_ticks=2)
        self.c["quality"]["min_pixels"] = dict.fromkeys(("descent", "orbit", "probe"), 5)
        self.w = World()
        self.ver = ["0.10.0"] * 2

    def run_capture(self, root, resume=False):
        state, boxes = inspect_world(API, self.w, self.ver, self.c, True)
        return collect(root, self.c, True, state, boxes, API, self.w, resume)

    def simulator(self, photo=fake_photo):
        stack = ExitStack()
        stack.enter_context(patch("dinoexp.multicar_capture.spawn_sensors", return_value=([], [])))
        stack.enter_context(patch("dinoexp.multicar_capture.get_pair", side_effect=photo))
        return stack

    def test_three_four_templates_and_split(self):
        for count in (3, 4):
            self.c["vehicle_count"] = count
            state, _ = inspect_world(API, self.w, self.ver, self.c, False)
            bgs = state["backgrounds"]
            self.assertEqual([g["split"] for g in bgs].count("train"), 6)
            for other in bgs[1:]:
                for a, b in product(bgs[0]["anchors"], other["anchors"]):
                    self.assertGreaterEqual(abs(a["pose"][0] - b["pose"][0]), 60)
            plan = dry_plan(self.c, True)
            self.assertEqual((plan["descent"], plan["orbit"], plan["probe"]), (7, 18, 18))
            case = make_case(self.c, self.c["scenes"][0], bgs[0], 1)
            self.assertEqual(case, make_case(self.c, self.c["scenes"][0], bgs[0], 1))
            self.assertEqual(len({x["requested_pose"][4] for x in case["candidates"]}), count)
            path = template([0, 0, 0], 30, 15, self.c["path"])
            self.assertEqual(len({tuple(f["pose"][:3]) for f in path}), 43)
            for f in path:
                v = np.asarray(f["pose"][:3])
                np.testing.assert_allclose(
                    rotation(f["pose"])[:, 0], -v / np.linalg.norm(v), atol=1e-10
                )
        self.w.missing = "vehicle.mini.cooper"
        with self.assertRaisesRegex(RuntimeError, "blueprint"):
            inspect_world(API, self.w, self.ver, self.c, True)
        self.assertFalse(self.w.get_actors())
        self.assertFalse(self.w.settings.synchronous_mode)

    def test_projection_tiers_azimuth_and_obstacles(self):
        self.assertAlmostEqual(relative_azimuth((0, -1), (0, 0), 90), -180)
        self.assertAlmostEqual(relative_azimuth((-1, 0), (0, 0), -170), -10)
        cam = dict(width=100, height=100, fov=90)
        pose = [0, 0, 0, 0, 0, 0]
        xyz = np.array(list(product((9.0, 10.0), (-2.0, 2.0), (-2.0, 2.0))))
        mask = np.zeros((100, 100), bool)
        mask[40:60, 40:60] = True
        q = dict(self.c["quality"], min_pixels=dict(orbit=50))

        def measure(m, vertices=xyz):
            return quality(m, vertices, pose, cam, q, "orbit")

        self.assertEqual(measure(mask)["quality_tier"], "clean")
        mask[43:60] = False
        self.assertEqual(measure(mask)["quality_tier"], "occluded_or_weak")
        self.assertEqual(measure(mask & False)["quality_tier"], "absent")
        partial = np.zeros_like(mask)
        partial[43:56, 96:100] = True
        result = measure(partial, xyz + [0, 10, 0])
        self.assertEqual(result["quality_tier"], "truncated")
        self.assertLess(result["projected_in_frame_ratio"], 1)
        self.assertTrue(result["touches_boundary"])
        self.assertEqual(clip([], 100, 100), [])
        rows = template([0, 0, 0], 0, 15, self.c["path"])
        center = (np.asarray(rows[8]["pose"][:3]) + rows[9]["pose"][:3]) / 2
        with self.assertRaisesRegex(ValueError, "intersects"):
            check_path(
                dict(frames=rows),
                [dict(kind="wall", pose=[*center, 0, 32, 0], extent=[0.05, 0.3, 2])],
                0.1,
            )

    def test_preflight_requires_idle_matching_world(self):
        with self.assertRaisesRegex(RuntimeError, "client and server"):
            inspect_world(API, self.w, ["0.10.0", "0.9.15"], self.c, True)
        self.w.map.name = "Town01"
        with self.assertRaisesRegex(RuntimeError, "expected map"):
            inspect_world(API, self.w, self.ver, self.c, True)
        self.w.map.name = "Town10HD_Opt"
        self.w.settings.synchronous_mode = True
        with self.assertRaisesRegex(RuntimeError, "idle"):
            inspect_world(API, self.w, self.ver, self.c, True)
        self.w.settings.synchronous_mode = False
        self.w.actors.append(NS(alive=True, type_id="sensor.camera.rgb"))
        with self.assertRaisesRegex(RuntimeError, "existing actors"):
            inspect_world(API, self.w, self.ver, self.c, True)
        self.assertEqual(self.w.counter, 0)

    def test_partial_resume_keeps_first_scene(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "run"

            def stop_second(world, *args):
                if any(a.id > 4 for a in world.get_actors()):
                    raise KeyboardInterrupt()
                return fake_photo(world, *args)

            with self.simulator(stop_second), self.assertRaises(KeyboardInterrupt):
                self.run_capture(root)
            original = read_json(root / "dataset_manifest.json")["cases"]
            self.assertEqual(len(original), 1)
            path = root / original[0]["path"]
            saved = files(path)
            with self.simulator():
                self.assertTrue(self.run_capture(root, True)["complete"])
            self.assertEqual(saved, files(path))
            self.assertEqual(read_json(root / "dataset_manifest.json")["cases"][0], original[0])
            seal = root / "dataset.sha256.json"
            seal.write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "root metadata hashes"):
                validate(root)

    def test_capture_validate_preview_and_corruption(self):
        with TemporaryDirectory() as temp, self.simulator():
            root = Path(temp) / "data"
            result = self.run_capture(root)
            self.assertEqual(result["accepted"], 2)
            self.assertTrue(validate(root)["complete"])
            m = read_json(root / "dataset_manifest.json")
            case = m["cases"][0]
            d = root / case["path"]
            idx = read_json(d / "streams.json")
            self.assertEqual(len(idx), 4)
            self.assertTrue(all(set(v["writes"]).isdisjoint(v["probes"]) for v in idx.values()))
            stored = files(d)
            self.run_capture(root, True)
            self.assertEqual(files(d), stored)
            self.assertFalse(self.w.get_actors())
            self.assertFalse(self.w.settings.synchronous_mode)
            self.assertEqual(self.w.weather.sun_altitude_angle, 12)
            for _ in range(2):
                p = preview(root)
                self.assertIn("播放主路径", p.read_text(encoding="utf8"))
                self.assertTrue((p.parent / "assets" / "scene_00_probe_000_A.jpg").exists())
            png = next((d / "labels").glob("*_ignore.png"))
            png.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "files changed"):
                self.run_capture(root, True)

    def test_interrupted_resume_and_failed_retries(self):
        n = 0

        def interrupt(*args):
            nonlocal n
            n += 1
            if n == 3:
                raise KeyboardInterrupt()
            return fake_photo(*args)

        self.c["vehicle_count"] = 3
        with TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            with self.simulator(interrupt), self.assertRaises(KeyboardInterrupt):
                self.run_capture(root)
            self.assertTrue((root / "failed/scene_00/attempt_01/failure.json").is_file())
            self.assertFalse((root / ".capture.lock").exists())
            self.assertFalse(self.w.get_actors())
            with self.simulator():
                self.assertTrue(self.run_capture(root, True)["complete"])
            m = read_json(root / "dataset_manifest.json")
            self.assertEqual(
                [a["status"] for a in m["slots"][0]["attempts"]], ["interrupted", "accepted"]
            )
            self.assertEqual(len(m["cases"][0]["candidates"]), 3)
            with capture_lock(root), self.assertRaises(FileExistsError):
                self.run_capture(root, True)
            with self.assertRaises(FileExistsError):
                self.run_capture(root)
        self.c["layout"]["max_attempts"] = 2
        with (
            TemporaryDirectory() as temp,
            self.simulator(),
            patch(
                "dinoexp.multicar_collection.capture_attempt", side_effect=ValueError("bad site")
            ),
        ):
            root = Path(temp) / "run"
            self.assertFalse(self.run_capture(root)["complete"])
            m = read_json(root / "dataset_manifest.json")
            self.assertEqual(audit(root, m)["accepted"], 0)
            self.assertEqual(len(list((root / "failed").glob("*/*/failure.json"))), 4)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                validate(root)

    def test_clean_coverage_and_placement_fail_closed(self):
        records = []
        for i, stage in enumerate(("descent", "orbit", "probe")):
            obj = dict(
                azimuth=i,
                quality=dict(
                    quality_tier="clean",
                    eligible=True,
                    visible_pixels=9999,
                    projected_in_frame_ratio=1,
                    mask_fill_ratio=0.9,
                ),
            )
            records.append(dict(stage=stage, objects=dict(A=obj)))
        report, errors = coverage(records, ["A"], self.c)
        self.assertEqual(report["A"]["orbit"]["max_clean_gap_deg"], 360)
        self.assertTrue(errors)
        o = dict(
            pose=[0, 0, 4, 20, 0, 0], requested_pose=[0] * 6, vertices=[[0, 0, 0]], center=[0, 0, 0]
        )
        with self.assertRaisesRegex(ValueError, "unstable"):
            placement(dict(A=o), self.c)

    def test_recover_sealed_legacy_run_with_missing_first_scene(self):
        self.c["layout"]["max_attempts"] = 1
        state, boxes = inspect_world(API, self.w, self.ver, self.c, True)
        poses = [list(pose_values(t)) for t in self.w.map.get_spawn_points()]

        def reject_first(carla, world, c, root, case, boxes):
            if case["scene_id"] == "scene_00":
                raise ValueError("could not spawn owned vehicle A")
            capture_attempt(carla, world, c, root, case, boxes)

        with TemporaryDirectory() as temp, self.simulator():
            root = Path(temp) / "original"
            dest = Path(temp) / "recovery"
            with patch("dinoexp.multicar_collection.capture_attempt", side_effect=reject_first):
                self.assertEqual(self.run_capture(root)["accepted"], 1)
            m = read_json(root / "dataset_manifest.json")
            m["sources"].pop("recover_multicar_descent_orbit.py")
            m["sources"].update(
                {
                    "capture_multicar_descent_orbit.py": "ee95ed9354c036be9db4f4858e0d8082fae318062616555408ddfe1c460376d0",
                    "dinoexp/multicar_collection.py": "5d284ddce6aec518f60949ec3094e5eed29af83dbea66b7e1e629fa9d7d281ec",
                    "dinoexp/multicar_preview.py": "48fed122f0823b0f379bfdb7de89463dfd5f3cd22b7e9d1d442b8b31053a6b8c",
                }
            )
            atomic_json(root / "dataset_manifest.json", m)
            atomic_json(root / "dataset.sha256.json", root_hashes(root))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                validate(root)
            self.assertFalse(validate(root, allow_partial=True)["complete"])
            page = preview(root, allow_partial=True)
            self.assertIn("已通过 1 / 2", page.read_text(encoding="utf8"))
            self.assertFalse((root / "preview").exists())
            before = files(root)
            copied = prepare(root, dest, m, state, poses, boxes, 3)
            blocked = copied["recovery"]["excluded_spawn_points"]
            new_ids = [a["index"] for a in copied["preflight"]["backgrounds"][0]["anchors"]]
            self.assertTrue(set(new_ids).isdisjoint(blocked))
            kept = m["cases"][0]["path"]
            self.assertEqual(files(root / kept), files(dest / kept))
            with patch(
                "dinoexp.multicar_collection.capture_attempt", wraps=capture_attempt
            ) as capture:
                self.assertTrue(
                    collect(
                        dest,
                        copied["config"],
                        True,
                        copied["preflight"],
                        boxes,
                        API,
                        self.w,
                        resume=True,
                    )["complete"]
                )
                self.assertEqual(
                    {call.args[4]["scene_id"] for call in capture.call_args_list}, {"scene_00"}
                )
            self.assertTrue(validate(dest)["complete"])
            self.assertEqual(files(root), before)
            self.assertEqual(files(root / kept), files(dest / kept))
            with self.assertRaisesRegex(ValueError, "new separate"):
                prepare(root, dest, m, state, poses, boxes, 3)
            with self.assertRaisesRegex(ValueError, "cannot place"):
                replace_sites(m, poses, boxes, set(range(len(poses))))
            # Partial review must still reject even a single corrupted accepted image.
            next((root / kept / "rgb").glob("*.png")).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "files changed"):
                preview(root, allow_partial=True)
