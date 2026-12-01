from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
import run_multicar_v2_pilot as app
from dinoexp.multiscene_capture import read_json
from dinoexp.v2_pilot_sites import trajectory, inspect_site, survey
from dinoexp.v2_pilot_capture import annotation, preview, fit_pair, admit
from dinoexp.v2_probe import session

P = read_json(app.PILOT)
V = read_json(app.V2)
BASE = read_json(app.ROOT / V["base_sensor_config"])


def test_actual_path_templates():
    for n, r in ((4, 15), (6, 19)):
        rows = trajectory([0, 0, 0], 35, n, V, P)
        assert len(rows) == len({tuple(row["pose"][:3]) for row in rows}) == 51
        assert [row["stage"] for row in rows[:7]] == ["descent"] * 7
        assert np.isclose(np.linalg.norm(rows[7]["pose"][:2]), r)
        assert rows[25]["stage"] == "low_probe"
        assert rows[-1]["stage"] == "high_probe"
        if n == 6:
            assert np.allclose(
                [np.linalg.norm(item["pose"][:2]) for item in rows[:7]], P["descent_radius_six"]
            )
            assert all(row["pose"][2] == 22 for row in rows[-8:])


def test_measured_paint_and_blue_fallback():
    white = np.full((64, 64, 3), 140, "uint8")
    m = np.ones((64, 64), bool)
    rgb = lambda channel: (
        np.uint8(np.full_like(white, 50) + np.eye(3, dtype="uint8")[channel] * 130),
        m,
    )
    views = dict(white=(white, m), white_repeat=(white + 15, m), green=rgb(1), blue=rgb(2))
    qa = app.color_score(views, V["resource_probe"])
    assert qa["green"] and qa["blue"]
    records = {name: dict(measurements=[qa, qa]) for name in P["fleet"]}
    assert app.choose_paint(records, P["fleet"]) == "green"
    records["mini"] = dict(measurements=[qa, dict(qa, green=False)])
    assert app.choose_paint(records, P["fleet"]) == "blue"
    records["taxi"] = dict(measurements=[qa, dict(qa, blue=False)])
    assert app.choose_paint(records, P["fleet"]) is None
    assert not app.color_score(dict(views, green=(white, m)), V["resource_probe"])["green"]


def ray_world(slope=0, wall=False, label="Terrain"):
    class World:
        def cast_ray(self, a, b):
            if a.x == b.x and a.y == b.y and a.z - b.z > 8:
                return [NS(label=label, location=NS(z=slope * a.x))]
            return [NS(label="Walls")] if wall else []

    return World()


def test_terrain_measurements_and_separation(tmp_path):
    carla = NS(Location=NS)
    mine = P["scenes"][1]
    world = ray_world()

    def tf(x):
        return NS(location=NS(x=x, y=0, z=0), rotation=NS(yaw=0, pitch=0, roll=0))

    world.get_map = lambda: NS(
        name="Mine_01",
        get_spawn_points=lambda: [tf(0), tf(39), tf(75)],
        generate_waypoints=lambda _: [],
    )
    s = survey(carla, world, mine, V, P, tmp_path)
    assert s["passed"] and s["separation_m"] == 75 and s["spawn_count"] == 3
    assert len(s["reference"]["footprints"]) == 6
    for obstacle, expected in [(ray_world(0.2), "slope"), (ray_world(wall=True), "corridor")]:
        with pytest.raises(ValueError, match=expected):
            inspect_site(carla, obstacle, 0, [0] * 6, mine, V, P)


def test_none_label_is_map_specific_and_requires_geometry():
    carla = NS(Location=NS)
    town, mine = P["scenes"]
    site = inspect_site(carla, ray_world(label="NONE"), 0, [0] * 6, mine, V, P)
    assert len(site["footprints"]) == 6
    assert all(len(foot["samples"]) == 5 for foot in site["footprints"])
    for scene, world, error in (
        (town, ray_world(label="NONE"), "unsuitable ground"),
        (mine, ray_world(slope=0.20, label="NONE"), "slope"),
        (mine, ray_world(wall=True, label="NONE"), "corridor"),
    ):
        with pytest.raises(ValueError, match=error):
            inspect_site(carla, world, 0, [0] * 6, scene, V, P)


@pytest.mark.parametrize("flags", list(product((True, False), repeat=3)))
@pytest.mark.parametrize("reuse", [False, True])
def test_gate_orchestration(flags, reuse, monkeypatch, tmp_path):
    passed, navigable, painted = flags
    mock_world = MagicMock()
    monkeypatch.setattr(app, "restore_map", lambda *a: nullcontext())
    switched = []

    def switch(client, name, timeout):
        switched.append(name)
        return mock_world

    monkeypatch.setattr(app, "switch", switch)
    monkeypatch.setattr(app, "archive_inputs", lambda *a: ({}, {}))

    def banner(*args):
        assert not reuse
        return dict(passed=passed)

    monkeypatch.setattr(app, "banner_regression", banner)
    monkeypatch.setattr(
        app, "survey", lambda *a: dict(passed=navigable, main=dict(poses=[[0] * 6]))
    )
    monkeypatch.setattr(app, "paint_gate", lambda *a: dict(passed=painted, chosen="green"))
    mock_world.get_map.return_value.get_spawn_points.return_value = [
        NS(location=NS(x=0, y=0, z=0), rotation=NS(yaw=0, pitch=0, roll=0))
    ]
    scenes = []

    def capture(*args):
        scenes.append(args[2]["id"])
        return dict(id=args[2]["id"])

    monkeypatch.setattr(app, "scene_run", capture)
    monkeypatch.setattr("dinoexp.v2_pilot_validation.audit", lambda *_: True)
    log = dict(gates={}, scenes=[])
    if reuse:
        log["verified_banner_source"] = {"source": "copied and audited"}
    app.execute(None, None, ["0.10.0"] * 2, V, P, BASE, None, tmp_path, log)
    assert switched[0] == ("Mine_01" if reuse else "Town10HD_Opt")
    passed_all = (reuse or passed) and navigable and painted
    assert scenes == (["v2_09", "v2_01"] if passed_all else [])
    assert (log["status"] == "awaiting_human_review") == passed_all


def test_time_median_preserves_real_rgb_and_reads_sensor_settings(monkeypatch, tmp_path):
    world = MagicMock()
    camera = NS(attributes={"exposure_mode": "manual", "iso": "100"})
    monkeypatch.setattr("dinoexp.v2_probe.spawn_sensors", lambda *a: ([camera], []))
    monkeypatch.setattr("dinoexp.v2_probe.place_camera", lambda *a: None)
    frames = iter([(10, 25), (12, 250), (14, 27), (16, 29), (18, 31)])

    def take(*args):
        frame, value = next(frames)
        return np.full((8, 8, 3), value, "uint8"), None, dict(rgb=dict(frame=frame))

    monkeypatch.setattr("dinoexp.v2_probe.get_pair", take)
    cfg = dict(
        camera_attributes=dict(exposure_mode="manual", iso=100),
        weather={},
        fixed_delta=0.05,
        warmup_ticks=16,
        burst=5,
    )
    with session(None, world, cfg, tmp_path) as (_, __, photo):
        rgb, _, m = photo([0] * 6, "test")
        assert (rgb == 29).all() and (photo.last_rgb == 31).all()
        assert m["burst_frames"] == [10, 12, 14, 16, 18]


def test_counterfactual_foreground_and_preview(tmp_path, monkeypatch):
    from dinoexp.multicar_descent_orbit import projected_points
    from PIL import Image, ImageDraw

    w = h = 128
    cam = dict(width=w, height=h, fov=70)
    vertices = [[x, y, z] for x, y, z in product([8, 10], [-2, 2], [-1, 1])]
    pts = projected_points(vertices, [0] * 6, cam)
    rawmask = Image.new("1", (w, h))
    ImageDraw.Draw(rawmask).rectangle([tuple(pts.min(axis=0)), tuple(pts.max(axis=0))], fill=1)
    m = np.asarray(rawmask)
    a = np.full((h, w, 3), 80, "uint8")
    a[m] = 160
    empty = a.copy()
    empty[m] = 40
    inst = np.zeros_like(a)
    inst[m] = [10, 1, 0]
    fullframe = [(empty, np.zeros_like(a)), (empty, np.zeros_like(a)), (a, inst)]

    def photo(*_):
        rgb, raw = fullframe.pop(0)
        return rgb, raw, dict(burst_frames=[1, 2, 3, 4, 5])

    actor = MagicMock()
    tf = NS(location=NS(x=0, y=0, z=0), rotation=NS(pitch=0, yaw=0, roll=0))
    actor.get_transform.return_value = tf
    monkeypatch.setattr("dinoexp.v2_pilot_capture.as_transform", lambda *a: tf)
    cfg = BASE["quality"] | dict(min_pixels=dict(orbit=100))
    obs, keep, restored = annotation(
        None,
        None,
        photo,
        cam,
        V["visibility"],
        cfg,
        tmp_path,
        tmp_path,
        [0] * 6,
        "A",
        a,
        m,
        dict(pose=[0] * 6, center=[9, 0, 0], vertices=vertices),
        actor,
        tf,
        {"A": dict(ids=[1], tags=[10])},
        [],
        "A",
        "orbit",
    )
    assert obs["quality"]["eligible"] and np.array_equal(m, keep)
    assert np.array_equal(restored, a)
    Image.fromarray(a).save(tmp_path / "main.png")
    sheets = preview(
        tmp_path,
        tmp_path,
        [dict(stage="orbit", state_id="orbit_000", objects=dict(A=obs), image_path="main.png")],
    )
    assert len(sheets) == 1 and (tmp_path / sheets[0]).is_file()


def test_six_real_bodies_test_both_site_permutations(monkeypatch):
    from dinoexp.v2_pilot_validation import audit_mine

    scene = P["scenes"][1]
    sites = []
    for x in (0, 70):
        a = [x, 0, 0, 0, 0, 0]
        sites.append(inspect_site(NS(Location=NS), ray_world(label="NONE"), x, a, scene, V, P))
    trials = []

    def sample(carla, world, owned, cfg, case, anchor, actor_poses):
        trials.append(actor_poses)
        return {
            c["identity"]: dict(
                **c,
                actual_blueprint=c["blueprint"],
                pose=p,
                center=p[:3],
                vertices=[
                    [p[0] + dx, p[1] + dy, p[2] + dz]
                    for dx, dy, dz in product([-2, 2], [-0.8, 0.8], [-0.6, 0.6])
                ],
            )
            for c, p in zip(cfg["candidates"], actor_poses, strict=True)
        }

    monkeypatch.setattr("dinoexp.v2_pilot_capture.spawn_scene", sample)
    monkeypatch.setattr("dinoexp.v2_pilot_capture.records", lambda geo: geo)
    rows = fit_pair(None, MagicMock(), scene, *sites, BASE, V, P)
    assert len(rows) == 2 and all(len(r["objects"]) == 6 and r["clearance_m"] > 0.65 for r in rows)
    assert trials[1][0] == sites[1]["poses"][1]
    report = dict(main=sites[0], reference=sites[1], placement_trials=rows, separation_m=70)
    audit_mine(report, BASE, P)
    next(iter(rows[1]["objects"].values()))["pose"][3] = 15
    with pytest.raises(ValueError, match="unstable ground placement"):
        audit_mine(report, BASE, P)


def test_coverage_keeps_independent_high_and_rejects_duplicate_rgb():
    ids = ["A", "B", "C", "D"]
    path = trajectory([0, 0, 0], 0, 4, V, P)
    rows = []
    for row in path:
        obs = {
            u: dict(
                quality=dict(eligible=True, quality_tier="clean"),
                azimuth=20 * row["step"] % 360,
                elevation=70 if row["stage"] == "high_probe" else 35,
            )
            for u in ids
        }
        rows.append(dict(row, camera_pose=row["pose"], rgb_sha256=row["state_id"], objects=obs))
    qs = [dict(kind="cross_ref", reference_instance_uid=u) for u in ids] + [
        dict(kind="target_absent")
    ] * 2
    assert not admit(rows, qs, ids, V, BASE, P, P["scenes"][0])["errors"]
    for row in rows:
        row["objects"]["B"]["elevation"] = 40
    rows[-1]["rgb_sha256"] = rows[0]["rgb_sha256"]
    errors = admit(rows, qs, ids, V, BASE, P, P["scenes"][0])["errors"]
    assert any("high_probe" in e for e in errors) and "duplicate source RGB" in errors
