"""Offline station templates and live, empty-world ground/clearance measurements."""

import math
from itertools import combinations
import numpy as np
from .core import camera_pose, pose_values
from .multiscene_capture import atomic_json


def trajectory(center, yaw, n, spec, pilot):
    path = spec["path"]
    radius = pilot["scenes"][0 if n == 4 else 1]["radius"]
    heights = path["descent_heights_m"]
    rows = []

    def add(stage, idx, height, distance, angle):
        pose = camera_pose(
            center,
            yaw,
            angle,
            math.degrees(math.atan2(height, distance)),
            math.hypot(height, distance),
        )
        rows.append(
            dict(state_id=f"{stage}_{idx:03d}", stage=stage, step=len(rows), pose=list(pose))
        )

    for j, h in enumerate(heights):
        t = (heights[0] - h) / (heights[0] - heights[-1])
        horizontal = pilot["descent_radius_six"][j] if n == 6 else radius * (0.1 + 0.86 * t)
        add("descent", j, h, horizontal, -10 * (1 - t))
    for j in range(path["orbit_steps"]):
        add("orbit", j, 8.5, radius, 360 * j / path["orbit_steps"])
    for j in range(path["low_probe_steps"]):
        add(
            "low_probe",
            j,
            9.3,
            radius + 0.6,
            360 * j / path["low_probe_steps"] + path["low_probe_phase_deg"],
        )
    high = path["high_probe_heights_m"]
    for j, h in enumerate(high):
        add(
            "high_probe",
            j,
            22 if n == 6 else h,
            path["high_probe_radius_m"],
            path["high_probe_phase_deg"] + 360 * j / len(high),
        )
    return rows


def xy_layout(anchor, scene, pilot):
    n = len(scene["cars"])
    radius = scene["spacing"] / (2 * math.sin(math.pi / n))
    rows = []
    for i in range(n):
        a = math.radians(anchor[4] + (45 if n == 4 else 0) + 360 * i / n)
        rows.append(
            [
                anchor[0] + radius * math.cos(a),
                anchor[1] + radius * math.sin(a),
                anchor[4] + pilot["station_yaws_deg"][i],
            ]
        )
    return rows


def mine_camera_check_path(path, center):
    """Six original stations plus a height pair and an independent burst at one high station."""
    by_id = {r["state_id"]: r for r in path}
    checks = []
    for name in (
        "descent_004",
        "orbit_000",
        "orbit_002",
        "orbit_005",
        "low_probe_004",
        "high_probe_001",
    ):
        row = by_id[name]
        checks.append(dict(row))
        if name == "orbit_002":
            x, y, z, _, yaw, roll = row["pose"]
            z += 2
            pitch = -math.degrees(
                math.atan2(z - center[2], math.hypot(x - center[0], y - center[1]))
            )
            checks.append(dict(row, state_id=name + "_up2m", pose=[x, y, z, pitch, yaw, roll]))
        if name == "high_probe_001":
            checks.append(dict(row, state_id=name + "_repeat"))
    return checks


def trace(carla, world, a, b):
    def location(p):
        return carla.Location(x=float(p[0]), y=float(p[1]), z=float(p[2]))

    return world.cast_ray(location(a), location(b))


def inspect_site(carla, world, index, anchor, scene, spec, pilot):
    allowed = {
        "Roads",
        "Road",
        "RoadLines",
        "RoadLine",
        "Ground",
        "Terrain",
        "Sidewalks",
        "Sidewalk",
        "Parking",
    }
    if scene["map"] == "Mine_01":
        allowed.add("NONE")
    xyz = []
    footprints = []
    for x, y, yaw in xy_layout(anchor, scene, pilot):
        a = math.radians(yaw)
        samples = []
        for dx, dy in ((0, 0), (-2, -0.86), (-2, 0.86), (2, -0.86), (2, 0.86)):
            xx, yy = (
                x + dx * math.cos(a) - dy * math.sin(a),
                y + dx * math.sin(a) + dy * math.cos(a),
            )
            hits = trace(carla, world, (xx, yy, anchor[2] + 4), (xx, yy, anchor[2] - 5))
            if not hits:
                raise ValueError("missing ground contact")
            hit = max(hits, key=lambda h: h.location.z)
            if not anchor[2] - 5 <= hit.location.z <= anchor[2] + 4:
                raise ValueError("ground hit outside the vertical ray")
            label = str(hit.label).split(".")[-1]
            if label not in allowed:
                raise ValueError(f"unsuitable ground surface {label}")
            samples.append([dx, dy, float(hit.location.z), label])
        slope = max(
            math.degrees(math.atan2(abs(p[2] - q[2]), math.dist(p[:2], q[:2])))
            for p, q in combinations(samples, 2)
        )
        if slope > pilot["max_footprint_slope_deg"]:
            raise ValueError(f"wheel footprint slope {slope:.1f} deg")
        xyz.append([x, y, samples[0][2] + 0.45, 0, yaw, 0])
        footprints.append(dict(samples=samples, max_slope_deg=slope))
    ground = [p[2] for foot in footprints for p in foot["samples"]]
    if max(ground) - min(ground) > pilot["max_site_relief_m"]:
        raise ValueError("excessive relief between parking spaces")
    center = np.mean([p[:3] for p in xyz], axis=0)
    center[2] += 0.55
    path = trajectory(center, anchor[4], len(xyz), spec, pilot)
    clearance_survey(carla, world, path)
    # One unobstructed line to every parked vehicle is too weak; survey the full ring.
    hits_by_car = []
    for pos in xyz:
        eye = np.asarray(pos[:3]) + [0, 0, 0.65]
        seen = sum(
            not trace(carla, world, r["pose"][:3], eye) for r in path if r["stage"] == "orbit"
        )
        hits_by_car.append(seen)
    if min(hits_by_car) < math.ceil(spec["path"]["orbit_steps"] * 0.65):
        raise ValueError(f"insufficient orbit visibility {hits_by_car}")
    return dict(
        index=index,
        anchor=anchor,
        poses=xyz,
        footprints=footprints,
        relief_m=max(ground) - min(ground),
        clear_orbit_rays=hits_by_car,
    )


def clearance_survey(carla, world, path):
    positions = [np.array(r["pose"][:3]) for r in path]
    segments = list(zip(positions, positions[1:], strict=False))
    for stage in ("orbit", "low_probe", "high_probe"):
        ring = [np.array(r["pose"][:3]) for r in path if r["stage"] == stage]
        segments.append((ring[-1], ring[0]))
    for a, b in segments:
        if np.array_equal(a, b):
            continue
        for shift in (
            (0, 0, 0),
            (0.6, 0, 0),
            (-0.6, 0, 0),
            (0, 0.6, 0),
            (0, -0.6, 0),
            (0, 0, -0.6),
            (0, 0, 0.6),
        ):
            if trace(carla, world, a + shift, b + shift):
                raise ValueError("obstacle on camera corridor")


def survey(carla, world, scene, spec, pilot, folder, pair_test=None):
    poses = [list(pose_values(t)) for t in world.get_map().get_spawn_points()]
    source = "get_spawn_points"
    waypoint_error = None
    if not scene.get("anchors"):
        try:
            waypoints = world.get_map().generate_waypoints(24.0)
        except RuntimeError as error:
            waypoint_error = str(error)
            waypoints = []
        source = "spawn points, then distinct OpenDRIVE waypoints"
        extras = []
        visited = {tuple(round(x / 4) for x in p[:2]) for p in poses}
        for w in waypoints:
            pose = list(pose_values(w.transform))
            cell = tuple(round(x / 4) for x in pose[:2])
            if cell not in visited:
                extras.append(pose)
                visited.add(cell)
    else:
        extras = []
    candidates = poses + extras
    indices = scene.get("anchors", range(len(candidates)))
    report = dict(
        map=world.get_map().name,
        source=source,
        spawn_count=len(poses),
        spawn_points=poses,
        extra_waypoints=extras,
        waypoint_error=waypoint_error,
        examined=[],
        passed=False,
    )
    filename = folder / (scene["id"] + "_survey.json")
    atomic_json(filename, report)
    sites = []
    threshold = spec["path"]["reference_min_background_shift_m"]
    for i in indices:
        if i >= len(candidates):
            raise ValueError(f"missing requested anchor {i} on {scene['map']}")
        anchor = candidates[i]
        if not np.isfinite(anchor).all():
            continue
        try:
            site = inspect_site(carla, world, i, anchor, scene, spec, pilot)
        except ValueError as exc:
            report["examined"].append(dict(index=i, error=str(exc)))
            atomic_json(filename, report)
            continue
        report["examined"].append(dict(index=i, qualified=True))
        for old in sites:
            dist = math.dist(old["anchor"][:2], site["anchor"][:2])
            if dist >= threshold:
                if pair_test:
                    try:
                        report["placement_trials"] = pair_test(old, site)
                    except ValueError as exc:
                        report.setdefault("failed_pairs", []).append(
                            dict(main=old["index"], reference=i, error=str(exc))
                        )
                        atomic_json(filename, report)
                        continue
                report.update(passed=True, main=old, reference=site, separation_m=dist)
                atomic_json(filename, report)
                return report
        sites.append(site)
        atomic_json(filename, report)
    raise ValueError(f"{scene['map']}: no qualified pair of sites at least {threshold}m apart")
