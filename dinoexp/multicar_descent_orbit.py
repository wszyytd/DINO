"""Deterministic multicar scenes, camera geometry and admission rules (no simulator import)."""

from collections import Counter
from itertools import combinations
import math
import random

import numpy as np
from PIL import Image, ImageDraw

from .core import camera_pose
from .multiscene_plan import seed_for
from .search_episodes import recognition_quality


STAGES = ("descent", "orbit", "probe")
TIERS = ("clean", "truncated", "occluded_or_weak", "absent")


def validate_config(c):
    cam, lay, path, q = (c[k] for k in ("capture", "layout", "path", "quality"))
    if (
        c["schema"] != "multicar_descent_orbit_v1"
        or type(c["vehicle_count"]) is not int
        or c["vehicle_count"] not in (3, 4)
    ):
        raise ValueError("expected multicar_descent_orbit_v1 and 3 or 4 cars")
    required = {
        "charger": "vehicle.dodge.charger",
        "police": "vehicle.dodgecop.charger",
        "mkz": "vehicle.lincoln.mkz",
        "patrol": "vehicle.nissan.patrol",
        "mini": "vehicle.mini.cooper",
    }
    if (
        c["map"] != "Town10HD_Opt"
        or c["version"] != "0.10.0"
        or any(c["blueprints"].get(k) != v for k, v in required.items())
    ):
        raise ValueError("expected Town10HD_Opt, CARLA 0.10.0 and all five required blueprints")
    if not (
        len(c["scenes"]) >= 2
        and {s["split"] for s in c["scenes"]} == {"train", "val"}
        and len({s["name"] for s in c["scenes"]}) == len(c["scenes"])
    ):
        raise ValueError("need named train and val backgrounds")
    if (
        not all(
            isinstance(cam[k], int) and cam[k] > 0
            for k in ("width", "height", "settle_ticks", "warmup_ticks")
        )
        or not 0 < cam["fov"] < 180
        or not 0 < cam["fixed_delta"] <= 0.1
        or cam["timeout"] <= 0
        or cam["camera_attributes"]["motion_blur_intensity"] != 0
    ):
        raise ValueError("invalid camera configuration")
    signatures = {"train": set(), "val": set()}
    for scene in c["scenes"]:
        cars = scene["cars"][: c["vehicle_count"]]
        if len(cars) != c["vehicle_count"] or any(
            k not in c["blueprints"] or type(v) is not int or not 0 <= v <= 255 for k, v in cars
        ):
            raise ValueError(f"invalid mixture {scene['name']}")
        pairs = list(combinations(cars, 2))
        hard = any(
            (a == b or {a, b} == {"charger", "police"}) and abs(x - y) <= 32
            for (a, x), (b, y) in pairs
        )
        different = any(
            a != b and {a, b} != {"charger", "police"} and x == y for (a, x), (b, y) in pairs
        )
        if not hard or not different:
            raise ValueError(
                f"mixture lacks a hard pair or a same-paint different-model pair: {scene['name']}"
            )
        signatures[scene["split"]].add(tuple(sorted(map(tuple, cars))))
    if not signatures["val"] - signatures["train"]:
        raise ValueError("need a held-out paint/model combination")
    heights = path["descent_heights_m"]
    dimensions = [
        *heights,
        *lay.values(),
        *q["min_pixels"].values(),
        cam["timeout"],
        *(v for k, v in path.items() if k != "descent_heights_m"),
    ]
    if not all(math.isfinite(v) for v in dimensions):
        raise ValueError("nonfinite camera, layout or quality parameter")
    if (
        len(heights) < 2
        or not all(a > b for a, b in zip(heights, heights[1:], strict=False))
        or not heights[-1] > path["orbit_height_m"] > 0
        or type(path["steps"]) is not int
        or path["steps"] < 6
        or not 0 < path["min_radius_m"] <= path["max_radius_m"]
        or not 0 < path["frame_margin"] < 0.25
        or min(path["probe_height_offset_m"], path["probe_radius_offset_m"]) <= 0
    ):
        raise ValueError("invalid descent/orbit template")
    if (
        min(lay.values()) < 0
        or type(lay["max_attempts"]) is not int
        or lay["max_attempts"] < 1
        or lay["spacing_m"] <= 0
        or lay["min_background_distance_m"] <= 2 * path["max_radius_m"]
        or not 0 < q["severe_fill"] <= q["min_fill"] <= 1
        or not 0 < q["severe_in_frame"] <= 1
        or not 0 < q["min_clean_fraction"] <= 1
        or not 0 < q["max_clean_gap_deg"] < 180
        or not 0 < q["max_probe_gap_deg"] < 180
        or any(q["min_pixels"][s] < 1 for s in STAGES)
    ):
        raise ValueError("invalid placement/coverage thresholds")


def mixtures(c, pilot):
    validate_config(c)
    scenes = c["scenes"]
    if pilot:
        return [next(s for s in scenes if s["split"] == split) for split in ("train", "val")]
    return scenes


def dry_plan(c, pilot):
    scenes = mixtures(c, pilot)
    n = c["path"]["steps"]
    return dict(
        map=c["map"],
        pilot=pilot,
        vehicles=c["vehicle_count"],
        descent=len(c["path"]["descent_heights_m"]),
        orbit=n,
        probe=n,
        backgrounds=len(scenes),
        total_source_frames=len(scenes) * (len(c["path"]["descent_heights_m"]) + 2 * n),
        orbit_spacing_deg=360 / n,
        probe_offset_deg=180 / n,
        scenes=[
            dict(
                name=s["name"],
                split=s["split"],
                vehicles=[[c["blueprints"][k], v] for k, v in s["cars"][: c["vehicle_count"]]],
            )
            for s in scenes
        ],
    )


def relative_azimuth(cam, center, yaw):
    return (
        math.degrees(math.atan2(cam[1] - center[1], cam[0] - center[0])) - yaw + 180
    ) % 360 - 180


def make_case(c, scene, bg, number):
    rng = random.Random(seed_for(c["seed"], scene["name"], number))
    anchor = bg["anchors"][(number - 1) % len(bg["anchors"])]
    pose = anchor["pose"]
    n = c["vehicle_count"]
    cars = list(scene["cars"][:n])
    rng.shuffle(cars)
    # A triangle and a square have the same nearest-neighbour spacing.
    radius = c["layout"]["spacing_m"] / (2 * math.sin(math.pi / n))
    rotation = rng.uniform(-math.pi, math.pi)
    identities = []
    for i, (bp, color) in enumerate(cars):
        a = rotation + 2 * math.pi * i / n
        dx, dy = [rng.uniform(-c["layout"]["jitter_m"], c["layout"]["jitter_m"]) for _ in range(2)]
        identities.append(
            dict(
                identity="ABCD"[i],
                blueprint=c["blueprints"][bp],
                color=",".join([str(color)] * 3),
                requested_pose=[
                    pose[0] + radius * math.cos(a) + dx,
                    pose[1] + radius * math.sin(a) + dy,
                    pose[2] + 0.3,
                    0,
                    rng.uniform(-180, 180),
                    0,
                ],
            )
        )
    return dict(
        scene_id=bg["scene_id"],
        group=bg["group"],
        split=scene["split"],
        mixture=scene["name"],
        attempt=number,
        anchor=anchor,
        candidates=identities,
        path=f"attempts/{bg['scene_id']}/attempt_{number:02d}",
    )


def template(center, yaw, radius, path):
    rows = []

    def add(stage, i, height, r, angle):
        pose = camera_pose(
            center, yaw, angle, math.degrees(math.atan2(height, r)), math.hypot(r, height)
        )
        rows.append(dict(state_id=f"{stage}_{i:03d}", stage=stage, step=len(rows), pose=list(pose)))

    heights = path["descent_heights_m"]
    for i, h in enumerate(heights):
        t = (heights[0] - h) / (heights[0] - heights[-1])
        add("descent", i, h, radius * (0.10 + 0.86 * t), -10 * (1 - t))
    n = path["steps"]
    for stage in ("orbit", "probe"):
        probe = stage == "probe"
        for i in range(n):
            add(
                stage,
                i,
                path["orbit_height_m"] + (path["probe_height_offset_m"] if probe else 0),
                radius + (path["probe_radius_offset_m"] if probe else 0),
                360 * (i + 0.5 * probe) / n,
            )
    return rows


def rotation(pose):
    p, y, r = map(math.radians, pose[3:])
    cp, sp, cy, sy, cr, sr = (
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
        math.cos(r),
        math.sin(r),
    )
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ]
    )


def projected_points(vertices, pose, cam):
    xyz = (np.asarray(vertices) - pose[:3]) @ rotation(pose)
    if not np.isfinite(xyz).all() or np.min(xyz[:, 0]) <= 0.05:
        raise ValueError("3D box behind or crossing the camera")
    f = cam["width"] / (2 * math.tan(math.radians(cam["fov"]) / 2))
    return np.column_stack(
        (
            cam["width"] / 2 + f * xyz[:, 1] / xyz[:, 0],
            cam["height"] / 2 - f * xyz[:, 2] / xyz[:, 0],
        )
    )


def fitted_path(objects, yaw, c):
    cam, path = c["capture"], c["path"]
    center = np.mean([o["center"] for o in objects.values()], axis=0).tolist()
    corners = np.vstack([o["vertices"] for o in objects.values()])
    outer = float(np.max(np.linalg.norm(corners[:, :2] - center[:2], axis=1)))
    radius = max(path["min_radius_m"], outer * 1.8)
    while radius <= path["max_radius_m"] + 1e-8:
        rows = template(center, yaw, radius, path)
        margin = path["frame_margin"]
        inside = True
        for row in rows:
            uv = projected_points(corners, row["pose"], cam) / [cam["width"], cam["height"]]
            if np.min(uv) < margin or np.max(uv) > 1 - margin:
                inside = False
                break
        if inside:
            return dict(center=center, outer_radius_m=outer, orbit_radius_m=radius, frames=rows)
        radius += 0.25
    raise ValueError("group does not fit the configured camera envelope")


def hull(points):
    pts = sorted(set(map(tuple, points)))

    def chain(seq):
        result = []
        for x, y in seq:
            while len(result) >= 2:
                (a, b), (d, e) = result[-2:]
                if (d - a) * (y - b) - (e - b) * (x - a) > 0:
                    break
                result.pop()
            result.append((float(x), float(y)))
        return result

    return chain(pts)[:-1] + chain(reversed(pts))[:-1]


def area(poly):
    return (
        abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1], strict=False)))
        / 2
    )


def clip(poly, w, h):
    for axis, edge, direction in ((0, 0, 1), (0, w, -1), (1, 0, 1), (1, h, -1)):
        out = []
        for a, b in zip(poly, poly[1:] + poly[:1], strict=False):
            ia, ib = (direction * (p[axis] - edge) >= 0 for p in (a, b))
            if ia != ib:
                t = (edge - a[axis]) / (b[axis] - a[axis])
                out.append(tuple(a[k] + t * (b[k] - a[k]) for k in (0, 1)))
            if ib:
                out.append(b)
        poly = out
    return poly


def quality(mask, vertices, pose, cam, q, stage):
    w, h = cam["width"], cam["height"]
    poly = hull(projected_points(vertices, pose, cam))
    total = area(poly)
    if total <= 0 or mask.shape != (h, w):
        raise ValueError("degenerate projected box or wrong mask dimensions")
    visible = clip(poly, w, h)
    inside = min(1.0, area(visible) / total)
    raster = Image.new("1", (w, h))
    if len(visible) >= 3:
        ImageDraw.Draw(raster).polygon(visible, fill=1)
    region = np.asarray(raster, dtype=bool)
    overlap = int(np.count_nonzero(mask & region))
    n = int(np.count_nonzero(mask))
    if n and overlap / n < 0.9:
        raise ValueError("instance lies outside its projected 3D box")
    fill = overlap / max(1, int(region.sum()))
    info = recognition_quality(mask)
    if not n:
        tier = "absent"
    elif info["touches_boundary"] or inside < 1 - 1e-9:
        tier = "truncated"
    elif n < q["min_pixels"][stage] or fill < q["min_fill"]:
        tier = "occluded_or_weak"
    else:
        tier = "clean"
    info.update(
        projected_in_frame_ratio=inside,
        mask_fill_ratio=fill,
        projected_hull=poly,
        quality_rule="multicar_projected_hull_v1",
        too_small=n < q["min_pixels"][stage],
        quality_tier=tier,
        eligible=tier == "clean",
        recognition_quality="usable" if tier == "clean" else "weak",
        severely_truncated=tier == "truncated" and inside < q["severe_in_frame"],
    )
    return info


def coverage(frames, ids, c):
    report = {}
    problems = []
    q = c["quality"]
    for uid in ids:
        report[uid] = {}
        angles = {}
        for stage in STAGES:
            obs = [r["objects"][uid] for r in frames if r["stage"] == stage]
            counts = Counter(o["quality"]["quality_tier"] for o in obs)
            clean = sorted(o["azimuth"] % 360 for o in obs if o["quality"]["eligible"])
            angles[stage] = clean
            gaps = [b - a for a, b in zip(clean, clean[1:], strict=False)] + (
                [360 + clean[0] - clean[-1]] if clean else [360]
            )
            report[uid][stage] = dict(
                n=len(obs),
                counts={t: counts[t] for t in TIERS},
                fractions={t: counts[t] / len(obs) if obs else 0 for t in TIERS},
                clean_angles_deg=clean,
                max_clean_gap_deg=max(gaps),
            )
            if (
                not obs
                or any(
                    o["quality"]["visible_pixels"] < 0.2 * q["min_pixels"][stage]
                    or o["quality"]["projected_in_frame_ratio"] < q["severe_in_frame"]
                    or o["quality"]["mask_fill_ratio"] < q["severe_fill"]
                    for o in obs
                )
                or len(clean) < q["min_clean_fraction"] * len(obs)
                or (stage != "descent" and max(gaps) > q["max_clean_gap_deg"])
            ):
                problems.append(
                    f"{uid}/{stage}: severe fragment, weak visibility or insufficient clean coverage"
                )
        distances = [
            min((abs((a - b + 180) % 360 - 180) for b in angles["probe"]), default=180)
            for a in angles["orbit"]
        ]
        report[uid]["worst_orbit_to_probe_deg"] = max(distances, default=180)
        if (
            max(distances, default=180) > q["max_probe_gap_deg"]
            or not frames[0]["objects"][uid]["quality"]["eligible"]
        ):
            problems.append(f"{uid}: incomplete initial overview or missing independent near probe")
    return report, problems


def clean_streams(frames, ids):
    streams = {}
    for uid in ids:
        valid = [r for r in frames if r["objects"][uid]["quality"]["eligible"]]
        writes = [r for r in valid if r["stage"] != "probe"]
        probes = [r for r in valid if r["stage"] == "probe"]
        links = {}
        for r in writes:
            if probes:
                gap, key = min(
                    (
                        abs(
                            (r["objects"][uid]["azimuth"] - p["objects"][uid]["azimuth"] + 180)
                            % 360
                            - 180
                        ),
                        p["state_id"],
                    )
                    for p in probes
                )
                links[r["state_id"]] = dict(probe=key, angle_gap_deg=gap)
        streams[uid] = dict(
            writes=[r["state_id"] for r in writes],
            probes=[r["state_id"] for r in probes],
            nearest_clean_probe=links,
        )
    return streams
