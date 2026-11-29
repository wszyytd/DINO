"""Append-only attempts, offline annotation replay and split validation."""

from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .core import camera_pose_matches, checked_path
from .local_pairs import sha256 as file_hash
from .multicar_capture import capture_attempt, check_path, placement
from .multicar_descent_orbit import (
    TIERS,
    clean_streams,
    coverage,
    fitted_path,
    make_case,
    mixtures,
    quality,
    relative_azimuth,
)
from .multiscene_capture import REPO, atomic_json, capture_lock, now, read_json
from .search_capture import intrinsics, preflight
from .search_episodes import check_pair, digest, instance_labels, json_rows, pixel_digest


SOURCES = (
    "recover_multicar_descent_orbit.py",
    "capture_multicar_descent_orbit.py",
    "dinoexp/multicar_capture.py",
    "dinoexp/multicar_collection.py",
    "dinoexp/multicar_descent_orbit.py",
    "dinoexp/multicar_preview.py",
    "capture.py",
    "dinoexp/core.py",
    "dinoexp/search_capture.py",
    "dinoexp/search_episodes.py",
    "dinoexp/dense_capture.py",
    "dinoexp/multiscene_plan.py",
    "dinoexp/multiscene_capture.py",
    "dinoexp/local_pairs.py",
)


def sources():
    return {k: sha256((REPO / k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for k in SOURCES}


def compatible_sources(recorded):
    current = sources()
    if recorded == current:
        return True
    # 4257ed2 used the same camera, geometry, quality and calibration implementation.
    updated = {
        "capture_multicar_descent_orbit.py",
        "recover_multicar_descent_orbit.py",
        "dinoexp/multicar_collection.py",
        "dinoexp/multicar_preview.py",
    }
    return digest(
        recorded
    ) == "7eb45e32ef99501cc76bfe9ee0b2d86bd81f168ef4e64ab0ee7bdce581adeb30" and all(
        recorded.get(k) == v for k, v in current.items() if k not in updated
    )


def files(path):
    return {
        p.relative_to(path).as_posix(): file_hash(p) for p in sorted(path.rglob("*")) if p.is_file()
    }


def equivalent(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(equivalent(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(equivalent(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, float):
        return isinstance(b, (int, float)) and math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10)
    return a == b


def load_asset(root, name, expected, mode, size):
    p = checked_path(root, name)
    if file_hash(p) != expected:
        raise ValueError(f"hash mismatch: {name}")
    with Image.open(p) as im:
        if im.format != "PNG" or im.mode != mode or im.size != size:
            raise ValueError(f"invalid PNG layout: {name}")
        return np.asarray(im).copy()


def validate_scene(root, case, c):
    d = checked_path(root, case["path"])
    scene = read_json(d / "scene.json")
    obj = scene["objects"]
    ids = [case["scene_id"] + ":" + x["identity"] for x in case["candidates"]]
    mapping = scene["instance_mapping"]
    if (
        scene["case"] != case
        or scene["cleanup_errors"]
        or scene["status"] != "captured"
        or not equivalent(scene["intrinsics"], intrinsics(c["capture"]))
        or set(obj) != set(ids)
        or set(mapping) != set(ids)
    ):
        raise ValueError("incomplete scene, instance calibration or wrong identities")
    used = set()
    for uid, car in zip(ids, case["candidates"], strict=True):
        o = obj[uid]
        cal = mapping[uid]
        if (
            any(o[k] != v for k, v in car.items())
            or o["actual_blueprint"] != car["blueprint"]
            or len(o["pose"]) != 6
            or not all(map(math.isfinite, o["pose"]))
            or np.asarray(o["vertices"]).shape != (8, 3)
            or not np.allclose(np.mean(o["vertices"], axis=0), o["center"], atol=1e-5, rtol=0)
            or not cal["tags"]
            or not cal["ids"]
            or not cal["base_frame"] < cal["hidden_frame"] < cal["restored_frame"]
            or min(cal["ids"]) <= 0
            or used.intersection(cal["ids"])
        ):
            raise ValueError(f"{uid}: invalid settled geometry or mapping")
        used.update(cal["ids"])
    if not math.isclose(scene["clearance_lower_bound_m"], placement(obj, c)):
        raise ValueError("incorrect settled clearance")
    trajectory = fitted_path(obj, case["anchor"]["pose"][4], c)
    if not equivalent(trajectory, scene["trajectory"]):
        raise ValueError("saved trajectory differs from relative template")
    rad = trajectory["orbit_radius_m"] + c["path"]["probe_radius_offset_m"]
    check_path(
        trajectory,
        scene["obstacles"],
        c["layout"]["camera_clearance_m"] + rad * (1 - math.cos(math.pi / c["path"]["steps"])),
    )
    cfg = c["capture"]
    size = (cfg["width"], cfg["height"])
    fs = json_rows(d / "frames.jsonl")
    audit = json_rows(d / "audit" / "observations.jsonl")
    positions, hashes = [], set()
    prev_tick, prev_ts = -1, -1.0
    for row, a, expected in zip(fs, audit, trajectory["frames"], strict=True):
        sid = expected["state_id"]
        meta = a["rgb"]
        pose = meta["pose"]
        if (
            any(row[k] != expected[k] for k in ("state_id", "step", "stage"))
            or a["state_id"] != sid
            or row["point_id"] != sid
            or row["scene_id"] != case["scene_id"]
            or row["group"] != case["group"]
            or row["annotation_validity"] != "valid"
            or row["camera_pose"] != pose
            or not camera_pose_matches(pose, expected["pose"])
            or set(row["objects"]) != set(ids)
            or meta["frame"] != row["sensor_frame"]
            or meta["timestamp"] != row["sensor_timestamp"]
            or meta["frame"] <= prev_tick
            or meta["timestamp"] <= prev_ts
            or not equivalent(intrinsics(cfg), meta["intrinsics"])
            or (meta["width"], meta["height"]) != size
            or any(math.dist(x, pose[:3]) < 0.05 for x in positions)
        ):
            raise ValueError(f"{sid}: invalid frame identity, pose, stage or clock")
        check_pair(a)
        prev_tick, prev_ts = meta["frame"], meta["timestamp"]
        positions.append(pose[:3])
        rgb_name = f"{case['path']}/rgb/{sid}.png"
        raw_name = f"{case['path']}/audit/{sid}_instance.png"
        if (
            row["image_path"] != rgb_name
            or meta["path"] != rgb_name
            or a["instance"]["path"] != raw_name
            or row["rgb_sha256"] != meta["file_sha256"]
        ):
            raise ValueError(f"{sid}: image path or digest differs")
        rgb = load_asset(root, rgb_name, meta["file_sha256"], "RGB", size)
        raw = load_asset(root, raw_name, a["instance"]["file_sha256"], "RGB", size)
        h = pixel_digest(rgb)
        if h != meta["sensor_sha256"] or h in hashes:
            raise ValueError("duplicate source RGB or invalid pixel hash")
        hashes.add(h)
        masks, ignore = instance_labels(raw, mapping, scene["vehicle_tags"])
        labels = [(uid.split(":")[-1], row["objects"][uid]["mask"], masks[uid]) for uid in ids]
        for label, rec, mask in [*labels, ("ignore", row["ignore_mask"], ignore)]:
            name = f"{case['path']}/labels/{sid}_{label}.png"
            if rec["path"] != name or not np.array_equal(
                load_asset(root, name, rec["sha256"], "L", size), mask.astype("uint8") * 255
            ):
                raise ValueError(
                    f"{sid}/{label}: binary mask differs from raw instance calibration"
                )
        for uid, o in obj.items():
            item = row["objects"][uid]
            metrics = quality(masks[uid], o["vertices"], pose, cfg, c["quality"], row["stage"])
            if (
                item["pose"] != o["pose"]
                or item["center"] != o["center"]
                or not math.isclose(
                    item["azimuth"], relative_azimuth(pose, o["center"], o["pose"][4]), abs_tol=1e-8
                )
                or not equivalent(metrics, item["quality"])
            ):
                raise ValueError(f"{sid}/{uid}: invalid pose, azimuth or quality")
    report, errors = coverage(fs, ids, c)
    if errors:
        raise ValueError(" | ".join(errors))
    if not equivalent(dict(cars=report, errors=errors), read_json(d / "quality.json")):
        raise ValueError("scene quality report differs from observed coverage")
    if not equivalent(clean_streams(fs, ids), read_json(d / "streams.json")):
        raise ValueError("clean write/probe index differs")
    return dict(
        scene=case["scene_id"],
        group=case["group"],
        split=case["split"],
        frames=len(fs),
        cars=report,
    ), hashes


def check_state(root, m, c, pilot):
    if (
        m["schema"] != "multicar_descent_orbit_v1"
        or m["config"] != c
        or m["config_sha256"] != digest(c)
        or m["pilot"] != pilot
        or not compatible_sources(m["sources"])
    ):
        raise ValueError("dataset schema, mode, code or configuration changed")
    groups = m["preflight"]["backgrounds"]
    if (
        m["preflight"]["versions"] != [c["version"]] * 2
        or m["preflight"]["map"].rsplit("/", 1)[-1] != c["map"]
        or set(m["preflight"]["checked_blueprints"]) != set(c["blueprints"].values())
    ):
        raise ValueError("preflight provenance differs")
    slots = m["slots"]
    split = {g["group"]: g["split"] for g in groups}
    if (
        len(set(g["scene_id"] for g in groups)) != len(groups)
        or len(split) != len(groups)
        or split != read_json(root / "splits.json")
        or len(slots) != len(groups)
    ):
        raise ValueError("invalid split assignments")
    for a, b in combinations(groups, 2):
        if any(
            math.dist(i["pose"][:2], j["pose"][:2]) < c["layout"]["min_background_distance_m"]
            for i in a["anchors"]
            for j in b["anchors"]
        ):
            raise ValueError("overlapping background assignments")
    accepted = []
    for s, g, mix in zip(slots, groups, mixtures(c, pilot), strict=True):
        if s["scene_id"] != g["scene_id"] or g["split"] != mix["split"]:
            raise ValueError("scene and split mismatch")
        for n, entry in enumerate(s["attempts"], 1):
            case = make_case(c, mix, g, n)
            if not equivalent(case, entry["case"]) or entry["status"] not in (
                "accepted",
                "running",
                "rejected",
                "interrupted",
            ):
                raise ValueError("invalid attempt journal")
            if entry["status"] == "accepted":
                if n != len(s["attempts"]):
                    raise ValueError("new attempt after accepted scene")
                accepted.append(entry["case"])
            if entry["status"] == "running" and n != len(s["attempts"]):
                raise ValueError("unfinished attempt before a later attempt")
    if accepted != m["cases"]:
        raise ValueError("accepted cases and journal disagree")


def audit(root, m, all_hashes=None):
    if all_hashes is None:
        all_hashes = set()
    result = []
    for slot in m["slots"]:
        for a in slot["attempts"]:
            if a["status"] == "running":
                continue
            case = a["case"]
            path = case["path"] if a["status"] == "accepted" else failure_path(case)
            if not a["files"] or files(checked_path(root, path)) != a["files"]:
                raise ValueError(f"attempt files changed: {path}")
            if a["status"] == "accepted":
                stats, h = validate_scene(root, case, m["config"])
                if all_hashes.intersection(h):
                    raise ValueError("source RGB reused across scenes")
                all_hashes.update(h)
                result.append(stats)
    return dict(
        requested=len(m["slots"]),
        accepted=len(result),
        complete=len(result) == len(m["slots"]),
        quality_tiers=TIERS,
        rows=result,
    )


def root_hashes(root):
    return {
        name: file_hash(root / name)
        for name in ("dataset_manifest.json", "splits.json", "validation.json")
    }


def validate(root, *, allow_partial=False):
    root = Path(root)
    m = read_json(root / "dataset_manifest.json")
    check_state(root, m, m["config"], m["pilot"])
    result = audit(root, m)
    expected = "complete" if result["complete"] else "incomplete"
    if m["status"] != expected or any(
        a["status"] == "running" for s in m["slots"] for a in s["attempts"]
    ):
        raise ValueError("capture status and committed attempts disagree")
    if not result["complete"] and not allow_partial:
        raise ValueError(f"incomplete dataset: {result['accepted']}/{result['requested']} accepted")
    if not equivalent(result, read_json(root / "validation.json")):
        raise ValueError("validation report differs from recounted files")
    if root_hashes(root) != read_json(root / "dataset.sha256.json"):
        raise ValueError("root metadata hashes differ")
    return result


def failure_path(case):
    return f"failed/{case['scene_id']}/attempt_{case['attempt']:02d}"


def archive_failure(root, a, status, reason):
    case = a["case"]
    old = checked_path(root, case["path"])
    failed = checked_path(root, failure_path(case))
    failed.parent.mkdir(parents=True, exist_ok=True)
    if old.exists():
        old.rename(failed)
    failed.mkdir(exist_ok=True)
    atomic_json(
        failed / "failure.json",
        dict(status=status, reason=reason, case=case, recorded_path_prefix=case["path"]),
    )
    a.update(status=status, error=reason, path=failure_path(case), files=files(failed))


def collect(root, c, pilot, state, boxes, carla, world, resume=False):
    root = Path(root).resolve()
    if resume and not (root / "dataset_manifest.json").is_file():
        raise ValueError("resume needs an existing multicar manifest")
    if (
        resume
        and read_json(root / "dataset_manifest.json").get("schema") != "multicar_descent_orbit_v1"
    ):
        raise ValueError("resume needs a multicar dataset")
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    manifest = root / "dataset_manifest.json"
    with capture_lock(root):
        prior_hashes = set()
        if resume:
            m = read_json(manifest)
            check_state(root, m, c, pilot)
            if m["preflight"] != state:
                raise ValueError("map inventory or preflight plan changed")
            previous = audit(root, m, prior_hashes)
            if m["status"] == "complete":
                if not previous["complete"] or not equivalent(
                    previous, read_json(root / "validation.json")
                ):
                    raise ValueError("completed validation report differs")
                if (root / "dataset.sha256.json").exists():
                    if root_hashes(root) != read_json(root / "dataset.sha256.json"):
                        raise ValueError("root metadata hashes differ")
                else:
                    # A crash between manifest publication and sealing can be recovered after audit.
                    atomic_json(root / "dataset.sha256.json", root_hashes(root))
                return previous
        else:
            groups = state["backgrounds"]
            m = dict(
                schema=c["schema"],
                mode="multicar_descent_orbit",
                started_utc=now(),
                status="incomplete",
                config=c,
                config_sha256=digest(c),
                sources=sources(),
                pilot=pilot,
                preflight=state,
                cases=[],
                slots=[dict(scene_id=g["scene_id"], attempts=[]) for g in groups],
            )
            atomic_json(root / "splits.json", {g["group"]: g["split"] for g in groups})
            atomic_json(manifest, m)
        slot_order = {s["scene_id"]: i for i, s in enumerate(m["slots"])}
        current_sources = sources()
        for slot, g, mix in zip(m["slots"], state["backgrounds"], mixtures(c, pilot), strict=True):
            attempts = slot["attempts"]
            if attempts and attempts[-1]["status"] == "accepted":
                continue
            if attempts and attempts[-1]["status"] == "running":
                archive_failure(root, attempts[-1], "interrupted", "process ended before commit")
                atomic_json(manifest, m)
            while sum(a["status"] == "rejected" for a in attempts) < c["layout"]["max_attempts"]:
                preflight(world, c["map"])
                case = make_case(c, mix, g, len(attempts) + 1)
                a = dict(status="running", case=case)
                if m["sources"] != current_sources:
                    a["sources"] = current_sources
                attempts.append(a)
                atomic_json(manifest, m)
                print(f"[capture] {case['path']} ({case['mixture']})", flush=True)
                try:
                    capture_attempt(carla, world, c, root, case, boxes)
                    _, captured_hashes = validate_scene(root, case, c)
                    if captured_hashes & prior_hashes:
                        raise ValueError("source RGB reused across scenes")
                except (KeyboardInterrupt, SystemExit, Exception) as exc:
                    interrupted = not isinstance(exc, Exception)
                    scene = root / case["path"] / "scene.json"
                    cleanup = scene.is_file() and read_json(scene).get("cleanup_errors")
                    archive_failure(
                        root,
                        a,
                        "interrupted" if interrupted else "rejected",
                        f"{type(exc).__name__}: {exc}",
                    )
                    atomic_json(manifest, m)
                    if (
                        interrupted
                        or cleanup
                        or isinstance(exc, OSError)
                        and not isinstance(exc, TimeoutError)
                    ):
                        raise
                    preflight(world, c["map"])
                    print(f"[rejected] {a['path']} {exc}", flush=True)
                    continue
                a.update(status="accepted", files=files(root / case["path"]))
                prior_hashes.update(captured_hashes)
                m["cases"].append(case)
                m["cases"].sort(key=lambda saved: slot_order[saved["scene_id"]])
                atomic_json(manifest, m)
                break
        result = audit(root, m)
        m["status"] = "complete" if result["complete"] else "incomplete"
        atomic_json(root / "validation.json", result)
        atomic_json(manifest, m)
        atomic_json(root / "dataset.sha256.json", root_hashes(root))
        return result
