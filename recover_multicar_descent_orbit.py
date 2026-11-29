"""Fill missing multicar backgrounds in a separate collection, keeping verified scenes."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from capture_multicar_descent_orbit import ROOT
from dinoexp.core import checked_path, pose_values
from dinoexp.multicar_capture import inspect_world, local_boxes
from dinoexp.multicar_collection import (
    audit,
    check_state,
    collect,
    equivalent,
    failure_path,
    root_hashes,
    sources,
    validate,
)
from dinoexp.multicar_descent_orbit import rotation
from dinoexp.multiscene_capture import atomic_json, now, read_json
from dinoexp.search_episodes import digest


def score_site(pose, boxes, config):
    """Rank the parking footprint and sampled camera ring against local static obstacles."""
    radius = config["path"]["min_radius_m"]
    height = config["path"]["orbit_height_m"]
    parking_radius = config["layout"]["spacing_m"] / (
        2 * math.sin(math.pi / config["vehicle_count"])
    )
    angles = np.arange(12) * math.tau / 12
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    centers = (
        np.vstack(
            (
                np.c_[ring * parking_radius, np.ones(12)],
                np.c_[ring * radius, np.full(12, height)],
            )
        )
        + pose[:3]
    )
    nearest = np.full(len(centers), 30.0)
    for box in local_boxes(pose[:2], boxes, config["path"]["max_radius_m"] + 5):
        local = (centers - box["pose"][:3]) @ rotation(box["pose"])
        distances = np.linalg.norm(np.maximum(np.abs(local) - box["extent"], 0), axis=1)
        nearest = np.minimum(nearest, distances)
    return float(nearest.min()), float(nearest.mean())


def replace_sites(manifest, poses, boxes, used):
    groups = deepcopy(manifest["preflight"]["backgrounds"])
    accepted = {case["scene_id"] for case in manifest["cases"]}
    missing = [g for g in groups if g["scene_id"] not in accepted]
    config = manifest["config"]
    layout = config["layout"]
    fixed = [a["index"] for g in groups if g["scene_id"] in accepted for a in g["anchors"]]

    def separated(a, b):
        return math.dist(poses[a][:2], poses[b][:2]) >= layout["min_background_distance_m"]

    eligible = [
        i
        for i, p in enumerate(poses)
        if i not in used
        and all(map(math.isfinite, p))
        and max(abs(p[3]), abs(p[5])) <= layout["max_tilt_deg"]
        and all(separated(i, j) for j in fixed)
    ]
    eligible.sort(key=lambda i: score_site(poses[i], boxes, config), reverse=True)

    def choose(pool, count):
        if not count:
            return []
        for j in range(len(pool) - count + 1):
            first = pool[j]
            rest = choose([k for k in pool[j + 1 :] if separated(first, k)], count - 1)
            if rest is not None:
                return [first, *rest]
        return None

    primary = choose(eligible, len(missing))
    if primary is None:
        raise ValueError(
            f"cannot place {len(missing)} new backgrounds from {len(eligible)} unused eligible spawn points"
        )
    sets = [[i] for i in primary]
    for ids, group in zip(sets, missing, strict=True):
        for i in eligible:
            if len(ids) >= layout["max_attempts"]:
                break
            if (
                i not in ids
                and math.dist(poses[i][:2], poses[ids[0]][:2]) <= layout["alternate_radius_m"]
                and all(separated(i, j) for other in sets if other is not ids for j in other)
            ):
                ids.append(i)
        group.update(
            group=f"{config['map']}-spawn-{ids[0]}",
            anchors=[dict(index=i, pose=poses[i]) for i in ids],
        )
    return groups


def check_inventory(saved, live, poses):
    if any(saved[k] != live[k] for k in ("map", "versions", "spawn_count", "checked_blueprints")):
        raise ValueError("live CARLA inventory differs from the source collection")
    for group in saved["backgrounds"]:
        for a in group["anchors"]:
            i = a["index"]
            if not 0 <= i < len(poses) or not equivalent(a["pose"], poses[i]):
                raise ValueError(f"spawn point {i} has moved")


def prepare(source, output, manifest, live, poses, boxes, attempts):
    if output.exists() or source in output.parents or output in source.parents or attempts < 1:
        raise ValueError("use a new separate output directory and a positive attempt budget")
    if (source / ".capture.lock").exists():
        raise ValueError("source has a capture lock")
    seal = read_json(source / "dataset.sha256.json")
    print(f"Verifying source collection: {source}", flush=True)
    report = validate(source, allow_partial=True)
    if report["complete"]:
        raise ValueError("all source backgrounds are already complete")
    if manifest != read_json(source / "dataset_manifest.json"):
        raise ValueError("source manifest changed")
    check_inventory(manifest["preflight"], live, poses)
    accepted = {case["scene_id"] for case in manifest["cases"]}
    used = set(manifest.get("recovery", {}).get("excluded_spawn_points", []))
    used.update(
        a["case"]["anchor"]["index"]
        for s in manifest["slots"]
        for a in s["attempts"]
        if a["status"] == "rejected"
    )
    m = deepcopy(manifest)
    m["config"]["layout"]["max_attempts"] = attempts
    m["config_sha256"] = digest(m["config"])
    m["preflight"] = dict(live, backgrounds=replace_sites(m, poses, boxes, used))
    m.update(
        started_utc=now(),
        sources=sources(),
        recovery=dict(
            source_manifest_sha256=seal["dataset_manifest.json"],
            source_sources=manifest["sources"],
            retained=sorted(accepted),
            excluded_spawn_points=sorted(used),
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".multicar-prepare-") as temp:
        dest = Path(temp) / "dataset"
        dest.mkdir()
        for slot in m["slots"]:
            if slot["scene_id"] not in accepted:
                slot["attempts"] = []
                continue
            print(f"Copying retained scene {slot['scene_id']}", flush=True)
            for a in slot["attempts"]:
                case = a["case"]
                a.setdefault("sources", manifest["sources"])
                path = case["path"] if a["status"] == "accepted" else failure_path(case)
                shutil.copytree(checked_path(source, path), checked_path(dest, path))
        groups = m["preflight"]["backgrounds"]
        atomic_json(dest / "splits.json", {g["group"]: g["split"] for g in groups})
        check_state(dest, m, m["config"], m["pilot"])
        atomic_json(dest / "validation.json", audit(dest, m))
        atomic_json(dest / "dataset_manifest.json", m)
        atomic_json(dest / "dataset.sha256.json", root_hashes(dest))
        if root_hashes(source) != seal or (source / ".capture.lock").exists():
            raise ValueError("source changed during recovery preparation")
        dest.rename(output)
    return m


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "data" / "multicar_descent_orbit_v1"
    parser.add_argument("--source", type=Path, default=default)
    parser.add_argument(
        "--output", type=Path, default=default.with_name(default.name + "_recovery")
    )
    parser.add_argument(
        "--attempts", type=int, help="rejection budget per missing background (default 12)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue the already prepared output"
    )
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("source and output must be separate directories")
    m = read_json((output if args.resume else source) / "dataset_manifest.json")
    if args.resume:
        if "recovery" not in m or args.attempts is not None:
            parser.error("--resume uses the prepared recovery manifest and its existing budget")
    elif output.exists() or (args.attempts is not None and args.attempts < 1):
        parser.error("use a new output or --resume on a prepared recovery")
    import carla
    from capture import connect

    _, world, versions = connect(carla, m["config"]["capture"])
    live, boxes = inspect_world(carla, world, versions, m["config"], m["pilot"])
    poses = [list(pose_values(t)) for t in world.get_map().get_spawn_points()]
    if args.resume:
        check_inventory(m["preflight"], live, poses)
    else:
        m = prepare(source, output, m, live, poses, boxes, args.attempts or 12)
    print(f"Retained scenes: {m['recovery']['retained']}", flush=True)
    for g in m["preflight"]["backgrounds"]:
        if g["scene_id"] not in m["recovery"]["retained"]:
            print(
                f"{g['scene_id']} {g['split']} spawn candidates: {[a['index'] for a in g['anchors']]}",
                flush=True,
            )
    result = collect(
        output, m["config"], m["pilot"], m["preflight"], boxes, carla, world, resume=True
    )
    print(f"{output}: {result['accepted']}/{result['requested']} backgrounds accepted", flush=True)
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
