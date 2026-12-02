"""Independent single-point and 3+3 acquisitions at the original scene_07 camera poses."""

import shutil
import numpy as np
from PIL import Image

from .local_pairs import sha256
from .core import camera_pose_matches, pose_matches
from .multiscene_capture import atomic_json, read_json
from .search_capture import save_png
from .search_episodes import instance_labels
from .v2_matched_controls import capture_controls, replay_controls, overlap
from .v2_probe import session, frozen, calibrated_instances, rescale_patch, crop
from .v2_render_checks import contact_sheet


GATE_WIDTHS = {"city_single_C": 1024, "city_1024": 1024, "city_1536": 1536}


def cases(name, spec):
    regression = spec["regression"]
    reviewed = {f + "/" + label for f, label in regression["positive"]}
    if (
        len(reviewed) != 3
        or len(regression["positive"]) != 3
        or reviewed != set(regression["occluder_patches_xyxy"])
        or len(regression["negative"]) != 3
        or len({tuple(r) for r in regression["positive"] + regression["negative"]}) != 6
        or ["orbit_000", "C"] not in regression["negative"]
    ):
        raise ValueError("expected three reviewed occluder patches and three clean controls")
    if name == "city_single_C":
        return [("orbit_000", "C", "passed")]
    return [
        (f, c, status)
        for group, status in (("positive", "rejected"), ("negative", "passed"))
        for f, c in spec["regression"][group]
    ]


def grade(historical, raw, keep, qa, expected, patch):
    original = Image.fromarray(historical)
    size = (raw.shape[1], raw.shape[0])
    aligned = np.asarray(original.resize(size, Image.Resampling.NEAREST)) > 0
    iou = overlap(raw, aligned)
    result = dict(archive_iou=iou, passed=iou >= 0.97 and qa["status"] == expected)
    if patch is not None:
        x, y, X, Y = rescale_patch(patch, original.size, size)
        area = raw[y:Y, x:X]
        good = area.size == (Y - y) * (X - x) and area.size > 0 and area.mean() >= 0.95
        residual = float(keep[y:Y, x:X].mean()) if area.size else None
        result.update(
            patch_xyxy=[x, y, X, Y],
            residual=residual,
            passed=bool(result["passed"] and good and residual <= 0.05),
        )
    return result


def capture_gate(name, carla, world, cfg, spec, archive, original_frames, root):
    directory = root / name
    directory.mkdir()
    rows, cards = [], []
    with session(carla, world, cfg, directory) as (owned, sensors, photo):
        geometry = {}
        for uid, car in archive["objects"].items():
            bp = world.get_blueprint_library().find(car["blueprint"])
            bp.set_attribute("color", car["color"])
            geometry[uid] = frozen(carla, world, owned, bp, car["pose"])
        center = np.mean([item[2] for item in geometry.values()], axis=0)
        mapping = calibrated_instances(
            world,
            carla,
            sensors,
            photo,
            center,
            archive["case"]["anchor"]["pose"],
            geometry,
            cfg,
            directory,
        )
        for frame, label, expected in cases(name, spec):
            uid = spec["regression"]["scene"] + ":" + label
            original = original_frames[frame]
            pose = original["camera_pose"]
            alias = frame + "_" + label
            folder = directory / alias
            folder.mkdir()
            _, raw_image, meta = photo(pose, alias)
            source = photo.last_rgb
            raw = instance_labels(raw_image, mapping, [])[0][uid]
            source_files = {
                "source": save_png(root, folder / "source.png", source),
                "mask": save_png(root, folder / "raw_mask.png", raw.astype("uint8") * 255),
            }
            historical = original["objects"][uid]["mask"]
            dest = folder / "v1_mask.png"
            shutil.copyfile(historical["absolute"], dest)
            if sha256(dest) != historical["sha256"]:
                raise ValueError("historical city mask changed")
            with Image.open(dest) as im:
                old_mask = np.asarray(im.convert("L"))
            actor, tf, *_ = geometry[uid]
            keep, qa, attempts = capture_controls(
                carla,
                photo,
                pose,
                uid,
                actor,
                tf,
                mapping,
                source,
                raw,
                spec["visibility"],
                folder,
                root,
            )
            patch = spec["regression"]["occluder_patches_xyxy"].get(frame + "/" + label)
            verdict = grade(old_mask, raw, keep, qa, expected, patch)
            row = dict(
                frame=frame,
                label=label,
                uid=uid,
                expected=expected,
                camera=pose,
                actor_pose=list(attempts[0]["expected_pose"]),
                v1_rgb_sha256=original["rgb_sha256"],
                source_frame=meta["rgb"]["frame"],
                historical=dict(
                    path=dest.relative_to(root).as_posix(), sha256=historical["sha256"]
                ),
                **source_files,
                attempts=attempts,
                retry_count=len(attempts) - 1,
                audit=qa,
                **verdict,
            )
            rows.append(row)
            atomic_json(directory / "cases.json", dict(complete=False, passed=False, cases=rows))
            overlay = source.copy()
            overlay[raw & ~keep] = [255, 40, 170]
            for tag, image in (("RGB", source), ("unsupported", overlay)):
                cards.append(
                    (f"{alias} {tag} {qa['status']}", crop(image, raw) if raw.any() else image)
                )
            contact_sheet(directory / "comparison.jpg", cards)
            print(
                f"{name}/{alias} {qa['status']} attempts={len(attempts)} "
                f"static/empty/restore={qa.get('static_p95')}/{qa.get('empty_p95')}/{qa.get('restore_p85')} "
                f"passed={verdict['passed']}",
                flush=True,
            )
    report = dict(complete=True, passed=all(r["passed"] for r in rows), cases=rows)
    atomic_json(directory / "cases.json", report)
    return report


def audit_gate(root, name, spec, asset):
    report = read_json(root / name / "cases.json")
    archive = {(r["frame"], r["label"]): r for r in read_json(root / "archive_audit.json")["cases"]}
    expected = cases(name, spec)
    if not report["complete"] or not report["passed"] or len(report["cases"]) != len(expected):
        raise ValueError(f"{name}: city gate incomplete or failed")
    previous_end = -1
    if name != "city_single_C":
        previous_name = "city_single_C" if name == "city_1024" else "city_1024"
        prior = read_json(root / previous_name / "cases.json")["cases"][-1]
        previous_end = prior["attempts"][-1]["shots"]["restored"]["frames"][-1]
    for row, (frame, label, status) in zip(report["cases"], expected, strict=True):
        uid = spec["regression"]["scene"] + ":" + label
        proof = archive[frame, label]
        if (
            (row["frame"], row["label"], row["expected"], row["uid"]) != (frame, label, status, uid)
            or row["historical"]["sha256"] != proof["mask_sha256"]
            or row["v1_rgb_sha256"] != proof["rgb_sha256"]
            or not pose_matches(row["actor_pose"], proof["actor_pose"])
            or not camera_pose_matches(row["camera"], proof["camera_pose"])
            or row["source_frame"] <= previous_end
            or row["retry_count"] != len(row["attempts"]) - 1
        ):
            raise ValueError("incorrect city reference")
        source, raw = asset(row["source"]), asset(row["mask"]) > 0
        if raw.shape != (GATE_WIDTHS[name] * 3 // 4, GATE_WIDTHS[name]):
            raise ValueError("incorrect city gate resolution")
        keep, qa = replay_controls(
            row["attempts"],
            asset,
            source,
            raw,
            spec["visibility"],
            row["actor_pose"],
            row["camera"],
            uid,
            source_frame=row["source_frame"],
        )
        result = grade(
            asset(row["historical"]),
            raw,
            keep,
            qa,
            status,
            spec["regression"]["occluder_patches_xyxy"].get(frame + "/" + label),
        )
        previous_end = row["attempts"][-1]["shots"]["restored"]["frames"][-1]
        if (
            qa != row["audit"]
            or not result["passed"]
            or any(row[k] != v for k, v in result.items())
        ):
            raise ValueError(f"{name}/{frame}/{label}: city verdict differs")
