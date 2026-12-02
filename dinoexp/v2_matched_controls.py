"""Fixed-daylight visibility evidence shared by town regression, Pilot capture and replay."""

import numpy as np

from capture import as_transform
from .core import pose_matches, pose_values, camera_pose_matches
from .dense_capture import occlusion_probe_pose
from .multiscene_capture import atomic_json
from .search_capture import save_png
from .search_episodes import instance_labels
from .v2_render_checks import visibility


PROTOCOL = "fixed_daylight_matched_p85_v1"
SHOTS = ("static_start", "static_1", "static_2", "before", "empty", "empty_repeat", "restored")
MAX_ATTEMPTS = 3
CONTROL_WARMUP = 3


def overlap(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def assess(rgb, masks, shots, source, mask, cfg, actor_pose, restored_pose, camera):
    frames = [shots[k]["frames"] for k in SHOTS]
    timeline = [t for burst in frames for t in burst]
    if any(len(b) != 5 for b in frames) or timeline != sorted(set(timeline)):
        raise ValueError("invalid control burst chronology")
    if not all(camera_pose_matches(shots[k]["camera_pose"], camera) for k in SHOTS):
        raise ValueError("control camera moved")
    elapsed = [frames[i + 3][2] - frames[i][2] for i in (0, 3)]
    static_iou = min(overlap(mask, masks[k]) for k in SHOTS[:4])
    restored_iou = overlap(mask, masks["restored"])
    geometry = (
        static_iou >= 0.99
        and restored_iou >= 0.99
        and not (masks["empty"].any() or masks["empty_repeat"].any())
        and pose_matches(restored_pose, actor_pose)
    )
    keep, qa = visibility(
        rgb["before"],
        rgb["empty"],
        rgb["restored"],
        rgb["empty_repeat"],
        mask,
        cfg,
        source=source,
        stationary=(rgb["static_start"], rgb["before"]),
    )
    cadence = abs(elapsed[0] - elapsed[1]) <= 3
    qa.update(
        static_ticks=elapsed[0],
        removal_ticks=elapsed[1],
        static_iou=static_iou,
        restore_iou=restored_iou,
        geometry_ok=bool(geometry),
        cadence_ok=cadence,
    )
    if not geometry or not cadence:
        keep = np.zeros_like(mask)
        qa.update(status="inconclusive", reason="geometry or control cadence mismatch")
    return keep, qa


def retryable(qa):
    return qa["geometry_ok"] and qa["cadence_ok"] and qa.get("static_p95", 0) > 15


def capture_controls(
    carla, photo, camera, uid, actor, transform, mapping, source, mask, cfg, folder, root
):
    """Archive every attempt before retrying. Only this vehicle is remeasured."""
    expected_pose = list(pose_values(transform))
    hidden = as_transform(carla, occlusion_probe_pose(expected_pose, camera))

    def capture_attempt(attempt):
        directory = folder / f"{uid.split(':')[-1]}_control_{attempt + 1}"
        directory.mkdir()
        shots, rgb, masks = {}, {}, {}

        def take(name):
            image, raw, meta = photo(
                camera, directory.name + "_" + name, warmup_ticks=CONTROL_WARMUP
            )
            target = instance_labels(raw, {uid: mapping[uid]}, [])[0][uid]
            rgb[name], masks[name] = image, target
            shots[name] = dict(
                rgb=save_png(root, directory / (name + ".png"), image),
                mask=save_png(root, directory / (name + "_mask.png"), target.astype("uint8") * 255),
                frames=meta["burst_frames"],
                camera_pose=meta["rgb"]["pose"],
            )
            atomic_json(directory / "shots.json", shots)

        for name in SHOTS[:4]:
            take(name)
        try:
            actor.set_transform(hidden)
            take("empty")
            take("empty_repeat")
        finally:
            actor.set_transform(transform)
        take("restored")
        restored_pose = list(pose_values(actor.get_transform()))
        keep, qa = assess(
            rgb, masks, shots, source, mask, cfg, expected_pose, restored_pose, camera
        )
        evidence = dict(
            attempt=attempt + 1,
            uid=uid,
            shots=shots,
            expected_pose=expected_pose,
            restored_pose=restored_pose,
            audit=qa,
            confirmed=save_png(root, directory / "confirmed.png", keep.astype("uint8") * 255),
        )
        atomic_json(directory / "result.json", evidence)
        return keep, qa, evidence

    attempts = []
    for attempt in range(MAX_ATTEMPTS):
        keep, qa, evidence = capture_attempt(attempt)
        attempts.append(evidence)
        if not retryable(qa):
            break
    return keep, qa, attempts


def replay_controls(attempts, asset, source, mask, cfg, actor_pose, camera, uid, *, source_frame):
    if not 1 <= len(attempts) <= MAX_ATTEMPTS:
        raise ValueError("invalid control attempt count")
    last_frame = source_frame
    for i, attempt in enumerate(attempts, 1):
        shots = attempt["shots"]
        if (
            attempt["attempt"] != i
            or attempt["uid"] != uid
            or set(shots) != set(SHOTS)
            or not np.array_equal(actor_pose, attempt["expected_pose"])
        ):
            raise ValueError("control attempt identity mismatch")
        if shots["static_start"]["frames"][0] <= last_frame:
            raise ValueError("reused control burst")
        rgb = {k: asset(s["rgb"]) for k, s in shots.items()}
        masks = {k: asset(s["mask"]) > 0 for k, s in shots.items()}
        keep, qa = assess(
            rgb, masks, shots, source, mask, cfg, actor_pose, attempt["restored_pose"], camera
        )
        if qa != attempt["audit"] or not np.array_equal(keep, asset(attempt["confirmed"]) > 0):
            raise ValueError("saved control result differs from its images")
        needs_next = retryable(qa) and i < MAX_ATTEMPTS
        if (i < len(attempts)) != needs_next:
            raise ValueError("invalid static-only retry history")
        last_frame = shots["restored"]["frames"][-1]
    return keep, qa
