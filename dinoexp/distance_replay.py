"""First-stop replay and archived controls for the distance planning comparison."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .distance_planner import choose, slot_geometry
from .forecast_views import Photos, bank_read
from .online_stopping_replay import TWINS
from .online_stopping_report import outcomes
from .online_stopping_rules import ABSTAIN, Evidence, decide
from .two_step_fork_report import answer_name


class VisibleObservations:
    """Apply the gallery mask only when Photos reveals the selected station."""

    def __init__(self, observations, kept):
        self.observations = observations
        self.local = {global_id: i for i, global_id in enumerate(kept)}

    def __getitem__(self, frame):
        return [
            (self.local[c], k, quality)
            for c, k, quality in self.observations[frame]
            if c in self.local
        ]


def episode(scene, method, query, absent, truth, labels, leader, pred, frames, meters):
    twin = labels[truth] in TWINS[scene]
    missing = np.array([absent])
    trial = SimpleNamespace(
        truth=np.array([truth]), absent=missing, twin=np.array([twin]), scene=scene
    )
    return dict(
        scene=scene,
        method=method,
        query=query,
        gallery="absent" if absent else "present",
        truth=labels[truth],
        leader=labels[leader],
        twin=twin,
        twin_first=not absent and twin and leader != truth and labels[leader] in TWINS[scene],
        outcome=str(outcomes(trial, np.array([pred]))[0]),
        answer=answer_name(labels, pred),
        step=len(frames),
        meters=float(meters[-1]),
        route=",".join(frames),
        cumulative_m=",".join(format(v, ".12g") for v in meters),
    )


def archived(baseline, scene, method, gate, official):
    """Re-read raw scores under the frozen gate and verify every first decision."""
    rows = []
    with np.load(baseline / "raw" / f"{scene}_{method}.npz", allow_pickle=False) as z:
        scores, gaps = z["scores"][0], z["gap_degrees"][0]
        steps, pred = decide(Evidence.from_trace(SimpleNamespace(scores=scores, gaps=gaps)), gate)
        frames, routes, lengths = z["frames"], z["routes"][0], z["meters"][0]
        labels = z["labels"].tolist()
        for i, (q, truth, absent) in enumerate(
            zip(z["queries"], z["truth"], z["absent"], strict=True)
        ):
            k = steps[i]
            row = episode(
                scene,
                method,
                str(q),
                bool(absent),
                truth,
                labels,
                scores[i, 0].argmax(),
                pred[i],
                frames[routes[i, :k]],
                lengths[i, :k],
            )
            old = official[scene, method, 0, q, row["gallery"]]
            if (
                int(old["step"]) != k
                or old["outcome"] != row["outcome"]
                or old["answer"] != row["answer"]
                or old["frame"] != frames[routes[i, k - 1]]
                or not np.isclose(float(old["meters"]), row["meters"], rtol=0, atol=1e-8)
            ):
                raise ValueError(f"published baseline mismatch: {scene}/{method}/{q}")
            rows.append(row)
    return rows


def run_query(photos, idx, distances, merge_cos, gate, plan):
    """Reveal the current station, stop or choose one action, then discard the virtual beam."""
    state = None
    n = len(distances)
    visited = np.zeros(n, bool)
    route, cumulative = [], [0.0]
    frame = 0
    refs = photos.refs[idx : idx + 1]
    rays = photos.query_dirs[idx : idx + 1]
    while True:
        state = photos.reveal(state, frame)
        route.append(frame)
        visited[frame] = True
        read = [bank_read(bank, refs, rays) for bank in state.banks]
        scores, angles = np.stack(read, axis=-1)
        scores = scores.astype(np.float32)  # Same precision as the formal max_cosine trace.
        if len(route) == 1:
            leader = int(scores.argmax())
        evidence = Evidence.from_trace(SimpleNamespace(scores=scores[None], gaps=angles[None]))
        pred = int(decide(evidence, gate)[1][0])
        if pred != ABSTAIN or len(route) == n:
            return leader, pred, route, cumulative
        future = photos.public(state).proposals
        nxt = choose(
            plan,
            frame,
            np.flatnonzero(~visited),
            distances,
            future,
            slot_geometry(state.banks),
            rays[0],
            scores[0],
            merge_cos,
        )
        cumulative.append(cumulative[-1] + float(distances[frame, nxt]))
        frame = nxt


def replay_scene(name, scene, method, gate, plan):
    distances = np.linalg.norm(scene.xyz[:, None] - scene.xyz[None, :], axis=-1)
    merge_cos = np.cos(np.deg2rad(scene.config["view_merge_degrees"]))
    rows = []
    for omitted in [None, *range(len(scene.labels))]:
        targets = (
            np.arange(len(scene.queries))
            if omitted is None
            else np.flatnonzero(scene.truth == omitted)
        )
        if not len(targets):
            continue
        kept = [i for i in range(len(scene.labels)) if i != omitted]
        visible = replace(
            scene,
            truth=None,
            oracle_rays=None,
            directions={"uniform": scene.directions["uniform"]},
            queries=[scene.queries[i] for i in targets],
            labels=[scene.labels[c] for c in kept],
            world_rays=scene.world_rays[:, kept],
            observations=VisibleObservations(scene.observations, kept),
        )
        photos = Photos(visible, "uniform")
        for local, j in enumerate(targets):
            leader, pred, path, travel = run_query(photos, local, distances, merge_cos, gate, plan)
            rows.append(
                episode(
                    name,
                    method,
                    scene.queries[j],
                    omitted is not None,
                    scene.truth[j],
                    scene.labels,
                    kept[leader],
                    kept[pred] if pred >= 0 else pred,
                    [scene.frames[f] for f in path],
                    travel,
                )
            )
    return rows
