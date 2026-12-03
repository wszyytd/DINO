"""Offline candidate-weight controls on the published two-observation menu."""

from dataclasses import replace

import numpy as np

from .active_view_replay import TEMPERATURE
from .direction_protocol import TRAIN
from .forecast_models import forecasts
from .forecast_policy import Choice, best
from .forecast_results import selected
from .forecast_tail import candidate_weights, geometry_choices, weighted_angular_gain
from .forecast_views import (
    CandidateMask,
    Photos,
    decisions,
    galleries,
    read_state,
    revealed_outcomes,
)
from .online_stopping_rules import ABSTAIN
from .osnet_slot_memory import unit_rows
from .region_ab_data import read_json, sha


FLAT_GRID = (0.2, 0.4, 0.8)
OPEN = "weighted_gain"
CLOSED = "weighted_replan"


def train_directions(cache, direction_run, scenes):
    """The published JSON only includes validation rays. Apply that same head to training grids."""
    import torch
    from .view_heading import ViewHeading

    if set(scenes) != set(TRAIN):
        raise ValueError("direction inference for calibration requires only 03/04/05")
    checkpoint = direction_run / "uniform/last.pt"
    meta = read_json(direction_run / "run.json")
    if sha(checkpoint) != meta["heads"]["uniform"]["artifacts_sha256"]["last.pt"]:
        raise ValueError("uniform direction checkpoint changed")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ViewHeading(**payload["model_config"]).eval()
    model.load_state_dict(payload["model_state"])
    grid = np.load(cache / "dino_grid.npy", mmap_mode="r", allow_pickle=False)
    keys = read_json(cache / "features.json")["keys"]
    row = {key: i for i, key in enumerate(keys)}
    training = {}
    with torch.inference_mode():
        for name in TRAIN:
            scene = scenes[name]
            keys_here = sorted(scene.features)
            tensor = torch.from_numpy(grid[[row[k] for k in keys_here]]).float()
            vectors = unit_rows(
                torch.cat([model(batch) for batch in tensor.split(32)]).numpy().astype(float)
            )
            directions = dict(zip(keys_here, vectors, strict=True))
            training[name] = replace(scene, directions={**scene.directions, "uniform": directions})
    return training


def projected_gaps(state, public, paths):
    # A hypothetical write updates virtual slot centers only. No endpoint photo is read.
    return forecasts(state, public, paths, None, ("geometry",))["geometry"].gap


def open_choices(photos, root, menu, ep, temperatures, station_truth=None):
    pub = photos.public(root)
    if station_truth is not None:
        proposals = pub.proposals.copy()
        proposals[1:] = station_truth[1:]
        pub = replace(pub, proposals=proposals)
    starts = np.unique(menu.first)
    paths = [(a,) for a in starts] + menu.paths
    read = read_state(root, pub)
    return geometry_choices(
        menu, ep, *read, projected_gaps(root, pub, paths), temperatures=temperatures
    )


def replan_second(photos, root, menu, ep, gate, initial):
    """Lock the weighted joint first choice, then reveal just that endpoint for each live episode."""
    routes = initial.route.copy()
    root_live = decisions(read_state(root, photos.public(root)), ep, gate) == ABSTAIN
    first = menu.first[routes]
    updated_weights = np.full(ep.keep.shape, np.nan)
    for a in np.unique(first[root_live]):
        visiting = np.flatnonzero(root_live & (first == a))
        state = photos.reveal(root, a)
        pub = photos.public(state)
        read = read_state(state, pub)
        visited = CandidateMask(ep.query[visiting], ep.keep[visiting])
        live = visiting[decisions(read, visited, gate) == ABSTAIN]
        if not len(live):
            continue
        group = CandidateMask(ep.query[live], ep.keep[live])
        weights = candidate_weights(group, read[0], TEMPERATURE)
        updated_weights[live] = weights
        legal = np.flatnonzero(menu.first == a)
        seconds = menu.second[legal]
        gaps = projected_gaps(state, pub, [(b,) for b in seconds])
        values = weighted_angular_gain(group, read[1], gaps, weights)
        routes[live] = legal[best(values, menu.total_m[legal], seconds)]
    return Choice(routes, initial.route.copy(), initial.rank), updated_weights


def pick_temperature(rows):
    # All temperatures face the identical three galleries on every training query.
    # Prefer settings within the historical 2% error budget, then more correct answers.
    def key(temp):
        group = [r for r in rows if r["temperature"] == temp]
        wrong = sum(r["wrong"] for r in group)
        n = sum(r["n"] for r in group)
        return (
            max(0, 50 * wrong - n),
            -sum(r["correct"] for r in group),
            wrong,
            sum(r["meters_sum"] for r in group),
            temp,
        )

    return min(FLAT_GRID, key=key)


def calibrate(scenes, menus, gate):
    if set(scenes) != set(TRAIN) or set(menus) != set(TRAIN):
        raise ValueError("temperature selection requires exactly 03/04/05")
    rows = []
    for name in TRAIN:
        scene, menu = scenes[name], menus[name]
        photos = Photos(scene, "uniform")
        ep = galleries(scene.truth, len(scene.labels))
        visible = CandidateMask(ep.query, ep.keep)
        choices = open_choices(
            photos, photos.reveal(None, 0), menu, visible, {t: t for t in FLAT_GRID}
        )
        actual = revealed_outcomes(photos, menu, ep, gate)
        for t, ch in choices.items():
            answer, _, meters = selected(actual, menu, ch)
            rows.append(
                dict(
                    scene=name,
                    temperature=t,
                    n=len(answer),
                    correct=int((answer == ep.goal).sum()),
                    wrong=int(((answer != ABSTAIN) & (answer != ep.goal)).sum()),
                    meters_sum=float(meters.sum()),
                )
            )
    return pick_temperature(rows), rows
