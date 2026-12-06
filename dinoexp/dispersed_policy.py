"""One public two-reveal menu shared by both scorers."""

import numpy as np
from .active_view_replay import TEMPERATURE
from .distance_planner import projected_write, gaps
from .dispersed_board import STATIONS
from .dispersed_evidence import shortlist

MERGE = np.cos(np.deg2rad(22.5))
FEATURES = ("score", "lead", "gap", "views", "other_best", "ray_angle", "angle_gain")
# Semantic classes of a whole proposed suffix, absorbed at its first delivery.
GOOD, BAD, SHRINK, PENDING, OTHER = range(5)


def path_inputs(public, menu):
    """No archive, identities, layout or simulation costs are passed to the learned head."""
    s, g = public.scores, public.gaps
    a, b = menu.first, menu.last
    # Imaginary writes of each single action are shared across its possible continuations.
    nodes, inverse = np.unique(np.r_[a, b], return_inverse=True)
    ia, ib = inverse[: len(a)], inverse[len(a) :]
    car, frame = np.divmod(nodes, STATIONS)
    rays = public.rays[car, frame + 1]
    ang = np.rad2deg(np.arccos(np.clip(rays @ public.reference, -1, 1)))
    updated = projected_write(public.slots[car], rays, MERGE)
    gap1 = gaps(updated, public.reference)
    reduction = g[car] - gap1
    c1, c2 = car[ia], car[ib]
    same = menu.two & (c1 == c2)
    gap2 = gap1[ib].copy()
    if same.any():
        twice = projected_write(updated[ia[same]], rays[ib[same]], MERGE)
        gap2[same] = gaps(twice, public.reference)
    other = np.array([np.delete(s, c).max() for c in range(len(s))])
    token = np.column_stack(
        (s[car], s[car] - other[car], g[car], public.views[car], other[car], ang, reduction)
    )
    first, second = token[ia], token[ib].copy()
    second[same, 2] = gap1[ia[same]]
    second[same, 3] += 1
    second[:, 6] = second[:, 2] - gap2
    second[~menu.two] = 0
    # Reserve two columns for the calibrated live count and number of near candidates.
    X = np.column_stack((first, second, same, menu.two, np.zeros((len(a), 2))))
    w = np.exp((s - s.max()) / TEMPERATURE)
    w /= w.sum()
    gain = w[c1] * np.maximum(0, reduction[ia])
    gain[same] = w[c1[same]] * np.maximum(0, g[c1[same]] - gap2[same])
    different = menu.two & ~same
    gain[different] += w[c2[different]] * np.maximum(0, reduction[ib[different]])
    return X, gain


def fill_progress(X, scores, gaps_now, threshold, near_observed):
    X = X.copy()
    X[:, -2] = shortlist(scores, gaps_now, threshold, near_observed).sum()
    X[:, -1] = (gaps_now <= threshold.theta).sum()
    return X


def best_action(menu, value, setting):
    form, c = setting
    utility = value - c * menu.meters if form == "linear" else value / (menu.meters + c)
    # Ignore paths that add nothing when a strictly useful path exists.
    if np.any(value > 1e-9):
        utility = np.where(value > 1e-9, utility, -np.inf)
    idx = np.lexsort((menu.last, menu.first, menu.two, menu.meters, -utility))[0]
    return int(menu.first[idx])


def choose(method, menu, public, threshold, setting, model):
    if method == "nearest_patrol":
        singles = np.flatnonzero(~menu.two)
        # Visit the nearest new zone first when one remains affordable.
        unseen = ~public.entered[menu.first[singles] // STATIONS]
        if unseen.any():
            singles = singles[unseen]
        order = np.lexsort((menu.first[singles], menu.first_m[singles]))
        return int(menu.first[singles[order[0]]])
    if method == "near_first_geometry" and menu.start_zone_m is not None:
        zone_m = menu.start_zone_m[menu.first // STATIONS]
        menu = menu.subset(zone_m == zone_m.min())
    X, gain = path_inputs(public, menu)
    if method in ("geometry_cross", "near_first_geometry"):
        value = gain
    elif method == "value_predictor":
        prob = model.predict(
            fill_progress(X, public.scores, public.gaps, threshold, public.near_observed)
        )
        value = prob[:, GOOD] - 2 * prob[:, BAD] + 0.25 * prob[:, SHRINK]
    else:
        raise ValueError(method)
    return best_action(menu, value, setting)
