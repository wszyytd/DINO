from types import SimpleNamespace

import numpy as np

from dinoexp.forecast_models import BINS, Forecast, tail_mass
from dinoexp.forecast_policy import utility
from dinoexp.forecast_tail import diagnose, geometry_choices, matched_pairs, rank_summary
from dinoexp.forecast_views import Menu, galleries
from dinoexp.online_stopping_rules import Gate


def test_tail_boundary_and_hidden_candidate():
    prob = np.zeros((1, 1, 4, len(BINS)))
    lo, edge = np.searchsorted(BINS, np.float32(0.85)) + np.array([-1, 0])
    prob[..., lo] = 0.6
    prob[..., edge] = 0.4
    np.testing.assert_allclose(tail_mass(prob, 0.85), 0.4)
    ep = galleries(np.array([0]), 4)
    f = Forecast(prob @ BINS, np.zeros((1, 1, 4)), np.zeros((1, 1, 4)), prob)
    gate = Gate("C", 0.85, 0, 60, 0.55, 45)
    original = utility(f, ep, gate, (0.2, 1), upper_tail=True)
    prob[:, :, 0] = 0
    prob[:, :, 0, -1] = 1
    changed = utility(f, ep, gate, (0.2, 1), upper_tail=True)
    assert changed[0, 0] > original[0, 0]
    assert changed[0, 1] == original[0, 1]


def test_root_weighting_and_matched_pair_endpoints():
    menu = Menu(
        [(1, 2), (2, 1), (1, 3)],
        np.array([1, 2, 1]),
        np.array([2, 1, 3]),
        np.array([11.0, 12.0, 11.0]),
        np.array([25.0, 26.0, 21.0]),
    )
    np.testing.assert_equal(matched_pairs(menu), ([0], [1]))
    ep = galleries(np.array([0]), 4)
    gap = np.full((5, 1, 4), 60.0)
    gap[2, :, 0] = 0
    gap[3, :, 1:3] = 0
    root = np.array([[0.95, 0.4, 0.4, 0.4]])
    choices = geometry_choices(menu, ep, root, np.full_like(root, 60.0), gap)
    assert choices["weighted_gain"].route.tolist()[:2] == [0, 1]
    assert choices["uniform_gain"].route[0] == 1
    # Both routes must be reachable. A prefix already stopped on route 1
    # cannot form a pair, even when its unused terminal read crosses.
    forecast = Forecast(
        np.repeat(root[None], 5, axis=0),
        gap * 0,
        gap,
        np.broadcast_to(np.eye(len(BINS))[0], (*gap.shape, len(BINS))),
    )
    readings = np.zeros((5, 2, 1, 4))
    readings[3, 0, 0, 0] = 1
    actual = SimpleNamespace(
        readings=readings,
        step=np.array([[3] * 3, [2] * 3, [3] * 3]),
        final=np.array([[-1] * 3, [0] * 3, [-1] * 3]),
    )
    scene = SimpleNamespace(truth=np.array([0]), queries=["q"], labels=list("ABCD"))
    ranks, _ = diagnose(scene, "scene_03", menu, ep, forecast, actual, 0.85)
    assert all(r["live_pairs"] == 0 and r["tail_win"] is None for r in ranks)
    actual.step[1] = 3
    ranks, _ = diagnose(scene, "scene_03", menu, ep, forecast, actual, 0.85)
    assert all(r["discordant_pairs"] == 1 and r["tail_win"] == 0.5 for r in ranks)
    assert all(r["informative"] == 1 for r in rank_summary(ranks))
