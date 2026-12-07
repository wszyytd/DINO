from types import SimpleNamespace

import numpy as np
import pytest

from dinoexp.confirm_cal_report import _compare_departures, _local_confirmations
from dinoexp.dispersed_board import Menu
from dinoexp.dispersed_evidence import Elimination
from dinoexp.online_stopping_rules import Gate


class FakeBook:
    def __init__(self):
        self.reveals = []

    def read(self, kept, q, paths):
        first = paths[0][-1]
        assert paths[1:] == ((0,), (0,))
        # At 1 the correct target is identified; 2 is terminal by shortlist;
        # 3 and 4 need more evidence. A second look at 2 would spuriously
        # appear to solve the case if a terminal A shortlist were ignored.
        score = [0.94, 0.70, 0.67, 0.61][first - 1]
        return (
            np.array([score, 0.41, 0.41]),
            np.array([20.0, 10.0 if first == 2 else 120.0, 120.0]),
            np.ones(3, dtype=bool),
        )

    def node(self, car, path):
        self.reveals.append((car, path))
        assert car == 0 and path[1] == 3
        return None, None, np.array([0.91]), np.array([30.0])


def test_oracle_absorbs_and_counts_unique_look_suffixes():
    gate = Gate("C", 0.85, 0.0, 60.0, 0.55, 45.0)
    first = np.array([0, 1, 2, 0, 1, 2], int)
    last = np.array([0, 1, 2, 3, 3, 3], int)
    menu = Menu(
        first,
        last,
        np.array([False] * 3 + [True] * 3),
        np.array([5.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        np.ones(6),
    )
    book = FakeBook()
    cases = SimpleNamespace(kept=(0, 1, 2), q=0, goal=0)
    result = _local_confirmations(
        SimpleNamespace(book=book), cases, ((0,),) * 3, menu, gate, Elimination(45.0, 0.50, 0.15)
    )
    assert result == [0, 5]
    assert book.reveals == [(0, (0, 3, 4))]


def test_departures_keep_paired_realized_and_matched_prefix_separate():
    cf = dict(
        scene="scene_01",
        query="q",
        gallery="present3",
        target="B",
        departure_prefix="B@1,B@3",
        hard_post_m=125.0,
        hard_actual_m=162.0,
    )
    base = dict(
        scene="scene_01",
        query="q",
        gallery="present3",
        method="wm_2step_soft_near_first",
        kind="confirm",
        outcome="correct_deliver",
        meters=90.0,
        post_m=52.0,
    )
    hard = [dict(cf, layout=i) for i in range(3)]
    soft = [
        dict(base, layout=0, route="B@1,B@3,B@2"),
        dict(base, layout=1, route="B@7,B@8"),
        dict(base, layout=2, route="B@1,B@3,C@1,B@5"),
    ]
    output = _compare_departures(hard, soft)
    assert [r["same_departure_prefix"] for r in output] == [True, False, True]
    assert [r["soft_local_confirm"] for r in output] == [True, True, False]
    assert [r["soft_local_confirm_from_prefix_in_2"] for r in output] == [True, False, False]
    assert all(r["soft_post_saved_m"] == pytest.approx(73.0) for r in output)
