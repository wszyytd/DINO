from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from dinoexp.confirm_utility_oof import FourPlanner, GALLERIES
from dinoexp.confirm_validation import (
    ARCHIVED,
    FULL,
    NEAR,
    NEW,
    Q,
    PairedPlanner,
    case_key,
    frozen_inputs,
    index_rows,
    pooled_precision,
)
from dinoexp.confirm_validation_report import CASE, paired_query, stats_and_pairs, write_reports
from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import Menu
from run_experiment8_confirm_validation import CheckedPolicy


def precision_rows():
    rows = [
        dict(scene=s, query=f"ref{i}", gallery=g, layout=i % 24, correct=0, wrong=0)
        for s in TRAIN
        for i in range(72)
        for g in GALLERIES
    ]
    rows[0]["correct"] = 8472
    next(row for row in rows if row["gallery"] == "absent3")["wrong"] = 157
    return rows


def test_pooled_precision_includes_absent_mistakes():
    rows = precision_rows()
    counts = pooled_precision(reversed(rows))
    assert counts == dict(
        correct=8472, wrong=157, absent_wrong=157, total=8629, r=8472 / 8629, records=648
    )
    with pytest.raises(ValueError, match="duplicate"):
        pooled_precision(rows + [rows[-1]])
    rows[0]["scene"] = "scene_07"
    with pytest.raises(ValueError):
        pooled_precision(rows)


def test_sha_checked_before_model_load(tmp_path, monkeypatch):
    from dinoexp import confirm_validation as validation

    monkeypatch.setattr(validation, "HASHES", {"models.pt": "f" * 64})
    (tmp_path / "models.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        frozen_inputs(tmp_path)


def test_locked_scores_and_near_only_at_root(monkeypatch):
    observed = []

    def pick(self, method, task, menu, pub, state, paths):
        observed.append((method, menu.first.tolist()))
        return int(menu.first[-1])

    monkeypatch.setattr(FourPlanner, "pick", pick)
    planner = PairedPlanner(SimpleNamespace(setting=("ratio", 10.0)), None, None, None, 0.98)
    a = np.array([0, 24, 48])
    menu = Menu(
        a,
        a,
        np.zeros(3, bool),
        np.array([35, 31, 124]),
        np.array([35, 31, 124]),
        np.array([30.0, 30.0, 125.0]),
    )
    planner.pick(NEAR, "A", menu, None, None, ())
    planner.pick(FULL, "B", menu, None, None, ())
    planner.pick(Q, "B", menu, None, None, ())
    menu.start_zone_m = None
    planner.pick(NEAR, "A", menu, None, None, ())
    assert observed == [
        ("precision_full", [0, 24]),
        ("precision_full", [0, 24, 48]),
        ("q_ratio", [0, 24, 48]),
        ("precision_full", [0, 24, 48]),
    ]
    with pytest.raises(ValueError):
        planner.pick(Q, "A", menu, None, None, ())


def test_cuda_checked_policy_executes_identical_cpu_choice_even_at_a_tie():
    device = SimpleNamespace(pick=lambda *args: 32, gate=None, threshold=None)
    cpu = SimpleNamespace(pick=lambda *args: 31)
    p = CheckedPolicy(device, cpu)
    assert p.pick(FULL, "B", None, None, None, None) == 31
    assert (p.checked_actions, p.cpu_tie_breaks) == (1, 1)
    assert CheckedPolicy(device, None).pick(FULL, "B", None, None, None, None) == 32


def row(method, layout, gallery="present3", query=None):
    return dict(
        mode="pred/pred",
        scene=CASE[0],
        query=query or CASE[1],
        gallery=gallery,
        layout=layout,
        method=method,
        kind="continue",
        outcome="continue",
        meters=200.0,
        crosses=0,
        step=1,
        visible="A,B,C",
        candidates="",
        route="",
    )


@pytest.mark.parametrize("mutation", ["mode", "layout", "visible", "missing", "duplicate"])
def test_pairing_rejects_an_equal_size_but_different_experiment(mutation):
    r = row(Q, 0)
    expected = {case_key(r): r["visible"]}
    rows = [dict(r)]
    if mutation == "missing":
        rows.clear()
    elif mutation == "duplicate":
        rows *= 2
    else:
        rows[0][mutation] = {"mode": "true/true", "layout": 3, "visible": "A,D,C"}[mutation]
    with pytest.raises(ValueError):
        index_rows(rows, [Q], expected, "B")


def test_wins_losses_and_capped_savings_pair_on_keys():
    left = [row(Q, i) for i in range(24)]
    right = [row("wm_2step", i) for i in reversed(range(24))]
    left[0].update(kind="confirm", outcome="correct_deliver", meters=36.0)
    right[0].update(kind="confirm", outcome="correct_deliver", meters=60.0)
    (p,) = paired_query(
        "B", Q, "wm_2step", {case_key(r): r for r in left}, {case_key(r): r for r in right}
    )
    assert (p["gained"], p["lost"], p["correct_net"]) == (1, 1, 0)
    assert p["saved_capped_m"] == pytest.approx(1.0)
    assert p["saved_actual_m"] == pytest.approx(1.0)


def sample_indices():
    indices = {}
    for t, new in NEW.items():
        index = defaultdict(dict)
        for m in (*ARCHIVED[t], *new):
            for g in GALLERIES:
                for q in (CASE[1], "probe_001/scene_01:A"):
                    for i in range(24):
                        r = row(m, i, g, q)
                        if g == "absent3":
                            if t == "A":
                                r.update(
                                    kind="shortlist", outcome="pending_absent", candidates="A,C"
                                )
                            elif i == 0:
                                r.update(kind="confirm", outcome="false_confirm", candidates="A")
                        elif q == CASE[1] or i == 0:
                            good = q == CASE[1]
                            r.update(
                                kind="confirm",
                                outcome="correct_deliver" if good else "wrong_confirm",
                                candidates="B",
                                meters=50.0,
                            )
                        index[m][case_key(r)] = r
        indices[t] = index
    return indices


def test_macro_retention_delivery_and_absent_safety_have_separate_denominators(tmp_path):
    idx = sample_indices()
    mini, old = {CASE[1]}, {(CASE[0], CASE[1])}
    _, stats, _, _ = stats_and_pairs("A", idx["A"], mini, old)
    present = next(
        s for s in stats if (s["group"], s["gallery"], s["method"]) == ("all", "present3", FULL)
    )
    assert present["retention"] == pytest.approx(24 / 25)
    assert present["retention_query_macro"] == 0.5
    assert present["nonempty_rate"] == pytest.approx(25 / 48)
    assert present["correct_rate"] == 0.5
    assert present["capped_m"] == 175.0
    absent = next(
        s for s in stats if (s["group"], s["gallery"], s["method"]) == ("Mini35", "absent3", NEAR)
    )
    assert absent["pending_absent_n"] == 24 and absent["false_confirm_rate"] == 0
    assert absent["capped_m"] == 300 and absent["actual_m"] == 200
    write_reports(tmp_path, idx, mini, old)
    report = (tmp_path / "report.md").read_text(encoding="utf8")
    assert all(
        term in report for term in ("非盲测", "old14", "Mini35", "012B", "唯一确认", "两车短名单")
    )
    case = (tmp_path / "case_012b_layout16.tsv").read_text(encoding="utf8").splitlines()
    assert len(case) == 1 + 3 * sum(len(idx[t]) for t in NEW)
    for t in ("a", "b"):
        assert (tmp_path / f"paired_by_query_task_{t}.tsv.gz").is_file()
