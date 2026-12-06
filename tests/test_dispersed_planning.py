from argparse import Namespace
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from dinoexp.active_view_replay import Archive
from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import Board, LAYOUTS
from dinoexp.dispersed_evidence import Elimination, Public, classify, decision
from dinoexp.dispersed_policy import choose, path_inputs, GOOD, BAD, PENDING, OTHER
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_report import METHODS, measure, pairs, report
from dinoexp.dispersed_training import (
    SETTINGS,
    batch_result,
    gather,
    grade,
    training_only,
    dataset,
    ValueHead,
    ranking,
)
from dinoexp.online_stopping_rules import Gate
from dinoexp.osnet_slot_memory import unit_rows
from run_experiment8_dispersed_planning import evaluate_task, preflight, select_settings

FROZEN = Gate("C", 0.85, 0.0, 60.0, 0.55, 45.0)
ELIM = Elimination(45.0, 0.45, 0.2)


def fixture(name="scene_03"):
    rng = np.random.default_rng(80)
    angle = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    xyz = np.vstack(
        (
            np.column_stack((np.zeros(7), np.zeros(7), np.linspace(24, 6, 7))),
            np.column_stack((12 * np.cos(angle), 12 * np.sin(angle), np.full(18, 4.0))),
        )
    )
    centers = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    offsets = xyz[None, 1:] - centers[:, None]
    world = unit_rows(xyz[:, None] - centers)
    frames = [f"descent_{i:03d}" for i in range(7)] + [f"orbit_{i:03d}" for i in range(18)]
    keys = []
    features = {}
    directions = {}
    obs = []
    for f, fr in enumerate(frames):
        row = []
        for c, label in enumerate("ABCD"):
            k = f"{fr}/{name}:{label}"
            features[k] = unit_rows(rng.normal(size=16)).astype("f")
            directions[k] = world[f, c]
            row.append((c, k, 1.0))
        obs.append(row)
    for c, label in enumerate("ABCD"):
        k = f"probe_000/{name}:{label}"
        keys.append(k)
        features[k] = unit_rows(rng.normal(size=16)).astype("f")
        directions[k] = world[9, c]
    a = Archive(
        frames,
        list("ABCD"),
        keys,
        np.arange(4),
        xyz,
        world,
        None,
        obs,
        features,
        {"uniform": directions},
        dict(view_merge_degrees=22.5),
    )
    return a, offsets


def test_balanced_permutations_fixed_entry_and_all_local_actions():
    _, offsets = fixture()
    assert len(set(LAYOUTS)) == 24
    assert [sum(layout[0] == i for layout in LAYOUTS) for i in range(4)] == [6] * 4
    assert [sum((p[0] ^ p[1]) == rel for p in LAYOUTS) for rel in (1, 2, 3)] == [8] * 3
    b = Board(offsets, LAYOUTS[0])
    m = b.menu([], 300)
    initial = m.first[~m.two]
    assert np.array_equal(initial, b.landing[4])
    for c, sign in [(0, 1), (1, -1)]:
        d = offsets[c, 6:]
        port = np.array([0.0, sign * np.median(np.linalg.norm(d[:, :2], axis=1)), 4.0])
        j = np.linalg.norm(d - port, axis=1).argmin()
        assert initial[c] == c * 24 + 6 + j
        assert m.first_m[c] == pytest.approx(30 + np.linalg.norm(d[j] - port))
    first = int(initial[0])
    second = int(b.landing[0, 1])
    m = b.menu([first], 300)
    assert len(m.first[~m.two & (b.car[m.first] == 0)]) == 23
    assert second in m.first
    assert any(
        (a == second and b.car[z] == 0 and two)
        for a, z, two in zip(m.first, m.last, m.two, strict=True)
    )
    assert not ((m.first == m.last) & m.two).any()
    returned = b.menu([first, second], 300)
    assert set(returned.first[~returned.two] // 24) == set(range(4))
    assert b.cost[first, second] >= 60 and b.cost[first, second] == pytest.approx(
        b.cost[second, first]
    )


def test_empty_transit_and_single_car_reveal(monkeypatch):
    a, offset = fixture()

    class Audit(dict):
        def __init__(self, values):
            super().__init__(values)
            self.read = []

        def __getitem__(self, k):
            self.read.append(k)
            return super().__getitem__(k)

    fs = Audit(a.features)
    sim = Replay("scene_03", replace(a, features=fs), offset)
    case = next(sim.cases([0]))
    gate = Gate("C", 1.01, 0.0, 60.0, -1.1, 0.0)
    elim = Elimination(0.0, -2.0, 3.0)
    monkeypatch.setattr("dinoexp.dispersed_replay.BUDGET", 18.0)
    row = sim.episode(case, "nearest_patrol", gate, elim, None, None)
    assert row["meters"] == 18 and row["step"] == 1 and row["route"] == ""
    assert row["crosses"] == 0 and row["entries"] == [] and row["unfinished_m"] == 18
    assert all(k.startswith(("descent_000", "probe_")) for k in fs.read)
    b = sim.board(case.kept, 0)
    m = b.menu([], 300.0)
    monkeypatch.setattr("dinoexp.dispersed_replay.BUDGET", float(m.first_m.min()) + 0.1)
    row = sim.episode(case, "nearest_patrol", gate, elim, None, None)
    c, f = row["entries"][0]
    assert row["step"] == 2 and len(row["entries"]) == 1
    assert set(k for k in fs.read if not k.startswith(("descent_000", "probe_"))) == {
        f"{a.frames[f]}/scene_03:{a.labels[c]}"
    }


def test_future_photos_and_labels_do_not_change_public_proposals():
    a, offset = fixture()
    other = replace(
        a,
        features={k: (-v if k.startswith("orbit_") else v) for k, v in a.features.items()},
        truth=a.truth[::-1],
        oracle_rays=-a.world_rays,
        directions={
            "uniform": {
                k: (-v if k.startswith("orbit_") else v) for k, v in a.directions["uniform"].items()
            }
        },
    )
    inputs = []
    for scene in (a, other):
        sim = Replay("scene_03", scene, offset)
        kept = (0, 1, 2, 3)
        pub = sim.book.public(kept, 0, ((0,),) * 4)
        inputs.append(path_inputs(pub, sim.board(kept, 0).menu([], 300.0)))
    for l, r in zip(*inputs, strict=True):
        np.testing.assert_array_equal(l, r)


def test_positive_margin_pending_vs_absent_and_confirm():
    with pytest.raises(ValueError):
        Elimination(45, 0.5, 0.0)

    def read(scores, angles, t=ELIM):
        return decision(
            np.array(scores, dtype="f"),
            np.array(angles, dtype=float),
            FROZEN,
            t,
            np.ones(len(scores), dtype=bool),
        )

    assert read([0.74, 0.739, 0.25], [25, 25, 25]) == ("shortlist", (0, 1))
    assert read([0.74, 0.3, 0.25], [25, 25, 25]) == ("shortlist", (0,))
    assert read([0.5, 0.49, 0.48], [50, 50, 50], Elimination(60.0, 0.54, 0.2))[0] == "continue"
    assert read([0.5, 0.49, 0.48], [20, 20, 20]) == ("absent", ())
    assert read([0.92, 0.6, 0.5], [20, 60, 80]) == ("confirm", (0,))
    assert classify("shortlist", (0,), -1) == "pending_absent"
    assert classify("shortlist", (0,), 1) == "wrong_shortlist"
    assert classify("confirm", (0,), -1) == "false_confirm"
    assert classify("absent", (), 1) == "false_absent"


def test_training_labels_match_scalar_decisions():
    rng = np.random.default_rng(7)
    reads = np.stack(
        (
            rng.uniform(0.25, 1.0, (100, 3)),
            rng.uniform(0.0, 100.0, (100, 3)),
            rng.integers(0, 2, (100, 3)),
        ),
        axis=1,
    )
    for goal in (-1, 0, 2):
        cl, _ = batch_result(reads, goal, FROZEN, ELIM)
        for i, (s, g, near) in enumerate(reads):
            k, ids = decision(s.astype("f"), g, FROZEN, ELIM, near)
            out = classify(k, ids, goal)
            expected = {
                "continue": OTHER,
                "correct_deliver": GOOD,
                "correct_absent": GOOD,
                "pending_absent": PENDING,
            }
            assert cl[i] == expected.get(out, BAD)


def test_geometry_can_leave_exhausted_local_coverage():
    _, offsets = fixture()
    board = Board(offsets[:3], (0, 1, 2))
    first = int(board.landing[3, 0])
    m = board.menu([first], 300.0)
    slots = np.zeros((3, 8, 3))
    slots[:, 0, :] = [0.0, 1.0, 0.0]
    rays = np.zeros((3, 25, 3))
    rays[:] = [0.0, 1.0, 0.0]
    rays[1] = [1.0, 0.0, 0.0]
    pub = Public(
        np.ones(3) * 0.5,
        np.ones(3) * 90,
        slots,
        rays,
        np.array([1.0, 0.0, 0.0]),
        np.array([2, 1, 1]),
        np.array([True, False, False]),
        np.array([True, False, False]),
    )
    for setting in (("linear", 0.15), ("ratio", 10.0)):
        assert board.car[choose("geometry_cross", m, pub, ELIM, setting, None)] == 1
        assert choose("near_first_geometry", m, pub, ELIM, setting, None) == choose(
            "geometry_cross", m, pub, ELIM, setting, None
        )


def test_exclusion_requires_the_candidates_own_revealed_photo():
    a, offsets = fixture()
    # First attempted local view of A is missing. A visit to B cannot qualify A.
    features = dict(a.features)
    del features["orbit_000/scene_03:A"]
    replay = Replay("scene_03", replace(a, features=features), offsets)
    kept = (0, 1, 2)
    scores = np.array([0.2, 0.74, 0.73], dtype="f")
    angles = np.array([20.0, 20.0, 20.0])
    for paths, expected in [
        (((0,), (0,), (0,)), [False, False, False]),
        (((0, 7), (0, 7), (0,)), [False, True, False]),
        (((0, 7, 8), (0, 7), (0,)), [True, True, False]),
        (((0, 8, 7), (0, 7), (0,)), [True, True, False]),
    ]:
        pub = replay.book.public(kept, 0, paths)
        np.testing.assert_array_equal(pub.near_observed, expected)
        np.testing.assert_array_equal(replay.book.read(kept, 0, paths)[2], expected)
        kind, ids = decision(scores, angles, FROZEN, ELIM, pub.near_observed)
        assert (kind, ids) == (("shortlist", (1, 2)) if expected[0] else ("continue", (1, 2, 0)))
    # Frozen rule C still has priority at zero metres.
    root = [False] * 3
    assert decision(np.array([0.92, 0.6, 0.5]), angles, FROZEN, ELIM, root) == ("confirm", (0,))
    assert decision(np.array([0.5, 0.49, 0.48]), angles, FROZEN, ELIM, root) == ("absent", ())


def test_near_first_filters_only_the_first_zone_and_keeps_near_ties():
    a, offsets = fixture()
    replay = Replay("scene_03", a, offsets)
    kept = (0, 1, 2)
    root = replay.book.public(kept, 0, ((0,),) * 3)
    # Local indices 0 and 2 are the two equally near zones; 1 is far.
    board = Board(offsets[:3], (1, 2, 0))
    menu = board.menu([], 300)
    near = np.isin(menu.first // 24, [0, 2])
    assert np.any(near & (menu.last // 24 == 1))
    slots = np.zeros_like(root.slots)
    slots[:, 0] = [0, 1, 0]
    for favoured in (0, 1, 2):
        rays = np.zeros_like(root.rays)
        rays[:] = [0, 1, 0]
        rays[favoured] = [1, 0, 0]
        state = replace(
            root,
            scores=np.zeros(3),
            slots=slots,
            gaps=np.full(3, 90.0),
            rays=rays,
            reference=np.array([1, 0, 0]),
        )
        setting = ("ratio", 10.0)
        full = choose("geometry_cross", menu, state, ELIM, setting, None)
        assert full // 24 == favoured
        restricted = choose("near_first_geometry", menu, state, ELIM, setting, None)
        assert restricted // 24 in (0, 2)
        assert restricted == choose("geometry_cross", menu.subset(near), state, ELIM, setting, None)
        if favoured in (0, 2):
            assert restricted == full


def test_train_guard_and_prefixes_not_multiplied_by_layout():
    a, offset = fixture()
    sim = Replay("scene_03", a, offset)
    train = list(sim.cases())
    assert len(train) == 12 and len({(c.q, c.gallery) for c in train}) == 12
    assert len(list(sim.cases(range(len(LAYOUTS))))) == 12 * 24
    logs = gather(sim)
    assert len(logs) == 12
    with pytest.raises(ValueError):
        gather(Replay("scene_07", a, offset))
    with pytest.raises(ValueError):
        training_only(logs, TRAIN)
    X, y, groups = dataset(logs, ["scene_03"], FROZEN, ELIM)
    assert X.shape[1] == 18
    assert len(groups) == len({(s, q, g, k) for s, q, g, k, n in groups})
    assert any(k > 1 for s, q, g, k, n in groups)
    v = ValueHead.fit(X, y, groups, 0.05)
    assert np.allclose(v.predict(X).sum(axis=1), 1.0) and ranking(v, (X, y, groups))


def test_paired_query_weighted_cost_and_pending():
    rows = []
    for i, m in enumerate(("geometry_cross", "value_predictor")):
        for layout in range(24):
            rows.append(
                dict(
                    scene="s",
                    query="q",
                    layout=layout,
                    method=m,
                    gallery="present3",
                    kind="shortlist",
                    outcome="correct_deliver" if i or layout else "wrong_shortlist",
                    miss_stage="" if i or layout else "after_entry",
                    meters=60.0,
                    crosses=1,
                )
            )
    a = measure(rows[:24])
    assert a["n_queries"] == 1 and a["capped_m"] == pytest.approx(70.0)
    assert a["correct_by_60m_eq"] == pytest.approx(23 / 24)
    assert a["miss_before_entry"] == a["wrong_shortlist_before_entry"] == 0
    assert a["miss_after_entry"] == a["wrong_shortlist_after_entry"] == 1
    assert pairs(rows) == pytest.approx((-10.0, 1, 0, 1))
    combined = rows + [
        dict(r, method="near_first_geometry", meters=55.0, outcome="correct_deliver", miss_stage="")
        for r in rows[:24]
    ]
    assert pairs(combined, "near_first_geometry") == pytest.approx((5.0, 0, 1, 1))
    with pytest.raises(ValueError, match="missing paired method"):
        pairs(combined[:-1], "near_first_geometry")
    with pytest.raises(ValueError):
        measure(rows[:23])
    absrows = [dict(r, gallery="absent3", outcome="pending_absent") for r in rows[:24]]
    assert (
        measure(absrows)["pending_absent_eq"] == 1 and measure(absrows)["false_confirm_rate"] == 0
    )
    assert grade(rows[:24] + absrows)["retention"] == pytest.approx(23 / 24)


def test_geo_ablations_share_a_jointly_qualified_distance_setting():
    grid = [
        (m, p)
        for m in ("geometry_cross", "near_first_geometry")
        for p in SETTINGS["geometry_cross"]
    ]
    stats = [
        dict(
            method=m,
            setting=p,
            eligible=True,
            retention=1.0,
            false_confirm_rate=0.0,
            delivery=1.0,
            capped_m=100.0,
        )
        for m, p in grid + [("nearest_patrol", None), ("value_predictor", ("ratio", 50.0))]
    ]
    stats[0]["capped_m"] = 10.0  # cheapest original geometry setting
    stats[4].update(eligible=False, retention=0.80)  # same setting fails near-first safety
    stats[1]["capped_m"] = 20.0
    stats[6]["capped_m"] = 5.0  # near-first alone would choose a different setting
    selected = select_settings(stats)
    assert (
        selected["geometry_cross"]["setting"]
        == selected["near_first_geometry"]["setting"]
        == stats[1]["setting"]
    )


def test_real_preflight():
    root = Path(__file__).resolve().parents[1]
    if not (root / "out/experiment8_v1_clean847_features/features.json").is_file():
        pytest.skip("frozen cache unavailable")
    a, o, _, mini, _, _ = preflight(
        Namespace(data=root / "data/multicar_descent_orbit_v1", out_root=root / "out")
    )
    assert len(mini) == 35 and sorted(len(a[s].queries) for s in ("scene_07", "scene_01")) == [
        68,
        69,
    ]
    assert all(x.shape == (4, 24, 3) for x in o.values())


def test_report_and_parallel_worker_with_paired_layouts(tmp_path):
    # Small fixed archive: every method stops at the root. Test artifact contracts,
    # process serialization and aggregation independently of policy quality.
    gate = Gate("C", -2.0, 0.0, 180.0, 0.55, 45.0)
    tasks = []
    settings = list(
        zip(METHODS, [None, ("linear", 0.02), ("linear", 0.02), ("ratio", 10.0)], strict=True)
    )
    model = ValueHead(np.zeros(18), np.ones(18), np.zeros((19, 5)))
    for s in ("scene_01", "scene_07"):
        a, offset = fixture(s)
        a = replace(
            a,
            queries=a.queries[:1],
            truth=a.truth[:1],
            oracle_rays=a.world_rays,
            directions={**a.directions, "truth": a.directions["uniform"]},
        )
        for head in ("uniform", "truth"):
            tasks.append((s, a, offset, head, gate, ELIM, settings, model, range(24), a))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [r for batch in pool.map(evaluate_task, tasks) for r in batch]
    mini = {"probe_000/scene_01:A"}
    report(
        tmp_path,
        rows,
        mini,
        [dict(scene="scene_03", penalty=0.05, win_rate=0.5, pairs=1)],
        dict(folds=[dict(held="scene_03")], eligible=True, penalty=0.05),
    )
    assert len(rows) == 2 * 2 * 24 * 3 * 4
    assert all(r["step"] == 1 and r["meters"] == 0.0 for r in rows)
    assert (tmp_path / "episodes.tsv.gz").is_file()
    assert (
        len((tmp_path / "mini35.tsv").read_text(encoding="utf8").splitlines()) == len(rows) // 2 + 1
    )
    with (tmp_path / "paired_queries.tsv").open(encoding="utf8", newline="") as f:
        paired = list(csv.DictReader(f, delimiter="\t"))
    assert len(paired) == 2 * 2 * 2
    assert all(
        float(r["value_minus_near_first_geometry_m"])
        == float(r["value_minus_geometry_cross_m"])
        == 0
        for r in paired
    )
    body = (tmp_path / "report.md").read_text(encoding="utf8")
    assert all(x in body for x in ("封顶均程差", "near_first_geometry", "已知问题复测", "进区后"))
