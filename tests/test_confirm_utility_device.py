from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dinoexp.confirm_utility_oof import METHODS, SETTING, rank_routes, route_terms
from dinoexp.confirm_utility_device import configure_replay
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_evidence import advance
from dinoexp.evidence_world_heads import Belief
from dinoexp.evidence_world_model import WorldModel
from dinoexp.evidence_world_data import Evaluator
from dinoexp.evidence_world_confirm_cal import Calibrator, FEATURES
from test_dispersed_planning import fixture, FROZEN, ELIM


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA hardware required"
            ),
        ),
    ],
)
def test_batched_replay_matches_host_terms_and_decisions(device):
    a, offsets = fixture()
    sim = Replay("scene_03", a, offsets)
    reader = Evaluator(sim)
    torch.manual_seed(18)
    models = SimpleNamespace(world=WorldModel().eval(), belief=Belief().eval(), setting=SETTING)
    accelerated = configure_replay(deepcopy(models), device, 128)
    rng = np.random.default_rng(734)
    nf = len(FEATURES)
    cal = Calibrator(
        np.zeros(nf, "f"),
        np.ones(nf, "f"),
        [rng.normal(0, 0.02, (nf, 8)).astype("f"), rng.normal(0, 0.04, (8, 1)).astype("f")],
        [np.zeros(8, "f"), np.array([-2.6], "f")],
    )
    for case in (next(c for c in sim.cases() if c.gallery == g) for g in ("present3", "present4")):
        board = sim.board(case.kept, case.layout)
        m0 = board.menu([], 300)
        action = int(m0.first[0])
        paths = advance(((0,),) * board.n, action)
        menu = board.menu([action], 300 - float(m0.meters[0]))
        state = reader.state(case, paths)
        for task in ("A", "B"):
            ref = route_terms(models, cal, state, menu, FROZEN, ELIM, task)
            result = route_terms(accelerated, cal, state, menu, FROZEN, ELIM, task)
            np.testing.assert_allclose(result, ref, atol=3e-6, rtol=1e-5)
            for method in METHODS:
                assert (
                    rank_routes(method, menu, result, 0.98)[0]
                    == rank_routes(method, menu, ref, 0.98)[0]
                )


def test_missing_cuda_or_invalid_batch_errors_explicitly(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        configure_replay(None, "cuda", 128)
    with pytest.raises(ValueError, match="batch"):
        configure_replay(None, "cpu", 0)


def test_compatible_source_weights_and_atomic_query_parts(tmp_path):
    from dinoexp.confirm_utility_runtime import (
        load_fold,
        part_path,
        read_part,
        write_part,
        validate_source,
    )
    from dinoexp.region_ab_data import write_json, sha

    manifest = dict(
        scenes=["scene_03", "scene_04", "scene_05"],
        source_world="w",
        source_calibration="c",
        source_prefixes="p",
        gate={"tau_s": 0.85},
        shortlist={"theta": 45},
        direction="pred/pred",
        budget_m=300.0,
        distance=SETTING,
        layouts=24,
        verified={"a/b": "digest"},
    )
    info = dict(manifest, status="running", verified={"a" + chr(92) + "b": "digest"})
    write_json(tmp_path / "run.json", info)
    validate_source(tmp_path, manifest)
    with pytest.raises(ValueError, match="budget_m"):
        validate_source(tmp_path, dict(manifest, budget_m=100.0))
    belief = Belief()
    belief.temperature.fill_(1.5)
    path = tmp_path / "fold_scene_03.pt"
    torch.save(
        {
            "world": WorldModel().state_dict(),
            "belief": belief.state_dict(),
            "held": "scene_03",
            "fit": ["scene_04", "scene_05"],
        },
        path,
    )
    assert not load_fold(path, "scene_03", sha(path)).belief.training
    with pytest.raises(ValueError, match="scenes"):
        load_fold(path, "scene_05")
    with pytest.raises(ValueError, match="changed"):
        load_fold(path, "scene_03", "other")
    p = part_path(tmp_path, "scene_03", 3)
    sig = dict(held="scene_03", query="q", tasks=["B"], gpu="cuda", fold=sha(path))
    result = [[{"suffix_ok": True}], {"B": [{"outcome": "continue", "meters": 300.0}]}]
    assert read_part(p, sig) is None
    write_part(p, sig, result)
    assert read_part(p, sig) == result and not p.with_suffix(".tmp").exists()
    assert read_part(p, dict(sig, tasks=["B", "A"])) is None


def test_end_to_end_equal_work_benchmark(tmp_path, monkeypatch):
    import csv
    from dinoexp import evidence_world_closed
    from dinoexp.direction_protocol import TRAIN
    from dinoexp.confirm_utility_oof import GALLERIES
    from dinoexp.confirm_utility_benchmark import benchmark
    from dinoexp.region_ab_data import write_json
    from dinoexp.world_confirm_audit import oracle_menu
    from run_experiment8_confirm_utility_oof import replay_jobs
    from test_evidence_world_confirm_cal import Constant

    torch.set_num_threads(1)
    monkeypatch.setattr(evidence_world_closed, "BUDGET", 45.0)
    source = tmp_path / "source"
    source.mkdir()
    manifest = dict(
        scenes=list(TRAIN),
        source_world="w",
        source_calibration="c",
        source_prefixes="p",
        gate={},
        shortlist={},
        direction="pred/pred",
        budget_m=300.0,
        distance=SETTING,
        layouts=24,
        verified={},
        methods=METHODS,
        tasks=["B"],
    )
    write_json(source / "run.json", dict(manifest, status="running"))
    belief = Belief()
    belief.temperature.fill_(1.5)
    torch.save(
        dict(
            world=WorldModel().state_dict(),
            belief=belief.state_dict(),
            held=TRAIN[0],
            fit=list(TRAIN[1:]),
        ),
        source / "fold_scene_03.pt",
    )
    scenes, offsets = {}, {}
    with (source / "precision_by_reference.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["scene", "query", "gallery", "layout", "correct", "wrong"])
        for s in TRAIN:
            scenes[s], offsets[s] = fixture(s)
            for q, name in enumerate(scenes[s].queries):
                for g in GALLERIES:
                    writer.writerow([s, name, g, q, int(g != "absent3"), 0])
    s = TRAIN[0]
    sim = Replay(s, scenes[s], offsets[s])
    entries = []
    for c in sim.cases():
        if c.q or c.goal < 0:
            continue
        menu = sim.board(c.kept, c.layout).menu([], 300.0)
        result = oracle_menu(sim.book, c, ((0,),) * len(c.kept), menu, FROZEN)[0]
        entries.append(
            dict(
                scene=s,
                query=sim.a.queries[0],
                gallery=c.gallery,
                layout=0,
                prefix="[]",
                moves=0,
                meters=0,
                routes=len(result),
                success=int((result == c.goal).sum()),
                reference_rank="",
                reference_first="False",
                reference_suffix="False",
            )
        )
    args = SimpleNamespace(
        reuse_from=source, bench_queries=1, baseline_jobs=1, jobs=1, device="cpu", route_batch=96
    )
    inputs = (
        scenes,
        offsets,
        FROZEN,
        ELIM,
        {},
        {s: Constant(0.03)},
        {(s, sim.a.queries[0]): entries},
        manifest,
    )
    result = benchmark(args, tmp_path, inputs, replay_jobs)
    assert result["sample_parity"] and result["candidate"]["closed_episodes"] == 24
    assert result["candidate"]["prefix_method_rows"] == 8
