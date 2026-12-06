"""Scene-isolated transitions first, then frozen dual-task closed-loop replay."""

from dataclasses import asdict

import torch

from .direction_protocol import TRAIN
from .candidate_weight_replay import train_directions
from .dispersed_replay import Replay
from .dispersed_report import table
from .evidence_world_data import exploration, training_scenes
from .region_ab_data import write_json


def collect(training, offsets, gate, threshold):
    if set(training) != set(TRAIN):
        raise ValueError("collect expects precisely the three training scenes")
    by_scene = {}
    for name in TRAIN:
        by_scene[name] = exploration(
            Replay(name, training[name], offsets[name]), gate=gate, threshold=threshold
        )
        print(f"{name}: {len(by_scene[name])} training suffixes", flush=True)
    return by_scene


def first_gate(by_scene, args, gate, threshold, folder):
    from .evidence_world_model import fit_world
    from .evidence_world_metrics import stage1

    training_scenes(by_scene)
    rows = []
    folds = []
    for held in TRAIN:
        fit = tuple(n for n in TRAIN if n != held)
        samples = [s for name in fit for s in by_scene[name]]
        if {s.group[0] for s in samples} != set(fit) or any(
            s.group[0] != held for s in by_scene[held]
        ):
            raise ValueError("held-out scene in world model fit")
        model = fit_world(samples, epochs=args.epochs, seed=args.seed)
        rows.extend(stage1(model, by_scene[held], gate, threshold, "leave_one_scene_out"))
        folds.append(dict(held=held, fit=list(fit), n_fit=len(samples), n_held=len(by_scene[held])))
        table(folder / "stage1_prediction.tsv", rows)
        print(f"Completed open-loop prediction on held-out {held}", flush=True)
    combined = [s for name in TRAIN for s in by_scene[name]]
    model = fit_world(combined, epochs=args.epochs, seed=args.seed)
    return model, folds, rows


def run(args, folder, inputs):
    from .evidence_world_metrics import stage1
    from .evidence_world_closed import fit_heads, evaluate_all
    from .evidence_world_report import build_report

    scenes, offsets, gate, mini, cache, head, elim, baseline, selected, old = inputs
    torch.set_num_threads(1)
    training = train_directions(cache, head, {s: scenes[s] for s in TRAIN})
    by_scene = collect(training, offsets, gate, elim)
    model, folds, rows = first_gate(by_scene, args, gate, elim, folder)
    bundle, cal = fit_heads(by_scene, model, gate, elim, baseline, selected, args)
    cal.update(folds=folds, gate=asdict(gate), threshold=asdict(elim), train=list(TRAIN))
    write_json(folder / "calibration.json", cal)
    torch.save(bundle.checkpoint(), folder / "models.pt")
    del by_scene, training
    # Freeze all weights and operating points before looking at either evaluation scene.
    for name in ("scene_07", "scene_01"):
        samples = exploration(Replay(name, scenes[name], offsets[name]), evaluation=True)
        rows.extend(stage1(model, samples, gate, elim, "frozen_test"))
    table(folder / "stage1_prediction.tsv", rows)
    rows_a, rows_b, audits = evaluate_all(scenes, offsets, bundle, gate, elim, args.jobs)
    build_report(folder, rows_a, rows_b, audits, rows, mini, old, cal)
