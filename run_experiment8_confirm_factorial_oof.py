"""Task B: fixed first-confirmation objective, predictor x planning horizon, 03/04/05 OOF."""

import argparse
from pathlib import Path
from tempfile import mkdtemp

import torch

from dinoexp.confirm_cal_training import fold_names
from dinoexp.confirm_event_head import examples, fit_head
from dinoexp.confirm_factorial import METHODS, evaluate_query
from dinoexp.confirm_factorial_report import write_report
from dinoexp.confirm_utility_oof import GALLERIES
from dinoexp.confirm_utility_runtime import load_fold, validate_source
from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import LAYOUTS
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_report import table
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_confirm_utility_oof import SOFT, key, preflight, read_table
from run_experiment8_world_confirm_cal import map_jobs

ARCHIVE = "experiment8_confirm_utility_oof_p08smoam"
DIGESTS = {
    "prefix_rankings.tsv.gz": "56bca1a8fd67f320277e33b8e58b475ef7f6c99862de78d65a9a405081723d5e",
    "episodes_task_b.tsv.gz": "0087b71634ca107902fe624110ba2336fca2db1edd932caf53ffc50a8d462c37",
    "fold_scene_03.pt": "64a514daab53c4447516d08f2a5e5a28d68cdc9693356bd1e6fdc1eab818612b",
    "fold_scene_04.pt": "308418254204964c9e7153b6b3cf0b79448c6612343e610984f41da8e4d14dc5",
    "fold_scene_05.pt": "e0ac816e8e898ec6196038a4d02aebb47d9b24031a7f51a5c18d41893d7262d6",
}


def inputs(args):
    scenes, offsets, gate, t, _, cals, groups, meta = preflight(args)
    folder = args.out_root / ARCHIVE
    info = validate_source(folder, meta)
    if info["status"] != "complete":
        raise ValueError("need completed q_ratio archive")
    for filename, digest in DIGESTS.items():
        if sha(folder / filename) != digest:
            raise ValueError(f"changed frozen artifact {filename}")
    models = {s: load_fold(folder / f"fold_{s}.pt", s) for s in TRAIN}
    baseline = [
        r for r in read_table(folder / "prefix_rankings.tsv.gz") if r["method"] == "q_ratio"
    ]
    by_key = {key(r): r for r in baseline}
    raw_keys = {key(r) for entries in groups.values() for r in entries}
    if len(by_key) != len(baseline) or by_key.keys() != raw_keys:
        raise ValueError("unpaired archived prefix keys")
    entries = {k: [(r, by_key[key(r)]) for r in group] for k, group in groups.items()}
    archived = [
        r for r in read_table(folder / "episodes_task_b.tsv.gz") if r["method"] == "q_ratio"
    ]
    for row in archived:
        row["method"] = "wm_2step"
        row["layout"], row["meters"] = int(row["layout"]), float(row["meters"])
    expected = {
        (s, q, g, l)
        for s in TRAIN
        for q in scenes[s].queries
        for g in GALLERIES
        for l in range(len(LAYOUTS))
    }
    keys = {(r["scene"], r["query"], r["gallery"], r["layout"]) for r in archived}
    if keys != expected or len(archived) != len(keys):
        raise ValueError("unpaired archived task B episodes")
    inventory = read_json(args.out_root / SOFT / "calibration.json")["outer"]
    meta.update(
        methods=list(METHODS),
        archived_method="wm_2step = p08smoam/q_ratio",
        archived_checksums=DIGESTS,
        architecture="symmetric per-car first-C-event logits",
        direct_fit=dict(epochs=24, seed=6179, lr=0.002, weight_decay=0.002, batch=192),
        target="first real C confirm per candidate; ABSENT or abstain = no confirmation",
        jobs=args.jobs,
    )
    return scenes, offsets, gate, t, models, cals, entries, archived, inventory, meta


def run(folder, data):
    scenes, offsets, gate, t, models, cals, entries, archived, inventory, meta = data
    samples = {}
    for scene in TRAIN:
        samples[scene], counts = examples(Replay(scene, scenes[scene], offsets[scene]), gate)
        if any(counts != row["sampling"][scene] for row in inventory):
            raise ValueError(f"first-confirm label/sample parity failure on {scene}: {counts}")
        print(
            scene,
            "sampled routes and real confirmations:",
            counts["sampled"],
            counts["real_confirm"],
            flush=True,
        )
    prefixes, episodes = [], list(archived)
    fits = {}
    for held in TRAIN:
        train = fold_names(held)
        print("Fitting direct event head:", train, "->", held, flush=True)
        direct = fit_head(held, [v for s in train for v in samples[s]])
        path = folder / f"direct_{held}.pt"
        torch.save(dict(held=held, fit=train, model=direct.state_dict()), path)
        fits[held] = dict(
            train=list(train),
            sha256=sha(path),
            parameters=sum(p.numel() for p in direct.parameters()),
            world_parameters=sum(p.numel() for p in models[held].world.parameters()),
            belief_parameters=sum(p.numel() for p in models[held].belief.parameters()),
        )
        specs = [
            (
                held,
                scenes[held],
                offsets[held],
                i,
                models[held],
                cals[held],
                direct,
                gate,
                t,
                entries[held, q],
            )
            for i, q in enumerate(scenes[held].queries)
        ]
        for i, (rows, closed) in enumerate(map_jobs(evaluate_query, specs, meta["jobs"]), 1):
            prefixes.extend(rows)
            episodes.extend(closed)
            if i % 4 == 0 or i == len(specs):
                print(f"{held} {i}/{len(specs)} references", flush=True)
    if (
        len(prefixes) != 4 * meta["prefix_count"]
        or len(episodes) != meta["episodes_per_task"]
        or sum(r["requires_second"] for r in prefixes) != 4 * meta["requires_second"]
        or sum(r["success"] > 0 for r in prefixes) != 4 * meta["opportunities"]
    ):
        raise ValueError("incomplete factorial run")
    write_report(folder, prefixes, episodes)
    table(folder / "prefix_rankings.tsv.gz", prefixes)
    table(folder / "episodes_task_b.tsv.gz", episodes)
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument("--out-root", type=Path, default=Path("out"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.include_task_a = False
    torch.set_num_threads(1)
    folder = args.output
    if folder is None:
        folder = Path(mkdtemp(prefix="experiment8_confirm_factorial_oof_", dir=args.out_root))
    else:
        folder.mkdir(parents=True, exist_ok=False)
    print("Output:", folder, flush=True)
    meta = {}
    try:
        data = inputs(args)
        meta = data[-1]
        if args.plan_only:
            write_json(folder / "run.json", dict(meta, status="preflight_complete"))
            print(
                f"Verified {meta['prefix_count']} prefixes and {meta['episodes_per_task']} paired method-episodes."
            )
            return
        write_json(folder / "run.json", dict(meta, status="running"))
        fits = run(folder, data)
        write_json(folder / "run.json", dict(meta, status="complete", folds=fits))
        print("Report:", folder / "report.md")
    except BaseException as error:
        write_json(folder / "run.json", dict(meta, status="incomplete", error=repr(error)))
        raise


if __name__ == "__main__":
    main()
