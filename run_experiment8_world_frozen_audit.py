"""Frozen root-near task A intervention and training-only task B confirmation audit."""

import argparse
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch

from dinoexp.candidate_weight_replay import train_directions
from dinoexp.direction_protocol import TRAIN
from dinoexp.dispersed_board import LAYOUTS
from dinoexp.dispersed_evidence import Elimination
from dinoexp.dispersed_replay import Replay
from dinoexp.dispersed_report import table
from dinoexp.evidence_world_closed import Models
from dinoexp.evidence_world_data import Evaluator
from dinoexp.evidence_world_heads import Belief
from dinoexp.evidence_world_model import WorldModel
from dinoexp.region_ab_data import read_json, sha, write_json
from dinoexp.world_confirm_audit import diagnose_case
from dinoexp.world_frozen_report import report
from dinoexp.world_near_audit import archived_pairs, near_cases
from run_experiment8_dispersed_planning import TEST, preflight
from run_experiment8_readout_benchmark import output_folder

SOURCE = "experiment8_evidence_world_model_626syhml"
FILES = {
    "models.pt": "9d7cb44f91f07defdab0bda8c56a2539dd4093a06f23ca35ec4c20f7cb98514b",
    "calibration.json": "f0b9ab73c827f1ef82604f9624bd493ff2a1e2840d95e8c2cf3d8b7c46c14244",
    "episodes_task_a.tsv.gz": "910088ab17dd639189135a2e2e7528bd8c7223816d73ab91b179b1af9f551473",
}
ROUTE_FIELDS = (
    "scene query gallery layout moves target first second route_m chosen success "
    "real_target_score real_target_gap revealed_looks p_confirm p_wrong_confirm "
    "joint_score joint_gap joint_mass joint_margin peak_score peak_gap peak_mass peak_margin "
    "closest_score closest_gap closest_mass closest_margin peak_rank_lo peak_rank_hi "
    "closest_gap_rank_lo closest_gap_rank_hi pre_rank_lo pre_rank_hi p_rank_lo p_rank_hi utility policy_rank"
).split()


def prepare(args):
    source = args.out_root / SOURCE
    if read_json(source / "run.json")["status"] != "complete":
        raise ValueError("published WM run is incomplete")
    for file, digest in FILES.items():
        if file.startswith("episodes_") and args.part == "b":
            continue
        if sha(source / file) != digest:
            raise ValueError(f"frozen artifact mismatch: {file}")
    cal = read_json(source / "calibration.json")
    scenes, offsets, gate, mini, cache, head = preflight(args)
    if list(TRAIN) != cal["train"] or asdict(gate) != cal["gate"]:
        raise ValueError("training split or rule C mismatch")
    ckpt = torch.load(source / "models.pt", map_location="cpu", weights_only=True)
    world, belief = WorldModel(branches=cal["branches"]), Belief()
    for name, model in (("world", world), ("belief", belief)):
        model.load_state_dict(ckpt[name], strict=True)
        model.eval().requires_grad_(False)
    models = Models(world, belief, None, None, None, tuple(cal["distance"]))
    old = archived_pairs(source / "episodes_task_a.tsv.gz") if args.part != "b" else {}
    active = {s: scenes[s] for s in TEST} if args.part != "b" else {}
    if args.part != "a":
        active.update(train_directions(cache, head, {s: scenes[s] for s in TRAIN}))
    planned = {
        "a": sum(len(active[s].queries) * 3 * len(LAYOUTS) for s in TEST if s in active),
        "b": sum(2 * len(active[s].queries) for s in TRAIN if s in active),
    }
    manifest = dict(
        source=SOURCE,
        verified_sha256={k: v for k, v in FILES.items() if k != "episodes_task_a.tsv.gz" or old},
        part=args.part,
        planned_episodes=planned,
        training_diagnostic=list(TRAIN),
        task_a_test=list(TEST),
        directions="pred/pred",
        threshold=cal["threshold"],
        gate=asdict(gate),
        distance=cal["distance"],
        jobs=args.jobs,
        training_layout="query index modulo 24",
        budget_m=300,
    )
    return (active, offsets, gate, Elimination(**cal["threshold"]), models, old, mini), manifest


def batches(inputs):
    scenes, offsets, gate, threshold, models, old, _ = inputs
    for name, a in scenes.items():
        is_a = name in TEST
        for lo in range(0, len(a.queries), 2):
            hi = min(len(a.queries), lo + 2)
            pairs = (
                {
                    (name, q, g, l): old[name, q, g, l]
                    for q in a.queries[lo:hi]
                    for g in ("present3", "present4", "absent3")
                    for l in range(len(LAYOUTS))
                }
                if is_a
                else {}
            )
            yield name, a, offsets[name], gate, threshold, models, lo, hi, pairs


def work(spec):
    name, a, offset, gate, threshold, models, lo, hi, pairs = spec
    torch.set_num_threads(1)
    sim = Replay(name, a, offset)
    reader = Evaluator(sim)
    if name in TEST:
        cases = (c for c in sim.cases(range(len(LAYOUTS))) if lo <= c.q < hi)
        rows = near_cases(reader, cases, models, gate, threshold, pairs)
        return rows, [], [], len(rows)
    if name not in TRAIN:
        raise ValueError("unknown diagnostic scene")
    prefixes, details = [], []
    n = 0
    for c in sim.cases():
        if lo <= c.q < hi and c.goal >= 0:
            p, d = diagnose_case(reader, c, models, gate, threshold)
            prefixes.extend(p)
            details.extend(d)
            n += 1
    return [], prefixes, details, n


def run(args, folder, inputs, manifest):
    a, b = [], []
    counts = {"a": 0, "b": 0}
    with ExitStack() as stack:
        mapper = map
        if args.jobs > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=args.jobs))
            mapper = pool.map
        writer = None
        if args.part != "a":
            stream = stack.enter_context(
                gzip.open(folder / "routes_b.tsv.gz", "wt", encoding="utf8", newline="")
            )
            writer = csv.DictWriter(stream, fieldnames=ROUTE_FIELDS, delimiter="\t")
            writer.writeheader()
        for i, (ra, p, d, n) in enumerate(mapper(work, batches(inputs)), 1):
            a.extend(ra)
            b.extend(p)
            counts["a" if ra else "b"] += n
            if writer:
                writer.writerows(d)
            if i % 5 == 0:
                print("Batches", i, "episodes", counts, flush=True)
    if counts != manifest["planned_episodes"]:
        raise ValueError(f"incomplete episode coverage: {counts}")
    if a:
        table(folder / "pairs_a.tsv.gz", a)
    if b:
        table(folder / "prefixes_b.tsv.gz", b)
    report(folder, a, b, inputs[-1])
    return dict(completed_episodes=counts, live_training_prefixes=len(b))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    ap.add_argument("--out-root", type=Path, default=Path("out"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--part", choices=("both", "a", "b"), default="both")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    if args.jobs < 1:
        ap.error("jobs must be positive")
    torch.set_num_threads(1)
    folder = output_folder(args.output, "experiment8_world_frozen_audit_")
    print("Output:", folder, flush=True)
    manifest = {}
    try:
        inputs, manifest = prepare(args)
        print("Verified frozen inputs. Planned episodes:", manifest["planned_episodes"], flush=True)
        if args.plan_only:
            write_json(folder / "run.json", dict(manifest, status="preflight_complete"))
            return
        write_json(folder / "run.json", dict(manifest, status="running"))
        manifest.update(run(args, folder, inputs, manifest))
        write_json(folder / "run.json", dict(manifest, status="complete"))
    except BaseException as exc:
        write_json(folder / "run.json", dict(manifest, status="incomplete", error=repr(exc)))
        raise
    print("Report:", folder / "report.md", flush=True)


if __name__ == "__main__":
    main()
