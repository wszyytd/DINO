"""Frozen clean-v1 five-scene readout and candidate-bank ABSENT benchmark."""

import argparse
from collections import Counter
from pathlib import Path

from dinoexp.direction_protocol import TRAIN
from dinoexp.five_scene_data import EXCLUDED, inventory, ensure_cache, cache_contract
from dinoexp.five_scene_readout import WIDTHS, build_rows, fold_plan, locked_rows, train_lock
from dinoexp.five_scene_report import history, summarize, render
from dinoexp.region_ab_data import sha, write_json
from run_experiment8_readout_benchmark import add_model_args, output_folder


def evaluate(samples, features, predicted, cfg, direction_run, folder):
    scenes = {
        scene: {k: s for k, s in samples.items() if s["scene"] == scene}
        for scene in (*TRAIN, "scene_07", "scene_01")
    }
    training = []
    for scene in TRAIN:
        for encoder, bank in features.items():
            training.extend(build_rows(scenes[scene], bank, cfg, "true/true", {}, WIDTHS, encoder))
    lock = train_lock(training)
    write_json(folder / "calibration.json", lock)
    print(f"Train-only calibration locked: width={lock['width_deg']} deg", flush=True)
    rows = list(locked_rows(training, lock["width_deg"]))
    for scene in ("scene_07", "scene_01"):
        for encoder, bank in features.items():
            for mode in ("true/true", "pred/pred"):
                group = build_rows(
                    scenes[scene], bank, cfg, mode, predicted, (lock["width_deg"],), encoder
                )
                rows.extend(locked_rows(group, lock["width_deg"]))
    old = history(rows, direction_run / "uniform/questions.jsonl")
    write_json(folder / "scene07_history.json", old)
    summary, paired = summarize(rows, lock, folder)
    render(folder, summary, paired, old, lock)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    p.add_argument("--archive", type=Path, default=Path("out/experiment8_osnet_stream_iy9y5hpn"))
    p.add_argument(
        "--direction-run", type=Path, default=Path("out/experiment8_predicted_direction_394fk9_c")
    )
    p.add_argument("--cache", type=Path, default=Path("out/experiment8_v1_clean847_features"))
    p.add_argument("--output", type=Path)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--encode-batch", type=int, default=4)
    add_model_args(p)
    args = p.parse_args(argv)
    if args.encode_batch < 1:
        p.error("--encode-batch must be positive")
    samples, pred, archived, cfg, source = inventory(args.data, args.archive, args.direction_run)
    folds = {}
    for scene in (*TRAIN, "scene_07", "scene_01"):
        sub = {k: s for k, s in samples.items() if s["scene"] == scene}
        folds[scene] = fold_plan(sub, cfg)
        print(
            f"{scene}: {len(sub)} clean {dict(Counter(s['stage'] for s in sub.values()))}",
            flush=True,
        )
    print(
        f"{len(samples)} verified crops; {len(pred)} archived uniform directions; "
        f"{len(set(archived) & samples.keys())} archived OSNet vectors.",
        flush=True,
    )
    if args.plan_only:
        return
    folder = output_folder(args.output, "experiment8_five_scene_readout_")
    print(f"Output: {folder}; cache: {args.cache}", flush=True)
    contract = cache_contract(samples, pred)
    info = dict(
        status="building_cache",
        cache=str(args.cache),
        contract=contract,
        dataset_sha256=sha(args.data / "dataset_manifest.json"),
        implementation={
            p.name: sha(p)
            for p in [
                Path(__file__),
                *sorted((Path(__file__).parent / "dinoexp").glob("five_scene_*.py")),
                Path(__file__).parent / "dinoexp/osnet_slot_memory.py",
            ]
        },
    )
    write_json(folder / "run.json", info)
    write_json(
        folder / "plan.json",
        dict(
            samples=samples,
            excluded=sorted(EXCLUDED),
            folds=folds,
            writer="3d_fuse",
            capacity=8,
            memory_config=cfg,
            candidate_order=list("ABCD"),
            train_scenes=list(TRAIN),
            widths_deg=WIDTHS,
            contract=contract,
        ),
    )
    features, predicted = ensure_cache(args, samples, pred, archived, source)
    info.update(status="evaluating", cache_manifest_sha256=sha(args.cache / "features.json"))
    write_json(folder / "run.json", info)
    evaluate(samples, features, predicted, cfg, args.direction_run, folder)
    info.update(status="complete", calibration_sha256=sha(folder / "calibration.json"))
    write_json(folder / "run.json", info)
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
