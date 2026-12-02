"""Cache-only five-scene first-passage stopping benchmark. No model or simulator invocation."""

import argparse
import csv
import gzip
from pathlib import Path

from dinoexp.active_view_replay import TEMPERATURE
from dinoexp.direction_protocol import TRAIN
from dinoexp.online_stopping_replay import (
    CACHE_SHA,
    CORE,
    DATA_SHA,
    FRAME_SHA,
    ROTATIONS,
    SCENES,
    TWINS,
    UNIFORM_RUN,
    load_inputs,
    make_trace,
)
from dinoexp.online_stopping_report import (
    CHECKPOINTS,
    EPISODE_FIELDS,
    example,
    plot_curves,
    report,
    save_trace,
    summarize,
    tsv,
)
from dinoexp.online_stopping_rules import CAPS, Gate, calibrate
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_readout_benchmark import output_folder


def evaluate(scenes, folder, encoder):
    import matplotlib

    matplotlib.use("Agg")
    raw, figures = folder / "raw", folder / "figures"
    raw.mkdir()
    figures.mkdir()
    training = {(s, r): make_trace(s, scenes[s], r) for s in TRAIN for r in CORE}
    lock = calibrate(list(training.values()))
    write_json(folder / "calibration.json", lock)
    print("Train-only first-passage thresholds frozen.", flush=True)
    rows, examples = [], []
    with gzip.open(folder / "episodes.tsv.gz", "wt", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(EPISODE_FIELDS)
        for s in SCENES:
            scene = scenes[s]
            for strategy in (*CORE, ROTATIONS):
                if (s, strategy) in training:
                    traces = [training[s, strategy]]
                elif strategy == ROTATIONS:
                    traces = [make_trace(s, scene, strategy, trial) for trial in range(18)]
                else:
                    traces = [make_trace(s, scene, strategy)]
                save_trace(raw, traces, scene.frames)
                rows.extend(summarize(traces, lock, scene.frames, writer))
                if s not in TRAIN and strategy == "active_weighted":
                    op = next(
                        v
                        for v in lock["operating_points"]
                        if v["cap"] == 0.02 and v["gate"]["rule"] == "C"
                    )
                    examples.append(
                        example(figures, traces[0], scene.frames, Gate(**op["gate"]), op["cap"])
                    )
            print(f"Finished {s}: {len(scene.queries)} paired queries", flush=True)
    write_json(folder / "curves.json", rows)
    tsv(folder / "curves.tsv", rows)
    tsv(folder / "checkpoints.tsv", [r for r in rows if r["step"] in CHECKPOINTS])
    for s in ("scene_07", "scene_01"):
        for rule in "ABC":
            for cap in CAPS:
                plot_curves(figures, rows, s, rule, cap)
    report(folder, encoder, rows, lock, examples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument("--cache", type=Path, default=Path("out/experiment8_v1_clean847_features"))
    parser.add_argument(
        "--direction-run", type=Path, default=Path("out/experiment8_predicted_direction_394fk9_c")
    )
    parser.add_argument("--encoder", choices=("osnet", "dino_mean"), default="osnet")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="validate frozen arrays, head, poses and query splits",
    )
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parent
    config = read_json(repo / "configs/scene07_osnet_memory_v1.json")
    scenes = load_inputs(args.data, args.cache, args.direction_run, config, args.encoder)
    for name, s in scenes.items():
        print(
            f"{name}: {len(s.queries)} present + {len(s.queries)} absent, "
            f"pair {TWINS[name]}, {'true/true' if name in TRAIN else 'pred/pred'}",
            flush=True,
        )
    if args.plan_only:
        return
    folder = output_folder(None, "experiment8_online_stopping_")
    print(f"Output: {folder}", flush=True)
    paths = [
        Path(__file__),
        *(repo / "dinoexp").glob("online_stopping_*.py"),
        *(
            repo / "dinoexp" / f"{n}.py"
            for n in ("osnet_slot_memory", "active_view_replay", "five_scene_data")
        ),
    ]
    info = dict(
        status="running",
        encoder=args.encoder,
        cache=str(args.cache),
        cache_manifest_sha256=CACHE_SHA,
        uniform_run_sha256=UNIFORM_RUN,
        dataset_sha256=DATA_SHA,
        frames_sha256=FRAME_SHA,
        sources={p.name: sha(p) for p in paths},
    )
    write_json(folder / "run.json", info)
    write_json(
        folder / "protocol.json",
        dict(
            writer="3d_fuse@8",
            reader="max_cosine",
            memory_config=config,
            active_weight_temperature=TEMPERATURE,
            scenes=list(SCENES),
            train=list(TRAIN),
            twins=TWINS,
            routes=[*CORE, ROTATIONS],
            rotation_offsets=list(range(18)),
            gallery="paired present4/absent3; omit before any write, score, yaw vote or planning",
            stopping="first threshold crossing; uncertainty at budget 25 is abstention",
            raw_layout="npz per scene/strategy; routes/meters [offset,episode,step], "
            "scores/gap_degrees [offset,episode,step,A..D]. All present then all absent; "
            "omitted scores=-inf, gaps=+inf. Raw post-stop observations are counterfactual only.",
            counts="counts pool offsets; divide by n_offsets for mean count, rates use n_trials. "
            "n_queries counts unique episodes within gallery; rotations are not independent queries",
            suspects="display only: temporarily exclude a covered candidate more than tau_m behind leader, "
            "or below tau_abs and within theta_abs when enabled. Can re-enter. No hard pruning.",
        ),
    )
    try:
        evaluate(scenes, folder, args.encoder)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(
        folder / "run.json",
        dict(info, status="complete", calibration_sha256=sha(folder / "calibration.json")),
    )
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
