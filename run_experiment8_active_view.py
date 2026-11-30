"""Run the scene_07 offline fixed-station replay from two frozen feature archives."""

import argparse
from pathlib import Path

import numpy as np

from dinoexp.active_view_metrics import process, save_table
from dinoexp.active_view_replay import RUN_SHA, FRAME_SHA, SEEDS, TEMPERATURE, load_inputs, replay
from dinoexp.active_view_report import ORDER, plots, write_report
from dinoexp.osnet_slot_memory import READS
from dinoexp.region_ab_data import sha, write_json, read_json
from run_experiment8_readout_benchmark import output_folder


def check_controls(scene, outputs, heads):
    # Test all four candidate scores, not just the overall number of winners.
    import json

    for h in ("uniform", "balanced", "truth"):
        source = h if h != "truth" else "uniform"
        path = heads / source / "questions.jsonl"
        expected = read_json(heads / "run.json")["heads"][source]["artifacts_sha256"]
        if sha(path) != expected["questions.jsonl"]:
            raise ValueError("archived GT control payload changed")
        scores = outputs[h, "fixed", "sequential"][2][0]
        count = 0
        with path.open(encoding="utf8") as f:
            for line in f:
                v = json.loads(line)
                if (v["cohort"], v["memory"], v["condition"]) != (
                    "low70",
                    "3d_fuse@8",
                    "true/true" if h == "truth" else "pred/pred",
                ) or v["step"] not in (7, 25):
                    continue
                q = scene.queries.index(v["query"])
                raw = scores[q, v["step"] - 1, READS.index(v["reader"])]
                if (
                    not np.allclose(raw, v["scores"], rtol=0, atol=1e-5)
                    or scene.labels[int(raw.argmax())] != v["prediction"]
                ):
                    raise ValueError("sequential path differs from verified archive")
                count += 1
        if count != 280:
            raise ValueError("incomplete sequential controls")
    for h in ("uniform", "balanced"):
        vals = outputs[h, "fixed", "direct_low_orbit"][2][0, :, :3, 0].argmax(axis=-1)
        if not np.array_equal((vals == scene.truth[:, None]).sum(axis=0), [18, 61, 65]):
            raise ValueError("direct_low_orbit reference differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/multicar_descent_orbit_v1"))
    parser.add_argument(
        "--archive", type=Path, default=Path("out/experiment8_osnet_stream_iy9y5hpn")
    )
    parser.add_argument(
        "--heads", type=Path, default=Path("out/experiment8_predicted_direction_394fk9_c")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scene = load_inputs(args.data, args.archive, args.heads)
    folder = output_folder(args.output, "experiment8_active_view_")
    print("Output:", folder, flush=True)
    (folder / "raw").mkdir()
    repo = Path(__file__).resolve().parent
    sources = [
        Path(__file__).name,
        *(
            "dinoexp/" + s + ".py"
            for s in (
                "active_view_replay",
                "active_view_metrics",
                "active_view_report",
                "osnet_slot_memory",
                "direction_protocol",
            )
        ),
    ]
    run = dict(
        status="running",
        directions_run_sha256=RUN_SHA,
        frames_sha256=FRAME_SHA,
        osnet_features_sha256=sha(args.archive / "features.npy"),
        code_sha256={s: sha(repo / s) for s in sources},
        drive_reader="max_cosine",
        weight_temperature=TEMPERATURE,
        seeds=SEEDS,
        frames=scene.frames,
        query_ids=scene.queries,
        labels=scene.labels,
        readers=READS,
        raw_layout="routes, meters: trial/query/step; scores: trial/query/step/reader/label; trials: seed or orbit offset",
        oracle="exact full vehicle rotation and true reference direction; oracle planner never sees target identity or future crops",
        tie_break="shortest step then natural index; default coverage if no remaining positive alignment gain",
        protocol="scene07_fixed_stations_active_v1",
    )
    write_json(folder / "run.json", run)
    try:
        outputs = {}
        for h in ("uniform", "balanced", "truth"):
            for strategy in ORDER:
                if strategy in ("direct_low_orbit", "sequential", "random", "direct_low_rotations"):
                    planners = ("fixed",)
                else:
                    planners = ("truth",) if h == "truth" else ("predicted", "truth")
                trials = (
                    SEEDS
                    if strategy == "random"
                    else tuple(range(18))
                    if strategy == "direct_low_rotations"
                    else (0,)
                )
                for planner in planners:
                    a, b, c = map(
                        np.stack,
                        zip(*(replay(scene, h, planner, strategy, i) for i in trials), strict=True),
                    )
                    outputs[h, planner, strategy] = (a, b, c, trials)
                    np.savez_compressed(
                        folder / "raw" / f"{h}_{planner}_{strategy}.npz",
                        routes=a,
                        meters=b,
                        scores=c,
                        trials=trials,
                    )
            print(f"Replayed {h} write/read.", flush=True)
        check_controls(scene, outputs, args.heads)
        summary, steps, curves, cases = process(scene, outputs, folder)
        for name, rows in (("stability", summary), ("steps", steps), ("distance", curves)):
            save_table(folder / (name + ".tsv"), rows)
        write_json(folder / "failure_examples.json", cases)
        write_report(folder, summary, steps, cases)
        plots(folder, steps, curves)
        hashes = {
            p.relative_to(folder).as_posix(): sha(p)
            for p in folder.rglob("*")
            if p.is_file() and p.name != "run.json"
        }
    except Exception as exc:
        write_json(folder / "run.json", dict(run, status="failed", error=str(exc)))
        raise
    write_json(
        folder / "run.json",
        dict(run, status="complete", checked_archive_rows=840, output_sha256=hashes),
    )
    print("Report:", folder / "report.md", flush=True)


if __name__ == "__main__":
    main()
