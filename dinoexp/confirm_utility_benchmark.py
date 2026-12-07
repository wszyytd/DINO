"""Time identical real held-out query slices and check their selected routes before a full replay."""

from time import perf_counter

import numpy as np

from .confirm_cal_training import fold_names
from .confirm_utility_oof import fit_precision
from .confirm_utility_runtime import load_fold, source_inventory, validate_source
from .direction_protocol import TRAIN
from .dispersed_report import table


def benchmark(args, folder, inputs, replay_jobs):
    scenes, offsets, gate, t, _, cals, groups, manifest = inputs
    src = args.reuse_from
    info = validate_source(src, manifest)
    held = TRAIN[0]
    checkpoint = src / f"fold_{held}.pt"
    inventory = source_inventory(src, scenes)
    r = fit_precision(held, [x for x in inventory if x["scene"] in fold_names(held)])["r"]
    a = scenes[held]
    indices = np.linspace(0, len(a.queries) - 1, min(len(a.queries), args.bench_queries), dtype=int)
    # Two legal layouts share the same public state cache as in the full experiment.
    layouts = (0, 12)
    timings = []
    reference = None
    for label, device, batch, workers in (
        ("reference", "cpu", 32, args.baseline_jobs),
        ("candidate", args.device, args.route_batch, args.jobs),
    ):
        models = load_fold(checkpoint, held, info.get("fold_sha256", {}).get(checkpoint.name))
        specs = []
        for q in indices:
            entries = groups[held, a.queries[q]]
            # Compare the root and the largest menus in both present gallery sizes.
            audit = []
            for gallery in ("present3", "present4"):
                part = [x for x in entries if x["gallery"] == gallery]
                if part:
                    audit.append(part[0])
                    largest = max(part, key=lambda x: int(x["routes"]))
                    if largest is not part[0]:
                        audit.append(largest)
            specs.append(
                (
                    held,
                    a,
                    offsets[held],
                    int(q),
                    models,
                    cals[held],
                    gate,
                    t,
                    r,
                    audit,
                    manifest["tasks"],
                )
            )
        decisions, closed = {}, {}
        start = perf_counter()
        print(
            f"Benchmark {label}: {device}, {min(workers, len(specs))} workers, {len(specs)} queries, layouts {layouts}",
            flush=True,
        )
        for rows, by_task in replay_jobs(specs, device, min(workers, len(specs)), batch, layouts):
            for row in rows:
                key = (row["query"], row["gallery"], row["layout"], row["prefix"], row["method"])
                decisions[key] = (
                    row["first"],
                    row["second"],
                    row["first_ok"],
                    row["suffix_ok"],
                    row["rank"],
                )
            for task, episodes in by_task.items():
                for ep in episodes:
                    key = (ep["query"], ep["gallery"], ep["layout"], ep["method"], task)
                    closed[key] = (
                        ep["route"],
                        ep["kind"],
                        ep["outcome"],
                        ep["candidates"],
                        ep["meters"],
                    )
        seconds = perf_counter() - start
        expected = (
            len(indices) * len(layouts) * 3 * len(manifest["methods"]) * len(manifest["tasks"])
        )
        if len(closed) != expected or not decisions:
            raise ValueError("incomplete benchmark coverage")
        if reference is None:
            reference = decisions, closed
        base_d, base_c = reference
        if base_d.keys() != decisions.keys() or base_c.keys() != closed.keys():
            raise ValueError("different benchmark populations")
        selected_diff = sum(base_d[k][:4] != v[:4] for k, v in decisions.items())
        rank_diff = sum(base_d[k][4] != v[4] for k, v in decisions.items())
        trace_diff = sum(base_c[k] != v for k, v in closed.items())
        row = dict(
            label=label,
            device=device,
            workers=min(workers, len(specs)),
            route_batch=batch,
            queries=len(specs),
            prefix_method_rows=len(decisions),
            closed_episodes=len(closed),
            wall_seconds=seconds,
            episodes_per_second=len(closed) / seconds,
            prefix_choice_differences=selected_diff,
            prefix_rank_differences=rank_diff,
            closed_trace_differences=trace_diff,
        )
        timings.append(row)
        print(
            f"{label}: {seconds:.1f}s, {len(closed)} episodes, "
            f"prefix-choice/rank/closed-trace differences {selected_diff}/{rank_diff}/{trace_diff}",
            flush=True,
        )
    table(folder / "benchmark.tsv", timings)
    gain = timings[0]["wall_seconds"] / timings[1]["wall_seconds"]
    parity = not (selected_diff or rank_diff or trace_diff)
    print(f"Equal-work wall speedup {gain:.2f}x; sampled parity={parity}.", flush=True)
    return dict(wall_speedup=gain, sample_parity=parity, baseline=timings[0], candidate=timings[1])
