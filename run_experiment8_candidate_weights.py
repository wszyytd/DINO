"""Evaluate fixed, uniform, flattened, and refreshed candidate weights on the 28 m menu."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from dinoexp.active_view_replay import TEMPERATURE
from dinoexp.candidate_weight_replay import (
    CLOSED,
    FLAT_GRID,
    OPEN,
    calibrate,
    open_choices,
    replan_second,
    train_directions,
)
from dinoexp.direction_protocol import TRAIN
from dinoexp.forecast_tail import candidate_weights, geometry_results
from dinoexp.forecast_views import (
    GALLERIES,
    CandidateMask,
    Menu,
    Photos,
    audit_oracle,
    galleries,
    read_state,
    revealed_outcomes,
    with_truth,
)
from dinoexp.online_stopping_replay import load_inputs
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_direction_factors import control_lines
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_route_predictors import write_table
from run_experiment8_two_step_forks import frozen_gate


TEST = ("scene_07", "scene_01")
FOCUS = {"scene_01": ("007", "012", "014", "016"), "scene_07": ("013",)}
METHODS = (OPEN, "uniform_gain", "flat_gain", CLOSED)
FUTURE = ("pred", "root_true")
FORK_SHA = "34e074ab475cf6d8540729f009313f8b53e713ca392b72440259c81a5679a546"
# Published open-loop controls on the same galleries, endpoints and first-stop decisions.
CONTROLS = {
    ("pred", OPEN): "2f13445ace44c4d546a39f15ca272d87fb5d9d0d2648f03aed420291ad98fc35",
    ("root_true", OPEN): "bd5581969362d6b9e3ed55ac02da5437377bb498fb47b7b4742435bda2ca51ff",
    ("pred", "uniform_gain"): "fa564afbcb9571ae653d3916a4a04a6ab8c5d616ef4c121dbd769d82939acc21",
}


def evaluate(name, scene, station_truth, menu, gate, temp, raw=None):
    photos = Photos(scene, "uniform")
    ep = galleries(scene.truth, len(scene.labels))
    visible = CandidateMask(ep.query, ep.keep)
    root = photos.reveal(None, 0)
    root_score = read_state(root, photos.public(root))[0]
    temperatures = {OPEN: TEMPERATURE, "uniform_gain": None, "flat_gain": temp}
    plans = {}
    for future in FUTURE:
        choices = open_choices(
            photos,
            root,
            menu,
            visible,
            temperatures,
            station_truth if future == "root_true" else None,
        )
        closed, updated = replan_second(photos, root, menu, visible, gate, choices[OPEN])
        choices[CLOSED] = closed
        plans[future] = choices, updated
    actual = revealed_outcomes(photos, menu, ep, gate)
    if raw is not None:
        audit_oracle(actual, menu, raw, len(scene.queries))
    episodes, summary, focus = [], [], []
    focus_keys = {f"probe_{i}/{name}:B" for i in FOCUS[name]}
    query_index = {q: j for j, q in enumerate(scene.queries)}
    for future, (choices, updates) in plans.items():
        e, s = geometry_results(scene, name, ep, menu, actual, choices)
        weights = {
            m: candidate_weights(ep, root_score, temperatures.get(m, TEMPERATURE)) for m in choices
        }
        reference = {
            r["query"]: r["outcome"]
            for r in e
            if r["method"] == OPEN and r["gallery"] == "present4"
        }
        for r in e:
            j = query_index[r["query"]]
            g = GALLERIES.index(r["gallery"])
            i = g * len(scene.queries) + j
            m = r["method"]
            ch = choices[m]
            old = ch.intended[i]
            first = menu.first[old]
            r.update(
                future=future,
                planned_second=scene.frames[menu.second[old]] if r["step"] > 1 else "",
                reselected=int(m == CLOSED and r["step"] == 3 and ch.route[i] != old),
            )
            if r["gallery"] == "present4" and r["query"] in focus_keys:
                winning = actual.final[:, i] == scene.truth[j]
                target = scene.truth[j]
                rec = dict(
                    **r,
                    viable_first=int(r["step"] > 1 and winning[menu.first == first].any()),
                    correct=int(r["outcome"] == "true_commit"),
                    net_vs_weighted=int(r["outcome"] == "true_commit")
                    - int(reference[r["query"]] == "true_commit"),
                )
                for k, car in enumerate(scene.labels):
                    rec["root_w_" + car] = float(weights[m][i, k])
                    rec["replan_w_" + car] = (
                        float(updates[i, k]) if m == CLOSED and np.isfinite(updates[i, k]) else None
                    )
                rec["target"] = scene.labels[target]
                focus.append(rec)
        episodes.extend(e)
        summary.extend(dict(future=future, **r) for r in s)
    return episodes, summary, focus


def audit_controls(episodes):
    for (future, method), digest in CONTROLS.items():
        rows = control_lines(r for r in episodes if r["future"] == future and r["method"] == method)
        if (
            len(rows) != 411
            or hashlib.sha256(("\n".join(rows) + "\n").encode()).hexdigest() != digest
        ):
            raise ValueError(f"frozen open-loop control mismatch: {future}/{method}")


def report(folder, temp, summary, focus):
    lines = [
        "# 两步候选权重对照",
        "",
        f"weighted_gain 与闭环 weighted_replan 的温度均为 {TEMPERATURE:g}，flat_gain 的训练场选定温度为 {temp:g}。"
        "uniform_gain 对可见候选等权。四种策略共用 28 米端点菜单、预测方向八槽与规则 C 的 2% 工作点。",
        "",
        "对照列只在高空首帧使用由车姿和机位坐标计算的未来机位真值方向。参考图、真实照片写入、实际停机，以及"
        "闭环收到第一眼之后的方向估计都使用 uniform 头的预测。闭环与同列 weighted_gain 共享首步，第一眼未决时用真实更新的槽、候选权重和累计航向投票重选第二步。",
        "",
        "## 全卷",
        "",
        "每格为正确 / 误判 / 实际平均米数。每个候选库含 137 回合，均程包括早停与未决回合。",
        "",
        "|策略|候选库|预测方向|仅首帧未来机位用真值|",
        "|---|---|---:|---:|",
    ]
    for m in METHODS:
        for g in GALLERIES:
            cells = []
            for mode in FUTURE:
                rows = [
                    r for r in summary if (r["method"], r["gallery"], r["future"]) == (m, g, mode)
                ]
                count = sum(r["n"] for r in rows)
                mean = sum(r["meters"] * r["n"] for r in rows) / count
                cells.append(
                    f"{sum(r['correct'] for r in rows)} / {sum(r['wrong'] for r in rows)} / {mean:.2f} m"
                )
            lines.append("|" + "|".join([m, g, *cells]) + "|")
    lines += [
        "",
        "## 五道四车在库题",
        "",
        "两列依次列出 01 场四题认对数及题号，再列 07 场 013B 的结局。括号内为相对同列原 weighted_gain 新增 / 丢失的 01 场题数。",
        "",
        "|策略|预测方向|仅首帧未来机位用真值|",
        "|---|---|---|",
    ]
    for m in METHODS:
        cells = []
        for mode in FUTURE:
            rows = [r for r in focus if r["method"] == m and r["future"] == mode]
            mini = [r for r in rows if r["scene"] == "scene_01"]
            ids = [r["query"].split("/")[0][-3:] + "B" for r in mini if r["correct"]]
            (b,) = [r for r in rows if r["scene"] == "scene_07"]
            gain = sum(r["net_vs_weighted"] == 1 for r in mini)
            loss = sum(r["net_vs_weighted"] == -1 for r in mini)
            cells.append(
                f"01 场 {len(ids)}/4 {'、'.join(ids)}（新增 {gain} / 丢失 {loss}），013B {b['outcome']}"
            )
        lines.append("|" + "|".join([m, *cells]) + "|")
    lines += [
        "",
        "## 第一眼之后的重选",
        "",
        "四车在库。每格依次为实际首机位、原计划第二机位 → 实走第二机位、最终结局；"
        "提前停机时仅列已访问机位。",
        "",
        "|参考题|预测方向|仅首帧未来机位用真值|",
        "|---|---|---|",
    ]
    for name, numbers in FOCUS.items():
        for number in numbers:
            q = f"probe_{number}/{name}:B"
            rows = {r["future"]: r for r in focus if r["query"] == q and r["method"] == CLOSED}
            cells = []
            for mode in FUTURE:
                r = rows[mode]
                path = r["first"] or "高空首帧"
                if r["second"]:
                    path += f"，{r['planned_second']} → {r['second']}"
                cells.append(f"{path}，{r['outcome']}")
            lines.append("|" + "|".join([f"{name} {number}B", *cells]) + "|")
    lines += [
        "",
        "[逐题首步是否可行、原计划与实走机位、前后候选权重](focus.tsv) · "
        "[分场汇总](summary.tsv) · [逐回合首次停机](episodes.tsv.gz) · [训练场选温度记录](calibration.json)",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--calibrate-only", action="store_true", help="stop after 03/04/05 calibration"
    )
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parent
    out = repo / "out"
    data = repo / "data/multicar_descent_orbit_v1"
    cache = out / "experiment8_v1_clean847_features"
    direction = out / "experiment8_predicted_direction_394fk9_c"
    baseline = out / "experiment8_online_stopping_mw_iponb"
    forks = out / "experiment8_two_step_forks_ha0tbioi"
    if sha(forks / "run.json") != FORK_SHA:
        raise ValueError("expected the published ha0tbioi 28 m menu")
    gate = frozen_gate(baseline)
    cfg = read_json(repo / "configs/scene07_osnet_memory_v1.json")
    scenes = load_inputs(data, cache, direction, cfg, "osnet")
    folder = output_folder(args.out, "experiment8_candidate_weights_")
    info = dict(
        train=TRAIN,
        test=TEST,
        temperature_grid=FLAT_GRID,
        readout="pred/pred",
        budget_m=28,
        sources={
            p.name: sha(p)
            for p in (
                Path(__file__),
                repo / "dinoexp/candidate_weight_replay.py",
                repo / "dinoexp/forecast_tail.py",
            )
        },
        forks_sha256=FORK_SHA,
        gate_sha256=sha(baseline / "calibration.json"),
        cache_sha256=sha(cache / "features.json"),
        direction_sha256=sha(direction / "run.json"),
        train_head_sha256=sha(direction / "uniform/last.pt"),
    )
    write_json(folder / "run.json", dict(info, status="running"))
    print("Output:", folder, flush=True)
    try:
        training = train_directions(cache, direction, {s: scenes[s] for s in TRAIN})
        menus = {s: Menu.from_scene(training[s], forks / "raw" / f"{s}.npz") for s in TRAIN}
        temp, grid = calibrate(training, menus, gate)
        write_json(
            folder / "calibration.json",
            dict(
                selected=temp,
                train=TRAIN,
                grid=grid,
                protocol="frozen uniform head on clean847 training grids; head originally trained on these scenes",
                objective="minimize pooled wrong above 2%, then maximize correct, minimize wrong, meters, temperature",
            ),
        )
        print("Frozen temperature:", temp, flush=True)
        if not args.calibrate_only:
            samples = read_json(cache / "features.json")["observations"]
            episodes, summary, focus = [], [], []
            for name in TEST:
                scene = scenes[name]
                raw = forks / "raw" / f"{name}.npz"
                menu = Menu.from_scene(scene, raw)
                truth = with_truth(scene, name, data, samples).oracle_rays
                e, s, f = evaluate(name, scene, truth, menu, gate, temp, raw)
                episodes.extend(e)
                summary.extend(s)
                focus.extend(f)
            audit_controls(episodes)
            if len(focus) != len(METHODS) * len(FUTURE) * 5:
                raise ValueError("expected five fixed focus queries in each evaluation cell")
            for file, rows in (
                ("episodes.tsv.gz", episodes),
                ("summary.tsv", summary),
                ("focus.tsv", focus),
            ):
                write_table(folder / file, rows)
            report(folder, temp, summary, focus)
            print("Report:", folder / "report.md", flush=True)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(
        folder / "run.json",
        dict(
            info,
            selected_temperature=temp,
            status="calibrated" if args.calibrate_only else "complete",
        ),
    )


if __name__ == "__main__":
    main()
