"""Cross reference and proposed camera directions at a single frozen observation."""

import argparse
import csv
import gzip
import hashlib
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from dinoexp.direction_protocol import angles
from dinoexp.forecast_policy import ReplayPlanner
from dinoexp.forecast_results import hard_queries, selected
from dinoexp.forecast_tail import geometry_choices, geometry_results
from dinoexp.forecast_views import (
    GALLERIES,
    Menu,
    Photos,
    Public,
    State,
    audit_oracle,
    galleries,
    read_state,
    revealed_outcomes,
    with_truth,
)
from dinoexp.online_stopping_replay import TWINS, load_inputs
from dinoexp.online_stopping_rules import ABSTAIN
from dinoexp.osnet_slot_memory import unit_rows
from dinoexp.region_ab_data import read_json, sha, write_json
from run_experiment8_readout_benchmark import output_folder
from run_experiment8_route_predictors import write_table
from run_experiment8_tail_diagnostic import load_frozen_evidence
from run_experiment8_two_step_forks import frozen_gate


CELLS = tuple(product(("pred", "true"), repeat=2))
METHODS = ("evidence_tail", "weighted_gain")
SCENES = ("scene_07", "scene_01")
HEAD_SHA = "6dc497f479ba76f72fbd26d329d49e07409f91abc2992cc9fcacb6385e5f69f0"
SCORING_SHA = "bc5eff2926aa328a34233dc028538d421d6df61db80474e2417f276822522008"
# Canonical 822 pred/pred open-loop records in 2at8wfhw/validation_episodes.tsv.gz.
CONTROL_SHA = "57e869c9c357a53faaf48d6ca8e049d174de1157173477b30f7ee6c80c6bbd09"


@dataclass
class RootPrefix:
    state: State
    inputs: Public

    def reveal(self, previous, frame):
        if previous is not None or frame != 0:
            raise ValueError("open-loop selection may access only the common observed root")
        return self.state

    def public(self, state):
        if state is not self.state:
            raise ValueError("unexpected planning prefix")
        return self.inputs


def planning_inputs(base, reference, future, true_reference, true_stations):
    proposals = base.proposals
    if future == "true":
        proposals = proposals.copy()
        proposals[1:] = true_stations[1:]
    return replace(
        base, ref_rays=true_reference if reference == "true" else base.ref_rays, proposals=proposals
    )


def root_choices(prefix, menu, ep, gate, heads, setting):
    planner = ReplayPlanner(prefix, menu, ep, gate, heads)
    # Request geometry alongside evidence to share the same root forecasts.
    choices = planner.run(setting, [("evidence", "open"), ("geometry", "open")], evidence_tail=True)
    state, pub, _, pred, _ = planner.prefix(None, carriers=("evidence", "geometry"))
    weighted = geometry_choices(menu, ep, *read_state(state, pub), pred["geometry"].gap)
    return {
        "evidence_tail": choices["evidence", "open"],
        "weighted_gain": weighted["weighted_gain"],
    }


def angle_errors(pred, truth):
    pred, truth = unit_rows(np.array([pred, truth], dtype=float))
    pa, pe = angles(pred)
    ta, te = angles(truth)
    defined = min(np.linalg.norm(pred[:2]), np.linalg.norm(truth[:2])) > 1e-10
    delta = (pa - ta + 180.0) % 360.0 - 180.0 if defined else None
    return dict(
        true_elevation=te,
        pred_elevation=pe,
        true_azimuth=ta if np.linalg.norm(truth[:2]) > 1e-10 else None,
        pred_azimuth=pa if np.linalg.norm(pred[:2]) > 1e-10 else None,
        sphere_error=float(np.rad2deg(np.arccos(np.clip(pred @ truth, -1, 1)))),
        azimuth_signed=delta,
        azimuth_error=abs(delta) if defined else None,
    )


def evaluate_scene(name, scene, oracle, raw, heads, gate, setting):
    menu = Menu.from_scene(scene, raw)
    ep = galleries(scene.truth, len(scene.labels))
    photos = Photos(scene, "uniform")
    root = photos.reveal(None, 0)
    base = photos.public(root)
    refs = np.stack([oracle.directions["truth"][q] for q in scene.queries])
    plans = {}
    for ref, future in CELLS:
        pub = planning_inputs(base, ref, future, refs, oracle.oracle_rays)
        plans[ref, future] = root_choices(RootPrefix(root, pub), menu, ep, gate, heads, setting)

    # Every cell reads the same predicted-direction tree, including first-stop absorption.
    actual = revealed_outcomes(photos, menu, ep, gate)
    audit_oracle(actual, menu, raw, len(scene.queries))
    hard = hard_queries(raw)
    if len(hard) != 10:
        raise ValueError(f"{name}: expected exactly 10 published challenge queries")
    cars = []
    for label in scene.labels:
        key = f"{scene.frames[0]}/{name}:{label}"
        cars.append(
            dict(
                scene=name,
                car=label,
                **angle_errors(scene.directions["uniform"][key], oracle.directions["truth"][key]),
            )
        )
    episodes, summary, cases = [], [], []
    for (ref, future), choices in plans.items():
        factors = dict(reference=ref, future=future)
        e, s = geometry_results(scene, name, ep, menu, actual, choices)
        episodes.extend(dict(**factors, **row) for row in e)
        summary.extend(dict(**factors, **row) for row in s)
        for method, choice in choices.items():
            answer, step, meters = selected(actual, menu, choice)
            for j, q in enumerate(scene.queries):
                if q not in hard:
                    continue
                i = choice.route[j]
                first = menu.first[i]
                car = scene.labels[scene.truth[j]]
                others = [c for c in TWINS[name] if c != car] if car in TWINS[name] else []
                viable = (actual.final[menu.first == first, j] == scene.truth[j]).any()
                cases.append(
                    dict(
                        **factors,
                        scene=name,
                        query=q,
                        car=car,
                        method=method,
                        first=scene.frames[first],
                        planned_second=scene.frames[menu.second[i]],
                        step=int(step[j]),
                        meters=float(meters[j]),
                        viable=int(viable and actual.root[j] == ABSTAIN),
                        correct=int(answer[j] == scene.truth[j]),
                        target_az_error=cars[scene.truth[j]]["azimuth_error"],
                        twin=others[0] if others else "",
                        twin_az_error=cars[scene.labels.index(others[0])]["azimuth_error"]
                        if others
                        else None,
                    )
                )
    index = {
        (r["method"], r["query"]): r for r in cases if (r["reference"], r["future"]) == CELLS[0]
    }
    for row in cases:
        control = index[row["method"], row["query"]]
        row["viable_delta"] = row["viable"] - control["viable"]
        row["correct_delta"] = row["correct"] - control["correct"]
    return episodes, summary, cases, cars


def control_lines(records):
    fields = ("scene", "method", "gallery", "query", "first", "second", "step", "outcome")
    return sorted(
        "\t".join([*(str(r[k]) for k in fields), f"{float(r['meters']):.6f}"]) for r in records
    )


def check_control(rows, original=None):
    lines = control_lines(r for r in rows if (r["reference"], r["future"]) == CELLS[0])
    digest = hashlib.sha256(("\n".join(lines) + "\n").encode("utf8")).hexdigest()
    if len(lines) != 822 or digest != CONTROL_SHA:
        raise ValueError("pred/pred control differs from the frozen 822-episode checksum")
    if original is None:
        return
    with gzip.open(original / "validation_episodes.tsv.gz", "rt", encoding="utf8") as f:
        expected = control_lines(
            r
            for r in csv.DictReader(f, delimiter="\t")
            if r["direction"] == "pred/pred" and r["policy"] == "open" and r["method"] in METHODS
        )
    if expected != lines:
        raise ValueError("all-predicted control differs from published open-loop results")


def report(folder, summary, cases, cars):
    lines = [
        "# 高空首帧的两处方向输入",
        "",
        "07、01 场各有 68、69 道参考题。每题各跑四车在库、三车缺席和三车在库。"
        "两种方法都从同一预测方向写入的首帧八槽出发，锁定 28 米内的两个端点。"
        "参考真值只替换独立参考图的方向，机位真值只替换未访问机位的几何方向表，由固定车姿与机位坐标求得。"
        "真实写入与规则 C（2% 档）停机始终使用预测方向。前轮的全真值选路还替换了首帧槽方向，本轮固定了这一项。",
        "",
        "## 同场比较",
        "",
        "各候选库列均为正确 / 误判，每列分母 137。最后两列仅计 20 道四车在库关键题。",
        "",
        "|参考方向|未来机位方向|方法|四车在库|三车缺席|三车在库|可行首步|最终认对|",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for ref, future in CELLS:
        for m in METHODS:
            rs = [
                r for r in summary if (r["reference"], r["future"], r["method"]) == (ref, future, m)
            ]
            hard = [
                r for r in cases if (r["reference"], r["future"], r["method"]) == (ref, future, m)
            ]
            vals = []
            for g in GALLERIES:
                group = [r for r in rs if r["gallery"] == g]
                vals.append(
                    f"{sum(r['correct'] for r in group)} / {sum(r['wrong'] for r in group)}"
                )
            lines.append(
                "|"
                + "|".join(
                    [
                        ref,
                        future,
                        m,
                        *vals,
                        str(sum(r["viable"] for r in hard)),
                        str(sum(r["correct"] for r in hard)),
                    ]
                )
                + "|"
            )
    lines += [
        "",
        "## 20 道题的配对变化",
        "",
        "每格依次为上尾证据 / 加权几何。✓ 表示认对，△ 表示首步可行但最终未认对，· 表示首步不可行。"
        "表头按参考方向、未来机位方向排列。",
        "",
        "|场景|参考题|目标首帧方位误差|pred / pred|pred / true|true / pred|true / true|",
        "|---|---|---:|---|---|---|---|",
    ]
    for name, q in sorted({(r["scene"], r["query"]) for r in cases}):
        rs = {
            (r["reference"], r["future"], r["method"]): r
            for r in cases
            if r["scene"] == name and r["query"] == q
        }

        def mark(r):
            return "✓" if r["correct"] else "△" if r["viable"] else "·"

        vals = [" / ".join(mark(rs[ref, future, m]) for m in METHODS) for ref, future in CELLS]
        label = q.split("/")[0].replace("probe_", "") + q.split(":")[-1]
        lines.append(
            "|"
            + "|".join([name, label, f"{next(iter(rs.values()))['target_az_error']:.1f}°", *vals])
            + "|"
        )
    lines += [
        "",
        "## descent_000 各车方向",
        "",
        "车体系中从车辆指向相机。水平误差取最短圆周角的绝对值，球面误差取两条单位射线间的夹角。",
        "",
        "|场景|车|真值仰角|预测仰角|3D 球面误差|水平方位误差|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in cars:
        vals = [
            f"{r[k]:.1f}°" if r[k] is not None else "未定义"
            for k in ("true_elevation", "pred_elevation", "sphere_error", "azimuth_error")
        ]
        lines.append("|" + "|".join([r["scene"], r["car"], *vals]) + "|")
    lines += [
        "",
        "## 未来机位方向纠正后，哪些目标恢复首步",
        "",
        "参考图保持预测方向。恢复与丢失分别统计从不可行变为可行、从可行变为不可行的题数。"
        "同一场的同车参考题共享一项首帧误差，替换未来机位方向时该场全部候选车同时改变。",
        "",
        "|场景|目标车|水平方位误差|关键题数|上尾恢复 / 丢失|几何恢复 / 丢失|",
        "|---|---|---:|---:|---:|---:|",
    ]
    counts_by_car = {}
    for car in cars:
        rs = [
            r
            for r in cases
            if (r["scene"], r["car"], r["reference"], r["future"])
            == (car["scene"], car["car"], "pred", "true")
        ]
        change = []
        for m in METHODS:
            delta = [r["viable_delta"] for r in rs if r["method"] == m]
            change.append(f"{delta.count(1)} / {delta.count(-1)}")
            counts_by_car[car["scene"], car["car"], m] = delta.count(1)
        lines.append(
            f"|{car['scene']}|{car['car']}|{car['azimuth_error']:.1f}°|"
            f"{len(rs) // 2}|{change[0]}|{change[1]}|"
        )
    extreme = sorted(cars, key=lambda c: c["azimuth_error"])
    for car in (extreme[-1], extreme[0]):
        counts = [counts_by_car[car["scene"], car["car"], m] for m in METHODS]
        lines.extend(
            [
                "",
                f"{car['scene']} 的 {car['car']} 车首帧水平方位误差为 "
                f"{car['azimuth_error']:.1f}°。仅纠正未来机位方向时，上尾证据新增 {counts[0]} 道"
                f"可行首步，加权几何新增 {counts[1]} 道。",
            ]
        )
    lines += [
        "",
        "高仰角下，射线在水平面的投影很短，较小的球面误差也可能对应很大的方位角误差。"
        "两场结果表明整组候选的机位方向影响选路；单辆目标车的方位误差大小不足以判断哪道题会恢复。",
        "",
        "[逐题首步、后续机位与相似替身误差](hard20.tsv) · [分场分库成绩](summary.tsv) · "
        "[全部首次决定](episodes.tsv.gz) · [带符号的角度明细](root_angles.tsv)",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--control-run",
        type=Path,
        help="also compare directly with a previous tail diagnostic directory",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    out = repo / "out"
    data = repo / "data/multicar_descent_orbit_v1"
    cache = out / "experiment8_v1_clean847_features"
    predictors = out / "experiment8_route_predictors_0d5ayows"
    forks = out / "experiment8_two_step_forks_ha0tbioi"
    baseline = out / "experiment8_online_stopping_mw_iponb"
    published = read_json(predictors / "run.json")
    if (
        published["status"] != "complete"
        or sha(forks / "run.json") != published["forks_sha256"]
        or sha(predictors / "heads.npz") != HEAD_SHA
        or sha(predictors / "calibration.json") != SCORING_SHA
    ):
        raise ValueError("expected the frozen 0d5ayows head, scoring and fork archive")
    cfg = read_json(repo / "configs/scene07_osnet_memory_v1.json")
    scenes = load_inputs(
        data, cache, out / "experiment8_predicted_direction_394fk9_c", cfg, "osnet"
    )
    heads = load_frozen_evidence(predictors)
    cal = read_json(predictors / "calibration.json")["selected"]
    setting = cal["geometry_weight"], cal["uncertainty_penalty"]
    gate = frozen_gate(baseline)
    samples = read_json(cache / "features.json")["observations"]
    folder = output_folder(args.out, "experiment8_direction_factors_")
    print("Output:", folder, flush=True)
    info = dict(
        cells=CELLS,
        methods=METHODS,
        root_bank="uniform",
        readout="pred/pred",
        setting=setting,
        control_sha256=CONTROL_SHA,
        heads_sha256=sha(predictors / "heads.npz"),
        gate_sha256=sha(baseline / "calibration.json"),
        forks_sha256=sha(forks / "run.json"),
        cache_sha256=sha(cache / "features.json"),
        script_sha256=sha(Path(__file__)),
    )
    write_json(folder / "run.json", dict(info, status="running"))
    episodes, summary, cases, cars = [], [], [], []
    try:
        for name in SCENES:
            raw = forks / "raw" / (name + ".npz")
            if sha(raw) != published["raw_sha256"][name]:
                raise ValueError(f"{name}: fork replay hash mismatch")
            scene = scenes[name]
            outputs = evaluate_scene(
                name, scene, with_truth(scene, name, data, samples), raw, heads, gate, setting
            )
            for dest, rows in zip((episodes, summary, cases, cars), outputs, strict=True):
                dest.extend(rows)
        check_control(episodes, args.control_run)
        for file, rows in (
            ("episodes.tsv.gz", episodes),
            ("summary.tsv", summary),
            ("hard20.tsv", cases),
            ("root_angles.tsv", cars),
        ):
            write_table(folder / file, rows)
        report(folder, summary, cases, cars)
    except BaseException as exc:
        write_json(folder / "run.json", dict(info, status="incomplete", error=repr(exc)))
        raise
    write_json(folder / "run.json", dict(info, status="complete", control_episodes=822))
    print("Report:", folder / "report.md", flush=True)


if __name__ == "__main__":
    main()
