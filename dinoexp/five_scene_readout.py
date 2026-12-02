"""Eight-slot geometric readouts, paired comparisons and training-only calibration."""

from collections import defaultdict
from statistics import mean
import numpy as np

from .direction_protocol import TRAIN, angles, HIGH_DEG
from .osnet_slot_memory import CarMemory, READS, unit_rows

LABELS = ("A", "B", "C", "D")
WIDTHS = (10, 20, 30, 45, 60, 90)
READERS = (*READS, "geometry")
COHORTS = {"train": TRAIN, "tuned_scene_07": ("scene_07",), "blind_scene_01": ("scene_01",)}


def fold_plan(samples, cfg):
    descent = [f"descent_{i:03}" for i in range(7)]
    orbit = [f"orbit_{i:03}" for i in range(18)]
    probes = sorted(k for k, s in samples.items() if s["stage"] == "probe")
    high = sorted(
        k
        for k, s in samples.items()
        if s["stage"] == "descent" and angles(s["body_direction"])[1] >= HIGH_DEG
    )

    def sector_queries(stop):
        return [k for k in probes if 180 <= 10 + 20 * int(samples[k]["frame"][-3:]) < stop]

    folds = {
        "descent7": (descent, probes),
        "sector90_opposite": (orbit[:5], sector_queries(270)),
        "half180_opposite": (orbit[:9], sector_queries(360)),
        "orbit_to_high": (orbit, high),
        "natural25": (descent + orbit, probes),
        "natural33": (descent + orbit + list(cfg["tail_frames"]), probes),
    }
    plan = {}
    for name, (frames, queries) in folds.items():
        writes = [s for s in samples.values() if s["frame"] in frames]
        images = {s["rgb_sha256"] for s in writes}
        if (
            not queries
            or not writes
            or set(frames) != {s["frame"] for s in writes}
            or any(samples[k]["rgb_sha256"] in images for k in queries)
        ):
            raise ValueError(f"empty cohort, unknown frame or shared write/query RGB: {name}")
        plan[name] = dict(writes=frames, queries=queries)
    return plan


def direct_and_kernel(bank, features, directions, widths):
    scores = bank.scores(features, directions)
    cosines = directions @ unit_rows(bank.slots["ray"]).T
    angle = np.rad2deg(np.arccos(np.clip(cosines, -1, 1)))
    centers = unit_rows(bank.slots["feature"])
    for width in widths:
        if width <= 0:
            raise ValueError("kernel width must be positive")
        logw = -0.5 * (angle / width) ** 2
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        virtual = w @ centers
        # For an exactly cancelling interpolation, use the nearest observed slot.
        degenerate = np.linalg.norm(virtual, axis=1) < 1e-12
        virtual[degenerate] = centers[np.argmin(angle[degenerate], axis=1)]
        scores[width] = np.einsum("ij,ij->i", features, unit_rows(virtual))
    return scores, angle.min(axis=1)


def build_rows(samples, features, cfg, mode, predicted, widths, encoder):
    if mode not in ("true/true", "pred/pred"):
        raise ValueError("unexpected direction mode")
    frames = defaultdict(list)
    for k, s in samples.items():
        frames[s["frame"]].append(k)
    dims = len(features[next(iter(samples))])
    rows = []
    for task, fold in fold_plan(samples, cfg).items():
        banks = {c: CarMemory("3d_fuse", 8, cfg, feature_dim=dims) for c in LABELS}
        # Companion accumulator for evaluation only. Same geometric merge choices;
        # its feature is the quality-weighted TRUE ray of observations in that slot.
        audit = {c: CarMemory("3d_fuse", 8, cfg, feature_dim=3) for c in LABELS}

        def ray(k):
            return predicted[k] if mode == "pred/pred" else samples[k]["body_direction"]

        for frame in fold["writes"]:
            for k in frames[frame]:
                s = samples[k]
                c = s["identity"].split(":")[-1]
                v = ray(k)
                args = (v, angles(v)[0], s["quality"])
                banks[c].write(features[k], *args)
                audit[c].write(s["body_direction"], *args)
        queries = fold["queries"]
        q = np.stack([features[k] for k in queries])
        directions = np.stack([ray(k) for k in queries])
        gt = np.stack([samples[k]["body_direction"] for k in queries])
        columns, gaps = [], []
        for c in LABELS:
            b = banks[c]
            if not np.array_equal(b.slots["ray"], audit[c].slots["ray"]):
                raise ValueError("audit and appearance slot membership differ")
            scores, _ = direct_and_kernel(b, q, directions, widths)
            columns.append(scores)
            physical = unit_rows(audit[c].slots["feature"].astype(float))
            gaps.append(np.rad2deg(np.arccos(np.clip((gt @ physical.T).max(axis=1), -1, 1))))
        tables = {r: np.column_stack([s[r] for s in columns]) for r in columns[0]}
        for i, k in enumerate(queries):
            s = samples[k]
            truth = s["identity"].split(":")[-1]
            rows.append(
                dict(
                    scene=s["scene"],
                    query=k,
                    truth=truth,
                    task=task,
                    mode=mode,
                    encoder=encoder,
                    gap_deg=float(gaps[LABELS.index(truth)][i]),
                    scores={r: a[i].tolist() for r, a in tables.items()},
                )
            )
    return rows


def gap_bins(gap):
    result = ["all"]
    if gap <= 30:
        result.append("seen_le30")
    if gap > 45:
        result.append("blind_gt45")
    if gap > 60:
        result.append("blind_gt60")
    return result


def gallery_trials(scores, truth):
    trials = []
    for omitted in LABELS:
        idx = max((i for i, c in enumerate(LABELS) if c != omitted), key=scores.__getitem__)
        trials.append(
            dict(
                truth=truth,
                omitted=omitted,
                absent=truth == omitted,
                winner=LABELS[idx],
                score=float(scores[idx]),
            )
        )
    return trials


def open_metrics(trials, threshold):
    absent = [t for t in trials if t["absent"]]
    present = [t for t in trials if not t["absent"]]
    fp = sum(t["score"] >= threshold for t in absent)
    fr = sum(t["score"] < threshold for t in present)
    wrong = sum(t["score"] >= threshold and t["winner"] != t["truth"] for t in present)
    fpr, frr = fp / len(absent), fr / len(present)
    car_recalls = []
    for c in LABELS:
        ts = [t for t in present if t["truth"] == c]
        if ts:
            car_recalls.append(mean(int(t["score"] >= threshold and t["winner"] == c) for t in ts))
    return dict(
        absent_n=len(absent),
        present_n=len(present),
        false_accept=fp,
        false_reject=fr,
        present_wrong_accepted=wrong,
        fpr=fpr,
        frr=frr,
        balanced_accuracy=1 - (fpr + frr) / 2,
        identity_balanced_accuracy=mean([1 - fpr, *car_recalls]),
    )


def fit_threshold(absent, present):
    # Accept ties. Include reject-all and accept-all; prefer fewer false accepts on ties.
    a, p = np.sort(absent), np.sort(present)
    cuts = np.unique(np.r_[a, p, np.nextafter(max(a[-1], p[-1]), np.inf)])
    fp = len(a) - np.searchsorted(a, cuts, side="left")
    fr = np.searchsorted(p, cuts, side="left")
    loss = fp * len(p) + fr * len(a)
    return float(cuts[np.lexsort((-cuts, fp, loss))[0]])


def balanced_hits(rows, reader):
    by_car = defaultdict(list)
    for row in rows:
        by_car[row["truth"]].append(int(LABELS[np.argmax(row["scores"][reader])] == row["truth"]))
    return mean(mean(hits) for hits in by_car.values())


def train_lock(rows):
    if {r["scene"] for r in rows} != set(TRAIN) or any(r["mode"] != "true/true" for r in rows):
        raise ValueError("calibration requires exclusively the three truth-mode train scenes")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["encoder"], r["scene"], r["task"])].append(r)
    objectives = {w: mean(balanced_hits(group, w) for group in groups.values()) for w in WIDTHS}
    width = max(WIDTHS, key=objectives.get)
    thresholds = {}
    for encoder in sorted({r["encoder"] for r in rows}):
        thresholds[encoder] = {}
        for name in READERS:
            reader = width if name == "geometry" else name
            a, p = [], []
            for r in rows:
                if r["encoder"] != encoder:
                    continue
                for t in gallery_trials(r["scores"][reader], r["truth"]):
                    (a if t["absent"] else p).append(t["score"])
            thresholds[encoder][name] = fit_threshold(a, p)
    return dict(
        train_scenes=list(TRAIN),
        mode="true/true",
        width_deg=width,
        width_train_macro_recall=objectives,
        thresholds=thresholds,
    )


def locked_rows(rows, width):
    for r in rows:
        scores = {reader: r["scores"][reader] for reader in READS}
        scores["geometry"] = r["scores"][width]
        yield dict(r, scores=scores)
