"""Fixed photo cohorts, crop geometry and paired identity metrics for the readout comparison."""

from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from PIL import Image

from .core import checked_path
from .memory_retention import angular_gap, open_crop
from .multicar_collection import root_hashes, validate_scene
from .region_ab_data import read_json, sha
from .region_geometry import clip_box
from .search_episodes import json_rows

READERS = ("experiment7", "epoch100")
PAIR_SHA = "5ece0f4e8a48a9e5661b31dd15a12615d1a979762b724b3019f22640a3350a75"
READER_RUN = Path("out/experiment8_multiscene_heading_1rretja0/run.json")
READER_RUN_SHA = "68f015b93a16eed8eddaebb42be6f975b1194279f5b2e62b119e89b6118882d9"
CROPS = ("foreground", "tight", "loose")


def padded(box, size, fraction):
    x, y, r, b = box
    dx, dy = fraction * (r - x), fraction * (b - y)
    return clip_box((x - dx, y - dy, r + dx, b + dy), size)


def nearest_gallery(query, samples, banks):
    gallery = []
    for keys in banks:
        key = min(keys, key=lambda k: angular_gap(query["azimuth"], samples[k]["azimuth"]))
        gallery.append(dict(sample=key, gap=angular_gap(query["azimuth"], samples[key]["azimuth"])))
    return gallery


def seal_group(questions, samples, expected):
    if Counter(r["truth"] for r in questions) != expected or len(
        {r["query"] for r in questions}
    ) != len(questions):
        raise ValueError("cohort counts or unique query IDs differ from the fixed protocol")
    queries = {r["query"] for r in questions}
    writes = {p["sample"] for r in questions for p in r["gallery"]}
    if {samples[k]["rgb_sha256"] for k in queries} & {samples[k]["rgb_sha256"] for k in writes}:
        raise ValueError("query and write streams share an RGB")
    for r in questions:
        q = samples[r["query"]]
        if q["identity"] != f"{r['scene']}:{r['truth']}":
            raise ValueError("query label differs from annotation")
        for car, pick in zip(expected, r["gallery"], strict=True):
            s = samples[pick["sample"]]
            if s["identity"] != f"{r['scene']}:{car}" or not isclose(
                angular_gap(q["azimuth"], s["azimuth"]), pick["gap"]
            ):
                raise ValueError("selected prototype identity or angle mismatch")
    selected = {}
    for k in sorted(queries | writes):
        s = samples[k]
        selected[k] = dict(s, loose=padded(s["tight"], s["size"], 0.15))
    return dict(labels=list(expected), questions=questions, samples=selected)


def street_group(root, pairs_path, plan):
    if sha(pairs_path) != PAIR_SHA:
        raise ValueError("expected the archived identity-pair gallery and native logits")
    samples = {k: s for route in plan["routes"] for k, s in route["samples"].items()}
    qs = []
    for r in read_json(pairs_path):
        if not r["clean17"]:
            continue
        c = r["conditions"]["clean"]  # skip_boundary/full_true at the final write.
        if (
            not c["near"]
            or samples[r["query"]]["boundary"]
            or any(samples[p["sample"]]["boundary"] or p["gap"] > 25 for p in c["gallery"])
        ):
            raise ValueError("unexpected street cohort or clipped prototype")
        native = {}
        for name, cell in zip(READERS, ("7/7", "100/100"), strict=True):
            scores = c["scores"][cell]
            native[name] = [scores[x] for x in ("A", "B", "null")]
        qs.append(
            dict(
                scene=r["scene"],
                query=r["query"],
                truth=r["car"],
                gallery=c["gallery"],
                archived_readers=native,
            )
        )
    keys = {q["query"] for q in qs} | {p["sample"] for q in qs for p in q["gallery"]}
    directories = {Path(samples[k]["image"]).parent.parent for k in keys}
    for directory in directories:
        for frame in json_rows(checked_path(root, (directory / "frames.jsonl").as_posix())):
            for uid, obj in frame["objects"].items():
                key = f"{frame['state_id']}/{uid}"
                if key in keys:
                    sample = samples[key]
                    if (
                        sample["image"] != frame["image_path"]
                        or obj["mask"] != sample["mask"]
                        or obj["quality"]["touches_boundary"]
                    ):
                        raise ValueError(f"street annotations differ for {key}")
                    sample["tight"] = obj["quality"]["bbox_xyxy"]
    return seal_group(qs, samples, {"A": 11, "B": 6})


def verify_assets(root, group):
    for s in group["samples"].values():
        open_crop(root, s, foreground=True)
        with Image.open(checked_path(root, s["mask"]["path"])) as mask:
            if list(mask.getbbox() or ()) != s["tight"]:
                raise ValueError(f"mask and recorded tight box differ: {s['mask']['path']}")


def orbit_inventory(root):
    manifest = read_json(root / "dataset_manifest.json")
    if root_hashes(root) != read_json(root / "dataset.sha256.json"):
        raise ValueError("multicar root metadata changed")
    (case,) = [c for c in manifest["cases"] if c["scene_id"] == "scene_07" and c["split"] == "val"]
    cfg = manifest["config"]
    expected_vehicles = {
        "A": "vehicle.dodgecop.charger",
        "B": "vehicle.lincoln.mkz",
        "C": "vehicle.dodge.charger",
        "D": "vehicle.mini.cooper",
    }
    if {v["identity"]: v["blueprint"] for v in case["candidates"]} != expected_vehicles:
        raise ValueError("scene_07 vehicle assignments differ from the recorded four-car cohort")
    validate_scene(
        root, case, cfg
    )  # Recomputes masks, geometry, quality and clean write/probe index.
    size = [cfg["capture"]["width"], cfg["capture"]["height"]]
    samples, probes, poses = {}, [], {}
    banks = {k: [] for k in "ABCD"}
    for row in json_rows(root / case["path"] / "frames.jsonl"):
        for uid, obj in sorted(row["objects"].items()):
            if obj["quality"]["quality_tier"] != "clean":
                continue
            f = row["state_id"]
            k = f"{f}/{uid}"
            car = uid.rsplit(":", 1)[-1]
            poses[k] = (row["camera_pose"], obj["center"], obj["pose"])
            samples[k] = dict(
                image=row["image_path"],
                rgb_sha256=row["rgb_sha256"],
                frame=f,
                mask=obj["mask"],
                bbox=padded(obj["quality"]["bbox_xyxy"], size, 0.04),
                identity=uid,
                azimuth=obj["azimuth"],
                size=size,
                tight=obj["quality"]["bbox_xyxy"],
            )
            if row["stage"] == "probe":
                probes.append((k, car))
            elif row["stage"] in ("descent", "orbit"):
                banks[car].append(k)
            else:
                raise ValueError("unknown camera stage")
    return case, samples, probes, banks, poses


def orbit_group(root):
    case, samples, probes, banks, _ = orbit_inventory(root)
    qs = [
        dict(
            scene=case["scene_id"],
            query=k,
            truth=car,
            gallery=nearest_gallery(samples[k], samples, banks.values()),
        )
        for k, car in probes
    ]
    group = seal_group(qs, samples, {"A": 18, "B": 18, "C": 16, "D": 18})
    return dict(
        group, vehicles=case["candidates"], clean_writes={k: len(v) for k, v in banks.items()}
    )


def make_plan(args):
    if args.cohort == "scene07":
        if sha(READER_RUN) != READER_RUN_SHA:
            raise ValueError("archived Reader checkpoint manifest changed")
        root = args.multicar_data
        return {"scene07": orbit_group(root)}, {"scene07": root}, read_json(READER_RUN)

    pair_run = read_json(args.pairs / "run.json")
    pose = Path(pair_run["reference"])
    provenance = read_json(pose / "run.json")
    heading = Path(provenance["source"])
    old = read_json(heading / "run.json")
    plan = read_json(heading / "plan.json")
    street = args.street_data or Path(old["data"])
    if (
        pair_run["status"] != "complete"
        or sha(pose / "run.json") != pair_run["reference_run_sha256"]
        or sha(heading / "run.json") != provenance["archive_sha256"]["run.json"]
        or sha(heading / "plan.json") != provenance["archive_sha256"]["plan.json"]
        or sha(street / "dataset_manifest.json") != pair_run["dataset_sha256"]
        or pair_run["dataset_sha256"] != plan["dataset_sha256"]
        or pair_run["checkpoints"] != old["checkpoints"]
    ):
        raise ValueError("archived source or dataset mismatch")
    groups = {"street17": street_group(street, args.pairs / "pairs.json", plan)}
    roots = {"street17": street}
    if args.cohort == "both":
        groups["scene07"] = orbit_group(args.multicar_data)
        roots["scene07"] = args.multicar_data
    return groups, roots, old


def street_asset_audit(root, group):
    """Check every unique required path, even when both RGB and mask are missing."""
    files = {}
    sample_files = {}
    for key, photo in group["samples"].items():
        names = []
        for role, name, expected in (
            ("rgb", photo["image"], photo["rgb_sha256"]),
            ("mask", photo["mask"]["path"], photo["mask"]["sha256"]),
        ):
            names.append(name)
            if name not in files:
                path = checked_path(root, name)
                actual = sha(path) if path.is_file() else None
                files[name] = dict(
                    role=role, expected=expected, actual=actual, ok=actual == expected
                )
            if files[name]["expected"] != expected:
                raise ValueError(f"conflicting expected hashes for {name}")
        sample_files[key] = names
    incomplete = {}
    for q in group["questions"]:
        keys = [q["query"], *(p["sample"] for p in q["gallery"])]
        missing = sorted({s for k in keys for s in sample_files[k] if not files[s]["ok"]})
        if missing:
            incomplete[q["query"]] = missing
    return dict(files=files, incomplete=incomplete, total=len(group["questions"]))


def evaluate(group, rows):
    labels = group["labels"]
    if [r["query"] for r in rows] != [q["query"] for q in group["questions"]]:
        raise ValueError("score rows differ from fixed plan")
    methods = list(rows[0]["scores"])
    modes = {}
    for mode in ("closed", "with_null"):
        metrics = {}
        for method in methods if mode == "closed" else READERS:
            options = labels + (["Null"] if mode == "with_null" else [])
            matrix = {k: dict.fromkeys(options, 0) for k in labels}
            for q, r in zip(group["questions"], rows, strict=True):
                scores = r["scores"][method]
                if len(scores) != len(labels) + (method in READERS) or not all(
                    map(isfinite, scores)
                ):
                    raise ValueError(f"invalid {method} scores for {r['query']}")
                pred = options[max(range(len(options)), key=scores.__getitem__)]
                r.setdefault("predictions", {}).setdefault(mode, {})[method] = pred
                matrix[q["truth"]][pred] += 1
            recalls = {
                k: dict(correct=v[k], n=sum(v.values()), recall=v[k] / sum(v.values()))
                for k, v in matrix.items()
            }
            changes = {}
            for reader in READERS:
                flips = {"corrected": [], "broken": []}
                for q, r in zip(group["questions"], rows, strict=True):
                    base_scores = r["scores"][reader]
                    old = options[max(range(len(options)), key=base_scores.__getitem__)]
                    new = r["predictions"][mode][method]
                    if (old == q["truth"]) != (new == q["truth"]):
                        flips["corrected" if new == q["truth"] else "broken"].append(r["query"])
                changes[reader] = flips
            metrics[method] = dict(
                by_car=recalls,
                macro_recall=mean(v["recall"] for v in recalls.values()),
                correct=sum(v["correct"] for v in recalls.values()),
                confusion=matrix,
                vs_reader=changes,
            )
        modes[mode] = metrics
    return modes
