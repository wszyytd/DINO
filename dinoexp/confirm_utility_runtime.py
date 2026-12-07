"""Read-only reuse of a matching run and atomic, per-reference replay output."""

import csv
import gzip
import json
from pathlib import Path

import torch

from .confirm_cal_training import fold_names
from .confirm_utility_oof import GALLERIES, SETTING
from .direction_protocol import TRAIN
from .dispersed_board import LAYOUTS
from .evidence_world_closed import Models
from .evidence_world_heads import Belief
from .evidence_world_model import WorldModel
from .region_ab_data import read_json, sha


def validate_source(folder, manifest):
    info = read_json(folder / "run.json")
    for key in (
        "scenes",
        "source_world",
        "source_calibration",
        "source_prefixes",
        "gate",
        "shortlist",
        "direction",
        "budget_m",
        "distance",
        "layouts",
    ):
        if json.dumps(info[key], sort_keys=True) != json.dumps(manifest[key], sort_keys=True):
            raise ValueError(f"incompatible source run: {key}")

    def portable(hashes):
        return {k.replace(chr(92), "/"): v for k, v in hashes.items()}

    if portable(info["verified"]) != portable(manifest["verified"]):
        raise ValueError("different source archives")
    if info.get("status") not in ("running", "incomplete", "complete"):
        raise ValueError("source run has no replay artifacts")
    return info


def source_inventory(folder, scenes):
    with (folder / "precision_by_reference.tsv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    keys = set()
    for row in rows:
        for k in ("layout", "correct", "wrong"):
            row[k] = int(row[k])
        keys.add((row["scene"], row["query"], row["gallery"], row["layout"]))
        if min(row["correct"], row["wrong"]) < 0 or (
            row["gallery"] == "absent3" and row["correct"]
        ):
            raise ValueError("invalid real-confirmation counts")
    expected = {
        (s, name, g, q % len(LAYOUTS))
        for s in TRAIN
        for q, name in enumerate(scenes[s].queries)
        for g in GALLERIES
    }
    if keys != expected or len(rows) != len(expected):
        raise ValueError("incomplete source precision inventory")
    return rows


def load_fold(path, held, expected_sha=None):
    if expected_sha and sha(path) != expected_sha:
        raise ValueError(f"changed fold checkpoint: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["held"] != held or tuple(payload["fit"]) != fold_names(held):
        raise ValueError("fold checkpoint trained on different scenes")
    world, belief = WorldModel(branches=payload["world"]["logits.bias"].numel()), Belief()
    for name, head in (("world", world), ("belief", belief)):
        head.load_state_dict(payload[name], strict=True)
        head.eval().requires_grad_(False)
    if float(belief.temperature) != 1.5:
        raise ValueError("changed frozen belief temperature")
    return Models(world, belief, None, None, None, SETTING)


def part_path(folder, held, query):
    return Path(folder) / "parts" / f"{held}_{query:03d}.json.gz"


def write_part(path, signature, result):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=1) as stream:
        json.dump(
            {"signature": signature, "result": result},
            stream,
            allow_nan=False,
            separators=(",", ":"),
        )
    tmp.replace(path)


def read_part(path, signature):
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf8") as stream:
        part = json.load(stream)
    return part["result"] if part["signature"] == signature else None
