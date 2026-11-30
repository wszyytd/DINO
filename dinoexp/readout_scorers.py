"""Frozen scorers for a preselected, identical set of vehicle photos."""

import numpy as np
from PIL import Image

from .memory_retention import open_crop
from .readout_benchmark import CROPS, READERS
from .region_ab_data import sha

OSNET_SHA256 = "4aaad3e5db648618b0df3d2ff21c61323985ff9e50194c3d2edd4fb87c92d91f"


def osnet_input(crop):
    # OMZ's original ONNX expects RGB. The channel reversal applies to converted IR only.
    rgb = crop.convert("RGB").resize((208, 208), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None])


def load_osnet(path):
    from openvino import Core

    if sha(path) != OSNET_SHA256:
        raise ValueError("expected official vehicle-reid-0001 original ONNX")
    core = Core()
    model = core.read_model(str(path))
    model.reshape({model.input(0): [1, 3, 208, 208]})
    compiled = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})

    def embed(crop):
        values = np.asarray(compiled([osnet_input(crop)])[compiled.output(0)], dtype=np.float32)
        norm = np.linalg.norm(values)
        if values.shape != (1, 512) or not np.isfinite(norm) or norm <= 0:
            raise ValueError("invalid OSNet embedding")
        return values[0] / norm

    return embed


def osnet_crops(root, s, crops=CROPS):
    for name in crops:
        box = s["loose" if name == "loose" else "tight"]
        yield name, open_crop(root, dict(s, bbox=box), foreground=name == "foreground")


def reader_logits(models, observations, queries, questions):
    import torch
    from .multiscene_heading_replay import score_prototypes

    writes = list(observations)
    ops, masks = (
        torch.stack(items) for items in zip(*(observations[k] for k in writes), strict=True)
    )
    refs, valid = (
        torch.stack(items) for items in zip(*(queries[q["query"]] for q in questions), strict=True)
    )
    selections = [q["gallery"] for q in questions]
    out = {}
    for name in READERS:
        model = models[name]
        slots = model.update(ops[:, None], masks[:, None])["slots"][:, 0]
        logits, seen = score_prototypes(
            model, refs, valid, selections, dict(zip(writes, slots, strict=True))
        )
        if not seen.all():
            raise ValueError("missing clean prototype")
        out[name] = logits.tolist()
    return out


def score_group(group, root, runtime, models, embed, *, crops=CROPS):
    import torch
    from .dense_views import prepare_reference
    from .evidence_query_data import pixel_hash
    from .evidence_query_prepare import encode_crop
    from .routing_foreground import keys_from_sample, spatial_cosines

    questions = group["questions"]
    use_readers = models is not None and "archived_readers" not in questions[0]
    query_ids = {q["query"] for q in questions}
    observations, queries, dino, osnet = {}, {}, {}, {}
    if runtime.cfg["layers"][-1] != 12:
        raise ValueError("expected final DINOv2 ViT-B/14 block")
    for k, s in group["samples"].items():
        crop = open_crop(root, s, foreground=True)
        if use_readers and k in query_ids:
            raw, _, tokens, valid = runtime.reference(crop, pixel_hash(crop))
            raw = raw[0]
            queries[k] = runtime.tensor(tokens), runtime.tensor(valid)
        else:
            photo = prepare_reference(crop, runtime.cfg["image_size"])[0]
            raw = runtime.tensor(runtime.raw([photo])[0])
            if use_readers:
                tokens, valid = encode_crop(runtime, crop, "observations")
                observations[k] = runtime.tensor(tokens), runtime.tensor(valid)
        dino[k] = keys_from_sample(runtime, root, s, raw)
        osnet[k] = {name: embed(image) for name, image in osnet_crops(root, s, crops)}
    native = reader_logits(models, observations, queries, questions) if use_readers else {}
    rows = []
    for i, q in enumerate(questions):
        key = q["query"]
        bank = [p["sample"] for p in q["gallery"]]
        scores = {r: logits[i] for r, logits in native.items()}
        scores.update(q.get("archived_readers", {}))
        for name in crops:
            scores["osnet_" + name] = [float(osnet[key][name] @ osnet[k][name]) for k in bank]
        mean_bank = torch.stack([dino[k]["foreground_mean"] for k in bank])
        means = dino[key]["foreground_mean"][None] @ mean_bank.T
        grids = torch.stack([dino[k]["foreground_grid"] for k in bank])
        grid = spatial_cosines(dino[key]["foreground_grid"][None], grids, means)
        scores.update(dino_mean=means[0].tolist(), dino_grid=grid[0].tolist())
        rows.append(
            dict(query=key, scene=q["scene"], truth=q["truth"], gallery=q["gallery"], scores=scores)
        )
    return rows
