"""One normalized XYZ head on frozen DINOv2 grids, two paired loss weightings."""

import time

import numpy as np
import torch
from PIL import Image

from .core import checked_path
from .dense_views import prepare_reference
from .direction_protocol import angles, HIGH_DEG, mirror_direction
from .memory_retention import angular_gap, open_crop
from .view_direction_readout import sphere_gap
from .view_heading import ViewHeading, encode_grids, _encode_batch


def training_data(runtime, root, samples, batch):
    grids, encoded_angles = encode_grids(runtime, root, samples, batch, hflip=True)
    targets, expected_angles = [], []
    for s in samples:
        ray = s["body_direction"]
        targets.extend((ray, mirror_direction(ray)))
        expected_angles.extend((s["azimuth"], -s["azimuth"]))
    if encoded_angles != expected_angles or len(grids) != len(targets):
        raise ValueError("mirrored image/label order differs")
    return grids, torch.tensor(targets, dtype=torch.float32)


def elevation_weights(targets, balanced):
    high = targets[:, 2] >= np.sin(np.deg2rad(HIGH_DEG))
    n = len(high)
    count = int(high.sum())
    if not 0 < count < n:
        raise ValueError("both elevation bands must occur in training")
    if not balanced:
        return torch.ones(n)
    return torch.where(high, n / (2 * count), n / (2 * (n - count)))


def fit(grids, targets, *, balanced, epochs, batch, lr, seed, device):
    torch.manual_seed(seed)
    model = ViewHeading(input_dim=grids.shape[-1], output_dim=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    weights = elevation_weights(targets, balanced)
    shuffle = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for ids in torch.randperm(len(grids), generator=shuffle).split(batch):
            pred = model(grids[ids].to(device, dtype=torch.float32))
            loss = ((1 - (pred * targets[ids].to(device)).sum(-1)) * weights[ids].to(device)).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite direction loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        history.append(dict(epoch=epoch, loss=total / len(grids)))
    return model.eval(), history


@torch.inference_mode()
def predict(model, grids, samples, batch):
    device = next(model.parameters()).device
    rays = torch.cat(
        [model(g.to(device, dtype=torch.float32)).cpu() for g in grids.split(batch)]
    ).numpy()
    if not np.allclose(np.linalg.norm(rays, axis=-1), 1, rtol=0, atol=1e-5):
        raise ValueError("nonfinite or nonunit direction prediction")
    rows = []
    for s, vec in zip(samples, rays, strict=True):
        actual = s["body_direction"]
        vec = vec.astype(float)
        predicted = (vec / np.linalg.norm(vec)).tolist()
        az, el = angles(actual)
        paz, pel = angles(predicted)
        rows.append(
            dict(
                key=s["key"],
                scene=s["scene"],
                stage=s["stage"],
                identity=s["identity"],
                frame=s["frame"],
                rgb_sha256=s["rgb_sha256"],
                body_direction=actual,
                predicted_direction=predicted,
                azimuth=az,
                elevation=el,
                legacy_azimuth=s["azimuth"],
                predicted_azimuth=paz,
                predicted_elevation=pel,
                sphere_error=sphere_gap(actual, predicted),
                azimuth_error=angular_gap(az, paz),
                elevation_error=abs(el - pel),
            )
        )
    return rows


def direction_metrics(rows):
    metrics = []
    for scene in sorted({r["scene"] for r in rows}):
        for high in (False, True):
            band = [r for r in rows if r["scene"] == scene and (r["elevation"] >= HIGH_DEG) == high]
            if not band:
                continue
            stats = {}
            for field in ("sphere_error", "azimuth_error", "elevation_error"):
                values = np.array([r[field] for r in band])
                stats[field] = dict(
                    mean=float(values.mean()),
                    median=float(np.median(values)),
                    p90=float(np.percentile(values, 90)),
                    max=float(values.max()),
                )
            metrics.append(
                dict(
                    scene=scene,
                    band="high" if high else "low",
                    n=len(band),
                    frames=len({r["rgb_sha256"] for r in band}),
                    azimuth_opposite_135=sum(r["azimuth_error"] >= 135 for r in band),
                    sphere_opposite_135=sum(r["sphere_error"] >= 135 for r in band),
                    **stats,
                )
            )
    return metrics


@torch.inference_mode()
def latency(runtime, model, root, sample, grid):
    # Decode and segment once. Include resizing, normalization, foreground pooling
    # and device transfers of the actual encoder path in end-to-end timing.
    crop = open_crop(root, sample, foreground=True)
    with Image.open(checked_path(root, sample["mask"]["path"])) as im:
        mask = im.crop(sample["bbox"]).convert("L")
    size = runtime.cfg["image_size"]
    device = runtime.device
    ready = grid[None].to(device, dtype=torch.float32)

    def full():
        photo = prepare_reference(crop, size)[0]
        encoded = _encode_batch(runtime, [photo], [mask], size)
        return model(encoded.to(device, dtype=torch.float32))

    timings = {}
    for name, call in (("head_only", lambda: model(ready)), ("dino_grid_head", full)):
        for _ in range(3):
            call()
        ms = []
        for _ in range(12):
            torch.cuda.synchronize(device)
            t = time.perf_counter()
            call()
            torch.cuda.synchronize(device)
            ms.append((time.perf_counter() - t) * 1000)
        timings[name] = dict(median_ms=float(np.median(ms)), p90_ms=float(np.percentile(ms, 90)))
    return dict(
        device=torch.cuda.get_device_name(device),
        crop=sample["key"],
        batch=1,
        warmup=3,
        repeats=12,
        **timings,
    )
