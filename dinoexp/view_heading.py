"""Predict the directed vehicle-relative view from one foreground feature grid."""

import math
from collections import defaultdict
from statistics import mean, median

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F

from .core import checked_path
from .dense_views import prepare_reference
from .memory_retention import angular_gap, open_crop
from .prototype_memory import SEQUENCES
from .routing_foreground import foreground_keys, foreground_patch_weights


class ViewHeading(nn.Module):
    def __init__(self, input_dim=768, output_dim=2):
        super().__init__()
        self.input_dim = input_dim
        self.cell_projection = nn.Sequential(nn.Linear(input_dim, 32), nn.GELU())
        self.heading = nn.Sequential(nn.Linear(16 * 32, 64), nn.GELU(), nn.Linear(64, output_dim))

    def forward(self, grids):
        cells = self.cell_projection(grids * math.sqrt(self.input_dim))
        return F.normalize(self.heading(cells.flatten(1)), dim=-1)


def heading_targets(angles, device=None):
    radians = torch.deg2rad(torch.as_tensor(angles, dtype=torch.float32, device=device))
    return torch.stack((radians.sin(), radians.cos()), dim=-1)


def angle_metrics(truth, predicted):
    errors = [angular_gap(a, b) for a, b in zip(truth, predicted, strict=True)]
    return dict(n=len(errors), mae_deg=mean(errors), median_deg=median(errors),
                within_25=sum(e <= 25 for e in errors), opposite_135=sum(e >= 135 for e in errors))


def crop_variants(crop, mask, azimuth, hflip):
    yield crop, mask, azimuth
    if hflip:
        yield ImageOps.mirror(crop), ImageOps.mirror(mask), -azimuth


@torch.no_grad()
def _encode_batch(runtime, pictures, masks, size):
    raw = runtime.raw(pictures)
    grids = []
    for features, mask in zip(raw, masks, strict=True):
        tokens = runtime.tensor(features[-1])
        weights = runtime.tensor(foreground_patch_weights(mask, size))
        grid = foreground_keys(tokens, weights)["foreground_grid"]
        grids.append(grid.to(device="cpu", dtype=torch.float16))
    return torch.stack(grids)


def encode_grids(runtime, root, samples, batch_size, *, hflip=False):
    size = runtime.cfg["image_size"]
    if runtime.cfg["layers"][-1] != 12:
        raise ValueError("view heading expects the final DINOv2 block")
    pictures, masks, batches, angles = [], [], [], []
    for sample in samples:
        crop = open_crop(root, sample, foreground=True)
        with Image.open(checked_path(root, sample["mask"]["path"])) as image:
            mask = image.crop(sample["bbox"]).convert("L").point(lambda value: 255 if value else 0)
        for photo, foreground, azimuth in crop_variants(crop, mask, sample["azimuth"], hflip):
            pictures.append(prepare_reference(photo, size)[0])
            masks.append(foreground)
            angles.append(azimuth)
            if len(pictures) == batch_size:
                batches.append(_encode_batch(runtime, pictures, masks, size))
                pictures.clear()
                masks.clear()
    if pictures:
        batches.append(_encode_batch(runtime, pictures, masks, size))
    return torch.cat(batches), angles


@torch.no_grad()
def predict_angles(model, grids, batch_size):
    model.eval()
    device = next(model.parameters()).device
    angles = []
    for batch in grids.split(batch_size):
        direction = model(batch.to(device, dtype=torch.float32))
        degrees = torch.rad2deg(torch.atan2(direction[:, 0], direction[:, 1]))
        angles.extend(degrees.cpu().tolist())
    return angles


def fit_heading(model, grids, angles, validation, *, epochs, batch_size, lr, seed):
    device = next(model.parameters()).device
    targets = heading_targets(angles)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    shuffle = torch.Generator().manual_seed(seed)
    val_grids, val_angles = validation
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.
        for ids in torch.randperm(len(grids), generator=shuffle).split(batch_size):
            pred = model(grids[ids].to(device, dtype=torch.float32))
            loss = (1 - (pred * targets[ids].to(device)).sum(-1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ids)
        val = angle_metrics(val_angles, predict_angles(model, val_grids, batch_size))
        history.append(dict(epoch=epoch, train_loss=total_loss / len(grids), multiscene_val=val))
        print(f"Epoch {epoch}/{epochs}: train loss {history[-1]['train_loss']:.4f}, "
              f"multiscene val MAE {val['mae_deg']:.2f} deg, within 25 deg {val['within_25']}/{val['n']}",
              flush=True)
    return history


def rear_rankings(records):
    rows = []
    write_cameras = set(SEQUENCES["repeat_after_four"][0])
    banks = defaultdict(dict)
    for record in records:
        if record["camera_index"] in write_cameras:
            banks[record["scene"], record["identity"]][record["camera_index"]] = record["predicted_azimuth"]
    for probe in records:
        if probe["camera_index"] != 11 or not probe["identity"].endswith(":B"):
            continue
        for (scene, identity), writes in sorted(banks.items()):
            if scene != probe["scene"]:
                continue
            gaps = {cam: angular_gap(probe["predicted_azimuth"], angle) for cam, angle in writes.items()}
            if not {12, 22, 23}.issubset(gaps):
                raise ValueError(f"{identity}: B/11 requires prototype cameras 12, 22 and 23")
            nearest = min(gaps, key=lambda cam: (gaps[cam], cam))
            rows.append(dict(scene=scene, candidate=identity, nearest_write=nearest, gaps_deg=gaps,
                             rear_beats_opposites=gaps[12] < min(gaps[22], gaps[23])))
    return rows
