"""Execute frozen world/belief forwards in batches; the archived NumPy gate stays on the host."""

from dataclasses import fields

import numpy as np
import torch

from .dispersed_board import STATIONS
from .evidence_world_confirm_cal import features
from .evidence_world_model import Packed, read


def configure_replay(models, device, batch_size):
    if batch_size < 1:
        raise ValueError("route batch size must be positive")
    device = torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available in this PyTorch environment")
        # Preserve FP32 neural layers and FP64 slot geometry; disable approximate TF32 matmuls.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    models.world.to(device).eval().requires_grad_(False)
    models.belief.to(device).eval().requires_grad_(False)
    models.route_device = device
    models.route_batch = batch_size
    return models


def move_packed(state, device):
    return Packed(*(getattr(state, f.name).to(device) for f in fields(state)))


def device_arrival(model, belief, parents, actions, before, n, first, depth):
    device = parents.mask.device
    action_tensor = torch.as_tensor(actions, dtype=torch.long, device=device)
    after, weights = model.step(parents, action_tensor)
    _, s, g = read(after)
    b = belief(after)
    # One synchronization per batch. Geometry remains float64. Restore the original
    # belief/weight dtype before the host's frozen entropy and absorption arithmetic.
    block = (
        torch.cat(
            (
                s[:, :n],
                g[:, :n],
                after.near[:, :n],
                after.counts[:, :n].sum(-1),
                b,
                weights.reshape(-1, 1),
            ),
            dim=1,
        )
        .cpu()
        .numpy()
    )
    scores, gaps, near, views, b_host, w = np.split(
        block, [n, 2 * n, 3 * n, 4 * n, 4 * n + b.shape[1]], axis=1
    )
    near = near.astype(bool)
    b_host = b_host.astype(np.float32)
    visited = np.arange(n) == (actions[:, None] // STATIONS)
    if depth == 2:
        visited |= np.arange(n) == (first[:, None] // STATIONS)
    x = features(
        scores,
        gaps,
        near,
        views,
        b_host[:, :n],
        before,
        np.repeat(visited, weights.shape[1], axis=0),
        depth,
    )
    return after, w.reshape(weights.shape).astype(np.float32), x, (scores, gaps, near, b_host)
