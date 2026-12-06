"""Batched, object-local transition in the sufficient statistics of 3d_fuse@8.

The packed state is the public policy interface. Photographs, global identities,
case metadata and evaluator handles are deliberately absent from this interface.
"""

from dataclasses import dataclass, fields
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .evidence_world_data import State, training_scenes

SLOTS = 8
CARS = 4
ACTION_DIM = 8
EMBED_DIM = 32
MERGE = math.cos(math.radians(22.5))


@dataclass(frozen=True)
class Packed:
    mask: torch.Tensor
    near: torch.Tensor
    counts: torch.Tensor
    quality: torch.Tensor
    rays: torch.Tensor
    gram: torch.Tensor
    vote: torch.Tensor
    world: torch.Tensor
    ref: torch.Tensor

    def take(self, index):
        return Packed(*(getattr(self, f.name)[index] for f in fields(self)))


def pack(states):
    b = len(states)
    mask = np.zeros((b, CARS), bool)
    near = np.zeros_like(mask)
    counts = np.zeros((b, CARS, SLOTS), np.int64)
    quality = np.zeros_like(counts, dtype=float)
    rays = np.zeros((*counts.shape, 3))
    gram = np.zeros((b, CARS, 9, 9))
    vote = np.zeros((b, CARS, 2))
    world = np.zeros((b, CARS, 25, 3))
    for i, state in enumerate(states):
        if not 1 <= len(state.cars) <= CARS:
            raise ValueError("unsupported gallery size")
        for c, car in enumerate(state.cars):
            n = len(car.counts)
            mask[i, c] = True
            near[i, c] = car.near_observed
            counts[i, c, :n] = car.counts
            quality[i, c, :n] = car.quality
            rays[i, c, :n] = car.rays
            gram[i, c, : n + 1, : n + 1] = car.gram
            vote[i, c] = car.vote.real, car.vote.imag
            world[i, c] = car.world_rays
    tensors = (
        mask,
        near,
        counts,
        quality,
        rays,
        gram,
        vote,
        world,
        np.stack([s.ref for s in states]),
    )
    return Packed(*(torch.as_tensor(x) for x in tensors))


def _angles(rays, ref):
    # atan2 has finite gradients at aligned unit vectors and returns exact endpoint angles.
    rays = F.normalize(rays, dim=-1)
    ref = ref.expand_as(rays)
    cross = torch.linalg.cross(rays, ref)
    dot = (rays * ref).sum(-1)
    dot = torch.where(rays.abs().sum(-1) > 0, dot, torch.ones_like(dot))
    return torch.rad2deg(torch.atan2(cross.norm(dim=-1), dot))


def _slot_values(state):
    occupied = state.counts > 0
    norms = state.gram.diagonal(dim1=-1, dim2=-2)[..., 1:].clamp_min(1e-16).sqrt()
    cos = (state.gram[..., 0, 1:] / norms).masked_fill(~occupied, 0.0)
    ang = _angles(state.rays, state.ref[:, None, None, :]).masked_fill(~occupied, 180.0)
    return occupied, cos, ang


def read(state):
    occupied, cos, ang = _slot_values(state)
    return cos, cos.masked_fill(~occupied, -torch.inf).amax(-1), ang.amin(-1)


def _locations(state, actions):
    action = torch.as_tensor(actions, dtype=torch.long, device=state.mask.device)
    idx = torch.arange(len(action), device=action.device)
    return idx, action // 24, action % 24 + 1


def _estimated(world, vote):
    length = vote.norm(dim=-1, keepdim=True)
    identity = torch.cat((torch.ones_like(length), torch.zeros_like(length)), -1)
    heading = torch.where(length > 1e-10, vote / length.clamp_min(1e-10), identity)
    x, y, z = world.unbind(-1)
    c, s = heading.unbind(-1)
    return torch.stack((x * c + y * s, y * c - x * s, z), -1)


def _transform(rays, occupied, arrival):
    """Linear map from eight old slots + arrival to the post-write insertion order."""
    b = len(rays)
    ix = torch.arange(b, device=rays.device)
    centers = F.normalize(torch.cat((rays, arrival[:, None]), 1), dim=-1)
    sims = centers @ centers.transpose(1, 2)
    nearest_cos, nearest = sims[:, :8, 8].masked_fill(~occupied, -2.0).max(-1)
    ii, jj = torch.triu_indices(9, 9, 1, device=rays.device)
    best = sims[:, ii, jj].argmax(-1)
    near = nearest_cos >= MERGE
    merge = near | occupied.all(-1)
    # Upper triangle indices follow the frozen writer's deterministic tie order.
    first = torch.where(near, nearest, ii[best])
    second = torch.where(near, 8, jj[best])
    keep = torch.cat((occupied, torch.ones_like(occupied[:, :1])), 1)
    keep[ix[merge], second[merge]] = False
    dest = keep.long().cumsum(-1) - 1
    dest[ix[merge], second[merge]] = dest[ix[merge], first[merge]]
    active = torch.cat((occupied, torch.ones_like(occupied[:, :1])), 1)
    return (F.one_hot(dest.clamp(0, 7), num_classes=8) * active[..., None]).transpose(1, 2)


def _merged_vectors(transform, extended):
    sums = transform @ extended
    first = transform.argmax(-1, keepdim=True).expand_as(sums)
    kept = extended.gather(1, first)
    return torch.where(
        (sums.norm(dim=-1, keepdim=True) <= 1e-10) & (transform.sum(-1, keepdim=True) > 0),
        kept,
        sums,
    )


def action_features(state, actions):
    i, c, t = _locations(state, actions)
    rays = state.rays[i, c]
    direction = _estimated(state.world[i, c, t], state.vote[i, c])
    occupied = state.counts[i, c] > 0
    mass = rays.norm(dim=-1).sum(-1) / state.counts[i, c].sum(-1).clamp_min(1)
    arrival = direction * mass[:, None]
    transform = _transform(rays, occupied, arrival).to(rays.dtype)
    after = _merged_vectors(transform, torch.cat((rays, arrival[:, None]), 1))
    ref = state.ref
    before = _angles(rays, ref[:, None]).masked_fill(~occupied, 180.0).amin(-1)
    gap = _angles(after, ref[:, None]).masked_fill(~transform.any(-1), 180.0).amin(-1)
    nearest = _angles(rays, direction[:, None]).masked_fill(~occupied, 180.0).amin(-1)
    features = torch.stack(
        (
            _angles(direction, ref) / 180,
            gap / 180,
            (before - gap) / 180,
            (~state.near[i, c]).double(),
            nearest / 180,
        ),
        -1,
    )
    return torch.cat((direction, features), -1).float()


class SlotEncoder(nn.Module):
    """Shared per-slot encoder and masked pooling, followed by a shared per-car map."""

    def __init__(self):
        super().__init__()
        self.slots = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 12), nn.SiLU())
        self.car = nn.Sequential(nn.Linear(31, EMBED_DIM), nn.SiLU())

    def forward(self, state):
        occ, cos, angle = _slot_values(state)
        slot_gram = state.gram[..., 1:, 1:]
        norm = slot_gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).sqrt()
        corr = slot_gram / (norm[..., :, None] * norm[..., None, :])
        other = (
            occ[..., :, None]
            & occ[..., None, :]
            & ~torch.eye(8, dtype=torch.bool, device=occ.device)
        )
        mean = (corr * other).sum(-1) / other.sum(-1).clamp_min(1)
        best = corr.masked_fill(~other, -1.0).amax(-1)
        slot = torch.stack(
            (
                cos,
                angle / 180,
                torch.log1p(state.quality) / 5,
                torch.log1p(state.counts) / 3,
                mean,
                best,
            ),
            -1,
        )
        slot = torch.cat((slot, F.normalize(state.rays, dim=-1)), -1)
        emb = self.slots(slot.float())
        avg = (emb * occ[..., None]).sum(-2) / occ.sum(-1, keepdim=True).clamp_min(1)
        maxpool = emb.masked_fill(~occ[..., None], -1e4).amax(-2) * state.mask[..., None]
        score = cos.masked_fill(~occ, -1.0).amax(-1)
        car = torch.stack(
            (
                score,
                angle.amin(-1) / 180,
                occ.sum(-1) / 8,
                torch.log1p(state.counts.sum(-1)) / 3,
                state.vote.norm(dim=-1) / 5,
                state.near.double(),
                state.mask.double(),
            ),
            -1,
        )
        return self.car(torch.cat((avg, maxpool, car.float()), -1)) * state.mask[..., None]


def _basis(gram):
    """Semidefinite Cholesky in insertion order; dependent pivots consume no coordinate."""
    norm = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-16).sqrt()
    residual = gram / (norm[..., :, None] * norm[..., None, :])
    columns, active = [], []
    for j in range(9):
        pivot = residual[:, j, j]
        live = pivot > 1e-12
        col = residual[:, :, j] / torch.sqrt(pivot.clamp_min(1e-12))[:, None]
        # Keep residual covariances with any earlier rank-deficient pivot.
        col = col * live[:, None]
        residual = residual - col[:, :, None] * col[:, None, :]
        columns.append(col)
        active.append(live)
    return torch.stack(columns, -1), torch.stack(active, -1)


def compatible_cosines(gram, raw):
    # The final orthogonal coordinate only contributes to the norm.
    basis, live = _basis(gram)
    embed = torch.cat((raw[..., :9] * live[:, None], F.softplus(raw[..., 9:]).clamp_min(1e-8)), -1)
    unit = F.normalize(embed.double(), dim=-1)
    return torch.einsum("bij,bmj->bmi", basis, unit[..., :9])


def virtual_write(state, actions, valid, direction, quality, cosines):
    """Apply the lite writer in batch to one gallery-local object per row."""
    i, c, t = _locations(state, actions)
    oldray = state.rays[i, c]
    oldgram = state.gram[i, c]
    oldcounts = state.counts[i, c]
    newray = direction.double() * quality.double()[:, None]
    transform = _transform(oldray, oldcounts > 0, newray).double()
    rays = _merged_vectors(transform, torch.cat((oldray, newray[:, None]), 1))
    extended_counts = torch.cat((oldcounts, torch.ones_like(oldcounts[:, :1])), 1)
    counts = (transform.long() * extended_counts[:, None]).sum(-1)
    max_quality = torch.cat((state.quality[i, c], quality.float().double()[:, None]), 1)
    q = (transform * max_quality[:, None]).amax(-1)
    diagonal = oldgram.diagonal(dim1=-2, dim2=-1)
    scale = torch.where(diagonal > 0, diagonal.clamp_min(1e-24).sqrt(), 0.0)
    products = cosines.double() * scale * quality[:, None]
    upper = torch.cat((oldgram, products[..., None]), -1)
    last = torch.cat((products, quality[:, None].double().square()), -1)
    joined = torch.cat((upper, last[:, None]), -2)
    # A cancelling appearance sum keeps its first constituent, independently of ray fusion.
    norm2 = (transform @ joined[:, 1:, 1:] * transform).sum(-1)
    cancel = (transform.sum(-1) == 2) & (norm2 <= 1e-20)
    first = F.one_hot(transform.argmax(-1), num_classes=9)
    appearance = torch.where(cancel[..., None], first, transform)
    full = F.pad(appearance, (1, 0, 1, 0))
    full[:, 0, 0] = 1.0
    gram = full @ joined @ full.transpose(-1, -2)
    xy = state.world[i, c, t, :2]
    unit = xy / xy.norm(dim=-1, keepdim=True).clamp_min(1e-10)
    x, y = unit.unbind(-1)
    a, b = direction[..., :2].unbind(-1)
    votes = torch.stack((x * a + y * b, y * a - x * b), -1)
    votes = torch.where(xy.norm(dim=-1, keepdim=True) >= 1e-10, votes, 0.0) + state.vote[i, c]

    def replace(old, new):
        out = old.clone()
        out[i[valid], c[valid]] = new[valid]
        return out

    return Packed(
        state.mask,
        replace(state.near, state.near[i, c] | (t != 0)),
        replace(state.counts, counts),
        replace(state.quality, q),
        replace(state.rays, rays),
        replace(state.gram, gram),
        replace(state.vote, votes),
        state.world,
        state.ref,
    )


def score_context(state, actions):
    i, c, _ = _locations(state, actions)
    other = state.mask.clone()
    other[i, c] = False
    _, score, gap = read(state)
    other_score = score.masked_fill(~other, -1.0).amax(-1)
    top = score.topk(2, dim=-1).values.clamp_min(-1.0)
    return torch.stack(
        (
            score[i, c] - other_score,
            other_score,
            top[:, 0],
            top[:, 1],
            gap.amin(-1) / 180,
            state.mask.sum(-1) / 4,
        ),
        -1,
    ).float()


class WorldModel(nn.Module):
    def __init__(self, branches=4):
        super().__init__()
        if branches < 2:
            raise ValueError("include a missing and at least one valid branch")
        self.branches = branches
        self.encoder = SlotEncoder()
        self.trunk = nn.Sequential(
            nn.Linear(2 * EMBED_DIM + ACTION_DIM + 6, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.logits = nn.Linear(32, branches)
        self.arrival = nn.Linear(32, (branches - 1) * 14)

    def branches_for(self, state, actions):
        i, c, _ = _locations(state, actions)
        token = self.encoder(state)
        other = state.mask.clone()
        other[i, c] = False
        pooled = (token * other[..., None]).sum(1) / other.sum(-1, keepdim=True).clamp_min(1)
        act = action_features(state, actions)
        hidden = self.trunk(
            torch.cat((token[i, c], pooled, act, score_context(state, actions)), -1)
        )
        weights = self.logits(hidden).softmax(-1)
        raw = self.arrival(hidden).reshape(len(c), self.branches - 1, 14)
        estimate = act[:, None, :3].double()
        proposal = estimate + raw[..., :3].double()
        rays = F.normalize(
            torch.where(proposal.norm(dim=-1, keepdim=True) > 1e-10, proposal, estimate), dim=-1
        )
        # Log scale covers the range of the frozen quality mass, including small fixtures.
        quality = torch.exp((raw[..., 3] + math.log(80.0)).clamp(-6.0, 8.0)).double()
        cosines = compatible_cosines(state.gram[i, c], raw[..., 4:])
        return weights, rays, quality, cosines

    def transition(self, state, actions):
        w, ray, q, cosine = self.branches_for(state, actions)
        m = w.shape[1]
        rows = torch.arange(len(w), device=w.device).repeat_interleave(m)
        valid = torch.arange(m, device=w.device).repeat(len(w)) != 0
        # Populate the ignored dummy measurement on the no-write branch with finite values.
        ray = torch.cat((ray[:, :1], ray), 1)
        q = torch.cat((q[:, :1], q), 1)
        cosine = torch.cat((cosine[:, :1], cosine), 1)
        new = virtual_write(
            state.take(rows),
            torch.as_tensor(actions)[rows],
            valid,
            ray.flatten(0, 1),
            q.flatten(),
            cosine.flatten(0, 1),
        )
        return new, w, ray, q, cosine

    def step(self, state, actions):
        new, weights, *_ = self.transition(state, actions)
        return new, weights


@dataclass(frozen=True)
class Target:
    valid: torch.Tensor
    ray: torch.Tensor
    quality: torch.Tensor
    cosine: torch.Tensor
    observed_slots: torch.Tensor
    max_score: torch.Tensor
    gap: torch.Tensor


def _targets(rows, t):
    valid, ray, quality, cosine, observed, best, gap = [], [], [], [], [], [], []
    for row in rows:
        obs = row.obs[t]
        car = row.actions[t] // 24
        actual = row.after[t].cars[car]
        valid.append(obs.valid)
        ray.append(obs.ray)
        quality.append(obs.quality)
        cos = np.zeros(9)
        cos[: len(obs.cosines)] = obs.cosines
        cosine.append(cos)
        shared = np.arange(9) < len(obs.cosines)
        if t and row.actions[0] // 24 == car:
            # The imagined parent may have fused different slots. Only its reference axis
            # has a known correspondence with the hidden second arrival.
            shared[1:] = False
        observed.append(shared)
        best.append(actual.max_cosine)
        gap.append(actual.gap(row.state.ref))
    return Target(
        *(
            torch.from_numpy(np.asarray(x))
            for x in (valid, ray, quality, cosine, observed, best, gap)
        )
    )


def _mixture_loss(result, actions, target, parent_weights=None):
    new, weights, ray, q, cosine = result
    n = len(target.valid)
    parents = len(weights) // n
    if parent_weights is None:
        parent_weights = weights.new_ones((n, 1))
    mass = parent_weights[:, :, None] * weights.reshape(n, parents, -1)
    p_missing = mass[..., 0].sum(1)
    missing_loss = F.binary_cross_entropy(p_missing, (~target.valid).float())
    if not target.valid.any():
        return missing_loss
    _, predicted_score, predicted_gap = read(new)
    car = torch.as_tensor(actions).repeat_interleave(weights.shape[1]) // 24
    i = torch.arange(len(car))
    score = predicted_score[i, car].reshape(n, parents, -1)[..., 1:]
    gap = predicted_gap[i, car].reshape(n, parents, -1)[..., 1:]
    ray = ray[:, 1:].reshape(n, parents, -1, 3)
    ray_loss = ((ray - target.ray[:, None, None]) ** 2).sum(-1)
    logq = q[:, 1:].reshape_as(score).log()
    quality_loss = (logq - target.quality.clamp_min(1e-6).log()[:, None, None]) ** 2
    cosine = cosine[:, 1:].reshape(n, parents, -1, 9)
    cos_loss = (
        (cosine - target.cosine[:, None, None]) ** 2 * target.observed_slots[:, None, None]
    ).sum(-1)
    cos_loss = cos_loss / target.observed_slots.sum(-1)[:, None, None].clamp_min(1)
    state_loss = (score - target.max_score[:, None, None]) ** 2 + (
        (gap - target.gap[:, None, None]) / 90
    ) ** 2
    error = ray_loss + 0.25 * quality_loss + cos_loss + state_loss
    # Smooth minimum over every surviving parent x valid arrival. Missingness is
    # separately marginalized over all parents above; this conditional mixture sums to one.
    probs = mass[..., 1:] / (1 - p_missing[:, None, None]).clamp_min(1e-10)
    log_prob = probs.clamp_min(1e-20).log() - error / 0.1
    return missing_loss - 0.1 * torch.logsumexp(log_prob.flatten(1), dim=1)[target.valid].mean()


def transition_loss(model, rows, *, open_loop=True):
    """Only observed states, actions and hidden measurement targets enter q's loss."""
    initial = pack([s.state for s in rows])
    first_action = torch.tensor([s.actions[0] for s in rows])
    first = model.transition(initial, first_action)
    loss = _mixture_loss(first, first_action, _targets(rows, 0))
    if not open_loop:
        return loss
    two = [i for i, s in enumerate(rows) if len(s.actions) == 2]
    if not two:
        return loss
    children, weights = first[:2]
    m = weights.shape[1]
    ids = (torch.tensor(two)[:, None] * m + torch.arange(m)).flatten()
    second_action = torch.tensor([rows[i].actions[1] for i in two]).repeat_interleave(m)
    second = model.transition(children.take(ids), second_action)
    # Ground truth from the middle frame is never fed to the second transition.
    return loss + _mixture_loss(
        second, second_action, _targets([rows[i] for i in two], 1), weights[two]
    )


@dataclass(frozen=True)
class TransitionExample:
    state: State
    actions: tuple
    obs: tuple
    after: tuple


def fit_world(samples, epochs=5, seed=4811, batch_size=64):
    training_scenes(sorted({s.group[0] for s in samples}))
    samples = [TransitionExample(s.state, s.actions, s.obs, s.after) for s in samples]
    if epochs < 1 or batch_size < 1:
        raise ValueError("positive training schedule required")
    torch.manual_seed(seed)
    model = WorldModel()
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    # One teacher-forced pass first, then all branches of the two-step rollout.
    # A one-epoch smoke run also includes the recursive loss.
    for epoch in range(epochs):
        order = rng.permutation(len(samples))
        for start in range(0, len(order), batch_size):
            chunk = [samples[i] for i in order[start : start + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss = transition_loss(model, chunk, open_loop=(epoch > 0 or epochs == 1))
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite transition training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0, error_if_nonfinite=True)
            optimizer.step()
    return model.eval()
