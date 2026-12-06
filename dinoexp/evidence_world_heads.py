"""Task-independent identity belief and equal-input direct suffix controls."""

from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .direction_protocol import TRAIN
from .dispersed_evidence import decision, shortlist, classify
from .dispersed_policy import GOOD, BAD, SHRINK, PENDING, OTHER
from .evidence_world_model import (
    SlotEncoder,
    EMBED_DIM,
    ACTION_DIM,
    action_features,
    score_context,
    pack,
)
from .evidence_world_data import training_scenes


def pooled(tokens, mask):
    return (tokens * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)


class Belief(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SlotEncoder()
        self.candidate = nn.Sequential(nn.Linear(2 * EMBED_DIM, 24), nn.SiLU(), nn.Linear(24, 1))
        self.absent = nn.Sequential(nn.Linear(EMBED_DIM, 16), nn.SiLU(), nn.Linear(16, 1))
        self.register_buffer("temperature", torch.ones(()))

    def logits(self, state):
        token = self.encoder(state)
        context = pooled(token, state.mask)
        combined = torch.cat((token, context[:, None].expand_as(token)), -1)
        car = self.candidate(combined).squeeze(-1).masked_fill(~state.mask, -1e5)
        return torch.cat((car, self.absent(context)), -1)

    def forward(self, state):
        return (self.logits(state) / self.temperature).softmax(-1)


class DirectHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SlotEncoder()
        self.route = nn.Sequential(
            nn.Linear(3 * EMBED_DIM + 2 * (ACTION_DIM + 6) + 2, 44),
            nn.SiLU(),
            nn.Linear(44, 32),
            nn.SiLU(),
            nn.Linear(32, 5),
        )

    def forward(self, state, first, last, two):
        tokens = self.encoder(state)
        i = torch.arange(len(first))
        a, b = first // 24, last // 24
        start = torch.cat(
            (tokens[i, a], action_features(state, first), score_context(state, first)), -1
        )
        end = (
            torch.cat((tokens[i, b], action_features(state, last), score_context(state, last)), -1)
            * two[:, None]
        )
        flags = torch.stack((two, two & (a == b)), -1).float()
        return self.route(torch.cat((pooled(tokens, state.mask), start, end, flags), -1))


def observed_read(state):
    return (
        np.array([c.max_cosine for c in state.cars], np.float32),
        np.array([c.gap(state.ref) for c in state.cars]),
        np.array([c.near_observed for c in state.cars]),
    )


def suffix_label(sample, task, gate, threshold):
    start = observed_read(sample.state)
    live = shortlist(start[0], start[1], threshold, start[2])
    for after in sample.after:
        s, g, near = observed_read(after)
        kind, ids = decision(s, g, gate, threshold, near)
        if kind == "continue" or (task == "B" and kind == "shortlist"):
            continue
        outcome = classify(kind, ids, sample.goal)
        if outcome == "pending_absent":
            return PENDING
        return GOOD if outcome in ("correct_deliver", "correct_absent") else BAD
    remaining = shortlist(s, g, threshold, near)
    safe = sample.goal < 0 or remaining[sample.goal]
    if task == "A" and safe and remaining.sum() < live.sum() and (~remaining | live).all():
        return SHRINK
    return OTHER


def belief_examples(samples):
    # Give each logged prefix one vote, also cover true states reached after an observation.
    groups = {}
    for s in samples:
        if s.group not in groups or len(s.actions) > len(groups[s.group].actions):
            groups[s.group] = s
    return [
        (st, s.goal if s.goal >= 0 else 4) for s in groups.values() for st in (s.state, *s.after)
    ]


def batches(n, seed, epochs):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        ids = rng.permutation(n)
        for start in range(0, n, 96):
            yield ids[start : start + 96]


def fit_belief(rows, seed, epochs):
    torch.manual_seed(seed)
    model = Belief()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    for ix in batches(len(rows), seed, epochs):
        state = pack([rows[i][0] for i in ix])
        target = torch.tensor([rows[i][1] for i in ix])
        loss = F.cross_entropy(model.logits(state), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def fit_direct(samples, task, gate, threshold, seed, epochs):
    torch.manual_seed(seed)
    model = DirectHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    samples = [s for s in samples if (s.live_a if task == "A" else s.live_b)]
    if not samples:
        raise ValueError("no live training prefixes for direct head")
    target = torch.tensor([suffix_label(s, task, gate, threshold) for s in samples])
    group_count = Counter(s.group for s in samples)
    w = torch.tensor([1 / group_count[s.group] for s in samples])
    for ix in batches(len(samples), seed, epochs):
        chunk = [samples[i] for i in ix]
        logits = model(
            pack([s.state for s in chunk]),
            torch.tensor([s.actions[0] for s in chunk]),
            torch.tensor([s.actions[-1] for s in chunk]),
            torch.tensor([len(s.actions) == 2 for s in chunk]),
        )
        loss = (w[ix] * F.cross_entropy(logits, target[ix], reduction="none")).sum() / w[ix].sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval(), dict(
        suffixes=len(samples), labels=torch.bincount(target, minlength=5).tolist()
    )


def fit_readouts(by_scene, gate, threshold, epochs, seed):
    if set(training_scenes(by_scene)) != set(TRAIN) or any(
        not ss or any(s.group[0] != name for s in ss) for name, ss in by_scene.items()
    ):
        raise ValueError("held-out scene or missing training fold in belief/direct fit")
    real = {name: belief_examples(ss) for name, ss in by_scene.items()}
    oof, targets, folds = [], [], []
    for held in TRAIN:
        names = [s for s in TRAIN if s != held]
        head = fit_belief([r for s in names for r in real[s]], seed, epochs)
        with torch.inference_mode():
            for i in range(0, len(real[held]), 128):
                rows = real[held][i : i + 128]
                oof.append(head.logits(pack([s for s, _ in rows])))
                targets.extend(y for _, y in rows)
        folds.append(dict(held=held, fit=names, held_real_states=len(real[held])))
    logits, truth = torch.cat(oof), torch.tensor(targets)
    temperatures = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    nll = [float(F.cross_entropy(logits / t, truth)) for t in temperatures]
    temperature = temperatures[int(np.argmin(nll))]
    belief = fit_belief([r for name in TRAIN for r in real[name]], seed, epochs)
    belief.temperature.fill_(temperature)
    samples = [s for name in TRAIN for s in by_scene[name]]
    a, info_a = fit_direct(samples, "A", gate, threshold, seed, epochs)
    b, info_b = fit_direct(samples, "B", gate, threshold, seed, epochs)
    return (
        belief,
        a,
        b,
        dict(
            belief_oof=folds,
            oof_temperatures=temperatures,
            oof_nll=nll,
            temperature=temperature,
            direct_a=info_a,
            direct_b=info_b,
        ),
    )
