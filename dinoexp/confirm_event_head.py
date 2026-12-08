"""Direct route-to-first-C-event control, with the same public eight-slot input."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .confirm_cal_training import fold_names, sample_menu
from .direction_protocol import TRAIN
from .dispersed_board import BUDGET, STATIONS
from .dispersed_evidence import advance, frozen_decisions
from .evidence_world_data import Evaluator
from .evidence_world_heads import pooled
from .evidence_world_model import (
    ACTION_DIM,
    CARS,
    EMBED_DIM,
    SlotEncoder,
    action_features,
    pack,
    score_context,
)
from .online_stopping_rules import ABSTAIN
from .world_confirm_audit import oracle_menu


def action_inputs(root, menu):
    """Compute public action descriptors once per distinct station of this prefix."""
    both = np.stack((menu.first, menu.last), axis=1)
    unique, inv = np.unique(both.ravel(), return_inverse=True)
    states = root.take(np.zeros(len(unique), dtype=int))
    features = torch.cat((action_features(states, unique), score_context(states, unique)), -1)
    return features[inv.reshape(both.shape)], torch.from_numpy(both // STATIONS)


class EventHead(nn.Module):
    """A shared candidate scorer and one no-confirm class, for either route length."""

    def __init__(self):
        super().__init__()
        self.encoder = SlotEncoder()
        self.event = nn.Sequential(
            nn.Linear(4 * EMBED_DIM + 2 * (ACTION_DIM + 6) + 4, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.constant_(self.event[-1].bias, -4.0)

    def forward(self, tokens, mask, geometry, cars, two):
        i = torch.arange(len(cars))
        first, last = cars.unbind(1)
        a = torch.cat((tokens[i, first], geometry[:, 0]), -1)
        b = torch.cat((tokens[i, last], geometry[:, 1]), -1) * two[:, None]
        route = torch.cat(
            (pooled(tokens, mask), a, b, two[:, None], (two & (first == last))[:, None]), -1
        )
        indices = torch.arange(CARS)
        inputs = torch.cat(
            (
                tokens,
                route[:, None].expand(-1, CARS, -1),
                (indices == first[:, None])[..., None],
                ((indices == last[:, None]) & two[:, None])[..., None],
            ),
            -1,
        )
        logits = self.event(inputs).squeeze(-1).masked_fill(~mask, -1e5)
        probs = F.pad(logits, (0, 1), value=0.0).softmax(-1)
        return probs[:, :CARS]

    @torch.inference_mode()
    def predict(self, state, menu):
        root = pack([state])
        geo, cars = action_inputs(root, menu)
        n = len(cars)
        return (
            self(
                self.encoder(root).expand(n, -1, -1),
                root.mask.expand(n, -1),
                geo,
                cars,
                torch.from_numpy(menu.two),
            )
            .sum(-1)
            .numpy()
        )


@dataclass
class Sample:
    scene: str
    state: object
    geometry: torch.Tensor
    cars: torch.Tensor
    two: torch.Tensor
    events: torch.Tensor
    weights: torch.Tensor


def examples(sim, gate):
    """Mirror confirm_cal_training.examples' RNG, eligible prefixes, strata and weights."""
    if sim.name not in TRAIN:
        raise ValueError("only training scenes may supply event examples")
    reader = Evaluator(sim)
    samples = []
    counts = dict(prefixes=0, menu_routes=0, sampled=0, labelled_routes=0, real_confirm=0)
    for i, case in enumerate(sim.cases()):
        rng = np.random.default_rng(6179 + i)
        board = sim.board(case.kept, case.layout)
        history, paths, spent = [], ((0,),) * board.n, 0.0
        for depth in range(9):
            s, g, _ = sim.book.read(case.kept, case.q, paths)
            if frozen_decisions(s[None], g[None], gate)[0] != ABSTAIN:
                break
            menu = board.menu(history, BUDGET - spent)
            singles = np.flatnonzero(~menu.two)
            if not len(singles):
                break
            if depth in (0, 1, 2, 4, 8):
                chosen, weights = sample_menu(menu, rng)
                state = reader.state(case, paths)
                geo, cars = action_inputs(pack([state]), chosen)
                actual, _, _, _ = oracle_menu(sim.book, case, paths, chosen, gate)
                # Wrong confirmations on present or absent galleries are positive
                # events for the candidate actually confirmed. Identity is unused.
                samples.append(
                    Sample(
                        sim.name,
                        state,
                        geo,
                        cars,
                        torch.from_numpy(chosen.two),
                        torch.from_numpy(actual).long(),
                        torch.from_numpy(weights).float(),
                    )
                )
                counts["prefixes"] += 1
                counts["menu_routes"] += len(menu.two)
                counts["sampled"] += len(actual)
                counts["labelled_routes"] += len(actual)
                counts["real_confirm"] += int((actual >= 0).sum())
            if history:
                stay = menu.first[singles] // STATIONS == history[-1] // STATIONS
                options = singles[stay if depth % 3 != 2 else ~stay]
                if len(options):
                    singles = options
            options = singles[np.argsort(menu.meters[singles], kind="stable")[:6]]
            action = int(menu.first[rng.choice(options)])
            spent += board.cost[history[-1] if history else board.start, action]
            history.append(action)
            paths = advance(paths, action)
    return samples, counts


def fit_head(held, samples, epochs=24):
    if {s.scene for s in samples} != set(fold_names(held)):
        raise ValueError("direct head must see exactly the other two scenes")
    roots = pack([s.state for s in samples])
    geometry, cars, two, events, weights = (
        torch.cat([getattr(s, name) for s in samples])
        for name in ("geometry", "cars", "two", "events", "weights")
    )
    root_ids = torch.repeat_interleave(
        torch.arange(len(samples)), torch.tensor([len(s.events) for s in samples])
    )
    target = (events[:, None] == torch.arange(CARS)).float()
    weights = weights / weights.mean()
    torch.manual_seed(6179)
    head = EventHead()
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.002)
    rng = np.random.default_rng(6179)
    for _ in range(epochs):
        order = rng.permutation(len(events))
        for lo in range(0, len(order), 192):
            ix = order[lo : lo + 192]
            state = roots.take(root_ids[ix])
            p = head(head.encoder(state), state.mask, geometry[ix], cars[ix], two[ix])
            loss = F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), target[ix], reduction="none")
            loss = (loss * state.mask).sum(1) / state.mask.sum(1)
            opt.zero_grad(set_to_none=True)
            (loss * weights[ix]).mean().backward()
            opt.step()
    return head.eval().requires_grad_(False)
