"""Offline evaluator boundary. Policy states contain only observed sufficient statistics."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .direction_protocol import TRAIN
from .dispersed_board import BUDGET
from .dispersed_evidence import advance, decision
from .evidence_memory_lite import EvidenceMemory


@dataclass(frozen=True)
class State:
    cars: tuple
    ref: np.ndarray


@dataclass(frozen=True)
class Observation:
    valid: bool
    ray: np.ndarray
    quality: float
    # Cosines of the arriving unit feature with [ref, occupied slot directions].
    cosines: np.ndarray


@dataclass(frozen=True)
class Sample:
    state: State
    actions: tuple
    after: tuple
    obs: tuple
    group: tuple
    meters: float
    goal: int  # evaluator/direct head/belief supervision only
    live_a: bool = True
    live_b: bool = True


def training_scenes(names):
    names = tuple(names)
    if not names or len(set(names)) != len(names) or not set(names) <= set(TRAIN):
        raise ValueError("training scene isolation violation")
    return names


class Evaluator:
    def __init__(self, replay):
        self.replay = replay
        self.car = lru_cache(maxsize=4096)(self._car)

    def _car(self, c, path, q):
        book = self.replay.book
        bank, vote, *_, near = book.node(c, path)
        return EvidenceMemory.from_bank(
            bank, book.refs[q], self.replay.a.world_rays[:, c], vote, near
        )

    def state(self, case, paths):
        return State(
            tuple(self.car(c, path, case.q) for c, path in zip(case.kept, paths, strict=True)),
            self.replay.book.ref_rays[case.q],
        )

    def reveal_label(self, case, paths, action):
        local, offset = divmod(action, 24)
        car, station = case.kept[local], offset + 1
        a, book = self.replay.a, self.replay.book
        key = f"{a.frames[station]}/{book.scene_label(car)}"
        bank = book.node(car, paths[local])[0]
        if key not in a.features:
            return Observation(False, np.zeros(3), 0.0, np.zeros(1 + int(bank.used)))
        feature = a.features[key]
        axes = np.vstack((book.refs[case.q], bank.slots["feature"])).astype(float)
        unit = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        quality = next(q for c, k, q in a.observations[station] if c == car and k == key)
        return Observation(True, a.directions[book.head][key], quality, unit @ feature)


def exploration(
    replay, *, evaluation=False, prefix_steps=(0, 1, 2, 4, 8), per_kind=3, gate=None, threshold=None
):
    """One reproducible logged path per query/gallery. Sample public routes before reveal.

    Prefixes continue beyond A shortlists. All heads receive exactly the same suffixes.
    """
    if evaluation:
        if replay.name not in ("scene_07", "scene_01"):
            raise ValueError("unexpected final evaluation scene")
    else:
        training_scenes([replay.name])
    reader = Evaluator(replay)
    samples = []
    for index, case in enumerate(replay.cases()):
        rng = np.random.default_rng(6179 + index)
        board = replay.board(case.kept, case.layout)
        history = []
        paths = ((0,),) * board.n
        spent = 0.0
        live_a = live_b = True
        for step in range(max(prefix_steps) + 1):
            menu = board.menu(history, BUDGET - spent)
            singles = np.flatnonzero(~menu.two)
            if not len(singles):
                break
            if gate is not None:
                scores, gaps, near = replay.book.read(case.kept, case.q, paths)
                kind, _ = decision(scores, gaps, gate, threshold, near)
                live_a = live_a and kind == "continue"
                live_b = live_b and kind not in ("confirm", "absent")
            if step in prefix_steps:
                state = reader.state(case, paths)
                same = menu.first // 24 == menu.last // 24
                for mask in (~menu.two, menu.two & same, menu.two & ~same):
                    options = np.flatnonzero(mask)
                    selected = rng.choice(options, min(per_kind, len(options)), replace=False)
                    for i in sorted(selected):
                        actions = (int(menu.first[i]),)
                        if menu.two[i]:
                            actions += (int(menu.last[i]),)
                        after, obs, p = [], [], paths
                        for act in actions:
                            obs.append(reader.reveal_label(case, p, act))
                            p = advance(p, act)
                            after.append(reader.state(case, p))
                        samples.append(
                            Sample(
                                state,
                                actions,
                                tuple(after),
                                tuple(obs),
                                (replay.name, case.q, case.gallery, step),
                                float(menu.meters[i]),
                                case.goal,
                                live_a,
                                live_b,
                            )
                        )
            if history:
                stay = menu.first[singles] // 24 == history[-1] // 24
                pool = singles[stay if step % 3 != 2 else ~stay]
                if len(pool):
                    singles = pool
            pool = singles[np.argsort(menu.meters[singles], kind="stable")[:6]]
            chosen = rng.choice(pool)
            act = int(menu.first[chosen])
            history.append(act)
            paths = advance(paths, act)
            spent += menu.meters[chosen]
    return samples
