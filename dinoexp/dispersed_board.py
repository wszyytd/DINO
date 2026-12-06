"""Public finite photo menu. Actions encode a gallery-local car and one archived station."""

from dataclasses import dataclass
from itertools import permutations
import numpy as np

BUDGET = 300.0
CORNERS = np.array([[0.0, -30.0], [0.0, 30.0], [120.0, -30.0], [120.0, 30.0]])
START = np.array([0.0, 0.0])
LAYOUTS = tuple(permutations(range(4)))
STATIONS = 24


@dataclass
class Menu:
    first: np.ndarray
    last: np.ndarray  # singles repeat the first id; two distinguishes lengths
    two: np.ndarray
    meters: np.ndarray
    first_m: np.ndarray
    start_zone_m: np.ndarray | None = None  # start-to-centre distances, only at the root

    def subset(self, ids):
        return Menu(
            self.first[ids],
            self.last[ids],
            self.two[ids],
            self.meters[ids],
            self.first_m[ids],
            self.start_zone_m,
        )


class Board:
    def __init__(self, local_xyz, corners):
        # local_xyz [visible cars, 24 stations, 3] is public capture geometry.
        self.n = len(corners)
        self.actions = np.arange(self.n * STATIONS)
        self.car = self.actions // STATIONS
        self.frame = self.actions % STATIONS + 1
        self.start = len(self.actions)
        self.cost = np.zeros((self.start + 1, self.start))
        self.landing = np.full((self.n + 1, self.n), -1, int)
        points = CORNERS[list(corners)]
        self.start_zone_m = np.linalg.norm(points - START, axis=1)
        origins = np.vstack((points, START))
        # A port is on the local orbit's median horizontal radius and median height.
        # Its direction is defined in world XY; local axes are never rotated by car identity.
        ports = {}
        for c, xyz in enumerate(local_xyz):
            orbit = xyz[6:]
            radius = np.median(np.linalg.norm(orbit[:, :2], axis=1))
            for src, origin in enumerate(origins):
                if src == c:
                    continue
                delta = origin - points[c]
                port = np.r_[radius * delta / np.linalg.norm(delta), np.median(orbit[:, 2])]
                ports[c, src] = np.linalg.norm(xyz - port, axis=1)
                self.landing[src, c] = c * STATIONS + 6 + int(np.argmin(ports[c, src][6:]))
        for c, xyz in enumerate(local_xyz):
            to = slice(c * STATIONS, (c + 1) * STATIONS)
            self.cost[self.start, to] = np.linalg.norm(START - points[c]) + ports[c, self.n]
            for p in range(self.n):
                src = slice(p * STATIONS, (p + 1) * STATIONS)
                if p == c:
                    block = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
                else:
                    block = (
                        ports[p, c][:, None]
                        + np.linalg.norm(points[p] - points[c])
                        + ports[c, p][None, :]
                    )
                self.cost[src, to] = block

    def available(self, history):
        visited = np.zeros(self.start, bool)
        visited[list(history)] = True
        seen = visited.reshape(self.n, STATIONS).any(axis=1)
        last = history[-1] if history else self.start
        source = self.car[last] if history else self.n
        allowed = ~visited & (seen[self.car] | (self.actions == self.landing[source, self.car]))
        return last, visited, seen, self.actions[allowed]

    def menu(self, history, remaining):
        last, visited, seen, allowed = self.available(history)
        starts = allowed[self.cost[last, allowed] <= remaining]
        d1 = self.cost[last, starts]
        src = self.car[starts, None]
        second_allowed = ~visited & (
            seen[self.car] | (src == self.car) | (self.actions == self.landing[src, self.car])
        )
        total = d1[:, None] + self.cost[starts]
        a, b = np.nonzero(second_allowed & (starts[:, None] != self.actions) & (total <= remaining))
        return Menu(
            np.r_[starts, starts[a]],
            np.r_[starts, b],
            np.r_[np.zeros(len(starts), bool), np.ones(len(a), bool)],
            np.r_[d1, total[a, b]],
            np.r_[d1, d1[a]],
            None if history else self.start_zone_m,
        )
