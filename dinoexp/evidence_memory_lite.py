"""Query-relative sufficient statistics for the frozen 3d_fuse@8 writer."""

from dataclasses import dataclass

import numpy as np

from .active_view_replay import estimated_views, yaw_vote
from .osnet_slot_memory import unit_rows


@dataclass(frozen=True)
class EvidenceMemory:
    world_rays: np.ndarray
    rays: np.ndarray
    quality: np.ndarray
    counts: np.ndarray
    gram: np.ndarray
    vote: complex
    near_observed: bool

    @classmethod
    def empty(cls, world_rays):
        return cls(
            np.asarray(world_rays),
            np.empty((0, 3)),
            np.empty(0),
            np.empty(0, int),
            np.ones((1, 1)),
            0j,
            False,
        )

    @classmethod
    def from_bank(cls, bank, reference, world_rays, vote, near_observed):
        """Project only the already visited real bank at the archive boundary."""
        slots = bank.slots
        vectors = np.vstack((reference, slots["feature"])).astype(np.float64)
        return cls(
            world_rays,
            slots["ray"].copy(),
            slots["quality"].copy(),
            slots["count"].copy(),
            vectors @ vectors.T,
            vote,
            bool(near_observed),
        )

    @property
    def scores(self):
        return self.gram[0, 1:] / np.sqrt(self.gram.diagonal()[1:])

    @property
    def max_cosine(self):
        return float(self.scores.max())

    @property
    def views(self):
        return estimated_views(self.world_rays, self.vote)

    def angles(self, reference):
        return np.rad2deg(np.arccos(np.clip(unit_rows(self.rays) @ reference, -1, 1)))

    def gap(self, reference):
        return float(self.angles(reference).min())

    def write(self, station, valid, ray=None, quality=None, products=None, norm2=None):
        if not valid:
            return self
        n = len(self.rays)
        ray = np.asarray(ray, dtype=np.float64)
        if not np.isfinite(quality) or quality <= 0:
            raise ValueError("expected positive observation quality")
        rays = np.vstack((self.rays, ray * quality))
        q = np.append(self.quality, np.float32(quality))
        counts = np.append(self.counts, 1)
        gram = np.empty((n + 2, n + 2))
        gram[:-1, :-1] = self.gram
        gram[:-1, -1] = gram[-1, :-1] = products
        gram[-1, -1] = quality**2 if norm2 is None else norm2
        pair = None
        if n:
            centers = unit_rows(rays)
            similarity = centers[:-1] @ centers[-1]
            nearest = int(similarity.argmax())
            if similarity[nearest] >= np.cos(np.deg2rad(22.5)):
                pair = nearest, n
            elif n == 8:
                ii, jj = np.triu_indices(n + 1, k=1)
                best = np.argmax((centers @ centers.T)[ii, jj])
                pair = ii[best], jj[best]
        if pair is not None:
            i, j = pair
            summed = rays[i] + rays[j]
            if np.linalg.norm(summed) > 1e-10:
                rays[i] = summed
            q[i] = max(q[i], q[j])
            counts[i] += counts[j]
            a, b = i + 1, j + 1
            diagonal = gram[a, a] + gram[b, b] + 2 * gram[a, b]
            if diagonal > 1e-20:
                row = gram[a] + gram[b]
                gram[a, :] = gram[:, a] = row
                gram[a, a] = diagonal
            gram = np.delete(np.delete(gram, b, axis=0), b, axis=1)
            rays, q, counts = np.delete(rays, j, axis=0), np.delete(q, j), np.delete(counts, j)
        vote = self.vote + yaw_vote(self.world_rays[station], ray)
        return EvidenceMemory(
            self.world_rays, rays, q, counts, gram, vote, self.near_observed or station != 0
        )
