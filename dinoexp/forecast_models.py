"""Small CPU ridge heads with nonlinear random features and a shared train-scene appearance basis."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .direction_protocol import TRAIN, angles
from .forecast_views import Photos, bank_read, galleries
from .osnet_slot_memory import unit_rows


BINS = np.r_[-1.0, -0.5, 0.0, 0.2, 0.35, 0.45, np.linspace(0.5, 1.0, 21)].astype("f")
RANK = 16
WIDTH = 80


def tail_mass(probabilities, threshold):
    """Probability mass at or above a discrete score support point."""
    return probabilities[..., BINS >= np.float32(threshold)].sum(axis=-1)


def appearance_basis(scenes):
    if not scenes or not set(scenes) <= set(TRAIN):
        raise ValueError("fit the appearance basis on training scenes only")
    samples = [
        scene.features[k]
        for scene in scenes.values()
        for obs in scene.observations
        for _, k, _ in obs
    ]
    _, _, vt = np.linalg.svd(np.stack(samples).astype("f"), full_matrices=False)
    return vt[:RANK].T.copy()


class Ridge:
    def __init__(self, dim, outputs):
        rng = np.random.default_rng(20261203)
        self.proj = rng.normal(size=(dim, WIDTH)).astype("f") / np.sqrt(8.0)
        self.bias = rng.uniform(-1, 1, WIDTH).astype("f")
        size = dim + WIDTH + 1
        self.gram = np.zeros((size, size))
        self.rhs = np.zeros((size, outputs))
        self.mass = 0.0

    def design(self, x):
        x = np.asarray(x, dtype="f")
        return np.concatenate(
            (x, np.tanh(x @ self.proj + self.bias), np.ones((*x.shape[:-1], 1), dtype="f")), axis=-1
        )

    def add(self, x, y, w):
        z = self.design(x).astype(float)
        weighted = z.T * w
        self.gram += weighted @ z
        self.rhs += weighted @ y
        self.mass += np.sum(w)

    def finish(self):
        self.gram.flat[:: len(self.gram) + 1] += 0.00015 * self.mass
        self.coef = np.linalg.solve(self.gram, self.rhs).astype("f")

    def __call__(self, x):
        return self.design(x) @ self.coef


def angular_gap(ref, centers):
    cosine = (ref @ unit_rows(np.asarray(centers)).T).max(axis=1)
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def geometric_centers(bank, rays):
    """Unit virtual quality: equal-weight spherical midpoint for two singleton views."""
    centers = list(unit_rows(bank.slots["ray"]).copy() * bank.slots["count"][:, None])
    threshold = np.cos(np.deg2rad(bank.config["view_merge_degrees"]))
    for ray in rays:
        sim = unit_rows(np.asarray(centers)) @ ray
        i = int(sim.argmax())
        if sim[i] >= threshold:
            centers[i] = centers[i] + ray
        else:
            centers.append(ray.copy())
    return centers


@dataclass
class Encoding:
    physical: np.ndarray
    evidence: np.ndarray
    anchor: np.ndarray
    quality: float
    ray: np.ndarray
    geometry: np.ndarray
    score: np.ndarray
    gap: np.ndarray


class Encoder:
    """Permutation-invariant pool over occupied slots. Each candidate is encoded independently."""

    def __init__(self, state, public, basis):
        self.state, self.public, self.basis = state, public, basis
        self.query = public.refs @ basis
        self.cars = []
        for b in state.banks:
            f = unit_rows(b.slots["feature"])
            r = unit_rows(b.slots["ray"])
            cosine = public.refs @ f.T
            score, gap = bank_read(b, public.refs, public.ref_rays)
            self.cars.append((f, r, f @ basis, cosine, score, gap))

    def encode(self, c, path):
        state, pub = self.state, self.public
        b = state.banks[c]
        f, r, latent, cosine, score, gap = self.cars[c]
        directions = pub.proposals[list(path), c]
        ra, rb = directions[0], directions[-1]
        # Pool tied views together so a slot permutation cannot change the target encoding.
        close = (r @ rb) >= (r @ rb).max() - 1e-10
        anchor = unit_rows(f[close].mean(0))
        move1 = (pub.xyz[path[0]] - pub.xyz[state.frame]) / 28.0
        move2 = (pub.xyz[path[-1]] - pub.xyz[path[0]]) / 28.0
        geom = angular_gap(pub.ref_rays, geometric_centers(b, directions))
        quality = float(b.slots["quality"][close].mean())
        physical = np.r_[
            latent.mean(0),
            latent[close].mean(0),
            r.mean(0),
            ra,
            rb,
            move1,
            move2,
            float(len(path) == 2),
            len(r) / 8.0,
            (r @ ra).max(),
            (r @ rb).max(),
            ra @ rb,
            np.log1p(quality) / 6.0,
        ].astype("f")
        repeated = np.broadcast_to(physical, (len(score), len(physical)))
        evidence = np.column_stack(
            (
                repeated,
                self.query,
                pub.ref_rays,
                score,
                gap / 180.0,
                geom / 180.0,
                cosine[:, close].mean(1),
                cosine.mean(1),
                pub.ref_rays @ ra,
                pub.ref_rays @ rb,
            )
        ).astype("f")
        return Encoding(physical, evidence, anchor, quality, rb, geom, score, gap)


def histogram_targets(scores):
    x = np.clip(scores, BINS[0], BINS[-1])
    hi = np.searchsorted(BINS, x).clip(1, len(BINS) - 1)
    w = (x - BINS[hi - 1]) / (BINS[hi] - BINS[hi - 1])
    result = np.zeros((len(x), len(BINS)), dtype="f")
    idx = np.arange(len(x))
    result[idx, hi - 1] = 1 - w
    result[idx, hi] = w
    return result


def score_distribution(raw):
    # Project ridge estimates to the probability simplex (Euclidean projection).
    sorted_p = np.sort(raw, axis=-1)[..., ::-1]
    t = (sorted_p.cumsum(axis=-1) - 1) / np.arange(1, len(BINS) + 1)
    k = (sorted_p > t).sum(axis=-1).clip(1, len(BINS)) - 1
    theta = np.take_along_axis(t, k[..., None], axis=-1)
    return np.maximum(raw - theta, 0.0)


@dataclass
class Heads:
    basis: np.ndarray
    appearance: Ridge
    evidence: Ridge


def fit(scenes, menus):
    basis = appearance_basis(scenes)
    app = ev = None
    for name, scene in scenes.items():
        photos = Photos(scene, "truth")
        root = photos.reveal(None, 0)
        menu = menus[name]
        cohort = galleries(scene.truth, len(scene.labels))
        # Aggregate equivalent single-car examples across the three gallery versions.
        # Equal total weight per gallery: normalize each gallery by the number of cars.
        weights = (
            (cohort.keep / cohort.keep.sum(1, keepdims=True))
            .reshape(3, len(scene.queries), len(scene.labels))
            .mean(0)
        )
        starts = {a: photos.reveal(root, a) for a in np.unique(menu.first)}
        contexts = [(root, [(a,) for a in starts] + menu.paths)]
        contexts.extend(
            (s, [(b,) for b in menu.second[menu.first == a]]) for a, s in starts.items()
        )
        for state, paths in contexts:
            public = photos.public(state)
            encoder = Encoder(state, public, basis)
            # Accumulate batches large enough for BLAS without materializing the whole fold.
            ax, ay, aw, ex, ey, ew = [], [], [], [], [], []
            for path in paths:
                target = (
                    starts[path[0]]
                    if state is root and len(path) == 1
                    else photos.reveal(starts[path[0]] if len(path) == 2 else state, path[-1])
                )
                observations = {c: (k, q) for c, k, q in scene.observations[path[-1]]}
                for c, bank in enumerate(target.banks):
                    e = encoder.encode(c, path)
                    if app is None:
                        app = Ridge(len(e.physical), basis.shape[1] + 5)
                        ev = Ridge(e.evidence.shape[1], len(BINS) + 1)
                    key, quality = observations.get(c, (None, e.quality))
                    if key is None:
                        residual = np.zeros(basis.shape[1] + 4)
                    else:
                        residual = np.r_[
                            (scene.features[key] - e.anchor) @ basis,
                            scene.directions["truth"][key] - e.ray,
                            np.log(quality / e.quality),
                        ]
                    ax.append(e.physical)
                    ay.append(np.r_[residual, float(key is not None)])
                    aw.append(weights[:, c].sum())
                    score, gap = bank_read(bank, public.refs, public.ref_rays)
                    ex.append(e.evidence)
                    ey.append(
                        np.column_stack((histogram_targets(score), (gap - e.geometry) / 180.0))
                    )
                    ew.append(weights[:, c])
                if len(ax) >= 96 or path == paths[-1]:
                    app.add(np.stack(ax), np.stack(ay), np.array(aw))
                    ev.add(np.concatenate(ex), np.concatenate(ey), np.concatenate(ew))
                    ax, ay, aw, ex, ey, ew = [], [], [], [], [], []
    app.finish()
    ev.finish()
    return Heads(basis, app, ev)


def imagined_bank(parent, enc, pred, basis):
    bank = deepcopy(parent)
    if pred[-1] >= 0.5:
        delta = pred[: basis.shape[1]]
        f = unit_rows(enc.anchor + delta @ basis.T)
        ray = unit_rows(enc.ray + pred[-5:-2])
        quality = enc.quality * np.exp(np.clip(pred[-2], -2, 2))
        bank.write(f, ray, angles(ray)[0], quality)
    return bank


@dataclass
class Forecast:
    mean: np.ndarray
    std: np.ndarray
    gap: np.ndarray
    probabilities: np.ndarray | None = None


CARRIERS = ("appearance", "evidence", "geometry", "unchanged")


def forecasts(state, public, paths, heads, methods=CARRIERS):
    """Pure ranking API: no images, oracle outcomes, frame qualities, future body observations or IDs."""
    if not methods:
        return {}
    learned = "appearance" in methods or "evidence" in methods
    enc = Encoder(state, public, heads.basis) if learned else None
    current = [bank_read(b, public.refs, public.ref_rays) for b in state.banks]
    result = {k: [] for k in methods}
    virtual = {}
    distributions = []
    for path in paths:
        row = {k: [] for k in result}
        posterior = []
        for c, bank in enumerate(state.banks):
            e = enc.encode(c, path) if learned else None
            # Predict both endpoints from the same real prefix. Only the private writer
            # carries the predicted first observation into the second write.
            if "appearance" in row:
                prev = virtual[(path[0], c)] if len(path) == 2 else bank
                tmp = imagined_bank(prev, e, heads.appearance(e.physical), heads.basis)
                if len(path) == 1:
                    virtual[(path[0], c)] = tmp
                mu, angle = bank_read(tmp, public.refs, public.ref_rays)
                row["appearance"].append((mu, np.zeros_like(mu), angle))
            if "evidence" in row:
                raw = heads.evidence(e.evidence)
                probs = score_distribution(raw[:, :-1])
                posterior.append(probs.astype("f"))
                est = probs @ BINS
                sd = np.sqrt(np.maximum(0.0, probs @ (BINS**2) - est**2))
                row["evidence"].append(
                    (est, sd, np.clip(e.geometry + 180.0 * raw[:, -1], 0.0, 180.0))
                )
            score, gap = current[c]
            if "geometry" in row:
                geo = (
                    e.geometry
                    if learned
                    else angular_gap(
                        public.ref_rays, geometric_centers(bank, public.proposals[list(path), c])
                    )
                )
                row["geometry"].append((score, np.zeros_like(score), geo))
            if "unchanged" in row:
                row["unchanged"].append((score, np.zeros_like(score), gap))
        for k in result:
            result[k].append(np.stack(row[k], axis=-1))
        if posterior:
            distributions.append(np.stack(posterior, axis=1))
    packed = {k: Forecast(*np.moveaxis(np.stack(rows), 1, 0)) for k, rows in result.items()}
    if distributions:
        packed["evidence"].probabilities = np.stack(distributions)
    return packed
