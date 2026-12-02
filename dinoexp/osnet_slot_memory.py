"""Per-identity online memories and closed-set cosine reads. No query enters a write."""

import numpy as np


FEATURE_DIM = 512
# One fixed layout for all writers. No pointers back into the offline photo cache.
SLOT = np.dtype(
    [
        ("feature", "<f4", FEATURE_DIM),
        ("ray", "<f8", 3),
        ("bearing", "<f8", 2),
        ("quality", "<f4"),
        ("count", "<u4"),
    ]
)
GEOMETRIC = ("2d_best", "2d_fuse", "3d_best", "3d_fuse")
BOUNDED = ("fifo", "appearance_cluster", *GEOMETRIC)
READS = ("max_cosine", "nearest_3d")


def unit_rows(a):
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms < 1e-12):
        raise ValueError("invalid or cancelling slot vectors")
    return a / norms


class CarMemory:
    def __init__(self, writer, capacity, config, *, feature_dim=FEATURE_DIM):
        if writer not in (*BOUNDED, "ema", "unlimited") or capacity < 1:
            raise ValueError("invalid memory specification")
        if writer == "ema" and capacity != 1:
            raise ValueError("EMA stores one vector")
        self.writer = writer
        self.config = config
        layout = (
            SLOT
            if feature_dim == FEATURE_DIM
            else np.dtype([("feature", "<f4", feature_dim), *SLOT.descr[1:]])
        )
        self.buffer = np.zeros(capacity, dtype=layout)
        self.used = np.int32(0)

    @property
    def slots(self):
        return self.buffer[: self.used]

    def _merge(self, a, b):
        # Geometry for best and fused slots follows exactly the same weighted centroid.
        out = a.copy()
        for field in ("ray", "bearing"):
            summed = a[field] + b[field]
            out[field] = summed if np.linalg.norm(summed) > 1e-10 else a[field]
        out["count"] = a["count"] + b["count"]
        out["quality"] = max(a["quality"], b["quality"])
        if self.writer.endswith("_best"):
            if b["quality"] > a["quality"]:
                out["feature"] = b["feature"]
        else:
            summed = a["feature"] + b["feature"]
            out["feature"] = summed if np.linalg.norm(summed) > 1e-10 else a["feature"]
        return out

    def write(self, feature, ray, azimuth, quality):
        item = np.zeros((), dtype=self.buffer.dtype)
        item["feature"], item["ray"] = feature, ray
        rad = np.deg2rad(azimuth)
        item["bearing"] = (np.cos(rad), np.sin(rad))
        item["quality"], item["count"] = quality, 1
        if self.writer in GEOMETRIC:
            item["ray"] *= quality
            item["bearing"] *= quality
            if self.writer.endswith("_fuse"):
                item["feature"] *= quality
        if self.used and self.writer == "ema":
            alpha = self.config["ema_previous_weight"]
            s = self.buffer[0]
            s["feature"] = unit_rows(alpha * s["feature"] + (1 - alpha) * feature)
            # A single slot gives identical predictions for both read rules.
            s["count"] += 1
            return
        if self.used and self.writer in (*GEOMETRIC, "appearance_cluster"):
            field = {"2d": "bearing", "3d": "ray", "appearance": "feature"}[
                self.writer.split("_")[0]
            ]
            centers = unit_rows(self.slots[field])
            similarity = centers @ unit_rows(item[field])
            nearest = int(np.argmax(similarity))
            threshold = (
                self.config["appearance_merge_cosine"]
                if field == "feature"
                else np.cos(np.deg2rad(self.config["view_merge_degrees"]))
            )
            if similarity[nearest] >= threshold:
                self.buffer[nearest] = self._merge(self.buffer[nearest], item)
                return
            if self.used == len(self.buffer):
                # Choose the most similar pair among K existing slots AND the arrival.
                # Upper triangle in insertion order gives deterministic ties.
                all_centers = np.vstack((centers, unit_rows(item[field])))
                ii, jj = np.triu_indices(len(all_centers), k=1)
                n = int(np.argmax((all_centers @ all_centers.T)[ii, jj]))
                i, j = ii[n], jj[n]
                if j == self.used:
                    self.buffer[i] = self._merge(self.buffer[i], item)
                    return
                self.buffer[i] = self._merge(self.buffer[i], self.buffer[j])
                self._remove(j)
        if self.used == len(self.buffer):
            if self.writer != "fifo":
                raise ValueError("unexpected full bank")
            self._remove(0)
        self.buffer[self.used] = item
        self.used += np.int32(1)

    def _remove(self, index):
        self.buffer[index : self.used - 1] = self.buffer[index + 1 : self.used]
        self.used -= np.int32(1)

    def scores(self, features, directions):
        if not self.used:
            raise ValueError("candidate has no clean writes")
        values = features @ unit_rows(self.slots["feature"]).T
        nearest = np.argmax(directions @ unit_rows(self.slots["ray"]).T, axis=1)
        return {
            "max_cosine": values.max(axis=1),
            "nearest_3d": values[np.arange(len(features)), nearest],
        }

    def storage(self):
        feature_bytes = self.buffer.dtype["feature"].itemsize
        return dict(
            used=int(self.used),
            appearance_bytes=int(self.used) * feature_bytes,
            metadata_bytes=int(self.used) * (self.buffer.itemsize - feature_bytes)
            + self.used.nbytes,
            allocated_bytes=self.buffer.nbytes + self.used.nbytes,
        )
