"""CMD-GEN style count prior p(K | M), fitted only on capped training counts.

No out-of-range pocket fallback is implemented. A caller must supply a
supported pocket count or explicitly request K in [1, 6].
"""
from __future__ import annotations

from pathlib import Path
import numpy as np


def gaussian_smooth(histogram, sigma=1.0, radius=4, axes=(0, 1)):
    """Separable zero-padded Gaussian smoothing, without a SciPy dependency."""
    if sigma <= 0 or radius < 1:
        raise ValueError("Positive sigma and radius are required")
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    result = np.asarray(histogram, dtype=np.float64).copy()
    for axis in axes:
        padding = [(0, 0)] * result.ndim
        padding[axis] = (radius, radius)
        padded = np.pad(result, padding)
        result = np.apply_along_axis(lambda a: np.convolve(a, kernel, mode="valid"), axis, padded)
    return result


class CountPrior:
    VERSION = 1

    def __init__(self, histogram, *, sample_ids=(), source_fingerprint="", max_phores=6,
                 sigma=1.0, smooth_k=True):
        if int(max_phores) != max_phores or not 1 <= max_phores <= 6:
            raise ValueError("max_phores must be in [1, 6]")
        self.max_phores = int(max_phores)
        self.histogram = np.asarray(histogram, dtype=np.int64)
        if (self.histogram.ndim != 2 or self.histogram.shape[0] != self.max_phores + 1
                or np.any(self.histogram < 0) or self.histogram.sum() == 0
                or np.any(self.histogram[0])):
            raise ValueError("Invalid nonempty capped pharmacophore count histogram")
        self.sample_ids = [str(sid) for sid in sample_ids]
        if self.sample_ids and (len(set(self.sample_ids)) != len(self.sample_ids)
                                or len(self.sample_ids) != int(self.histogram.sum())):
            raise ValueError("Prior provenance IDs must be unique and match histogram count")
        self.source_fingerprint = str(source_fingerprint)
        self.sigma = float(sigma)
        self.smooth_k = bool(smooth_k)
        smooth_axes = (0, 1) if self.smooth_k else (1,)
        smooth = gaussian_smooth(self.histogram, sigma=self.sigma, axes=smooth_axes)
        occupied = np.flatnonzero(self.histogram.sum(axis=0))
        self.min_pocket_count, self.max_pocket_count = int(occupied[0]), int(occupied[-1])
        # Pseudocounts must not disguise columns with no local empirical support.
        self.supported = smooth[1:].sum(axis=0) > 0
        self.supported[:self.min_pocket_count] = False
        self.supported[self.max_pocket_count + 1:] = False
        probs = smooth + 1e-3
        probs[0] = 0
        self.probs = probs / probs.sum(axis=0, keepdims=True)

    def to_state_dict(self):
        state = dict(
            histogram=self.histogram.tolist(),
            sample_ids=self.sample_ids,
            source_fingerprint=self.source_fingerprint,
            sigma=self.sigma,
        )
        if not self.smooth_k:
            state["smooth_k"] = False
        return state

    @classmethod
    def from_dataset(cls, dataset, train_ids, *, sigma=1.0, smooth_k=True):
        train_ids = list(train_ids)
        if not train_ids or len(set(train_ids)) != len(train_ids):
            raise ValueError("Explicit nonempty unique training IDs are required to build the prior")
        if set(train_ids) - set(dataset.sample_ids):
            raise ValueError("Training IDs are missing from the supplied dataset")
        counts = []
        for sid in train_ids:
            record = dataset.raw_record(sid)
            k, m = len(record["phore_type"]), len(record["protein_pos"])
            if k < 1 or m < 1:
                raise ValueError(f"Sample {sid} has an empty pharmacophore or pocket")
            counts.append((min(k, dataset.max_phores), m))
        histogram = np.zeros((dataset.max_phores + 1, max(m for _, m in counts) + 1), dtype=np.int64)
        for k, m in counts:
            histogram[k, m] += 1
        return cls(histogram, sample_ids=train_ids, source_fingerprint=dataset.source_fingerprint,
                   max_phores=dataset.max_phores, sigma=sigma, smooth_k=smooth_k)

    def distribution(self, pocket_count, *, min_k=None, max_k=None):
        if int(pocket_count) != pocket_count:
            raise ValueError("Pocket count must be an integer")
        m = int(pocket_count)
        if (m < self.min_pocket_count or m > self.max_pocket_count
                or not self.supported[m]):
            raise ValueError(f"Pocket count {m} is outside the supported training prior; "
                             f"observed range is [{self.min_pocket_count}, {self.max_pocket_count}]. "
                             "No fallback is enabled; explicitly specify K in [1, 6] if intended.")
        probs = self.probs[:, m].copy()
        lo, hi = 1, self.max_phores
        if min_k is not None:
            if int(min_k) != min_k or not 1 <= int(min_k) <= self.max_phores:
                raise ValueError(f"min_k must be an integer in [1, {self.max_phores}]")
            lo = max(lo, int(min_k))
        if max_k is not None:
            if int(max_k) != max_k or not 1 <= int(max_k) <= self.max_phores:
                raise ValueError(f"max_k must be an integer in [1, {self.max_phores}]")
            hi = min(hi, int(max_k))
        if lo > hi:
            raise ValueError(f"Empty pharmacophore count range [{lo}, {hi}]")
        if lo > 1 or hi < self.max_phores:
            masked = np.zeros_like(probs)
            masked[lo:hi + 1] = probs[lo:hi + 1]
            total = masked.sum()
            if total > 0:
                probs = masked / total
            else:
                masked[lo:hi + 1] = 1.0 / (hi - lo + 1)
                probs = masked
        return probs

    def sample(self, pocket_count, rng=None, k=None, *, min_k=None, max_k=None):
        if k is not None:
            if int(k) != k or not 1 <= k <= self.max_phores:
                raise ValueError(f"Explicit K must be an integer in [1, {self.max_phores}]")
            return int(k)
        rng = np.random.default_rng() if rng is None else rng
        dist = self.distribution(pocket_count, min_k=min_k, max_k=max_k)
        return int(rng.choice(self.max_phores + 1, p=dist))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # File handle prevents NumPy from silently changing a requested suffix.
        payload = dict(
            version=self.VERSION, histogram=self.histogram, probs=self.probs,
            sample_ids=np.asarray(self.sample_ids, dtype=str),
            source_fingerprint=self.source_fingerprint, max_phores=self.max_phores,
            sigma=self.sigma, smooth_k=self.smooth_k,
        )
        with path.open("wb") as handle:
            np.savez_compressed(handle, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != cls.VERSION:
                raise ValueError("Unsupported count prior version")
            smooth_k = bool(data["smooth_k"].item()) if "smooth_k" in data else True
            prior = cls(data["histogram"], sample_ids=data["sample_ids"].tolist(),
                        source_fingerprint=str(data["source_fingerprint"].item()),
                        max_phores=int(data["max_phores"]), sigma=float(data["sigma"]),
                        smooth_k=smooth_k)
            if not np.allclose(prior.probs, data["probs"], atol=1e-12, rtol=1e-12):
                raise ValueError("Stored prior probabilities do not match the histogram")
            return prior


def build_prior(dataset, train_ids, output, *, smooth_k=True):
    prior = CountPrior.from_dataset(dataset, train_ids, smooth_k=smooth_k)
    prior.save(output)
    return prior
