"""Seeded percentile bootstrap; resample independent counterfactual groups."""

import math
import random


def bootstrap_ci(clusters, *, samples=2000, seed=42, confidence=0.95):
    """Each cluster is a list of sample values; retain all members on resampling."""
    if samples < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings")
    if not clusters or any(not cluster for cluster in clusters):
        raise ValueError("Bootstrap requires nonempty clusters")
    if any(not math.isfinite(float(value)) for cluster in clusters for value in cluster):
        raise ValueError("Bootstrap values must be finite")
    totals = [(sum(cluster), len(cluster)) for cluster in clusters]
    rng, values = random.Random(seed), []
    for _ in range(samples):
        drawn = rng.choices(totals, k=len(totals))
        values.append(sum(row[0] for row in drawn) / sum(row[1] for row in drawn))
    values.sort()

    def quantile(q):
        index = (len(values) - 1) * q
        lower = int(index)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (index - lower)

    return {"estimate": sum(row[0] for row in totals) / sum(row[1] for row in totals),
            "low": quantile((1 - confidence) / 2), "high": quantile((1 + confidence) / 2),
            "confidence": confidence, "resamples": samples, "seed": seed, "independent_groups": len(totals)}


def paired_bootstrap_ci(first, second, *, samples=2000, seed=42):
    """Aligned lists of clusters from two models/conditions; estimate first minus second."""
    if len(first) != len(second) or any(len(a) != len(b) for a, b in zip(first, second)):
        raise ValueError("Paired bootstrap requires aligned groups and samples")
    return bootstrap_ci([[a - b for a, b in zip(left, right)] for left, right in zip(first, second)],
                        samples=samples, seed=seed)
