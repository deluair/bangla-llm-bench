"""Pure-stdlib statistical inference utilities for paired binary benchmark evaluation.

Implements exact two-sided McNemar binomial tests, Holm-Bonferroni family-wise error
control, Wilson score intervals, and design-aware (i.i.d., stratified, and
cluster-robust) paired percentile bootstrap confidence intervals.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

Z_95 = 1.959963984540054


def paired_contingency(ok_en: Sequence[int], ok_bn: Sequence[int]) -> tuple[int, int, int, int]:
    """Return (both_right, en_only, bn_only, both_wrong) for matched binary outcomes."""
    if len(ok_en) != len(ok_bn):
        raise ValueError(f"Mismatched lengths: {len(ok_en)} vs {len(ok_bn)}")
    n11 = n10 = n01 = n00 = 0
    for e, b in zip(ok_en, ok_bn, strict=True):
        if isinstance(e, bool) or isinstance(b, bool) or e not in (0, 1) or b not in (0, 1):
            raise ValueError(f"Expected binary outcomes in {{0, 1}}, got ({e!r}, {b!r})")
        if e and b:
            n11 += 1
        elif e and not b:
            n10 += 1
        elif not e and b:
            n01 += 1
        else:
            n00 += 1
    return n11, n10, n01, n00


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value on discordant pairs (n10, n01).

    Under H0: P(en_only | discordant) = 0.5, returns 2 * P(X <= min(n10, n01))
    for X ~ Binomial(n10 + n01, 0.5), capped at 1.0. Uses exact ldexp arithmetic for
    n <= 1000 and log-gamma log-sum-exp for larger n to avoid floating-point underflow.
    """
    if isinstance(n10, bool) or isinstance(n01, bool) or not isinstance(n10, int) or not isinstance(n01, int):
        raise ValueError(f"Discordant counts must be integers, got ({n10!r}, {n01!r})")
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be non-negative, got ({n10}, {n01})")
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    if 2 * k == n:
        return 1.0
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1))
        return min(1.0, math.ldexp(float(tail), 1 - n))

    log_n_fact = math.lgamma(n + 1)
    log_half_n = -n * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    m = max(log_terms)
    log_tail = m + math.log(sum(math.exp(t - m) for t in log_terms))
    return min(1.0, 2.0 * math.exp(log_tail))


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni step-down family-wise adjusted p-values in original order."""
    m = len(pvals)
    if m == 0:
        return []
    for p in pvals:
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value must be in [0, 1], got {p!r}")
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        candidate = min(1.0, (m - rank_idx) * pvals[orig_idx])
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = running_max
    return adjusted


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Return Wilson score confidence interval (lo, hi) for binomial proportion k/n."""
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise ValueError(f"Binomial counts must be integers, got k={k!r}, n={n!r}")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z < 0.0:
        raise ValueError(f"z must be finite and non-negative, got {z!r}")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    if not math.isfinite(z2):
        return 0.0, 1.0
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return lo, hi


def _validate_bootstrap_params(reps: int, alpha: float) -> None:
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps!r}")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not (0.0 < alpha < 1.0)
    ):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")


def _validate_finite_diffs(diffs: Sequence[int | float]) -> None:
    for x in diffs:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"Bootstrap differences must be finite numbers, got {x!r}")


def _percentile_bounds(sorted_vals: list[float], alpha: float) -> tuple[float, float]:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    reps = len(sorted_vals)
    lo_idx = max(0, min(reps - 1, int((alpha / 2.0) * reps)))
    hi_idx = max(0, min(reps - 1, int((1.0 - alpha / 2.0) * reps)))
    return sorted_vals[lo_idx], sorted_vals[hi_idx]


def bootstrap_ci(
    diffs: Sequence[int | float], reps: int = 5000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Paired i.i.d. percentile bootstrap confidence interval for the mean of diffs."""
    _validate_bootstrap_params(reps, alpha)
    if not diffs:
        return 0.0, 0.0
    _validate_finite_diffs(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(reps))
    return _percentile_bounds(means, alpha)


def stratified_bootstrap_ci(
    strata_diffs: Sequence[Sequence[int | float]], reps: int = 5000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Within-stratum paired bootstrap CI for stratified designs (e.g., MMLU 57 subjects)."""
    _validate_bootstrap_params(reps, alpha)
    non_empty = [s for s in strata_diffs if s]
    for stratum in non_empty:
        _validate_finite_diffs(stratum)
    total_n = sum(len(s) for s in non_empty)
    if total_n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(reps):
        acc = 0.0
        for stratum in non_empty:
            m = len(stratum)
            for _ in range(m):
                acc += rng.choice(stratum)
        means.append(acc / total_n)
    means.sort()
    return _percentile_bounds(means, alpha)


def cluster_bootstrap_ci(
    cluster_diffs: Sequence[Sequence[int | float]], reps: int = 5000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Cluster-robust paired bootstrap CI resampling clusters with replacement (e.g., Belebele passages)."""
    _validate_bootstrap_params(reps, alpha)
    non_empty = [c for c in cluster_diffs if c]
    for cluster in non_empty:
        _validate_finite_diffs(cluster)
    if not non_empty:
        return 0.0, 0.0
    rng = random.Random(seed)
    n_clusters = len(non_empty)
    cluster_sums = [sum(c) for c in non_empty]
    cluster_lens = [len(c) for c in non_empty]
    means: list[float] = []
    for _ in range(reps):
        num = 0.0
        den = 0
        for _ in range(n_clusters):
            idx = rng.randrange(n_clusters)
            num += cluster_sums[idx]
            den += cluster_lens[idx]
        means.append(num / den)
    means.sort()
    return _percentile_bounds(means, alpha)
