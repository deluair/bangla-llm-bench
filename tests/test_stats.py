"""Mathematical invariant and edge-case tests for bench.stats."""

import math

import pytest

from bench import stats


def test_paired_contingency_identities_and_validation():
    en = [1, 1, 1, 0, 0, 1]
    bn = [1, 0, 1, 1, 0, 0]
    n11, n10, n01, n00 = stats.paired_contingency(en, bn)
    assert (n11, n10, n01, n00) == (2, 2, 1, 1)
    assert n11 + n10 + n01 + n00 == len(en)
    assert math.isclose((n01 - n10) / len(en), (sum(bn) - sum(en)) / len(en))

    with pytest.raises(ValueError, match="Mismatched lengths"):
        stats.paired_contingency([1, 0], [1])
    with pytest.raises(ValueError, match="binary"):
        stats.paired_contingency([2], [1])


def test_mcnemar_exact_p_analytical_symmetry_and_large_n():
    assert stats.mcnemar_exact_p(0, 0) == 1.0
    assert stats.mcnemar_exact_p(5, 5) == 1.0
    assert stats.mcnemar_exact_p(1, 0) == 1.0
    assert stats.mcnemar_exact_p(2, 0) == 0.5
    assert math.isclose(stats.mcnemar_exact_p(6, 0), 2.0 / 64.0, rel_tol=1e-12)
    assert math.isclose(stats.mcnemar_exact_p(11, 1), stats.mcnemar_exact_p(1, 11), rel_tol=1e-12)
    assert stats.mcnemar_exact_p(12, 0) < stats.mcnemar_exact_p(8, 2) < stats.mcnemar_exact_p(5, 4)

    # Large-n branch (n = 1100 > 1000) must not underflow/overflow and must match normal z-approx closely.
    p_large = stats.mcnemar_exact_p(600, 500)
    z = (abs(600 - 500) - 1.0) / math.sqrt(1100.0)
    p_approx = math.erfc(z / math.sqrt(2.0))
    assert 0.0 < p_large < 0.01
    assert abs(p_large - p_approx) < 5e-4

    # Balanced large n returns exact 1.0.
    assert stats.mcnemar_exact_p(600, 600) == 1.0

    with pytest.raises(ValueError, match="non-negative"):
        stats.mcnemar_exact_p(-1, 2)


def test_holm_bonferroni_exact_order_and_monotonicity():
    raw = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> step-down max gives 0.06 for last two.
    adj = stats.holm_bonferroni(raw)
    assert [round(x, 6) for x in adj] == [0.03, 0.06, 0.06, 0.02]
    assert all(a >= r for a, r in zip(adj, raw, strict=True))
    assert stats.holm_bonferroni([]) == []

    with pytest.raises(ValueError, match="p-value"):
        stats.holm_bonferroni([0.2, 1.5])


def test_wilson_ci_bounds_symmetry_and_width():
    lo0, hi0 = stats.wilson_ci(0, 100)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.05

    lo1, hi1 = stats.wilson_ci(100, 100)
    assert hi1 == 1.0 and 0.95 < lo1 < 1.0

    lo_mid, hi_mid = stats.wilson_ci(50, 100)
    assert math.isclose(lo_mid + hi_mid, 1.0, abs_tol=1e-12)

    lo_big, hi_big = stats.wilson_ci(500, 1000)
    assert (hi_big - lo_big) < (hi_mid - lo_mid)

    assert stats.wilson_ci(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.wilson_ci(11, 10)


def test_stratified_bootstrap_zero_width_for_homogeneous_strata():
    # Two strata with identical internal outcomes (-1 vs +1): stratified resampling has zero variance,
    # whereas i.i.d. resampling mixes strata and has strictly positive width.
    strata = [[-1, -1, -1, -1, -1], [1, 1, 1, 1, 1]]
    lo_s, hi_s = stats.stratified_bootstrap_ci(strata, reps=500, seed=0)
    assert (lo_s, hi_s) == (0.0, 0.0)

    flat = [x for s in strata for x in s]
    lo_i, hi_i = stats.bootstrap_ci(flat, reps=500, seed=0)
    assert hi_i - lo_i > 0.5


def test_cluster_bootstrap_widens_for_perfectly_correlated_clusters():
    # 50 clusters of size 2 where both items in a cluster share identical outcomes (-1 or 0):
    # perfect intra-cluster correlation (rho = 1) inflates SE by sqrt(2) vs i.i.d. bootstrap.
    clusters = [[-1, -1]] * 25 + [[0, 0]] * 25
    flat = [x for c in clusters for x in c]
    lo_cl, hi_cl = stats.cluster_bootstrap_ci(clusters, reps=2000, seed=0)
    lo_iid, hi_iid = stats.bootstrap_ci(flat, reps=2000, seed=0)
    ratio = (hi_cl - lo_cl) / (hi_iid - lo_iid)
    assert 1.20 < ratio < 1.65


def test_bootstrap_validation_and_empty_inputs():
    assert stats.bootstrap_ci([]) == (0.0, 0.0)
    assert stats.stratified_bootstrap_ci([]) == (0.0, 0.0)
    assert stats.cluster_bootstrap_ci([]) == (0.0, 0.0)
    with pytest.raises(ValueError, match="reps"):
        stats.bootstrap_ci([0, 1], reps=0)
    with pytest.raises(ValueError, match="alpha"):
        stats.bootstrap_ci([0, 1], reps=10, alpha=1.2)


def test_mcnemar_exact_p_boundary_continuity_and_type_guards():
    # Continuity and exactness across the n <= 1000 exact ldexp / n > 1000 log-gamma boundary.
    p_1000 = stats.mcnemar_exact_p(520, 480)
    p_1001 = stats.mcnemar_exact_p(520, 481)
    assert 0.0 < p_1000 < p_1001 < 1.0
    assert math.isclose(stats.mcnemar_exact_p(1000, 0), math.ldexp(1.0, -999), rel_tol=1e-12)
    # Extreme tail beyond IEEE-754 float min underflows cleanly to 0.0 without OverflowError.
    assert stats.mcnemar_exact_p(1100, 0) == 0.0
    for a, b in ((0, 7), (3, 19), (499, 501), (610, 490)):
        assert math.isclose(stats.mcnemar_exact_p(a, b), stats.mcnemar_exact_p(b, a), rel_tol=1e-12)
    with pytest.raises(ValueError, match="integers"):
        stats.mcnemar_exact_p(True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integers"):
        stats.mcnemar_exact_p(1.5, 2)  # type: ignore[arg-type]


def test_wilson_holm_and_bootstrap_reject_nan_inf_and_invalid_params():
    # wilson_ci must never produce inverted intervals or NaN bounds.
    with pytest.raises(ValueError, match="finite and non-negative"):
        stats.wilson_ci(5, 10, z=-1.96)
    with pytest.raises(ValueError, match="finite and non-negative"):
        stats.wilson_ci(5, 10, z=float("nan"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        stats.wilson_ci(5, 10, z=float("inf"))
    with pytest.raises(ValueError, match="integers"):
        stats.wilson_ci(True, 10)  # type: ignore[arg-type]
    assert stats.wilson_ci(5, 10, z=0.0) == (0.5, 0.5)

    # holm_bonferroni dominance & permutation invariance + rejection of NaN/Inf/bool.
    pvals = [0.002, 0.04, 0.015, 0.2, 0.015]
    adj = stats.holm_bonferroni(pvals)
    m = len(pvals)
    for raw, a in zip(pvals, adj, strict=True):
        assert raw <= a <= min(1.0, m * raw) + 1e-15
    rev_adj = stats.holm_bonferroni(list(reversed(pvals)))
    assert list(reversed(rev_adj)) == adj
    for bad in ([float("nan")], [float("inf")], [-0.01], [True]):
        with pytest.raises(ValueError, match="p-value"):
            stats.holm_bonferroni(bad)  # type: ignore[arg-type]

    # Bootstraps validate alpha even on empty input and reject NaN/Inf data.
    with pytest.raises(ValueError, match="alpha"):
        stats.bootstrap_ci([], reps=10, alpha=2.0)
    with pytest.raises(ValueError, match="alpha"):
        stats.stratified_bootstrap_ci([], reps=10, alpha=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        stats.bootstrap_ci([0.0, float("nan"), 1.0], reps=10)
    with pytest.raises(ValueError, match="finite"):
        stats.stratified_bootstrap_ci([[0.0, float("inf")]], reps=10)
    with pytest.raises(ValueError, match="finite"):
        stats.cluster_bootstrap_ci([[0.0, float("-inf")]], reps=10)


def test_paired_contingency_rejects_bool_and_wilson_handles_extreme_z():
    with pytest.raises(ValueError, match="binary"):
        stats.paired_contingency([True], [1])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="binary"):
        stats.paired_contingency([0], [False])  # type: ignore[list-item]

    # Huge finite z where z*z overflows IEEE-754 float must return (0.0, 1.0), never (nan, nan).
    lo, hi = stats.wilson_ci(5, 10, z=1e200)
    assert (lo, hi) == (0.0, 1.0)
    assert math.isfinite(lo) and math.isfinite(hi)
