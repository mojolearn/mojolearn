# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The spatial statistics (lane spatial-2, 2026-11-29) through their RUN (neighbors/spatial_stats_run.mojo) on the
host x_neighbors image.

    spatial_autocorr, hand-checked on the path graph 0 - 1 - 2 - 3 (unit weights, no row normalisation) with
    x = 1, 2, 3, 4: Moran's I = n / S0 * sum w z z / sum z^2 = 4 / 6 * 2.5 / 5 = 1/3, its normality variance
    (n^2 S1 - n S2 + 3 S0^2) / ((n - 1)(n + 1) S0^2) - 1/9 = 140/540 - 1/9 = 4/27 (S0 = 6, S1 = 12, S2 = 40), its
    randomisation variance 62.4/216 - 1/9 (kurtosis 1.64), Geary's C = 3 * 6 / (2 * 6 * 5) = 0.3 with its
    normality variance 48/360; the one-sided normal p-value of I at z = sqrt(3); the l1 row normalisation;
    the published order (Moran descending, NaN last); Benjamini-Hochberg against statsmodels' definition;
    permutations: reproducible for a seed, the p-value in [1 / (P + 1), 1]; the refusals of a non-canonical row
    and of a column outside X.

Nothing is read from a fixture pack: every graph and value is written here.
"""
from core.neighbors_native_driver import XnDriver
from neighbors.spatial_stats_run import AutocorrRunRequest, AutocorrOutcome, spatial_autocorr_run
from x_neighbors.spatial_autocorr import (
    SA_MORAN, SA_GEARY, SA_ALT_SQUIDPY, SA_ALT_TWO_SIDED, SA_CORR_NONE, SA_CORR_BH, SA_R_STAT, SA_R_PNORM,
    SA_R_VNORM, SA_R_VRAND, SA_R_PSIM, SA_R_VSIM, SA_R_ADJ,
)
from x_neighbors.native_descriptor_host import xn_native_v1
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


def path_graph() -> Tuple[List[Int32], List[Int32]]:
    var ip: List[Int32] = [0, 1, 3, 5, 6]
    var ix: List[Int32] = [1, 0, 2, 1, 3, 2]
    return (ip^, ix^)


def autocorr_cols(ip: List[Int32], ix: List[Int32], w: List[Float32], x: List[Float32], n: Int, mf: Int, mode: Int,
                  cols: List[Int32], transform: Bool, n_perms: Int, seed: Int, corr: Int,
                  alternative: Int) raises -> AutocorrOutcome:
    """The RUN with every word given; `w` empty for unit weights, `cols` empty for every column."""
    var m = len(cols) if len(cols) > 0 else mf
    return spatial_autocorr_run(XnDriver(xn_native_v1), AutocorrRunRequest(
        Int(ip.unsafe_ptr()), Int(ix.unsafe_ptr()), Int(w.unsafe_ptr()) if len(w) > 0 else 0, Int(x.unsafe_ptr()),
        Int(cols.unsafe_ptr()) if len(cols) > 0 else 0, n, len(ix), mf, m, mode, transform, n_perms, seed, False,
        alternative, corr))


def autocorr(ip: List[Int32], ix: List[Int32], w: List[Float32], x: List[Float32], n: Int, mf: Int, mode: Int,
             transform: Bool = False, n_perms: Int = 0, seed: Int = 0, corr: Int = SA_CORR_NONE,
             alternative: Int = SA_ALT_SQUIDPY) raises -> AutocorrOutcome:
    var none = List[Int32]()
    return autocorr_cols(ip, ix, w, x, n, mf, mode, none, transform, n_perms, seed, corr, alternative)


def near(a: Float32, b: Float64, tol: Float64) -> Bool:
    return abs(Float64(a) - b) <= tol * max(1.0, abs(b))


def test_moran_geary_hand_checked() raises:
    var g = path_graph()
    var x: List[Float32] = [1, 2, 3, 4]
    var r = autocorr(g[0], g[1], List[Float32](), x, 4, 1, SA_MORAN)
    require(r.values[SA_R_STAT] == Float32(1.0 / 3.0), "Moran: I = " + String(r.values[SA_R_STAT]) + ", expected 1/3")
    require(near(r.values[SA_R_VNORM], 4.0 / 27.0, 1.0e-6), "Moran: var_norm = " + String(r.values[SA_R_VNORM]))
    require(near(r.values[SA_R_VRAND], 62.4 / 216.0 - 1.0 / 9.0, 1.0e-6),
            "Moran: var_rand = " + String(r.values[SA_R_VRAND]))
    # z = (1/3 + 1/3) / sqrt(4/27) = sqrt(3); the tail on z's side, 1 - Phi(z) = erfc(z / sqrt 2) / 2
    # (scipy.stats.norm.sf(sqrt(3)) = 0.0416322583...)
    var want = 0.0416322583
    require(abs(Float64(r.values[SA_R_PNORM]) - want) <= 5.0e-6, "Moran: pval_norm = "
            + String(r.values[SA_R_PNORM]) + ", expected " + String(want))
    var c = autocorr(g[0], g[1], List[Float32](), x, 4, 1, SA_GEARY)
    require(c.values[SA_R_STAT] == Float32(0.3), "Geary: C = " + String(c.values[SA_R_STAT]) + ", expected 0.3")
    require(near(c.values[SA_R_VNORM], 48.0 / 360.0, 1.0e-6), "Geary: var_norm = " + String(c.values[SA_R_VNORM]))
    # explicit unit weights give the same words as the weightless form
    var ones: List[Float32] = [1, 1, 1, 1, 1, 1]
    var r1 = autocorr(g[0], g[1], ones, x, 4, 1, SA_MORAN)
    require(r1.values[SA_R_STAT] == r.values[SA_R_STAT], "Moran: unit weights differ from no weights")


def test_row_normalisation() raises:
    # rows of the path graph normalised: w = 1, 1/2, 1/2, 1/2, 1/2, 1 (S0 = 4); sum w z_i z_j = z0 z1
    # + z1 (z0 + z2) / 2 + z2 (z1 + z3) / 2 + z3 z2 = 0.75 + 0.25 + 0.25 + 0.75 = 2; I = 4 / 4 * 2 / 5 = 0.4
    var g = path_graph()
    var x: List[Float32] = [1, 2, 3, 4]
    var r = autocorr(g[0], g[1], List[Float32](), x, 4, 1, SA_MORAN, transform=True)
    require(near(r.values[SA_R_STAT], 0.4, 1.0e-6), "normalised Moran: I = " + String(r.values[SA_R_STAT]))


def test_order_and_correction() raises:
    # features: x (I = 1/3), -x (the same I), a constant (NaN, last); then BH over the two finite p-values
    var g = path_graph()
    var x: List[Float32] = [1, 4, 7, 2, 3, 7, 3, 2, 7, 4, 1, 7]
    var r = autocorr(g[0], g[1], List[Float32](), x, 4, 3, SA_MORAN, corr=SA_CORR_BH)
    require(Int(r.order[0]) == 0 and Int(r.order[1]) == 1 and Int(r.order[2]) == 2,
            "order: " + String(r.order[0]) + ", " + String(r.order[1]) + ", " + String(r.order[2]))
    var last = r.values[SA_R_STAT * 3 + 2]
    require(last != last, "the constant feature's I is NaN")
    var p = r.values[SA_R_PNORM * 3]
    var adj = r.values[SA_R_ADJ * 3]
    # statsmodels fdr_bh over (p, p, NaN) with three tests: min over l >= rank of p_l * 3 / (l + 1) = p * 3 / 2
    require(near(adj, Float64(p) * 1.5, 1.0e-6), "BH: " + String(adj) + " for p = " + String(p))
    var adj_nan = r.values[SA_R_ADJ * 3 + 2]
    require(adj_nan != adj_nan, "a NaN p-value keeps a NaN adjusted value")


def test_permutations() raises:
    var g = path_graph()
    var x: List[Float32] = [1, 2, 3, 4]
    var a = autocorr(g[0], g[1], List[Float32](), x, 4, 1, SA_MORAN, n_perms=99, seed=7)
    var b = autocorr(g[0], g[1], List[Float32](), x, 4, 1, SA_MORAN, n_perms=99, seed=7)
    require(a.values[SA_R_PSIM] == b.values[SA_R_PSIM] and a.values[SA_R_VSIM] == b.values[SA_R_VSIM],
            "permutations: the same seed gives the same words")
    var ps = Float64(a.values[SA_R_PSIM])
    require(ps >= 1.0 / 100.0 and ps <= 1.0, "permutations: pval_sim = " + String(ps))
    require(a.values[SA_R_VSIM] > Float32(0), "permutations: var_sim = " + String(a.values[SA_R_VSIM]))
    # I = 1/3 is the largest value any of the 24 orders reaches (the sorted order and its reverse), so the
    # two-sided count is 2 * (k + 1) / (P + 1) with k the replicates reaching it
    var t = autocorr(g[0], g[1], List[Float32](), x, 4, 1, SA_MORAN, n_perms=99, seed=7,
                     alternative=SA_ALT_TWO_SIDED)
    require(Float64(t.values[SA_R_PSIM]) <= 1.0, "two-sided pval_sim in [0, 1]")


def test_refusals() raises:
    var x: List[Float32] = [1, 2, 3, 4]
    var ip: List[Int32] = [0, 1, 3, 5, 6]
    var unsorted: List[Int32] = [1, 2, 0, 1, 3, 2]
    var refused = False
    try:
        _ = autocorr(ip, unsorted, List[Float32](), x, 4, 1, SA_MORAN)
    except e:
        refused = "row 1" in String(e)
    require(refused, "an unsorted row is refused by its index")
    var g = path_graph()
    var cols: List[Int32] = [0, 3]
    refused = False
    try:
        _ = autocorr_cols(g[0], g[1], List[Float32](), x, 4, 1, SA_MORAN, cols, False, 0, 0, SA_CORR_NONE,
                          SA_ALT_SQUIDPY)
    except e:
        refused = "genes[1]" in String(e)
    require(refused, "a column outside X is refused")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
