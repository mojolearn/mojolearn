# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    lane spatial-3 (2026-11-29): the isotropic weight against a numerical integration over 200000 angles, the
    translation weight's trim to 100; Ripley's K (Squidpy's pairs and the translation rows) and co-occurrence
    from the cell grid against a brute force over the 20 x 20 lattice.
    lane spatial-4 (2026-11-29): Ripley's G from the clusters' own grids, hand-checked on two halves of the
    lattice, the simulations' grids (reproducible, bounded, monotone) and F; the hull from its blocks on 2502
    points (three blocks) against the hexagon's area.

Nothing is read from a fixture pack: every graph and value is written here.
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.spatial_stats_run import AutocorrRunRequest, AutocorrOutcome, spatial_autocorr_run
from x_neighbors.spatial_stats_words import (
    SA_MORAN, SA_GEARY, SA_ALT_SQUIDPY, SA_ALT_TWO_SIDED, SA_CORR_NONE, SA_CORR_BH, SA_R_STAT, SA_R_PNORM,
    SA_R_VNORM, SA_R_VRAND, SA_R_PSIM, SA_R_VSIM, SA_R_ADJ,
)
from neighbors.spatial_stats_run import (
    RipleyRunRequest, RipleyOutcome, spatial_ripley_run, NhoodRunRequest, spatial_nhood_run, CooccurRunRequest,
    spatial_cooccur_run,
)
from x_neighbors.spatial_stats_words import (
    RP_MODE_F, RP_MODE_G, RP_MODE_L, RP_MODE_K, RP_CORR_SQUIDPY, RP_CORR_NONE, RP_CORR_BORDER, RP_CORR_ISOTROPIC,
    RP_CORR_TRANSLATION, RP_WINDOW_HULL, RP_WINDOW_GIVEN, M_AREA_W,
)
from x_neighbors.native_descriptor_host import xn_native_v1
from x_neighbors.spatial_ripley import rp_iso_weight, rp_trans_weight
from std.math import cos, sin
from std.memory import bitcast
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
        refused = "item number 2 of genes" in String(e)  # (named by its ordinal, the same words in every language)
    require(refused, "a column outside X is refused")


# ------------------------------------------------------------------ ripley
def ripley_run(xy: List[Float32], codes: List[Int32], k: Int, mode: Int, support: List[Float32], corr: Int,
               window: Int, wx0: Float64, wx1: Float64, wy0: Float64, wy1: Float64, n_neigh: Int, n_sims: Int,
               seed: Int, n_obs: Int = 32) raises -> RipleyOutcome:
    return spatial_ripley_run(XnDriver(xn_native_v1), RipleyRunRequest(
        Int(xy.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(support.unsafe_ptr()), len(codes), k, mode, n_neigh,
        n_sims, n_obs, len(support), seed, corr, window, 0, -1.0, 0.0, wx0, wx1, wy0, wy1))


def test_ripley_k_corrections_hand_checked() raises:
    # the unit square's corners, one cluster: four sides of length 1, two diagonals of length sqrt 2
    var xy: List[Float32] = [0, 0, 1, 0, 0, 1, 1, 1]
    var codes: List[Int32] = [0, 0, 0, 0]
    var sup: List[Float32] = [0, 0.5, 1.0, 1.5]
    # Squidpy's L on the hull (area 1), pairs at distance at most r (KDTree.two_point_correlation, squidpy
    # gr/_ripley.py:230; api-gaps-sc, was below r): at 1 the 4 sides, K = 2 * 4 / 4 / (4 / 1) = 0.5; at 1.5 all
    # 6, K = 2 * 6 / 4 / (4 / 1) = 0.75
    var l = ripley_run(xy, codes, 1, RP_MODE_L, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 0, 0)
    require(near(l.obs[2], 0.39894228, 1.0e-6) and near(l.obs[3], 0.48860251, 1.0e-6),
            "Squidpy L: " + String(l.obs[2]) + ", " + String(l.obs[3]) + ", expected sqrt(0.5 / pi) and "
            + "sqrt(0.75 / pi)")
    require(near(l.meta[M_AREA_W], 1.0, 1.0e-6), "the hull of the unit square has area 1")
    # spatstat's K in the window [-1, 2]^2 (area 9), ordered pairs: 8 at 1, 12 at sqrt 2
    var kn = ripley_run(xy, codes, 1, RP_MODE_K, sup, RP_CORR_NONE, RP_WINDOW_GIVEN, -1, 2, -1, 2, 1, 0, 0)
    require(near(kn.obs[2], 6.0, 1.0e-6) and near(kn.obs[3], 9.0, 1.0e-6),
            "K none: " + String(kn.obs[2]) + ", " + String(kn.obs[3]) + ", expected 9/12 * 8 and 9/12 * 12")
    # translation: a side's weight 9 / (2 * 3) = 1.5, a diagonal's 9 / (2 * 2) = 2.25
    var kt = ripley_run(xy, codes, 1, RP_MODE_K, sup, RP_CORR_TRANSLATION, RP_WINDOW_GIVEN, -1, 2, -1, 2, 1, 0, 0)
    require(near(kt.obs[2], 9.0, 1.0e-6) and near(kt.obs[3], 15.75, 1.0e-6),
            "K translation: " + String(kt.obs[2]) + ", " + String(kt.obs[3]))
    # isotropic: a side's circle lies inside (weight 1), a diagonal's has half its circumference outside
    # (two quarter arcs past the near sides, weight 2): 9/12 * 8 and 9/12 * (8 + 8)
    var ki = ripley_run(xy, codes, 1, RP_MODE_K, sup, RP_CORR_ISOTROPIC, RP_WINDOW_GIVEN, -1, 2, -1, 2, 1, 0, 0)
    require(near(ki.obs[2], 6.0, 1.0e-6) and near(ki.obs[3], 12.0, 1.0e-5),
            "K isotropic: " + String(ki.obs[2]) + ", " + String(ki.obs[3]))
    # border: every point is 1 from the window's edge; at r = 1, 8 pairs / (4 points * 4 / 9) = 4.5; at
    # r = 1.5 no point remains (NaN)
    var kb = ripley_run(xy, codes, 1, RP_MODE_K, sup, RP_CORR_BORDER, RP_WINDOW_GIVEN, -1, 2, -1, 2, 1, 0, 0)
    require(near(kb.obs[2], 4.5, 1.0e-6) and kb.obs[3] != kb.obs[3],
            "K border: " + String(kb.obs[2]) + ", " + String(kb.obs[3]))


def test_ripley_no_value_is_one_word() raises:
    # the border correction at radius 4: no point is 4 from an edge of a 3 x 3 window, so K and L are 0 / 0: the one quiet
    # NaN word on every column, not the hardware's (x86-64 0xFFC00000, NVIDIA 0x7FFFFFFF)
    var xy: List[Float32] = [0, 0, 1, 0, 0, 1, 1, 1]
    var codes: List[Int32] = [0, 0, 0, 0]
    var sup: List[Float32] = [0, 4]
    var modes: List[Int] = [RP_MODE_K, RP_MODE_L]
    for m in modes:  # small-loop(the two statistics)
        var r = ripley_run(xy, codes, 1, m, sup, RP_CORR_BORDER, RP_WINDOW_GIVEN, -1, 2, -1, 2, 1, 2, 3)
        require(bitcast[DType.uint32](r.obs[1]) == 0x7FC00000, "a statistic with no value is not the quiet NaN word")
        for i in range(len(r.sims)):  # small-loop(two simulations of two radii)
            require(r.sims[i] == r.sims[i] or bitcast[DType.uint32](r.sims[i]) == 0x7FC00000,
                    "a simulated statistic with no value is not the quiet NaN word")


def test_ripley_g_and_f() raises:
    # cluster 0 = {(0, 0)}, cluster 1 = {(3, 0), (3, 4)}; G with one neighbour over the bins [0, 2), [2, 4), [4, 6]
    var xy: List[Float32] = [0, 0, 3, 0, 3, 4]
    var codes: List[Int32] = [0, 1, 1]
    var sup: List[Float32] = [0, 2, 4, 6]
    var gr = ripley_run(xy, codes, 2, RP_MODE_G, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 3, 5)
    # cluster 0: the distances 3 and 5 -> [0, 0, 0.5, 1]; cluster 1: the distance 3 -> [0, 0, 1, 1]
    require(gr.obs[0] == Float32(0) and gr.obs[1] == Float32(0) and gr.obs[2] == Float32(0.5)
            and gr.obs[3] == Float32(1), "G cluster 0: " + String(gr.obs[2]) + ", " + String(gr.obs[3]))
    require(gr.obs[6] == Float32(1) and gr.obs[7] == Float32(1), "G cluster 1: " + String(gr.obs[6]))
    require(near(gr.meta[M_AREA_W], 6.0, 1.0e-6), "the hull of the triangle has area 6")
    var g2 = ripley_run(xy, codes, 2, RP_MODE_G, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 3, 5)
    for w in range(len(gr.sims)):  # small-loop: three simulations of four radii
        require(gr.sims[w] == g2.sims[w], "G: the same seed gives the same simulations")
    var f = ripley_run(xy, codes, 2, RP_MODE_F, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 2, 1)
    require(f.obs[0] == Float32(0) and f.obs[3] == Float32(1), "F: from 0 to 1 over the support")
    for w in range(1, 4):  # small-loop: the four radii
        require(f.obs[w] >= f.obs[w - 1], "F is non-decreasing")
    var refused = False
    try:
        _ = ripley_run(xy, codes, 2, RP_MODE_G, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 2, 0, 0)
    except e:
        refused = "cluster 0" in String(e)
    require(refused, "n_neigh above a cluster's size is refused by the cluster")


# ------------------------------------------------------------------ nhood_enrichment, co_occurrence
def test_nhood_enrichment() raises:
    # the path 0 - 1 - 2 - 3 with labels 0, 0, 1, 1: count = [[2, 1], [1, 2]]
    var g = path_graph()
    var lab: List[Int32] = [0, 0, 1, 1]
    var r = spatial_nhood_run(XnDriver(xn_native_v1), NhoodRunRequest(
        Int(g[0].unsafe_ptr()), Int(g[1].unsafe_ptr()), Int(lab.unsafe_ptr()), 0, 4, 6, 2, 50, 3))
    require(Int(r.count[0]) == 2 and Int(r.count[1]) == 1 and Int(r.count[2]) == 1 and Int(r.count[3]) == 2,
            "nhood counts: " + String(r.count[0]) + ", " + String(r.count[1]) + ", " + String(r.count[2]) + ", "
            + String(r.count[3]))
    var r2 = spatial_nhood_run(XnDriver(xn_native_v1), NhoodRunRequest(
        Int(g[0].unsafe_ptr()), Int(g[1].unsafe_ptr()), Int(lab.unsafe_ptr()), 0, 4, 6, 2, 50, 3))
    require(r.zscore[0] == r2.zscore[0] and r.zscore[3] == r2.zscore[3], "nhood: the same seed, the same z")
    # libraries equal to the clusters: a shuffle within a library keeps every label, so std = 0 and z is NaN
    var libs: List[Int32] = [0, 0, 1, 1]
    var r3 = spatial_nhood_run(XnDriver(xn_native_v1), NhoodRunRequest(
        Int(g[0].unsafe_ptr()), Int(g[1].unsafe_ptr()), Int(lab.unsafe_ptr()), Int(libs.unsafe_ptr()), 4, 6, 2,
        10, 3))
    require(r3.zscore[0] != r3.zscore[0], "nhood: shuffles within libraries that hold one cluster change nothing")
    # the requests carry addresses: each buffer stays alive past the runs that read it
    _ = g^
    _ = lab^
    _ = libs^


def test_co_occurrence_hand_checked() raises:
    # (0, 0), (1, 0), (3, 0) labelled 0, 0, 1; thresholds 1.5, 2.5 (the given interval sorted first)
    var xy: List[Float32] = [0, 0, 1, 0, 3, 0]
    var lab: List[Int32] = [0, 0, 1]
    var iv: List[Float32] = [2.5, 0, 1.5]
    var r = spatial_cooccur_run(XnDriver(xn_native_v1), CooccurRunRequest(
        Int(xy.unsafe_ptr()), Int(lab.unsafe_ptr()), Int(iv.unsafe_ptr()), 3, 2, 3, 2))
    require(r.interval[0] == Float32(0) and r.interval[1] == Float32(1.5) and r.interval[2] == Float32(2.5),
            "co_occurrence: the given interval sorted")
    # occ[(a K + b) (L - 1) + k], no cell paired with itself (api-gaps-sc; squidpy gr/_ppatterns.py:315-316) and
    # 0 where a label has no pair (gr/_ppatterns.py:377): within 1.5 the pairs (0, 1), (1, 0), p = [[1, 0],
    # [0, 0]]: 1, and 0 for label 1; within 2.5 also (1, 2), (2, 1), p = [[2, 1], [1, 0]] / 4: 8/9, 4/3, 0
    require(near(r.occ[0], 1.0, 1.0e-6) and r.occ[6] == Float32(0) and r.occ[2] == Float32(0),
            "co_occurrence within 1.5: " + String(r.occ[0]) + ", " + String(r.occ[6]))
    require(near(r.occ[1], 8.0 / 9.0, 1.0e-6) and near(r.occ[3], 4.0 / 3.0, 1.0e-6) and r.occ[7] == Float32(0),
            "co_occurrence within 2.5: " + String(r.occ[1]) + ", " + String(r.occ[3]) + ", " + String(r.occ[7]))
    # Squidpy's thresholds: the two smallest x + y (0 and 1) at distance 1, half the distance of 0 and 3
    var d = spatial_cooccur_run(XnDriver(xn_native_v1), CooccurRunRequest(
        Int(xy.unsafe_ptr()), Int(lab.unsafe_ptr()), 0, 3, 2, 3, 2))
    require(d.interval[0] == Float32(1) and d.interval[1] == Float32(1.25) and d.interval[2] == Float32(1.5),
            "co_occurrence thresholds: " + String(d.interval[0]) + ", " + String(d.interval[2]))
    # the requests carry addresses: each buffer stays alive past the runs that read it
    _ = xy^
    _ = lab^
    _ = iv^


# ------------------------------------------------------------------ lane spatial-3
def lattice20() -> List[Float32]:
    """The 20 x 20 unit lattice, point (x, y) = 20 y + x."""
    var xy = List[Float32]()
    for y in range(20):  # small-loop: rows
        for x in range(20):  # small-loop: columns
            xy.append(Float32(x))
            xy.append(Float32(y))
    return xy^


def test_ripley_edge_weights() raises:
    # the isotropic weight's derivation (spatial_ripley.mojo rp_iso_weight) against a numerical integration:
    # the fraction of 100000 equally spaced angles whose circle point lies in [0, 4] x [0, 3]; a corner within
    # d, one side, no side, the opposite corner (lane fixtures-light-2, 2026-11-29: was 200000; the midpoint
    # count errs by at most one angle per boundary crossing, at most 4 / m = 4e-5 against the 1e-4 tolerance)
    var ax: List[Float64] = [0.5, 2.0, 2.0, 0.2]
    var ay: List[Float64] = [0.7, 0.3, 1.5, 2.9]
    var dd: List[Float64] = [1.2, 1.0, 1.0, 1.4]
    var m = 100000
    for c in range(4):  # small-loop: four cases
        var inside = 0
        for a in range(m):  # small-loop: the integration's angles
            var th = 2.0 * 3.141592653589793 * (Float64(a) + 0.5) / Float64(m)
            var x = ax[c] + dd[c] * cos(th)
            var y = ay[c] + dd[c] * sin(th)
            if x >= 0.0 and x <= 4.0 and y >= 0.0 and y <= 3.0:
                inside += 1
        var frac = Float64(inside) / Float64(m)
        var w = Float64(rp_iso_weight(Float32(ax[c]), Float32(ay[c]), 0, 4, 0, 3, Float32(dd[c])))
        require(abs(1.0 / w - frac) <= 1.0e-4, "isotropic weight, case " + String(c) + ": 1 / w = "
                + String(1.0 / w) + ", integrated " + String(frac))
    # translation: area / ((W - |dx|) (H - |dy|)); a pair spanning the whole width is trimmed to 100
    # (spatstat's maxedgewt), never inf
    require(rp_trans_weight(0, 0, 1, 1, 0, 4, 0, 3, 12) == Float32(2), "translation weight 12 / (3 * 2)")
    require(rp_trans_weight(0, 0, 4, 1, 0, 4, 0, 3, 12) == Float32(100), "translation across the window: 100")
    require(rp_trans_weight(1, 0, 3, 3, 0, 4, 0, 3, 12) == Float32(100), "translation across the height: 100")


def test_ripley_grid_pairs() raises:
    # 400 lattice points, one cluster, the support [0, 0.5, 1, 1.5] (given): the rings of 1.5 hold fewer cells
    # than half the points, so the pairs come from the grid; they must be the brute force's
    var xy = lattice20()
    var codes = List[Int32](length=400, fill=Int32(0))
    var sup: List[Float32] = [0, 0.5, 1.0, 1.5]
    # Squidpy's pairs within 1.5: 760 at 1, 722 at sqrt 2; the hull has area 361; K = 2 pairs / N / (N / area).
    # Squidpy counts a pair at distance at most r (KDTree.two_point_correlation; api-gaps-sc made the product
    # non-strict), so r = 1 holds the 760 pairs at distance 1 and r = 0.5 none
    var l = ripley_run(xy, codes, 1, RP_MODE_K, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 0, 0)
    var want = 2.0 * 1482.0 / 400.0 / (400.0 / 361.0)
    var want1 = 2.0 * 760.0 / 400.0 / (400.0 / 361.0)
    require(l.obs[1] == Float32(0) and near(l.obs[2], want1, 1.0e-5) and near(l.obs[3], want, 1.0e-5),
            "grid K (Squidpy): " + String(l.obs[1]) + ", " + String(l.obs[2]) + ", " + String(l.obs[3])
            + ", expected 0, " + String(want1) + ", " + String(want))
    # translation in the window [0, 19]^2 (area 361): sum over ordered pairs within 1.5 of the weights
    var kt = ripley_run(xy, codes, 1, RP_MODE_K, sup, RP_CORR_TRANSLATION, RP_WINDOW_GIVEN, 0, 19, 0, 19, 1, 0, 0)
    var tot = 0.0
    var tot1 = 0.0
    for i in range(400):  # small-loop: the brute force
        for j in range(400):  # small-loop: the brute force
            if i == j:
                continue
            var dx = abs(Float64(xy[2 * j]) - Float64(xy[2 * i]))
            var dy = abs(Float64(xy[2 * j + 1]) - Float64(xy[2 * i + 1]))
            var d2 = dx * dx + dy * dy
            if d2 <= 2.25:
                var w = 361.0 / ((19.0 - dx) * (19.0 - dy))
                tot += w
                if d2 <= 1.0:
                    tot1 += w
    require(near(kt.obs[3], 361.0 * tot / (400.0 * 399.0), 1.0e-4) and near(kt.obs[2], 361.0 * tot1 / (400.0 * 399.0),
            1.0e-4), "grid K (translation): " + String(kt.obs[2]) + ", " + String(kt.obs[3]))


def test_co_occurrence_grid() raises:
    # the 20 x 20 lattice, labels by x < 10, the interval [0, 1, 1.5]: the rings of 1.5 pay, so the counts come
    # from the grid; the scores against the brute force over every ordered pair of two cells (api-gaps-sc: a
    # cell is not paired with itself, as Squidpy)
    var xy = lattice20()
    var lab = List[Int32]()
    for p in range(400):  # small-loop: the labels
        lab.append(Int32(0 if Int(xy[2 * p]) < 10 else 1))
    var iv: List[Float32] = [0, 1.0, 1.5]
    var r = spatial_cooccur_run(XnDriver(xn_native_v1), CooccurRunRequest(
        Int(xy.unsafe_ptr()), Int(lab.unsafe_ptr()), Int(iv.unsafe_ptr()), 400, 2, 3, 2))
    var co = List[Float64](length=8, fill=0.0)  # (a K + b) 2 + k, cumulative
    for x in range(400):  # small-loop: the brute force
        for y in range(400):  # small-loop: the brute force
            if y == x:
                continue
            var dx = Float64(xy[2 * y]) - Float64(xy[2 * x])
            var dy = Float64(xy[2 * y + 1]) - Float64(xy[2 * x + 1])
            var d2 = dx * dx + dy * dy
            var at = (Int(lab[x]) * 2 + Int(lab[y])) * 2
            if d2 <= 1.0:
                co[at] += 1.0
            if d2 <= 2.25:
                co[at + 1] += 1.0
    for k in range(2):  # small-loop: the two thresholds
        var tot = co[k] + co[2 + k] + co[4 + k] + co[6 + k]
        for a in range(2):  # small-loop: labels
            for b in range(2):  # small-loop: labels
                var pa = (co[(a * 2) * 2 + k] + co[(a * 2 + 1) * 2 + k]) / tot
                var pb = (co[(b * 2) * 2 + k] + co[(b * 2 + 1) * 2 + k]) / tot
                var want = co[(a * 2 + b) * 2 + k] / tot / pa / pb
                require(near(r.occ[(a * 2 + b) * 2 + k], want, 1.0e-5), "grid co_occurrence (" + String(a) + ", "
                        + String(b) + ", " + String(k) + "): " + String(r.occ[(a * 2 + b) * 2 + k]) + ", expected "
                        + String(want))
    _ = iv^  # the request carried its address


# ------------------------------------------------------------------ lane spatial-4
def test_ripley_fg_grid() raises:
    # the 20 x 20 lattice, cluster 0 = x < 10, cluster 1 = x >= 10 (200 points each: the clusters' grids pay
    # for one neighbour); G over [0, 1.2), [1.2, 1.6), [1.6, 2.1), [2.1, 3.3]: a query of cluster 1 against
    # cluster 0 is x - 9 away (1, 2, 3 for x = 10, 11, 12; the rest beyond the support), and the mirror for
    # cluster 1, so G = 0, 1/3, 1/3, 2/3, 1 for both, from the grid as from the brute force
    var xy = lattice20()
    var codes = List[Int32]()
    for p in range(400):  # small-loop: the labels
        codes.append(Int32(0 if Int(xy[2 * p]) < 10 else 1))
    var sup: List[Float32] = [0, 1.2, 1.6, 2.1, 3.3]
    var g = ripley_run(xy, codes, 2, RP_MODE_G, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 0, 0)
    var want: List[Float64] = [0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    for c in range(2):  # small-loop: the clusters
        for k in range(5):  # small-loop: the radii
            require(near(g.obs[c * 5 + k], want[k], 1.0e-6), "grid G, cluster " + String(c) + ", radius "
                    + String(k) + ": " + String(g.obs[c * 5 + k]))
    # simulations of 200 points each (their grids pay): reproducible, in [0, 1], non-decreasing
    var s1 = ripley_run(xy, codes, 2, RP_MODE_G, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 3, 7, 200)
    var s2 = ripley_run(xy, codes, 2, RP_MODE_G, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 3, 7, 200)
    for w in range(len(s1.sims)):  # small-loop: three simulations of five radii
        require(s1.sims[w] == s2.sims[w], "grid G simulations: the same seed gives the same values")
        require(s1.sims[w] >= Float32(0) and s1.sims[w] <= Float32(1), "grid G simulations lie in [0, 1]")
        if w % 5 > 0:
            require(s1.sims[w] >= s1.sims[w - 1], "grid G simulations are non-decreasing")
    # F with 200 random points and a support past the window's diagonal: every nearest distance is counted
    var big: List[Float32] = [0, 5, 10, 30]
    var f = ripley_run(xy, codes, 2, RP_MODE_F, big, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 2, 2, 3, 200)
    for c in range(2):  # small-loop: the clusters
        require(f.obs[c * 4] == Float32(0) and f.obs[c * 4 + 3] == Float32(1), "grid F: from 0 to 1")
        for k in range(1, 4):  # small-loop: the radii
            require(f.obs[c * 4 + k] >= f.obs[c * 4 + k - 1], "grid F is non-decreasing")


def test_ripley_hull_blocks() raises:
    # a 50 x 50 lattice (2500 points, three hull blocks of sorted points) and two points beside it at
    # (-10, 25) and (59, 25): the hull is the hexagon of area 49^2 + 2 (49 10 / 2) = 2891; the lattice's
    # collinear sides keep only their corners
    var xy = List[Float32]()
    for y in range(50):  # small-loop: rows
        for x in range(50):  # small-loop: columns
            xy.append(Float32(x))
            xy.append(Float32(y))
    xy.append(Float32(-10))
    xy.append(Float32(25))
    xy.append(Float32(59))
    xy.append(Float32(25))
    var codes = List[Int32](length=2502, fill=Int32(0))
    var sup: List[Float32] = [0, 0.5, 1.0]
    var l = ripley_run(xy, codes, 1, RP_MODE_L, sup, RP_CORR_SQUIDPY, RP_WINDOW_HULL, 0, 0, 0, 0, 1, 0, 0)
    require(near(l.meta[M_AREA_W], 2891.0, 1.0e-6), "the hull from its blocks: area " + String(l.meta[M_AREA_W]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
