# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The spatial statistics' RUN (lane spatial-2, 2026-11-29): typed requests in, native results out.

The boundary (bindings/neighbors_spatial_native_door.mojo) admits the public arguments into these requests,
releases the GIL once for the run and publishes the result. Nothing here imports Python. Every input address is
admitted storage the boundary keeps alive through the call; the outputs are native scratch of this module. Each
statistic is one x_neighbors operation (x_neighbors/spatial_stats.mojo).
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.xn_request_run import xn_request_run, xn_scratch_f32, xn_scratch_i32
from neighbors.neighbors_graph_run import XnOpRequest, xn_i32_word
from x_neighbors.spatial_stats_words import SA_R_COLS, SA_INFO_WORDS
from x_neighbors.spatial_stats_words import (
    M_WORDS, RP_INFO_WORDS, RP_REFUSE_AREA, RP_REFUSE_NEIGH, RP_REFUSE_ISO, RP_REFUSE_SUPPORT,
)
from x_neighbors.spatial_stats_words import NH_INFO_WORDS


def _land_f32(lands: List[Int], k: Int, mut own: List[Float32], count: Int) -> Int:
    """Where output k goes: the caller's hand-off slot `lands[k]` (a negative word: core/fold_x_word.mojo; an answer that
    stays on the device), else `own`, made here."""
    if k < len(lands) and lands[k] != 0:
        return lands[k]
    own = xn_scratch_f32(count)
    return Int(own.unsafe_ptr())


def _land_i32(lands: List[Int], k: Int, mut own: List[Int32], count: Int) -> Int:
    """`_land_f32` of int32 words."""
    if k < len(lands) and lands[k] != 0:
        return lands[k]
    own = xn_scratch_i32(count)
    return Int(own.unsafe_ptr())


# ------------------------------------------------------------------ spatial_autocorr
@fieldwise_init
struct AutocorrRunRequest(Copyable, Movable):
    """`spatial_autocorr`: the graph's admitted CSR (indptr n + 1, indices nnz int32, data nnz float32 or 0 for
    unit weights), the admitted values (n x mf float32 C-order rows), the m feature columns (int32), and the
    words of x_neighbors/spatial_autocorr.mojo `AutocorrRequest`."""
    var indptr: Int
    var indices: Int
    var data: Int
    var x: Int
    var cols: Int
    var n: Int
    var nnz: Int
    var mf: Int
    var m: Int
    var mode: Int
    var transform: Bool
    var n_perms: Int
    var seed: Int
    var two_tailed: Bool
    var alternative: Int
    var corr: Int


struct AutocorrOutcome(Movable):
    """The SA_R_COLS x m result values (column-major, rows in the published order) and the order (the feature
    position of each published row)."""
    var values: List[Float32]
    var order: List[Int32]

    def __init__(out self):
        self.values = List[Float32]()
        self.order = List[Int32]()


def spatial_autocorr_run(driver: XnDriver, request: AutocorrRunRequest) raises -> AutocorrOutcome:
    return spatial_autocorr_run(driver, request, List[Int]())


def spatial_autocorr_run(driver: XnDriver, request: AutocorrRunRequest, lands: List[Int]) raises -> AutocorrOutcome:
    """The `spatial_autocorr` operation; a row of the graph that the image refused comes back as a ValueError
    naming it. `lands`: the slots of the values and the order that stay on the device, and are then none of the outcome's."""
    var out = AutocorrOutcome()
    var values_at = _land_f32(lands, 0, out.values, SA_R_COLS * request.m)
    var order_at = _land_i32(lands, 1, out.order, request.m)
    var info = xn_scratch_i32(SA_INFO_WORDS)
    # without weights or feature columns their address words are any valid address (never read)
    var data = request.data if request.data != 0 else request.indptr
    var cols = request.cols if request.cols != 0 else request.indptr
    _ = xn_request_run(driver, XnOpRequest("spatial_autocorr",
        [request.indptr, request.indices, data, request.x, cols, values_at, order_at, Int(info.unsafe_ptr())],
        [request.n, request.nnz, request.mf, request.m, request.mode, 1 if request.transform else 0,
         request.n_perms, request.seed, 1 if request.two_tailed else 0, request.alternative, request.corr,
         1 if request.data != 0 else 0, 1 if request.cols != 0 else 0],
        List[Float64]()))
    var at = Int(info.unsafe_ptr())
    var bad_col = xn_i32_word(at, 2)
    if bad_col < request.m:
        # (2026-12-16) the item is named by its ordinal, never as genes[k]: genes is given 1-based in R, Julia and
        # MATLAB and 0-based elsewhere, and "genes[1]" read in R names a different item than in Python
        raise Error("ValueError: spatial_autocorr: item number " + String(bad_col + 1) + " of genes (counting items "
                    + "from 1) is not a column of X (X has " + String(request.mf) + " columns)")
    var bad_span = xn_i32_word(at, 1)
    if bad_span < request.n:
        raise Error("ValueError: spatial_autocorr: the connectivities' indptr is not a valid CSR row span at row "
                    + String(bad_span))
    var bad_row = xn_i32_word(at, 0)
    if bad_row < request.n:
        raise Error("ValueError: spatial_autocorr: row " + String(bad_row) + " of the connectivities has column "
                    "indices out of range, unsorted or repeated; pass a canonical CSR graph (scipy: "
                    "`g.sum_duplicates()`, which also sorts the indices)")
    _ = info^
    return out^


# ------------------------------------------------------------------ ripley
@fieldwise_init
struct RipleyRunRequest(Copyable, Movable):
    """`ripley`: the admitted points (n x 2 float32), their cluster codes (n int32 in [0, K)), the given support
    (S float32, or 0 for n_steps radii from 0 to max_dist), and the words of x_neighbors/spatial_ripley.mojo
    `RipleyRequest` (`metric` the distance body's code, 0 the euclidean one); `max_dist` < 0 is Squidpy's default,
    `area` <= 0 the window's."""
    var coords: Int
    var codes: Int
    var support: Int
    var n: Int
    var k: Int
    var mode: Int
    var n_neigh: Int
    var n_sims: Int
    var n_obs: Int
    var steps: Int
    var seed: Int
    var corr: Int
    var window: Int
    var metric: Int
    var max_dist: Float64
    var area: Float64
    var wx0: Float64
    var wx1: Float64
    var wy0: Float64
    var wy1: Float64


struct RipleyOutcome(Movable):
    """The observed statistic (K x S), the simulations' (n_sims x S), the p-values (K x S), the support (S) and
    the meta words (x_neighbors/spatial_ripley.mojo M_*: the window's and the intensity's areas, max_dist)."""
    var obs: List[Float32]
    var sims: List[Float32]
    var pvalues: List[Float32]
    var support: List[Float32]
    var meta: List[Float32]

    def __init__(out self):
        self.obs = List[Float32]()
        self.sims = List[Float32]()
        self.pvalues = List[Float32]()
        self.support = List[Float32]()
        self.meta = List[Float32]()


def spatial_ripley_run(driver: XnDriver, request: RipleyRunRequest) raises -> RipleyOutcome:
    return spatial_ripley_run(driver, request, List[Int]())


def spatial_ripley_run(driver: XnDriver, request: RipleyRunRequest, lands: List[Int]) raises -> RipleyOutcome:
    """The `spatial_ripley` operation; the image's refusals come back as ValueErrors. `lands`: the slots of the observed
    and the simulated statistic, the p-values and the support that stay on the device."""
    var out = RipleyOutcome()
    var s = request.steps
    var obs_at = _land_f32(lands, 0, out.obs, request.k * s)
    var sims_at = _land_f32(lands, 1, out.sims, request.n_sims * s)
    var pvalues_at = _land_f32(lands, 2, out.pvalues, request.k * s)
    var support_at = _land_f32(lands, 3, out.support, s)
    out.meta = xn_scratch_f32(M_WORDS)
    var info = xn_scratch_i32(RP_INFO_WORDS)
    var sup = request.support if request.support != 0 else request.coords
    _ = xn_request_run(driver, XnOpRequest("spatial_ripley",
        [request.coords, request.codes, sup, obs_at, sims_at, pvalues_at, support_at, Int(out.meta.unsafe_ptr()),
         Int(info.unsafe_ptr())],
        [request.n, request.k, request.mode, request.n_neigh, request.n_sims, request.n_obs, s,
         1 if request.support != 0 else 0, request.seed, request.corr, request.window, request.metric],
        [request.max_dist, request.area, request.wx0, request.wx1, request.wy0, request.wy1]))
    var at = Int(info.unsafe_ptr())
    var code = xn_i32_word(at, 0)
    var value = xn_i32_word(at, 1)
    if code == RP_REFUSE_AREA:
        raise Error("ValueError: ripley: the window has no area (the points lie on one line, or the given "
                    "window is empty)")
    if code == RP_REFUSE_NEIGH:
        raise Error("ValueError: ripley: cluster " + String(value) + " holds fewer points than n_neigh")
    if code == RP_REFUSE_ISO:
        raise Error("ValueError: ripley: edge_correction='isotropic' needs every radius within half the "
                    "window's shorter side; lower max_dist or the support")
    if code == RP_REFUSE_SUPPORT:
        raise Error("ValueError: ripley: support[" + String(value) + "] is negative, not finite or below the "
                    "value before it; the support must be non-negative and non-decreasing")
    _ = info^
    return out^


# ------------------------------------------------------------------ nhood_enrichment
@fieldwise_init
struct NhoodRunRequest(Copyable, Movable):
    """`nhood_enrichment`: the graph's admitted CSR (indptr n + 1, indices nnz int32), the cluster codes and the
    library codes (n int32 each; libraries 0 for none) and the words of spatial_nhood.mojo `NhoodRequest`."""
    var indptr: Int
    var indices: Int
    var labels: Int
    var libraries: Int
    var n: Int
    var nnz: Int
    var k: Int
    var n_perms: Int
    var seed: Int


struct NhoodOutcome(Movable):
    """The z-scores (K x K float32), the counts (K x K int32) and, of a conditional run, the ratios (K x K float32)."""
    var zscore: List[Float32]
    var count: List[Int32]
    var ratio: List[Float32]

    def __init__(out self):
        self.zscore = List[Float32]()
        self.count = List[Int32]()
        self.ratio = List[Float32]()


def spatial_nhood_run(driver: XnDriver, request: NhoodRunRequest) raises -> NhoodOutcome:
    return spatial_nhood_run(driver, request, List[Int]())


def spatial_nhood_run(driver: XnDriver, request: NhoodRunRequest, lands: List[Int], conditional: Bool = False, least: Int = 0,
                      zero_nan: Bool = False) raises -> NhoodOutcome:
    """The `spatial_nhood` operation; a malformed graph row comes back as a ValueError naming it. `lands`: the slots of the
    scores, the counts and the ratios that stay on the device. Lane w1379: conditional, the scores are of each count over the cells of
    its first cluster that have a neighbour of the second, and `ratio` is the part of the cluster's cells they are; `least`, the cells
    below which a cluster leaves (its pairs' count 0, the others NaN); `zero_nan`, read by a run with one of the two: another
    pair's NaN score is 0."""
    var out = NhoodOutcome()
    var kk = request.k * request.k
    var zscore_at = _land_f32(lands, 0, out.zscore, kk)
    var count_at = _land_i32(lands, 1, out.count, kk)
    var ratio_at = _land_f32(lands, 2, out.ratio, kk) if conditional else request.labels  # (never read)
    var info = xn_scratch_i32(NH_INFO_WORDS)
    var libs = request.libraries if request.libraries != 0 else request.labels
    _ = xn_request_run(driver, XnOpRequest("spatial_nhood",
        [request.indptr, request.indices, request.labels, libs, zscore_at, count_at, Int(info.unsafe_ptr()), ratio_at],
        [request.n, request.nnz, request.k, request.n_perms, request.seed,
         (1 if request.libraries != 0 else 0) + (2 if conditional else 0) + (4 if zero_nan else 0), least],
        List[Float64]()))
    var at = Int(info.unsafe_ptr())
    if xn_i32_word(at, 0) < request.n:
        raise Error("ValueError: nhood_enrichment: the connectivities' indptr is not a valid CSR row span at row "
                    + String(xn_i32_word(at, 0)))
    if xn_i32_word(at, 1) < request.n:
        raise Error("ValueError: nhood_enrichment: row " + String(xn_i32_word(at, 1)) + " of the connectivities "
                    "has a column index outside [0, n_cells)")
    _ = info^
    return out^


# ------------------------------------------------------------------ co_occurrence
@fieldwise_init
struct CooccurRunRequest(Copyable, Movable):
    """`co_occurrence`: the admitted points (n x dim float32), the cluster codes (n int32), the given interval
    (L float32, or 0 for L thresholds from Squidpy's `_find_min_max`) and K."""
    var coords: Int
    var labels: Int
    var interval: Int
    var n: Int
    var k: Int
    var steps: Int
    var dim: Int


struct CooccurOutcome(Movable):
    """The scores (K x K x (L - 1) float32) and the interval (L float32)."""
    var occ: List[Float32]
    var interval: List[Float32]

    def __init__(out self):
        self.occ = List[Float32]()
        self.interval = List[Float32]()


def spatial_cooccur_run(driver: XnDriver, request: CooccurRunRequest) raises -> CooccurOutcome:
    return spatial_cooccur_run(driver, request, List[Int]())


def spatial_cooccur_run(driver: XnDriver, request: CooccurRunRequest, lands: List[Int]) raises -> CooccurOutcome:
    """The `spatial_cooccur` operation. `lands`: the slots of the scores and the interval that stay on the device."""
    var out = CooccurOutcome()
    var occ_at = _land_f32(lands, 0, out.occ, request.k * request.k * (request.steps - 1))
    var interval_at = _land_f32(lands, 1, out.interval, request.steps)
    var given = request.interval if request.interval != 0 else request.coords
    _ = xn_request_run(driver, XnOpRequest("spatial_cooccur",
        [request.coords, request.labels, given, occ_at, interval_at],
        [request.n, request.k, request.steps, 1 if request.interval != 0 else 0, request.dim],
        List[Float64]()))
    return out^
