# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE PAIRWISE DISTANCE BODY (lane w530-t3, 2026-12-20; AGENTS.md "One body per operation", "What we compute and
is useful, we expose"; ~/mojolearn-evidence/briefs-20261220b/w522-expose-result.md task T3).

Every distance between two rows that the core computes BY ITS DEFINITION (one row against another, the features
walked ascending inside one thread or one host task) is written HERE ONCE, as `@always_inline` functions of typed
values, with no launch, no allocation and no Python, so it inlines into every caller: the public functions
`spatial.distance.cdist` / `pdist` and scikit-learn's `metrics.pairwise_distances` family (spatial/distance_fn_entry.mojo,
host column and device kernels), the k-nearest-neighbour kernels' per-cell arms
(neighbors/impl/distance/detail/distance_ops.mojo `metric_distance_kernel`, `extra_metric_cell`), KDE
(kde/impl/distance/distance_ops.mojo), OPTICS, MeanShift, Affinity Propagation and FlowSOM (x_cluster/), Isomap, MDS,
spectral and the decomposition kit (x_decomp/), the x_neighbors ops (k-NN graph items, KNNImputer's nan-euclidean,
the spatial statistics), the covariance family's Mahalanobis rows (covariance/units.mojo); the GP host reference
gaussian_process/host/gpr_oracle.mojo keeps its OWN statements of the step (an independent reference, audit w530-t3a).

WHAT IT REPLACED. Three bodies of the same metrics gave different bits (the audit of 2026-12-20): `x_cluster/bodies.mojo`
`pdist_cell` / `sq_dist_rows` (the product rounded before the add), `x_decomp/cells.mojo` `pdist_cell` (Minkowski as
exp(p log t), cosine by its own clip) and this directory's cuVS cells; plus `core/row_cells.mojo` `sqdist_diff_cell`,
the x_neighbors items' own chains and covariance's Mahalanobis row. They are deleted; every caller calls the functions
below. BITS CHANGE for OPTICS / MeanShift / Affinity Propagation / FlowSOM (euclidean: the fused multiply-add of the
by-difference chain, as everywhere else) and for Isomap / MDS (Minkowski and cosine), on every column together.

THE EXPANDED FORM IS ANOTHER OPERATION. ||x||^2 + ||y||^2 - 2 x.y over a GEMM-shaped inner product (k-means' assign,
the tiled k-NN, single linkage's pinned tile, cuVS' cosine over precomputed norms) is a different formula with a
different rounding, fast because it does the steps differently; those kernels keep their own math beside this body
(AGENTS.md "One body per operation", the exception), each with a comment naming this file.

THE NUMERIC CONTRACT (identical): every loaded operand `ftz`'d, every product `identical_mul` (pinned) or one
`identical_mul_add` (one rounding) as each function states, every quotient `identical_div`, every root
`identical_sqrt`, every power `identical_pow`, every fold over the features ascending from +0. The same statements
on the host column and every device, so the same words.

THE PUBLIC METRIC CODES (`PD_*`) are the request words of spatial/distance_fn_entry.mojo; SciPy's and scikit-learn's
spellings map onto them in the function schema (core/schema/functions/spatial.json, metrics_pairwise.json).

Undefined cases (a zero-norm row under cosine, a zero-variance row under correlation, 0/0 under Bray-Curtis):
`undef_nan` True gives NaN, as SciPy's cdist / pdist answer (and scikit-learn for the metrics it hands to SciPy);
False gives the defined value scikit-learn's own cosine_distances and the k-NN search use (cosine and correlation
1.0, Bray-Curtis 0.0), chosen once per call by the caller, never per element.
"""
from std.memory import bitcast

from checks.numerics import (
    ftz,
    ftz_nonneg,
    ftz_simd,
    identical_div,
    identical_log,
    identical_mul,
    identical_mul_add,
    identical_mul_add_simd,
    identical_pow,
    identical_sqrt,
)
from core.host_simd_identical import ftz_v
from core.haversine_cell import haversine

comptime DPtr = MutPointer[Float32, MutAnyOrigin]

# ---------------------------------------------------------------------------------------------- the public metric codes
comptime PD_EUCLIDEAN = 0
comptime PD_SQEUCLIDEAN = 1
comptime PD_CITYBLOCK = 2
comptime PD_CHEBYSHEV = 3
comptime PD_MINKOWSKI = 4
comptime PD_COSINE = 5
comptime PD_CORRELATION = 6
comptime PD_CANBERRA = 7
comptime PD_BRAYCURTIS = 8
comptime PD_JENSENSHANNON = 9
comptime PD_SEUCLIDEAN = 10
comptime PD_MAHALANOBIS = 11
comptime PD_HAMMING = 12
comptime PD_JACCARD = 13
comptime PD_DICE = 14
comptime PD_ROGERSTANIMOTO = 15
comptime PD_RUSSELLRAO = 16
comptime PD_SOKALSNEATH = 17
comptime PD_YULE = 18
comptime PD_HAVERSINE = 19
comptime PD_NAN_EUCLIDEAN = 20
comptime PD_METRIC_COUNT = 21
#: scikit-learn's metric='precomputed' (pairwise_distances): X is returned, checked; no cell runs
comptime PD_PRECOMPUTED = -1


@always_inline
def pd_metric_takes_weights(metric: Int) -> Bool:
    """The metrics SciPy's cdist / pdist take a weight vector `w` for (the others refuse it, as SciPy's call does)."""
    return (
        metric == PD_EUCLIDEAN
        or metric == PD_SQEUCLIDEAN
        or metric == PD_CITYBLOCK
        or metric == PD_CHEBYSHEV
        or metric == PD_MINKOWSKI
        or metric == PD_COSINE
        or metric == PD_CORRELATION
        or metric == PD_CANBERRA
        or metric == PD_BRAYCURTIS
        or metric == PD_HAMMING
        or metric == PD_JACCARD
        or metric == PD_DICE
        or metric == PD_ROGERSTANIMOTO
        or metric == PD_RUSSELLRAO
        or metric == PD_SOKALSNEATH
        or metric == PD_YULE
    )


@always_inline
def pd_metric_is_boolean(metric: Int) -> Bool:
    """SciPy's metrics typed `bool` (their input is read as `value != 0`)."""
    return (
        metric == PD_JACCARD
        or metric == PD_DICE
        or metric == PD_ROGERSTANIMOTO
        or metric == PD_RUSSELLRAO
        or metric == PD_SOKALSNEATH
        or metric == PD_YULE
    )


def pd_metric_name(metric: Int) -> String:
    """The name of a PD_* code, for a refusal's words (host only)."""
    if metric == PD_EUCLIDEAN:
        return "euclidean"
    if metric == PD_SQEUCLIDEAN:
        return "sqeuclidean"
    if metric == PD_CITYBLOCK:
        return "cityblock"
    if metric == PD_CHEBYSHEV:
        return "chebyshev"
    if metric == PD_MINKOWSKI:
        return "minkowski"
    if metric == PD_COSINE:
        return "cosine"
    if metric == PD_CORRELATION:
        return "correlation"
    if metric == PD_CANBERRA:
        return "canberra"
    if metric == PD_BRAYCURTIS:
        return "braycurtis"
    if metric == PD_JENSENSHANNON:
        return "jensenshannon"
    if metric == PD_SEUCLIDEAN:
        return "seuclidean"
    if metric == PD_MAHALANOBIS:
        return "mahalanobis"
    if metric == PD_HAMMING:
        return "hamming"
    if metric == PD_JACCARD:
        return "jaccard"
    if metric == PD_DICE:
        return "dice"
    if metric == PD_ROGERSTANIMOTO:
        return "rogerstanimoto"
    if metric == PD_RUSSELLRAO:
        return "russellrao"
    if metric == PD_SOKALSNEATH:
        return "sokalsneath"
    if metric == PD_YULE:
        return "yule"
    if metric == PD_HAVERSINE:
        return "haversine"
    if metric == PD_PRECOMPUTED:
        return "precomputed"
    return "nan_euclidean"


@always_inline
def pd_nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def pd_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


# ---------------------------------------------------------------------------------------------- the per-element steps
# The statements of cuVS' op cores (`l2_unexp.cuh`, `l1.cuh`, `l_inf.cuh`, `lp_unexp.cuh`), moved here from
# distance_ops.mojo on 2026-12-20 unchanged (that file re-exports them under their cuVS names). `x` and `y` arrive
# flushed.


@always_inline
def l2_sq_fold[NONNEG: Bool = False](acc: Float32, t: Float32) -> Float32:
    """`acc = ftz(fma(t, t, acc))`: the squared euclidean chain's fold of one difference `t = ftz(x - y)` the caller
    already formed (a kernel that also uses the difference, t-SNE's repulsion, calls this; every other caller calls
    `l2_unexp_core`, which forms it). NONNEG (a compile-time choice of the caller, audit w530-t3a): the result's flush
    spelled `ftz_nonneg` (one unsigned compare; the same word as `ftz` for a sum of squares from +0, which this is),
    the spelling the ANN kernels were measured with (lane ann-apple2); every other caller takes the default."""
    comptime if NONNEG:
        return ftz_nonneg(identical_mul_add(t, t, acc))
    else:
        return ftz(identical_mul_add(t, t, acc))


@always_inline
def l2_unexp_core[NONNEG: Bool = False](acc: Float32, x: Float32, y: Float32) -> Float32:
    """`t = ftz(x - y); acc = ftz(fma(t, t, acc))`: the squared euclidean chain's step (IDENTITY_PATHS row 9's one
    rounding), the difference then `l2_sq_fold`."""
    return l2_sq_fold[NONNEG](acc, ftz(x - y))


@always_inline
def l2_unexp_core_simd[w: Int](
    acc: SIMD[DType.float32, w], x: SIMD[DType.float32, w], y: SIMD[DType.float32, w]
) -> SIMD[DType.float32, w]:
    """`l2_unexp_core` lane by lane on ANY column (`ftz_simd`, checks/numerics.mojo: `ftz` per lane), for the
    device tiles that hold a vector of cells (KDE's tiled kernels, DBSCAN's eps rows): each lane computes exactly
    the scalar step's word (audit w530-t3a moved those kernels' inline copies here)."""
    var t = ftz_simd[w](x - y)
    return ftz_simd[w](identical_mul_add_simd[w](t, t, acc))


@always_inline
def l2_unexp_core_v[w: Int](
    acc: SIMD[DType.float32, w], x: SIMD[DType.float32, w], y: SIMD[DType.float32, w]
) -> SIMD[DType.float32, w]:
    """`l2_unexp_core` lane by lane, HOST ONLY (core/host_simd_identical.mojo's `ftz_v` is the host's vector spelling
    of `ftz`: the same word in every lane): the host columns' register tiles (x_decomp/host_simd.mojo `sqdist_task`,
    x_cluster/host/host_ops.mojo `_sq_dists8`) call this, so a lane computes
    exactly the scalar step's word. Never called from a kernel."""
    var t = ftz_v[w](x - y)
    return ftz_v[w](identical_mul_add_simd[w](t, t, acc))


@always_inline
def l1_core(acc: Float32, x: Float32, y: Float32) -> Float32:
    """`acc += abs(x - y)`, one IEEE add."""
    return ftz(acc + abs(ftz(x - y)))


@always_inline
def linf_core(acc: Float32, x: Float32, y: Float32) -> Float32:
    """`acc = max(acc, abs(x - y))` with a strict `>` (IDENTITY_PATHS row 39: operands non-negative, so a tie keeps
    the same bits)."""
    var diff = abs(ftz(x - y))
    if diff > acc:
        return diff
    return acc


@always_inline
def lp_unexp_core(acc: Float32, x: Float32, y: Float32, p: Float32) -> Float32:
    """`acc += pow(abs(x - y), p)` by the portable pow (`identical_pow(0, p)` is 0 for p > 0)."""
    var diff = abs(ftz(x - y))
    return ftz(acc + ftz(identical_pow(diff, p)))


@always_inline
def lp_unexp_epilog(acc: Float32, one_over_p: Float32) -> Float32:
    """`pow(acc, 1/p)`, with `one_over_p = ftz(identical_div(1, p))` formed once by the caller."""
    return ftz(identical_pow(acc, one_over_p))


@always_inline
def lp_one_over(p: Float32) -> Float32:
    return ftz(identical_div(Float32(1.0), p))


@always_inline
def inner_product_core(acc: Float32, x: Float32, y: Float32) -> Float32:
    """`acc += x * y`, ONE multiply-add (row 9): cuVS' cosine / expanded-L2 core and the inner-product metric."""
    return ftz(identical_mul_add(x, y, acc))


# ---------------------------------------------------------------------------------------------- the row bodies
# Every row body takes two rows as (pointer, offset of feature 0) and the feature count k; feature f of the first row
# is x[xo + f]. A weight vector (SciPy's `w`) is w[f], read only when WEIGHTED.


@always_inline
def sqeuclidean_rows(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int) -> Float32:
    """||x - y||^2 by difference, features ascending, one fused multiply-add per term."""
    var acc = Float32(0)
    for f in range(k):
        acc = l2_unexp_core(acc, ftz(x.unsafe_load(xo + f)), ftz(y.unsafe_load(yo + f)))
    return acc


@always_inline
def sqeuclidean_rows_w(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr) -> Float32:
    """SciPy's weighted squared euclidean, sum w_f (x_f - y_f)^2: `acc = fma(ftz(w t), t, acc)`, features ascending.
    A weight of exactly 1 gives the unweighted word (the pinned product by 1 is exact)."""
    var acc = Float32(0)
    for f in range(k):
        var t = ftz(ftz(x.unsafe_load(xo + f)) - ftz(y.unsafe_load(yo + f)))
        acc = ftz(identical_mul_add(ftz(identical_mul(ftz(w.unsafe_load(f)), t)), t, acc))
    return acc


@always_inline
def cityblock_rows[WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr) -> Float32:
    """sum |x_f - y_f| (weighted: sum w_f |x_f - y_f|), features ascending, IEEE adds."""
    var acc = Float32(0)
    for f in range(k):
        comptime if WEIGHTED:
            var t = abs(ftz(ftz(x.unsafe_load(xo + f)) - ftz(y.unsafe_load(yo + f))))
            acc = ftz(acc + ftz(identical_mul(ftz(w.unsafe_load(f)), t)))
        else:
            acc = l1_core(acc, ftz(x.unsafe_load(xo + f)), ftz(y.unsafe_load(yo + f)))
    return acc


@always_inline
def chebyshev_rows[WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr) -> Float32:
    """max |x_f - y_f| under a strict `>` (weighted, SciPy's: over the features whose weight is positive)."""
    var acc = Float32(0)
    for f in range(k):
        comptime if WEIGHTED:
            if not (w.unsafe_load(f) > Float32(0)):
                continue
        acc = linf_core(acc, ftz(x.unsafe_load(xo + f)), ftz(y.unsafe_load(yo + f)))
    return acc


@always_inline
def minkowski_sum[WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, p: Float32, w: DPtr) -> Float32:
    """sum |x_f - y_f|^p (weighted: sum w_f |x_f - y_f|^p, SciPy's (w^(1/p) |t|)^p), features ascending."""
    var acc = Float32(0)
    for f in range(k):
        comptime if WEIGHTED:
            var t = abs(ftz(ftz(x.unsafe_load(xo + f)) - ftz(y.unsafe_load(yo + f))))
            acc = ftz(acc + ftz(identical_mul(ftz(w.unsafe_load(f)), ftz(identical_pow(t, p)))))
        else:
            acc = lp_unexp_core(acc, ftz(x.unsafe_load(xo + f)), ftz(y.unsafe_load(yo + f)), p)
    return acc


@always_inline
def minkowski_rows[WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, p: Float32, w: DPtr) -> Float32:
    """(sum |x_f - y_f|^p)^(1/p); p > 0, finite and normal (the callers refuse the rest by name)."""
    return lp_unexp_epilog(minkowski_sum[WEIGHTED](x, xo, y, yo, k, p, w), lp_one_over(p))


@always_inline
def cosine_quotient(dot: Float32, nx: Float32, ny: Float32) -> Float32:
    """dot / (nx ny) from the inner product and the two (nonzero) root norms: their product rounded once, then one
    quotient. The one quotient of every cosine distance (`cosine_finish`) and of the cosine similarity
    (`cosine_similarity_roots`: scikit-learn's cosine_similarity, the pairwise kernel body kernel_methods/
    kernel_cells.mojo and the estimators' cosine kernel matrices; lane w530-t4, split by audit w530-t4a so neither
    caller tests a norm twice per cell)."""
    return ftz(identical_div(dot, ftz(identical_mul(nx, ny))))


@always_inline
def cosine_similarity_roots(dot: Float32, nx: Float32, ny: Float32) -> Float32:
    """The cosine similarity from the inner product and the two root norms (each `ftz(identical_sqrt(.))` of a squared
    norm): a zero norm gives 0 (scikit-learn's normalize leaves a zero row zero, so its similarity is 0), otherwise
    `cosine_quotient`. The estimators' epilogue over a GEMM calls this with the roots taken once per row."""
    if nx == Float32(0) or ny == Float32(0):
        return Float32(0)
    return cosine_quotient(dot, nx, ny)


@always_inline
def cosine_similarity_finish(dot: Float32, xx: Float32, yy: Float32) -> Float32:
    """The cosine similarity from the inner product and the two squared norms: the roots each rounded once, then
    `cosine_similarity_roots`."""
    return cosine_similarity_roots(dot, ftz(identical_sqrt(xx)), ftz(identical_sqrt(yy)))


@always_inline
def cosine_finish(dot: Float32, xx: Float32, yy: Float32, undef_nan: Bool) -> Float32:
    """1 - dot / (sqrt(xx) sqrt(yy)) (`cosine_quotient`), clipped to [0, 2] (SciPy's and scikit-learn's clip of the
    rounding); a zero norm gives NaN (`undef_nan`) or 1.0 (scikit-learn's normalize of a zero row: similarity 0).
    The statements this function had before the cosine similarity was split out of it: the roots, one zero test,
    the quotient (no test or root added per cell)."""
    var nx = ftz(identical_sqrt(xx))
    var ny = ftz(identical_sqrt(yy))
    if nx == Float32(0) or ny == Float32(0):
        if undef_nan:
            return pd_nan()
        return Float32(1.0)
    var r = ftz(Float32(1.0) - cosine_quotient(dot, nx, ny))
    if r < Float32(0):
        return Float32(0)
    if r > Float32(2):
        return Float32(2)
    return r


@always_inline
def cosine_rows[CENTERED: Bool, WEIGHTED: Bool](
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr, undef_nan: Bool
) -> Float32:
    """Cosine (CENTERED False) and correlation (CENTERED True: each row less its mean, an ascending sum divided by k;
    weighted, SciPy's: the weights normalized to sum 1, the means their weighted sums) distances: the three products
    folded features ascending by fused multiply-adds, then `cosine_finish`."""
    var sw = Float32(1)
    comptime if WEIGHTED:
        sw = Float32(0)
        for f in range(k):
            sw = ftz(sw + ftz(w.unsafe_load(f)))
    var mx = Float32(0)
    var my = Float32(0)
    comptime if CENTERED:
        comptime if WEIGHTED:
            for f in range(k):
                var wn = ftz(identical_div(ftz(w.unsafe_load(f)), sw))
                mx = ftz(identical_mul_add(ftz(x.unsafe_load(xo + f)), wn, mx))
                my = ftz(identical_mul_add(ftz(y.unsafe_load(yo + f)), wn, my))
        else:
            var sx = Float32(0)
            var sy = Float32(0)
            for f in range(k):
                sx = ftz(sx + ftz(x.unsafe_load(xo + f)))
                sy = ftz(sy + ftz(y.unsafe_load(yo + f)))
            var kf = Float32(k)
            mx = ftz(identical_div(sx, kf))
            my = ftz(identical_div(sy, kf))
    var s = cosine_dots[CENTERED, WEIGHTED](x, xo, y, yo, k, w, sw, mx, my)
    return cosine_finish(s[0], s[1], s[2], undef_nan)


@always_inline
def cosine_dots[CENTERED: Bool, WEIGHTED: Bool](
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr, sw: Float32, mx: Float32, my: Float32
) -> SIMD[DType.float32, 4]:
    """The three products of two rows folded features ascending by fused multiply-adds: (x.y, x.x, y.y, 0), each row
    less its mean (mx, my) when CENTERED, the weights w_f / sw when WEIGHTED. The one fold of the cosine and
    correlation distances (`cosine_rows`), the cosine similarity and the dense Tanimoto kernel (`dot_norms_rows`)."""
    var dot = Float32(0)
    var xx = Float32(0)
    var yy = Float32(0)
    for f in range(k):
        var dx = ftz(x.unsafe_load(xo + f))
        var dy = ftz(y.unsafe_load(yo + f))
        comptime if CENTERED:
            dx = ftz(dx - mx)
            dy = ftz(dy - my)
        comptime if WEIGHTED:
            var wn = ftz(identical_div(ftz(w.unsafe_load(f)), sw))
            var wdx = ftz(identical_mul(dx, wn))
            var wdy = ftz(identical_mul(dy, wn))
            dot = ftz(identical_mul_add(dx, wdy, dot))
            xx = ftz(identical_mul_add(dx, wdx, xx))
            yy = ftz(identical_mul_add(dy, wdy, yy))
        else:
            dot = ftz(identical_mul_add(dx, dy, dot))
            xx = ftz(identical_mul_add(dx, dx, xx))
            yy = ftz(identical_mul_add(dy, dy, yy))
    return SIMD[DType.float32, 4](dot, xx, yy, Float32(0))


@always_inline
def dot_norms_rows(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int) -> SIMD[DType.float32, 4]:
    """(x.y, x.x, y.y, 0) of two rows, unweighted and uncentred: `cosine_dots`' fold (`w` unread)."""
    return cosine_dots[False, False](x, xo, y, yo, k, x, Float32(1), Float32(0), Float32(0))


@always_inline
def cosine_similarity_rows(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int) -> Float32:
    """scikit-learn's cosine_similarity of two rows: `dot_norms_rows`, then `cosine_similarity_finish`."""
    var s = dot_norms_rows(x, xo, y, yo, k)
    return cosine_similarity_finish(s[0], s[1], s[2])


@always_inline
def canberra_rows[WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr) -> Float32:
    """sum |x - y| / (|x| + |y|) over the features whose denominator is not zero (SciPy's nansum; cuVS' canberra)."""
    var acc = Float32(0)
    for f in range(k):
        var xv = ftz(x.unsafe_load(xo + f))
        var yv = ftz(y.unsafe_load(yo + f))
        var add = ftz(abs(xv) + abs(yv))
        if add != Float32(0):
            var term = ftz(identical_div(abs(ftz(xv - yv)), add))
            comptime if WEIGHTED:
                term = ftz(identical_mul(ftz(w.unsafe_load(f)), term))
            acc = ftz(acc + term)
    return acc


@always_inline
def braycurtis_rows[WEIGHTED: Bool](
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr, undef_nan: Bool
) -> Float32:
    """sum |x - y| / sum |x + y| (SciPy); n / 0 gives +inf, 0 / 0 NaN (`undef_nan`) or 0.0."""
    var num = Float32(0)
    var den = Float32(0)
    for f in range(k):
        var xv = ftz(x.unsafe_load(xo + f))
        var yv = ftz(y.unsafe_load(yo + f))
        var a = abs(ftz(xv - yv))
        var b = abs(ftz(xv + yv))
        comptime if WEIGHTED:
            var wf = ftz(w.unsafe_load(f))
            a = ftz(identical_mul(wf, a))
            b = ftz(identical_mul(wf, b))
        num = ftz(num + a)
        den = ftz(den + b)
    if den == Float32(0):
        if num == Float32(0):
            if undef_nan:
                return pd_nan()
            return Float32(0)
        return pd_inf()
    return ftz(identical_div(num, den))


@always_inline
def jensenshannon_rows[ox: Origin, oy: Origin, //, NORMALIZE: Bool](
    x: Pointer[Float32, ox], xo: Int, y: Pointer[Float32, oy], yo: Int, k: Int
) -> Float32:
    """sqrt(0.5 sum -p (log m - log p) - q (log m - log q)), m = (p + q) / 2, a zero argument's log taken as 0, a
    negative total from rounding clamped at 0 before the root. NORMALIZE (SciPy's jensenshannon): p = x / sum x and
    q = y / sum y first (each sum ascending; a zero sum gives NaN, as 0 / 0); without it the rows are taken as given
    (cuVS' `jensen_shannon.cuh`, the k-NN search's metric)."""
    var sx = Float32(1)
    var sy = Float32(1)
    comptime if NORMALIZE:
        sx = Float32(0)
        sy = Float32(0)
        for f in range(k):
            sx = ftz(sx + ftz(x.unsafe_load(xo + f)))
            sy = ftz(sy + ftz(y.unsafe_load(yo + f)))
    var acc = Float32(0)
    for f in range(k):
        var xv = ftz(x.unsafe_load(xo + f))
        var yv = ftz(y.unsafe_load(yo + f))
        comptime if NORMALIZE:
            xv = ftz(identical_div(xv, sx))
            yv = ftz(identical_div(yv, sy))
        var m = ftz(identical_mul(Float32(0.5), ftz(xv + yv)))
        var lm = Float32(0.0)
        if m != Float32(0.0):
            lm = ftz(identical_log(m))
        var lx = Float32(0.0)
        if xv != Float32(0.0):
            lx = ftz(identical_log(xv))
        var ly = Float32(0.0)
        if yv != Float32(0.0):
            ly = ftz(identical_log(yv))
        var tx = ftz(identical_mul(-xv, ftz(lm - lx)))
        var ty = ftz(identical_mul(-yv, ftz(lm - ly)))
        acc = ftz(acc + ftz(tx + ty))
    var half = ftz(identical_mul(Float32(0.5), acc))
    comptime if NORMALIZE:
        # SciPy's answer for a row that sums to zero (0 / 0): NaN, kept (the cuVS form clamps every non-positive
        # total, NaN included, to 0, as the k-NN search always did)
        if half != half:
            return half
    if not (half > Float32(0.0)):
        return Float32(0.0)
    return ftz(identical_sqrt(half))


@always_inline
def mahalanobis_sq_rows(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, vi: DPtr, vo: Int) -> Float32:
    """(x - y)' VI (x - y), VI row-major k x k at vi[vo]: for each column a ascending, the inner product of the
    difference with column a of VI (b ascending), times the difference's a-th entry, summed a ascending; every
    product pinned and rounded before its add (the covariance family's statements, scikit-learn's
    `sum(dot(X - location_, precision) * (X - location_), 1)`)."""
    var s = Float32(0)
    for a in range(k):
        var inner = Float32(0)
        for b in range(k):
            var tb = ftz(ftz(x.unsafe_load(xo + b)) - ftz(y.unsafe_load(yo + b)))
            inner = ftz(inner + ftz(identical_mul(tb, ftz(vi.unsafe_load(vo + b * k + a)))))
        var ta = ftz(ftz(x.unsafe_load(xo + a)) - ftz(y.unsafe_load(yo + a)))
        s = ftz(s + ftz(identical_mul(inner, ta)))
    return s


@always_inline
def nan_sqeuclidean_rows(
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, mv: Float32, mv_is_nan: Bool, none_value: Float32
) -> Float32:
    """scikit-learn's `nan_euclidean_distances(squared=True)`: the squared differences over the coordinates present in
    BOTH rows (a coordinate is missing when it is NaN, or equal to `mv` when `mv_is_nan` is False), divided by the
    present count and multiplied by k (their order: `/= present`, `*= n_features`); `none_value` when no coordinate is
    present in both (the public function's NaN; KNNImputer's -1, "no distance")."""
    var acc = Float32(0)
    var present = 0
    for f in range(k):
        var a = x.unsafe_load(xo + f)
        var b = y.unsafe_load(yo + f)
        if mv_is_nan:
            if a != a or b != b:
                continue
        elif a == mv or b == mv:
            continue
        present += 1
        acc = l2_unexp_core(acc, ftz(a), ftz(b))
    if present == 0:
        return none_value
    var r = ftz(identical_div(acc, Float32(present)))
    return ftz(identical_mul(r, Float32(k)))


@always_inline
def hamming_rows[WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr) -> Float32:
    """The share of features where the rows differ (`x_f != y_f`, the values compared as given; SciPy's hamming):
    count / k, or weighted sum w_f [x_f != y_f] / sum w_f (each sum ascending)."""
    var num = Float32(0)
    var den = Float32(0)
    for f in range(k):
        var ne = x.unsafe_load(xo + f) != y.unsafe_load(yo + f)
        comptime if WEIGHTED:
            var wf = ftz(w.unsafe_load(f))
            den = ftz(den + wf)
            if ne:
                num = ftz(num + wf)
        else:
            if ne:
                num = num + Float32(1)
    comptime if not WEIGHTED:
        den = Float32(k)
    return ftz(identical_div(num, den))


@always_inline
def jaccard_rows[WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr) -> Float32:
    """SciPy's jaccard: the (weighted) count of features where exactly one row is nonzero over the count where either
    is; 0 when neither row has a nonzero feature."""
    var num = Float32(0)
    var den = Float32(0)
    for f in range(k):
        var a = x.unsafe_load(xo + f) != Float32(0)
        var b = y.unsafe_load(yo + f) != Float32(0)
        var wf = Float32(1)
        comptime if WEIGHTED:
            wf = ftz(w.unsafe_load(f))
        if a != b:
            num = ftz(num + wf)
        if a or b:
            den = ftz(den + wf)
    if den == Float32(0):
        return Float32(0)
    return ftz(identical_div(num, den))


@always_inline
def bool_counts[WEIGHTED: Bool](
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr,
    mut ntt: Float32, mut ntf: Float32, mut nft: Float32, mut nff: Float32,
):
    """The four (weighted) counts of SciPy's boolean metrics over `value != 0`: both true, true-false, false-true,
    both false; each an ascending sum (whole counts are exact below 2^24 features)."""
    ntt = Float32(0)
    ntf = Float32(0)
    nft = Float32(0)
    nff = Float32(0)
    for f in range(k):
        var a = x.unsafe_load(xo + f) != Float32(0)
        var b = y.unsafe_load(yo + f) != Float32(0)
        var wf = Float32(1)
        comptime if WEIGHTED:
            wf = ftz(w.unsafe_load(f))
        if a:
            if b:
                ntt = ftz(ntt + wf)
            else:
                ntf = ftz(ntf + wf)
        elif b:
            nft = ftz(nft + wf)
        else:
            nff = ftz(nff + wf)


@always_inline
def boolean_rows[METRIC: Int, WEIGHTED: Bool](x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr) -> Float32:
    """SciPy's dice, rogerstanimoto, russellrao, sokalsneath and yule from `bool_counts` (R = ntf + nft):
      dice            R / (2 ntt + R)                  (0 / 0 is NaN)
      rogerstanimoto  2 R / (ntt + nff + 2 R)
      russellrao      (n - ntt) / n, n = k or sum w
      sokalsneath     2 R / (ntt + 2 R)                (0 / 0 is NaN)
      yule            2 ntf nft / (ntt nff + ntf nft), 0 when ntf nft is 0"""
    var ntt = Float32(0)
    var ntf = Float32(0)
    var nft = Float32(0)
    var nff = Float32(0)
    bool_counts[WEIGHTED](x, xo, y, yo, k, w, ntt, ntf, nft, nff)
    var r = ftz(ntf + nft)
    comptime if METRIC == PD_DICE:
        return ftz(identical_div(r, ftz(ftz(identical_mul(Float32(2.0), ntt)) + r)))
    elif METRIC == PD_ROGERSTANIMOTO:
        var r2 = ftz(identical_mul(Float32(2.0), r))
        return ftz(identical_div(r2, ftz(ftz(ntt + nff) + r2)))
    elif METRIC == PD_RUSSELLRAO:
        var n = ftz(ftz(ftz(ntt + ntf) + nft) + nff)
        return ftz(identical_div(ftz(n - ntt), n))
    elif METRIC == PD_SOKALSNEATH:
        var r2 = ftz(identical_mul(Float32(2.0), r))
        return ftz(identical_div(r2, ftz(ntt + r2)))
    else:
        # PD_YULE
        var half = ftz(identical_mul(ntf, nft))
        if half == Float32(0):
            return Float32(0)
        return ftz(identical_div(ftz(identical_mul(Float32(2.0), half)), ftz(ftz(identical_mul(ntt, nff)) + half)))


@always_inline
def haversine_rows(x: DPtr, xo: Int, y: DPtr, yo: Int) -> Float32:
    """scikit-learn's haversine on (latitude, longitude) in radians, exactly two features: 2 asin(sqrt(h)), h =
    sin^2(dlat / 2) + cos lat1 cos lat2 sin^2(dlon / 2), from 1 - h past a quarter of the circle (core/haversine_cell.mojo
    `haversine` at radius 1: one body with the geodesy functions)."""
    return haversine(
        ftz(x.unsafe_load(xo)), ftz(x.unsafe_load(xo + 1)), ftz(y.unsafe_load(yo)), ftz(y.unsafe_load(yo + 1)),
        Float32(1.0),
    )


# ---------------------------------------------------------------------------------------------- the public dispatcher
@always_inline
def pair_distance[METRIC: Int, WEIGHTED: Bool](
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr, vi: DPtr,
    p: Float32, scale: Float32, mv: Float32, mv_is_nan: Bool, undef_nan: Bool,
) -> Float32:
    """The distance of the public functions for METRIC (a compile-time code: one kernel per metric, never a run-time
    choice among formulas inside a kernel, AGENTS.md part 6). `w` is SciPy's weight vector (WEIGHTED; for
    PD_SEUCLIDEAN the reciprocal variances 1 / V, always read), `vi` the k x k inverse covariance of PD_MAHALANOBIS
    and `scale` the factor its quadratic form is multiplied by before the root (1, or (n - 1) / n when VI is the
    precision of the maximum-likelihood covariance: SciPy's VI is the inverse of the n - 1 covariance), `p`
    Minkowski's p, `mv` / `mv_is_nan` nan_euclidean's missing value. Squared (PD_SQEUCLIDEAN) and root forms differ by
    the one root only."""
    comptime if METRIC == PD_EUCLIDEAN:
        comptime if WEIGHTED:
            return ftz(identical_sqrt(sqeuclidean_rows_w(x, xo, y, yo, k, w)))
        else:
            return ftz(identical_sqrt(sqeuclidean_rows(x, xo, y, yo, k)))
    elif METRIC == PD_SQEUCLIDEAN:
        comptime if WEIGHTED:
            return sqeuclidean_rows_w(x, xo, y, yo, k, w)
        else:
            return sqeuclidean_rows(x, xo, y, yo, k)
    elif METRIC == PD_SEUCLIDEAN:
        return ftz(identical_sqrt(sqeuclidean_rows_w(x, xo, y, yo, k, w)))
    elif METRIC == PD_CITYBLOCK:
        return cityblock_rows[WEIGHTED](x, xo, y, yo, k, w)
    elif METRIC == PD_CHEBYSHEV:
        return chebyshev_rows[WEIGHTED](x, xo, y, yo, k, w)
    elif METRIC == PD_MINKOWSKI:
        return minkowski_rows[WEIGHTED](x, xo, y, yo, k, p, w)
    elif METRIC == PD_COSINE:
        return cosine_rows[False, WEIGHTED](x, xo, y, yo, k, w, undef_nan)
    elif METRIC == PD_CORRELATION:
        return cosine_rows[True, WEIGHTED](x, xo, y, yo, k, w, undef_nan)
    elif METRIC == PD_CANBERRA:
        return canberra_rows[WEIGHTED](x, xo, y, yo, k, w)
    elif METRIC == PD_BRAYCURTIS:
        return braycurtis_rows[WEIGHTED](x, xo, y, yo, k, w, undef_nan)
    elif METRIC == PD_JENSENSHANNON:
        return jensenshannon_rows[True](x, xo, y, yo, k)
    elif METRIC == PD_MAHALANOBIS:
        var m = mahalanobis_sq_rows(x, xo, y, yo, k, vi, 0)
        if scale != Float32(1.0):
            m = ftz(identical_mul(m, scale))
        return ftz(identical_sqrt(m))
    elif METRIC == PD_HAMMING:
        return hamming_rows[WEIGHTED](x, xo, y, yo, k, w)
    elif METRIC == PD_JACCARD:
        return jaccard_rows[WEIGHTED](x, xo, y, yo, k, w)
    elif METRIC == PD_HAVERSINE:
        return haversine_rows(x, xo, y, yo)
    elif METRIC == PD_NAN_EUCLIDEAN:
        # the squared form; the caller takes the root (scikit-learn's squared=False) once per cell
        return nan_sqeuclidean_rows(x, xo, y, yo, k, mv, mv_is_nan, pd_nan())
    else:
        # PD_DICE, PD_ROGERSTANIMOTO, PD_RUSSELLRAO, PD_SOKALSNEATH, PD_YULE
        return boolean_rows[METRIC, WEIGHTED](x, xo, y, yo, k, w)


# ---------------------------------------------------------------------------------------------- the paired cosine
@always_inline
def paired_cosine_rows(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int) -> Float32:
    """scikit-learn's paired_cosine_distances of two rows, by its definition 0.5 ||x / ||x|| - y / ||y|| ||^2 (lane
    w530-t4): the squared norms by `dot_norms_rows`, each root rounded once, every feature divided by its row's norm
    (a zero row left as it is, scikit-learn's normalize), the differences folded by `l2_unexp_core` features
    ascending, then the pinned product by 0.5 (exact: a power of two). Two zero rows give 0, one zero row 0.5 ||u||^2
    of the other's unit row, as scikit-learn answers (not cosine_distances' 1)."""
    var s = dot_norms_rows(x, xo, y, yo, k)
    var nx = ftz(identical_sqrt(s[1]))
    var ny = ftz(identical_sqrt(s[2]))
    var acc = Float32(0)
    for f in range(k):
        var a = ftz(x.unsafe_load(xo + f))
        var b = ftz(y.unsafe_load(yo + f))
        if nx != Float32(0):
            a = ftz(identical_div(a, nx))
        if ny != Float32(0):
            b = ftz(identical_div(b, ny))
        acc = l2_unexp_core(acc, a, b)
    return ftz(identical_mul(Float32(0.5), acc))
