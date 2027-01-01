# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GEOSTAT FAMILY'S ONE SOURCE (lane nf-kriging, 2026-12-01).

Every operation of the family is an ITEM here: the work of one output element (one row of pairs, one bin, one
covariance cell, one target), written once (AGENTS.md "One body per operation"). geostat/device.mojo calls each item
from a GPU kernel, one thread per item; geostat/run.mojo calls the same item from a host loop split across the cores.
Same statements, same order, so the CPU column and every GPU column compute the same words.

THE ARITHMETIC. float32 words throughout (no Float64 anywhere, so the Metal column compiles it). Every add and
subtract is `ftz(ftz(a) op ftz(b))`; every product is `identical_mul` (never fused into a neighbour); every
product feeding a sum is `identical_mul_add` (the pinned fused spelling); every division `identical_div`; every
square root `identical_sqrt`; every exponential `identical_exp` (checks/numerics.mojo, the portable spellings the
other families call). Nothing imports a GPU module, so the CPU-only host binding compiles this file.

THE PINNED ORDERS AND DECISIONS (the family's rows for the paper's hazards table):
  * TREE FOLD. Every sum over data points (`tree_dot`, `tree_sum`) is a fixed 32-ary tree: leaves of 32 terms in
    ascending index order, then the leaf totals in groups of 32 ascending, then those in groups of 32, then the
    top level ascending. The shape is a function of the term count only, never of a launch, a thread count or a
    device.
  * VARIOGRAM PAIRS. Row i owns the pairs (i, j), j > i. Within a row the pairs run j ascending in leaves of
    VG_LEAF; each leaf's per-bin totals start from +0 and are added to the row's per-bin totals in leaf order. The
    row totals of every bin are then folded over i by the tree fold. Counts are integers (exact in any order).
  * BIN EDGE RULE. A pair of distance h belongs to bin b when edges[b] <= h < edges[b + 1] (half open); a pair
    with h < edges[0] or h >= edges[n_bins] is in no bin. The bin is found by bisection on exact float compares,
    so every column puts every pair in the same bin.
  * DIRECTION RULE. A pair belongs to direction u (a unit vector) when |dx . u| >= cos(angles_tol) * h and, when a
    bandwidth is given, h^2 - (dx . u)^2 <= bandwidth^2. A pair may belong to several directions. dx = x_j - x_i;
    the dot runs over the coordinates ascending.
  * NEIGHBOURS. A local neighbourhood is the k nearest data points by squared distance, ties to the lowest data
    index (x_neighbors/items.mojo `knn_sq_item`, the neighbours family's one body: strict `<` insertion over the
    data points in ascending order).
  * POSITIVE-DEFINITENESS. A local system whose Cholesky meets a pivot that is not > 0 stops there and reports the
    failing order in its status word (no ridge is added silently).
  * A MODEL THAT IS NOT POSITIVE DEFINITE (lane w699e, 2026-12-22). 'hole-effect' is a covariance along a line only:
    in the plane its data matrix can have a negative eigenvalue, and no Cholesky factor. Its kriging system is
    PyKrige's, the bordered matrix [[C, F], [F^T, 0]] solved with row pivoting: a global system by its inverse (the
    linalg family's LU solve of the identity, once per fitted state, as PyKrige inverts it), a local one by
    core/lu_inverse.mojo per target. The choice is made once per request (`models_of`).
  * VARIANCE CLAMP. A kriging variance below +0 (rounding) is returned as +0 (positive-definite models only).
  * MODELS WITHOUT A COVARIANCE (lane w699d, 2026-12-22). PyKrige's 'linear' and 'power' semivariances g(h) = slope h
    and scale h^exponent grow without bound, so no C(h) = sill - g(h) exists. With an origin o and a constant c > 0,
        k(x, y) = ((g(|x - o|) + g(|y - o|)) - g(|x - y|)) + c
    is positive definite for exponents in (0, 2), and where the weights sum to 1 (the constant drift of ordinary and
    universal kriging) the terms in o and c cancel in the estimate and in the variance: both are PyKrige's. The
    Cholesky route therefore serves these models unchanged; only the matrix cells and the target's own k(x0, x0)
    (the constant sill of the other models) differ. o is data row 0 for a global system and the nearest neighbour for
    a local one; c is the semivariance at the scale of the data (`geostat/door_run.mojo` `geo_intrinsic_code`, its
    float32 bits in the model's `nu` word) for a global system and the largest neighbour-to-origin semivariance for a
    local one, so it neither swamps the differences nor loses the drift.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_cos, identical_log, identical_sin
from core.haversine_cell import haversine
from core.lu_inverse import lu_solve
from core.matern_nu import matern_nu_at, matern_nu_words_f32
from core.nan_canon import NAN_CANON_BITS, nan_canon_value_f32
from x_neighbors.items import knn_sq_item

comptime FP = MutPointer[Float32, MutAnyOrigin]
comptime IP = MutPointer[Int32, MutAnyOrigin]
comptime LP = MutPointer[Int64, MutAnyOrigin]

#: the variogram models (bindings/mojolearn/geostat.py spells the same names)
comptime MODEL_NUGGET = 0
comptime MODEL_SPHERICAL = 1
comptime MODEL_EXPONENTIAL = 2
comptime MODEL_GAUSSIAN = 3
comptime MODEL_MATERN = 4
comptime MODEL_HOLE_EFFECT = 5
#: from MODEL_LINEAR on: the models without a covariance (module docstring). Their psill word is the slope or the
#: scale, the range word the exponent (not read by 'linear'), the nu word the bits of the constant c
comptime MODEL_LINEAR = 6
comptime MODEL_POWER = 7

#: THE THREE SORTS OF MODEL, a compile-time parameter of the items a pair, a lag or a target reaches (lane w699e: no
#: branch per pair for a sort; each request asks `models_of` once and runs that sort's kernels and loops): the
#: covariances, 'hole-effect' (not positive definite in the plane) and the models without a covariance
comptime MODELS_COVARIANCE = 0
comptime MODELS_PERIODIC = 1
comptime MODELS_UNBOUNDED = 2
#: the Matern covariance at a nu without a closed form (lane w1099): its Bessel function is in no other sort's kernels
comptime MODELS_MATERN = 3
#: the general route's covariances (`any_cov`, whose model is read per cell): MODELS_COVARIANCE's, and a Matern whose nu
#: word is no closed form's
comptime MODELS_ASKED = 4


@always_inline
def models_of(kind: Int, nu: Int = 0) -> Int:
    """The sort of model `kind` with nu word `nu`. Asked once per request, never per cell, lag or target."""
    if kind >= MODEL_LINEAR:
        return MODELS_UNBOUNDED
    if kind == MODEL_MATERN and nu > NU_FIVE_HALVES:
        return MODELS_MATERN
    return MODELS_PERIODIC if kind == MODEL_HOLE_EFFECT else MODELS_COVARIANCE

#: Matern smoothness codes: nu = 0.5, 1.5, 2.5 (the closed forms); any other nu > 0 is its own float32 bits, which are above
#: them (door_run.mojo `geo_nu_code`)
comptime NU_HALF = 0
comptime NU_THREE_HALVES = 1
comptime NU_FIVE_HALVES = 2

#: sqrt(3) and sqrt(5) by their bits (the Gaussian-process family's pinned constants, GPR_SQRT3_BITS / _SQRT5_)
comptime GEO_SQRT3_BITS: UInt32 = 0x3FDDB3D7
comptime GEO_SQRT5_BITS: UInt32 = 0x400F1BBD

#: pairs per leaf of a variogram row (see the module docstring)
comptime VG_LEAF = 256

#: the three float totals of a (direction, bin) cell of a variogram row: 0.5 dz^2, h, sqrt(|dz|)
comptime VG_STATS = 3


# ================================================================ arithmetic


# The family's names of the one flushed scalar operations (core/pinned_scalar.mojo).
from core.pinned_scalar import (
    pk_a as gadd, pk_s as gsub, pk_m as gmul, pk_fma as gfma, pk_q as gdiv, pk_sqrt as gsqrt, pk_exp as gexp,
    pk_abs as gabs,
)


@always_inline
def gconst(bits: UInt32) -> Float32:
    return bitcast[DType.float32](bits)


# ================================================================ the tree fold


@always_inline
def tree_dot(a: FP, ao: Int, sa: Int, b: FP, bo: Int, sb: Int, n: Int) -> Float32:
    """sum over i < n of a[ao + i sa] * b[bo + i sb], in the fixed 32-ary tree (module docstring)."""
    var t3 = Float32(0.0)
    var c3 = 0
    while c3 < n:
        var e3 = min(c3 + 32768, n)
        var t2 = Float32(0.0)
        var c2 = c3
        while c2 < e3:
            var e2 = min(c2 + 1024, e3)
            var t1 = Float32(0.0)
            var c1 = c2
            while c1 < e2:
                var e1 = min(c1 + 32, e2)
                var t0 = Float32(0.0)
                for i in range(c1, e1):
                    t0 = gfma(a.unsafe_load(ao + i * sa), b.unsafe_load(bo + i * sb), t0)
                t1 = gadd(t1, t0)
                c1 = e1
            t2 = gadd(t2, t1)
            c2 = e2
        t3 = gadd(t3, t2)
        c3 = e3
    return t3


@always_inline
def tree_sum(a: FP, ao: Int, sa: Int, n: Int) -> Float32:
    """sum over i < n of a[ao + i sa], in the same tree as `tree_dot`."""
    var t3 = Float32(0.0)
    var c3 = 0
    while c3 < n:
        var e3 = min(c3 + 32768, n)
        var t2 = Float32(0.0)
        var c2 = c3
        while c2 < e3:
            var e2 = min(c2 + 1024, e3)
            var t1 = Float32(0.0)
            var c1 = c2
            while c1 < e2:
                var e1 = min(c1 + 32, e2)
                var t0 = Float32(0.0)
                for i in range(c1, e1):
                    t0 = gadd(t0, a.unsafe_load(ao + i * sa))
                t1 = gadd(t1, t0)
                c1 = e1
            t2 = gadd(t2, t1)
            c2 = e2
        t3 = gadd(t3, t2)
        c3 = e3
    return t3


# ================================================================ distances and models


@always_inline
def point_dist2(x: FP, i: Int, y: FP, j: Int, d: Int) -> Float32:
    """The squared distance of row i of x and row j of y (d coordinates, ascending). Exactly symmetric in its two
    points: (a - b)^2 and (b - a)^2 are the same word."""
    var acc = Float32(0.0)
    for f in range(d):
        var df = gsub(x.unsafe_load(i * d + f), y.unsafe_load(j * d + f))
        acc = gfma(df, df, acc)
    return acc


@always_inline
def matern_rho(nu: Int, h: Float32, rng: Float32) -> Float32:
    """The Matern correlation at length scale `rng` and the nu whose float32 bits are `nu` (core/matern_nu.mojo, the
    Gaussian process kernel's cell)."""
    return matern_nu_at(gdiv(h, rng), matern_nu_words_f32(gconst(UInt32(nu))))[0]


@always_inline
def model_rho[models: Int = MODELS_COVARIANCE](kind: Int, nu: Int, h: Float32, rng: Float32) -> Float32:
    """The correlation of a variogram model at distance h > 0, at range `rng` (PyKrige's parameterisation:
    spherical 1 - (1.5 s - 0.5 s^3) below the range, exponential exp(-3 s), Gaussian exp(-(7 s / 4)^2), with
    s = h / range; Matern at length scale `rng`, nu 1/2, 3/2 or 5/2 by its closed form; the pure nugget has no
    correlation). The models of MODELS_COVARIANCE, or with MODELS_ASKED any nu too."""
    if kind == MODEL_NUGGET:
        return Float32(0.0)
    var s = gdiv(h, rng)
    if kind == MODEL_SPHERICAL:
        if not (s < Float32(1.0)):
            return Float32(0.0)
        var s3 = gmul(gmul(s, s), s)
        return gsub(Float32(1.0), gsub(gmul(Float32(1.5), s), gmul(Float32(0.5), s3)))
    if kind == MODEL_EXPONENTIAL:
        return gexp(-gmul(Float32(3.0), s))
    if kind == MODEL_GAUSSIAN:
        var u = gmul(Float32(1.75), s)
        return gexp(-gmul(u, u))
    # Matern
    if nu == NU_HALF:
        return gexp(-s)
    if nu == NU_THREE_HALVES:
        var a3 = gmul(gconst(GEO_SQRT3_BITS), s)
        return gmul(gadd(Float32(1.0), a3), gexp(-a3))
    comptime if models == MODELS_ASKED:
        if nu != NU_FIVE_HALVES:
            return matern_rho(nu, h, rng)
    var a5 = gmul(gconst(GEO_SQRT5_BITS), s)
    var q = gdiv(gmul(Float32(5.0), gmul(s, s)), Float32(3.0))
    return gmul(gadd(gadd(Float32(1.0), a5), q), gexp(-a5))


@always_inline
def hole_rho(h: Float32, rng: Float32) -> Float32:
    """The correlation of 'hole-effect' at distance h: (1 - 3 s) exp(-3 s), s = h / range."""
    var t = gmul(Float32(3.0), gdiv(h, rng))
    return gmul(gsub(Float32(1.0), t), gexp(-t))


@always_inline
def unbounded_gamma(kind: Int, scale: Float32, exponent: Float32, h: Float32) -> Float32:
    """The semivariance g(h) without its nugget of a model without a covariance: 'linear' scale h, 'power'
    scale h^exponent (h^e = exp(e log h) in the pinned spellings; 0 at h = 0)."""
    if kind == MODEL_LINEAR:
        return gmul(scale, h)
    if not (h > Float32(0.0)):
        return Float32(0.0)
    return gmul(scale, gexp(gmul(exponent, ftz(identical_log(ftz(h))))))


@always_inline
def unbounded_cov(gx: Float32, gy: Float32, gxy: Float32, c: Float32) -> Float32:
    """k(x, y) of the module docstring from g(|x - o|), g(|y - o|), g(|x - y|) and the constant c."""
    return gadd(gsub(gadd(gx, gy), gxy), c)


@always_inline
def model_gamma[models: Int = MODELS_COVARIANCE](
    kind: Int, nu: Int, psill: Float32, rng: Float32, nugget: Float32, h: Float32) -> Float32:
    """The semivariance: nugget + psill (1 - rho(h)), or nugget + g(h) for 'linear' and 'power' (PyKrige's formulas,
    evaluated as written at every h). `models` is the kind's (`models_of`)."""
    comptime if models == MODELS_UNBOUNDED:
        return gadd(nugget, unbounded_gamma(kind, psill, rng, h))
    elif models == MODELS_PERIODIC:
        return gadd(nugget, gmul(psill, gsub(Float32(1.0), hole_rho(h, rng))))
    elif models == MODELS_MATERN:
        return gadd(nugget, gmul(psill, gsub(Float32(1.0), matern_rho(nu, h, rng))))
    else:
        return gadd(nugget, gmul(psill, gsub(Float32(1.0), model_rho(kind, nu, h, rng))))


@always_inline
def model_cov[models: Int = MODELS_COVARIANCE](
    kind: Int, nu: Int, psill: Float32, rng: Float32, h: Float32) -> Float32:
    """The covariance psill rho(h) of two distinct points at distance h (the nugget sits on the diagonal only)."""
    comptime if models == MODELS_PERIODIC:
        return gmul(psill, hole_rho(h, rng))
    elif models == MODELS_MATERN:
        return gmul(psill, matern_rho(nu, h, rng))
    else:
        return gmul(psill, model_rho[models](kind, nu, h, rng))


# ================================================================ items: the variogram


@always_inline
def range_row_item[sphere: Bool = False](i: Int, pos: FP, n: Int, d: Int, lo: FP, hi: FP):
    """The smallest and largest pair distance of row i (pairs (i, j), j > i); +inf / -inf for the last row.
    Min and max are exact in any order."""
    var mn = gconst(UInt32(0x7F800000))
    var mx = gconst(UInt32(0xFF800000))
    for j in range(i + 1, n):
        var h = pair_dist[sphere](pos, i, pos, j, d)
        if h < mn:
            mn = h
        if h > mx:
            mx = h
    lo.unsafe_store(i, mn)
    hi.unsafe_store(i, mx)


comptime GEO_RANGE_BLOCK = 1024
"""Rows per unit of the device's range fold (a cost choice: min and max are exact, so the split never moves a word)."""


@always_inline
def range_span_item(lo: FP, hi: FP, a: Int, b: Int, dst_lo: FP, dst_hi: FP):
    """The smallest lo and largest hi over rows a .. b - 1 into dst_lo[0], dst_hi[0] (one item). The device folds
    blocks of GEO_RANGE_BLOCK rows, then the blocks (lane audit-e-rest: was one GPU thread over every row)."""
    var mn = gconst(UInt32(0x7F800000))
    var mx = gconst(UInt32(0xFF800000))
    for i in range(a, b):
        if lo.unsafe_load(i) < mn:
            mn = lo.unsafe_load(i)
        if hi.unsafe_load(i) > mx:
            mx = hi.unsafe_load(i)
    dst_lo.unsafe_store(0, mn)
    dst_hi.unsafe_store(0, mx)


@always_inline
def range_fin_item(lo: FP, hi: FP, n: Int, out2: FP):
    """The pair-distance range over every row (one item; the host column)."""
    range_span_item(lo, hi, 0, n, out2, out2.unsafe_offset(1))


@always_inline
def bin_of(h: Float32, edges: FP, nb: Int) -> Int:
    """The bin of distance h under the half-open edge rule, or -1 (module docstring)."""
    if not (h >= edges.unsafe_load(0)) or not (h < edges.unsafe_load(nb)):
        return -1
    var lo = 0
    var hi = nb
    while hi - lo > 1:
        var mid = (lo + hi) // 2
        if edges.unsafe_load(mid) <= h:
            lo = mid
        else:
            hi = mid
    return lo


@always_inline
def vario_row_item[sphere: Bool = False](
    i: Int, pos: FP, z: FP, n: Int, d: Int, edges: FP, nb: Int, dirs: FP, groups: Int, iso: Int,
    cos_tol: Float32, bw2: Float32, use_bw: Int, cressie: Int, rows: FP, leaf: FP, counts: IP,
):
    """Row i of the empirical variogram: the per-(direction, bin) totals of 0.5 (z_j - z_i)^2, h and
    sqrt|z_j - z_i| over the pairs (i, j), j > i, in leaves of VG_LEAF (module docstring), into
    rows[i S ...] (S = groups nb VG_STATS); `leaf` is this row's scratch of S words; counts[i groups nb ...]."""
    var s_cells = groups * nb * VG_STATS
    var c_cells = groups * nb
    var rb = i * s_cells
    for q in range(s_cells):
        rows.unsafe_store(rb + q, Float32(0.0))
        leaf.unsafe_store(rb + q, Float32(0.0))
    for q in range(c_cells):
        counts.unsafe_store(i * c_cells + q, Int32(0))
    var zi = z.unsafe_load(i)
    var j0 = i + 1
    while j0 < n:
        var je = min(j0 + VG_LEAF, n)
        for j in range(j0, je):
            var h2: Float32
            var h: Float32
            comptime if sphere:
                h = sphere_dist(pos, j, pos, i)
                h2 = gmul(h, h)
            else:
                h2 = point_dist2(pos, j, pos, i, d)
                h = gsqrt(h2)
            var b = bin_of(h, edges, nb)
            if b < 0:
                continue
            var dz = gsub(z.unsafe_load(j), zi)
            var sq = gmul(Float32(0.5), gmul(dz, dz))
            var root = Float32(0.0)
            if cressie != 0:
                root = gsqrt(gabs(dz))
            for g in range(groups):
                if iso == 0:
                    var dot = Float32(0.0)
                    for f in range(d):
                        var df = gsub(pos.unsafe_load(j * d + f), pos.unsafe_load(i * d + f))
                        dot = gfma(df, dirs.unsafe_load(g * d + f), dot)
                    if gabs(dot) < gmul(cos_tol, h):
                        continue
                    if use_bw != 0:
                        if gsub(h2, gmul(dot, dot)) > bw2:
                            continue
                var o = rb + (g * nb + b) * VG_STATS
                leaf.unsafe_store(o, gadd(leaf.unsafe_load(o), sq))
                leaf.unsafe_store(o + 1, gadd(leaf.unsafe_load(o + 1), h))
                leaf.unsafe_store(o + 2, gadd(leaf.unsafe_load(o + 2), root))
                var co = i * c_cells + g * nb + b
                counts.unsafe_store(co, counts.unsafe_load(co) + Int32(1))
        for q in range(s_cells):
            rows.unsafe_store(rb + q, gadd(rows.unsafe_load(rb + q), leaf.unsafe_load(rb + q)))
            leaf.unsafe_store(rb + q, Float32(0.0))
        j0 = je


@always_inline
def vario_fin_item(
    c: Int, n: Int, nb: Int, groups: Int, cressie: Int, rows: FP, counts: IP, gamma: FP, mean_h: FP, n_pairs: LP,
):
    """Cell c = (direction, bin) of the empirical variogram: the row totals folded over the rows by the tree fold,
    then Matheron's 0.5 mean (dz^2), or Cressie-Hawkins' 0.5 mean(|dz|^0.5)^4 / (0.457 + 0.494 / N + 0.045 / N^2)
    (GSTools' estimators); an empty bin is 0 with count 0."""
    var s_cells = groups * nb * VG_STATS
    var c_cells = groups * nb
    var cnt = Int64(0)
    for i in range(n):
        cnt += Int64(counts.unsafe_load(i * c_cells + c))
    n_pairs.unsafe_store(c, cnt)
    if cnt == 0:
        gamma.unsafe_store(c, Float32(0.0))
        mean_h.unsafe_store(c, Float32(0.0))
        return
    var nf = cnt.cast[DType.float32]()
    var s_sq = tree_sum(rows, c * VG_STATS, s_cells, n)
    var s_h = tree_sum(rows, c * VG_STATS + 1, s_cells, n)
    mean_h.unsafe_store(c, gdiv(s_h, nf))
    if cressie == 0:
        gamma.unsafe_store(c, gdiv(s_sq, nf))
        return
    var s_r = tree_sum(rows, c * VG_STATS + 2, s_cells, n)
    var m = gdiv(s_r, nf)
    var m2 = gmul(m, m)
    var m4 = gmul(m2, m2)
    var den = gadd(gadd(Float32(0.457), gdiv(Float32(0.494), nf)), gdiv(Float32(0.045), gmul(nf, nf)))
    gamma.unsafe_store(c, gdiv(gmul(Float32(0.5), m4), den))


# ================================================================ items: kriging


@always_inline
def cov_cell_item[unbounded: Bool, models: Int = MODELS_COVARIANCE](
    t: Int, pos: FP, n: Int, d: Int, kind: Int, nu: Int, psill: Float32, rng: Float32, nugget: Float32, dst: FP):
    """Cell t = (i, j) of the data covariance matrix: psill + nugget on the diagonal, psill rho(h) off it (`models`:
    MODELS_COVARIANCE or MODELS_MATERN); for a model without a covariance k(x_i, x_j) about data row 0, plus the nugget
    on the diagonal."""
    var i = t // n
    var j = t - i * n
    comptime if unbounded:
        var gi = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, i, pos, 0, d)))
        var c = gconst(UInt32(nu))
        if i == j:
            dst.unsafe_store(t, gadd(unbounded_cov(gi, gi, Float32(0.0), c), nugget))
        else:
            var gj = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, j, pos, 0, d)))
            var gij = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, i, pos, j, d)))
            dst.unsafe_store(t, unbounded_cov(gi, gj, gij, c))
    else:
        if i == j:
            dst.unsafe_store(t, gadd(psill, nugget))
        else:
            dst.unsafe_store(t, model_cov[models](kind, nu, psill, rng, gsqrt(point_dist2(pos, i, pos, j, d))))


@always_inline
def cross_value[models: Int = MODELS_COVARIANCE](
    h: Float32, exact: Int, kind: Int, nu: Int, psill: Float32, rng: Float32, nugget: Float32) -> Float32:
    """The covariance of a target and a data point at distance h: at h = 0 with exact values the total sill
    (the estimate honours the datum, PyKrige's exact_values=True), else psill rho(h)."""
    if exact != 0 and h == Float32(0.0):
        return gadd(psill, nugget)
    return model_cov[models](kind, nu, psill, rng, h)


@always_inline
def unbounded_cross(gx: Float32, gt: Float32, h: Float32, exact: Int, kind: Int, scale: Float32, exponent: Float32,
                    nugget: Float32, c: Float32) -> Float32:
    """`cross_value` for a model without a covariance: k(x, x0) of a data point (gx = g(|x - o|)) and a target
    (gt = g(|x0 - o|)) at distance h, plus the nugget at h = 0 with exact values."""
    var v = unbounded_cov(gx, gt, unbounded_gamma(kind, scale, exponent, h), c)
    if exact != 0 and h == Float32(0.0):
        return gadd(v, nugget)
    return v


@always_inline
def cross_cell_item[unbounded: Bool, models: Int = MODELS_COVARIANCE](
    t: Int, pos: FP, tg: FP, n: Int, nt: Int, d: Int, exact: Int, kind: Int, nu: Int, psill: Float32, rng: Float32,
    nugget: Float32, dst: FP):
    """Cell t = (i, c) of the n x nt cross-covariance (data row i, target c), stored row-major n x nt (the
    right-hand sides of the triangular solve)."""
    var i = t // nt
    var c = t - i * nt
    var h = gsqrt(point_dist2(pos, i, tg, c, d))
    comptime if unbounded:
        var gx = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, i, pos, 0, d)))
        var gt = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, 0, tg, c, d)))
        dst.unsafe_store(t, unbounded_cross(gx, gt, h, exact, kind, psill, rng, nugget, gconst(UInt32(nu))))
    else:
        dst.unsafe_store(t, cross_value[models](h, exact, kind, nu, psill, rng, nugget))


@always_inline
def gram_item(t: Int, b: FP, bo: Int, ld: Int, rows: Int, w: Int, dst: FP, dsto: Int):
    """Cell t = (a, c) of the w x w Gram matrix of the columns of b (rows x ld, from offset bo): the tree dot of
    column a and column c."""
    var a = t // w
    var c = t - a * w
    dst.unsafe_store(dsto + t, tree_dot(b, bo + a, ld, b, bo + c, ld, rows))


@always_inline
def small_chol(a: FP, ao: Int, n: Int) -> Int:
    """The Cholesky factor of the n x n row-major matrix at a[ao], in place (lower; the strict upper set to +0).
    Column j: L_jj = sqrt(A_jj - L_j. . L_j.), then L_ij = (A_ij - L_i. . L_j.) / L_jj for i > j, each dot over
    k < j by the tree fold. Returns 0, or the order j + 1 of the first pivot that is not > 0 (the factor then
    stops). Used for the per-target local systems and the drift systems (a few to a few hundred points)."""
    for j in range(n):
        var djj = gsub(a.unsafe_load(ao + j * n + j), tree_dot(a, ao + j * n, 1, a, ao + j * n, 1, j))
        if not (djj > Float32(0.0)):
            return j + 1
        var ljj = gsqrt(djj)
        a.unsafe_store(ao + j * n + j, ljj)
        for i in range(j + 1, n):
            var v = gsub(a.unsafe_load(ao + i * n + j), tree_dot(a, ao + i * n, 1, a, ao + j * n, 1, j))
            a.unsafe_store(ao + i * n + j, gdiv(v, ljj))
        for k in range(j + 1, n):
            a.unsafe_store(ao + j * n + k, Float32(0.0))
    return 0


@always_inline
def small_fwd(l: FP, lo: Int, n: Int, b: FP, bo: Int, bs: Int):
    """L y = b in place (b's entries at bo + i bs): rows ascending, each dot by the tree fold."""
    for i in range(n):
        var s = tree_dot(l, lo + i * n, 1, b, bo, bs, i)
        b.unsafe_store(bo + i * bs, gdiv(gsub(b.unsafe_load(bo + i * bs), s), l.unsafe_load(lo + i * n + i)))


@always_inline
def small_bwd(l: FP, lo: Int, n: Int, b: FP, bo: Int, bs: Int):
    """L^T x = y in place: rows descending, each dot over the rows below by the tree fold (ascending)."""
    for ii in range(n):
        var i = n - 1 - ii
        var s = tree_dot(l, lo + (i + 1) * n + i, n, b, bo + (i + 1) * bs, bs, n - 1 - i)
        b.unsafe_store(bo + i * bs, gdiv(gsub(b.unsafe_load(bo + i * bs), s), l.unsafe_load(lo + i * n + i)))


@always_inline
def drift_finish(g: FP, go: Int, m: Int, la: FP, lo: Int, beta: FP, bo: Int) -> Int:
    """The drift coefficients from the (m + 1) x (m + 1) Gram matrix of [G | u] (G = L^-1 F, u = L^-1 z):
    A = G^T G is factored into la (m x m), beta = A^-1 G^T u (the generalised least-squares drift). Returns 0
    or the failing order of A (the drift columns are not independent at the data points)."""
    for a in range(m):
        for c in range(m):
            la.unsafe_store(lo + a * m + c, g.unsafe_load(go + a * (m + 1) + c))
    var info = small_chol(la, lo, m)
    if info != 0:
        return info
    for a in range(m):
        beta.unsafe_store(bo + a, g.unsafe_load(go + a * (m + 1) + m))
    small_fwd(la, lo, m, beta, bo, 1)
    small_bwd(la, lo, m, beta, bo, 1)
    return 0


@always_inline
def resid_item(i: Int, gr: FP, go: Int, ld: Int, m: Int, beta: FP, bo: Int):
    """Row i of r = u - G beta, written over u (column m of [G | u], rows of stride ld from go); the product sum
    over the drift terms ascending."""
    var s = Float32(0.0)
    for a in range(m):
        s = gfma(gr.unsafe_load(go + i * ld + a), beta.unsafe_load(bo + a), s)
    gr.unsafe_store(go + i * ld + m, gsub(gr.unsafe_load(go + i * ld + m), s))


@always_inline
def krige_finish(
    v: FP, vo: Int, vs: Int, gr: FP, go: Int, gs: Int, rows: Int, m: Int, beta: FP, bo: Int, la: FP, lo: Int,
    f0: FP, fo: Int, sill: Float32, offset: Float32, q: FP, qo: Int, mean: FP, var_: FP, t: Int,
):
    """The estimate and kriging variance of one target from v = L^-1 c0 (entries at vo + i vs), r = L^-1 (z - F
    beta) (column m of gr, stride gs) and the target's drift row f0:
        mean = offset + v . r + f0 . beta
        var  = sill - v . v + |La^-1 (f0 - G^T v)|^2       (clamped at +0)
    simple kriging is m = 0 with offset the known mean; ordinary kriging is m = 1 (the constant drift)."""
    var s = tree_dot(v, vo, vs, gr, go + m, gs, rows)
    for a in range(m):
        s = gfma(f0.unsafe_load(fo + a), beta.unsafe_load(bo + a), s)
    mean.unsafe_store(t, gadd(offset, s))
    var vv = tree_dot(v, vo, vs, v, vo, vs, rows)
    for a in range(m):
        q.unsafe_store(qo + a, gsub(f0.unsafe_load(fo + a), tree_dot(gr, go + a, gs, v, vo, vs, rows)))
    small_fwd(la, lo, m, q, qo, 1)
    var e = Float32(0.0)
    for a in range(m):
        e = gfma(q.unsafe_load(qo + a), q.unsafe_load(qo + a), e)
    var vr = gadd(gsub(sill, vv), e)
    if vr < Float32(0.0):
        vr = Float32(0.0)
    var_.unsafe_store(t, vr)


@always_inline
def finish_item[unbounded: Bool](
    c: Int, vbuf: FP, n: Int, tcount: Int, gr: FP, m: Int, beta: FP, la: FP, f0: FP, pos: FP, tg: FP, d: Int,
    kind: Int, nu: Int, psill: Float32, rng: Float32, nugget: Float32, offset: Float32, scratch: FP, mean: FP,
    var_: FP,
):
    """Target c of a global chunk: v is column c of the solved n x tcount cross-covariance; the target's own
    covariance is the total sill, or k(x0, x0) + nugget about data row 0 for a model without a covariance."""
    var sill = gadd(psill, nugget)
    comptime if unbounded:
        var gt = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, 0, tg, c, d)))
        sill = gadd(unbounded_cov(gt, gt, Float32(0.0), gconst(UInt32(nu))), nugget)
    krige_finish(vbuf, c, tcount, gr, 0, m + 1, n, m, beta, 0, la, 0, f0, c * m, sill, offset, scratch, c * m,
                 mean, var_, c)


@always_inline
def local_words(k: Int, m: Int) -> Int:
    """The workspace words of one local target: C (k k), R (k (m + 2)), the Gram matrix ((m + 1)^2), La (m m),
    q (m), beta (m)."""
    return k * k + k * (m + 2) + (m + 1) * (m + 1) + m * m + 2 * m


@always_inline
def local_item[unbounded: Bool, models: Int = MODELS_COVARIANCE](
    c: Int, tg: FP, f0: FP, pos: FP, zr: FP, fm: FP, n: Int, d: Int, m: Int, kind: Int, nu: Int, psill: Float32,
    rng: Float32, nugget: Float32, exact: Int, offset: Float32, k: Int, tcount: Int, dist: FP, idx: IP, ws: FP,
    mean: FP, var_: FP, status: IP,
):
    """Target c of a local chunk: its k nearest data points (the neighbours family's body, ties to the lowest
    index), the k x k covariance factored in this target's workspace, [F | z | c0] solved forward, the drift
    coefficients from the Gram matrix, then `krige_finish`. status[c] is 0, or the failing order of the local
    covariance (k + the order for the drift system)."""
    knn_sq_item(c, tg, pos, dist, idx, tcount, n, d, k, 0)
    var w = m + 2
    var base = c * local_words(k, m)
    var cb = base
    var rb = cb + k * k
    var gb = rb + k * w
    var lb = gb + (m + 1) * (m + 1)
    var qb = lb + m * m
    var bb = qb + m
    var sill = gadd(psill, nugget)
    var gt = Float32(0.0)
    var shift = Float32(0.0)
    comptime if unbounded:
        # g(|x_a - o|) of the k neighbours, o the nearest one, kept in the c0 column until c0 is written over it
        var io = Int(idx.unsafe_load(c * k))
        for a in range(k):
            var ga = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, Int(idx.unsafe_load(c * k + a)), pos, io,
                                                                          d)))
            ws.unsafe_store(rb + a * w + m + 1, ga)
            if ga > shift:
                shift = ga
        if not (shift > Float32(0.0)):  # every neighbour coincides with the nearest one
            shift = gconst(UInt32(nu))
        gt = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(pos, io, tg, c, d)))
        sill = gadd(unbounded_cov(gt, gt, Float32(0.0), shift), nugget)
        for a in range(k):
            var ia = Int(idx.unsafe_load(c * k + a))
            var ga = ws.unsafe_load(rb + a * w + m + 1)
            for b in range(k):
                if a == b:
                    ws.unsafe_store(cb + a * k + b, gadd(unbounded_cov(ga, ga, Float32(0.0), shift), nugget))
                else:
                    var gab = unbounded_gamma(kind, psill, rng, gsqrt(point_dist2(
                        pos, ia, pos, Int(idx.unsafe_load(c * k + b)), d)))
                    ws.unsafe_store(cb + a * k + b, unbounded_cov(ga, ws.unsafe_load(rb + b * w + m + 1), gab, shift))
    else:
        for a in range(k):
            var ia = Int(idx.unsafe_load(c * k + a))
            for b in range(k):
                if a == b:
                    ws.unsafe_store(cb + a * k + b, sill)
                else:
                    var ib = Int(idx.unsafe_load(c * k + b))
                    ws.unsafe_store(cb + a * k + b,
                                    model_cov[models](kind, nu, psill, rng, gsqrt(point_dist2(pos, ia, pos, ib, d))))
    var info = small_chol(ws, cb, k)
    if info != 0:
        status.unsafe_store(c, Int32(info))
        mean.unsafe_store(c, Float32(0.0))
        var_.unsafe_store(c, Float32(0.0))
        return
    for a in range(k):
        var ia = Int(idx.unsafe_load(c * k + a))
        for col in range(m):
            ws.unsafe_store(rb + a * w + col, fm.unsafe_load(ia * m + col))
        ws.unsafe_store(rb + a * w + m, zr.unsafe_load(ia))
        var h = gsqrt(point_dist2(pos, ia, tg, c, d))
        comptime if unbounded:
            ws.unsafe_store(rb + a * w + m + 1, unbounded_cross(ws.unsafe_load(rb + a * w + m + 1), gt, h, exact, kind,
                                                                psill, rng, nugget, shift))
        else:
            ws.unsafe_store(rb + a * w + m + 1, cross_value[models](h, exact, kind, nu, psill, rng, nugget))
    for col in range(w):
        small_fwd(ws, cb, k, ws, rb + col, w)
    for t in range((m + 1) * (m + 1)):
        gram_item(t, ws, rb, w, k, m + 1, ws, gb)
    var dinfo = drift_finish(ws, gb, m, ws, lb, ws, bb)
    if dinfo != 0:
        status.unsafe_store(c, Int32(k + dinfo))
        mean.unsafe_store(c, Float32(0.0))
        var_.unsafe_store(c, Float32(0.0))
        return
    for a in range(k):
        resid_item(a, ws, rb, w, m, ws, bb)
    krige_finish(ws, rb + m + 1, w, ws, rb, w, k, m, ws, bb, ws, lb, f0, c * m, sill, offset, ws, qb, mean, var_, c)
    status.unsafe_store(c, Int32(0))


# ================================================================ items: the general system of an indefinite model
# (lane w699e, 2026-12-22; module docstring "A MODEL THAT IS NOT POSITIVE DEFINITE")


# THE GENERAL ROUTE's flags, a word after a request's own (geostat/run.mojo `route_word`): 0 the model's own route, else
# the bordered system for any model (the items' instance ANY True: the model's sort and the distance are then read per
# cell; the instance False is 'hole-effect' in the plane and reads neither).
comptime GEO_GENERAL = 1
#: the coordinates are longitude and latitude in degrees, the distance the great circle's in degrees
comptime GEO_SPHERE = 2
#: PyKrige's pseudo_inv: a singular system is answered by its solution of least norm
comptime GEO_PSEUDO = 4

#: degrees per radian (the great circle's radius for a distance in degrees)
comptime GEO_PER_RAD = Float32(57.29577951308232)


@always_inline
def sphere_dist(x: FP, i: Int, y: FP, j: Int) -> Float32:
    """The great-circle distance in degrees of row i of x and row j of y, each (longitude, latitude) in degrees
    (PyKrige's geographic coordinates), by the one haversine body. Exactly symmetric, and 0 for equal rows."""
    return haversine(gmul(x.unsafe_load(i * 2 + 1), GEO_DEG), gmul(x.unsafe_load(i * 2), GEO_DEG),
                     gmul(y.unsafe_load(j * 2 + 1), GEO_DEG), gmul(y.unsafe_load(j * 2), GEO_DEG), GEO_PER_RAD)


@always_inline
def pair_dist[sphere: Bool](x: FP, i: Int, y: FP, j: Int, d: Int) -> Float32:
    """The distance of two points: the great circle's (`sphere`) or the Euclidean."""
    comptime if sphere:
        return sphere_dist(x, i, y, j)
    else:
        return gsqrt(point_dist2(x, i, y, j, d))


@always_inline
def any_dist[ANY: Bool](flags: Int, x: FP, i: Int, y: FP, j: Int, d: Int) -> Float32:
    comptime if ANY:
        if (flags & GEO_SPHERE) != 0:
            return sphere_dist(x, i, y, j)
    return gsqrt(point_dist2(x, i, y, j, d))


@always_inline
def any_cov[ANY: Bool](kind: Int, nu: Int, psill: Float32, rng: Float32, h: Float32) -> Float32:
    """The covariance at distance h of the general route. 'linear' and 'power' have none: -g(h), whose system gives
    PyKrige's estimate and variance because the weights sum to 1 (a constant added to every covariance cancels)."""
    comptime if ANY:
        var sort = models_of(kind)
        if sort == MODELS_UNBOUNDED:
            return -unbounded_gamma(kind, psill, rng, h)
        if sort == MODELS_COVARIANCE:
            return model_cov[MODELS_ASKED](kind, nu, psill, rng, h)
    return model_cov[MODELS_PERIODIC](kind, nu, psill, rng, h)


@always_inline
def any_sill[ANY: Bool](kind: Int, psill: Float32, nugget: Float32) -> Float32:
    """The covariance of a point with itself beside `any_cov`."""
    comptime if ANY:
        if kind >= MODEL_LINEAR:
            return nugget
    return gadd(psill, nugget)


@always_inline
def any_cross[ANY: Bool](h: Float32, exact: Int, kind: Int, nu: Int, psill: Float32, rng: Float32,
                         nugget: Float32) -> Float32:
    """`cross_value` of the general route."""
    if exact != 0 and h == Float32(0.0):
        return any_sill[ANY](kind, psill, nugget)
    return any_cov[ANY](kind, nu, psill, rng, h)


@always_inline
def system_cell_item[ANY: Bool = False](t: Int, pos: FP, fm: FP, n: Int, d: Int, m: Int, kind: Int, nu: Int,
                                        psill: Float32, rng: Float32, nugget: Float32, dst: FP, ident: FP,
                                        flags: Int = 0):
    """Cell t = (i, j) of the bordered kriging matrix [[C, F], [F^T, 0]] of n + m rows (C the data covariance, F the
    drift rows) into dst, and of the identity (the right-hand sides of its inverse) into ident."""
    var w = n + m
    var i = t // w
    var j = t - i * w
    ident.unsafe_store(t, Float32(1.0) if i == j else Float32(0.0))
    if i < n and j < n:
        if i == j:
            dst.unsafe_store(t, any_sill[ANY](kind, psill, nugget))
        else:
            dst.unsafe_store(t, any_cov[ANY](kind, nu, psill, rng, any_dist[ANY](flags, pos, i, pos, j, d)))
    elif i < n:
        dst.unsafe_store(t, fm.unsafe_load(i * m + (j - n)))
    elif j < n:
        dst.unsafe_store(t, fm.unsafe_load(j * m + (i - n)))
    else:
        dst.unsafe_store(t, Float32(0.0))


@always_inline
def system_rhs_item[ANY: Bool = False](t: Int, pos: FP, tg: FP, f0: FP, n: Int, nt: Int, d: Int, m: Int, exact: Int,
                                       kind: Int, nu: Int, psill: Float32, rng: Float32, nugget: Float32, dst: FP,
                                       flags: Int = 0):
    """Cell t = (i, c) of the (n + m) x nt right-hand sides [c0; f0] of the targets."""
    var i = t // nt
    var c = t - i * nt
    if i < n:
        dst.unsafe_store(t, any_cross[ANY](any_dist[ANY](flags, pos, i, tg, c, d), exact, kind, nu, psill, rng, nugget))
    else:
        dst.unsafe_store(t, f0.unsafe_load(c * m + (i - n)))


@always_inline
def system_solve_item(t: Int, ainv: FP, b: FP, w: Int, nt: Int, dst: FP):
    """Cell t = (i, c) of X = A^-1 B (w x nt): the tree dot of row i of the inverse and column c of B."""
    var i = t // nt
    var c = t - i * nt
    dst.unsafe_store(t, tree_dot(ainv, i * w, 1, b, c, nt, w))


@always_inline
def system_finish(x: FP, xo: Int, b: FP, bo: Int, s: Int, z: FP, zo: Int, n: Int, w: Int, sill: Float32,
                  offset: Float32, mean: FP, var_: FP, t: Int):
    """The estimate and kriging variance of one target from its solution x = [weights; multipliers] and right-hand
    side b (w = n + m entries each, stride s) and the n values z:
        mean = offset + weights . z
        var  = sill - x . b
    PyKrige's sums. The variance is returned as it is: an indefinite model can give a negative one, which is not
    rounding."""
    mean.unsafe_store(t, gadd(offset, tree_dot(x, xo, s, z, zo, 1, n)))
    var_.unsafe_store(t, gsub(sill, tree_dot(x, xo, s, b, bo, s, w)))


@always_inline
def local_general_words(k: Int, m: Int) -> Int:
    """The workspace words of one local target of an indefinite model: the bordered matrix (w w, w = k + m), its
    right-hand side (w), the solution (w) and the k neighbours' values."""
    var w = k + m
    return w * w + 2 * w + k


@always_inline
def sphere_knn_item(c: Int, tg: FP, pos: FP, dist: FP, idx: IP, n: Int, k: Int):
    """The k data points nearest target c along the great circle into dist and idx [c k ..], nearest first, ties to the
    lowest data index (the strict insertion of `knn_sq_item`)."""
    var o = c * k
    var held = 0
    for i in range(n):
        var h = sphere_dist(tg, c, pos, i)
        if held == k and not (h < dist.unsafe_load(o + k - 1)):
            continue
        var at = held if held < k else k - 1
        while at > 0 and h < dist.unsafe_load(o + at - 1):
            dist.unsafe_store(o + at, dist.unsafe_load(o + at - 1))
            idx.unsafe_store(o + at, idx.unsafe_load(o + at - 1))
            at -= 1
        dist.unsafe_store(o + at, h)
        idx.unsafe_store(o + at, Int32(i))
        if held < k:
            held += 1


@always_inline
def local_general_item[ANY: Bool = False](
    c: Int, tg: FP, f0: FP, pos: FP, zr: FP, fm: FP, n: Int, d: Int, m: Int, kind: Int, nu: Int, psill: Float32,
    rng: Float32, nugget: Float32, exact: Int, offset: Float32, k: Int, tcount: Int, dist: FP, idx: IP, ws: FP,
    mean: FP, var_: FP, status: IP, flags: Int = 0,
):
    """`local_item` for an indefinite model or on the general route: the bordered system of the k nearest data points,
    solved by LU with partial pivoting (core/lu_inverse.mojo `lu_solve`; the matrix is symmetric, so its column-major
    order is this one). idx holds the tcount k neighbours, then k + m pivots per target. status[c] is 0, or the step of
    a zero pivot."""
    var near = True
    comptime if ANY:
        if (flags & GEO_SPHERE) != 0:
            sphere_knn_item(c, tg, pos, dist, idx, n, k)
            near = False
    if near:
        knn_sq_item(c, tg, pos, dist, idx, tcount, n, d, k, 0)
    var w = k + m
    var io = c * k
    var ab = c * local_general_words(k, m)
    var bb = ab + w * w
    var xb = bb + w
    var zb = xb + w
    var sill = any_sill[ANY](kind, psill, nugget)
    for a in range(k):
        var ia = Int(idx.unsafe_load(io + a))
        ws.unsafe_store(zb + a, zr.unsafe_load(ia))
        for b in range(k):
            if a == b:
                ws.unsafe_store(ab + a * w + b, sill)
            else:
                var ib = Int(idx.unsafe_load(io + b))
                ws.unsafe_store(ab + a * w + b, any_cov[ANY](
                    kind, nu, psill, rng, any_dist[ANY](flags, pos, ia, pos, ib, d)))
        for col in range(m):
            var f = fm.unsafe_load(ia * m + col)
            ws.unsafe_store(ab + a * w + k + col, f)
            ws.unsafe_store(ab + (k + col) * w + a, f)
        ws.unsafe_store(bb + a, any_cross[ANY](
            any_dist[ANY](flags, pos, ia, tg, c, d), exact, kind, nu, psill, rng, nugget))
    for row in range(m):
        for col in range(m):
            ws.unsafe_store(ab + (k + row) * w + k + col, Float32(0.0))
        ws.unsafe_store(bb + k + row, f0.unsafe_load(c * m + row))
    for a in range(w):
        ws.unsafe_store(xb + a, ws.unsafe_load(bb + a))
    var info = lu_solve(ws, ab, ws, xb, w, idx, tcount * k + c * w, 1)
    status.unsafe_store(c, info)
    if info != Int32(0):
        mean.unsafe_store(c, Float32(0.0))
        var_.unsafe_store(c, Float32(0.0))
        return
    system_finish(ws, xb, ws, bb, 1, ws, zb, k, w, sill, offset, mean, var_, c)


# ================================================================ items: the pseudo-inverse (PyKrige's pseudo_inv)


@always_inline
def pinv_scale_item(t: Int, vals: FP, vecs: FP, w: Int, dst: FP):
    """Cell t = (i, k) of V diag(1 / lambda) for the symmetric system's eigenvalues (ascending) and eigenvectors (the
    columns of `vecs`): 0 where |lambda_k| is at most w eps max |lambda|, SciPy's cutoff at float32's eps."""
    var k = t - (t // w) * w
    var top = gabs(vals.unsafe_load(0))
    var last = gabs(vals.unsafe_load(w - 1))
    if last > top:
        top = last
    var lam = vals.unsafe_load(k)
    if not (gabs(lam) > gmul(gmul(Float32(w), Float32(1.1920929e-7)), top)):
        dst.unsafe_store(t, Float32(0.0))
    else:
        dst.unsafe_store(t, gdiv(vecs.unsafe_load(t), lam))


@always_inline
def pinv_cell_item(t: Int, scaled: FP, vecs: FP, w: Int, dst: FP):
    """Cell t = (i, j) of the pseudo-inverse V diag(1 / lambda) V^T: one tree dot."""
    var i = t // w
    dst.unsafe_store(t, tree_dot(scaled, i * w, 1, vecs, (t - i * w) * w, 1, w))


# ================================================================ items: PyKrige's cross-validation statistics
# (enable_statistics): every data point after the first is kriged from the points before it; delta = value - estimate,
# sigma the root of the kriging variance. A point PyKrige skips (a variance of 0: it coincides with an earlier one) has
# sigma 0 here, and the sums and the kept arrays leave it out.


@always_inline
def coincides_before(i: Int, pos: FP, d: Int) -> Bool:
    """Data point i has an earlier one at its coordinates."""
    for j in range(i):
        if point_dist2(pos, i, pos, j, d) == Float32(0.0):
            return True
    return False


@always_inline
def stat_factor_item(i: Int, l: FP, n: Int, gr: FP, m: Int, beta: FP, pos: FP, z: FP, d: Int, delta: FP, sigma: FP):
    """Point i from the global factor (m 1 the constant drift of ordinary kriging, 0 simple kriging of z - mean). The
    leading i x i block of L is the factor of the first i points and row i of L is v = L_i^-1 c_i, so no system is
    solved: with g and r the first i entries of L^-1 1 and L^-1 (z - beta), the estimate is
    v.r + beta + (g.r / g.g)(1 - g.v) and the variance L_ii^2 + (1 - g.v)^2 / g.g."""
    delta.unsafe_store(i, Float32(0.0))
    sigma.unsafe_store(i, Float32(0.0))
    if i == 0 or coincides_before(i, pos, d):
        return
    var w = m + 1
    var k = tree_dot(l, i * n, 1, gr, m, w, i)
    var lii = l.unsafe_load(i * n + i)
    var ss = gmul(lii, lii)
    if m > 0:
        var gg = tree_dot(gr, 0, w, gr, 0, w, i)
        var left = gsub(Float32(1.0), tree_dot(l, i * n, 1, gr, 0, w, i))
        k = gadd(gadd(k, beta.unsafe_load(0)), gmul(gdiv(tree_dot(gr, 0, w, gr, m, w, i), gg), left))
        ss = gadd(ss, gdiv(gmul(left, left), gg))
    delta.unsafe_store(i, gsub(z.unsafe_load(i), k))
    sigma.unsafe_store(i, gsqrt(ss))


# THE GENERAL ROUTE'S STATISTICS: ONE ELIMINATION FOR EVERY POINT (lane w1004, 2026-12-28). What has no Cholesky factor
# (a great-circle distance, 'hole-effect', the pseudo-inverse) needs, for each point i, the bordered system A_i of the
# points before it. The rows of the whole bordered matrix [A | z] (the constant drift first, then the points in order)
# are turned to upper triangular form by plane rotations, row k against the rows 0 .. k - 1. No row is exchanged, so
# after row k - 1 the leading k rows are A_k's own triangle, whatever comes later. The row k that comes out is
# q [A | z] with q orthogonal to A_k's columns, which is (-x, 1) f: x = A_k^-1 b, the kriging weights of point k and
# the multiplier, and f the product of the rotations' cosines, 1 / sqrt(1 + |x|^2). Its diagonal cell is therefore
# f (sill - x . b), f times the kriging variance, and its last cell f (z_k - x . z), f times delta: both statistics of
# every point from one O(n^3) elimination and no triangular solve. Rotations are orthogonal: a system that is close to
# singular leaves no error in the later ones (an elimination without row exchanges would).
#
# WHY ROTATIONS. The one factor of route 0 (Cholesky) does not exist for these matrices, elimination in the points' order
# without row exchanges grows without bound where a leading system is close to singular, and an exchange of rows would
# lose the leading systems, whose order is the answer. (The covariance's Cholesky with the drift's Schur complement is
# route 0's `stat_factor_item`.)
#
# THE ORDER, IN BLOCKS. Rotation (k, j) reads rows k and j after (k, j - 1) and (k - 1, j). The rows go in blocks of
# STAT_BLOCK. Tile (b, c), c <= b, holds the rotations of block b's rows against block c's, k and then j ascending: one
# thread finds them from the c block's own columns and the values' column (`stat_tile_item`), then every column right of
# the block is turned by all of them, a thread a column (`stat_sweep_item`). The tiles with one b + c share no row and
# run at once: 2 B - 1 waves of two launches for B blocks, where a wave a rotation took 2 (m + n) - 3. Every column runs
# the same tiles, so a cell sees the same operations in the same order whatever the threads and the slices.
#
# EQUAL POINTS. With GEO_PSEUDO and no nugget they make the systems singular; the solution of least norm weights them
# equally, which is the system of the distinct points with the mean of the equal ones' values. An equal point's row takes
# no rotation, and its column, not read otherwise, holds what it changes in the values' column: its step of that mean, at
# the row of the first of them. The column is turned with the rows after it and is a part of their last cells: a row that
# is complete adds the steps of the equal points before it in its own block, and the rows a block turns against take the
# steps of the block before it first.


@always_inline
def stat_merges(flags: Int, nugget: Float32) -> Bool:
    """Equal points are kriged as one (the note above)."""
    return (flags & GEO_PSEUDO) != 0 and nugget == Float32(0.0)


@always_inline
def stat_border(kind: Int, nu: Int, psill: Float32, nugget: Float32) -> Float32:
    """What stands for the ones of the constant drift: a number of the covariances' size, so that no row of the matrix is
    lost in the rounding of another. It scales the multiplier alone; the weights and the variance are the same."""
    var size = gconst(UInt32(nu)) if kind >= MODEL_LINEAR else gadd(psill, nugget)
    return size if size > Float32(0.0) else Float32(1.0)


@always_inline
def stat_same_item(i: Int, m: Int, pos: FP, z: FP, d: Int, flags: Int, same: IP, step: FP, turned: FP):
    """The first earlier point at point i's place, or -1, into same[i]; what its value changes in the mean of the equal
    ones' values into step[i]; and 1, the product of no cosine, into turned[m + i]."""
    var first = Int32(-1)
    var count = 0
    var total = Float32(0.0)
    for j in range(i):
        if any_dist[True](flags, pos, i, pos, j, d) == Float32(0.0):
            if count == 0:
                first = Int32(j)
            total = gadd(total, z.unsafe_load(j))
            count += 1
    var change = Float32(0.0)
    if count > 0:
        change = gsub(gdiv(gadd(total, z.unsafe_load(i)), Float32(count + 1)), gdiv(total, Float32(count)))
    same.unsafe_store(i, first)
    step.unsafe_store(i, change)
    turned.unsafe_store(m + i, Float32(1.0))


@always_inline
def stat_cell_item(t: Int, pos: FP, z: FP, n: Int, d: Int, m: Int, kind: Int, nu: Int, psill: Float32, rng: Float32,
                   nugget: Float32, border: Float32, merge: Bool, same: IP, step: FP, dst: FP, flags: Int):
    """Cell t = (p, q) of the w x (w + 1) matrix [A | z], w = m + n, m 1 the constant drift, 0 none."""
    var ld = m + n + 1
    var p = t // ld
    var q = t - p * ld
    var i = p - m
    var j = q - m
    var v = Float32(0.0)
    if j == n:
        if i >= 0:
            v = z.unsafe_load(i)
    elif merge and j >= 0 and same.unsafe_load(j) >= Int32(0):
        if i == Int(same.unsafe_load(j)):
            v = step.unsafe_load(j)
    elif i < 0 or j < 0:
        if p != q:
            v = border
    elif i == j:
        v = any_sill[True](kind, psill, nugget)
    else:
        v = any_cov[True](kind, nu, psill, rng, any_dist[True](flags, pos, i, pos, j, d))
    dst.unsafe_store(t, v)


#: rows of one block of the elimination. A wave costs two launches and one thread's STAT_BLOCK^3 / 2 turned cells, and
#: there are 2 (m + n) / STAT_BLOCK of them: at some tens of nanoseconds a cell of one thread and 10 to 100 microseconds a
#: launch the least total is near 8 to 16, whatever n is. A constant of every column: the equal points' sums follow it
comptime STAT_BLOCK = 16


struct StatPlan(ImplicitlyCopyable, Movable):
    """Where each part of the statistics' float words lies in the one block of them, on every column."""
    var n: Int
    var m: Int
    var w: Int  # rows of the matrix, m + n
    var ld: Int  # its columns, w + 1: the values are the last
    var blocks: Int  # STAT_BLOCK rows each, the last one shorter
    # a point's words
    var delta: Int
    var sigma: Int
    var eps: Int
    var sq: Int
    var logs: Int
    var kept: Int
    var k_delta: Int
    var k_sigma: Int
    var k_eps: Int
    # the sums' parts, the four sums, Q1, Q2, cR and N
    var parts: Int
    var sums: Int
    var q: Int
    var short: Int  # the words of route 0 end here
    # the elimination's: a point's step, a row's product of cosines, diagonal and last cell, a tile's rotations, the matrix
    var step: Int
    var turned: Int
    var diag: Int
    var last: Int
    var turns: Int
    var a: Int
    var words: Int

    @always_inline
    def __init__(out self, n: Int, m: Int):
        self.n = n
        self.m = m
        self.w = m + n
        self.ld = self.w + 1
        self.blocks = (self.w + STAT_BLOCK - 1) // STAT_BLOCK
        self.delta = 0
        self.sigma = n
        self.eps = 2 * n
        self.sq = 3 * n
        self.logs = 4 * n
        self.kept = 5 * n
        self.k_delta = 6 * n
        self.k_sigma = 7 * n
        self.k_eps = 8 * n
        self.parts = 9 * n
        self.sums = self.parts + 4 * stat_parts(n)
        self.q = self.sums + 4
        self.short = self.q + 4
        self.step = self.short
        self.turned = self.step + n
        self.diag = self.turned + self.w
        self.last = self.diag + self.w
        self.turns = self.last + self.w
        self.a = self.turns + (self.blocks + 1) // 2 * STAT_TILE_WORDS
        self.words = self.a + self.w * self.ld


#: the cosine and sine of each rotation of a tile
comptime STAT_TILE_WORDS = 2 * STAT_BLOCK * STAT_BLOCK


@always_inline
def stat_wave_first(t: Int, blocks: Int) -> Int:
    """The first c of wave t = 0 .. 2 blocks - 2, the tiles (b, c) with b + c = t and c <= b <= blocks - 1."""
    return max(0, t - (blocks - 1))


@always_inline
def stat_wave_tiles(t: Int, blocks: Int) -> Int:
    """The tiles of wave t, at most (blocks + 1) // 2."""
    return t // 2 - stat_wave_first(t, blocks) + 1


@always_inline
def stat_wave_width(t: Int, s: StatPlan) -> Int:
    """The columns `stat_sweep_item` is asked for a tile of wave t: those right of its first tile's block (0 or less:
    none)."""
    return s.w - (stat_wave_first(t, s.blocks) + 1) * STAT_BLOCK


@always_inline
def stat_turned(c: Float32, s: Float32, x: Float32, y: Float32) -> Tuple[Float32, Float32]:
    """The cells x of row j and y of row k turned by (c, s)."""
    return (gfma(c, x, gmul(s, y)), gfma(c, y, gmul(-s, x)))


@always_inline
def stat_equal(p: Int, m: Int, merge: Bool, same: IP) -> Bool:
    """Row p is a point equal to an earlier one that is kriged as one with it."""
    return merge and p >= m and same.unsafe_load(p - m) >= Int32(0)


@always_inline
def stat_tile_item(at: Int, wave: Int, s: StatPlan, merge: Bool, same: IP, v: FP):
    """Tile `at` of a wave, (b, c): its rotations, k and then j ascending, into the tile's words, (1, 0) where row j or
    row k is an equal point's; the cells of block c's columns and of the values' column turned by each as it is made; a
    row's cosines multiplied into its `turned` word. In the tile (b, b) every row is complete after its last rotation: its
    diagonal and last cells go into `diag` and `last`."""
    var c0 = stat_wave_first(wave, s.blocks) + at
    var b0 = wave - c0
    var j0 = c0 * STAT_BLOCK
    var j1 = min(j0 + STAT_BLOCK, s.w)
    var k0 = b0 * STAT_BLOCK
    var k1 = min(k0 + STAT_BLOCK, s.w)
    var own = b0 == c0
    var ld = s.ld
    var a = v.unsafe_offset(s.a)
    var turns = v.unsafe_offset(s.turns + at * STAT_TILE_WORDS)
    if merge and not own:
        # block c's rows take the steps of the equal points of the block before b, which every row of b comes after
        for p in range(k0 - STAT_BLOCK, k0):
            if stat_equal(p, s.m, merge, same):
                for j in range(j0, j1):
                    a.unsafe_store(j * ld + s.w, gadd(a.unsafe_load(j * ld + s.w), a.unsafe_load(j * ld + p)))
    for k in range(k0, k1):
        var idle = stat_equal(k, s.m, merge, same)
        var product = v.unsafe_load(s.turned + k)
        for j in range(j0, min(j1, k)):
            var c = Float32(1.0)
            var sn = Float32(0.0)
            if not idle and not stat_equal(j, s.m, merge, same):
                var x = a.unsafe_load(j * ld + j)
                var y = a.unsafe_load(k * ld + j)
                if gabs(y) > gabs(x):
                    var r = gdiv(x, y)
                    sn = gdiv(Float32(1.0), gsqrt(gfma(r, r, Float32(1.0))))
                    c = gmul(sn, r)
                elif x != Float32(0.0):
                    var r = gdiv(y, x)
                    c = gdiv(Float32(1.0), gsqrt(gfma(r, r, Float32(1.0))))
                    sn = gmul(c, r)
                # (x = 0 is a singular leading system: its product is 0 from here on, also where y = 0 leaves nothing to
                # turn)
                product = gmul(product, c) if x != Float32(0.0) else Float32(0.0)
                # from column j on; in (b, b) from the block's first, for the steps of the equal points before j
                for col in range(j0 if merge and own else j, j1 + 1):
                    var q = col if col < j1 else s.w  # the block's columns, then the values'
                    var two = stat_turned(c, sn, a.unsafe_load(j * ld + q), a.unsafe_load(k * ld + q))
                    a.unsafe_store(j * ld + q, two[0])
                    a.unsafe_store(k * ld + q, two[1])
            var slot = 2 * ((k - k0) * STAT_BLOCK + j - j0)
            turns.unsafe_store(slot, c)
            turns.unsafe_store(slot + 1, sn)
        v.unsafe_store(s.turned + k, product)
        if own:
            var end = a.unsafe_load(k * ld + s.w)
            if merge:
                for p in range(k0, k):
                    if stat_equal(p, s.m, merge, same):
                        end = gadd(end, a.unsafe_load(k * ld + p))
            v.unsafe_store(s.diag + k, a.unsafe_load(k * ld + k))
            v.unsafe_store(s.last + k, end)


@always_inline
def stat_sweep_item(t: Int, wave: Int, s: StatPlan, v: FP):
    """Cell t = (tile, column) of a wave: one column right of the tile's block c turned by the tile's rotations in their
    order (the values' column is `stat_tile_item`'s). `stat_wave_width` columns a tile, those of its own block idle."""
    var width = stat_wave_width(wave, s)
    var at = t // width
    var first = stat_wave_first(wave, s.blocks)
    var c0 = first + at
    var j0 = c0 * STAT_BLOCK
    var q = (first + 1) * STAT_BLOCK + t - at * width
    if q < j0 + STAT_BLOCK:
        return
    var k0 = (wave - c0) * STAT_BLOCK
    var a = v.unsafe_offset(s.a + q)
    var turns = v.unsafe_offset(s.turns + at * STAT_TILE_WORDS)
    for k in range(k0, min(k0 + STAT_BLOCK, s.w)):
        var y = a.unsafe_load(k * s.ld)
        for j in range(j0, min(j0 + STAT_BLOCK, k)):
            var slot = 2 * ((k - k0) * STAT_BLOCK + j - j0)
            var two = stat_turned(turns.unsafe_load(slot), turns.unsafe_load(slot + 1), a.unsafe_load(j * s.ld), y)
            a.unsafe_store(j * s.ld, two[0])
            y = two[1]
        a.unsafe_store(k * s.ld, y)


@always_inline
def stat_left_item(i: Int, m: Int, merge: Bool, nugget: Float32, same: IP, turned: FP, diag: FP, last: FP, delta: FP,
                   sigma: FP, status: IP, flags: Int):
    """Point i's delta and sigma from its row (the note above); 0s for the first point, for one equal to an earlier one and
    for a variance that is not above 0. status[i] is 0, or i where the system of the i points before it is singular: a
    product of 0, or equal points without a nugget. With GEO_PSEUDO such a point is left out."""
    delta.unsafe_store(i, Float32(0.0))
    sigma.unsafe_store(i, Float32(0.0))
    status.unsafe_store(i, Int32(0))
    if i == 0 or same.unsafe_load(i) >= Int32(0):
        return
    var p = m + i
    var f = turned.unsafe_load(p)
    var singular = f == Float32(0.0)
    if not merge and nugget == Float32(0.0):
        for j in range(i):
            if same.unsafe_load(j) >= Int32(0):
                singular = True
    if singular:
        if (flags & GEO_PSEUDO) == 0:
            status.unsafe_store(i, Int32(i))
        return
    var ss = gdiv(diag.unsafe_load(p), f)
    if ss > Float32(0.0):
        delta.unsafe_store(i, gdiv(last.unsafe_load(p), f))
        sigma.unsafe_store(i, gsqrt(ss))


@always_inline
def stat_scale_item(i: Int, delta: FP, sigma: FP, eps: FP, sq: FP, logs: FP, kept: FP):
    """epsilon = delta / sigma, its square, log sigma^2 and 1 for a kept point (a kriging variance of at least PyKrige's
    1e-10), 0s for another."""
    var s = sigma.unsafe_load(i)
    if not (gmul(s, s) >= Float32(1.0e-10)):
        sigma.unsafe_store(i, Float32(0.0))
        eps.unsafe_store(i, Float32(0.0))
        sq.unsafe_store(i, Float32(0.0))
        logs.unsafe_store(i, Float32(0.0))
        kept.unsafe_store(i, Float32(0.0))
        return
    var e = gdiv(delta.unsafe_load(i), s)
    eps.unsafe_store(i, e)
    sq.unsafe_store(i, gmul(e, e))
    logs.unsafe_store(i, gmul(Float32(2.0), ftz(identical_log(s))))
    kept.unsafe_store(i, Float32(1.0))


#: points of one part of the statistics' sums: whole groups of `tree_sum`'s leaves
comptime STAT_PART = 1024


@always_inline
def stat_parts(n: Int) -> Int:
    return (n + STAT_PART - 1) // STAT_PART


@always_inline
def stat_part_item(t: Int, eps: FP, sq: FP, logs: FP, kept: FP, n: Int, parts: FP):
    """Cell t = (which, b): part b (STAT_PART points) of one of the four sums over the points: epsilon, epsilon^2,
    log sigma^2, the kept count."""
    var many = stat_parts(n)
    var which = t // many
    var at = (t - which * many) * STAT_PART
    var from_: FP = eps
    if which == 1:
        from_ = sq
    elif which == 2:
        from_ = logs
    elif which == 3:
        from_ = kept
    parts.unsafe_store(t, tree_sum(from_, at, 1, min(STAT_PART, n - at)))


@always_inline
def stat_sum_item(which: Int, parts: FP, n: Int, sums: FP):
    """One of the four sums from its parts, in the tree fold."""
    var many = stat_parts(n)
    sums.unsafe_store(which, tree_sum(parts, which * many, 1, many))


@always_inline
def stat_keep_item(i: Int, n: Int, parts: FP, kept: FP, delta: FP, sigma: FP, eps: FP, k_delta: FP, k_sigma: FP,
                   k_eps: FP):
    """A kept point's delta, sigma and epsilon at its place among the kept ones, in the points' order: the kept counts of
    the parts before its own (`stat_part_item`; whole numbers, exact), then of the points before it in its part."""
    if not (kept.unsafe_load(i) > Float32(0.0)):
        return
    var part = i // STAT_PART
    var counts = 3 * stat_parts(n)
    var at = 0
    for b in range(part):
        at += Int(parts.unsafe_load(counts + b))
    for j in range(part * STAT_PART, i):
        if kept.unsafe_load(j) > Float32(0.0):
            at += 1
    k_delta.unsafe_store(at, delta.unsafe_load(i))
    k_sigma.unsafe_store(at, sigma.unsafe_load(i))
    k_eps.unsafe_store(at, eps.unsafe_load(i))


@always_inline
def stat_finish_item(sums: FP, dst: FP):
    """PyKrige's Q1 = |sum epsilon / (N - 1)|, Q2 = sum epsilon^2 / (N - 1) and cR = Q2 exp(mean log sigma^2) of the N
    kept points, then N: of one point infinities, or NaN where its epsilon is 0; of none 0, 0 and NaN. A NaN is the one
    quiet word on every column (each GPU's 0 / 0 has bits of its own)."""
    var count = sums.unsafe_load(3)
    dst.unsafe_store(3, count)
    if not (count > Float32(0.0)):
        dst.unsafe_store(0, Float32(0.0))
        dst.unsafe_store(1, Float32(0.0))
        dst.unsafe_store(2, gconst(NAN_CANON_BITS))
        return
    var free = gsub(count, Float32(1.0))
    dst.unsafe_store(0, nan_canon_value_f32(gabs(gdiv(sums.unsafe_load(0), free))))
    var q2 = nan_canon_value_f32(gdiv(sums.unsafe_load(1), free))
    dst.unsafe_store(1, q2)
    dst.unsafe_store(2, nan_canon_value_f32(gmul(q2, gexp(gdiv(sums.unsafe_load(2), count)))))


# ================================================================ items: universal kriging's point-log and external drifts


@always_inline
def drift_wells_item(i: Int, pos: FP, m: Int, at: Int, wells: FP, n_wells: Int, fm: FP):
    """PyKrige's 'point_log' columns of row i, from column `at`: -strength log(distance to the well), both in the
    adjusted coordinates; at the well itself the logarithm is taken as -100. wells: (x, y, strength) a row."""
    for q in range(n_wells):
        var dx = gsub(pos.unsafe_load(i * 2), wells.unsafe_load(q * 3))
        var dy = gsub(pos.unsafe_load(i * 2 + 1), wells.unsafe_load(q * 3 + 1))
        var h = gsqrt(gfma(dy, dy, gmul(dx, dx)))
        var lg = Float32(-100.0)
        if h > Float32(0.0):
            lg = ftz(identical_log(h))
        fm.unsafe_store(i * m + at + q, gmul(-wells.unsafe_load(q * 3 + 2), lg))


@always_inline
def axis_cell(v: Float32, axis: FP, count: Int) -> Int:
    """The last index of the increasing axis whose value is at most v; the caller tested v inside the axis."""
    var lo = 0
    var hi = count
    while hi - lo > 1:
        var mid = (lo + hi) // 2
        if axis.unsafe_load(mid) <= v:
            lo = mid
        else:
            hi = mid
    return lo


@always_inline
def drift_external_item(i: Int, raw: FP, m: Int, at: Int, gx: FP, nx: Int, gy: FP, ny: Int, gz: FP, fm: FP, out_of: IP):
    """PyKrige's 'external_Z' column of row i: the grid gz (ny rows by nx) at the point's own coordinates (before the
    anisotropy transform), bilinear between its four nodes, exact on a node or a grid line. out_of[i] is 1, and the
    drift 0, for a point outside the grid."""
    var x = raw.unsafe_load(i * 2)
    var y = raw.unsafe_load(i * 2 + 1)
    if (not (x >= gx.unsafe_load(0)) or not (x <= gx.unsafe_load(nx - 1)) or not (y >= gy.unsafe_load(0))
            or not (y <= gy.unsafe_load(ny - 1))):
        out_of.unsafe_store(i, Int32(1))
        fm.unsafe_store(i * m + at, Float32(0.0))
        return
    out_of.unsafe_store(i, Int32(0))
    var cx = axis_cell(x, gx, nx)
    var cy = axis_cell(y, gy, ny)
    var u = Float32(0.0)
    var v = Float32(0.0)
    var ex = cx
    var ey = cy
    if x > gx.unsafe_load(cx):
        ex = cx + 1
        u = gdiv(gsub(x, gx.unsafe_load(cx)), gsub(gx.unsafe_load(ex), gx.unsafe_load(cx)))
    if y > gy.unsafe_load(cy):
        ey = cy + 1
        v = gdiv(gsub(y, gy.unsafe_load(cy)), gsub(gy.unsafe_load(ey), gy.unsafe_load(cy)))
    var z0 = gz.unsafe_load(cy * nx + cx)
    var z1 = gz.unsafe_load(ey * nx + cx)
    var low = gfma(u, gsub(gz.unsafe_load(cy * nx + ex), z0), z0)
    var high = gfma(u, gsub(gz.unsafe_load(ey * nx + ex), z1), z1)
    fm.unsafe_store(i * m + at, gfma(v, gsub(high, low), low))


# ================================================================ items: bins, model evaluation, the kriging fit's
# experimental variogram (lane cov-nf-d, 2026-12-01: were door or host steps; now one body each, run by a device
# kernel and by the host column)

#: rows of one bounding-box chunk of `standard_bins`
comptime GEO_BINS_CHUNK = 256


@always_inline
def bins_chunk_item(c: Int, pos: FP, n: Int, d: Int, lo: FP, hi: FP):
    """Chunk c (rows c GEO_BINS_CHUNK ..) of the points' bounding box: per axis the smallest and largest coordinate
    into lo[c d + f], hi[c d + f]. Min and max are exact in any order."""
    var r0 = c * GEO_BINS_CHUNK
    var r1 = min(r0 + GEO_BINS_CHUNK, n)
    for f in range(d):
        var mn = pos.unsafe_load(r0 * d + f)
        var mx = mn
        for i in range(r0, r1):
            var v = pos.unsafe_load(i * d + f)
            if v < mn:
                mn = v
            if v > mx:
                mx = v
        lo.unsafe_store(c * d + f, mn)
        hi.unsafe_store(c * d + f, mx)


@always_inline
def bins_finish_item(lo: FP, hi: FP, chunks: Int, d: Int, nb: Int, max_dist: Float32, edges: FP):
    """GSTools' `standard_bins`: nb + 1 edges from 0 to max_dist evenly (the last edge is max_dist itself);
    max_dist < 0 is a third of the diagonal of the bounding box (GSTools 1.5 `diam / 3`; the chunks' extremes folded
    per axis, the squared widths summed over the axes ascending, one correctly rounded division). Lane oracle-G2b,
    2026-12-04: was half the diagonal, which is not GSTools' rule (the oracle fixture found it)."""
    var md = max_dist
    if md < Float32(0.0):
        var diag2 = Float32(0.0)
        for f in range(d):
            var mn = lo.unsafe_load(f)
            var mx = hi.unsafe_load(f)
            for c in range(chunks):
                if lo.unsafe_load(c * d + f) < mn:
                    mn = lo.unsafe_load(c * d + f)
                if hi.unsafe_load(c * d + f) > mx:
                    mx = hi.unsafe_load(c * d + f)
            var w = gsub(mx, mn)
            diag2 = gfma(w, w, diag2)
        md = gdiv(gsqrt(diag2), Float32(3.0))
    var step = gdiv(md, Float32(nb))
    for k in range(nb):
        edges.unsafe_store(k, gmul(step, Float32(k)))
    edges.unsafe_store(nb, md)


# ---------------------------------------------------------------- the kriging input preparation (RUN_PREP)
# Lane nf-leftovers (2026-12-02): PyKrige's anisotropy transform, the drift rows and simple kriging's offset moved
# out of the door's UNPACK (bindings/geostat_door.mojo) into a request of their own, run by the image of the call
# (the host cores, or the device: geostat/device.mojo `prep_device`). The same statements in the same order: the
# words are the ones the door computed.

#: pi / 180 (PyKrige's anisotropy angle is in degrees)
comptime GEO_DEG = Float32(0.017453292519943295)


@always_inline
def centre_finish_item(lo: FP, hi: FP, chunks: Int, d: Int, cxy: FP):
    """PyKrige's anisotropy centre: the middle of the points' bounding box per axis (the chunks' extremes of
    `bins_chunk_item` folded; exact in any order), cx = 0.5 (xmax + xmin), the other axes likewise."""
    for f in range(d):
        var mn = lo.unsafe_load(f)
        var mx = hi.unsafe_load(f)
        for c in range(chunks):
            if lo.unsafe_load(c * d + f) < mn:
                mn = lo.unsafe_load(c * d + f)
            if hi.unsafe_load(c * d + f) > mx:
                mx = hi.unsafe_load(c * d + f)
        cxy.unsafe_store(f, gmul(Float32(0.5), gadd(mx, mn)))


@always_inline
def aniso_item(i: Int, pos: FP, cxy: FP, ca: Float32, sa: Float32, scaling: Float32):
    """PyKrige's `_adjust_for_anisotropy` of point i in two dimensions: about the centre, rotate by -angle (ca, sa:
    its cosine and sine) and stretch the second axis by `scaling`: x' = cos a dx + sin a dy + cx,
    y' = s (cos a dy - sin a dx) + cy."""
    var cx = cxy.unsafe_load(0)
    var cy = cxy.unsafe_load(1)
    var dx = gsub(pos.unsafe_load(i * 2), cx)
    var dy = gsub(pos.unsafe_load(i * 2 + 1), cy)
    var xr = gfma(sa, dy, gmul(ca, dx))
    var yr = gsub(gmul(ca, dy), gmul(sa, dx))
    pos.unsafe_store(i * 2, gadd(xr, cx))
    pos.unsafe_store(i * 2 + 1, gadd(gmul(scaling, yr), cy))


#: the words of a three-dimensional anisotropy: the centre's three, then the matrix's nine by rows
comptime ANISO3_WORDS = 12


def aniso3_matrix(scaling_y: Float32, scaling_z: Float32, angle_x: Float32, angle_y: Float32, angle_z: Float32) -> List[Float32]:
    """The words of a three-dimensional anisotropy, its centre still 0: the matrix diag(1, scaling_y, scaling_z) Rz Ry Rx, each
    R the rotation by minus its angle (degrees) about its axis, x first, as `aniso_item` turns the plane about z. Made once per
    estimator on the host, so every column reads the same nine words."""
    var ax = gmul(angle_x, GEO_DEG)
    var ay = gmul(angle_y, GEO_DEG)
    var az = gmul(angle_z, GEO_DEG)
    var cx = identical_cos(ax)
    var sx = identical_sin(ax)
    var cy = identical_cos(ay)
    var sy = identical_sin(ay)
    var cz = identical_cos(az)
    var sz = identical_sin(az)
    # Ry Rx: the rows (cy, sy sx, -sy cx), (0, cx, sx), (sy, -cy sx, cy cx)
    var u1 = gmul(sy, sx)
    var u2 = -gmul(sy, cx)
    var words: List[Float32] = [
        Float32(0.0), Float32(0.0), Float32(0.0),
        gmul(cz, cy), gfma(cz, u1, gmul(sz, cx)), gfma(cz, u2, gmul(sz, sx)),
        -gmul(scaling_y, gmul(sz, cy)), gmul(scaling_y, gsub(gmul(cz, cx), gmul(sz, u1))),
        gmul(scaling_y, gsub(gmul(cz, sx), gmul(sz, u2))),
        gmul(scaling_z, sy), -gmul(scaling_z, gmul(cy, sx)), gmul(scaling_z, gmul(cy, cx)),
    ]
    return words^


@always_inline
def aniso3_item(i: Int, pos: FP, words: FP):
    """PyKrige's anisotropy adjustment of point i in three dimensions: the matrix of `words` (`aniso3_matrix`) times the point
    less the centre, plus the centre."""
    var dx = gsub(pos.unsafe_load(i * 3), words.unsafe_load(0))
    var dy = gsub(pos.unsafe_load(i * 3 + 1), words.unsafe_load(1))
    var dz = gsub(pos.unsafe_load(i * 3 + 2), words.unsafe_load(2))
    for f in range(3):
        var row = 3 + 3 * f
        var turned = gfma(words.unsafe_load(row + 2), dz, gfma(words.unsafe_load(row + 1), dy, gmul(words.unsafe_load(row), dx)))
        pos.unsafe_store(i * 3 + f, gadd(turned, words.unsafe_load(f)))


@always_inline
def drift_row_item(i: Int, pos: FP, d: Int, m: Int, linear: Int, spec: FP, n_spec: Int, n: Int, fm: FP):
    """Drift row i (m words): the constant 1, then the coordinates (PyKrige's 'regional_linear', on the adjusted
    coordinates) when `linear`, then each specified drift's value at point i (spec: n_spec rows of n words)."""
    fm.unsafe_store(i * m, Float32(1.0))
    var c = 1
    if linear != 0:
        for k in range(d):
            fm.unsafe_store(i * m + c, pos.unsafe_load(i * d + k))
            c += 1
    for s in range(n_spec):
        fm.unsafe_store(i * m + c, spec.unsafe_load(s * n + i))
        c += 1


@always_inline
def offset_item(i: Int, z: FP, offset: Float32):
    """Simple kriging works on z - mean."""
    z.unsafe_store(i, gsub(z.unsafe_load(i), offset))


@always_inline
def eval_item[models: Int](
    i: Int, kind: Int, nu: Int, psill: Float32, rng: Float32, nugget: Float32, which: Int, h: FP, dst: FP):
    """`VariogramModel.variogram` (which 0) or `.covariance` (which 1) at distance h[i]: the semivariance, or the
    covariance with the total sill at h = 0."""
    var hv = h.unsafe_load(i)
    if which == 0:
        dst.unsafe_store(i, model_gamma[models](kind, nu, psill, rng, nugget, hv))
    elif hv == Float32(0.0):
        dst.unsafe_store(i, gadd(psill, nugget))
    else:
        dst.unsafe_store(i, model_cov[models](kind, nu, psill, rng, hv))


@always_inline
def pykrige_edges_item(range2: FP, nlags: Int, edges: FP):
    """PyKrige's experimental-variogram bins: nlags even bins from the smallest to the largest pair distance, the
    last edge 0.001 past it."""
    var dmin = range2.unsafe_load(0)
    var dmax = range2.unsafe_load(1)
    var dd = gdiv(gsub(dmax, dmin), Float32(nlags))
    for k in range(nlags):
        edges.unsafe_store(k, gfma(Float32(k), dd, dmin))
    edges.unsafe_store(nlags, gadd(dmax, Float32(0.001)))


@always_inline
def compact_lags_item(nlags: Int, counts: LP, mean_h: FP, gamma: FP, lags: FP, sv: FP, stat: LP):
    """PyKrige's lags: the mean distance and the semivariance of each bin that holds pairs, in bin order; their
    number into stat[3]."""
    var nl = 0
    for k in range(nlags):
        if counts.unsafe_load(k) > Int64(0):
            lags.unsafe_store(nl, mean_h.unsafe_load(k))
            sv.unsafe_store(nl, gamma.unsafe_load(k))
            nl += 1
    stat.unsafe_store(3, Int64(nl))


@always_inline
def bin_centre(low: Float32, high: Float32) -> Float32:
    """A bin's centre: half the sum of its edges."""
    return gmul(Float32(0.5), gadd(low, high))


@always_inline
def angle_unit_item(g: Int, angles: FP, dirs: FP):
    """The unit vector (cos, sin) of angle g."""
    dirs.unsafe_store(g * 2, identical_cos(angles.unsafe_load(g)))
    dirs.unsafe_store(g * 2 + 1, identical_sin(angles.unsafe_load(g)))


@always_inline
def vector_unit_item(g: Int, given: FP, d: Int, dirs: FP) -> Bool:
    """Direction vector g over its length; False, and nothing written, for a zero one."""
    var nrm2 = Float32(0.0)
    for f in range(d):
        var v = given.unsafe_load(g * d + f)
        nrm2 = gfma(v, v, nrm2)
    if not (nrm2 > Float32(0.0)):
        return False
    var nrm = gsqrt(nrm2)
    for f in range(d):
        dirs.unsafe_store(g * d + f, gdiv(given.unsafe_load(g * d + f), nrm))
    return True
