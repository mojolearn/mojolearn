# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's LAYOUT UNDER A NON-EUCLIDEAN OUTPUT METRIC, THE ONE BODY: the distance and gradient of every served metric, one
vertex of one epoch of the layout and one row of one epoch of a transform's refinement, as cells over typed pointers. The device kernels (umap/output_metric_device.mojo) and the CPU column
(umap/host/output_metric_host.mojo) call these and nothing else, so the two columns run the same statements in the same
order. No device import, no allocation, no state. The metric is a COMPILE-TIME parameter, chosen once per layout: no
edge tests it, and the euclidean layout (umap/optimizer_identical_device.mojo) does not reach this file.

THE LAYOUT. UMAP's objective with q(d) = 1 / (1 + a d^(2b)), d the distance of the embedding's two rows in the named
metric (McInnes, Healy, Melville, "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction", 2018,
section 3.2 and appendix C). One edge's attraction and one negative sample's repulsion move y_v by alpha times

  attraction   2 b (q - 1) / (d + 1e-6) grad      d > 0; nothing at d <= 0, where q is 1
  repulsion    2 gamma b q / (d + 1e-6) grad

with grad the gradient of d in y_v, each coordinate held to [-4, 4] before alpha (umap-learn 0.6.1's generic layout:
its factors, its 1e-6, its clip, its q = 1 at d <= 0). The schedule of the edges, the draws of the negative samples and
the fold are the euclidean layout's (umap/optimizer_identical_device.mojo): one thread a vertex over the epoch's
snapshot, edge order, the edge's move added twice, as the head of (v, u) and as the tail of the mirror edge (u, v),
whose move of y_v is alpha times the clip of the same coefficient times the gradient of d(y_v, y_u) in y_v: the same
call on the same words, so the same number. A draw that is v itself is no other row and is skipped, at every distance
(umap-learn skips it at a distance of 0 or below, the only one most metrics give it).

THE DISTANCES, with e = x - y, x the moved row; gradients by differentiation, a coordinate at a kink (e_i = 0 of an
absolute value) taking 0 and chebyshev's largest coordinate the first of equals:

  manhattan          sum |e_i|                                     sign(e_i)
  chebyshev          max |e_i|                                     sign(e_i) at that coordinate
  minkowski          (sum |e_i|^p)^(1/p) = S^(1/p)                  |e_i|^(p-1) sign(e_i) S^((1-p)/p)
  wminkowski         the same with w_i |e_i|^p                     w_i times it
  seuclidean         sqrt(sum e_i^2 / sigma_i)                     e_i / (1e-6 + d sigma_i)
  mahalanobis        sqrt(e' V e)                                  (V e)_i / (1e-6 + d)
  canberra           sum |e_i| / (|x_i| + |y_i|)                   (sign(e_i) - r_i sign(x_i)) / (|x_i| + |y_i|)
  braycurtis         sum |e_i| / sum |x_i + y_i| = N / D           (sign(e_i) - d sign(x_i + y_i)) / D
  cosine             1 - x.y / (|x| |y|)                           x_i cos / |x|^2 - y_i / (|x| |y|)
  correlation        cosine of the two rows less their means       the same of the centred rows (its mean is 0)
  hellinger          sqrt(1 - sum sqrt(x_i y_i) / sqrt(X Y))       (c / X - y_i / (sqrt(x_i y_i) sqrt(X Y))) / (4 d)
  softmax_hellinger  hellinger of p = softmax(x), softmax(y)       p_i (g_i - sum g p)
  symmetric_kl       (KL(p|q) + KL(q|p)) / 2, p = (x + z) / X      ((log p_i/q_i - q_i/p_i + 1) - KL(p|q)) / (2 X)
  haversine          2 asin sqrt(h) on the unit sphere, x = (polar angle, azimuth):
                     h = sin^2(e_0 / 2) + sin x_0 sin y_0 sin^2(e_1 / 2)
                     (sin cos of e_0 / 2 + cos x_0 sin y_0 sin^2(e_1 / 2), sin x_0 sin y_0 sin cos of e_1 / 2)
                     / (sqrt(h (1 - h)) + 1e-6)
  hyperboloid        arccosh(B), B = s t - x.y, s = sqrt(1 + |x|^2), t = sqrt(1 + |y|^2)
                     (x_i t / s - y_i) / sqrt(B^2 - 1)
  the energies       the negative log density at e_0, e_1 of the sum of two gaussians' covariances: a row is a mean of
                     two coordinates and a variance (3 components), two variances (4), or two variances and an angle
                     (5): `_om_spherical`, `_om_diagonal`, `_om_gaussian`

THE GUARDS are umap-learn's: the 1e-6 beside a distance in a denominator; B = 1 + 1e-8 where the hyperboloid's B is not
above 1; for gaussian_energy the 1e-8 beside det^2 in the derivatives of the variances and the angle, and a determinant
below 1e-32 (diagonal_gaussian_energy: of 0) answered as e_0^2 + e_1^2 with the variances pushed up; 0 for the gradient
of a coordinate whose |x_i| + |y_i| is 0, of a row of norm 0, and of a variance of exactly 0 (sign(0) = 0).
gaussian_energy folds a row's variances to their absolute values and its angle into [-pi / 2, pi / 2] and moves the
folded row (`om_fold`), as umap-learn does.

WHERE umap-learn's GRADIENT IS NOT THE DERIVATIVE OF ITS DISTANCE, this file holds the derivative:
  braycurtis       d = N / D gives d' = (N' - d D') / D with D' = sign(x_i + y_i); umap-learn takes D' as 1, which holds
                   only where x_i + y_i is above 0.
  mahalanobis      (e' V e)' = (V + V') e, so d' = ((V + V') / 2) e / d; umap-learn's V e / d is that only for a
                   symmetric V (umap/output_metric_words.mojo `UmapOutput.even` hands the layout the symmetric part).
  gaussian_energy  the angle that moves is the folded one, whose derivative has no further factor; umap-learn multiplies
                   it by the sign of the cosine before the fold, the factor of the angle as it was.
Every other gradient of its table is the derivative, and the same here. The hyperboloid's is computed another way:
B - 1 as (|e|^2 - (s - t)^2) / 2, which is s t - x.y - 1 without the cancellation that loses near pairs in float32.

ROWS THAT LEAVE A METRIC'S DOMAIN. hellinger of a pair whose products x_i y_i or X Y are negative is 0 with no
gradient, as umap-learn's max(0, NaN) answers: the pair neither attracts nor repels. symmetric_kl of a negative ratio is
the logarithm of a negative number: umap-learn hands back an embedding of NaN, and the fit here refuses it in words
("UMAP returned a non-finite embedding").

ORDER AND BOUNDS. Every float step is a rounded operation of core/pinned_scalar.mojo through checks/numerics.mojo, a
sum over the coordinates in their order from zero. The loops are the vertex's row, the negative samples, and
n_components (at most 32; squared for mahalanobis)."""
from checks.numerics import identical_log1p
from core.haversine_cell import as_asin, as_sin
from core.philox4x32 import philox4x32_10
from core.pinned_scalar import (
    pk_a, pk_abs, pk_cos, pk_exp, pk_fma, pk_log, pk_m, pk_max, pk_min, pk_pow, pk_q, pk_s, pk_sqrt,
)
from core.soft_f64 import sf64_from_int, sf64_mul, sf64_to_int
from umap.layout_cells import umap_clip
from umap.output_metric_words import (
    OM_BRAYCURTIS, OM_CANBERRA, OM_CHEBYSHEV, OM_CORRELATION, OM_COSINE, OM_DIAGONAL_ENERGY, OM_GAUSSIAN_ENERGY,
    OM_HAVERSINE, OM_HELLINGER, OM_HYPERBOLOID, OM_MAHALANOBIS, OM_MANHATTAN, OM_MINKOWSKI, OM_SEUCLIDEAN,
    OM_SOFTMAX_HELLINGER, OM_SPHERICAL_ENERGY, OM_SYMMETRIC_KL, OM_WMINKOWSKI,
)
from umap.transform_rows import (
    TR_F32P, TR_GOLDEN, TR_GRADIENT, TR_OK, TR_REFINE_DISTANCE, TR_U32P, TR_U64P, tr_draw, tr_finite,
)

comptime OM_F32P = MutPointer[Float32, MutAnyOrigin]
comptime OM_U32P = MutPointer[UInt32, MutAnyOrigin]
#: the widest embedding row a vertex holds (umap/params.mojo UMAP_MAX_COMPONENTS)
comptime OM_WIDTH = 32
#: the number umap-learn adds to a distance before it divides by it
comptime OM_EPSILON = Float32(1.0e-6)
#: log(2 pi), the energies' constant
comptime OM_LOG_2PI = Float32(1.8378770664093453)
#: the hyperboloid's B - 1 where B is not above 1, and the number beside a squared determinant (umap-learn's 1e-8 both)
comptime OM_LEAST_BEND = Float32(1.0e-8)
comptime OM_DET_EPSILON = Float32(1.0e-8)
#: the least determinant of a gaussian's covariance
comptime OM_LEAST_DET = Float32(1.0e-32)


@always_inline
def _sign(v: Float32) -> Float32:
    """-1, 0 or 1."""
    if v > Float32(0.0):
        return Float32(1.0)
    if v < Float32(0.0):
        return Float32(-1.0)
    return Float32(0.0)


@always_inline
def om_fold[METRIC: Int](mut x: Array[Float32, OM_WIDTH]):
    """The moved row as gaussian_energy reads it: its variances' absolute values, its angle folded by the arcsine of its
    sine. Nothing for every other metric. A second fold changes nothing."""
    comptime if METRIC == OM_GAUSSIAN_ENERGY:
        x[2] = pk_abs(x[2])
        x[3] = pk_abs(x[3])
        x[4] = as_asin(as_sin(x[4]))


@always_inline
def _om_power[WEIGHTED: Bool](x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH], width: Int, p: Float32,
                              root: Float32, slope: Float32, vals: OM_F32P,
                              mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """minkowski and (WEIGHTED, `vals` the weights) wminkowski."""
    var total = Float32(0.0)
    for c in range(width):
        var t = pk_abs(pk_s(x[c], y[c]))
        if t > Float32(0.0):
            var raised = pk_pow(t, p)
            comptime if WEIGHTED:
                raised = pk_m(vals.unsafe_load(c), raised)
            total = pk_a(total, raised)
    if total == Float32(0.0):
        for c in range(width):
            g[c] = Float32(0.0)
        return Float32(0.0)
    var scale = pk_pow(total, slope)
    var less = pk_s(p, Float32(1.0))
    for c in range(width):
        var e = pk_s(x[c], y[c])
        var held = Float32(0.0)
        if e != Float32(0.0):
            held = pk_m(pk_m(pk_pow(pk_abs(e), less), scale), _sign(e))
            comptime if WEIGHTED:
                held = pk_m(vals.unsafe_load(c), held)
        g[c] = held
    return pk_pow(total, root)


@always_inline
def _om_angle[CENTRED: Bool](x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH], width: Int,
                             mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """cosine and (CENTRED) correlation: 0 between two zero rows, 1 with one, no gradient either way."""
    var mx = Float32(0.0)
    var my = Float32(0.0)
    comptime if CENTRED:
        for c in range(width):
            mx = pk_a(mx, x[c])
            my = pk_a(my, y[c])
        mx = pk_q(mx, Float32(width))
        my = pk_q(my, Float32(width))
    var dot = Float32(0.0)
    var nx = Float32(0.0)
    var ny = Float32(0.0)
    for c in range(width):
        var cx = pk_s(x[c], mx)
        var cy = pk_s(y[c], my)
        dot = pk_fma(cx, cy, dot)
        nx = pk_fma(cx, cx, nx)
        ny = pk_fma(cy, cy, ny)
    if nx == Float32(0.0) or ny == Float32(0.0):
        for c in range(width):
            g[c] = Float32(0.0)
        return Float32(0.0) if nx == ny else Float32(1.0)
    var norms = pk_m(pk_sqrt(nx), pk_sqrt(ny))
    var cosine = pk_q(dot, norms)
    var along = pk_q(cosine, nx)
    for c in range(width):
        g[c] = pk_s(pk_m(pk_s(x[c], mx), along), pk_q(pk_s(y[c], my), norms))
    return pk_max(Float32(0.0), pk_s(Float32(1.0), cosine))


@always_inline
def _om_hellinger(x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH], width: Int,
                  mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """hellinger: 0 between two rows of sum 0, 1 with one, no gradient there, at distance 0, or for a pair with a
    negative product under a root (module note ROWS THAT LEAVE A METRIC'S DOMAIN)."""
    var r = Float32(0.0)
    var lx = Float32(0.0)
    var ly = Float32(0.0)
    var outside = False
    for c in range(width):
        var both = pk_m(x[c], y[c])
        if both < Float32(0.0):
            outside = True
        else:
            r = pk_a(r, pk_sqrt(both))
        lx = pk_a(lx, x[c])
        ly = pk_a(ly, y[c])
        g[c] = Float32(0.0)
    if lx == Float32(0.0) or ly == Float32(0.0):
        return Float32(0.0) if lx == ly else Float32(1.0)
    var sums = pk_m(lx, ly)
    if outside or not (sums > Float32(0.0)):
        return Float32(0.0)
    var norms = pk_sqrt(sums)
    var shared = pk_q(r, norms)
    var d = pk_sqrt(pk_max(Float32(0.0), pk_s(Float32(1.0), shared)))
    if d == Float32(0.0):
        return d
    var level = pk_q(shared, lx)
    var four_d = pk_m(Float32(4.0), d)
    for c in range(width):
        var t = pk_sqrt(pk_m(x[c], y[c]))
        var pull = Float32(0.0)
        if x[c] > Float32(0.0) and t > Float32(0.0):
            pull = pk_q(y[c], pk_m(t, norms))
        g[c] = pk_q(pk_s(level, pull), four_d)
    return d


@always_inline
def _om_softmax(z: Array[Float32, OM_WIDTH], width: Int, mut p: Array[Float32, OM_WIDTH]):
    """softmax(z), the largest coordinate taken off first (so the sum is at least 1)."""
    var top = z[0]
    for c in range(1, width):
        top = pk_max(top, z[c])
    var total = Float32(0.0)
    for c in range(width):
        p[c] = pk_exp(pk_s(z[c], top))
        total = pk_a(total, p[c])
    for c in range(width):
        p[c] = pk_q(p[c], total)


@always_inline
def _om_symmetric_kl(x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH], width: Int, z: Float32,
                     mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """symmetric_kl of the two rows, z added to every coordinate and each row divided by its sum."""
    var xs = Float32(0.0)
    var ys = Float32(0.0)
    for c in range(width):
        xs = pk_a(xs, pk_a(x[c], z))
        ys = pk_a(ys, pk_a(y[c], z))
    var forth = Float32(0.0)
    var back = Float32(0.0)
    for c in range(width):
        var p = pk_q(pk_a(x[c], z), xs)
        var q = pk_q(pk_a(y[c], z), ys)
        var bend = pk_log(pk_q(p, q))
        forth = pk_fma(p, bend, forth)
        back = pk_fma(q, -bend, back)
        g[c] = pk_a(pk_s(bend, pk_q(q, p)), Float32(1.0))
    for c in range(width):
        g[c] = pk_q(pk_s(g[c], forth), pk_m(Float32(2.0), xs))
    return pk_m(Float32(0.5), pk_a(forth, back))


@always_inline
def _om_haversine(x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH],
                  mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """haversine (module note): h is (1 - cos of the angle between the two points) / 2, in [0, 1] but for rounding."""
    var half0 = pk_m(Float32(0.5), pk_s(x[0], y[0]))
    var half1 = pk_m(Float32(0.5), pk_s(x[1], y[1]))
    var s0 = as_sin(half0)
    var s1 = as_sin(half1)
    var sy = as_sin(y[0])
    var both = pk_m(as_sin(x[0]), sy)
    var s1s1 = pk_m(s1, s1)
    var h = pk_min(Float32(1.0), pk_max(Float32(0.0), pk_fma(s0, s0, pk_m(both, s1s1))))
    var under = pk_a(pk_m(pk_sqrt(pk_s(Float32(1.0), h)), pk_sqrt(h)), OM_EPSILON)
    g[0] = pk_q(pk_fma(s0, pk_cos(half0), pk_m(pk_m(pk_cos(x[0]), sy), s1s1)), under)
    g[1] = pk_q(pk_m(both, pk_m(s1, pk_cos(half1))), under)
    return pk_m(Float32(2.0), as_asin(pk_sqrt(h)))


@always_inline
def _om_hyperboloid(x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH], width: Int,
                    mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """hyperboloid: with u = s - t = (|x|^2 - |y|^2) / (s + t), B - 1 = (|e|^2 - u^2) / 2 (s^2 + t^2 = 2 + |x|^2 +
    |y|^2), arccosh(1 + m) = log1p(m + sqrt(m (m + 2))) and x_i t / s - y_i = e_i - x_i u / s."""
    var nx = Float32(0.0)
    var ny = Float32(0.0)
    var ee = Float32(0.0)
    for c in range(width):
        nx = pk_fma(x[c], x[c], nx)
        ny = pk_fma(y[c], y[c], ny)
        var e = pk_s(x[c], y[c])
        ee = pk_fma(e, e, ee)
    var s = pk_sqrt(pk_a(Float32(1.0), nx))
    var t = pk_sqrt(pk_a(Float32(1.0), ny))
    var u = pk_q(pk_s(nx, ny), pk_a(s, t))
    var m = pk_m(Float32(0.5), pk_s(ee, pk_m(u, u)))
    if m <= Float32(0.0):
        m = OM_LEAST_BEND
    var root = pk_sqrt(pk_m(m, pk_a(m, Float32(2.0))))
    var lean = pk_q(u, s)
    for c in range(width):
        g[c] = pk_q(pk_s(pk_s(x[c], y[c]), pk_m(x[c], lean)), root)
    return identical_log1p(pk_a(m, root))


@always_inline
def _om_spherical(x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH],
                  mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """spherical_gaussian_energy: with v = |x_2| + |y_2| and m = e_0^2 + e_1^2, m / (2 v) + log v + log 2 pi. Two rows of
    variance 0: m, the variance pushed up, as the two wider energies answer a singular covariance (umap-learn divides by
    the 0 here)."""
    var e0 = pk_s(x[0], y[0])
    var e1 = pk_s(x[1], y[1])
    var m = pk_fma(e0, e0, pk_m(e1, e1))
    var v = pk_a(pk_abs(x[2]), pk_abs(y[2]))
    if v == Float32(0.0):
        g[0] = Float32(0.0)
        g[1] = Float32(0.0)
        g[2] = Float32(1.0)
        return m
    var ratio = pk_q(pk_m(Float32(0.5), m), v)
    g[0] = pk_q(e0, v)
    g[1] = pk_q(e1, v)
    g[2] = pk_m(_sign(x[2]), pk_q(pk_s(Float32(1.0), ratio), v))
    return pk_a(pk_a(ratio, pk_log(v)), OM_LOG_2PI)


@always_inline
def _om_diagonal(x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH],
                 mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """diagonal_gaussian_energy: with v = |x_2| + |y_2| and w = |x_3| + |y_3|,
    (e_0^2 / v + e_1^2 / w + log v + log w) / 2 + log 2 pi."""
    var e0 = pk_s(x[0], y[0])
    var e1 = pk_s(x[1], y[1])
    var v = pk_a(pk_abs(x[2]), pk_abs(y[2]))
    var w = pk_a(pk_abs(x[3]), pk_abs(y[3]))
    if v == Float32(0.0) or w == Float32(0.0):
        g[0] = Float32(0.0)
        g[1] = Float32(0.0)
        g[2] = Float32(1.0)
        g[3] = Float32(1.0)
        return pk_fma(e0, e0, pk_m(e1, e1))
    g[0] = pk_q(e0, v)
    g[1] = pk_q(e1, w)
    var rv = pk_m(e0, g[0])
    var rw = pk_m(e1, g[1])
    g[2] = pk_m(_sign(x[2]), pk_q(pk_m(Float32(0.5), pk_s(Float32(1.0), rv)), v))
    g[3] = pk_m(_sign(x[3]), pk_q(pk_m(Float32(0.5), pk_s(Float32(1.0), rw)), w))
    var logs = pk_a(pk_log(v), pk_log(w))
    return pk_a(pk_m(Float32(0.5), pk_a(pk_a(rv, rw), logs)), OM_LOG_2PI)


@always_inline
def _om_turned(e00: Float32, e01: Float32, e11: Float32, s11: Float32, s12: Float32, s22: Float32, m: Float32,
               det: Float32, d11: Float32, d12: Float32, d22: Float32) -> Float32:
    """The derivative of m / det + log det when the covariance (s11, s12, s22) moves by (d11, d12, d22):
    (m' det - m det') / (det^2 + 1e-8) + det' / det. `e00`, `e01`, `e11`: the products of e_0 and e_1."""
    var dm = pk_a(pk_s(pk_m(d22, e00), pk_m(pk_m(Float32(2.0), d12), e01)), pk_m(d11, e11))
    var ddet = pk_s(pk_a(pk_m(d11, s22), pk_m(s11, d22)), pk_m(pk_m(Float32(2.0), s12), d12))
    return pk_a(pk_q(pk_s(pk_m(dm, det), pk_m(m, ddet)), pk_fma(det, det, OM_DET_EPSILON)), pk_q(ddet, det))


@always_inline
def _om_gaussian(x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH],
                 mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """gaussian_energy, x folded (`om_fold`), y read as folded: the covariance of a row is its variances |y_2|, |y_3|
    turned by its angle y_4 folded into [-pi / 2, pi / 2] (the arcsine of the sine: the sine as it is, the cosine's
    absolute value); S the sum of the two rows' covariances, m / det S + log det S + log 2 pi with
    m = S_22 e_0^2 - 2 S_12 e_0 e_1 + S_11 e_1^2. A determinant below 1e-32: e_0^2 + e_1^2, the variances pushed up."""
    var e0 = pk_s(x[0], y[0])
    var e1 = pk_s(x[1], y[1])
    var e00 = pk_m(e0, e0)
    var e01 = pk_m(e0, e1)
    var e11 = pk_m(e1, e1)
    var xw = x[2]
    var xh = x[3]
    var yw = pk_abs(y[2])
    var yh = pk_abs(y[3])
    var xs = as_sin(x[4])
    var xc = pk_abs(pk_cos(x[4]))  # (the cosine of the rounded pi / 2 is a little below 0)
    var ys = as_sin(y[4])
    var yc = pk_abs(pk_cos(y[4]))
    var xcc = pk_m(xc, xc)
    var xss = pk_m(xs, xs)
    var xsc = pk_m(xs, xc)
    var ycc = pk_m(yc, yc)
    var yss = pk_m(ys, ys)
    var s11 = pk_a(pk_fma(xw, xcc, pk_m(xh, xss)), pk_fma(yw, ycc, pk_m(yh, yss)))
    var s12 = pk_a(pk_m(pk_s(xw, xh), xsc), pk_m(pk_s(yw, yh), pk_m(ys, yc)))
    var s22 = pk_a(pk_fma(xw, xss, pk_m(xh, xcc)), pk_fma(yw, yss, pk_m(yh, ycc)))
    var det = pk_abs(pk_s(pk_m(s11, s22), pk_m(s12, s12)))
    if det < OM_LEAST_DET:
        g[0] = Float32(0.0)
        g[1] = Float32(0.0)
        g[2] = Float32(1.0)
        g[3] = Float32(1.0)
        g[4] = Float32(0.0)
        return pk_a(e00, e11)
    var m = pk_a(pk_s(pk_m(s22, e00), pk_m(pk_m(Float32(2.0), s12), e01)), pk_m(s11, e11))
    g[0] = pk_q(pk_m(Float32(2.0), pk_s(pk_m(s22, e0), pk_m(s12, e1))), det)
    g[1] = pk_q(pk_m(Float32(2.0), pk_s(pk_m(s11, e1), pk_m(s12, e0))), det)
    var turn = pk_m(pk_s(xw, xh), pk_m(Float32(2.0), xsc))
    g[2] = _om_turned(e00, e01, e11, s11, s12, s22, m, det, xcc, xsc, xss)
    g[3] = _om_turned(e00, e01, e11, s11, s12, s22, m, det, xss, -xsc, xcc)
    g[4] = _om_turned(e00, e01, e11, s11, s12, s22, m, det, -turn, pk_m(pk_s(xw, xh), pk_s(xcc, xss)), turn)
    return pk_a(pk_a(pk_q(m, det), pk_log(det)), OM_LOG_2PI)


@always_inline
def om_pair[METRIC: Int](x: Array[Float32, OM_WIDTH], y: Array[Float32, OM_WIDTH], width: Int, arg: Float32,
                         root: Float32, slope: Float32, vals: OM_F32P,
                         mut g: Array[Float32, OM_WIDTH]) -> Float32:
    """THE DISTANCE of the rows x (folded: `om_fold`) and y (`width` coordinates) under METRIC, and its gradient in x
    into g (module note). `arg`, `root`, `slope`, `vals`: umap/output_metric_words.mojo `UmapOutput`."""
    var d = Float32(0.0)
    comptime if METRIC == OM_MANHATTAN:
        for c in range(width):
            var e = pk_s(x[c], y[c])
            d = pk_a(d, pk_abs(e))
            g[c] = _sign(e)
    elif METRIC == OM_CHEBYSHEV:
        var at = 0
        for c in range(width):
            var t = pk_abs(pk_s(x[c], y[c]))
            g[c] = Float32(0.0)
            if t > d:
                d = t
                at = c
        g[at] = _sign(pk_s(x[at], y[at]))
    elif METRIC == OM_MINKOWSKI:
        d = _om_power[False](x, y, width, arg, root, slope, vals, g)
    elif METRIC == OM_WMINKOWSKI:
        d = _om_power[True](x, y, width, arg, root, slope, vals, g)
    elif METRIC == OM_SEUCLIDEAN:
        for c in range(width):
            var e = pk_s(x[c], y[c])
            d = pk_a(d, pk_q(pk_m(e, e), vals.unsafe_load(c)))
        d = pk_sqrt(d)
        for c in range(width):
            g[c] = pk_q(pk_s(x[c], y[c]), pk_fma(d, vals.unsafe_load(c), OM_EPSILON))
    elif METRIC == OM_MAHALANOBIS:
        for i in range(width):
            var t = Float32(0.0)
            for j in range(width):  # one row of the matrix
                t = pk_fma(vals.unsafe_load(i * width + j), pk_s(x[j], y[j]), t)
            g[i] = t
            d = pk_fma(t, pk_s(x[i], y[i]), d)
        d = pk_sqrt(d)
        var under = pk_a(OM_EPSILON, d)
        for c in range(width):
            g[c] = pk_q(g[c], under)
    elif METRIC == OM_CANBERRA:
        for c in range(width):
            var e = pk_s(x[c], y[c])
            var under = pk_a(pk_abs(x[c]), pk_abs(y[c]))
            g[c] = Float32(0.0)
            if under > Float32(0.0):
                var r = pk_q(pk_abs(e), under)
                d = pk_a(d, r)
                g[c] = pk_q(pk_s(_sign(e), pk_m(r, _sign(x[c]))), under)
    elif METRIC == OM_BRAYCURTIS:
        var over = Float32(0.0)
        var under = Float32(0.0)
        for c in range(width):
            over = pk_a(over, pk_abs(pk_s(x[c], y[c])))
            under = pk_a(under, pk_abs(pk_a(x[c], y[c])))
            g[c] = Float32(0.0)
        if under > Float32(0.0):
            d = pk_q(over, under)
            for c in range(width):
                g[c] = pk_q(pk_s(_sign(pk_s(x[c], y[c])), pk_m(d, _sign(pk_a(x[c], y[c])))), under)
    elif METRIC == OM_COSINE:
        d = _om_angle[False](x, y, width, g)
    elif METRIC == OM_CORRELATION:
        d = _om_angle[True](x, y, width, g)
    elif METRIC == OM_HELLINGER:
        d = _om_hellinger(x, y, width, g)
    elif METRIC == OM_SOFTMAX_HELLINGER:
        var p = Array[Float32, OM_WIDTH](fill=Float32(0.0))
        var q = Array[Float32, OM_WIDTH](fill=Float32(0.0))
        _om_softmax(x, width, p)
        _om_softmax(y, width, q)
        d = _om_hellinger(p, q, width, g)
        var dot = Float32(0.0)
        for c in range(width):
            dot = pk_fma(g[c], p[c], dot)
        for c in range(width):
            g[c] = pk_m(p[c], pk_s(g[c], dot))
    elif METRIC == OM_HAVERSINE:
        d = _om_haversine(x, y, g)
    elif METRIC == OM_SYMMETRIC_KL:
        d = _om_symmetric_kl(x, y, width, arg, g)
    elif METRIC == OM_SPHERICAL_ENERGY:
        d = _om_spherical(x, y, g)
    elif METRIC == OM_DIAGONAL_ENERGY:
        d = _om_diagonal(x, y, g)
    elif METRIC == OM_GAUSSIAN_ENERGY:
        d = _om_gaussian(x, y, g)
    else:
        comptime assert METRIC == OM_HYPERBOLOID, "umap output metric: no such code"
        d = _om_hyperboloid(x, y, width, g)
    return d


@always_inline
def om_attraction(d: Float32, a: Float32, two_b: Float32) -> Float32:
    """2 b (q - 1) / (d + 1e-6), 0 at d <= 0. 1 - q is a d^(2b) q, or 1 - q itself once a d^(2b) passes 1 (the product
    of an overflowed power and a q of 0 is no number)."""
    if not (d > Float32(0.0)):
        return Float32(0.0)
    var bend = pk_m(a, pk_pow(d, two_b))
    var q = pk_q(Float32(1.0), pk_a(Float32(1.0), bend))
    var lost = pk_m(bend, q)
    if bend > Float32(1.0):
        lost = pk_s(Float32(1.0), q)
    return -pk_q(pk_m(two_b, lost), pk_a(d, OM_EPSILON))


@always_inline
def om_repulsion(d: Float32, a: Float32, two_b: Float32, push: Float32) -> Float32:
    """`push` q / (d + 1e-6), push = 2 gamma b, q = 1 at d <= 0 (an energy may be negative); 0 at d = -1e-6 exactly."""
    var q = Float32(1.0)
    if d > Float32(0.0):
        q = pk_q(Float32(1.0), pk_a(Float32(1.0), pk_m(a, pk_pow(d, two_b))))
    var under = pk_a(d, OM_EPSILON)
    if under == Float32(0.0):
        return Float32(0.0)
    return pk_q(pk_m(push, q), under)


@always_inline
def om_epoch_vertex[METRIC: Int](source: OM_F32P, offsets: OM_U32P, tails: OM_U32P, scaled: OM_F32P,
                                 destination: OM_F32P, vals: OM_F32P, v: Int, n: Int, width: Int, epoch: Int,
                                 alpha: Float32, rate: Int, two_b: Float32, push: Float32, a: Float32, arg: Float32,
                                 root: Float32, slope: Float32, seed: UInt64):
    """ONE VERTEX OF ONE EPOCH (module note THE LAYOUT): reads the snapshot `source`, writes destination's row v only.
    The eligibility of an edge and the counter and key of a draw are
    umap/optimizer_identical_device.mojo `umap_identical_epoch_kernel`'s."""
    var epoch_f = Float32(epoch)
    var next_f = Float32(epoch + 1)
    var epoch_u = UInt32(epoch)
    var n_u = UInt32(n)
    var key = SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0xFFFFFFFF))
    var x = Array[Float32, OM_WIDTH](fill=Float32(0.0))
    var y = Array[Float32, OM_WIDTH](fill=Float32(0.0))
    var g = Array[Float32, OM_WIDTH](fill=Float32(0.0))
    var acc = Array[Float32, OM_WIDTH](fill=Float32(0.0))
    for c in range(width):
        x[c] = source.unsafe_load(v * width + c)
    om_fold[METRIC](x)
    for e in range(Int(offsets.unsafe_load(v)), Int(offsets.unsafe_load(v + 1))):  # v's row, in edge order
        var s = scaled.unsafe_load(e)
        if Int(next_f * s) <= Int(epoch_f * s):
            continue
        # slot 0 the edge's own end, then the negative samples: one call of the metric's body in the kernel
        var draw = SIMD[DType.uint32, 4](0)
        var tail = Int(tails.unsafe_load(e))
        for slot in range(rate + 1):
            var other = tail
            if slot > 0:
                var j = slot - 1
                var lane = j & 3
                if lane == 0:
                    draw = philox4x32_10(
                        SIMD[DType.uint32, 4](UInt32(e & 0xFFFFFFFF), UInt32((e >> 32) & 0xFFFFFFFF), epoch_u,
                                              UInt32(j >> 2)),
                        key,
                    )
                other = Int(draw[lane] % n_u)
                if other == v:
                    continue
            for c in range(width):
                y[c] = source.unsafe_load(other * width + c)
            var d = om_pair[METRIC](x, y, width, arg, root, slope, vals, g)
            var coeff = om_attraction(d, a, two_b) if slot == 0 else om_repulsion(d, a, two_b, push)
            for c in range(width):
                var step = pk_m(alpha, umap_clip(pk_m(coeff, g[c])))
                acc[c] = pk_a(acc[c], step)
                if slot == 0:
                    acc[c] = pk_a(acc[c], step)  # the mirror edge's tail move
    for c in range(width):
        destination.unsafe_store(v * width + c, pk_a(x[c], acc[c]))


@always_inline
def om_refine_row[METRIC: Int](rp: TR_F32P, ep: TR_F32P, ip: TR_U32P, sp: TR_U64P, key: UInt64, vals: OM_F32P,
                               row: Int, k: Int, comps: Int, n_train: Int, epoch: Int, draw_epoch: Int,
                               alpha: Float32, rate: Int, two_b: Float32, push: Float32, a: Float32, arg: Float32,
                               root: Float32, slope: Float32, seed: UInt64) -> Int:
    """ONE EPOCH OF ONE ROW OF A TRANSFORM under METRIC, in place in `rp` (umap/transform_rows.mojo
    `tr_row_refine_epoch`'s schedule and draws, `tr_draw`): each due edge attracts, then its draws repel, the training
    rows still, every move from the row as it stands. TR_OK or the refusal's code."""
    var base = row * k
    var now = sf64_from_int(epoch)
    var nxt = sf64_from_int(epoch + 1)
    var x = Array[Float32, OM_WIDTH](fill=Float32(0.0))
    var y = Array[Float32, OM_WIDTH](fill=Float32(0.0))
    var g = Array[Float32, OM_WIDTH](fill=Float32(0.0))
    for c in range(comps):
        x[c] = rp.unsafe_load(row * comps + c)
    for j in range(k):  # the row's neighbours
        var s = sp.unsafe_load(base + j)
        if sf64_to_int(sf64_mul(nxt, s)) <= sf64_to_int(sf64_mul(now, s)):
            continue
        var edge_key = key ^ (UInt64(j) * TR_GOLDEN)
        var tail = Int(ip.unsafe_load(base + j))
        for slot in range(rate + 1):
            var other = tail
            if slot > 0:
                other = tr_draw(seed, draw_epoch, edge_key, slot, n_train)
            for c in range(comps):
                y[c] = ep.unsafe_load(other * comps + c)
            om_fold[METRIC](x)  # (the row has moved since the last pair)
            var d = om_pair[METRIC](x, y, comps, arg, root, slope, vals, g)
            if not tr_finite(d):
                return TR_REFINE_DISTANCE
            var coeff = om_attraction(d, a, two_b) if slot == 0 else om_repulsion(d, a, two_b, push)
            if not tr_finite(coeff):
                return TR_GRADIENT
            for c in range(comps):
                x[c] = pk_fma(alpha, umap_clip(pk_m(coeff, g[c])), x[c])
    for c in range(comps):
        rp.unsafe_store(row * comps + c, x[c])
    return TR_OK
