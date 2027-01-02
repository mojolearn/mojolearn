# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR FITS (lane w1293, 2026-12-31): the modes, eigenvalues and amplitudes of the best linear map from each snapshot to the
one after it, Y ~ A X (Schmid 2010; Tu et al. 2014), of real or complex snapshots, a column a time. One body for every fit that is
this one with a step more or less:

  the snapshots   as they are; under one another with d - 1 later ones (a delay embedding: Le Clainche and Vega 2017, HankelDMD), of
                  which the first block of each mode is answered; first written in their own leading singular vectors (HODMD)
  tlsq_rank       X and Y projected on the leading right singular vectors of X above Y (Hemati et al. 2017)
  compression     the operator is found from C X and C Y, C of a few rows, and the modes from Y itself (Brunton et al. 2015,
                  Erichson et al. 2016); or all is found from Q^H X, Q an orthonormal basis of X's range by a random sketch, and the
                  modes turned back by Q (Erichson et al. 2019)
  the operator    X = U S V^H to the rank asked for; A~ = U^H Y V S^-1, S replaced by (S^2 + tikhonov |X|) / S where that is asked for
  forward and     B~ = U^H X (U^H Y)^+ maps back; the eigenvalues are the roots of those of A~ B~^-1, each the one nearest what A~
  backward        does along its own eigenvector (Dawson et al. 2016: a root of a matrix has a sign an eigenvalue; the principal one
                  would turn a mode that moves more than a quarter turn a step), so noise that shrinks both cancels
  the optimal     A of rank r least in |Y - A X| itself (Heas and Herzet 2022): P P^H Y X^+ with P the leading left singular vectors of
  one             Y V V^H; its eigenvectors are P w of the small matrix P^H Y X^+ P
  modes           U w, or (exact) Y V S^-1 w; w scaled by a balancing of A~ where rescale_mode asks for one
  amplitudes      dmd/steps.mojo

The work of a fit lies on one kit; the host reads the singular values and the eigenvalues. CARE: once a call; the loops are over
the blocks of an embedding and the modes. No state."""
from checks.numerics import pinned_mul_f64
from core.d64_words import dsqrt64
from decomposition.eig_general_cells import CF
from decomposition.planar_kit import KitPair, MxIntPtr, mx_above, mx_adjoint, mx_cols, mx_mul, mx_solve
from decomposition.tri_wave_cells import tw_csqrt
from decomposition.tri_wave_run import Planar
from dmd.cells import DM_GRID, DM_TIMES, dm_powers
from dmd.steps import (
    DmEigen, DmFactors, DmPenalty, dm_arranged, dm_by, dm_eigen, dm_each, dm_finite, dm_form, dm_joined, dm_least, dm_numbers, dm_over, dm_rank,
    dm_refused, dm_size, dm_solved, dm_sparse, dm_square, dm_sums, dm_svd,
)
from interpolative.decompose import IP_NORMAL, IP_UNIFORM, ip_draws, ip_pairs, ip_qr, ip_rows
from x_decomp.cells import OP_GTS, OP_SCALE, OP_SQ, OP_SQRT
from x_decomp.linalg_ops_kit_run import I32_MAX, LinKit, OP_ADDS, OP_DIV, OP_MUL, OP_RECIP

#: how the snapshots are compressed
comptime DM_WHOLE = 0
comptime DM_UNIFORM = 1
comptime DM_NORMAL = 2
comptime DM_SAMPLE = 3
comptime DM_GIVEN = 4
comptime DM_RANDOMIZED = 5
comptime DM_SKETCH_GIVEN = 6  # (the request's word alone: DM_RANDOMIZED by the caller's test_matrix)
comptime DM_THIN = 7  # 'sparse'
#: how the amplitudes are found
comptime DM_FIRST = 0
comptime DM_OPTIMAL = 1
comptime DM_AT = 2
comptime DM_SPARSE = 3
#: the order of the modes
comptime DM_AS_FOUND = 0
comptime DM_BY_SIZE = 1
comptime DM_BY_REAL = 2
#: rescale_mode
comptime DM_UNSCALED = 0
comptime DM_AUTO = 1
comptime DM_FACTORS = 2

comptime _COMPRESS_STREAM = 122
comptime _RANGE_STREAM = 123


struct DmAsk(Movable):
    """One fit's settings, as the entry read them."""
    var who: String
    var svd_rank: Float64
    var tlsq_rank: Int
    var exact: Bool
    var amplitudes: Int
    var at: Int
    var taken_back: Bool  # DM_AT: the amplitudes of snapshot `at` as those of the first time (a window of dmd/levels.mojo)
    var rescale: Int
    var factors: List[Float64]
    var both_ways: Bool
    var order: Int
    var tikhonov: Float64
    var delays: Int
    var reduce: Bool
    var reduce_rank: Float64
    var compress: Int
    var compressor: Int  # the kit matrix of DM_GIVEN, or W (n, l) of a DM_RANDOMIZED whose caller gave it; -1: none given
    var seed: UInt64
    var oversampling: Int
    var power_iters: Int
    var optimal: Bool
    var penalty: DmPenalty

    def __init__(out self, who: String):
        self.who = who.copy()
        self.svd_rank = 0.0
        self.tlsq_rank = 0
        self.exact = False
        self.amplitudes = DM_FIRST
        self.at = 0
        self.taken_back = False
        self.rescale = DM_UNSCALED
        self.factors = List[Float64]()
        self.both_ways = False
        self.order = DM_AS_FOUND
        self.tikhonov = 0.0
        self.delays = 1
        self.reduce = False
        self.reduce_rank = -1.0
        self.compress = DM_WHOLE
        self.compressor = -1
        self.seed = UInt64(0)
        self.oversampling = 10
        self.power_iters = 2
        self.optimal = False
        self.penalty = DmPenalty(0.0, 1.0, 1e-6, 1e-4, 10000)


struct DmModes(Movable):
    """The modes (m, r), their eigenvalues and amplitudes, (re, im) pairs on the host; and the random or given numbers of a compressed or
    randomized fit, which its derivative reads (`_compressor`, `_sketch`; -1: none)."""
    var modes: KitPair
    var eigs: List[Float64]
    var amplitudes: List[Float64]
    var numbers: Int

    def __init__(out self, var modes: KitPair, var eigs: List[Float64], var amplitudes: List[Float64], numbers: Int = -1):
        self.modes = modes^
        self.eigs = eigs^
        self.amplitudes = amplitudes^
        self.numbers = numbers


# ---------------------------------------------------------------- the snapshots


def dm_embedded(mut kit: LinKit, x: KitPair, d: Int, who: String) raises -> KitPair:
    """The delay embedding (d m, n - d + 1): block i holds the snapshots i .. n - d + i."""
    if d == 1:
        return x.copy()
    var n = kit.c(x.re)
    if d < 1 or d > n:
        raise dm_refused(who, "d is from 1 to the " + String(n) + " snapshots, got " + String(d))
    if kit.n(x.re) > I32_MAX // d:
        raise dm_refused(who, "an embedding of " + String(d) + " delays passes 2^31 - 1 elements")
    var blocks = List[KitPair](capacity=d)
    for i in range(d):  # driver-loop: over the delays
        var block = mx_cols(kit, x, i, n - d + 1 + i)
        blocks.append(block^)
    return dm_joined(kit, blocks^, False)


def dm_projected[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, mut x: KitPair, mut y: KitPair, rank: Int, who: String,
                               mut held: List[Planar]) raises:
    """tlsq_rank: X V V^H and Y V V^H, V the leading right singular vectors of X above Y; 0 leaves them."""
    if rank == 0:
        return
    if rank < 0:
        raise dm_refused(who, "tlsq_rank is 0 (no projection) or a number of singular vectors, got " + String(rank))
    var both = mx_above(kit, x, y)
    var f = dm_svd[DEVICE](a, kit, both, held)
    f.cut(kit, min(rank, len(f.values)))
    var xv = mx_mul(kit, x, f.v)
    var yv = mx_mul(kit, y, f.v)
    x = mx_mul(kit, xv, f.v, hy=True)
    y = mx_mul(kit, yv, f.v, hy=True)


def _sketch(mut kit: LinKit, m: Int, n: Int, ask: DmAsk) raises -> Int:
    """W of the randomized fit of m x n snapshots: normal numbers, a column for each of the rank asked for and `oversampling` more
    (dmd/rules_fits.mojo `_sketch_width` counts them too)."""
    var most = min(m, n)
    var wide = most
    if ask.svd_rank >= 1.0 and ask.svd_rank < Float64(most):
        wide = min(Int(ask.svd_rank) + ask.oversampling, most)
    return ip_draws(kit, n, wide, ask.seed, _RANGE_STREAM, IP_NORMAL)


def _range[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, w: Int, ask: DmAsk, mut held: List[Planar]) raises -> KitPair:
    """Q of the randomized fit: the range of X W, sharpened by power iterations (Halko, Martinsson and Tropp 2011, algorithm 4.4)."""
    var r = KitPair(-1, -1)
    var y = mx_mul(kit, x, KitPair(w, -1))
    var q = ip_qr[DEVICE](a, kit, y, r, held)
    for _ in range(ask.power_iters):  # driver-loop: over the power iterations
        var back = mx_mul(kit, x, q, hx=True)
        var other = ip_qr[DEVICE](a, kit, back, r, held)
        var again = mx_mul(kit, x, other)
        q = ip_qr[DEVICE](a, kit, again, r, held)
    return q^


def _compressor(mut kit: LinKit, m: Int, snapshots: Int, ask: DmAsk) raises -> Int:
    """C, (K, m), of as many rows as there are snapshots: numbers of the seed's stream, or the caller's matrix; for DM_SAMPLE the row of
    the numbers of the K rows it draws (a draw a row, as PyDMD's: a row may be drawn twice)."""
    if ask.compress == DM_GIVEN:
        return ask.compressor
    var rows = min(snapshots, m)
    if ask.compress == DM_NORMAL or ask.compress == DM_UNIFORM:
        return ip_draws(kit, rows, m, ask.seed, _COMPRESS_STREAM, IP_NORMAL if ask.compress == DM_NORMAL else IP_UNIFORM)
    if ask.compress == DM_THIN:
        # 0 but for a share p = 1 / sqrt(m) of the numbers (Li, Hastie and Church 2006), which are uniform: u above 1 - p, and
        # where it stands between 1 - p and 1
        var share = 1.0 / dsqrt64(Float64(m))
        var u = ip_draws(kit, rows, m, ask.seed, _COMPRESS_STREAM, IP_UNIFORM)
        var held = kit.ew(OP_GTS, u, scalar=1.0 - share)
        var over = kit.ew(OP_ADDS, u, scalar=share - 1.0)
        return kit.ew(OP_MUL, held, kit.ew(OP_SCALE, over, scalar=1.0 / share))
    var draws = kit.numbers(ip_draws(kit, 1, rows, ask.seed, _COMPRESS_STREAM, IP_UNIFORM))
    var places = kit.index_zeros(1, rows)
    var p = kit.ptr(places)
    for i in range(rows):  # small-loop(a row of C each, at most as many as snapshots)
        p[unsafe_offset=i] = Float32(min(Int(draws[i] * Float64(m)), m - 1))
    return places


def _compressed(mut kit: LinKit, x: KitPair, c: Int, ask: DmAsk) raises -> KitPair:
    """C X (`_compressor`)."""
    if ask.compress == DM_SAMPLE:
        return KitPair(kit.take_rows(x.re, c), kit.take_rows(x.im, c) if x.im >= 0 else -1)
    return mx_mul(kit, KitPair(c, -1), x)


# ---------------------------------------------------------------- the operator


def _divisors(mut kit: LinKit, f: DmFactors, norm: Float64, tikhonov: Float64) raises -> Int:
    """What the singular values divide by, (s^2 + tikhonov |X|) / s."""
    if tikhonov == 0.0:
        return f.s
    var squares = kit.ew(OP_SQ, f.s)
    var lifted = kit.ew(OP_ADDS, squares, scalar=tikhonov * norm)
    return kit.ew(OP_DIV, lifted, f.s)


def _whole_norm(values: List[Float64]) -> Float64:
    var total = 0.0
    for i in range(len(values)):  # small-loop(the singular values)
        total += dm_square(values[i])
    return dsqrt64(total)


def _root(re: Float64, im: Float64, wide: Bool) -> List[Float64]:
    """The principal square root of re + i im in the kit's numbers (decomposition/tri_wave_cells.mojo `tw_csqrt`, and its formula)."""
    if not wide:
        var root = tw_csqrt(CF(Float32(re), Float32(im)))
        return [Float64(root[0]), Float64(root[1])]
    var size = dm_size(re, im, True)
    if size == 0.0:
        return [0.0, 0.0]
    if re >= 0.0:
        var a = dsqrt64(0.5 * size + 0.5 * re)  # (a half is exact: nothing to fuse)
        return [a, 0.5 * im / a]
    var b = dsqrt64(0.5 * size - 0.5 * re)
    return [0.5 * abs(im) / b, -b if im < 0.0 else b]


def _balanced[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, operator: KitPair, s: Int, ask: DmAsk,
                            mut held: List[Planar]) raises -> DmEigen:
    """The eigenvalues of `operator` and its eigenvectors; with rescale_mode those of D^-1/2 A D^1/2 turned back by D^1/2, D the
    singular values or the factors given."""
    if ask.rescale == DM_UNSCALED:
        return dm_eigen[DEVICE](a, kit, operator, ask.who, held)
    var r = kit.r(operator.re)
    var d = s
    if ask.rescale == DM_FACTORS:
        if len(ask.factors) != r:
            raise dm_refused(ask.who, "rescale_mode has " + String(len(ask.factors)) + " factors for " + String(r) + " modes")
        d = dm_numbers(kit, ask.factors, 1, r)
    var root = kit.ew(OP_SQRT, d)
    var down = kit.reshape(kit.ew(OP_RECIP, root), r, 1)
    var half = dm_by(kit, operator, root)
    var scaled = dm_by(kit, half, down)
    var found = dm_eigen[DEVICE](a, kit, scaled, ask.who, held)
    found.w = dm_by(kit, found.w, kit.reshape(root, r, 1))
    return found^


def _both_ways[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, mut operator: KitPair, f: DmFactors, y_in: KitPair, ask: DmAsk,
                             mut held: List[Planar]) raises -> DmEigen:
    """forward and backward (module note): y_in is U^H Y; `operator` A~ on the way in, the one of both ways on the way out."""
    var r = kit.r(operator.re)
    # U^H X = S V^H, (r, n)
    var column = kit.reshape(f.s, r, 1)
    var x_in = dm_by(kit, mx_adjoint(kit, f.v), column)
    var g = dm_svd[DEVICE](a, kit, y_in, held)
    if len(g.values) < r or g.values[r - 1] <= g.values[0] * (1.8e-15 if kit.wide else 1e-6):  # (eight roundings of the largest)
        raise dm_refused(ask.who, "the snapshots cannot be stepped back with " + String(r) + " modes: ask for fewer (svd_rank)")
    var under = _divisors(kit, g, _whole_norm(g.values), ask.tikhonov)
    var inner = dm_over(kit, mx_mul(kit, x_in, g.v), under)
    var back = mx_mul(kit, inner, g.u, hy=True)
    # A~ B~^-1 = (B~^-H A~^H)^H
    var singular = False
    var turned = mx_solve(kit, mx_adjoint(kit, back), mx_adjoint(kit, operator), singular)
    if singular:
        raise dm_refused(ask.who, "the snapshots cannot be stepped back: ask for fewer modes (svd_rank)")
    var square = mx_adjoint(kit, turned)
    var found = _balanced[DEVICE](a, kit, square, f.s, ask, held)
    # the root of each eigenvalue that is nearest w^-1 A~ w
    var image = mx_mul(kit, operator, found.w)
    var along = mx_solve(kit, found.w, image, singular)
    if singular:
        raise dm_refused(ask.who, "the operator has too few eigenvectors")
    var one = kit.eye(r, r)
    var near = kit.numbers(ip_pairs(kit, dm_sums(kit, dm_by(kit, along, one), False)))
    for i in range(r):  # small-loop(the modes)
        var root = _root(found.values[2 * i], found.values[2 * i + 1], kit.wide)
        var sign = 1.0
        if pinned_mul_f64(root[0], near[2 * i]) + pinned_mul_f64(root[1], near[2 * i + 1]) < 0.0:
            sign = -1.0
        found.values[2 * i] = sign * root[0]
        found.values[2 * i + 1] = sign * root[1]
    return found^


# ---------------------------------------------------------------- the fit


def dm_ones(mut kit: LinKit, r: Int) raises -> Int:
    """r amplitudes of 1, as pairs."""
    var words = List[Float64](length=2 * r, fill=0.0)
    for i in range(r):  # small-loop(the modes)
        words[2 * i] = 1.0
    return dm_numbers(kit, words, r, 2)


def dm_amplitudes[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, modes: KitPair, eigs: List[Float64], x: KitPair, ask: DmAsk,
                                mut held: List[Planar]) raises -> List[Float64]:
    """The amplitudes, pairs, of the snapshots x (module note)."""
    var r = kit.c(modes.re)
    var n = kit.c(x.re)
    if ask.amplitudes == DM_FIRST or ask.amplitudes == DM_AT:
        var at = ask.at if ask.at >= 0 else ask.at + n
        if at < 0 or at >= n:
            raise dm_refused(ask.who, "opt names snapshot " + String(ask.at) + " of " + String(n))
        var b = dm_least[DEVICE](a, kit, modes, mx_cols(kit, x, at, at + 1), held)
        if at > 0 and ask.taken_back:  # (back to the first time by eigs^at)
            for i in range(r):  # small-loop(the modes)
                if eigs[2 * i] == 0.0 and eigs[2 * i + 1] == 0.0:
                    raise dm_refused(ask.who, "a mode of eigenvalue 0 is gone after one step, so snapshot " + String(at) + " (opt) says "
                        + "nothing of its amplitude at the first: take opt False or True, or fewer modes (svd_rank)")
            var w = dm_numbers(kit, eigs, r, 2)
            var one = dm_ones(kit, r)
            var times = dm_numbers(kit, [Float64(-at)], 1, 1)
            var back = dm_powers[DEVICE, DM_TIMES, False](kit, w, one, times, 1, 0.0, 1.0, held)
            b = dm_each(kit, b, back)
        return kit.numbers(ip_pairs(kit, b))
    var w = dm_numbers(kit, eigs, r, 2)
    var one = dm_ones(kit, r)
    var powers = dm_powers[DEVICE, DM_GRID, False](kit, w, one, one, n, 0.0, 1.0, held)
    var form = dm_form(kit, modes, powers, x)
    if ask.amplitudes == DM_SPARSE:
        return dm_sparse(a, kit, form, ask.penalty, ask.who)
    return kit.numbers(ip_pairs(kit, dm_solved(kit, form, ask.who)))


def dm_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, given: KitPair, second: KitPair, ask: DmAsk,
                         mut held: List[Planar]) raises -> DmModes:
    """The fit of the snapshots `given` (m, n), or of the pairs of columns (given, second) where second is a matrix (its `re` not
    below 0)."""
    var whole = given.copy()
    var turn = KitPair(-1, -1)
    if ask.reduce:
        var f = dm_svd[DEVICE](a, kit, whole, held)
        f.cut(kit, dm_rank(f.values, ask.reduce_rank, kit.r(whole.re), kit.c(whole.re), ask.who, kit.wide))
        whole = mx_mul(kit, f.u, given, hx=True)
        turn = f.u.copy()
    var side = kit.r(whole.re)
    whole = dm_embedded(kit, whole, ask.delays, ask.who)
    var n = kit.c(whole.re)
    var x: KitPair
    var y: KitPair
    if second.re >= 0:
        x = whole.copy()
        y = second.copy()
    else:
        if n < 2:
            raise dm_refused(ask.who, "a fit takes two snapshots or more (after the embedding), got " + String(n))
        x = mx_cols(kit, whole, 0, n - 1)
        y = mx_cols(kit, whole, 1, n)
    dm_projected[DEVICE](a, kit, x, y, ask.tlsq_rank, ask.who, held)
    var basis = KitPair(-1, -1)
    var x_in = x.copy()
    var y_in = y.copy()
    var numbers = -1
    if ask.compress == DM_RANDOMIZED:
        numbers = ask.compressor if ask.compressor >= 0 else _sketch(kit, kit.r(whole.re), n, ask)
        basis = _range[DEVICE](a, kit, whole, numbers, ask, held)
        x_in = mx_mul(kit, basis, x, hx=True)
        y_in = mx_mul(kit, basis, y, hx=True)
    elif ask.compress != DM_WHOLE:
        numbers = _compressor(kit, kit.r(x.re), kit.c(x.re), ask)
        x_in = _compressed(kit, x, numbers, ask)
        y_in = _compressed(kit, y, numbers, ask)
    var f = dm_svd[DEVICE](a, kit, x_in, held)
    var norm = _whole_norm(f.values)
    var found: DmEigen
    var modes: KitPair
    if ask.optimal:
        f.cut(kit, dm_rank(f.values, -1.0, kit.r(x_in.re), kit.c(x_in.re), ask.who, kit.wide))
        var seen = mx_mul(kit, y_in, f.v)
        var g = dm_svd[DEVICE](a, kit, seen, held)
        g.cut(kit, dm_rank(g.values, ask.svd_rank, kit.r(y_in.re), kit.c(y_in.re), ask.who, kit.wide))
        var left = dm_over(kit, mx_mul(kit, g.u, seen, hx=True), f.s)
        var right = mx_mul(kit, f.u, g.u, hx=True)
        var small = mx_mul(kit, left, right)
        found = dm_eigen[DEVICE](a, kit, small, ask.who, held)
        _sorted(kit, found, ask.order)
        modes = mx_mul(kit, g.u, found.w)
    else:
        f.cut(kit, dm_rank(f.values, ask.svd_rank, kit.r(x_in.re), kit.c(x_in.re), ask.who, kit.wide))
        var under = _divisors(kit, f, norm, ask.tikhonov)
        var turned = mx_mul(kit, f.u, y_in, hx=True)
        var operator = dm_over(kit, mx_mul(kit, turned, f.v), under)
        if ask.both_ways:
            found = _both_ways[DEVICE](a, kit, operator, f, turned, ask, held)
        else:
            found = _balanced[DEVICE](a, kit, operator, f.s, ask, held)
        _sorted(kit, found, ask.order)
        var from_y = ask.exact or (ask.compress != DM_WHOLE and ask.compress != DM_RANDOMIZED)
        if from_y:
            var source = y_in.copy() if ask.compress == DM_RANDOMIZED else y.copy()
            var wide = dm_over(kit, mx_mul(kit, source, f.v), under)
            modes = mx_mul(kit, wide, found.w)
        else:
            modes = mx_mul(kit, f.u, found.w)
    if basis.re >= 0:
        modes = mx_mul(kit, basis, modes)
    dm_finite(kit, modes, ask.who, String("a mode"))
    var amplitudes = dm_amplitudes[DEVICE](a, kit, modes, found.values, whole, ask, held)
    if ask.delays > 1:
        modes = ip_rows(kit, modes, 0, side)
    if turn.re >= 0:
        modes = mx_mul(kit, turn, modes)
    return DmModes(modes^, found.values.copy(), amplitudes^, numbers)


def _sorted(mut kit: LinKit, mut found: DmEigen, order: Int) raises:
    if order != DM_AS_FOUND:
        dm_arranged(kit, found, order == DM_BY_SIZE)
