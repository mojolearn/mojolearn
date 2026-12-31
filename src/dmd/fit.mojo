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
from std.math import sqrt
from decomposition.eig_general_cells import CF
from decomposition.factor_fn_run import fx_qr
from decomposition.planar_kit import (
    KitPair, MxIntPtr, mx_above, mx_adjoint, mx_cols, mx_keep, mx_lend, mx_mul, mx_qr, mx_rows, mx_solve,
)
from decomposition.tri_wave_cells import tw_csqrt
from decomposition.tri_wave_run import Planar
from dmd.cells import DM_GRID, DM_TIMES, dm_powers
from dmd.steps import (
    DmEigen, DmFactors, DmPenalty, dm_arranged, dm_by, dm_eigen, dm_each, dm_finite, dm_form, dm_least, dm_matrix, dm_over, dm_pair_of,
    dm_pairs_of, dm_rank, dm_refused, dm_solved, dm_sparse, dm_sums, dm_svd, dm_words,
)
from interpolative.decompose import ip_normals
from x_decomp.cells import OP_SQ, OP_SQRT
from x_decomp.descriptor_schema import XD_DEV_RAND, XD_RAND
from x_decomp.linalg_ops_kit_run import I32_MAX, LinKit, OP_ADDS, OP_DIV, OP_MUL, OP_RECIP

#: how the snapshots are compressed
comptime DM_WHOLE = 0
comptime DM_UNIFORM = 1
comptime DM_NORMAL = 2
comptime DM_SAMPLE = 3
comptime DM_GIVEN = 4
comptime DM_RANDOMIZED = 5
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
comptime _UNIFORM = 0  # (`rand_cell`'s kind)


struct DmAsk(Movable):
    """One fit's settings, as the entry read them."""
    var who: String
    var svd_rank: Float64
    var tlsq_rank: Int
    var exact: Bool
    var amplitudes: Int
    var at: Int
    var rescale: Int
    var factors: List[Float32]
    var both_ways: Bool
    var order: Int
    var tikhonov: Float64
    var delays: Int
    var reduce: Bool
    var reduce_rank: Float64
    var compress: Int
    var compressor: Int  # the kit matrix of DM_GIVEN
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
        self.rescale = DM_UNSCALED
        self.factors = List[Float32]()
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
    """The modes (m, r), their eigenvalues and amplitudes, (re, im) pairs on the host."""
    var modes: KitPair
    var eigs: List[Float32]
    var amplitudes: List[Float32]

    def __init__(out self, var modes: KitPair, var eigs: List[Float32], var amplitudes: List[Float32]):
        self.modes = modes^
        self.eigs = eigs^
        self.amplitudes = amplitudes^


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
    var made = mx_cols(kit, x, 0, n - d + 1)
    for i in range(1, d):  # driver-loop: over the delays
        var block = mx_cols(kit, x, i, n - d + 1 + i)
        made = mx_above(kit, made, block)
    return made^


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


def dm_basis[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, mut held: List[Planar]) raises -> KitPair:
    """An orthonormal basis of the range of x, whose rows are no fewer than its columns: linalg.qr's Q."""
    var k = kit.c(x.re)
    if x.im < 0:
        var r = 0
        return KitPair(fx_qr(kit, x.re, k, k, r), -1)
    var whole = mx_keep(kit, x, whole=True)
    var q = Planar(0, 0, False)
    var r = Planar(0, 0, False)
    mx_qr[DEVICE](a, whole, k, q, r)
    held.append(q^)
    return mx_lend(kit, held[len(held) - 1])


def _range[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, ask: DmAsk, mut held: List[Planar]) raises -> KitPair:
    """Q of the randomized fit: the range of X W, W normal numbers, of the rank asked for and `oversampling` columns more, sharpened
    by power iterations (Halko, Martinsson and Tropp 2011, algorithm 4.4)."""
    var m = kit.r(x.re)
    var n = kit.c(x.re)
    var most = min(m, n)
    var wide = most
    if ask.svd_rank >= 1.0 and ask.svd_rank < Float64(most):
        wide = min(Int(ask.svd_rank) + ask.oversampling, most)
    var w = ip_normals(kit, n, wide, ask.seed, _RANGE_STREAM)
    var y = mx_mul(kit, x, KitPair(w, -1))
    var q = dm_basis[DEVICE](a, kit, y, held)
    for _ in range(ask.power_iters):  # driver-loop: over the power iterations
        var back = mx_mul(kit, x, q, hx=True)
        var other = dm_basis[DEVICE](a, kit, back, held)
        var again = mx_mul(kit, x, other)
        q = dm_basis[DEVICE](a, kit, again, held)
    return q^


def _compressed(mut kit: LinKit, x: KitPair, ask: DmAsk) raises -> KitPair:
    """C X, C of as many rows as there are snapshots: numbers of the seed's stream, rows of the identity drawn from it, or the
    caller's matrix."""
    var m = kit.r(x.re)
    var rows = min(kit.c(x.re), m)
    if ask.compress == DM_GIVEN:
        return mx_mul(kit, KitPair(ask.compressor, -1), x)
    if ask.compress == DM_NORMAL:
        var c = ip_normals(kit, rows, m, ask.seed, _COMPRESS_STREAM)
        return mx_mul(kit, KitPair(c, -1), x)
    if ask.compress == DM_UNIFORM:
        var c = _uniform(kit, rows, m, ask.seed)
        return mx_mul(kit, KitPair(c, -1), x)
    # (a draw a row, as PyDMD's: a row may be drawn twice)
    var draws = dm_words(kit, _uniform(kit, 1, rows, ask.seed))
    var places = List[Float32](capacity=rows)
    for i in range(rows):  # small-loop(a row of C each, at most as many as snapshots)
        places.append(Float32(min(Int(Float64(draws[i]) * Float64(m)), m - 1)))
    var index = dm_matrix(kit, places, 1, rows)
    return KitPair(kit.take_rows(x.re, index), kit.take_rows(x.im, index) if x.im >= 0 else -1)


def _uniform(mut kit: LinKit, rows: Int, cols: Int, seed: UInt64) raises -> Int:
    """Uniform numbers in [0, 1) of the seed's stream, by rows."""
    var word = Int((seed ^ (seed >> 32)) & UInt64(0xFFFFFFFF))
    if kit.resident:
        var made = kit.device_output(rows, cols)
        _ = kit.dcall(XD_DEV_RAND, [kit.matrices[made].device, rows * cols, word, _COMPRESS_STREAM, _UNIFORM])
        return made
    var made = kit.zeros(rows, cols)
    var to = kit.addr(made)
    _ = kit.hcall(XD_RAND, [to], [rows * cols, word, _COMPRESS_STREAM, _UNIFORM])
    return made


# ---------------------------------------------------------------- the operator


def _divisors(mut kit: LinKit, f: DmFactors, norm: Float64, tikhonov: Float64) raises -> Int:
    """What the singular values divide by, (s^2 + tikhonov |X|) / s."""
    if tikhonov == 0.0:
        return f.s
    var squares = kit.ew(OP_SQ, f.s)
    var lifted = kit.ew(OP_ADDS, squares, scalar=tikhonov * norm)
    return kit.ew(OP_DIV, lifted, f.s)


def _whole_norm(values: List[Float32]) -> Float64:
    var total = 0.0
    for i in range(len(values)):  # small-loop(the singular values)
        total += Float64(values[i]) * Float64(values[i])
    return sqrt(total)  # (the correctly rounded root: the same on every host)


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
        d = dm_matrix(kit, ask.factors, 1, r)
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
    if len(g.values) < r or Float64(g.values[r - 1]) <= Float64(g.values[0]) * 1e-6:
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
    var near = dm_words(kit, dm_pairs_of(kit, dm_sums(kit, dm_by(kit, along, one), False)))
    for i in range(r):  # small-loop(the modes)
        var root = tw_csqrt(CF(found.values[2 * i], found.values[2 * i + 1]))
        var sign = Float32(1.0)
        if Float64(root[0]) * Float64(near[2 * i]) + Float64(root[1]) * Float64(near[2 * i + 1]) < 0.0:
            sign = Float32(-1.0)
        found.values[2 * i] = sign * root[0]
        found.values[2 * i + 1] = sign * root[1]
    return found^


# ---------------------------------------------------------------- the fit


def dm_ones(mut kit: LinKit, r: Int) raises -> Int:
    """r amplitudes of 1, as pairs."""
    var words = List[Float32](length=2 * r, fill=Float32(0.0))
    for i in range(r):  # small-loop(the modes)
        words[2 * i] = Float32(1.0)
    return dm_matrix(kit, words, r, 2)


def dm_amplitudes[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, modes: KitPair, eigs: List[Float32], x: KitPair, ask: DmAsk,
                                mut held: List[Planar]) raises -> List[Float32]:
    """The amplitudes, pairs, of the snapshots x (module note)."""
    var r = kit.c(modes.re)
    var n = kit.c(x.re)
    if ask.amplitudes == DM_FIRST or ask.amplitudes == DM_AT:
        var at = ask.at if ask.at >= 0 else ask.at + n
        if at < 0 or at >= n:
            raise dm_refused(ask.who, "opt names snapshot " + String(ask.at) + " of " + String(n))
        var b = dm_least[DEVICE](a, kit, modes, mx_cols(kit, x, at, at + 1), held)
        if at > 0:  # (the amplitudes are those of the first time: back by eigs^at)
            var w = dm_matrix(kit, eigs, r, 2)
            var one = dm_ones(kit, r)
            var times = dm_matrix(kit, [Float32(-at)], 1, 1)
            var back = dm_powers[DEVICE, DM_TIMES, False](kit, w, one, times, 1, Float32(0.0), Float32(1.0), held)
            b = dm_each(kit, b, back)
        return dm_words(kit, dm_pairs_of(kit, b))
    var w = dm_matrix(kit, eigs, r, 2)
    var one = dm_ones(kit, r)
    var powers = dm_powers[DEVICE, DM_GRID, False](kit, w, one, one, n, Float32(0.0), Float32(1.0), held)
    var form = dm_form(kit, modes, powers, x)
    if ask.amplitudes == DM_SPARSE:
        return dm_sparse(a, kit, form, ask.penalty, ask.who)
    return dm_words(kit, dm_pairs_of(kit, dm_solved(kit, form, ask.who)))


def dm_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, given: KitPair, second: KitPair, ask: DmAsk,
                         mut held: List[Planar]) raises -> DmModes:
    """The fit of the snapshots `given` (m, n), or of the pairs of columns (given, second) where second is a matrix (its `re` not
    below 0)."""
    var whole = given.copy()
    var turn = KitPair(-1, -1)
    if ask.reduce:
        var f = dm_svd[DEVICE](a, kit, whole, held)
        f.cut(kit, dm_rank(f.values, ask.reduce_rank, kit.r(whole.re), kit.c(whole.re), ask.who))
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
    if ask.compress == DM_RANDOMIZED:
        basis = _range[DEVICE](a, kit, whole, ask, held)
        x_in = mx_mul(kit, basis, x, hx=True)
        y_in = mx_mul(kit, basis, y, hx=True)
    elif ask.compress != DM_WHOLE:
        x_in = _compressed(kit, x, ask)
        y_in = _compressed(kit, y, ask)
    var f = dm_svd[DEVICE](a, kit, x_in, held)
    var norm = _whole_norm(f.values)
    var found: DmEigen
    var modes: KitPair
    if ask.optimal:
        f.cut(kit, dm_rank(f.values, -1.0, kit.r(x_in.re), kit.c(x_in.re), ask.who))
        var seen = mx_mul(kit, y_in, f.v)
        var g = dm_svd[DEVICE](a, kit, seen, held)
        g.cut(kit, dm_rank(g.values, ask.svd_rank, kit.r(y_in.re), kit.c(y_in.re), ask.who))
        var left = dm_over(kit, mx_mul(kit, g.u, seen, hx=True), f.s)
        var right = mx_mul(kit, f.u, g.u, hx=True)
        var small = mx_mul(kit, left, right)
        found = dm_eigen[DEVICE](a, kit, small, ask.who, held)
        _sorted(kit, found, ask.order)
        modes = mx_mul(kit, g.u, found.w)
    else:
        f.cut(kit, dm_rank(f.values, ask.svd_rank, kit.r(x_in.re), kit.c(x_in.re), ask.who))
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
        var im = mx_rows(kit, modes.im, 0, side) if modes.im >= 0 else -1
        modes = KitPair(mx_rows(kit, modes.re, 0, side), im)
    if turn.re >= 0:
        modes = mx_mul(kit, turn, modes)
    return DmModes(modes^, found.values.copy(), amplitudes^)


def _sorted(mut kit: LinKit, mut found: DmEigen, order: Int) raises:
    if order != DM_AS_FOUND:
        dm_arranged(kit, found, order == DM_BY_SIZE)
