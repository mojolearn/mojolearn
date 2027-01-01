# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPONENTS BY VARIABLE PROJECTION (lane w1293, 2026-12-31): the snapshots x(t_j), at any times, as the sum of modes b_i exp(w_i
t_j) with |X - B^T Phi(w)| least over the exponents and the modes together (Askham and Kutz 2018; the optimized fit inside BOP-DMD,
Sashidhar and Kutz 2022).

For given exponents the modes are least squares: H = Phi B with H the snapshots a row a time and Phi[j, i] = exp(w_i t_j), so the
residual R = (I - U U^H) H depends on w alone, U the range of Phi. Kaufman's Jacobian of R in w_i is -a_i b_i, a_i = (I - U U^H)(t o
phi_i) and b_i the row i of B; its normal equations need the r x r products

    G = (A^H A) o conj(B B^H),   g_i = sum_l (A^H R)[i, l] conj(B[i, l]),   (G + l diag G) step = g,   w <- w + step

(the term it leaves out lies in U, to which R is orthogonal: g is exact, and so is where the iteration ends). The step is
Levenberg's and Marquardt's: taken where |R| falls, l then a third; else l doubled (`DmPath`) and tried again.

NOT optimize.least_squares, whose residuals are a saved Program's, m T numbers with a column of the Jacobian a real unknown: here
they are eliminated down to r x r products, of complex numbers, and the modes leave the unknowns.

THE START is the eigenvalues of the trapezoidal rule's pencil on the snapshots in their leading singular vectors: (x_(j+1) - x_j) /
(t_(j+1) - t_j) ~ A (x_(j+1) + x_j) / 2. An evaluation has a kit of its own, given back at its end; the host reads the r exponents and
the residual's length. CARE: once a call; the loops are over the evaluations and the modes. No state."""
from std.math import inf, isfinite
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_ew, mx_keep, mx_lend, mx_mul, mx_solve
from decomposition.tri_wave_run import Planar
from dmd.cells import DM_TIMES, dm_powers
from dmd.fit import dm_ones
from dmd.steps import (
    dm_by, dm_each, dm_eigen, dm_finite, dm_lengths, dm_lent, dm_matrix, dm_over, dm_rank, dm_refused, dm_squares, dm_sums, dm_svd, dm_words,
)
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import ip_pairs
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_MUL, OP_RECIP, OP_SCALE, OP_SUB

#: what the exponents are held to, together: no real part above 0, no real part, a set that is its own conjugate
comptime DM_FREE = 0
comptime DM_STABLE = 1
comptime DM_IMAGINARY = 2
comptime DM_CONJUGATE = 4


struct DmPath(ImplicitlyCopyable, Movable):
    """How the iteration goes: its most steps; the parts of |H| and of the squared residual at which it ends; the first l, what l is
    multiplied by after a try that did not help, and the most tries of one step."""
    var maxiter: Int
    var tol: Float64
    var stall: Float64
    var lift: Float64
    var raise_by: Float64
    var tries: Int

    def __init__(out self, maxiter: Int, tol: Float64, stall: Float64, lift: Float64, raise_by: Float64, tries: Int):
        self.maxiter = maxiter
        self.tol = tol
        self.stall = stall
        self.lift = lift
        self.raise_by = raise_by
        self.tries = tries


struct DmExponents(Movable):
    """The exponents w, (re, im) pairs, the modes (m, r) of length 1 and their amplitudes, real, as pairs."""
    var eigs: List[Float32]
    var modes: KitPair
    var amplitudes: Int  # a kit matrix (r, 2)
    var steps: Int

    def __init__(out self, var eigs: List[Float32], var modes: KitPair, amplitudes: Int, steps: Int):
        self.eigs = eigs^
        self.modes = modes^
        self.amplitudes = amplitudes
        self.steps = steps


struct _Look(Movable):
    """One evaluation: the squared length of the residual, and where it was asked for the normal equations and the modes."""
    var cost: Float64
    var g: Planar
    var gram: Planar
    var b: Planar

    def __init__(out self):
        self.cost = 0.0
        self.g = Planar(0, 0, False)
        self.gram = Planar(0, 0, False)
        self.b = Planar(0, 0, False)


def _held_to(mut eigs: List[Float32], form: Int):
    """The nearest exponents that `form` allows. A real part keeps its place between conjugates, so the pairs are made first."""
    if form & DM_CONJUGATE != 0:
        _paired(eigs)
    for i in range(len(eigs) // 2):  # small-loop(the exponents)
        if form & DM_IMAGINARY != 0 or (form & DM_STABLE != 0 and eigs[2 * i] > Float32(0.0)):
            eigs[2 * i] = Float32(0.0)


def _paired(mut eigs: List[Float32]):
    """The set closed under conjugation: each exponent in its order and, of those behind it that have no partner yet, the one nearest
    its conjugate become a pair at their middle; one whose own real part is nearer to it becomes that real number."""
    var r = len(eigs) // 2
    var taken = List[Bool](length=r, fill=False)
    for i in range(r):  # small-loop(the exponents)
        if taken[i]:
            continue
        taken[i] = True
        var re = Float64(eigs[2 * i])
        var im = Float64(eigs[2 * i + 1])
        var nearest = 4.0 * im * im  # (twice its distance from the real line, squared: what a pair's distance is held against)
        var partner = -1
        for j in range(i + 1, r):  # small-loop(as above)
            if not taken[j]:
                var a = Float64(eigs[2 * j]) - re
                var b = Float64(eigs[2 * j + 1]) + im
                if a * a + b * b < nearest:
                    nearest = a * a + b * b
                    partner = j
        if partner < 0:
            eigs[2 * i + 1] = Float32(0.0)
            continue
        taken[partner] = True
        var middle = Float32(0.5 * (re + Float64(eigs[2 * partner])))
        var turn = Float32(0.5 * (im - Float64(eigs[2 * partner + 1])))
        eigs[2 * i] = middle
        eigs[2 * i + 1] = turn
        eigs[2 * partner] = middle
        eigs[2 * partner + 1] = -turn


def _looked[DEVICE: Bool](a: MxIntPtr, h: Planar, t: Planar, eigs: List[Float32], below: Float64) raises -> _Look:
    """The residual at `eigs` and, where its squared length is less than `below`, its normal equations and the modes: a try that is not
    taken has no use for them. h (T, k) the snapshots a row a time, t (1, T)."""
    var made = _Look()
    var r = len(eigs) // 2
    var kit = _kit(a)
    var held = List[Planar]()
    try:
        var hk = dm_lent(kit, h)
        var times = mx_lend(kit, t).re
        var wide = kit.c(times)
        var powers = dm_powers[DEVICE, DM_TIMES, True](kit, dm_matrix(kit, eigs, r, 2), dm_ones(kit, r), times, wide, Float32(0.0),
                                                       Float32(1.0), held)
        var phi = KitPair(kit.transpose(powers.re), kit.transpose(powers.im) if powers.im >= 0 else -1)
        # (each column to length 1 before it is factored: a growing one would hide the others)
        var lengths = dm_lengths(kit, phi)
        var sizes = dm_words(kit, lengths)
        for i in range(r):  # small-loop(the exponents)
            if not isfinite(sizes[i]):  # (a step so far that a power left float32: no fit there)
                made.cost = inf[DType.float64]()
                return made^
        var even = dm_over(kit, phi, lengths)
        var f = dm_svd[DEVICE](a, kit, even, held)
        var k = dm_rank(f.values, -1.0, wide, r, String("BOPDMD"))
        f.cut(kit, k)
        var seen = mx_mul(kit, f.u, hk, hx=True)
        var rest = mx_ew(kit, OP_SUB, hk, mx_mul(kit, f.u, seen))
        made.cost = Float64(kit.total_word(dm_squares(kit, rest)))
        if not (made.cost < below):
            return made^
        var inner = dm_over(kit, seen, kit.reshape(f.s, k, 1))
        var b = dm_by(kit, mx_mul(kit, f.v, inner), kit.reshape(kit.ew(OP_RECIP, lengths), r, 1))
        var slope = dm_by(kit, phi, kit.reshape(times, wide, 1))
        var own = mx_mul(kit, f.u, mx_mul(kit, f.u, slope, hx=True))
        var out_of = mx_ew(kit, OP_SUB, slope, own)
        var across = mx_mul(kit, out_of, rest, hx=True)
        var turned = KitPair(b.re, kit.ew(OP_SCALE, b.im, scalar=-1.0) if b.im >= 0 else -1)
        made.g = mx_keep(kit, dm_sums(kit, dm_each(kit, across, turned), False))
        var ahead = mx_mul(kit, out_of, out_of, hx=True)
        var beside = mx_mul(kit, b, b, hy=True)
        made.gram = mx_keep(kit, dm_each(kit, beside, ahead, conj_x=True))
        made.b = mx_keep(kit, b)
    finally:
        kit.close()
    _ = len(held)  # lent to the kit above
    return made^


def _stepped(a: MxIntPtr, look: _Look, lift: Float64, eigs: List[Float32], form: Int) raises -> List[Float32]:
    """The exponents after the step (G + lift diag G) step = g; empty where that matrix is singular."""
    var r = len(eigs) // 2
    var kit = _kit(a)
    try:
        var gram = dm_lent(kit, look.gram)
        var g = dm_lent(kit, look.g)
        var diagonal = kit.ew(OP_MUL, gram.re, kit.eye(r, r))
        var raised = KitPair(kit.ew(OP_ADD, gram.re, kit.ew(OP_SCALE, diagonal, scalar=lift)), gram.im)
        var singular = False
        var step = mx_solve(kit, raised, g, singular)
        if singular:
            return List[Float32]()
        var words = dm_words(kit, ip_pairs(kit, step))
        for i in range(2 * r):  # small-loop(the exponents)
            words[i] = eigs[i] + words[i]
        _held_to(words, form)
        return words^
    finally:
        kit.close()


def _start[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, t: Int, r: Int, mut held: List[Planar]) raises -> List[Float32]:
    """The start (module note) of r exponents for x (k, T), k >= r, and the times t (1, T)."""
    var wide = kit.c(t)
    var one = mx_cols(kit, x, 0, wide - 1)
    var two = mx_cols(kit, x, 1, wide)
    var first = mx_cols(kit, KitPair(t, -1), 0, wide - 1)
    var second = mx_cols(kit, KitPair(t, -1), 1, wide)
    var gaps = mx_ew(kit, OP_SUB, second, first).re
    var sum = mx_ew(kit, OP_ADD, one, two)
    var middle = dm_by(kit, sum, kit.constant(Float32(0.5)))
    var rate = dm_over(kit, mx_ew(kit, OP_SUB, two, one), gaps)
    var f = dm_svd[DEVICE](a, kit, middle, held)
    f.cut(kit, min(dm_rank(f.values, -1.0, kit.r(x.re), wide - 1, String("BOPDMD")), r))
    var operator = dm_over(kit, mx_mul(kit, mx_mul(kit, f.u, rate, hx=True), f.v), f.s)
    var found = dm_eigen[DEVICE](a, kit, operator, String("BOPDMD"), held)
    if len(found.values) != 2 * r:
        raise dm_refused(String("BOPDMD"), "the snapshots hold " + String(len(found.values) // 2) + " modes, fewer than the "
            + String(r) + " asked for: ask for fewer (svd_rank), or give init_alpha")
    return found.values.copy()


def dm_exponents[DEVICE: Bool](a: MxIntPtr, mut home: LinKit, x: KitPair, t: Int, svd_rank: Float64, var eigs: List[Float32],
                               projected: Bool, form: Int, path: DmPath, mut held: List[Planar]) raises -> DmExponents:
    """The fit of x (m, T) at the times t (1, T); eigs: the start, empty to find one. projected: the exponents are fitted to the
    snapshots in their r leading singular vectors, else to the snapshots themselves."""
    var wide = home.c(t)
    var f = dm_svd[DEVICE](a, home, x, held)
    var r = dm_rank(f.values, svd_rank, home.r(x.re), wide, String("BOPDMD"))
    if len(eigs) > 0:
        r = len(eigs) // 2
        if r > len(f.values):
            raise dm_refused(String("BOPDMD"), "init_alpha has " + String(r) + " exponents for " + String(home.r(x.re)) + " x "
                + String(wide) + " snapshots")
    f.cut(home, r)
    var inside = mx_mul(home, f.u, x, hx=True)
    if len(eigs) == 0:
        eigs = _start[DEVICE](a, home, inside, t, r, held)
    _held_to(eigs, form)
    var fitted = inside.copy() if projected else x.copy()
    var h = mx_keep(home, KitPair(home.transpose(fitted.re), home.transpose(fitted.im) if fitted.im >= 0 else -1))
    var times = mx_keep(home, KitPair(t, -1))
    var size = Float64(home.total_word(dm_squares(home, fitted)))
    var look = _looked[DEVICE](a, h, times, eigs, inf[DType.float64]())
    var lift = path.lift
    var steps = 0
    if not isfinite(look.cost):
        raise dm_refused(String("BOPDMD"), "exp(alpha t) of the first exponents leaves float32 at the times given: count t from its "
            + "first value, or give init_alpha")
    var going = size > 0.0
    while going and steps < path.maxiter and look.cost > path.tol * path.tol * size:  # driver-loop: over the steps
        going = False
        for _ in range(path.tries):  # driver-loop: over the tries of one step
            var next = _stepped(a, look, lift, eigs, form)
            if len(next) == 0:
                lift *= path.raise_by
                continue
            var there = _looked[DEVICE](a, h, times, next, look.cost)
            if there.cost < look.cost:  # (a NaN is not)
                going = look.cost - there.cost > path.stall * look.cost
                swap(look, there)
                swap(eigs, next)
                lift = max(lift / 3.0, 1e-12)
                break
            lift *= path.raise_by
        steps += 1
    _ = len(h.re)  # lent to every kit above
    _ = len(times.re)
    # the modes: the rows of B, back from the singular vectors
    held.append(look.b.copy())
    var b = mx_lend(home, held[len(held) - 1])
    var column = KitPair(home.transpose(b.re), home.transpose(b.im) if b.im >= 0 else -1)
    var modes = mx_mul(home, f.u, column) if projected else column.copy()
    dm_finite(home, modes, String("BOPDMD"), String("a mode"))
    var lengths = dm_lengths(home, modes)
    var made = dm_over(home, modes, lengths)
    var amplitudes = ip_pairs(home, KitPair(home.reshape(lengths, r, 1), -1))
    return DmExponents(eigs^, made^, amplitudes, steps)
