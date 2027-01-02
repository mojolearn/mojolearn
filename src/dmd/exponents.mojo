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
the residual's length.

OF BINARY64 NUMBERS (lane S10e) Phi, which is complex, is factored in its real form (dmd/steps.mojo): what is asked of the factors is the
projection on the range and the least squares solution, the same maps in both (`_Range`).

CARE: once a call; the loops are over the evaluations and the modes. No state."""
from std.math import inf, isfinite
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_ew, mx_keep, mx_lend, mx_mul, mx_real_form, mx_solve
from decomposition.tri_wave_run import Planar
from dmd.cells import DM_TIMES, dm_powers
from dmd.fit import dm_ones
from dmd.steps import (
    DmFactors, dm_by, dm_each, dm_eigen, dm_finite, dm_kept, dm_lengths, dm_lent, dm_lifted, dm_lowered, dm_numbers, dm_over, dm_rank,
    dm_refused, dm_square, dm_squares, dm_sums, dm_svd,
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
    var eigs: List[Float64]
    var modes: KitPair
    var amplitudes: Int  # a kit matrix (r, 2)
    var steps: Int

    def __init__(out self, var eigs: List[Float64], var modes: KitPair, amplitudes: Int, steps: Int):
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


def _held_to(mut eigs: List[Float64], form: Int, wide: Bool):
    """The nearest exponents that `form` allows. A real part keeps its place between conjugates, so the pairs are made first."""
    if form & DM_CONJUGATE != 0:
        _paired(eigs, wide)
    for i in range(len(eigs) // 2):  # small-loop(the exponents)
        if form & DM_IMAGINARY != 0 or (form & DM_STABLE != 0 and eigs[2 * i] > 0.0):
            eigs[2 * i] = 0.0


def _paired(mut eigs: List[Float64], wide: Bool):
    """The set closed under conjugation: each exponent in its order and, of those behind it that have no partner yet, the one nearest
    its conjugate become a pair at their middle; one whose own real part is nearer to it becomes that real number."""
    var r = len(eigs) // 2
    var taken = List[Bool](length=r, fill=False)
    for i in range(r):  # small-loop(the exponents)
        if taken[i]:
            continue
        taken[i] = True
        var re = eigs[2 * i]
        var im = eigs[2 * i + 1]
        var nearest = 4.0 * dm_square(im)  #(twice its distance from the real line, squared: what a pair's distance is held against)
        var partner = -1
        for j in range(i + 1, r):  # small-loop(as above)
            if not taken[j]:
                var away = dm_square(eigs[2 * j] - re) + dm_square(eigs[2 * j + 1] + im)
                if away < nearest:
                    nearest = away
                    partner = j
        if partner < 0:
            eigs[2 * i + 1] = 0.0
            continue
        taken[partner] = True
        var middle = dm_kept(0.5 * (re + eigs[2 * partner]), wide)
        var turn = dm_kept(0.5 * (im - eigs[2 * partner + 1]), wide)
        eigs[2 * i] = middle
        eigs[2 * i + 1] = turn
        eigs[2 * partner] = middle
        eigs[2 * partner + 1] = -turn


struct _Range(Movable):
    """The factors of a matrix Phi: the projection on its range and what Phi^+ makes of a matrix. lifted: they are those of Phi's real
    form, and a complex matrix goes in and comes out as its two parts one above the other."""
    var f: DmFactors
    var lifted: Bool

    def __init__(out self, var f: DmFactors, lifted: Bool):
        self.f = f^
        self.lifted = lifted

    def inside(self, mut kit: LinKit, x: KitPair) raises -> KitPair:
        """U^H x."""
        if self.lifted:
            return mx_mul(kit, self.f.u, dm_lifted(kit, x), hx=True)
        return mx_mul(kit, self.f.u, x, hx=True)

    def outside(self, mut kit: LinKit, seen: KitPair) raises -> KitPair:
        """U (U^H x)."""
        var made = mx_mul(kit, self.f.u, seen)
        if self.lifted:
            return dm_lowered(kit, made)
        return made^

    def solved(self, mut kit: LinKit, seen: KitPair, k: Int) raises -> KitPair:
        """V S^-1 (U^H x), of k singular values."""
        var made = mx_mul(kit, self.f.v, dm_over(kit, seen, kit.reshape(self.f.s, k, 1)))
        if self.lifted:
            return dm_lowered(kit, made)
        return made^


def _looked[DEVICE: Bool](a: MxIntPtr, h: Planar, t: Planar, eigs: List[Float64], below: Float64) raises -> _Look:
    """The residual at `eigs` and, where its squared length is less than `below`, its normal equations and the modes: a try that is not
    taken has no use for them. h (T, k) the snapshots a row a time, t (1, T)."""
    var made = _Look()
    var r = len(eigs) // 2
    var kit = _kit(a)
    kit.wide = h.wide
    var held = List[Planar]()
    try:
        var hk = dm_lent(kit, h)
        var times = mx_lend(kit, t).re
        var wide = kit.c(times)
        var powers = dm_powers[DEVICE, DM_TIMES, True](kit, dm_numbers(kit, eigs, r, 2), dm_ones(kit, r), times, wide, 0.0, 1.0, held)
        var phi = KitPair(kit.transpose(powers.re), kit.transpose(powers.im) if powers.im >= 0 else -1)
        # (each column to length 1 before it is factored: a growing one would hide the others)
        var lengths = dm_lengths(kit, phi)
        var sizes = kit.numbers(lengths)
        for i in range(r):  # small-loop(the exponents)
            if not isfinite(sizes[i]):  # (a step so far that a power left the kit's format: no fit there)
                made.cost = inf[DType.float64]()
                return made^
        var even = dm_over(kit, phi, lengths)
        var lifted = kit.wide and even.im >= 0
        var by = even.copy()
        if lifted:
            by = KitPair(mx_real_form(kit, even), -1)
        var f = _Range(dm_svd[DEVICE](a, kit, by, held), lifted)
        var k = dm_rank(f.f.values, -1.0, kit.r(by.re), kit.c(by.re), String("BOPDMD"), kit.wide)
        f.f.cut(kit, k)
        var seen = f.inside(kit, hk)
        var rest = mx_ew(kit, OP_SUB, hk, f.outside(kit, seen))
        made.cost = kit.total_number(dm_squares(kit, rest))
        if not (made.cost < below):
            return made^
        var b = dm_by(kit, f.solved(kit, seen, k), kit.reshape(kit.ew(OP_RECIP, lengths), r, 1))
        var slope = dm_by(kit, phi, kit.reshape(times, wide, 1))
        var own = f.outside(kit, f.inside(kit, slope))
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


def _stepped(a: MxIntPtr, look: _Look, lift: Float64, eigs: List[Float64], form: Int) raises -> List[Float64]:
    """The exponents after the step (G + lift diag G) step = g; empty where that matrix is singular."""
    var r = len(eigs) // 2
    var kit = _kit(a)
    kit.wide = look.g.wide
    try:
        var gram = dm_lent(kit, look.gram)
        var g = dm_lent(kit, look.g)
        var diagonal = kit.ew(OP_MUL, gram.re, kit.eye(r, r))
        var raised = KitPair(kit.ew(OP_ADD, gram.re, kit.ew(OP_SCALE, diagonal, scalar=lift)), gram.im)
        var singular = False
        var step = mx_solve(kit, raised, g, singular)
        if singular:
            return List[Float64]()
        var words = kit.numbers(ip_pairs(kit, step))
        for i in range(2 * r):  # small-loop(the exponents)
            words[i] = dm_kept(eigs[i] + words[i], kit.wide)
        _held_to(words, form, kit.wide)
        return words^
    finally:
        kit.close()


def _start[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, t: Int, r: Int, mut held: List[Planar]) raises -> List[Float64]:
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
    f.cut(kit, min(dm_rank(f.values, -1.0, kit.r(x.re), wide - 1, String("BOPDMD"), kit.wide), r))
    var operator = dm_over(kit, mx_mul(kit, mx_mul(kit, f.u, rate, hx=True), f.v), f.s)
    var found = dm_eigen[DEVICE](a, kit, operator, String("BOPDMD"), held)
    if len(found.values) != 2 * r:
        raise dm_refused(String("BOPDMD"), "the snapshots hold " + String(len(found.values) // 2) + " modes, fewer than the "
            + String(r) + " asked for: ask for fewer (svd_rank), or give init_alpha")
    return found.values.copy()


def dm_exponents[DEVICE: Bool](a: MxIntPtr, mut home: LinKit, x: KitPair, t: Int, svd_rank: Float64, var eigs: List[Float64],
                               projected: Bool, form: Int, path: DmPath, mut held: List[Planar]) raises -> DmExponents:
    """The fit of x (m, T) at the times t (1, T); eigs: the start, empty to find one. projected: the exponents are fitted to the
    snapshots in their r leading singular vectors, else to the snapshots themselves."""
    var wide = home.c(t)
    var f = dm_svd[DEVICE](a, home, x, held)
    var r = dm_rank(f.values, svd_rank, home.r(x.re), wide, String("BOPDMD"), home.wide)
    if len(eigs) > 0:
        r = len(eigs) // 2
        if r > len(f.values):
            raise dm_refused(String("BOPDMD"), "init_alpha has " + String(r) + " exponents for " + String(home.r(x.re)) + " x "
                + String(wide) + " snapshots")
    f.cut(home, r)
    var inside = mx_mul(home, f.u, x, hx=True)
    if len(eigs) == 0:
        eigs = _start[DEVICE](a, home, inside, t, r, held)
    _held_to(eigs, form, home.wide)
    var fitted = inside.copy() if projected else x.copy()
    var h = mx_keep(home, KitPair(home.transpose(fitted.re), home.transpose(fitted.im) if fitted.im >= 0 else -1))
    var times = mx_keep(home, KitPair(t, -1))
    var size = home.total_number(dm_squares(home, fitted))
    var look = _looked[DEVICE](a, h, times, eigs, inf[DType.float64]())
    var lift = path.lift
    var steps = 0
    if not isfinite(look.cost):
        raise dm_refused(String("BOPDMD"), "exp(alpha t) of the first exponents leaves " + (String("float64") if home.wide else String("float32"))
            + " at the times given: count t from its first value, or give init_alpha")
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
