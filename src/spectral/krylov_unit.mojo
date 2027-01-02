# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KRYLOV SOLVERS INSIDE ONE UNIT OF WORK (lane w750a, 2026-12-23): one thread of a kernel, or one host task, solves
its own small system, whose matrix is a product (`KrylovMap`; `KrylovPair` with the transpose's) and never entries. A
LEAF: it imports the cells and scalar steps of spectral/krylov_cells.mojo, which import the numerics alone, so another
family may run it.

WHAT IS SHARED AND WHAT IS NOT. Every recurrence, rotation, breakdown bound and stopping test is `kry_cell` or `kry_step`
of spectral/krylov_cells.mojo, the one body of sparse.linalg's solvers. This file holds the ORDER they run in, for a
solve that is itself one of many units: spectral/krylov.mojo, krylov_short.mojo and krylov_flexible.mojo hold it for one
solve whose every operation is a launch over buffers (a `KrylovOps` raises, allocates and waits: no kernel can).

    unit_lgmres   one cycle of gmres, its space led by the corrections kept from the calls before (scipy's lgmres with
                  prepend_outer_v and store_outer_Av=False, maxiter=1, as Newton-Krylov runs it); outer 0: gmres
    unit_short    bicgstab, cgs, tfqmr and minres from x = 0
    unit_lsmr     least squares, scipy's lsmr from x = 0

(A solve whose preconditioner is itself a solve runs the same parts one product at a time: spectral/krylov_nest.mojo.)

THE PINNED DECISIONS:
  U1 a dot product is an ascending fold of pinned multiply-adds.
  U2 a kept correction whose image adds nothing to the space (parallel to one before it) is passed over: a cycle of
     sparse.linalg's lgmres would end there and start again, and one cycle is all there is here.
  U3 unit_lsmr solves for a b whose squares would leave float32 times a power of two (spectral/krylov_cells.mojo THE RANGE OF
     A RIGHT SIDE), since its x is an answer of optimize.lsq_linear's. The others answer x = 0 for one: they are the steps of
     optimize.root's Newton-Krylov, which squares the same numbers itself; a step of 0 ends its unit, and the entry solves such a
     start again on F times a power of two (optimize/root_fn_entry.mojo `_run_krylov`). unit_lsmr's scaling stands here and not in a launch before: the solve's second right side is a residual made in the
     middle of the one kernel, and trust-region's constants (a tenth, 1 beside a bound) are of x's own size, so b and the bounds
     can not be scaled from outside. Inside the range a solve pays two comparisons, on one thread; no A/B is recorded of it.
No launch, no allocation, no state; the scratch is the caller's."""
from spectral.krylov_cells import (
    BD_ATOL, BD_BB, BD_AA, BD_BTOL, BD_CTOL, BD_ALFA, BD_BETA, BD_IA, BD_IB, BD_LIMIT, BD_NORMB, BD_STATE, BD_XX,
    GA_H0, GA_H1, GA_INV, GA_LD, GA_STATE, GA_T,
    KC_ADD, KC_AMB, KC_APB, KC_AXMY, KC_AXPY, KC_BI_P, KC_CGS_P, KC_COPY, KC_KEEP, KC_LESS, KC_MR_W, KC_MR_Y, KC_SCALE,
    KC_SUM, KC_TF_V, KC_TWO, KC_XMBY, KC_XPBY,
    KRY_EPS, KRY_HUGE,
    KS_BC_BETA, KS_BD_ALFA, KS_BD_BETA, KS_BI_ALPHA, KS_BI_BETA, KS_BI_DONE, KS_BI_HALF, KS_BI_OMEGA, KS_GA_ADD,
    KS_GA_SET, KS_GM_ROTATE, KS_GM_SOLVE, KS_GM_START, KS_LM_BEGIN, KS_LM_ROTATE, KS_LM_TEST, KS_MR_ALFA, KS_MR_BEGIN,
    KS_MR_ROTATE, KS_MR_TEST, KS_TF_BETA, KS_TF_COEF, KS_TF_OPEN, KS_TF_TURN,
    KW_ALPHA, KW_ATOL, KW_BETA, KW_COEF, KW_ETA, KW_OMEGA, KW_RHO, KW_RR, KW_RV, KW_SS, KW_START, KW_STATE, KW_TS,
    KW_TT, KW_WORDS, KW_WW,
    LM_C1, LM_C2, LM_C3, LM_NORMAR,
    MR_ALFA, MR_BETA2, MR_DELTA, MR_LIMIT, MR_OLDEPS, MR_PHI, MR_RATIO, MR_RTOL, MR_S, MR_SHIFT, MR_STATE, MR_XX,
    kry_cell, kry_exponent, kry_square_outside, kry_step,
)
from x_decomp.cells import F32Ptr
from x_decomp.eigh_tridiag_cells import tf_div, tf_fma, tf_ldexp, tf_mul, tf_sqrt

#: unit_short's methods
comptime UNIT_BICGSTAB = 0
comptime UNIT_CGS = 1
comptime UNIT_TFQMR = 2
comptime UNIT_MINRES = 3


trait KrylovMap:
    """A matrix A as its product; `dst` is never the vector multiplied."""

    def apply(self, v: F32Ptr, dst: F32Ptr):
        """dst = A v."""
        ...


trait KrylovPair(KrylovMap):
    """A matrix with its transpose's product too (least squares)."""

    def apply_t(self, u: F32Ptr, dst: F32Ptr):
        """dst = A^T u."""
        ...


@always_inline
def _dot(a: F32Ptr, b: F32Ptr, n: Int) -> Float32:
    """U1."""
    var acc = Float32(0.0)
    for i in range(n):  # native data loop (over the elements, ascending)
        acc = tf_fma(a[unsafe_offset=i], b[unsafe_offset=i], acc)
    return acc


@always_inline
def _cells[CELL: Int, S: Int, T: Int](w: F32Ptr, d: F32Ptr, a: F32Ptr, b: F32Ptr, n: Int):
    """d[i] = the cell of (d, a, b) at i."""
    for i in range(n):  # native data loop (over the elements)
        d[unsafe_offset=i] = kry_cell[CELL, S, T](w, d, a, b, i)


@always_inline
def _zero(d: F32Ptr, count: Int):
    for i in range(count):  # native data loop (over the words)
        d[unsafe_offset=i] = Float32(0.0)


@always_inline
def _root(x: Float32) -> Float32:
    return tf_sqrt(x) if x > Float32(0.0) else x


# ---------------------------------------------------------------- gmres and lgmres


@always_inline
def unit_lgmres_steps(n: Int, inner: Int, outer: Int) -> Int:
    """The most columns of the cycle: a space of more than n vectors holds nothing new."""
    return min(inner + outer, n)


@always_inline
def unit_lgmres_scratch(n: Int, inner: Int, outer: Int) -> Int:
    """The scratch: W, the basis (steps + 1 vectors), one more vector, a pass's coefficients, the small array, y, the
    vector each column was made from; then the kept corrections (outer vectors), which the caller leaves alone between
    the calls that share them."""
    var steps = unit_lgmres_steps(n, inner, outer)
    var small = steps * (steps + 1) + 2 * steps + steps + 1 + steps
    return KW_WORDS + (steps + 2) * n + (steps + 1) + small + 2 * steps + outer * n


@always_inline
def unit_lgmres[M: KrylovMap](A: M, b: F32Ptr, n: Int, inner: Int, outer: Int, rtol: Float32, x: F32Ptr, ws: F32Ptr,
                              mut held: Int, mut slot: Int):
    """x with |b - A x| <= rtol |b| where one cycle reaches it: `held` kept corrections first, then at most `inner`
    Krylov vectors, at most n in all. x / |x| is kept in the ring's `slot` (outer > 0)."""
    var at = LgmresPlaces(n, inner, outer)
    var bound = Float32(0.0)
    if not lgmres_open(at, b, n, rtol, x, ws, bound):
        return
    var columns = 0
    var candidate = 0
    while columns < at.steps and candidate < held + inner:  # small-loop(over the space's vectors, each from the last)
        A.apply(lgmres_vector(at, n, ws, held, columns, candidate), ws.unsafe_offset(at.image))
        if not lgmres_take(at, n, ws, held, bound, columns, candidate):
            break
    lgmres_close(at, n, outer, ws, x, columns, held, slot)


# THE CYCLE IN PARTS, between one product and the next: `unit_lgmres` runs them in a loop, spectral/krylov_nest.mojo, whose
# products are solves of their own, one at a time.


struct LgmresPlaces(ImplicitlyCopyable, Movable):
    """Where a cycle's parts stand in its scratch (`unit_lgmres_scratch`); the basis is at KW_WORDS."""

    var steps: Int
    var ld: Int
    var image: Int      # the vector A z
    var c: Int
    var small: Int
    var right: Int
    var y: Int
    var made_from: Int
    var kept: Int

    @always_inline
    def __init__(out self, n: Int, inner: Int, outer: Int):
        self.steps = unit_lgmres_steps(n, inner, outer)
        self.ld = self.steps + 1
        self.image = KW_WORDS + self.ld * n
        self.c = self.image + n
        self.small = self.c + self.ld
        self.right = self.small + self.steps * self.ld + 2 * self.steps
        self.y = self.right + self.ld + self.steps
        self.made_from = self.y + self.steps
        self.kept = self.made_from + self.steps


@always_inline
def lgmres_open(at: LgmresPlaces, b: F32Ptr, n: Int, rtol: Float32, x: F32Ptr, w: F32Ptr, mut bound: Float32) -> Bool:
    """x = 0 and the first vector of the space; False: b is 0 or out of range, and x = 0 is the answer."""
    _zero(w, KW_WORDS)
    _zero(x, n)
    w[unsafe_offset=GA_LD] = Float32(at.ld)
    w[unsafe_offset=GA_T] = _dot(b, b, n)
    kry_step[KS_GM_START](w, w.unsafe_offset(at.small), w, 0)
    var start = w[unsafe_offset=at.right]
    if not (start > Float32(0.0) and start <= KRY_HUGE):
        return False
    _cells[KC_SCALE, GA_INV, 0](w, w.unsafe_offset(KW_WORDS), b, b, n)
    bound = tf_mul(rtol, start)
    return True


@always_inline
def lgmres_vector(at: LgmresPlaces, n: Int, w: F32Ptr, held: Int, columns: Int, candidate: Int) -> F32Ptr:
    """The vector the next column is made from: a kept correction; then the start; then the newest vector of the basis."""
    if candidate < held:
        return w.unsafe_offset(at.kept).unsafe_offset(candidate * n)
    return w.unsafe_offset(KW_WORDS).unsafe_offset((0 if candidate == held else columns) * n)


@always_inline
def lgmres_take(at: LgmresPlaces, n: Int, w: F32Ptr, held: Int, bound: Float32, mut columns: Int, mut candidate: Int) -> Bool:
    """The vector's image, at `at.image`, becomes the next column. False: the cycle ends."""
    var V = w.unsafe_offset(KW_WORDS)
    var wv = w.unsafe_offset(at.image)
    var c = w.unsafe_offset(at.c)
    var small = w.unsafe_offset(at.small)
    var right = w.unsafe_offset(at.right)
    var krylov = candidate - held
    var place = 0 if krylov == 0 else columns
    w[unsafe_offset=GA_H0] = _dot(wv, wv, n)
    for again in range(2):  # small-loop(the classical Gram-Schmidt, twice)
        for i in range(columns + 1):  # small-loop(over the basis)
            c[unsafe_offset=i] = _dot(V.unsafe_offset(i * n), wv, n)
        for i in range(columns + 1):  # small-loop(over the basis)
            var f = -c[unsafe_offset=i]
            for e in range(n):  # native data loop (over the elements)
                wv[unsafe_offset=e] = tf_fma(f, V[unsafe_offset=i * n + e], wv[unsafe_offset=e])
        if again == 0:
            kry_step[KS_GA_SET](w, small, c, columns)
        else:
            kry_step[KS_GA_ADD](w, small, c, columns)
    w[unsafe_offset=GA_H1] = _dot(wv, wv, n)
    var before = right[unsafe_offset=columns]
    kry_step[KS_GM_ROTATE](w, small, w, columns)
    var state = w[unsafe_offset=GA_STATE]
    if not (state <= KRY_HUGE):
        return False  # out of float32's range: the columns before it answer
    if state < Float32(0.0) and not (small[unsafe_offset=columns * at.ld + columns] > tf_mul(KRY_EPS, _root(w[unsafe_offset=GA_H0]))):
        # U2: nothing new in this image
        right[unsafe_offset=columns] = before
        candidate += 1
        return krylov < 0
    w[unsafe_offset=at.made_from + columns] = Float32(candidate if krylov < 0 else held + place)
    columns += 1
    if state <= bound:  # (an exact solution is -1)
        return False
    _cells[KC_SCALE, GA_INV, 0](w, V.unsafe_offset(columns * n), wv, wv, n)
    candidate += 1
    return True


@always_inline
def lgmres_close(at: LgmresPlaces, n: Int, outer: Int, w: F32Ptr, x: F32Ptr, columns: Int, mut held: Int, mut slot: Int):
    """x from the columns made, and x / |x| into the ring."""
    var V = w.unsafe_offset(KW_WORDS)
    var y = w.unsafe_offset(at.y)
    var made_from = w.unsafe_offset(at.made_from)
    var kept = w.unsafe_offset(at.kept)
    kry_step[KS_GM_SOLVE](w, w.unsafe_offset(at.small), y, columns)
    for k in range(columns):  # small-loop(over the space's vectors)
        var from_ = Int(made_from[unsafe_offset=k])
        var z = kept.unsafe_offset(from_ * n) if from_ < held else V.unsafe_offset((from_ - held) * n)
        var f = y[unsafe_offset=k]
        for e in range(n):  # native data loop (over the elements)
            x[unsafe_offset=e] = tf_fma(f, z[unsafe_offset=e], x[unsafe_offset=e])
    if outer < 1:
        return
    var size = _root(_dot(x, x, n))
    if not (size > Float32(0.0) and size <= KRY_HUGE):
        return
    var inverse = tf_div(Float32(1.0), size)
    for e in range(n):  # native data loop (over the elements)
        kept[unsafe_offset=slot * n + e] = tf_mul(inverse, x[unsafe_offset=e])
    slot = (slot + 1) % outer
    held = min(held + 1, outer)


# ---------------------------------------------------------------- the short recurrences


@always_inline
def unit_short_scratch(n: Int) -> Int:
    """W and the vectors of the method that has the most (cgs)."""
    return KW_WORDS + 8 * n


@always_inline
def unit_short[METHOD: Int, M: KrylovMap](A: M, b: F32Ptr, n: Int, maxiter: Int, rtol: Float32, x: F32Ptr, ws: F32Ptr):
    """x from 0 until the recurrence's residual meets rtol |b|, a breakdown (x stays the last one) or `maxiter` steps
    (tfqmr: half steps, as scipy counts them)."""
    _zero(ws, unit_short_scratch(n))
    _zero(x, n)
    comptime if METHOD == UNIT_MINRES:
        _unit_minres(A, b, n, maxiter, rtol, x, ws, ws.unsafe_offset(KW_WORDS))
    else:
        _unit_recurrence[METHOD](A, b, n, maxiter, rtol, x, ws, ws.unsafe_offset(KW_WORDS))


@always_inline
def _unit_recurrence[METHOD: Int, M: KrylovMap](A: M, b: F32Ptr, n: Int, maxiter: Int, rtol: Float32, x: F32Ptr,
                                                w: F32Ptr, r: F32Ptr):
    """bicgstab, cgs and tfqmr; w and the vectors from r on hold zeros on entry."""
    if not short_open[METHOD](b, n, rtol, w, r):
        return
    comptime if METHOD == UNIT_TFQMR:
        A.apply(r.unsafe_offset(SV_U * n), r.unsafe_offset(SV_Q * n))
        tfqmr_opened(n, w, r)
    for j in range(maxiter):  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if METHOD == UNIT_BICGSTAB:
            bicgstab_first(n, w, r, j)
            A.apply(r.unsafe_offset(SV_P * n), r.unsafe_offset(SV_V * n))
            bicgstab_second(n, w, r)
            A.apply(r, r.unsafe_offset(SV_T * n))
            bicgstab_third(n, x, w, r)
        elif METHOD == UNIT_CGS:
            cgs_first(n, w, r, j)
            A.apply(r.unsafe_offset(SV_P * n), r.unsafe_offset(SV_V * n))
            cgs_second(n, x, w, r)
            A.apply(x, r)
            cgs_third(b, n, w, r)
        else:
            if tfqmr_half(n, maxiter, x, w, r, j):
                A.apply(r.unsafe_offset(SV_U * n), r.unsafe_offset(SV_Q * n))
                if j % 2 == 1:
                    tfqmr_odd(n, w, r)
        if w[unsafe_offset=KW_STATE] != Float32(0.0):
            break


# THE RECURRENCES IN PARTS, between one product and the next, as the cycle's above. The vectors behind the residual r, by
# their numbers:
comptime SV_P = 1
comptime SV_V = 2
comptime SV_T = 3
comptime SV_SHADOW = 4
comptime SV_U = 5
comptime SV_Q = 6


@always_inline
def short_open[METHOD: Int](b: F32Ptr, n: Int, rtol: Float32, w: F32Ptr, r: F32Ptr) -> Bool:
    """The start of bicgstab, cgs or tfqmr (whose first product, A u into q, comes next, then `tfqmr_opened`). False: b is 0
    or out of range, and x = 0 is the answer."""
    _cells[KC_COPY, 0, 0](w, r, b, b, n)
    w[unsafe_offset=KW_RR] = _dot(r, r, n)
    var size = _root(w[unsafe_offset=KW_RR])
    if not (size > Float32(0.0) and size <= KRY_HUGE):
        return False
    w[unsafe_offset=KW_ATOL] = tf_mul(rtol, size)
    comptime if METHOD == UNIT_TFQMR:
        # r stays the start's residual; u, its image q, v, the recurrence's residual p and the direction t
        kry_step[KS_TF_OPEN](w, w, w, 0)
        _cells[KC_COPY, 0, 0](w, r.unsafe_offset(SV_U * n), r, r, n)
        _cells[KC_COPY, 0, 0](w, r.unsafe_offset(SV_P * n), r, r, n)
    else:
        _cells[KC_COPY, 0, 0](w, r.unsafe_offset(SV_SHADOW * n), r, r, n)
        w[unsafe_offset=KW_START] = w[unsafe_offset=KW_RR]
    return True


@always_inline
def bicgstab_first(n: Int, w: F32Ptr, r: F32Ptr, j: Int):
    """Step j up to its first product, A p into v."""
    w[unsafe_offset=KW_RHO] = _dot(r.unsafe_offset(SV_SHADOW * n), r, n)
    kry_step[KS_BI_BETA](w, w, w, j)
    _cells[KC_BI_P, KW_BETA, KW_OMEGA](w, r.unsafe_offset(SV_P * n), r, r.unsafe_offset(SV_V * n), n)


@always_inline
def bicgstab_second(n: Int, w: F32Ptr, r: F32Ptr):
    """Up to its second product, A r into t."""
    var v = r.unsafe_offset(SV_V * n)
    w[unsafe_offset=KW_RV] = _dot(r.unsafe_offset(SV_SHADOW * n), v, n)
    kry_step[KS_BI_ALPHA](w, w, w, 0)
    _cells[KC_AXMY, KW_ALPHA, 0](w, r, v, v, n)
    w[unsafe_offset=KW_SS] = _dot(r, r, n)
    kry_step[KS_BI_HALF](w, w, w, 0)


@always_inline
def bicgstab_third(n: Int, x: F32Ptr, w: F32Ptr, r: F32Ptr):
    """The rest of the step; KW_STATE says whether another follows."""
    var t = r.unsafe_offset(SV_T * n)
    w[unsafe_offset=KW_TS] = _dot(t, r, n)
    w[unsafe_offset=KW_TT] = _dot(t, t, n)
    kry_step[KS_BI_OMEGA](w, w, w, 0)
    _cells[KC_TWO, KW_ALPHA, KW_OMEGA](w, x, r.unsafe_offset(SV_P * n), r, n)
    _cells[KC_AXMY, KW_OMEGA, 0](w, r, t, t, n)
    w[unsafe_offset=KW_RR] = _dot(r, r, n)
    kry_step[KS_BI_DONE](w, w, w, 0)


@always_inline
def cgs_first(n: Int, w: F32Ptr, r: F32Ptr, j: Int):
    """Step j up to its first product, A p into v."""
    var u = r.unsafe_offset(SV_U * n)
    var q = r.unsafe_offset(SV_Q * n)
    w[unsafe_offset=KW_RHO] = _dot(r.unsafe_offset(SV_SHADOW * n), r, n)
    kry_step[KS_BC_BETA](w, w, w, j)
    _cells[KC_APB, KW_BETA, 0](w, u, r, q, n)
    _cells[KC_CGS_P, KW_BETA, 0](w, r.unsafe_offset(SV_P * n), u, q, n)


@always_inline
def cgs_second(n: Int, x: F32Ptr, w: F32Ptr, r: F32Ptr):
    """Up to its second product, A x into r."""
    var v = r.unsafe_offset(SV_V * n)
    var t = r.unsafe_offset(SV_T * n)
    var u = r.unsafe_offset(SV_U * n)
    var q = r.unsafe_offset(SV_Q * n)
    w[unsafe_offset=KW_RV] = _dot(r.unsafe_offset(SV_SHADOW * n), v, n)
    kry_step[KS_BI_ALPHA](w, w, w, 0)
    _cells[KC_AMB, KW_ALPHA, 0](w, q, u, v, n)
    _cells[KC_SUM, 0, 0](w, t, u, q, n)
    _cells[KC_AXPY, KW_ALPHA, 0](w, x, t, t, n)


@always_inline
def cgs_third(b: F32Ptr, n: Int, w: F32Ptr, r: F32Ptr):
    """The rest of the step; KW_STATE says whether another follows."""
    _cells[KC_LESS, 0, 0](w, r, b, b, n)
    w[unsafe_offset=KW_RR] = _dot(r, r, n)
    kry_step[KS_BI_DONE](w, w, w, 0)


@always_inline
def tfqmr_opened(n: Int, w: F32Ptr, r: F32Ptr):
    """After the first product."""
    var q = r.unsafe_offset(SV_Q * n)
    _cells[KC_COPY, 0, 0](w, r.unsafe_offset(SV_V * n), q, q, n)


@always_inline
def tfqmr_half(n: Int, maxiter: Int, x: F32Ptr, w: F32Ptr, r: F32Ptr, j: Int) -> Bool:
    """Half step j. True: a product follows, A u into q, and after an odd half step `tfqmr_odd`; False: the solve ends."""
    var p = r.unsafe_offset(SV_P * n)
    var v = r.unsafe_offset(SV_V * n)
    var t = r.unsafe_offset(SV_T * n)
    var u = r.unsafe_offset(SV_U * n)
    var q = r.unsafe_offset(SV_Q * n)
    var even = j % 2 == 0
    if even:
        w[unsafe_offset=KW_RV] = _dot(r, v, n)
    kry_step[KS_TF_COEF](w, w, w, j)
    _cells[KC_AXMY, KW_ALPHA, 0](w, p, q, q, n)
    _cells[KC_XPBY, KW_COEF, 0](w, t, u, u, n)
    w[unsafe_offset=KW_WW] = _dot(p, p, n)
    kry_step[KS_TF_TURN](w, w, w, j)
    _cells[KC_AXPY, KW_ETA, 0](w, x, t, t, n)
    if w[unsafe_offset=KW_STATE] != Float32(0.0) or j + 1 >= maxiter:
        return False
    if even:
        _cells[KC_AXMY, KW_ALPHA, 0](w, u, v, v, n)
    else:
        w[unsafe_offset=KW_RHO] = _dot(r, p, n)
        kry_step[KS_TF_BETA](w, w, w, 0)
        _cells[KC_XPBY, KW_BETA, 0](w, u, p, p, n)
        _cells[KC_TF_V, KW_BETA, 0](w, v, q, q, n)
    return True


@always_inline
def tfqmr_odd(n: Int, w: F32Ptr, r: F32Ptr):
    var q = r.unsafe_offset(SV_Q * n)
    _cells[KC_ADD, 0, 0](w, r.unsafe_offset(SV_V * n), q, q, n)


@always_inline
def _unit_minres[M: KrylovMap](A: M, b: F32Ptr, n: Int, maxiter: Int, rtol: Float32, x: F32Ptr, w: F32Ptr,
                               room: F32Ptr):
    """minres for a symmetric A; w and `room` (6 vectors) hold zeros on entry."""
    var r1 = room
    var r2 = room.unsafe_offset(n)
    var spare = room.unsafe_offset(2 * n)
    var v = room.unsafe_offset(3 * n)
    var last = room.unsafe_offset(4 * n)
    var before = room.unsafe_offset(5 * n)
    if not minres_open(b, n, maxiter, rtol, w, r2):
        return
    for itn in range(1, maxiter + 1):  # small-loop(over the iterations, at most maxiter: a setting)
        minres_first(n, w, r2, v, itn)
        A.apply(v, spare)
        minres_second(n, x, w, r1, r2, spare, v, last, before, itn)
        var freed = r1
        r1 = r2
        r2 = spare
        spare = freed
        var newest = before
        before = last
        last = newest
        if w[unsafe_offset=MR_STATE] != Float32(0.0):
            break


@always_inline
def minres_open(b: F32Ptr, n: Int, maxiter: Int, rtol: Float32, w: F32Ptr, r2: F32Ptr) -> Bool:
    """False: b is 0 or out of range, and x = 0 is the answer."""
    w[unsafe_offset=MR_RTOL] = rtol
    w[unsafe_offset=MR_LIMIT] = Float32(maxiter)
    _cells[KC_COPY, 0, 0](w, r2, b, b, n)
    w[unsafe_offset=MR_BETA2] = _dot(r2, r2, n)
    return w[unsafe_offset=MR_BETA2] > Float32(0.0) and w[unsafe_offset=MR_BETA2] <= KRY_HUGE


@always_inline
def minres_first(n: Int, w: F32Ptr, r2: F32Ptr, v: F32Ptr, itn: Int):
    """Step itn (from 1) up to its product, A v into `spare`."""
    kry_step[KS_MR_BEGIN](w, w, w, itn)
    _cells[KC_SCALE, MR_S, 0](w, v, r2, r2, n)


@always_inline
def minres_second(n: Int, x: F32Ptr, w: F32Ptr, r1: F32Ptr, r2: F32Ptr, spare: F32Ptr, v: F32Ptr, last: F32Ptr,
                  before: F32Ptr, itn: Int):
    """The rest of the step; MR_STATE says whether another follows. Then r1, r2, spare are the old r2, spare, r1, and last
    and before change places."""
    _cells[KC_MR_Y, MR_SHIFT, MR_RATIO](w, spare, v, r1, n)
    w[unsafe_offset=MR_ALFA] = _dot(v, spare, n)
    kry_step[KS_MR_ALFA](w, w, w, itn)
    _cells[KC_AXMY, MR_RATIO, 0](w, spare, r2, r2, n)
    w[unsafe_offset=MR_BETA2] = _dot(spare, spare, n)
    kry_step[KS_MR_ROTATE](w, w, w, itn)
    _cells[KC_MR_W, MR_OLDEPS, MR_DELTA](w, before, v, last, n)
    _cells[KC_AXPY, MR_PHI, 0](w, x, before, before, n)
    w[unsafe_offset=MR_XX] = _dot(x, x, n)
    kry_step[KS_MR_TEST](w, w, w, itn)


# ---------------------------------------------------------------- lsmr


@always_inline
def unit_lsmr_scratch(rows: Int, cols: Int) -> Int:
    return KW_WORDS + 2 * rows + 4 * cols


@always_inline
def unit_lsmr[M: KrylovPair](A: M, b: F32Ptr, rows: Int, cols: Int, atol: Float32, btol: Float32, conlim: Float32,
                            maxiter: Int, x: F32Ptr, ws: F32Ptr) -> Int:
    """scipy.sparse.linalg.lsmr from x = 0, without damping; the iterations made."""
    var w = ws
    var u = w.unsafe_offset(KW_WORDS)
    var au = u.unsafe_offset(rows)
    var v = au.unsafe_offset(rows)
    var atu = v.unsafe_offset(cols)
    var h = atu.unsafe_offset(cols)
    var hbar = h.unsafe_offset(cols)
    _zero(w, unit_lsmr_scratch(rows, cols))
    _zero(x, cols)
    w[unsafe_offset=BD_ATOL] = atol
    w[unsafe_offset=BD_BTOL] = btol
    w[unsafe_offset=BD_CTOL] = tf_div(Float32(1.0), conlim) if conlim > Float32(0.0) else Float32(0.0)
    w[unsafe_offset=BD_LIMIT] = Float32(maxiter)
    _cells[KC_COPY, 0, 0](w, u, b, b, rows)
    w[unsafe_offset=BD_BB] = _dot(u, u, rows)
    var k = 0
    if kry_square_outside(w[unsafe_offset=BD_BB]):  # U3; once a solve, the tolerances are relative to b and A
        var largest = Float32(0.0)
        for i in range(rows):  # native data loop (over the rows)
            largest = max(largest, abs(b[unsafe_offset=i]))
        k = kry_exponent(largest)
        if k != 0:
            for i in range(rows):  # native data loop (over the rows)
                u[unsafe_offset=i] = tf_ldexp(b[unsafe_offset=i], k)
            w[unsafe_offset=BD_BB] = _dot(u, u, rows)
    w[unsafe_offset=BD_NORMB] = w[unsafe_offset=BD_BB]
    kry_step[KS_BD_BETA](w, w, w, 0)
    _cells[KC_SCALE, BD_IB, 0](w, u, u, u, rows)
    A.apply_t(u, v)
    w[unsafe_offset=BD_AA] = _dot(v, v, cols)
    kry_step[KS_BD_ALFA](w, w, w, 0)
    _cells[KC_SCALE, BD_IA, 0](w, v, v, v, cols)
    _cells[KC_COPY, 0, 0](w, h, v, v, cols)
    kry_step[KS_LM_BEGIN](w, w, w, 0)
    if not (w[unsafe_offset=LM_NORMAR] > Float32(0.0) and w[unsafe_offset=LM_NORMAR] <= KRY_HUGE):
        return 0
    var itn = 0
    while itn < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        itn += 1
        A.apply(v, au)
        _cells[KC_XMBY, BD_ALFA, 0](w, u, au, au, rows)
        w[unsafe_offset=BD_BB] = _dot(u, u, rows)
        kry_step[KS_BD_BETA](w, w, w, 0)
        _cells[KC_SCALE, BD_IB, 0](w, u, u, u, rows)
        A.apply_t(u, atu)
        _cells[KC_KEEP, BD_BETA, 0](w, v, atu, atu, cols)
        w[unsafe_offset=BD_AA] = _dot(v, v, cols)
        kry_step[KS_BD_ALFA](w, w, w, 0)
        _cells[KC_SCALE, BD_IA, 0](w, v, v, v, cols)
        kry_step[KS_LM_ROTATE](w, w, w, itn)
        _cells[KC_XPBY, LM_C1, 0](w, hbar, h, h, cols)
        _cells[KC_AXPY, LM_C2, 0](w, x, hbar, hbar, cols)
        _cells[KC_XPBY, LM_C3, 0](w, h, v, v, cols)
        w[unsafe_offset=BD_XX] = _dot(x, x, cols)
        kry_step[KS_LM_TEST](w, w, w, itn)
        if w[unsafe_offset=BD_STATE] != Float32(0.0):
            break
    if k != 0:
        for i in range(cols):  # native data loop (over the unknowns)
            x[unsafe_offset=i] = tf_ldexp(x[unsafe_offset=i], -k)
    return itn
