# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A CONSISTENT START of F(t, y, y') = 0: from a state y0 and a guess s0 of its slope, the pair (y, s) with F(t0, y, s) = 0 that
moves only what the equations fix, and the gradient of a number in the pair taken back to y0, s0 and args.

WHAT MOVES. Q is the orthogonal projector onto the null space of M = dF/ds: the directions in which the slope does not enter
the equations, so the algebraic part of the state. The correction is one vector x of n numbers, y = y0 + Q x and
s = s0 + (I - Q) x: the algebraic components of the state and the slopes of the others. Where M has columns of zeros, as a
semi-explicit system's, Q is the diagonal of those columns, and the differential components of y0 stay to the bit. The
algebraic components' slopes stay as they were guessed: F does not fix them. Q is taken once, at the pair that was given: where
the null space turns with the state, the pair is then a function of what was given and not of the iteration's path.

INDEX. dF/dx = J Q + M (I - Q) =: B, which is nonsingular exactly where the matrix pencil has index 1 (Griepentrog and Maerz,
Differential-Algebraic Equations and Their Numerical Treatment, 1986). B is scaled, rows then columns, by its largest entries;
singular, or of a condition number above 2^22 (in float64 2^51), the start is refused (DAE_INDEX).

THE WORD W (lane S10c, 2027-01-01) of a start, and of its gradient (lane w1467), is float32, or a float64 as its 64 bits (dae/system.mojo).

THE RANK of M: Gram and Schmidt's process on its rows, each first scaled to a largest entry of 1, the longest remaining row
next, each made orthogonal to the earlier ones a second time through Q itself; a remainder under 2^-18 (in float64 2^-47) is 0. Entries of Q within
as much of 0 or 1 are 0 or 1.

THE ITERATION: Newton's with fresh matrices, the step halved until the next correction by the same matrix is smaller (the
natural monotonicity test: Deuflhard, Newton Methods for Nonlinear Problems, 2.1), to the rounding of the state or until a
correction under a tenth of the tolerances shrinks no more.

THE GRADIENT is that of the pair as defined above, whatever M is. With a number's gradient (yb, sb) in the pair, B^T nu =
Q yb + (I - Q) sb gives, Q held, y1 = yb - J^T nu in y0, s1 = sb - M^T nu in s0 and -(dF/dargs)^T nu in args. Where M is not a matrix
of numbers Q moves with (y0, s0, args) too: dQ = -(M+ dM Q) - (M+ dM Q)^T for a rank that holds, M+ the pseudoinverse, and the pair
moves by (dQ x, -dQ x). So the gradient has in addition that of
  - p^T M (y - y0) + q^T M s1,   B0^T p = y1,   B0^T q = s - s0,
in the M of the given pair, p, q and the vectors held (`dae_form_pull`); B0 is B there. docs/families/dae.md derives it.

One thread; the caller's words only; no state."""
from core.lu_inverse import lu_inverse
from dae.system import (
    dae_evaluate, dae_form_pull, dae_form_scratch, dae_load_args, dae_mass_moves, dae_matrices, dae_pull, dae_residual,
    dae_scratch_head,
)
from optimize.asked_step_cells import SR_LEN, step_asked, step_report, step_run_begins
from optimize.words import (
    IC_DIR, IV_ASKS, IV_ASK_POINT, IV_ASK_ROOM, IV_ASK_ROWS, IV_COUNT, IV_FUN_SLOTS, IV_N, IV_NARGS, IV_PB,
)
from core.width_words import uabs, ueq, ugt, ule, ult, uneg
from pkpd.bodies import FPtr, IPtr
from pkpd.ode_bodies import _rounding_norm
from pkpd.width_steps import WPtr, oa, ofinite, ofma, oint, om, omax, onum, oq, os, osqrt

@always_inline
def dae_start_room(n: Int, slots: Int) -> Int:
    """`dae_start_words` of n components whose programs' scratch is IV_FUN_SLOTS = `slots` words, for the entry's count."""
    return _VECTORS * n + 4 * n * n + dae_scratch_head(n) + slots


comptime DAE_START_OK = 0
comptime DAE_INDEX = 1     # the index is above 1, or the algebraic equations are singular at the start
comptime DAE_NO_START = 2  # no consistent pair was reached

comptime _MAXITER = 40
comptime _LEAST_PART = 0.0009765625     # 2^-10: the shortest part of a Newton step tried
comptime _NOISE = 0.1


@always_inline
def _small[W: DType]() -> Scalar[W]:
    """2^-18 of float32's 24 digits, 2^-47 of float64's 53: what is 0 in the rank and in Q."""
    return onum[W, 7.105427357601002e-15]() if W == DType.uint64 else onum[W, 3.814697265625e-06]()


@always_inline
def _small2[W: DType]() -> Scalar[W]:
    """Its square."""
    return onum[W, 5.048709793414476e-29]() if W == DType.uint64 else onum[W, 1.4551915228366852e-11]()


@always_inline
def _most_condition[W: DType]() -> Scalar[W]:
    """2^22, and 2^51: two digits under the word's own."""
    return onum[W, 2251799813685248.0]() if W == DType.uint64 else onum[W, 4194304.0]()



# the vectors of n words at the workspace's head
comptime SB_Y = 0      # the pair
comptime SB_S = 1
comptime _F = 2        # the residual
comptime _X = 3        # the correction, and its part Q x
comptime _QX = 4
comptime _YT = 5       # the pair tried
comptime _ST = 6
comptime _X2 = 7
comptime _RS = 8       # the scales of B's rows and columns
comptime _CS = 9
comptime _VECTORS = 10


@always_inline
def dae_start_words(spec: IPtr) -> Int:
    return dae_start_room(Int(spec[unsafe_offset=IV_N]), Int(spec[unsafe_offset=IV_FUN_SLOTS]))


@fieldwise_init
struct _Places(Copyable, Movable):
    """The matrices' places behind the vectors: J, Q, B and B's inverse, then the scratch."""

    var n: Int
    var j: Int
    var q: Int
    var b: Int
    var w: Int
    var r: Int


@always_inline
def _places(n: Int) -> _Places:
    var j = _VECTORS * n
    return _Places(n, j, j + n * n, j + 2 * n * n, j + 3 * n * n, j + 4 * n * n)


def _projector[W: DType, //](ws: WPtr[W], P: _Places):
    """Q of M = ws[P.r ..] into ws[P.q ..]; ws[P.b ..] is scratch."""
    var n = P.n
    var zero = oint[W](0)
    var one = oint[W](1)
    for i in range(n):
        var most = zero
        for k in range(n):
            most = omax(most, uabs(ws[unsafe_offset=P.r + i + k * n]))
        for k in range(n):
            ws[unsafe_offset=P.b + i + k * n] = oq(ws[unsafe_offset=P.r + i + k * n], most) if ugt(most, zero) else zero
            ws[unsafe_offset=P.q + i + k * n] = one if i == k else zero
    for _ in range(n):  # small-loop(at most the rank of M)
        var best = 0
        var size = zero
        for i in range(n):
            var total = zero
            for k in range(n):
                total = ofma(ws[unsafe_offset=P.b + i + k * n], ws[unsafe_offset=P.b + i + k * n], total)
            if ugt(total, size):
                size = total
                best = i
        if ule(size, _small2[W]()):
            break
        # the row through Q, which takes the earlier rows' directions out of it once more
        size = zero
        for i in range(n):
            var acc = zero
            for k in range(n):
                acc = ofma(ws[unsafe_offset=P.q + i + k * n], ws[unsafe_offset=P.b + best + k * n], acc)
            ws[unsafe_offset=_X2 * n + i] = acc
            size = ofma(acc, acc, size)
        for k in range(n):
            ws[unsafe_offset=P.b + best + k * n] = zero
        if ule(size, _small2[W]()):
            continue
        var length = osqrt(size)
        for i in range(n):
            ws[unsafe_offset=_X2 * n + i] = oq(ws[unsafe_offset=_X2 * n + i], length)
        for i in range(n):
            var along = zero
            for k in range(n):
                along = ofma(ws[unsafe_offset=P.b + i + k * n], ws[unsafe_offset=_X2 * n + k], along)
            for k in range(n):
                ws[unsafe_offset=P.b + i + k * n] = ofma(uneg(along), ws[unsafe_offset=_X2 * n + k], ws[unsafe_offset=P.b + i + k * n])
                ws[unsafe_offset=P.q + i + k * n] = ofma(uneg(ws[unsafe_offset=_X2 * n + i]), ws[unsafe_offset=_X2 * n + k],
                                                         ws[unsafe_offset=P.q + i + k * n])
    for k in range(n * n):
        var v = ws[unsafe_offset=P.q + k]
        if ult(uabs(v), _small[W]()):
            ws[unsafe_offset=P.q + k] = zero
        elif ult(uabs(os(v, one)), _small[W]()):
            ws[unsafe_offset=P.q + k] = one


@always_inline
def _onenorm[W: DType, //](a: WPtr[W], at: Int, n: Int) -> Scalar[W]:
    """The greatest column sum of |a| (pkpd/bodies.mojo `pk_onenorm`'s statements, over the word)."""
    var best = oint[W](0)
    for j in range(n):
        var s = oint[W](0)
        for i in range(n):
            s = oa(s, uabs(a[unsafe_offset=at + i + j * n]))
        if ugt(s, best):
            best = s
    return best


def _factored[W: DType, //](ws: WPtr[W], piv: IPtr, P: _Places) -> Bool:
    """After J, M and Q: the inverse of the scaled B at ws[P.w ..]; False where B is singular (module note)."""
    var n = P.n
    var zero = oint[W](0)
    for k in range(n):
        for i in range(n):
            # B = J Q + M (I - Q) = M + (J - M) Q
            var acc = ws[unsafe_offset=P.r + i + k * n]
            for e in range(n):
                acc = ofma(os(ws[unsafe_offset=P.j + i + e * n], ws[unsafe_offset=P.r + i + e * n]),
                           ws[unsafe_offset=P.q + e + k * n], acc)
            ws[unsafe_offset=P.b + i + k * n] = acc
    for i in range(n):
        var most = zero
        for k in range(n):
            most = omax(most, uabs(ws[unsafe_offset=P.b + i + k * n]))
        if not ugt(most, zero) or not ofinite(most):
            return False
        ws[unsafe_offset=_RS * n + i] = oq(oint[W](1), most)
        for k in range(n):
            ws[unsafe_offset=P.b + i + k * n] = oq(ws[unsafe_offset=P.b + i + k * n], most)
    for k in range(n):
        var most = zero
        for i in range(n):
            most = omax(most, uabs(ws[unsafe_offset=P.b + i + k * n]))
        if not ugt(most, zero):
            return False
        ws[unsafe_offset=_CS * n + k] = oq(oint[W](1), most)
        for i in range(n):
            ws[unsafe_offset=P.b + i + k * n] = oq(ws[unsafe_offset=P.b + i + k * n], most)
    var size = _onenorm(ws, P.b, n)
    if lu_inverse(ws, P.b, ws, P.w, n, piv, 0) != Int32(0):
        return False
    return ule(om(size, _onenorm(ws, P.w, n)), _most_condition[W]())


@always_inline
def _correction[W: DType, //](ws: WPtr[W], P: _Places, dst: Int):
    """x = -B^-1 F into the vector `dst`."""
    var n = P.n
    for i in range(n):
        var acc = oint[W](0)
        for k in range(n):
            acc = ofma(ws[unsafe_offset=P.w + i + k * n], om(ws[unsafe_offset=_RS * n + k], ws[unsafe_offset=_F * n + k]), acc)
        ws[unsafe_offset=dst * n + i] = uneg(om(ws[unsafe_offset=_CS * n + i], acc))


@always_inline
def _transposed[W: DType, //](ws: WPtr[W], P: _Places, src: Int, dst: Int):
    """B^-T of the vector `src` into the vector `dst`: the inverse is transposed, and the two scales change places."""
    var n = P.n
    for i in range(n):
        var acc = oint[W](0)
        for k in range(n):
            acc = ofma(ws[unsafe_offset=P.w + k + i * n], om(ws[unsafe_offset=_CS * n + k], ws[unsafe_offset=src * n + k]), acc)
        ws[unsafe_offset=dst * n + i] = om(ws[unsafe_offset=_RS * n + i], acc)


@always_inline
def _size[W: DType, //](prm: WPtr[W], pb: Int, ws: WPtr[W], n: Int, x: Int) -> Scalar[W]:
    """A correction's root mean square over atol + rtol max(|y|, |s|); a component that does not move is 0, with an atol of 0 too."""
    var total = oint[W](0)
    for i in range(n):
        if ueq(ws[unsafe_offset=x * n + i], oint[W](0)):
            continue
        var most = omax(uabs(ws[unsafe_offset=SB_Y * n + i]), uabs(ws[unsafe_offset=SB_S * n + i]))
        var part = oq(ws[unsafe_offset=x * n + i], ofma(most, prm[unsafe_offset=pb + i], prm[unsafe_offset=pb + n + i]))
        total = ofma(part, part, total)
    return osqrt(oq(total, oint[W](n)))


@always_inline
def _moved[W: DType, //](ws: WPtr[W], n: Int, part: Scalar[W], y: Int, s: Int):
    """The pair moved by `part` of the correction, into the vectors `y` and `s`."""
    for i in range(n):
        var state = ws[unsafe_offset=_QX * n + i]
        ws[unsafe_offset=y * n + i] = ofma(part, state, ws[unsafe_offset=SB_Y * n + i])
        ws[unsafe_offset=s * n + i] = ofma(part, os(ws[unsafe_offset=_X * n + i], state), ws[unsafe_offset=SB_S * n + i])


def _consistent[IMPLICIT: Bool, ASKS: Bool, W: DType](prm: WPtr[W], spec: IPtr, ws: WPtr[W], piv: IPtr, P: _Places, t: Scalar[W]) -> Int:
    """`t`: the solver's time of the pair, 0 but for a pair after a reset."""
    var n = P.n
    var pb = Int(spec[unsafe_offset=IV_PB])
    var least = _rounding_norm(prm[unsafe_offset=pb])
    dae_evaluate[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, t, SB_Y * n, SB_S * n)
    if not dae_residual[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, _F * n):
        return DAE_NO_START
    for turn in range(_MAXITER):  # driver-loop: over the Newton steps
        # (the scratch and the residual are the pair's: the evaluation above, or the one the last step was accepted by)
        dae_matrices[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, P.j)
        comptime if ASKS:
            if step_asked(rebind[FPtr](ws.unsafe_offset(P.r + dae_scratch_head(n)))):
                return DAE_START_OK  # (this run is made again with the answer: `dae_start_asked_unit`)
        if turn == 0:
            _projector(ws, P)
        if not _factored(ws, piv, P):
            return DAE_INDEX
        _correction(ws, P, _X)
        for i in range(n):
            var acc = oint[W](0)
            for k in range(n):
                acc = ofma(ws[unsafe_offset=P.q + i + k * n], ws[unsafe_offset=_X * n + k], acc)
            ws[unsafe_offset=_QX * n + i] = acc
        var size = _size(prm, pb, ws, n, _X)
        if ule(size, least):
            _moved(ws, n, oint[W](1), SB_Y, SB_S)
            return DAE_START_OK
        var part = oint[W](1)
        while True:  # driver-loop: over the halvings of one step (at most eleven)
            _moved(ws, n, part, _YT, _ST)
            dae_evaluate[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, t, _YT * n, _ST * n)
            var finite = dae_residual[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, _ST * n, _F * n)
            comptime if ASKS:
                if step_asked(rebind[FPtr](ws.unsafe_offset(P.r + dae_scratch_head(n)))):
                    return DAE_START_OK
            if finite:
                _correction(ws, P, _X2)
                if ule(_size(prm, pb, ws, n, _X2), om(os(oint[W](1), om(onum[W, 0.25](), part)), size)):
                    break
            if ule(size, onum[W, _NOISE]()):
                return DAE_START_OK  # (the correction is the rounding of the equations: the pair stands)
            part = om(onum[W, 0.5](), part)
            if ult(part, onum[W, _LEAST_PART]()):
                return DAE_NO_START
        for i in range(2 * n):
            ws[unsafe_offset=SB_Y * n + i] = ws[unsafe_offset=_YT * n + i]
    return DAE_NO_START


def dae_start_unit[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](
    prm: WPtr[W], spec: IPtr, ws: WPtr[W], piv: IPtr, y0: WPtr[W], yp0: WPtr[W], guessed: Bool, pair: WPtr[W], first: WPtr[W], slope: WPtr[W]) -> Int:
    """One state's consistent pair (y, y'), 2 n words, into `pair`, and its two halves once more into `first` and `slope`.
    `yp0`: the guess, read where `guessed`; else 0. Returns DAE_START_*; without a pair they hold where the iteration stopped."""
    var n = Int(spec[unsafe_offset=IV_N])
    var P = _places(n)
    var along = prm[unsafe_offset=IC_DIR]
    comptime if not ASKS:  # (a replayed program is given args where it is replayed)
        dae_load_args[IMPLICIT, W](prm, spec, n, ws, P.r)
    for i in range(n):
        ws[unsafe_offset=SB_Y * n + i] = y0[unsafe_offset=i]
        ws[unsafe_offset=SB_S * n + i] = om(along, yp0[unsafe_offset=i]) if guessed else oint[W](0)
    var status = _consistent[IMPLICIT, ASKS, W](prm, spec, ws, piv, P, oint[W](0))
    for i in range(n):
        pair[unsafe_offset=i] = ws[unsafe_offset=SB_Y * n + i]
        pair[unsafe_offset=n + i] = om(along, ws[unsafe_offset=SB_S * n + i])
        first[unsafe_offset=i] = ws[unsafe_offset=SB_Y * n + i]
        slope[unsafe_offset=i] = pair[unsafe_offset=n + i]
    return status


def dae_settled[IMPLICIT: Bool, W: DType](prm: WPtr[W], spec: IPtr, ws: WPtr[W], piv: IPtr, t: Scalar[W], y: WPtr[W], slope: WPtr[W]) -> Int:
    """A state after a reset (lane S5a; optimize/hybrid_body.mojo): the consistent pair nearest to y and the guess `slope`, both the solver's, at its time t:
    y in place, and its slope at ws[SB_S n ..], where dae/stepper.mojo `anew` reads it. `ws`: `dae_start_words`; `piv`: n ints. Returns DAE_START_*."""
    var n = Int(spec[unsafe_offset=IV_N])
    var P = _places(n)
    dae_load_args[IMPLICIT, W](prm, spec, n, ws, P.r)
    for i in range(n):
        ws[unsafe_offset=SB_Y * n + i] = y[unsafe_offset=i]
        ws[unsafe_offset=SB_S * n + i] = slope[unsafe_offset=i]
    var status = _consistent[IMPLICIT, False, W](prm, spec, ws, piv, P, t)
    for i in range(n):
        y[unsafe_offset=i] = ws[unsafe_offset=SB_Y * n + i]
    return status


#: a state's int32 words of a replayed start: its DAE_START_*, then the report of the run (optimize/asked_step_cells.mojo SR_*)
comptime DAE_ASKED_INTS = 1 + SR_LEN


def dae_start_asked_unit[IMPLICIT: Bool](prm: FPtr, spec: IPtr, ws: FPtr, piv: IPtr, y0: FPtr, yp0: FPtr, guessed: Bool, pair: FPtr,
                                         first: FPtr, slope: FPtr, told: IPtr, which: Int, start: Bool):
    """`dae_start_unit` for programs that call the library: one run of a round, from what was given, its evaluations answered by the
    tape of state `which` until one is not (optimize/asked_step_cells.mojo; a start has no step to keep, so nothing is put back).
    `told`: DAE_ASKED_INTS words; the status and the pair are the state's once a run asked nothing. `ws` is kept from run to run."""
    var n = Int(spec[unsafe_offset=IV_N])
    var scr = ws.unsafe_offset(_places(n).r + dae_scratch_head(n))
    step_run_begins(scr, Int(spec[unsafe_offset=IV_ASKS]), Int(spec[unsafe_offset=IV_COUNT]), which,
                    Int(spec[unsafe_offset=IV_ASK_ROWS]), Int(spec[unsafe_offset=IV_ASK_POINT]), Int(spec[unsafe_offset=IV_ASK_ROOM]), start)
    told[unsafe_offset=0] = Int32(dae_start_unit[IMPLICIT, True](prm, spec, ws, piv, y0, yp0, guessed, pair, first, slope))
    step_report(scr, told.unsafe_offset(1))


@always_inline
def dae_turn_words(spec: IPtr) -> Int:
    """The workspace of `dae_turn_unit`: the start's, what `dae_start_back` takes behind it, the pair and its halves."""
    return dae_start_words(spec) + dae_back_words(spec) + 4 * Int(spec[unsafe_offset=IV_N])


@always_inline
def dae_back_words(spec: IPtr) -> Int:
    """`dae_start_back`'s words at `theta`: args' gradient, then `dae_form_pull`'s."""
    return Int(spec[unsafe_offset=IV_NARGS]) + dae_form_scratch(spec)


def dae_turn_asked_unit[IMPLICIT: Bool](prm: FPtr, spec: IPtr, ws: FPtr, piv: IPtr, y0: FPtr, yp0: FPtr, guessed: Bool, given_y: FPtr,
                                        given_yp: FPtr, y_bar: FPtr, yp_bar: FPtr, args_bar: FPtr, told: IPtr, which: Int, start: Bool):
    """`dae_turn_unit` for programs that call the library (lane w1265): one run of a round, from what was given (`dae_start_asked_unit`)."""
    var n = Int(spec[unsafe_offset=IV_N])
    var scr = ws.unsafe_offset(_places(n).r + dae_scratch_head(n))
    step_run_begins(scr, Int(spec[unsafe_offset=IV_ASKS]), Int(spec[unsafe_offset=IV_COUNT]), which,
                    Int(spec[unsafe_offset=IV_ASK_ROWS]), Int(spec[unsafe_offset=IV_ASK_POINT]), Int(spec[unsafe_offset=IV_ASK_ROOM]), start)
    told[unsafe_offset=0] = Int32(dae_turn_unit[IMPLICIT, True](prm, spec, ws, piv, y0, yp0, guessed, given_y, given_yp, y_bar, yp_bar,
                                                                args_bar))
    step_report(scr, told.unsafe_offset(1))


def dae_turn_unit[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](
    prm: WPtr[W], spec: IPtr, ws: WPtr[W], piv: IPtr, y0: WPtr[W], yp0: WPtr[W], guessed: Bool, given_y: WPtr[W], given_yp: WPtr[W], y_bar: WPtr[W],
    yp_bar: WPtr[W], args_bar: WPtr[W]) -> Int:
    """The gradient of a number in one state's consistent pair, given as (given_y, given_yp), in y0, the guess and args: the
    pair is found again, then `dae_start_back`. Returns the start's status."""
    var n = Int(spec[unsafe_offset=IV_N])
    var count = Int(spec[unsafe_offset=IV_NARGS])
    var theta = dae_start_words(spec)
    var pair = theta + dae_back_words(spec)
    var status = dae_start_unit[IMPLICIT, ASKS, W](prm, spec, ws, piv, y0, yp0, guessed, ws.unsafe_offset(pair),
                                                   ws.unsafe_offset(pair + 2 * n), ws.unsafe_offset(pair + 3 * n))
    comptime if ASKS:
        if step_asked(rebind[FPtr](ws.unsafe_offset(_places(n).r + dae_scratch_head(n)))):
            return status  # (this run is made again with the answer)
    for i in range(n):
        y_bar[unsafe_offset=i] = given_y[unsafe_offset=i]
        yp_bar[unsafe_offset=i] = given_yp[unsafe_offset=i]
    for e in range(count):
        args_bar[unsafe_offset=e] = oint[W](0)
    if status == DAE_START_OK:
        dae_start_back[IMPLICIT, ASKS, W](prm, spec, ws, piv, ws.unsafe_offset(pair), y0, yp0, guessed, y_bar, yp_bar, args_bar, count, theta)
    return status


def dae_start_back[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](
    prm: WPtr[W], spec: IPtr, ws: WPtr[W], piv: IPtr, pair: WPtr[W], y0: WPtr[W], yp0: WPtr[W], guessed: Bool, y_bar: WPtr[W], yp_bar: WPtr[W],
    args_bar: WPtr[W], count: Int, theta: Int):
    """The gradient (y_bar, yp_bar) of a number in the pair taken back to y0 and y'0, in place, and args' share added to
    args_bar (`count` words); `theta`: the workspace's place of `dae_back_words`. The pair is `dae_start_unit`'s of `y0`, `yp0` and
    `guessed`. The matrices are made at the pair; where M is not a matrix of numbers also at what was given, before it for Q and
    after it for B0 (module note)."""
    var n = Int(spec[unsafe_offset=IV_N])
    var P = _places(n)
    var along = prm[unsafe_offset=IC_DIR]
    var moves = IMPLICIT or dae_mass_moves(spec)
    comptime if not ASKS:  # (a replayed program's points hold them)
        dae_load_args[IMPLICIT, W](prm, spec, n, ws, P.r)
    for e in range(count):
        ws[unsafe_offset=theta + e] = args_bar[unsafe_offset=e]
    for visit in range(0 if moves else 1, 3 if moves else 2):  # driver-loop: over what was given, the pair, what was given again
        for i in range(n):
            if visit == 1:
                ws[unsafe_offset=SB_Y * n + i] = pair[unsafe_offset=i]
                ws[unsafe_offset=SB_S * n + i] = om(along, pair[unsafe_offset=n + i])
            else:
                ws[unsafe_offset=SB_Y * n + i] = y0[unsafe_offset=i]
                ws[unsafe_offset=SB_S * n + i] = om(along, yp0[unsafe_offset=i]) if guessed else oint[W](0)
        dae_evaluate[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, oint[W](0), SB_Y * n, SB_S * n)
        dae_matrices[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, P.j)
        if visit == 0 or not moves:
            _projector(ws, P)
        if visit == 0:
            continue
        _ = _factored(ws, piv, P)  # (the pair was found through the same matrices)
        if visit == 1:
            for i in range(n):  # Q yb + (I - Q) sb, sb = the gradient in the solver's slope
                var acc = om(along, yp_bar[unsafe_offset=i])
                for k in range(n):
                    acc = ofma(ws[unsafe_offset=P.q + i + k * n], os(y_bar[unsafe_offset=k], om(along, yp_bar[unsafe_offset=k])), acc)
                ws[unsafe_offset=_X * n + i] = acc
            _transposed(ws, P, _X, _X2)  # nu
            dae_pull[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, _X2 * n, _YT * n, _ST * n, theta)
            for i in range(n):
                y_bar[unsafe_offset=i] = os(y_bar[unsafe_offset=i], ws[unsafe_offset=_YT * n + i])
                yp_bar[unsafe_offset=i] = os(yp_bar[unsafe_offset=i], om(along, ws[unsafe_offset=_ST * n + i]))
        else:  # Q's own share
            for i in range(n):
                ws[unsafe_offset=_YT * n + i] = y_bar[unsafe_offset=i]
                ws[unsafe_offset=_ST * n + i] = om(along, yp_bar[unsafe_offset=i])
                ws[unsafe_offset=_F * n + i] = os(pair[unsafe_offset=i], ws[unsafe_offset=SB_Y * n + i])
                ws[unsafe_offset=_QX * n + i] = os(om(along, pair[unsafe_offset=n + i]), ws[unsafe_offset=SB_S * n + i])
            _transposed(ws, P, _YT, _X)
            _transposed(ws, P, _QX, _X2)
            for part in range(2):  # small-loop(the two products of the module note)
                dae_form_pull[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, (_X if part == 0 else _X2) * n, (_F if part == 0 else _ST) * n,
                                                 oint[W](-1) if part == 0 else oint[W](1), theta + count, y_bar, yp_bar, theta)
    for e in range(count):
        args_bar[unsafe_offset=e] = ws[unsafe_offset=theta + e]
