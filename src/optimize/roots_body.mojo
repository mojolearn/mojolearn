# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The roots of n functions of n variables (lane w750, 2026-12-23), written ONCE: scipy.optimize.root's methods over a
program (usermodel/eval.mojo) that answers as many values as it takes, one whole solve per unit (a start x0), on both
columns (optimize/search_cells.mojo). Float32.

    hybr        MINPACK's hybrj, Powell's hybrid method: the dogleg step inside a scaled trust region, the Jacobian's QR
                factorization kept by rank-one updates and made again after two failures. The Jacobian is the program's
                own, exact, by n forward sweeps (`um_jacobian_column`)
    broyden1    Broyden's good update of the inverse Jacobian, held as a dense matrix, and the bad one; with max_rank the
    broyden2    pairs are kept too and thinned by scipy's three reductions (`_reduce`)
    anderson    Anderson mixing over the last M steps
    krylov      Newton-Krylov: each step solves J dx = -F by the inner method named (lgmres, gmres, bicgstab, cgs, minres
                or tfqmr: spectral/krylov_unit.mojo), J's products exact (`um_jacobian_product`), where scipy's are
                differences
    linearmixing, diagbroyden, excitingmixing   scipy's simple iterations
                the seven take a line search: Armijo's, More and Thuente's ('wolfe', optimize/dcsrch_body.mojo) or none
    df-sane     the derivative-free spectral residual method, with the searches of La Cruz and of Cheng and Li
    fixed_point scipy's iteration x = f(x), plain or with Aitken's step

THE PINNED DECISIONS:
  R1 one factorization cell: the QR factorization and its rank-one update are plane rotations by `_givens` and
     `_turn_rows`.
  R2 FLOAT32'S RESOLUTION: hybr's xtol and fixed_point's under ROOT_XTOL_MIN (2^-21) and df-sane's ftol under
     ROOT_FTOL_MIN (2^-20) are taken as that: scipy's defaults (1.5e-8, 1e-8) ask for changes a float32 cannot show.
  R3 every sum is an ascending fold (`opt_dot`), every norm the square root of one.
  R4 hybrj shortens its region from the last radius when a first Jacobian gives no step (MINPACK sets it to factor
     |D x| again, which repeats the same refused steps until its counters end the solve).
  R5 a step that is zero or not finite ends a Jacobian approximation's solve (scipy raises, or repeats it to maxiter).
  R6 so do ROOT_STILL steps in a row that move no word of x (a tolerance on F below what float32 resolves of it), except
     under scipy's nit option, which asks for its iterations whatever they do.
No launch, no allocation, no module state: the scratch is the caller's (`root_scratch`).

A PROGRAM THAT CALLS THE LIBRARY (lane w1255; ASKS, usermodel/asked.mojo and asked_vector.mojo; the rounds:
optimize/roots_asked.mojo). The instance of a body with ASKS reads its evaluations from the start's tape, `plan` then, and is
run again until none is pending. THE WHOLE STATE STAYS IN PLACE: x, F and the answer in `s`, and the scratch `ws` with them,
last from round to round, so nothing is copied to be saved but the scalars (`_kept`). At a boundary (`ask_boundary`) the body
keeps those; from there to the last evaluation before the next one it writes scratch alone, so a run that begins there again
finds what it left. The boundaries, and the evaluations between two of them:
    hybr         before a Jacobian (1), before a step (1)
    the nonlin methods   before an iteration: its line search's trials; krylov asks the Jacobian there (1) and has a second
                 boundary behind its direction, so that the inner solve, which carries corrections, is made once
    df-sane      before a pair of trials (2)
    fixed_point  before an iteration (at most 2)
The ask's state stands at the front of `ws` (scr), the kept scalars behind it, krylov's Jacobian at `tan`: `asked_slots` makes
their room. J's products are its rows'; wolfe's slope is 2 (J^T F) . dx, one pull.
LANE w1261: where the problem is large beside one inner solve (`asked_pushes`) krylov asks no matrix: each product of the
inner solve is an ask (J v, the door's double pull), the products of one solve standing between the iteration's boundary and
the one behind its direction; a run that meets a pending product leaves before the cycle's correction is kept
(`_inner_pushed`)."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.dcsrch_body import OptPhiFn, opt_dcsrch
from optimize.linalg_body import (
    PF, PI, opt_abs, opt_cholesky, opt_cholesky_solve, opt_clamp, opt_dot, opt_is_nan, opt_max, opt_min, opt_norm_inf,
    opt_sqrt,
)
from spectral.krylov_nest import (
    KrylovNestLeaf, NEST_BICGSTAB, NEST_CGS, NEST_GMRES, NEST_LGMRES, NEST_MINRES, NEST_TFQMR, nest_end, nest_lay, nest_times,
)
from spectral.krylov_unit import (
    KrylovMap, LgmresPlaces, UNIT_BICGSTAB, UNIT_CGS, UNIT_MINRES, UNIT_TFQMR, lgmres_close, lgmres_open, lgmres_take,
    lgmres_vector, unit_lgmres, unit_lgmres_scratch, unit_short, unit_short_scratch,
)
from std.sys.compile import is_defined
from usermodel.arith import int_word, word_int
from usermodel.asked import (
    AS_KIND, AS_MARK, AS_ROW, ASK_PENDING, ASK_RUNNING, ask_boundary, ask_pending, ask_resumes, ask_run_begins,
    ask_state_words,
)
from usermodel.asked_vector import ask_jacobian, ask_outputs, ask_pull, ask_push
from usermodel.eval import um_header, um_jacobian_column, um_jacobian_product, um_outputs
from usermodel.words import UH_D

# ---- the methods
comptime ROOT_HYBR = 0
comptime ROOT_BROYDEN1 = 1
comptime ROOT_BROYDEN2 = 2
comptime ROOT_ANDERSON = 3
comptime ROOT_KRYLOV = 4
comptime ROOT_LINEARMIXING = 5
comptime ROOT_DIAGBROYDEN = 6
comptime ROOT_EXCITINGMIXING = 7
comptime ROOT_DFSANE = 8
comptime ROOT_DEL2 = 9       # fixed_point's two methods
comptime ROOT_ITERATION = 10
comptime ROOT_LM = 11        # least_squares' (optimize/root_fn_entry.mojo), never a unit of this file

# ---- the call's ints
comptime RQ_N = 0
comptime RQ_PLAN = 1      # the program's words in `a`
comptime RQ_SLOTS = 2     # the values one evaluation holds
comptime RQ_X0 = 3        # the starts' words in `a`, n each
comptime RQ_DIAG = 4      # hybr: the caller's scale factors in `a` (0: the Jacobian's column norms)
comptime RQ_LIMIT = 5     # maxfev (hybr, df-sane), maxiter (the others)
comptime RQ_MEMORY = 6    # anderson's and df-sane's M; krylov's inner_maxiter
comptime RQ_SEARCH = 7    # RS_*
comptime RQ_ITER = 8      # scipy's nit option: this many iterations, no test (0: the tolerances decide)
comptime RQ_OUTER = 9     # krylov's lgmres: outer_k
comptime RQ_RANK = 10     # broyden1, broyden2: max_rank (0: none)
comptime RQ_REDUCE = 11   # ... RD_*
comptime RQ_RETAIN = 12   # ... svd's to_retain (-1: scipy's max_rank - 3)
comptime RQ_HELD = 13      # krylov's preconditioner kept as numbers, HELD_* (its reduction words are RQ_REDUCE and RQ_RETAIN)
comptime RQ_HELD_RANK = 14  # ... its max_rank (0: none)
comptime RQ_HELD_MEMORY = 15  # ... anderson's M
comptime RQ_LEVELS = 16     # the KrylovJacobians before it, each the preconditioner of the one before: how many, and their
comptime RQ_LEVELS_AT = 17  # words in `a`, method RK_*, inner_maxiter and outer_k (spectral/krylov_nest.mojo NEST_GIVEN)
comptime RQ_LEN = 18
comptime RS_ARMIJO = 0
comptime RS_NONE = 1
comptime RS_CRUZ = 2
comptime RS_CHENG = 3
comptime RS_WOLFE = 4

# ---- krylov's inner methods, a compile-time word of the unit
comptime RK_LGMRES = 0
comptime RK_GMRES = 1
comptime RK_BICGSTAB = 2
comptime RK_CGS = 3
comptime RK_MINRES = 4
comptime RK_TFQMR = 5

# ---- the rank reductions
comptime RD_RESTART = 0
comptime RD_SIMPLE = 1
comptime RD_SVD = 2

# ---- its floats, the first words of `a`
comptime RP_XTOL = 0       # hybr, fixed_point: the relative tolerance on x
comptime RP_FACTOR = 1
comptime RP_FATOL = 2      # the nonlin methods and df-sane
comptime RP_FRTOL = 3      # df-sane's ftol too
comptime RP_XATOL = 4
comptime RP_XRTOL = 5
comptime RP_ALPHA = 6      # 0: scipy's from x0 and F(x0)
comptime RP_W0 = 7
comptime RP_ALPHAMAX = 8
comptime RP_SIGMA0 = 9
comptime RP_SIGMA_EPS = 10
comptime RP_HELD_ALPHA = 11     # krylov's preconditioner: its alpha (0: scipy's), its alphamax
comptime RP_HELD_ALPHAMAX = 12
comptime RP_HELD_W0 = 13
comptime RP_LEN = 14

# ---- one start's answer in `s`: x (n), F(x) (n), these words, then hybr's fjac (n x n), r (n (n + 1) / 2), qtf (n)
comptime RI_STATUS = 0
comptime RI_NIT = 1
comptime RI_NFEV = 2
comptime RI_NJEV = 3
comptime RI_METHOD = 4   # the ROOT_* that ran, written by the unit itself
comptime RI_INNER = 5    # krylov: the RK_* that ran
comptime RI_LEN = 6
comptime ROOT_NO_STEP = 3  # the status of R5 and R6
comptime ROOT_STILL = 10   # R6: unmeasured; it changes where such a solve stops (its nit), the same way on every column

# (the two floors are reasoned, not measured: they change where a solve stops, the same way on every column)
comptime ROOT_XTOL_MIN = Float32(4.76837158203125e-07)   # 2^-21
comptime ROOT_FTOL_MIN = Float32(9.5367431640625e-07)    # 2^-20
comptime _EPS = Float32(1.1920928955078125e-07)
comptime _TAU_MIN = Float32(0.1)
comptime _TAU_MAX = Float32(0.5)
comptime _GAMMA = Float32(1.0e-4)


@always_inline
def root_row(method: Int, n: Int) -> Int:
    """The words of one start's answer."""
    return 2 * n + RI_LEN + ((n * n + n * (n + 1) // 2 + n) if method == ROOT_HYBR else 0)


@always_inline
def root_scratch(method: Int, n: Int, slots: Int, memory: Int, outer: Int = 0, rank: Int = 0, held: Int = 0) -> Int:
    """The scratch of one start: the program's values and adjoints (2 slots) and one sweep's tangents, then the
    method's words. `outer`: krylov's outer_k; `rank`: the Broyden methods' max_rank; `held`: the words of krylov's
    preconditioner (`held_scratch`)."""
    var own = 6 * n
    if method == ROOT_HYBR:
        own = 7 * n + n * n
    elif method == ROOT_BROYDEN1 or method == ROOT_BROYDEN2:
        own = 6 * n + n * n + (2 * rank * n if rank <= n + 1 else 0)  # (`thins`: at most n + 1)
    elif method == ROOT_ANDERSON:
        own = 6 * n + 2 * memory * n + 2 * memory * memory + memory
    elif method == ROOT_KRYLOV:
        own = 6 * n + _krylov_scratch(n, memory, outer) + held
    elif method == ROOT_DFSANE:
        own = 6 * n + memory
    return 3 * slots + own


from optimize.linalg_body import opt_copy as _copy, opt_norm2 as _norm


# ---------------------------------------------------------------- the asking instance (ASKS: the module note)

#: the ints behind the call's own of a run whose program is replayed: where in `s` its words are
comptime RQ_ASK_FLAGS = 18   # a start's flag words, RA_LEN each
comptime RQ_ASK_OWN = 19     # the first start's own words: its tape, then its scratch
comptime RQ_ASK_STRIDE = 20  # ... from one start's to the next's
comptime RQ_ASK_TAPE = 21    # the words of a tape
comptime RQ_ASK_HEAD = 22    # a tape's first words, which every start's begins with
comptime RQ_ASK_HEAD_WORDS = 23
comptime RQ_ASK_PUSHES = 24  # lane w1261: not 0: krylov asks its products one by one (`asked_pushes`, as the host settled it)
comptime RQ_ASK_LEN = 25

#: a start's flag words: where its solve stands, and of a pending one the ask's kind and row
comptime RA_STATUS = 0
comptime RA_KIND = 1
comptime RA_ROW = 2
comptime RA_LEN = 3
comptime RA_FRESH = 0
comptime RA_ASKED = 1
comptime RA_DONE = 2
comptime RA_DIVERGED = 3

#: the scalars a body keeps at a boundary, whole numbers as bit patterns
comptime ROOT_KEEPS = 16


#: lane w1261: where a problem is large beside one inner solve, krylov's asking instance asks J v at each product of the
#: solve (usermodel/asked_vector.mojo `ask_push`: the door's double pull) and never the matrix. ON; the off switch is
#: -D MOJOLEARN_ROOTS_KRYLOV_PUSHES_OFF=1 (docs/apple-fast/EXPERIMENTS.md: neither form has run yet)
comptime ROOT_KRYLOV_PUSHES = not is_defined["MOJOLEARN_ROOTS_KRYLOV_PUSHES_OFF"]()


@always_inline
def asked_pushes(method: Int, inner: Int, n: Int, memory: Int, outer: Int, solved: Bool) -> Int:
    """0: krylov's asking instance asks its Jacobian whole, once an iteration (n pulls on one replay, n n words a start).
    Above 0: it asks J v at each product of its inner solve, and the answer is the most products of one solve (the rows
    of its tape). WHICH, FROM COST (no shape of any problem): the matrix costs one round and n backwards; a solve's
    products cost a round each, each the replay, the recorded pull and one backward, about four backwards' work with the
    round's own launch: so the products are asked where n is above four times their most. The matrix also needs n n
    words a start, which a large problem does not have. `solved`: the preconditioner is a chain of solves, whose
    products are not counted here: the matrix. One decision a call, the host's (optimize/root_fn_entry.mojo), which the
    kernel reads (RQ_ASK_PUSHES); a program whose rules refuse the product is solved again with the matrix."""
    if not ROOT_KRYLOV_PUSHES or method != ROOT_KRYLOV or solved:
        return 0
    var most = 3 * memory + 2  # the short recurrences: at most three products an iteration and two before the first
    if inner == RK_LGMRES:
        most = memory + outer  # (`unit_lgmres`: one product a candidate, the kept corrections and then `memory` vectors)
    elif inner == RK_GMRES:
        most = memory
    return most if most > 0 and n > 4 * most else 0


@always_inline
def asked_slots(method: Int, n: Int, pushes: Int = 0) -> Int:
    """What stands for the values' words in the asking instance's scratch (`root_scratch`'s first 3): the ask's state and
    the kept scalars in the first two, krylov's Jacobian in the third (none where it asks products: `asked_pushes`)."""
    var own = (ask_state_words(n) + ROOT_KEEPS + 1) // 2
    return max(own, n * n) if method == ROOT_KRYLOV and pushes == 0 else own


@always_inline
def asked_rows(method: Int, search: Int, pushes: Int = 0) -> Int:
    """The most evaluations between two boundaries (the module note): the rows of a start's tape. `pushes`: krylov's
    products of one inner solve, which stand between its iteration's boundary and the one behind its direction."""
    if method == ROOT_HYBR:
        return 1
    if method == ROOT_DFSANE or method == ROOT_DEL2 or method == ROOT_ITERATION:
        return 2
    if search == RS_NONE:
        return max(1, pushes)
    # `_armijo`: a full step and at most 7 halvings to amin = 1e-2, the parabola's, then at most 7 halvings of a step of
    # at most half, and the full step it falls back on: 17
    if search != RS_WOLFE:
        return max(20, pushes)
    # `_wolfe`: the slope at x, a value and a slope at each of dcsrch's 99 trials, and the full step it falls back on
    return max(200, pushes)


@always_inline
def asked_answer(method: Int, n: Int, pushes: Int = 0) -> Int:
    """The words of a row's answer: the n values, and the Jacobian's where the method asks it."""
    return n + n * n if method == ROOT_HYBR or (method == ROOT_KRYLOV and pushes == 0) else n


@always_inline
def _kept(scr: PF, n: Int) -> PF:
    """The kept scalars, behind the ask's state."""
    return scr.unsafe_offset(ask_state_words(n))


@always_inline
def _outputs[ASKS: Bool](plan: PF, scr: PF, x: PF, dst: PF):
    """F(x), n words."""
    comptime if ASKS:
        ask_outputs(plan, scr, x, dst, um_header(plan, UH_D))
    else:
        um_outputs(plan, scr, x, dst)


@always_inline
def _waits(scr: PF) -> Bool:
    """In the asking instance: an evaluation of this run is pending, and the body leaves."""
    return ask_pending(scr) != ASK_RUNNING


# ---------------------------------------------------------------- the rotations (R1)


@always_inline
def _givens(a: Float32, b: Float32, mut c: Float32, mut s: Float32) -> Float32:
    """c, s and r with c a + s b = r, c b - s a = 0 and c^2 + s^2 = 1; scaled by the larger word."""
    if b == Float32(0):
        c = Float32(1)
        s = Float32(0)
        return a
    var big = opt_max(opt_abs(a), opt_abs(b))
    var u = _nd_div(a, big)
    var v = _nd_div(b, big)
    var h = opt_sqrt(_nd_add(_nd_mul(u, u), _nd_mul(v, v)))
    c = _nd_div(u, h)
    s = _nd_div(v, h)
    return _nd_mul(big, h)


@always_inline
def _turn(p: PF, i: Int, k: Int, c: Float32, s: Float32):
    """The rotation applied to two words."""
    var a = p[unsafe_offset=i]
    var b = p[unsafe_offset=k]
    p[unsafe_offset=i] = _nd_add(_nd_mul(c, a), _nd_mul(s, b))
    p[unsafe_offset=k] = _nd_sub(_nd_mul(c, b), _nd_mul(s, a))


@always_inline
def _turn_rows(R: PF, Qt: PF, v: PF, n: Int, i: Int, k: Int, first: Int, c: Float32, s: Float32):
    """Rows i and k of R (from column `first`), of Q^T and the words i and k of v = Q^T f turned."""
    for j in range(first, n):  # small-loop(over the columns)
        _turn(R, i * n + j, k * n + j, c, s)
    for j in range(n):  # small-loop(over the columns)
        _turn(Qt, i * n + j, k * n + j, c, s)
    _turn(v, i, k, c, s)


@always_inline
def _factor(R: PF, Qt: PF, v: PF, n: Int):
    """In place: the matrix in R becomes its upper factor; Q^T, and v = f becomes Q^T f."""
    var c = Float32(0)
    var s = Float32(0)
    for i in range(n):  # small-loop(over the rows)
        for j in range(n):  # small-loop(over the columns)
            Qt[unsafe_offset=i * n + j] = Float32(1) if i == j else Float32(0)
    for j in range(n - 1):  # small-loop(over the columns)
        for i in range(j + 1, n):  # small-loop(over the rows below the diagonal)
            var r = _givens(R[unsafe_offset=j * n + j], R[unsafe_offset=i * n + j], c, s)
            _turn_rows(R, Qt, v, n, j, i, j + 1, c, s)
            R[unsafe_offset=j * n + j] = r
            R[unsafe_offset=i * n + j] = Float32(0)


@always_inline
def _rank_one(R: PF, Qt: PF, v: PF, n: Int, u: PF, w: PF):
    """The factorization of Q (R + u w^T) from R's; u is used up."""
    var c = Float32(0)
    var s = Float32(0)
    var i = n - 1
    while i > 0:  # small-loop(over the rows, last first: u becomes a multiple of the first unit vector)
        u[unsafe_offset=i - 1] = _givens(u[unsafe_offset=i - 1], u[unsafe_offset=i], c, s)
        _turn_rows(R, Qt, v, n, i - 1, i, i - 1, c, s)
        i -= 1
    for j in range(n):  # small-loop(over the columns)
        R[unsafe_offset=j] = _nd_add(R[unsafe_offset=j], _nd_mul(u[unsafe_offset=0], w[unsafe_offset=j]))
    for k in range(n - 1):  # small-loop(over the columns: the words under the diagonal turned away)
        var r = _givens(R[unsafe_offset=k * n + k], R[unsafe_offset=(k + 1) * n + k], c, s)
        _turn_rows(R, Qt, v, n, k, k + 1, k + 1, c, s)
        R[unsafe_offset=k * n + k] = r
        R[unsafe_offset=(k + 1) * n + k] = Float32(0)


# ---------------------------------------------------------------- hybr


@always_inline
def _dogleg(R: PF, n: Int, diag: PF, qtf: PF, delta: Float32, p: PF, g: PF, w: PF):
    """MINPACK's `dogleg`: p on the path from the scaled gradient's minimizer to the Newton point, |diag p| <= delta."""
    var j = n - 1
    while j >= 0:  # small-loop(over the rows, last first)
        var acc = qtf[unsafe_offset=j]
        for k in range(j + 1, n):  # small-loop(over the solved components)
            acc = _nd_sub(acc, _nd_mul(R[unsafe_offset=j * n + k], p[unsafe_offset=k]))
        var pivot = R[unsafe_offset=j * n + j]
        if pivot == Float32(0):
            var big = Float32(0)
            for i in range(j + 1):  # small-loop(over the column)
                big = opt_max(big, opt_abs(R[unsafe_offset=i * n + j]))
            pivot = _EPS if big == Float32(0) else _nd_mul(_EPS, big)
        p[unsafe_offset=j] = _nd_div(acc, pivot)
        j -= 1
    for k in range(n):  # small-loop(over the variables)
        w[unsafe_offset=k] = _nd_mul(diag[unsafe_offset=k], p[unsafe_offset=k])
    var qnorm = _norm(w, n)
    if qnorm <= delta:
        return
    for k in range(n):  # small-loop(over the variables)
        g[unsafe_offset=k] = Float32(0)
    for i in range(n):  # small-loop(over the rows: the scaled gradient R^T qtf / diag, each word's rows ascending)
        for k in range(i, n):  # small-loop(over one row)
            g[unsafe_offset=k] = _nd_add(g[unsafe_offset=k], _nd_mul(R[unsafe_offset=i * n + k], qtf[unsafe_offset=i]))
    for k in range(n):  # small-loop(over the variables)
        g[unsafe_offset=k] = _nd_div(g[unsafe_offset=k], diag[unsafe_offset=k])
    var gnorm = _norm(g, n)
    var sgnorm = Float32(0)
    var alpha = _nd_div(delta, qnorm)
    if gnorm != Float32(0):
        for k in range(n):  # small-loop(over the variables)
            g[unsafe_offset=k] = _nd_div(_nd_div(g[unsafe_offset=k], gnorm), diag[unsafe_offset=k])
        for i in range(n):  # small-loop(over the rows)
            w[unsafe_offset=i] = opt_dot(R.unsafe_offset(i * n).unsafe_offset(i), g.unsafe_offset(i), n - i)
        var t = _norm(w, n)
        sgnorm = _nd_div(_nd_div(gnorm, t), t)
        alpha = Float32(0)
        if sgnorm < delta:
            var bnorm = _norm(qtf, n)
            var dq = _nd_div(delta, qnorm)
            var sd = _nd_div(sgnorm, delta)
            var room = _nd_sub(Float32(1), _nd_mul(sd, sd))
            t = _nd_mul(_nd_mul(_nd_div(bnorm, gnorm), _nd_div(bnorm, qnorm)), sd)
            var e = _nd_sub(t, dq)
            var rad = _nd_add(_nd_mul(e, e), _nd_mul(_nd_sub(Float32(1), _nd_mul(dq, dq)), room))
            t = _nd_add(_nd_sub(t, _nd_mul(dq, _nd_mul(sd, sd))), opt_sqrt(rad))
            alpha = _nd_div(_nd_mul(dq, room), t)
    var t = _nd_mul(_nd_sub(Float32(1), alpha), opt_min(sgnorm, delta))
    for k in range(n):  # small-loop(over the variables)
        p[unsafe_offset=k] = _nd_add(_nd_mul(t, g[unsafe_offset=k]), _nd_mul(alpha, p[unsafe_offset=k]))


@always_inline
def _hybr_keep(keep: PF, nfev: Int, njev: Int, fnorm: Float32, xnorm: Float32, delta: Float32, it: Int, good: Int,
               bad: Int, slow1: Int, slow2: Int, first: Bool):
    """`_hybr`'s scalars at a boundary of the asking instance, in the order it reads them."""
    keep[unsafe_offset=0] = int_word(nfev)
    keep[unsafe_offset=1] = int_word(njev)
    keep[unsafe_offset=2] = fnorm
    keep[unsafe_offset=3] = xnorm
    keep[unsafe_offset=4] = delta
    keep[unsafe_offset=5] = int_word(it)
    keep[unsafe_offset=6] = int_word(good)
    keep[unsafe_offset=7] = int_word(bad)
    keep[unsafe_offset=8] = int_word(slow1)
    keep[unsafe_offset=9] = int_word(slow2)
    keep[unsafe_offset=10] = int_word(1 if first else 0)


@always_inline
def _hybr[ASKS: Bool = False](plan: PF, x: PF, f: PF, info: PF, n: Int, slots: Int, xtol_in: Float32, factor: Float32,
                              maxfev: Int, given: PF, scaled: Bool, ws: PF):
    """MINPACK's `hybrj` from x (in place); info its code (1 .. 5) and counts, then Q^T, R packed by rows and Q^T f."""
    var scr = ws
    var tan = ws.unsafe_offset(2 * slots)
    var diag = tan.unsafe_offset(slots)
    var p = diag.unsafe_offset(n)
    var g = p.unsafe_offset(n)
    var w = g.unsafe_offset(n)
    var xt = w.unsafe_offset(n)
    var ft = xt.unsafe_offset(n)
    var u = ft.unsafe_offset(n)
    var R = u.unsafe_offset(n)
    var Qt = info.unsafe_offset(RI_LEN)
    var packed = Qt.unsafe_offset(n * n)
    var qtf = packed.unsafe_offset(n * (n + 1) // 2)
    var xtol = opt_max(xtol_in, ROOT_XTOL_MIN)
    comptime if ASKS:
        if not ask_resumes(scr):
            _outputs[ASKS](plan, scr, x, f)
            if _waits(scr):
                return
    else:
        um_outputs(plan, scr, x, f)
    var nfev = 1
    var njev = 0
    var fnorm = _norm(f, n)
    var xnorm = Float32(0)
    var delta = Float32(0)
    var it = 1
    var good = 0
    var bad = 0
    var slow1 = 0
    var slow2 = 0
    var code = 0
    var here = True  # the scratch holds the values at x
    var inside = False  # ASKS: this run begins at a step of the Jacobian held in R and Qt
    comptime if ASKS:
        if ask_resumes(scr):
            var keep = _kept(scr, n)
            nfev = word_int(keep[unsafe_offset=0])
            njev = word_int(keep[unsafe_offset=1])
            fnorm = keep[unsafe_offset=2]
            xnorm = keep[unsafe_offset=3]
            delta = keep[unsafe_offset=4]
            it = word_int(keep[unsafe_offset=5])
            good = word_int(keep[unsafe_offset=6])
            bad = word_int(keep[unsafe_offset=7])
            slow1 = word_int(keep[unsafe_offset=8])
            slow2 = word_int(keep[unsafe_offset=9])
            inside = word_int(scr[unsafe_offset=AS_MARK]) == 2 * nfev + 1
    while code == 0:  # small-loop(over the Jacobians, bounded by maxfev)
        var first = True
        if not ASKS or not inside:  # (without ASKS a constant)
            comptime if ASKS:
                if ask_boundary(scr, 2 * nfev):
                    _hybr_keep(_kept(scr, n), nfev, njev, fnorm, xnorm, delta, it, good, bad, slow1, slow2, True)
                ask_jacobian(plan, scr, x, R, n)
                if _waits(scr):
                    return
                for k in range(n):  # small-loop(over the Jacobian's columns)
                    for i in range(n):  # small-loop(over one column)
                        w[unsafe_offset=i] = R[unsafe_offset=i * n + k]
                    u[unsafe_offset=k] = _norm(w, n)
            else:
                if not here:
                    um_outputs(plan, scr, x, w)
                for k in range(n):  # small-loop(over the Jacobian's columns)
                    um_jacobian_column(plan, scr, tan, k, w)
                    u[unsafe_offset=k] = _norm(w, n)
                    for i in range(n):  # small-loop(over one column)
                        R[unsafe_offset=i * n + k] = w[unsafe_offset=i]
            njev += 1
            _copy(qtf, f, n)
            _factor(R, Qt, qtf, n)
            if njev == 1:
                for k in range(n):  # small-loop(over the variables)
                    diag[unsafe_offset=k] = given[unsafe_offset=k] if scaled else (u[unsafe_offset=k] if u[unsafe_offset=k] != Float32(0) else Float32(1))
                    w[unsafe_offset=k] = _nd_mul(diag[unsafe_offset=k], x[unsafe_offset=k])
                xnorm = _norm(w, n)
                delta = _nd_mul(factor, xnorm)
                if delta == Float32(0):
                    delta = factor
            if not scaled:
                for k in range(n):  # small-loop(over the variables)
                    diag[unsafe_offset=k] = opt_max(diag[unsafe_offset=k], u[unsafe_offset=k])
        comptime if ASKS:
            if inside:
                first = word_int(_kept(scr, n)[unsafe_offset=10]) != 0
                inside = False
        while True:  # small-loop(over the steps of one Jacobian, bounded by maxfev)
            comptime if ASKS:
                if ask_boundary(scr, 2 * nfev + 1):
                    _hybr_keep(_kept(scr, n), nfev, njev, fnorm, xnorm, delta, it, good, bad, slow1, slow2, first)
            _dogleg(R, n, diag, qtf, delta, p, g, w)
            for k in range(n):  # small-loop(over the variables)
                p[unsafe_offset=k] = -p[unsafe_offset=k]
                xt[unsafe_offset=k] = _nd_add(x[unsafe_offset=k], p[unsafe_offset=k])
                w[unsafe_offset=k] = _nd_mul(diag[unsafe_offset=k], p[unsafe_offset=k])
            var pnorm = _norm(w, n)
            if it == 1:
                delta = opt_min(delta, pnorm)
            _outputs[ASKS](plan, scr, xt, ft)
            comptime if ASKS:
                if _waits(scr):
                    return
            here = False
            nfev += 1
            var fnorm1 = _norm(ft, n)
            var actred = Float32(-1)
            if fnorm1 < fnorm:
                var t = _nd_div(fnorm1, fnorm)
                actred = _nd_sub(Float32(1), _nd_mul(t, t))
            for i in range(n):  # small-loop(over the rows: Q^T f + R p)
                w[unsafe_offset=i] = _nd_add(qtf[unsafe_offset=i], opt_dot(R.unsafe_offset(i * n).unsafe_offset(i), p.unsafe_offset(i), n - i))
            var left = _norm(w, n)
            var prered = Float32(0)
            if left < fnorm:
                var t = _nd_div(left, fnorm)
                prered = _nd_sub(Float32(1), _nd_mul(t, t))
            var ratio = _nd_div(actred, prered) if prered > Float32(0) else Float32(0)
            if ratio < Float32(0.1):
                good = 0
                bad += 1
                delta = _nd_mul(Float32(0.5), delta)
            else:
                bad = 0
                good += 1
                if ratio >= Float32(0.5) or good > 1:
                    delta = opt_max(delta, _nd_mul(Float32(2), pnorm))
                if opt_abs(_nd_sub(ratio, Float32(1))) <= Float32(0.1):
                    delta = _nd_mul(Float32(2), pnorm)
            var taken = ratio >= Float32(1.0e-4)
            for i in range(n):  # small-loop(over the rows: the update's two vectors, before x moves)
                g[unsafe_offset=i] = opt_dot(Qt.unsafe_offset(i * n), ft, n)
                u[unsafe_offset=i] = _nd_div(_nd_sub(g[unsafe_offset=i], w[unsafe_offset=i]), pnorm)
                p[unsafe_offset=i] = _nd_mul(diag[unsafe_offset=i], _nd_div(_nd_mul(diag[unsafe_offset=i], p[unsafe_offset=i]), pnorm))
            if taken:
                _copy(x, xt, n)
                _copy(f, ft, n)
                for k in range(n):  # small-loop(over the variables)
                    w[unsafe_offset=k] = _nd_mul(diag[unsafe_offset=k], x[unsafe_offset=k])
                xnorm = _norm(w, n)
                fnorm = fnorm1
                it += 1
                here = True
            slow1 = 0 if actred >= Float32(1.0e-3) else slow1 + 1
            if first:
                slow2 += 1
            if actred >= Float32(0.1):
                slow2 = 0
            # (of two reasons MINPACK names the later one of its list)
            if delta <= _nd_mul(xtol, xnorm) or fnorm == Float32(0):
                code = 1
            elif slow1 == 10:
                code = 5
            elif slow2 == 5:
                code = 4
            elif _nd_mul(Float32(0.1), opt_max(_nd_mul(Float32(0.1), delta), pnorm)) <= _nd_mul(_EPS, xnorm):
                code = 3
            elif nfev >= maxfev:
                code = 2
            if code != 0 or bad == 2:
                break
            if taken:
                _copy(qtf, g, n)
            _rank_one(R, Qt, qtf, n, u, p)
            first = False
    var at = 0
    for i in range(n):  # small-loop(over the rows of R)
        for j in range(i, n):  # small-loop(over one row)
            packed[unsafe_offset=at] = R[unsafe_offset=i * n + j]
            at += 1
    info[unsafe_offset=RI_STATUS] = Float32(code)
    info[unsafe_offset=RI_NIT] = Float32(it - 1)
    info[unsafe_offset=RI_NFEV] = Float32(nfev)
    info[unsafe_offset=RI_NJEV] = Float32(njev)


# ---------------------------------------------------------------- the Jacobian approximations (scipy/optimize/_nonlin.py)


comptime _UPF = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct _JacobianMap[ASKS: Bool = False](Copyable, KrylovMap, Movable):
    """The program's Jacobian at the point `scr` was evaluated at, as a product; with ASKS the matrix itself, whose n rows
    stand at `tan`. (A struct field cannot expose AnyOrigin: the unit's own words, held untracked for the inner solve.)"""

    var plan: _UPF
    var scr: _UPF
    var tan: _UPF
    #: lane w1261, read with ASKS alone: the point, and whether a product is ASKED of the program (`asked_pushes`: the
    #: tape answers J v, zeros while an ask is pending) where it was the stored matrix's rows
    var x: _UPF
    var pushes: Bool

    @always_inline
    def apply(self, v: PF, dst: PF):
        comptime if Self.ASKS:
            var n = um_header(self.plan.unsafe_origin_cast[MutAnyOrigin](), UH_D)
            if self.pushes:
                ask_push(self.plan.unsafe_origin_cast[MutAnyOrigin](), self.scr.unsafe_origin_cast[MutAnyOrigin](),
                         self.x.unsafe_origin_cast[MutAnyOrigin](), v, dst, n)
                return
            var J = self.tan.unsafe_origin_cast[MutAnyOrigin]()
            for i in range(n):  # small-loop(over the rows)
                dst[unsafe_offset=i] = opt_dot(J.unsafe_offset(i * n), v, n)
        else:
            um_jacobian_product(self.plan.unsafe_origin_cast[MutAnyOrigin](), self.scr.unsafe_origin_cast[MutAnyOrigin](),
                                self.tan.unsafe_origin_cast[MutAnyOrigin](), v, dst)


@always_inline
def _inner_solve[INNER: Int, M: KrylovMap](J: M, F: PF, n: Int, maxiter: Int, outer: Int, rtol: Float32, dst: PF, own: PF,
                             mut held: Int, mut slot: Int):
    """dst with J dst = F to |F - J dst| <= rtol |F| by the inner method RK_* named, from 0. `held`, `slot`: the
    corrections lgmres carries from one Newton step to the next, at the end of `own`."""
    comptime if INNER == RK_LGMRES:
        unit_lgmres(J, F, n, maxiter, outer, rtol, dst, own, held, slot)
    elif INNER == RK_GMRES:
        unit_lgmres(J, F, n, maxiter, 0, rtol, dst, own, held, slot)
    elif INNER == RK_BICGSTAB:
        unit_short[UNIT_BICGSTAB](J, F, n, maxiter, rtol, dst, own)
    elif INNER == RK_CGS:
        unit_short[UNIT_CGS](J, F, n, maxiter, rtol, dst, own)
    elif INNER == RK_MINRES:
        unit_short[UNIT_MINRES](J, F, n, maxiter, rtol, dst, own)
    else:
        unit_short[UNIT_TFQMR](J, F, n, maxiter, rtol, dst, own)


@always_inline
def _inner_pushed[INNER: Int, M: KrylovMap](J: M, scr: PF, F: PF, n: Int, maxiter: Int, outer: Int, rtol: Float32, dst: PF,
                                            own: PF, mut held: Int, mut slot: Int):
    """`_inner_solve` of the asking instance whose products are ASKED (lane w1261). A run that meets a product its tape
    has no answer for LEAVES BEFORE THE CYCLE IS CLOSED: `lgmres_close` writes the correction it carries to the next
    Newton step into the ring at the end of `own`, and a run that is made again must find the ring as the iteration's
    boundary left it. The cycle is `unit_lgmres`'s own parts in its own order (spectral/krylov_unit.mojo), so a run
    that is never interrupted executes that function's statements. The short recurrences carry nothing: their scratch
    and `dst` are made again by the next run, and the caller leaves on `_waits` before it reads them."""
    comptime if INNER == RK_LGMRES or INNER == RK_GMRES:
        var kept_outer = outer if INNER == RK_LGMRES else 0
        var at = LgmresPlaces(n, maxiter, kept_outer)
        var bound = Float32(0.0)
        if not lgmres_open(at, F, n, rtol, dst, own, bound):
            return
        var columns = 0
        var candidate = 0
        while columns < at.steps and candidate < held + maxiter:  # small-loop(over the space's vectors, each from the last)
            J.apply(lgmres_vector(at, n, own, held, columns, candidate), own.unsafe_offset(at.image))
            if _waits(scr):
                return
            if not lgmres_take(at, n, own, held, bound, columns, candidate):
                break
        lgmres_close(at, n, kept_outer, own, dst, columns, held, slot)
    else:
        _inner_solve[INNER](J, F, n, maxiter, outer, rtol, dst, own, held, slot)


@always_inline
def _first_inverse(H: PF, n: Int, alpha: Float32):
    """H = -alpha I."""
    for i in range(n):  # small-loop(over the rows)
        for j in range(n):  # small-loop(over the columns)
            H[unsafe_offset=i * n + j] = -alpha if i == j else Float32(0)


@always_inline
def _add_pair(H: PF, c: PF, d: PF, n: Int):
    """H += c d^T."""
    for i in range(n):  # small-loop(over the rows)
        for k in range(n):  # small-loop(over the columns)
            H[unsafe_offset=i * n + k] = _nd_add(H[unsafe_offset=i * n + k], _nd_mul(c[unsafe_offset=i], d[unsafe_offset=k]))


@always_inline
def thins(rank: Int, how: Int, n: Int) -> Bool:
    """Whether max_rank = `rank` (0: none) ever drops a pair of a problem of n variables. 'restart' and 'simple' wait for
    more than rank - 1 pairs, and more than n are held as their sum alone, which nothing thins (scipy's `collapse`): up to n.
    'svd' acts as soon as rank - 1 are held, so up to n + 1. PAST n + 1 SCIPY'S CODE AND ITS DOC PART, and the doc is
    followed: `svd_reduce` caps its bound at n and so drops a singular part of every n pairs whatever max_rank says, None
    included ("no rank reduction"). A matrix of order n has no rank above n, so there the bound asked for is met with
    every pair kept, and a part dropped is only the secant equations of the last steps lost: Broyden's methods no longer
    end after 2 n steps on a linear problem."""
    return rank > 0 and rank <= (n + 1 if how == RD_SVD else n)


@always_inline
def _reduce(H: PF, C: PF, D: PF, n: Int, alpha: Float32, kept: Int, rank: Int, how: Int, retain: Int) -> Int:
    """scipy's `LowRankMatrix` thinned before a pair is added (`rank`: its max_rank - 1): the pairs left, and H =
    -alpha I + sum c_k d_k^T of them. 'restart' drops them all and 'simple' the oldest, both past `rank`; 'svd' keeps
    the `retain` largest singular parts of the sum once `rank` pairs are held (scipy's "nothing to do" below)."""
    var left = kept
    if how == RD_SVD:
        var p = min(rank, n)
        if kept < p:
            return kept
        # D's rows made orthonormal, C taking the other factor (twice: float32); then C's rows made orthogonal
        for _ in range(2):  # small-loop(Gram-Schmidt and its repetition)
            for k in range(kept):  # small-loop(over the pairs)
                for i in range(k):  # small-loop(over the pairs before)
                    var r = opt_dot(D.unsafe_offset(i * n), D.unsafe_offset(k * n), n)
                    for j in range(n):  # small-loop(over the variables)
                        D[unsafe_offset=k * n + j] = _nd_sub(D[unsafe_offset=k * n + j], _nd_mul(r, D[unsafe_offset=i * n + j]))
                        C[unsafe_offset=i * n + j] = _nd_add(C[unsafe_offset=i * n + j], _nd_mul(r, C[unsafe_offset=k * n + j]))
                var size = _norm(D.unsafe_offset(k * n), n)
                for j in range(n):  # small-loop(over the variables)
                    D[unsafe_offset=k * n + j] = _nd_div(D[unsafe_offset=k * n + j], size) if size > Float32(0) else Float32(0)
                    C[unsafe_offset=k * n + j] = _nd_mul(size, C[unsafe_offset=k * n + j])
        for _ in range(30):  # small-loop(over Jacobi's sweeps: quadratic once small)
            var turned = False
            for i in range(kept - 1):  # small-loop(over the pairs of rows)
                for k in range(i + 1, kept):  # small-loop(over the pairs of rows)
                    var a = opt_dot(C.unsafe_offset(i * n), C.unsafe_offset(i * n), n)
                    var b = opt_dot(C.unsafe_offset(k * n), C.unsafe_offset(k * n), n)
                    var g = opt_dot(C.unsafe_offset(i * n), C.unsafe_offset(k * n), n)
                    if not (opt_abs(g) > _nd_mul(_EPS, _nd_mul(opt_sqrt(a), opt_sqrt(b)))):
                        continue
                    turned = True
                    var zeta = _nd_div(_nd_sub(b, a), _nd_mul(Float32(2), g))
                    var t = _nd_div(Float32(1), _nd_add(opt_abs(zeta), opt_sqrt(_nd_add(Float32(1), _nd_mul(
                        zeta, zeta)))))
                    if zeta < Float32(0):
                        t = -t
                    var c = _nd_div(Float32(1), opt_sqrt(_nd_add(Float32(1), _nd_mul(t, t))))
                    var s = _nd_mul(c, -t)
                    for j in range(n):  # small-loop(over the variables)
                        _turn(C, i * n + j, k * n + j, c, s)
                        _turn(D, i * n + j, k * n + j, c, s)
            if not turned:
                break
        left = max(0, min(retain if retain >= 0 else rank - 2, p - 1))
        for i in range(left):  # small-loop(over the parts kept, largest first)
            var top = i
            var most = opt_dot(C.unsafe_offset(i * n), C.unsafe_offset(i * n), n)
            for k in range(i + 1, kept):  # small-loop(over the parts left)
                var size = opt_dot(C.unsafe_offset(k * n), C.unsafe_offset(k * n), n)
                if size > most:
                    most = size
                    top = k
            if top != i:
                for j in range(n):  # small-loop(over the variables)
                    var c = C[unsafe_offset=i * n + j]
                    C[unsafe_offset=i * n + j] = C[unsafe_offset=top * n + j]
                    C[unsafe_offset=top * n + j] = c
                    var d = D[unsafe_offset=i * n + j]
                    D[unsafe_offset=i * n + j] = D[unsafe_offset=top * n + j]
                    D[unsafe_offset=top * n + j] = d
    else:
        if kept <= rank:
            return kept
        left = 0 if how == RD_RESTART else rank
        var gone = kept - left
        for k in range(left):  # small-loop(over the pairs that stay, moved to the front)
            _copy(C.unsafe_offset(k * n), C.unsafe_offset((k + gone) * n), n)
            _copy(D.unsafe_offset(k * n), D.unsafe_offset((k + gone) * n), n)
    _first_inverse(H, n, alpha)
    for k in range(left):  # small-loop(over the pairs that stay)
        _add_pair(H, C.unsafe_offset(k * n), D.unsafe_offset(k * n), n)
    return left


@always_inline
def _broyden_update[FIRST: Bool](H: PF, pairs: PF, n: Int, alpha: Float32, thinned: Bool, rank: Int, how: Int, retain: Int,
                                 x: PF, xt: PF, df: PF, u: PF, v: PF, mut kept: Int):
    """J^-1 += (dx - J^-1 df) d^T, d = J^-T dx / (df . J^-T dx) (FIRST: Broyden's good update), or df / |df|^2; the pairs
    thinned first. u: the step xt - x, written over; v: n words."""
    if thinned:
        kept = _reduce(H, pairs, pairs.unsafe_offset(rank * n), n, alpha, kept, rank - 1, how, retain)
    for i in range(n):  # small-loop(over the rows)
        u[unsafe_offset=i] = _nd_sub(u[unsafe_offset=i], opt_dot(H.unsafe_offset(i * n), df, n))
    var den = Float32(0)
    comptime if FIRST:
        for k in range(n):  # small-loop(over the columns)
            v[unsafe_offset=k] = Float32(0)
        for i in range(n):  # small-loop(over the rows, ascending: a word of the step, then its row)
            var moved_by = _nd_sub(xt[unsafe_offset=i], x[unsafe_offset=i])
            for k in range(n):  # small-loop(over the columns)
                v[unsafe_offset=k] = _nd_add(v[unsafe_offset=k], _nd_mul(H[unsafe_offset=i * n + k], moved_by))
        den = opt_dot(df, v, n)
    else:
        _copy(v, df, n)
        den = opt_dot(df, df, n)
    if den != Float32(0) and not opt_is_nan(den):
        for k in range(n):  # small-loop(over the columns)
            v[unsafe_offset=k] = _nd_div(v[unsafe_offset=k], den)
        _add_pair(H, u, v, n)
        if thinned:
            _copy(pairs.unsafe_offset(kept * n), u, n)
            _copy(pairs.unsafe_offset((rank + kept) * n), v, n)
            kept += 1


@always_inline
def _diagonal_update(d: PF, u: PF, df: PF, n: Int):
    """diagbroyden's: d the diagonal of -J, u the step."""
    var dd = opt_dot(u, u, n)
    if dd > Float32(0):
        for j in range(n):  # small-loop(over the variables)
            d[unsafe_offset=j] = _nd_sub(d[unsafe_offset=j], _nd_div(_nd_mul(_nd_add(df[unsafe_offset=j], _nd_mul(d[unsafe_offset=j], u[unsafe_offset=j])), u[unsafe_offset=j]), dd))


@always_inline
def _exciting_update(d: PF, f: PF, ft: PF, alpha: Float32, most: Float32, n: Int):
    """excitingmixing's: a variable whose value kept its sign takes a longer step."""
    for j in range(n):  # small-loop(over the variables)
        var b = _nd_add(d[unsafe_offset=j], alpha) if _nd_mul(ft[unsafe_offset=j], f[unsafe_offset=j]) > Float32(0) else alpha
        d[unsafe_offset=j] = opt_clamp(b, Float32(0), most)


@always_inline
def _anderson_factor(dF: PF, G: PF, E: PF, memory: Int, n: Int, w0: Float32, kept: Int, head: Int) -> Bool:
    """The factor of the normal matrix of Anderson's `kept` pairs (at least one), the newest at slot head - 1, into G; once
    a pair taken, however many steps are made with them. False: it is singular."""
    var fresh = (head - 1 + memory) % memory
    for i in range(kept):  # small-loop(over the pairs, oldest first)
        var si = (head - kept + i + memory) % memory
        var d = opt_dot(dF.unsafe_offset(si * n), dF.unsafe_offset(fresh * n), n)
        E[unsafe_offset=si * memory + fresh] = d
        E[unsafe_offset=fresh * memory + si] = d
    for i in range(kept):  # small-loop(over the pairs, oldest first)
        var row = E.unsafe_offset(((head - kept + i + memory) % memory) * memory)
        for k in range(kept):  # small-loop(over the pairs, oldest first)
            G[unsafe_offset=i * kept + k] = row[unsafe_offset=(head - kept + k + memory) % memory]
        G[unsafe_offset=i * kept + i] = _nd_mul(_nd_add(Float32(1), _nd_mul(w0, w0)), G[unsafe_offset=i * kept + i])
    return opt_cholesky(G, kept)


@always_inline
def _anderson_step(dX: PF, dF: PF, G: PF, y: PF, memory: Int, n: Int, alpha: Float32, kept: Int, head: Int, f: PF, dst: PF):
    """dst = -J^-1 f of Anderson's approximation over its `kept` pairs, whose factor is G (`_anderson_factor`); none: the
    step without them."""
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = _nd_mul(alpha, f[unsafe_offset=j])
    if kept == 0:
        return
    for i in range(kept):  # small-loop(over the pairs, oldest first)
        y[unsafe_offset=i] = opt_dot(dF.unsafe_offset(((head - kept + i + memory) % memory) * n), f, n)
    opt_cholesky_solve(G, kept, y)
    for i in range(kept):  # small-loop(over the pairs, oldest first)
        var si = ((head - kept + i + memory) % memory) * n
        for j in range(n):  # small-loop(over the variables)
            dst[unsafe_offset=j] = _nd_sub(dst[unsafe_offset=j], _nd_mul(y[unsafe_offset=i], _nd_add(dX[unsafe_offset=si + j], _nd_mul(alpha, dF[unsafe_offset=si + j]))))


# ---- krylov's preconditioner (scipy's inner_M = InverseJacobian(an approximation); lane w813): M, the approximation's own
# solve, multiplies from the right (J M y = F, dx = -M y), so the inner solver's residual is the Newton step's own. No
# other method pays for it: a compile-time word of the unit
comptime HELD_BROYDEN1 = 2     # (optimize/value_objects.mojo VO_*)
comptime HELD_BROYDEN2 = 3
comptime HELD_ANDERSON = 4
comptime HELD_DIAGONAL = 5
comptime HELD_LINEAR = 6
comptime HELD_EXCITING = 7

# the unit's compile-time word: no preconditioner; one kept as numbers; the inverse of a KrylovJacobian, which is an inner
# solve of its own with the same exact Jacobian (scipy's `solve(rhs, tol=0)`: to its inner_maxiter), under a
# preconditioner of its own or none: another such solve, and so on to any depth, or one kept as numbers
comptime HELD_NONE = 0
comptime HELD_KEPT = 1
comptime HELD_SOLVED = 2


@always_inline
def held_scratch(kind: Int, n: Int, rank: Int, memory: Int) -> Int:
    """The words of a preconditioner kept as numbers: a matrix and its pairs; anderson's two counts, pairs and matrices; a
    diagonal. (A chain of solves before it: spectral/krylov_nest.mojo `nest_level_words` a level, and one.)"""
    if kind == HELD_BROYDEN1 or kind == HELD_BROYDEN2:
        return n * n + (2 * rank * n if rank <= n + 1 else 0)  # (`thins`: at most n + 1)
    if kind == HELD_ANDERSON:
        return 2 + 2 * memory * n + 2 * memory * memory + memory
    return n


struct Held(ImplicitlyCopyable, Movable):
    """The settings of a preconditioner (RQ_HELD_*, RP_HELD_*); alpha: scipy's guess where none was given."""

    var kind: Int    # of the one kept as numbers (0: none, behind the solves)
    var rank: Int
    var memory: Int  # anderson's M
    var levels: Int  # the solves before it, and their words in `a`
    var levels_at: Int
    var alpha: Float32
    var w0: Float32

    @always_inline
    def __init__(out self, p: PF, q: PI):
        self.kind = Int(q[unsafe_offset=RQ_HELD])
        self.rank = Int(q[unsafe_offset=RQ_HELD_RANK])
        self.memory = Int(q[unsafe_offset=RQ_HELD_MEMORY])
        self.levels = Int(q[unsafe_offset=RQ_LEVELS])
        self.levels_at = Int(q[unsafe_offset=RQ_LEVELS_AT])
        self.alpha = p[unsafe_offset=RP_HELD_ALPHA]
        self.w0 = p[unsafe_offset=RP_HELD_W0]


@always_inline
def _krylov_scratch(n: Int, memory: Int, outer: Int) -> Int:
    return max(unit_lgmres_scratch(n, memory, outer), unit_short_scratch(n))


@always_inline
def _held_times[HELD: Int, ASKS: Bool = False](J: _JacobianMap[ASKS], H: PF, n: Int, how: Held, alpha: Float32, v: PF,
                                               dst: PF):
    """dst = M v. `alpha`: the preconditioner's, as `_nonlin` settled it (a parameter of its own, never `how`'s field)."""
    comptime if HELD == HELD_SOLVED:
        comptime assert (RK_LGMRES == NEST_LGMRES and RK_GMRES == NEST_GMRES and RK_BICGSTAB == NEST_BICGSTAB
                         and RK_CGS == NEST_CGS and RK_MINRES == NEST_MINRES and RK_TFQMR == NEST_TFQMR), "one set of codes"
        var leaf = _HeldLeaf[ASKS](J.copy(), nest_end(H, n).unsafe_origin_cast[MutUntrackedOrigin](), n, how, alpha)
        nest_times(leaf, H, n, v, dst)
    else:
        _kept_times(H, n, how, alpha, v, dst)


@always_inline
def _kept_times(H: PF, n: Int, how: Held, alpha: Float32, v: PF, dst: PF):
    """dst = M v of a preconditioner kept as numbers at H."""
    var kind = how.kind
    if kind == HELD_ANDERSON:
        var dX = H.unsafe_offset(2)
        var dF = dX.unsafe_offset(how.memory * n)
        var G = dF.unsafe_offset(how.memory * n)
        var y = G.unsafe_offset(how.memory * how.memory)
        _anderson_step(dX, dF, G, y, how.memory, n, alpha, Int(H[unsafe_offset=0]), Int(H[unsafe_offset=1]), v, dst)
        for j in range(n):  # small-loop(over the variables)
            dst[unsafe_offset=j] = -dst[unsafe_offset=j]
    elif kind == HELD_BROYDEN1 or kind == HELD_BROYDEN2:
        for i in range(n):  # small-loop(over the rows)
            dst[unsafe_offset=i] = opt_dot(H.unsafe_offset(i * n), v, n)
    elif kind == HELD_DIAGONAL:
        for j in range(n):  # small-loop(over the variables)
            dst[unsafe_offset=j] = -_nd_div(v[unsafe_offset=j], H[unsafe_offset=j])
    else:  # linear mixing (alpha at every variable) and exciting mixing
        for j in range(n):  # small-loop(over the variables)
            dst[unsafe_offset=j] = -_nd_mul(H[unsafe_offset=j], v[unsafe_offset=j])


@fieldwise_init
struct _HeldLeaf[ASKS: Bool = False](Copyable, KrylovNestLeaf, Movable):
    """J, and the preconditioner of the last solve of the chain, kept as numbers at H, or none (kind 0). (Fields untracked,
    as `_JacobianMap`'s.)"""

    var J: _JacobianMap[Self.ASKS]
    var H: _UPF
    var n: Int
    var how: Held
    var alpha: Float32

    @always_inline
    def apply(self, v: PF, dst: PF):
        self.J.apply(v, dst)

    @always_inline
    def close(self, v: PF, dst: PF):
        if self.how.kind == 0:
            _copy(dst, v, self.n)
        else:
            _kept_times(self.H.unsafe_origin_cast[MutAnyOrigin](), self.n, self.how, self.alpha, v, dst)


@fieldwise_init
struct _HeldMap[HELD: Int, ASKS: Bool = False](Copyable, KrylovMap, Movable):
    """J M as a product; `mid`: n words for M v. (Fields untracked, as `_JacobianMap`'s.)"""

    var J: _JacobianMap[Self.ASKS]
    var H: _UPF
    var mid: _UPF
    var n: Int
    var how: Held
    var alpha: Float32  # the preconditioner's, settled by `_nonlin`

    @always_inline
    def apply(self, v: PF, dst: PF):
        var mid = self.mid.unsafe_origin_cast[MutAnyOrigin]()
        _held_times[Self.HELD, Self.ASKS](self.J, self.H.unsafe_origin_cast[MutAnyOrigin](), self.n, self.how, self.alpha, v, mid)
        self.J.apply(mid, dst)


@fieldwise_init
struct _LinePhi[ASKS: Bool = False](Copyable, Movable, OptPhiFn):
    """phi(s) = |F(x + s dx)|^2 and its slope 2 F . (J dx), exact where scipy differences phi (with ASKS 2 (J^T F) . dx, a
    pull: lane w1255); the point in xt, F in ft.
    (Fields untracked, as `_JacobianMap`'s.)"""

    var plan: _UPF
    var scr: _UPF
    var tan: _UPF
    var x: _UPF
    var dx: _UPF
    var xt: _UPF
    var ft: _UPF
    var tmp: _UPF
    var n: Int

    @always_inline
    def eval(self, t: Float32, mut value: Float32, mut slope: Float32):
        var plan = self.plan.unsafe_origin_cast[MutAnyOrigin]()
        var scr = self.scr.unsafe_origin_cast[MutAnyOrigin]()
        var dx = self.dx.unsafe_origin_cast[MutAnyOrigin]()
        var ft = self.ft.unsafe_origin_cast[MutAnyOrigin]()
        var tmp = self.tmp.unsafe_origin_cast[MutAnyOrigin]()
        value = _at_step[Self.ASKS](plan, scr, self.x.unsafe_origin_cast[MutAnyOrigin](), dx, t, self.n,
                                    self.xt.unsafe_origin_cast[MutAnyOrigin](), ft)
        comptime if Self.ASKS:
            ask_pull(plan, scr, self.xt.unsafe_origin_cast[MutAnyOrigin](), ft, tmp, self.n)
            slope = _nd_mul(Float32(2), opt_dot(tmp, dx, self.n))
        else:
            um_jacobian_product(plan, scr, self.tan.unsafe_origin_cast[MutAnyOrigin](), dx, tmp)
            slope = _nd_mul(Float32(2), opt_dot(ft, tmp, self.n))


@always_inline
def _wolfe[ASKS: Bool = False](plan: PF, scr: PF, tan: PF, x: PF, dx: PF, F: PF, phi0: Float32, n: Int, xt: PF, ft: PF,
                               tmp: PF, mut nfev: Int) -> Float32:
    """scipy's `scalar_search_wolfe1(phi, derphi, phi0, xtol=1e-2, amin=1e-2)`, a full step where it finds none; as
    `_armijo`."""
    var slope = Float32(0)
    comptime if ASKS:
        ask_pull(plan, scr, x, F, tmp, n)
        slope = _nd_mul(Float32(2), opt_dot(tmp, dx, n))
    else:
        um_jacobian_product(plan, scr, tan, dx, tmp)
        slope = _nd_mul(Float32(2), opt_dot(F, tmp, n))
    var line = _LinePhi[ASKS](
        plan.unsafe_origin_cast[MutUntrackedOrigin](), scr.unsafe_origin_cast[MutUntrackedOrigin](),
        tan.unsafe_origin_cast[MutUntrackedOrigin](), x.unsafe_origin_cast[MutUntrackedOrigin](),
        dx.unsafe_origin_cast[MutUntrackedOrigin](), xt.unsafe_origin_cast[MutUntrackedOrigin](),
        ft.unsafe_origin_cast[MutUntrackedOrigin](), tmp.unsafe_origin_cast[MutUntrackedOrigin](), n)
    var phi = Float32(0)
    if opt_dcsrch(line, Float32(1), phi0, slope, Float32(1.0e-4), Float32(0.9), Float32(1.0e-2), Float32(1.0e-2),
                  Float32(50), 100, phi, nfev):
        return phi
    nfev += 1
    return _at_step[ASKS](plan, scr, x, dx, Float32(1), n, xt, ft)


@always_inline
def _at_step[ASKS: Bool = False](plan: PF, scr: PF, x: PF, dx: PF, s: Float32, n: Int, xt: PF, ft: PF) -> Float32:
    """|F(x + s dx)|^2; the point in xt, F in ft."""
    for j in range(n):  # small-loop(over the variables)
        xt[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], _nd_mul(s, dx[unsafe_offset=j]))
    _outputs[ASKS](plan, scr, xt, ft)
    return opt_dot(ft, ft, n)


@always_inline
def _armijo[ASKS: Bool = False](plan: PF, scr: PF, x: PF, dx: PF, phi0: Float32, n: Int, xt: PF, ft: PF,
                                mut nfev: Int) -> Float32:
    """scipy's `scalar_search_armijo(phi, phi0, -phi0, amin=1e-2)` on phi(s) = |F(x + s dx)|^2, a full step where it
    finds none. xt and ft hold the point taken; its phi."""
    var c1 = Float32(1.0e-4)
    var amin = Float32(1.0e-2)
    var d0 = -phi0
    var a0 = Float32(1)
    var p0 = _at_step[ASKS](plan, scr, x, dx, a0, n, xt, ft)
    nfev += 1
    while not (p0 < _nd_inf()) and a0 > amin:  # small-loop(over the halvings of a step that left F's domain)
        a0 = _nd_mul(Float32(0.5), a0)
        p0 = _at_step[ASKS](plan, scr, x, dx, a0, n, xt, ft)
        nfev += 1
    if p0 <= _nd_add(phi0, _nd_mul(_nd_mul(c1, a0), d0)) or not (p0 < _nd_inf()):
        return p0
    var a1 = _nd_div(_nd_mul(Float32(0.5), _nd_mul(phi0, _nd_mul(a0, a0))), _nd_sub(_nd_sub(p0, phi0), _nd_mul(d0, a0)))
    var p1 = _at_step[ASKS](plan, scr, x, dx, a1, n, xt, ft)
    nfev += 1
    if p1 <= _nd_add(phi0, _nd_mul(_nd_mul(c1, a1), d0)):
        return p1
    while a1 > amin:  # small-loop(over the cubic steps: each at most half the last, down to amin)
        var aa = _nd_mul(a0, a0)
        var bb = _nd_mul(a1, a1)
        var den = _nd_mul(_nd_mul(aa, bb), _nd_sub(a1, a0))
        var e1 = _nd_sub(_nd_sub(p1, phi0), _nd_mul(d0, a1))
        var e0 = _nd_sub(_nd_sub(p0, phi0), _nd_mul(d0, a0))
        var a = _nd_div(_nd_sub(_nd_mul(aa, e1), _nd_mul(bb, e0)), den)
        var b = _nd_div(_nd_sub(_nd_mul(_nd_mul(bb, a1), e0), _nd_mul(_nd_mul(aa, a0), e1)), den)
        var rad = opt_abs(_nd_sub(_nd_mul(b, b), _nd_mul(_nd_mul(Float32(3), a), d0)))
        var a2 = _nd_div(_nd_sub(opt_sqrt(rad), b), _nd_mul(Float32(3), a))
        var p2 = _at_step[ASKS](plan, scr, x, dx, a2, n, xt, ft)
        nfev += 1
        if p2 <= _nd_add(phi0, _nd_mul(_nd_mul(c1, a2), d0)):
            return p2
        if (_nd_sub(a1, a2) > _nd_mul(Float32(0.5), a1)
                or _nd_sub(Float32(1), _nd_div(a2, a1)) < Float32(0.96)):
            a2 = _nd_mul(Float32(0.5), a1)
        if not (a2 < a1):
            break  # a NaN: no shorter step to try
        a0 = a1
        a1 = a2
        p0 = p1
        p1 = p2
    nfev += 1
    return _at_step[ASKS](plan, scr, x, dx, Float32(1), n, xt, ft)


@always_inline
def _nonlin[METHOD: Int, INNER: Int, HELD: Int, ASKS: Bool = False](
        plan: PF, x: PF, f: PF, info: PF, n: Int, slots: Int, p: PF, maxiter: Int, memory: Int, search: Int, fixed: Int,
        outer: Int, rank: Int, how: Int, retain: Int, given: Held, ws: PF, products: Bool = False):
    """scipy's `nonlin_solve` from x (in place) with METHOD's Jacobian (krylov: INNER's solves; HELD: under the
    preconditioner `given`, an approximation of the inverse Jacobian kept beside them, thinned by `how`, `retain`): status 1 at the tolerances (the max-norms of F and of the step), 2 at maxiter, ROOT_NO_STEP."""
    var scr = ws
    var tan = ws.unsafe_offset(2 * slots)
    var dx = tan.unsafe_offset(slots)
    var xt = dx.unsafe_offset(n)
    var ft = xt.unsafe_offset(n)
    var df = ft.unsafe_offset(n)
    var u = df.unsafe_offset(n)
    var v = u.unsafe_offset(n)
    var own = v.unsafe_offset(n)
    var fresh = True  # ASKS: no iteration is kept yet: this run begins at x0
    comptime if ASKS:
        fresh = not ask_resumes(scr)
        if fresh:
            _outputs[ASKS](plan, scr, x, f)
            if _waits(scr):
                return
    else:
        um_outputs(plan, scr, x, f)
    var nfev = 1
    var fnorm = _norm(f, n)
    var f0 = opt_norm_inf(f, n)
    var alpha = p[unsafe_offset=RP_ALPHA]
    if alpha == Float32(0):
        alpha = _nd_div(_nd_mul(Float32(0.5), opt_max(_norm(x, n), Float32(1))), fnorm) if fnorm != Float32(
            0) else Float32(1)
    if not ASKS or fresh:  # (without ASKS a constant)
        comptime if METHOD == ROOT_BROYDEN1 or METHOD == ROOT_BROYDEN2:
            _first_inverse(own, n, alpha)
        elif METHOD == ROOT_DIAGBROYDEN or METHOD == ROOT_EXCITINGMIXING:
            for j in range(n):  # small-loop(over the variables)
                v[unsafe_offset=j] = _nd_div(Float32(1), alpha) if METHOD == ROOT_DIAGBROYDEN else alpha
    var thinned = thins(rank, how, n)
    var pairs = own.unsafe_offset(n * n)
    # HELD: the preconditioner's words behind the inner solver's: the frames of a chain of solves, then (`numbers`) a matrix
    # and its pairs, or a diagonal
    var aid = own.unsafe_offset(_krylov_scratch(n, memory, outer))
    var numbers = aid
    # (the preconditioner's alpha is a number of its own, never a field changed in a copy of `given`: an Apple GPU reads
    # zeros through such a copy, tools/ops/check_metal_pointers.py "args-copy"; `_held_times` and `_HeldMap` take it)
    var held_alpha = given.alpha
    var held_thinned = thins(given.rank, how, n)
    var held_kept = 0
    comptime if HELD != HELD_NONE:
        if held_alpha == Float32(0) and fnorm != Float32(0):
            held_alpha = _nd_div(_nd_mul(Float32(0.5), opt_max(_norm(x, n), Float32(1))), fnorm)
        elif held_alpha == Float32(0):
            held_alpha = Float32(1)
        if not ASKS or fresh:  # (without ASKS a constant)
            comptime if HELD == HELD_SOLVED:
                numbers = nest_lay(aid, p.unsafe_offset(given.levels_at), given.levels, n)
            if given.kind == HELD_BROYDEN1 or given.kind == HELD_BROYDEN2:
                _first_inverse(numbers, n, held_alpha)
            elif given.kind == HELD_ANDERSON:
                numbers[unsafe_offset=0] = Float32(0)
                numbers[unsafe_offset=1] = Float32(0)
            elif given.kind != 0:
                for j in range(n):  # small-loop(over the variables)
                    numbers[unsafe_offset=j] = _nd_div(Float32(1), held_alpha) if given.kind == HELD_DIAGONAL else held_alpha
        else:
            comptime if HELD == HELD_SOLVED:
                numbers = nest_end(aid, n)  # (the frames, and the corrections they carry, are where they were laid)
    # the pairs held (anderson: the newest at slot (head - 1) mod memory; lgmres: its corrections, the next at `head`)
    var kept = 0
    var head = 0
    var eta = Float32(1.0e-3)
    var dxn = _nd_inf()
    var status = 2
    var still = 0  # R6: the steps in a row that moved no word of x
    var checks = 0
    var left = maxiter
    var inside = False  # ASKS, krylov: this run begins behind the direction, which stands in dx
    var again = False   # ASKS, broyden: the kept iteration's inverse overflowed and was made the first one before its ask
    comptime if ASKS:
        if not fresh:
            var keep = _kept(scr, n)
            nfev = word_int(keep[unsafe_offset=0])
            fnorm = keep[unsafe_offset=1]
            f0 = keep[unsafe_offset=2]
            alpha = keep[unsafe_offset=3]
            held_alpha = keep[unsafe_offset=4]
            held_kept = word_int(keep[unsafe_offset=5])
            kept = word_int(keep[unsafe_offset=6])
            head = word_int(keep[unsafe_offset=7])
            eta = keep[unsafe_offset=8]
            dxn = keep[unsafe_offset=9]
            still = word_int(keep[unsafe_offset=10])
            checks = word_int(keep[unsafe_offset=11])
            again = word_int(keep[unsafe_offset=12]) != 0
            left = maxiter - checks
            inside = word_int(scr[unsafe_offset=AS_MARK]) == 2 * checks + 1
    for _ in range(left):  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            if not inside and ask_boundary(scr, 2 * checks):
                var keep = _kept(scr, n)
                keep[unsafe_offset=0] = int_word(nfev)
                keep[unsafe_offset=1] = fnorm
                keep[unsafe_offset=2] = f0
                keep[unsafe_offset=3] = alpha
                keep[unsafe_offset=4] = held_alpha
                keep[unsafe_offset=5] = int_word(held_kept)
                keep[unsafe_offset=6] = int_word(kept)
                keep[unsafe_offset=7] = int_word(head)
                keep[unsafe_offset=8] = eta
                keep[unsafe_offset=9] = dxn
                keep[unsafe_offset=10] = int_word(still)
                keep[unsafe_offset=11] = int_word(checks)
                keep[unsafe_offset=12] = int_word(0)
                again = False
        checks += 1
        var fn_ = opt_norm_inf(f, n)
        if fn_ == Float32(0):
            status = 1
            break
        if fixed > 0:
            if checks > fixed:
                break  # scipy: this many iterations were asked for, and status 2 says so
        elif (fn_ <= p[unsafe_offset=RP_FATOL] and _nd_div(fn_, p[unsafe_offset=RP_FRTOL]) <= f0 and dxn <= p[unsafe_offset=RP_XATOL]
              and _nd_div(dxn, p[unsafe_offset=RP_XRTOL]) <= opt_norm_inf(x, n)):
            status = 1
            break
        # dx = -J^-1 F
        comptime if METHOD == ROOT_BROYDEN1 or METHOD == ROOT_BROYDEN2:
            for i in range(n):  # small-loop(over the rows)
                dx[unsafe_offset=i] = -opt_dot(own.unsafe_offset(i * n), f, n)
        elif METHOD == ROOT_LINEARMIXING:
            for j in range(n):  # small-loop(over the variables)
                dx[unsafe_offset=j] = _nd_mul(alpha, f[unsafe_offset=j])
        elif METHOD == ROOT_DIAGBROYDEN:
            for j in range(n):  # small-loop(over the variables)
                dx[unsafe_offset=j] = _nd_div(f[unsafe_offset=j], v[unsafe_offset=j])
        elif METHOD == ROOT_EXCITINGMIXING:
            for j in range(n):  # small-loop(over the variables)
                dx[unsafe_offset=j] = _nd_mul(v[unsafe_offset=j], f[unsafe_offset=j])
        elif METHOD == ROOT_KRYLOV:
            if not ASKS or not inside:  # (without ASKS a constant)
                # lane w1261, ASKS alone: the products of the inner solve are asked one by one (`products`: the host's
                # decision, which laid the tape's rows for it) or read off the matrix
                var pushed = False
                comptime if ASKS:
                    pushed = products
                    if not pushed:
                        ask_jacobian(plan, scr, x, tan, n)
                        if _waits(scr):
                            return
                var J = _JacobianMap[ASKS](plan.unsafe_origin_cast[MutUntrackedOrigin](),
                                           scr.unsafe_origin_cast[MutUntrackedOrigin](),
                                           tan.unsafe_origin_cast[MutUntrackedOrigin](),
                                           x.unsafe_origin_cast[MutUntrackedOrigin](), pushed)
                comptime if HELD != HELD_NONE:  # J M y = F, then dx = -M y
                    var JM = _HeldMap[HELD, ASKS](J.copy(), aid.unsafe_origin_cast[MutUntrackedOrigin](),
                                                  df.unsafe_origin_cast[MutUntrackedOrigin](), n, given, held_alpha)
                    comptime if ASKS:
                        if pushed:
                            _inner_pushed[INNER](JM, scr, f, n, memory, outer, opt_min(eta, _nd_mul(eta, fnorm)), u, own,
                                                 kept, head)
                            if _waits(scr):
                                return
                        else:
                            _inner_solve[INNER](JM, f, n, memory, outer, opt_min(eta, _nd_mul(eta, fnorm)), u, own, kept,
                                                head)
                    else:
                        _inner_solve[INNER](JM, f, n, memory, outer, opt_min(eta, _nd_mul(eta, fnorm)), u, own, kept, head)
                    _held_times[HELD, ASKS](J, aid, n, given, held_alpha, u, dx)
                else:
                    comptime if ASKS:
                        if pushed:
                            _inner_pushed[INNER](J, scr, f, n, memory, outer, opt_min(eta, _nd_mul(eta, fnorm)), dx, own,
                                                 kept, head)
                            if _waits(scr):
                                return
                        else:
                            _inner_solve[INNER](J, f, n, memory, outer, opt_min(eta, _nd_mul(eta, fnorm)), dx, own, kept,
                                                head)
                    else:
                        _inner_solve[INNER](J, f, n, memory, outer, opt_min(eta, _nd_mul(eta, fnorm)), dx, own, kept, head)
                for j in range(n):  # small-loop(over the variables)
                    dx[unsafe_offset=j] = -dx[unsafe_offset=j]
            comptime if ASKS:
                inside = False
                if ask_boundary(scr, 2 * checks - 1):  # (the other scalars are the iteration's first boundary's)
                    _kept(scr, n)[unsafe_offset=6] = int_word(kept)
                    _kept(scr, n)[unsafe_offset=7] = int_word(head)
        else:
            # Anderson: dX (memory x n), dF (memory x n), the normal matrix, its right-hand side, and the products of
            # the dF by their slots (memory x memory: only the newest pair's are formed, the others stand)
            var dX = own
            var dF = own.unsafe_offset(memory * n)
            var G = dF.unsafe_offset(memory * n)
            var y = G.unsafe_offset(memory * memory)
            var E = y.unsafe_offset(memory)
            if kept > 0 and not _anderson_factor(dF, G, E, memory, n, p[unsafe_offset=RP_W0], kept, head):
                kept = 0  # scipy: a singular matrix drops the history
            _anderson_step(dX, dF, G, y, memory, n, alpha, kept, head, f, dx)
        dxn = opt_norm_inf(dx, n)
        comptime if METHOD == ROOT_BROYDEN1 or METHOD == ROOT_BROYDEN2:
            comptime if ASKS:
                if again:
                    dxn = _nd_inf()  # (the inverse that said so is the first one already)
                elif not (dxn < _nd_inf()):
                    _kept(scr, n)[unsafe_offset=12] = int_word(1)
            if not (dxn < _nd_inf()):
                # scipy: an inverse that overflowed is the first one again
                _first_inverse(own, n, alpha)
                kept = 0
                for j in range(n):  # small-loop(over the variables)
                    dx[unsafe_offset=j] = _nd_mul(alpha, f[unsafe_offset=j])
                dxn = opt_norm_inf(dx, n)
        if not (dxn > Float32(0) and dxn < _nd_inf()):
            status = ROOT_NO_STEP  # R5
            break
        var phi = Float32(0)
        if search == RS_NONE:
            phi = _at_step[ASKS](plan, scr, x, dx, Float32(1), n, xt, ft)
            nfev += 1
        elif search == RS_WOLFE:
            phi = _wolfe[ASKS](plan, scr, tan, x, dx, f, _nd_mul(fnorm, fnorm), n, xt, ft, df, nfev)
        else:
            phi = _armijo[ASKS](plan, scr, x, dx, _nd_mul(fnorm, fnorm), n, xt, ft, nfev)
        comptime if ASKS:
            if _waits(scr):
                return
        # the Jacobian's update from the step taken: u = x_new - x, df = F_new - F
        var moved = False
        for j in range(n):  # small-loop(over the variables)
            u[unsafe_offset=j] = _nd_sub(xt[unsafe_offset=j], x[unsafe_offset=j])
            df[unsafe_offset=j] = _nd_sub(ft[unsafe_offset=j], f[unsafe_offset=j])
            moved = moved or xt[unsafe_offset=j] != x[unsafe_offset=j]
        still = 0 if moved else still + 1
        comptime if METHOD == ROOT_BROYDEN1 or METHOD == ROOT_BROYDEN2:
            _broyden_update[METHOD == ROOT_BROYDEN1](own, pairs, n, alpha, thinned, rank, how, retain, x, xt, df, u, v, kept)
        elif METHOD == ROOT_DIAGBROYDEN:
            _diagonal_update(v, u, df, n)
        elif METHOD == ROOT_EXCITINGMIXING:
            _exciting_update(v, f, ft, alpha, p[unsafe_offset=RP_ALPHAMAX], n)
        elif METHOD == ROOT_KRYLOV:
            comptime if HELD != HELD_NONE:  # the preconditioner follows the iteration, as scipy's InverseJacobian.update
                if given.kind == HELD_BROYDEN1:
                    _broyden_update[True](numbers, numbers.unsafe_offset(n * n), n, held_alpha, held_thinned, given.rank, how, retain, x, xt,
                                          df, u, v, held_kept)
                elif given.kind == HELD_BROYDEN2:
                    _broyden_update[False](numbers, numbers.unsafe_offset(n * n), n, held_alpha, held_thinned, given.rank, how, retain, x, xt,
                                           df, u, v, held_kept)
                elif given.kind == HELD_DIAGONAL:
                    _diagonal_update(numbers, u, df, n)
                elif given.kind == HELD_EXCITING:
                    _exciting_update(numbers, f, ft, held_alpha, p[unsafe_offset=RP_HELD_ALPHAMAX], n)
                elif given.kind == HELD_ANDERSON and given.memory > 0:
                    var place = Int(numbers[unsafe_offset=1])
                    var taken = min(Int(numbers[unsafe_offset=0]) + 1, given.memory)
                    var after = (place + 1) % given.memory
                    var of_f = numbers.unsafe_offset(2).unsafe_offset(given.memory * n)
                    var normal = of_f.unsafe_offset(given.memory * n)
                    _copy(numbers.unsafe_offset(2).unsafe_offset(place * n), u, n)
                    _copy(of_f.unsafe_offset(place * n), df, n)
                    # the pairs' matrix is factored here, once an iteration, and not in every product of the inner solve; a
                    # singular one drops the history
                    if not _anderson_factor(of_f, normal, normal.unsafe_offset(given.memory * given.memory).unsafe_offset(given.memory),
                                            given.memory, n, given.w0, taken, after):
                        taken = 0
                    numbers[unsafe_offset=0] = Float32(taken)
                    numbers[unsafe_offset=1] = Float32(after)
        elif METHOD == ROOT_ANDERSON:
            if memory > 0:
                _copy(own.unsafe_offset(head * n), u, n)
                _copy(own.unsafe_offset((memory + head) * n), df, n)
                head = (head + 1) % memory
                kept = min(kept + 1, memory)
        _copy(x, xt, n)
        _copy(f, ft, n)
        if still >= ROOT_STILL and fixed == 0:
            status = ROOT_NO_STEP  # R6
            break
        # Eisenstat and Walker's forcing term, as scipy sets it
        var ratio = _nd_div(phi, _nd_mul(fnorm, fnorm))
        var next = _nd_mul(Float32(0.9), ratio)
        var held = _nd_mul(Float32(0.9), _nd_mul(eta, eta))
        eta = opt_min(Float32(0.9999), next if held < Float32(0.1) else opt_max(next, held))
        fnorm = opt_sqrt(phi)
    info[unsafe_offset=RI_STATUS] = Float32(status)
    info[unsafe_offset=RI_NIT] = Float32(checks)
    info[unsafe_offset=RI_NFEV] = Float32(nfev)
    info[unsafe_offset=RI_NJEV] = Float32(0)


# ---------------------------------------------------------------- df-sane (scipy/optimize/_spectral.py)


@always_inline
def _shorter(a: Float32, phi: Float32, fk: Float32) -> Float32:
    """The next trial length: the parabola's, between a tenth and a half of this one."""
    var t = _nd_div(_nd_mul(_nd_mul(a, a), fk), _nd_add(phi, _nd_mul(_nd_sub(_nd_mul(Float32(2), a), Float32(1)), fk)))
    return opt_clamp(t, _nd_mul(_TAU_MIN, a), _nd_mul(_TAU_MAX, a))


@always_inline
def _dfsane[ASKS: Bool = False](plan: PF, x: PF, f: PF, info: PF, n: Int, slots: Int, p: PF, maxfev: Int, memory: Int,
                                search: Int, ws: PF):
    """scipy's `_root_df_sane` from x (in place): status 1 converged, 2 maxfev reached."""
    var scr = ws
    var d = ws.unsafe_offset(3 * slots)
    var xt = d.unsafe_offset(n)
    var ft = xt.unsafe_offset(n)
    var past = ws.unsafe_offset(3 * slots).unsafe_offset(6 * n)
    var fresh = True  # ASKS, as in `_nonlin`
    comptime if ASKS:
        fresh = not ask_resumes(scr)
        if fresh:
            _outputs[ASKS](plan, scr, x, f)
            if _waits(scr):
                return
    else:
        um_outputs(plan, scr, x, f)
    var nfev = 1
    var fk = opt_dot(f, f, n)
    var f_start = fk
    var stop = _nd_add(_nd_mul(opt_max(p[unsafe_offset=RP_FRTOL], ROOT_FTOL_MIN), opt_sqrt(fk)), p[unsafe_offset=RP_FATOL])
    var sigma = p[unsafe_offset=RP_SIGMA0]
    var eps = p[unsafe_offset=RP_SIGMA_EPS]
    if not ASKS or fresh:  # (without ASKS a constant)
        for i in range(memory):  # small-loop(over the history)
            past[unsafe_offset=i] = fk
    var Q = Float32(1)
    var C = fk
    var k = 0
    var status = 2
    comptime if ASKS:
        if not fresh:
            var keep = _kept(scr, n)
            nfev = word_int(keep[unsafe_offset=0])
            fk = keep[unsafe_offset=1]
            f_start = keep[unsafe_offset=2]
            stop = keep[unsafe_offset=3]
            sigma = keep[unsafe_offset=4]
            Q = keep[unsafe_offset=5]
            C = keep[unsafe_offset=6]
            k = word_int(keep[unsafe_offset=7])
    while True:  # small-loop(over the iterations, bounded by maxfev)
        if opt_sqrt(fk) < stop:
            status = 1
            break
        if opt_abs(sigma) > _nd_div(Float32(1), eps):
            sigma = _nd_div(Float32(1), eps) if sigma > Float32(0) else -_nd_div(Float32(1), eps)
        elif opt_abs(sigma) < eps:
            sigma = eps
        for j in range(n):  # small-loop(over the variables)
            d[unsafe_offset=j] = -_nd_mul(sigma, f[unsafe_offset=j])
        var step = Float32(k + 1)
        var eta = _nd_div(_nd_div(f_start, step), step)
        var bar = C
        if search == RS_CRUZ:
            bar = past[unsafe_offset=0]
            for i in range(1, memory):  # small-loop(over the history)
                bar = opt_max(bar, past[unsafe_offset=i])
        bar = _nd_add(bar, eta)
        var ap = Float32(1)
        var am = Float32(1)
        var phi = Float32(0)
        var found = False
        comptime if ASKS:
            if not fresh:  # this run begins at a pair of trials of this iteration: what stands above was made again
                ap = _kept(scr, n)[unsafe_offset=8]
                am = _kept(scr, n)[unsafe_offset=9]
                fresh = True
        while nfev < maxfev:  # small-loop(over the trials, bounded by maxfev)
            comptime if ASKS:
                if ask_boundary(scr, nfev):
                    var keep = _kept(scr, n)
                    keep[unsafe_offset=0] = int_word(nfev)
                    keep[unsafe_offset=1] = fk
                    keep[unsafe_offset=2] = f_start
                    keep[unsafe_offset=3] = stop
                    keep[unsafe_offset=4] = sigma
                    keep[unsafe_offset=5] = Q
                    keep[unsafe_offset=6] = C
                    keep[unsafe_offset=7] = int_word(k)
                    keep[unsafe_offset=8] = ap
                    keep[unsafe_offset=9] = am
            phi = _at_step[ASKS](plan, scr, x, d, ap, n, xt, ft)
            comptime if ASKS:
                if _waits(scr):
                    return
            nfev += 1
            if phi <= _nd_sub(bar, _nd_mul(_nd_mul(_GAMMA, _nd_mul(ap, ap)), fk)):
                found = True
                break
            var next = _shorter(ap, phi, fk)
            if nfev >= maxfev:
                break
            phi = _at_step[ASKS](plan, scr, x, d, -am, n, xt, ft)
            comptime if ASKS:
                if _waits(scr):
                    return
            nfev += 1
            if phi <= _nd_sub(bar, _nd_mul(_nd_mul(_GAMMA, _nd_mul(am, am)), fk)):
                found = True
                break
            am = _shorter(am, phi, fk)
            ap = next
        if not found:
            break
        var ss = Float32(0)
        var sy = Float32(0)
        for j in range(n):  # small-loop(over the variables)
            var s = _nd_sub(xt[unsafe_offset=j], x[unsafe_offset=j])
            ss = _nd_add(ss, _nd_mul(s, s))
            sy = _nd_add(sy, _nd_mul(s, _nd_sub(ft[unsafe_offset=j], f[unsafe_offset=j])))
        sigma = _nd_div(ss, sy)
        if opt_is_nan(sigma):
            sigma = Float32(1)  # a step that changed nothing
        _copy(x, xt, n)
        _copy(f, ft, n)
        fk = phi
        if search == RS_CRUZ:
            past[unsafe_offset=(k + 1) % memory] = phi
        else:
            var grown = _nd_add(_nd_mul(Float32(0.85), Q), Float32(1))
            C = _nd_div(_nd_add(_nd_mul(_nd_mul(Float32(0.85), Q), _nd_add(C, eta)), phi), grown)
            Q = grown
        k += 1
    info[unsafe_offset=RI_STATUS] = Float32(status)
    info[unsafe_offset=RI_NIT] = Float32(k)
    info[unsafe_offset=RI_NFEV] = Float32(nfev)
    info[unsafe_offset=RI_NJEV] = Float32(0)


# ---------------------------------------------------------------- fixed_point (scipy/optimize/_minpack_py.py)


@always_inline
def _fixed_point[ACCELERATED: Bool, ASKS: Bool = False](plan: PF, x: PF, f: PF, info: PF, n: Int, slots: Int, xtol_in: Float32,
                                    maxiter: Int, ws: PF):
    """scipy's `_fixed_point_helper` from x (in place): status 1 converged, 2 maxiter reached."""
    var p1 = ws.unsafe_offset(3 * slots)
    var p2 = p1.unsafe_offset(n)
    var xtol = opt_max(xtol_in, ROOT_XTOL_MIN)
    var status = 2
    var it = 0
    var nfev = 0
    comptime if ASKS:
        if ask_resumes(ws):
            it = word_int(_kept(ws, n)[unsafe_offset=0])
            nfev = word_int(_kept(ws, n)[unsafe_offset=1])
    while it < maxiter and status == 2:  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            if ask_boundary(ws, it):
                _kept(ws, n)[unsafe_offset=0] = int_word(it)
                _kept(ws, n)[unsafe_offset=1] = int_word(nfev)
        it += 1
        _outputs[ASKS](plan, ws, x, p1)
        nfev += 1
        comptime if ACCELERATED:
            _outputs[ASKS](plan, ws, p1, p2)
            nfev += 1
        comptime if ASKS:
            if _waits(ws):
                return
        var settled = True
        for j in range(n):  # small-loop(over the variables)
            var p = p1[unsafe_offset=j]
            comptime if ACCELERATED:
                var d = _nd_add(_nd_sub(p2[unsafe_offset=j], _nd_mul(Float32(2), p1[unsafe_offset=j])), x[unsafe_offset=j])
                var e = _nd_sub(p1[unsafe_offset=j], x[unsafe_offset=j])
                p = p2[unsafe_offset=j] if d == Float32(0) else _nd_sub(x[unsafe_offset=j], _nd_div(_nd_mul(e, e), d))
            var change = p if x[unsafe_offset=j] == Float32(0) else _nd_div(_nd_sub(p, x[unsafe_offset=j]), x[unsafe_offset=j])
            settled = settled and opt_abs(change) < xtol
            x[unsafe_offset=j] = p
        if settled:
            status = 1
    _copy(f, p1, n)
    info[unsafe_offset=RI_STATUS] = Float32(status)
    info[unsafe_offset=RI_NIT] = Float32(it)
    info[unsafe_offset=RI_NFEV] = Float32(nfev)
    info[unsafe_offset=RI_NJEV] = Float32(0)


@always_inline
def root_asked_unit[METHOD: Int, INNER: Int = 0, HELD: Int = HELD_NONE](t: Int, a: PF, q: PI, s: PF):
    """One run of start t whose program calls the library (the module note): from its last boundary to its end or to the
    evaluation its tape has no answer for, which its flag words then name. Its scratch is its own words of `s`. A start
    that ended is not run again: what it left behind its last boundary is its answer."""
    var flags = s.unsafe_offset(Int(q[unsafe_offset=RQ_ASK_FLAGS])).unsafe_offset(t * RA_LEN)
    var status = word_int(flags[unsafe_offset=RA_STATUS])
    if status == RA_DONE:
        return
    var tape = s.unsafe_offset(Int(q[unsafe_offset=RQ_ASK_OWN])).unsafe_offset(t * Int(q[unsafe_offset=RQ_ASK_STRIDE]))
    var ws = tape.unsafe_offset(Int(q[unsafe_offset=RQ_ASK_TAPE]))
    if status == RA_FRESH:
        _copy(tape, s.unsafe_offset(Int(q[unsafe_offset=RQ_ASK_HEAD])), Int(q[unsafe_offset=RQ_ASK_HEAD_WORDS]))
    ask_run_begins(ws)
    root_unit[METHOD, INNER, HELD, True](t, a, q, s, ws)
    var said = ask_pending(ws)
    flags[unsafe_offset=RA_KIND] = ws[unsafe_offset=AS_KIND]
    flags[unsafe_offset=RA_ROW] = ws[unsafe_offset=AS_ROW]
    if said == ASK_RUNNING:
        flags[unsafe_offset=RA_STATUS] = int_word(RA_DONE)
    else:
        flags[unsafe_offset=RA_STATUS] = int_word(RA_ASKED if said == ASK_PENDING else RA_DIVERGED)


@always_inline
def root_unit[METHOD: Int, INNER: Int = 0, HELD: Int = HELD_NONE, ASKS: Bool = False](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t of the call by METHOD (krylov: with INNER's solves), its answer at s[t root_row ..]. ASKS: a run of
    `root_asked_unit`, the start's tape where the plan stands."""
    var n = Int(q[unsafe_offset=RQ_N])
    var slots = Int(q[unsafe_offset=RQ_SLOTS])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=RQ_PLAN]))
    var x = s.unsafe_offset(t * root_row(METHOD, n))
    var f = x.unsafe_offset(n)
    var info = f.unsafe_offset(n)
    var limit = Int(q[unsafe_offset=RQ_LIMIT])
    var memory = Int(q[unsafe_offset=RQ_MEMORY])
    comptime if ASKS:
        plan = s.unsafe_offset(Int(q[unsafe_offset=RQ_ASK_OWN])).unsafe_offset(t * Int(q[unsafe_offset=RQ_ASK_STRIDE]))
        if not ask_resumes(ws):  # (a kept x is where the boundary left it)
            _copy(x, a.unsafe_offset(Int(q[unsafe_offset=RQ_X0])).unsafe_offset(t * n), n)
    else:
        _copy(x, a.unsafe_offset(Int(q[unsafe_offset=RQ_X0])).unsafe_offset(t * n), n)
    comptime if METHOD == ROOT_HYBR:
        _hybr[ASKS](plan, x, f, info, n, slots, a[unsafe_offset=RP_XTOL], a[unsafe_offset=RP_FACTOR], limit, a.unsafe_offset(Int(q[unsafe_offset=RQ_DIAG])), Int(q[unsafe_offset=RQ_DIAG]) != 0,
              ws)
    elif METHOD == ROOT_DFSANE:
        _dfsane[ASKS](plan, x, f, info, n, slots, a, limit, memory, Int(q[unsafe_offset=RQ_SEARCH]), ws)
    elif METHOD == ROOT_DEL2 or METHOD == ROOT_ITERATION:
        _fixed_point[METHOD == ROOT_DEL2, ASKS](plan, x, f, info, n, slots, a[unsafe_offset=RP_XTOL], limit, ws)
    else:
        comptime if ASKS:
            _nonlin[METHOD, INNER, HELD, ASKS](plan, x, f, info, n, slots, a, limit, memory, Int(q[unsafe_offset=RQ_SEARCH]), Int(q[unsafe_offset=RQ_ITER]),
                                         Int(q[unsafe_offset=RQ_OUTER]), Int(q[unsafe_offset=RQ_RANK]), Int(q[unsafe_offset=RQ_REDUCE]), Int(q[unsafe_offset=RQ_RETAIN]),
                                         Held(a, q), ws, Int(q[unsafe_offset=RQ_ASK_PUSHES]) != 0)
        else:
            _nonlin[METHOD, INNER, HELD, ASKS](plan, x, f, info, n, slots, a, limit, memory, Int(q[unsafe_offset=RQ_SEARCH]), Int(q[unsafe_offset=RQ_ITER]),
                                         Int(q[unsafe_offset=RQ_OUTER]), Int(q[unsafe_offset=RQ_RANK]), Int(q[unsafe_offset=RQ_REDUCE]), Int(q[unsafe_offset=RQ_RETAIN]),
                                         Held(a, q), ws)
    info[unsafe_offset=RI_METHOD] = Float32(METHOD)
    info[unsafe_offset=RI_INNER] = Float32(INNER)
