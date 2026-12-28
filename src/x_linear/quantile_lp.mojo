# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QuantileRegressor BY ITS LINEAR PROGRAM (lane w747a, 2026-12-23; AGENTS.md part 2 "A name runs what it names":
scikit-learn's solver words 'highs', 'highs-ds', 'highs-ipm', 'interior-point' and 'revised simplex' name methods
of scipy.optimize.linprog, and until this lane 'highs' ran ADMM under that name). Each word now runs the linear
program scikit-learn builds, by the method the word names, on the optimize family's own bodies, CALLED, not copied:

    'highs', 'highs-ds'              the dual simplex method      optimize/dual_simplex_body.mojo
    'highs-ipm', 'interior-point'    the interior-point method    optimize/ipm_body.mojo (with its crossover)
    'revised simplex'                the primal simplex method    optimize/primal_simplex_body.mojo
    'admm'                           the ADMM fit, unchanged      x_linear/quantile.mojo (its own name now)

THE PROGRAM (scikit-learn 1.9.1 sklearn/linear_model/_quantile.py:201-261, its variables in its order). With p
parameters (the intercept first when there is one, then the d coefficients) and n rows:
    x = (s, t, u, v) >= 0,   s, t of p entries (the parameters are s - t),   u, v of n entries (the residual u - v)
    minimize  alpha sum(w) (1's + 1't, the intercept's two entries free of charge) + q w'u + (1 - q) w'v
    subject to  [1 X] s - [1 X] t + u - v = y        (n equality rows, N = 2 p + 2 n columns)
sum(w) is n without sample weights. A row of weight 0 stays in the program with zero cost on its u and v, which
frees its residual: the program scikit-learn solves after it removes such rows has the same optimal parameters.

NUMBERS. The program is float64 words (core/d64_words.mojo; X, y, the weights, q and alpha are the fit's float32
words widened exactly), every fold ascending; the answer is narrowed to the family's float32 result words
(coef d | intercept | n_iter | converged, the ADMM fit's layout, then the solver that ran). The cells here
(`qlp_row`, `qlp_cost`, `qlp_unpack`) are the one body of each step: the host column (x_linear/quantile_lp_host.mojo) and the kernels
(x_linear/quantile_lp_device.mojo) both call them, so the two columns compute the same words.

WHERE IT RUNS. The n rows are built one unit a row (a device thread; a host worker's share). The solve is the
optimize family's, by its cost rule (`qlp_spread`; optimize/words.mojo `opt_lp_spread`, from the program's sizes
alone): a small program whole in one device thread, a large one stage by stage with a device thread a cell
(optimize/lp_drive.mojo; lane w996, docs/plans/OPEN_WORK_0.9.2.md E3), the same words either way. Nothing is computed on the host for a GPU fit: the host uploads X and y, reads the
driver's stop words and downloads the d + 4 result words.

SIZE. The program is dense: n N words for the rows and the method's workspace of about 2 n N + 2 n^2 more. A fit
whose words pass the optimize family's launch workspace (optimize/words.mojo OPT_WS_WORDS) is refused in words by
the member, which names solver='admm' (`qlp_fits`); the bound is the memory, never a row count of its own.

No module state. The cells take typed values and allocate nothing; `qlp_plan` and `qlp_tolerances` build the two
small word lists of one fit.
"""
from checks.numerics import ftz
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_INF, dadd, dsub, dmul, dneg, dfrom_int, dto_int, dfrom_f32
from core.d64_words import dto_f32
from optimize.simplex_body import PW
from optimize.primal_simplex_body import opt_simplex_scratch, opt_simplex_iscratch
from optimize.dual_simplex_body import opt_dual_simplex_scratch, opt_dual_simplex_iscratch
from optimize.ipm_body import opt_ipm_scratch, opt_ipm_iscratch
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_LEN, LI_LEN, LI_STATUS, LI_ITER
from optimize.words import OPT_WS_WORDS, LI_SOLVER
from optimize.words import OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM, OPT_OP_SIMPLEX, opt_lp_spread  # lane w996: the cost rule
from x_decomp.ops import FP, ld, st

#: the solver words' codes (core/schema/xlinear.json QuantileRegressor `solver`, parameter word 6): 0 is 'admm'
comptime QLP_ADMM = 0
comptime QLP_HIGHS = 1
comptime QLP_DUAL = 2
comptime QLP_IPM = 3
comptime QLP_PRIMAL = 4

#: the request's int words (after [max_iter, fit_intercept, sample_weight], the ADMM fit's three) and float words
comptime QLP_IP_SOLVER = 3
comptime QLP_IP_WORDS = 4
comptime QLP_FP_QUANTILE = 0
comptime QLP_FP_ALPHA = 1
comptime QLP_FP_PRIMAL = 2
comptime QLP_FP_DUAL = 3
comptime QLP_FP_GAP = 4
comptime QLP_FP_WORDS = 5

#: the result words after the d coefficients: intercept, n_iter, converged, the solver that ran (`qlp_unpack`)
comptime QLP_OUT_EXTRA = 4

#: the float64 words one fit may hold: the optimize family's own launch workspace limit (module note SIZE)
comptime QLP_MAX_WORDS = OPT_WS_WORDS


@always_inline
def qlp_params(d: Int, fi: Bool) -> Int:
    """p: the parameters (the intercept, when fitted, then the coefficients)."""
    return d + 1 if fi else d


@always_inline
def qlp_columns(n: Int, p: Int) -> Int:
    """N: the program's columns (s, t, u, v)."""
    return 2 * p + 2 * n


@always_inline
def qlp_method(solver: Int) -> Int:
    """The method a solver word runs: 'highs' is HiGHS's own choice, which for a linear program is its dual simplex
    method (the rule of the word alone, as optimize.linprog's 'highs': never of the size, the device or a timing)."""
    if solver == QLP_HIGHS:
        return QLP_DUAL
    return solver


def qlp_operation(method: Int) -> Int:
    """The optimize family's operation of a method (optimize/words.mojo OPT_OP_*)."""
    if method == QLP_IPM:
        return OPT_OP_IPM
    if method == QLP_PRIMAL:
        return OPT_OP_SIMPLEX
    return OPT_OP_DUAL_SIMPLEX


def qlp_spread(method: Int, n: Int, nv: Int) -> Bool:
    """Whether the fit's one program (n equality rows, nv columns) is above the optimize family's cost rule
    (optimize/words.mojo `opt_lp_spread`: from the program's sizes alone), so that its stages run on every device
    thread, or across the host's workers, where below it the whole solve is one thread's (lane w996;
    docs/plans/OPEN_WORK_0.9.2.md E3). The words are the same either way."""
    return opt_lp_spread(qlp_operation(method), nv, 0, n, 1)


@always_inline
def qlp_scratch(method: Int, n: Int, nv: Int) -> Int:
    """The method's UInt64 workspace words for the program (n equality rows, nv columns)."""
    if method == QLP_IPM:
        return opt_ipm_scratch(nv, 0, n)
    if method == QLP_PRIMAL:
        return opt_simplex_scratch(nv, 0, n)
    return opt_dual_simplex_scratch(nv, 0, n)


@always_inline
def qlp_iscratch(method: Int, n: Int, nv: Int) -> Int:
    """The method's Int32 workspace words."""
    if method == QLP_IPM:
        return opt_ipm_iscratch(nv, 0, n)
    if method == QLP_PRIMAL:
        return opt_simplex_iscratch(nv, 0, n)
    return opt_dual_simplex_iscratch(nv, 0, n)


@always_inline
def qlp_dual_words(n: Int, nv: Int) -> Int:
    """The bodies' dual block: the rows' marginals and residuals (2 n), then the bounds' blocks (4 nv)."""
    return 2 * n + 4 * nv


def qlp_words(solver: Int, n: Int, d: Int, fi: Bool) -> Int:
    """Every float64 word one fit holds (the rows, the cost and bounds, the answer and the method's workspace): what
    the member compares with OPT_WS_WORDS before the fit (module note SIZE). Once per fit."""
    var nv = qlp_columns(n, qlp_params(d, fi))
    return n * nv + n + 4 * nv + qlp_dual_words(n, nv) + LI_LEN + qlp_scratch(qlp_method(solver), n, nv)


def qlp_fits(solver: Int, n: Int, d: Int, fi: Bool) -> Bool:
    """Whether the program's words are within the optimize family's launch workspace."""
    return qlp_words(solver, n, d, fi) <= QLP_MAX_WORDS


@always_inline
def qlp_row(x: FP, y: FP, n: Int, d: Int, fi: Bool, i: Int, aeq: PW, beq: PW):
    """Row i of the program: ([1] x_i | -[1] -x_i | e_i | -e_i) and its right-hand side y_i (module note)."""
    var p = qlp_params(d, fi)
    var nv = qlp_columns(n, p)
    var row = aeq.unsafe_offset(i * nv)
    for k in range(nv):  # native data loop (over row i's columns)
        row[unsafe_offset=k] = D64_ZERO
    var at = 0
    if fi:
        row[unsafe_offset=0] = D64_ONE
        row[unsafe_offset=p] = dneg(D64_ONE)
        at = 1
    for j in range(d):  # native data loop (over the features of row i)
        var v = dfrom_f32(ld(x, i * d + j))
        row[unsafe_offset=at + j] = v
        row[unsafe_offset=p + at + j] = dneg(v)
    row[unsafe_offset=2 * p + i] = D64_ONE
    row[unsafe_offset=2 * p + n + i] = dneg(D64_ONE)
    beq[unsafe_offset=i] = dfrom_f32(ld(y, i))


@always_inline
def qlp_cost(y: FP, n: Int, p: Int, fi: Bool, sw: Bool, q32: Float32, alpha32: Float32, c: PW, lb: PW, ub: PW):
    """The cost and the bounds (module note): alpha sum(w) on s and t (0 on the intercept's two entries), q w on u,
    (1 - q) w on v; every column in [0, inf). The weights (y's second n words) are summed ascending."""
    var q = dfrom_f32(q32)
    var total = dfrom_int(n)
    if sw:
        total = D64_ZERO
        for i in range(n):  # native data loop (over the rows' weights, ascending)
            total = dadd(total, dfrom_f32(ld(y, n + i)))
    var pen = dmul(dfrom_f32(alpha32), total)
    var nv = qlp_columns(n, p)
    for k in range(2 * p):  # native data loop (over s and t)
        c[unsafe_offset=k] = pen
    if fi:
        c[unsafe_offset=0] = D64_ZERO
        c[unsafe_offset=p] = D64_ZERO
    var rest = dsub(D64_ONE, q)
    for i in range(n):  # native data loop (over the rows)
        var w = D64_ONE
        if sw:
            w = dfrom_f32(ld(y, n + i))
        c[unsafe_offset=2 * p + i] = dmul(w, q)
        c[unsafe_offset=2 * p + n + i] = dmul(w, rest)
    for k in range(nv):  # native data loop (over the columns)
        lb[unsafe_offset=k] = D64_ZERO
        ub[unsafe_offset=k] = D64_INF


@always_inline
def qlp_unpack(xo: PW, info: PW, d: Int, p: Int, fi: Bool, res: FP):
    """The answer into the family's result words: coef d | intercept | n_iter | converged (1 when the method ended
    at an optimum) | the solver that ran (lane w747b: the info row's LI_SOLVER, which the method's own body writes and
    linprog's message reads), the parameters s - t narrowed to float32."""
    var at = 0
    if fi:
        at = 1
    for j in range(d):  # native data loop (over the coefficients)
        st(res, j, ftz(dto_f32(dsub(xo[unsafe_offset=at + j], xo[unsafe_offset=p + at + j]))))
    var b = Float32(0)
    if fi:
        b = ftz(dto_f32(dsub(xo[unsafe_offset=0], xo[unsafe_offset=p])))
    st(res, d, b)
    st(res, d + 1, Float32(dto_int(info[unsafe_offset=LI_ITER])))
    var done = Float32(0)
    if dto_int(info[unsafe_offset=LI_STATUS]) == 0:
        done = Float32(1)
    st(res, d + 2, done)
    st(res, d + 3, Float32(dto_int(info[unsafe_offset=LI_SOLVER])))


def qlp_plan(nv: Int, n: Int, max_iter: Int) -> List[Int32]:
    """The bodies' plan words (optimize/words.mojo SW_*): nv columns, no inequality row, n equality rows, one
    problem, the iteration limit, every input stride 0 (one problem's arrays)."""
    var words = List[Int32](length=SW_LEN, fill=Int32(0))
    words[SW_N] = Int32(nv)
    words[SW_MUB] = Int32(0)
    words[SW_MEQ] = Int32(n)
    words[SW_BATCH] = Int32(1)
    words[SW_MAX_ITER] = Int32(max_iter)
    return words^


def qlp_tolerances(method: Int, primal: Float32, dual: Float32, gap: Float32) -> List[UInt64]:
    """The method's tolerance words: the simplex methods' (SF_TOL the dual one, SF_PRIMAL, SF_RULE Bland's), or the interior-point
    method's (IF_PRIMAL, IF_DUAL, IF_GAP, IF_CROSSOVER on: the answer is a vertex, as scikit-learn's is with HiGHS)."""
    var words = List[UInt64]()
    if method == QLP_IPM:
        words.append(dfrom_f32(primal))
        words.append(dfrom_f32(dual))
        words.append(dfrom_f32(gap))
        words.append(D64_ONE)
    else:
        words.append(dfrom_f32(dual))
        words.append(dfrom_f32(primal))
        words.append(UInt64(0))
    return words^
