# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE L-BFGS SOLVERS' SETTINGS, RETURN CODES AND DECISIONS, once: the linear family's solver (glm/impl/qn, one problem,
its vectors on the device), its CPU column (glm/host/qn_oracle.mojo), and ARIMA's batched solver (arima/impl/lbfgs_device.mojo
and fast_lbfgs_async.mojo, one thread a series; the CPU column arima/host/arima_oracle.mojo). Each held a copy of every
statement below. Reference: `cuml/cpp/src/glm/qn/qn_util.cuh`, `qn_linesearch.cuh`, `qn_solvers.cuh` (cuML `00094f7`).

What differs between the solvers stays with them: how a dot product is folded, where the vectors lie, and the walk over
a history (a List of one problem, a slice of a batch's buffer). A decision here takes the values it compares, so a device
kernel and a host loop inline the same statements. A leaf: no device import, no state.

THE ONE MULTIPLY-ADD, `step * dg_test + fx_init`, is one rounding (`identical_mul_add`); the products of the tests are
`identical_mul`, one rounding that no compiler contracts into its neighbour."""
from std.math import isinf, isnan

from checks.numerics import ftz, identical_mul, identical_mul_add

# `LINE_SEARCH_ALGORITHM`, `qn_util.cuh:30-35`
comptime LBFGS_LS_BT_ARMIJO = 1
comptime LBFGS_LS_BT = 2
comptime LBFGS_LS_BT_WOLFE = 2
comptime LBFGS_LS_BT_STRONG_WOLFE = 3

# `LINE_SEARCH_RETCODE`, `:37-44`
comptime LS_SUCCESS = 0
comptime LS_INVALID_STEP_MIN = 1
comptime LS_INVALID_STEP_MAX = 2
comptime LS_MAX_ITERS_REACHED = 3
comptime LS_INVALID_DIR = 4
comptime LS_INVALID_STEP = 5

# `OPT_RETCODE`, `:46-52`
comptime OPT_SUCCESS = 0
comptime OPT_NUMERIC_ERROR = 1
comptime OPT_LS_FAILED = 2
comptime OPT_MAX_ITERS_REACHED = 3
comptime OPT_INVALID_ARGS = 4

#: `std::numeric_limits<float>::epsilon()`
comptime FLOAT_EPSILON = Float32(1.1920928955078125e-7)


@fieldwise_init
struct LBFGSParam(ImplicitlyCopyable, Copyable, Movable):
    """`LBFGSParam<T>` (`qn_util.cuh:54-122`) with T = float."""

    var m: Int
    var epsilon: Float32
    var past: Int
    var delta: Float32
    var max_iterations: Int
    var linesearch: Int
    var max_linesearch: Int
    var min_step: Float32
    var max_step: Float32
    var ftol: Float32
    var wolfe: Float32
    var ls_dec: Float32
    var ls_inc: Float32

    @staticmethod
    def defaults() -> Self:
        """The default constructor, `qn_util.cuh:71-86`. NOTE `linesearch =
        LBFGS_LS_BT_ARMIJO`: cuML's shipped line search is backtracking
        Armijo; the Wolfe arms of `ls_success` exist and are not reached
        from the Python door, which never sets this field."""
        return Self(
            6, Float32(1e-5), 0, Float32(0.0), 0, LBFGS_LS_BT_ARMIJO, 20,
            Float32(1e-20), Float32(1e20), Float32(1e-4), Float32(0.9),
            Float32(0.5), Float32(2.1),
        )

    @staticmethod
    def from_params(
        grad_tol: Float64, change_tol: Float64, max_iter: Int, linesearch_max_iter: Int, lbfgs_memory: Int,
    ) -> Self:
        """`explicit LBFGSParam(const qn_params&)`, `qn_util.cuh:88-98`:
        `m = lbfgs_memory`, `epsilon = grad_tol`, `past = change_tol > 0 ?
        10 : 0`, `delta = change_tol`, `max_iterations = max_iter`,
        `max_linesearch = linesearch_max_iter`, `ftol = change_tol > 0 ?
        change_tol * 0.1 : 1e-4`. The products are double then narrowed,
        as `T(pams.change_tol * 0.1)` is."""
        var p = Self.defaults()
        p.m = lbfgs_memory
        p.epsilon = Float32(grad_tol)
        p.past = 10 if change_tol > 0.0 else 0
        p.delta = Float32(change_tol)
        p.max_iterations = max_iter
        p.max_linesearch = linesearch_max_iter
        p.ftol = Float32(change_tol * 0.1) if change_tol > 0.0 else Float32(1e-4)
        return p^

    def check_param(self) -> Int:
        """`check_param`, `qn_util.cuh:100-121`: 0 if valid, else the 1-based
        index of the first failing test."""
        var ret = 1
        if self.m <= 0:
            return ret
        ret += 1
        if self.epsilon <= Float32(0.0):
            return ret
        ret += 1
        if self.past < 0:
            return ret
        ret += 1
        if self.delta < Float32(0.0):
            return ret
        ret += 1
        if self.max_iterations < 0:
            return ret
        ret += 1
        if self.linesearch < LBFGS_LS_BT_ARMIJO or self.linesearch > LBFGS_LS_BT_STRONG_WOLFE:
            return ret
        ret += 1
        if self.max_linesearch <= 0:
            return ret
        ret += 1
        if self.min_step < Float32(0.0):
            return ret
        ret += 1
        if self.max_step < self.min_step:
            return ret
        ret += 1
        if self.ftol <= Float32(0.0) or self.ftol >= Float32(0.5):
            return ret
        ret += 1
        if self.wolfe <= self.ftol or self.wolfe >= Float32(1.0):
            return ret
        ret += 1
        return 0


@always_inline
def lbfgs_armijo_ok(fx: Float32, fx_init: Float32, step: Float32, dg_test: Float32) -> Bool:
    """The Armijo test, `qn_linesearch.cuh:62`: the step is accepted when `fx > fx_init + step * dg_test` is false (so a
    NaN is accepted here and stopped by `lbfgs_stop`)."""
    return not (fx > identical_mul_add(step, dg_test, fx_init))


@always_inline
def lbfgs_gradient_small(fx: Float32, gnorm: Float32, epsilon: Float32) -> Bool:
    """`check_convergence`'s first test, `qn_util.cuh:147-169`: the gradient's norm against the objective."""
    return gnorm <= identical_mul(epsilon, max(fx, epsilon))


@always_inline
def lbfgs_change_small(before: Float32, fx: Float32, epsilon: Float32, delta: Float32) -> Bool:
    """`check_convergence`'s second test: the objective `past` iterations ago against today's. The caller holds the
    history, tests `k >= past` before it reads the word, and writes `fx` over it when this is false."""
    return abs(before - fx) <= identical_mul(delta, max(fx, epsilon))


def lbfgs_converged(
    param: LBFGSParam, k: Int, fx: Float32, gnorm: Float32, mut fx_hist: List[Float32], hist_base: Int = 0,
) -> Bool:
    """`check_convergence` over a history on the host (the problem's `past` words from `hist_base` of `fx_hist`): once an
    iteration of a problem."""
    if lbfgs_gradient_small(fx, gnorm, param.epsilon):
        return True
    if param.past > 0:
        var at = hist_base + k % param.past
        if k >= param.past and lbfgs_change_small(fx_hist[at], fx, param.epsilon, param.delta):
            return True
        fx_hist[at] = fx
    return False


@always_inline
def lbfgs_value_ok(fx: Float32) -> Bool:
    """The objective is a number: only then is convergence asked (`qn_solvers.cuh:84-91`)."""
    return (not isnan(fx)) and (not isinf(fx))


@always_inline
def lbfgs_stop(
    is_ls_valid: Bool, lsret: Int, fx: Float32, fxp: Float32, ftol: Float32, converged: Bool, mut outcode: Int,
    mut restore: Bool,
) -> Bool:
    """`update_and_check`'s verdict, `qn_solvers.cuh:73-133`: whether the solver stops, with its return code; `restore`:
    the iterate goes back to the one before the line search. `is_ls_valid`: `lbfgs_value_ok(fx)`; `converged`: that and
    the convergence test."""
    var is_ls_non_critical = lsret == LS_INVALID_STEP_MIN or lsret == LS_MAX_ITERS_REACHED
    var is_ls_in_doubt = is_ls_valid and fx <= fxp + ftol and is_ls_non_critical
    var is_ls_success = lsret == LS_SUCCESS or is_ls_in_doubt
    var stop = False
    if (not is_ls_success) and (not converged):
        outcode = OPT_LS_FAILED
        stop = True
    elif not is_ls_valid:
        outcode = OPT_NUMERIC_ERROR
        stop = True
    elif converged:
        outcode = OPT_SUCCESS
        stop = True
    elif is_ls_in_doubt and fx + ftol >= fxp:
        outcode = OPT_LS_FAILED
        stop = True
    restore = (not is_ls_success) or (not is_ls_valid)
    return stop


# ---- OWL-QN's two operators. WHICH ORTHANT the iterate is in and therefore how many entries of the solution are exactly
# zero (the sparsity pattern an l1 fit is asked for) is decided here: every operand is flushed before it is compared.


@always_inline
def project_orth(x: Float32, y: Float32) -> Float32:
    """`project_orth(x, y)`, `qn_util.cuh:131-134`: `x * y <= 0 ? 0 : x`.

    Note `<=`, so a product of exactly zero projects to zero, and note that
    a NaN product fails the test and returns `x` unchanged, which is theirs.
    """
    return Float32(0.0) if ftz(x * y) <= Float32(0.0) else x


@always_inline
def get_pseudo_grad(x: Float32, dlossx: Float32, c: Float32) -> Float32:
    """`get_pseudo_grad(x, dlossx, C)`, `qn_util.cuh:236-245`.

        if (x != 0) return dlossx + sgn(x) * C;
        dplus = dlossx + C; dmins = dlossx - C;
        if (dmins > 0) return dmins;
        if (dplus < 0) return dplus;
        return 0;

    `raft::sgn` returns an **int** (`raft/core/math.hpp:706-710`,
    `(T(0) < val) - (val < T(0))`), so `sgn(x) * C` is an exact +C or -C and
    the add is one rounding. It is written that way here rather than as a
    copysign because `sgn` of a NaN is 0 on their side, which makes the
    first branch `dlossx + 0`, and a copysign would not.
    """
    if x != Float32(0.0):
        var sgn = (
            Float32(1.0) if Float32(0.0) < x
            else (Float32(-1.0) if x < Float32(0.0) else Float32(0.0))
        )
        return ftz(dlossx + ftz(sgn * c))
    var dplus = ftz(dlossx + c)
    var dmins = ftz(dlossx - c)
    if dmins > Float32(0.0):
        return dmins
    if dplus < Float32(0.0):
        return dplus
    return Float32(0.0)
