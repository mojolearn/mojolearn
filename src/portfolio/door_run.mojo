# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN decisions of the portfolio door (typed-core-L6 wave 2, 2026-12-04): the settings' value refusals, the batch
and stride rules, the plan words handed to the table "mojolearn.portfolio.v1", the shared-block fill and the info
rows' status words, as named functions of typed values. bindings/portfolio_door.mojo reads the Python arguments
(UNPACK), calls these at the same places in the same order, and sets the results on the result object (PACK).
Python-free (tools/python_free_dirs.sh). Every function is the door's former expression unchanged (no value
changes, the same refusal text and order). The shared admission helpers of bindings/optimize_door.mojo (`_batched`,
`_check_dim`, `_positive`, `_out_shape`) belong to the optimize family and are called by the door as before.
"""
from portfolio.words import (
    PM_MIN_VARIANCE, PI_STATUS, PI_ITER, PI_RETURN, PI_VARIANCE, PI_VOLATILITY, PI_SHARPE, PI_LEN, PS_SOLVED,
    PS_MAX_ITER, PS_PRIMAL_INFEASIBLE, PS_DUAL_INFEASIBLE, PS_NON_CONVEX, PS_DEGENERATE, PS_INVALID,
)

#: The bodies index with 32-bit plan words: a dimension or a batch beyond it is refused by name.
comptime PF_MAX_WORD = 2147483647
#: The most solver iterations a call may ask for.
comptime PF_MAX_ITER = 16777216


@always_inline
def _f32_at(addr: Int, i: Int) -> Float32:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)[unsafe_offset=i]


def pf_check_eps(x: Float64, what: String, where: String) raises -> Float64:
    if not (x >= Float64(0)):
        raise Error("ValueError: " + where + ": " + what + " must be nonnegative, got " + String(x))
    return x


def pf_check_iters(k: Int, where: String) raises -> Int:
    if k < 1 or k > PF_MAX_ITER:
        raise Error("ValueError: " + where + ": max_iter must be in [1, " + String(PF_MAX_ITER) + "], got "
                    + String(k))
    return k


def pf_check_tolerances(eps_abs: Float64, eps_rel: Float64, where: String) raises:
    if eps_abs == Float64(0) and eps_rel == Float64(0):
        raise Error("ValueError: " + where + ": eps_abs and eps_rel cannot both be zero")


@always_inline
def pf_needs_mu(method: Int) -> Bool:
    """Every quadratic program but the minimum variance one reads the expected returns."""
    return method != PM_MIN_VARIANCE


@always_inline
def pf_vec_stride(n: Int, batched: Bool) -> Int:
    """The stride of an n-word input: n for a batched one, 0 for one shared by the batch."""
    return n if batched else 0


@always_inline
def pf_cov_stride(n: Int, batched: Bool) -> Int:
    return n * n if batched else 0


@always_inline
def pf_f32(x: Float64) -> Float32:
    """The named conversion of a real setting to the family's float32 word."""
    return Float32(x)


def pf_fill(address: Int, n: Int, value: Float32):
    """One n-word block shared by the batch (a scalar or an absent argument), word by word."""
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    for j in range(n):  # over the assets (one shared word for each)
        p[unsafe_offset=j] = value


def pf_target_batch(shape: List[Int], batch_size: Int, where: String) raises -> Int:
    """An array target_return: one target per portfolio. Returns the batch it names (or checks the one named)."""
    if len(shape) != 1:
        raise Error("ValueError: " + where + ": target_return must be a number or a 1-dimensional array "
                    + "with one target per portfolio")
    if batch_size < 0:
        return shape[0]
    if batch_size != shape[0]:
        raise Error("ValueError: " + where + ": target_return has " + String(shape[0])
                    + " targets where another argument has a batch of " + String(batch_size))
    return batch_size


def pf_batch_count(batch_size: Int, where: String) raises -> Int:
    """The portfolios of the call: the batch, or one; an empty batch is refused."""
    var B = batch_size if batch_size >= 0 else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    return B


def pf_check_words(B: Int, n: Int, scov: Int, where: String) raises:
    if B * n * n > PF_MAX_WORD and scov != 0:
        raise Error("ValueError: " + where + ": the batch's covariances hold more than " + String(PF_MAX_WORD)
                    + " words; split the batch")


def pf_qp_ints(n: Int, B: Int, method: Int, has_mu: Bool, has_t: Bool, smu: Int, scov: Int, slo: Int, shi: Int,
               stgt: Int, max_iter: Int, lent: Int = 0) -> List[Int]:
    """The integer plan words of PF_OP_QP (portfolio/words.mojo reads them in this order)."""
    var ints = List[Int]()
    ints.append(n)
    ints.append(B)
    ints.append(method)
    ints.append(1 if has_mu else 0)
    ints.append(1 if has_t else 0)
    ints.append(smu)
    ints.append(scov)
    ints.append(slo)
    ints.append(shi)
    ints.append(stgt)
    ints.append(max_iter)
    ints.append(lent)
    return ints^


def pf_qp_floats(budget: Float64, aversion: Float64, rf: Float64, eps_abs: Float64, eps_rel: Float64) -> List[Float64]:
    var floats = List[Float64]()
    floats.append(budget)
    floats.append(aversion)
    floats.append(rf)
    floats.append(eps_abs)
    floats.append(eps_rel)
    return floats^


def pf_rp_ints(n: Int, B: Int, has_mu: Bool, scov: Int, smu: Int, sbud: Int, max_iter: Int, lent: Int = 0) -> List[Int]:
    """The integer plan words of PF_OP_RISK_PARITY."""
    var ints = List[Int]()
    ints.append(n)
    ints.append(B)
    ints.append(1 if has_mu else 0)
    ints.append(scov)
    ints.append(smu)
    ints.append(sbud)
    ints.append(max_iter)
    ints.append(lent)
    return ints^


def pf_rp_floats(tol: Float64, rf: Float64) -> List[Float64]:
    var floats = List[Float64]()
    floats.append(tol)
    floats.append(rf)
    return floats^


def pf_status_text(code: Int) -> String:
    """OSQP's status strings, and the family's two."""
    if code == PS_SOLVED:
        return "solved"
    if code == PS_MAX_ITER:
        return "maximum iterations reached"
    if code == PS_PRIMAL_INFEASIBLE:
        return "primal infeasible"
    if code == PS_DUAL_INFEASIBLE:
        return "dual infeasible"
    if code == PS_NON_CONVEX:
        return "problem non convex"
    if code == PS_DEGENERATE:
        return "no portfolio with a positive excess return"
    if code == PS_INVALID:
        return "invalid input"
    return "unsolved"


@always_inline
def pf_info_code(info: Int, t: Int) -> Int:
    """Portfolio t's status code (the info row holds it as a float32 word)."""
    return Int(_f32_at(info, t * PI_LEN + PI_STATUS))


@always_inline
def pf_info_iters(info: Int, t: Int) -> Int:
    return Int(_f32_at(info, t * PI_LEN + PI_ITER))


@always_inline
def pf_info_word(info: Int, t: Int, column: Int) -> Float32:
    """Portfolio t's info word `column` (PI_RETURN, PI_VARIANCE, PI_VOLATILITY, PI_SHARPE)."""
    return _f32_at(info, t * PI_LEN + column)


@always_inline
def pf_info_row(info: Int, t: Int, codes: Int, iters: Int, rets: Int, vrs: Int, vols: Int, shs: Int) -> Int:
    """Portfolio t's info row into the batch's columns: status code and iterations (int32), return, variance,
    volatility and Sharpe ratio (float32). Returns the status code, read once, for PACK's status word."""
    var code = pf_info_code(info, t)
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)[unsafe_offset=t] = Int32(code)
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=iters)[unsafe_offset=t] = Int32(pf_info_iters(info, t))
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=rets)[unsafe_offset=t] = pf_info_word(info, t, PI_RETURN)
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=vrs)[unsafe_offset=t] = pf_info_word(info, t, PI_VARIANCE)
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=vols)[unsafe_offset=t] = pf_info_word(info, t, PI_VOLATILITY)
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=shs)[unsafe_offset=t] = pf_info_word(info, t, PI_SHARPE)
    return code
