# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE AFT NEWTON STEPS as bodies over one state buffer of binary64 words (lane cov-nf-b, GPU-gap round, 2026-12-01).

The pinned schedule of survx/aft.mojo's module docstring (NEWTON 1-5), cut into four bodies that run unchanged on the
host column (`aft_newton_host` below) and in one-thread kernels on the device column (survx/survx_device.mojo
`aft_newton_device`), so neither column has a host step inside an iteration:

  aft_step_body       the log-likelihood, gradient and Hessian of the column sums at b (survival/cox.mojo
                      `cox_step_from_sums`) and the L2 penalty on the standardized slopes (`aft_penalize`)
  aft_direction_body  NEWTON 1-2: delta solves (-H + mu I) delta = grad by Cholesky with the pinned damping, then
                      the convergence test (cholesky/chol_cell.mojo, the factor and solves of every small system)
  aft_candidate_body  NEWTON 4: cb = b + t delta
  aft_accept_body     NEWTON 4-5: accept the first t whose log-likelihood is finite and at least the current one
                      (a tie is accepted), else halve t; 31 tries; then the relative-change test

The rows and their fixed-order sums at b or cb are the column's own (`aft_row_body`, survival/scan.mojo's tree). The
drivers differ only in where the words live: the host column calls the bodies on host memory; the device column
launches them and reads ONE word per evaluation, the state's flag (`NS_FLAG`, `NS_ACC`), to stop its driver loop
(the segment-count read of the survival family's device column is the same kind of read). Host words are the ones the
float64 driver wrote before this round (the same operations in the same order).

THE STATE (UInt64 words; scalars first, then the vectors of P parameters and P x P matrices, then the W step sums):
flags and counters are integers, every other word is a binary64 word.
No module state, no GPU import.
"""
from core.d64_words import (
    D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dsqrt, dlt, dgt, dge, deq, dneg, dabs, dmax,
)
from survival.w64 import WP64
from survival.cox import tri_index
from cholesky.chol_cell import chol_factor_d64, chol_forward_d64, chol_backward_d64

comptime NS_LL = 0  # the current log-likelihood (penalized)
comptime NS_CLL = 1  # the candidate's
comptime NS_T = 2  # the line search's t
comptime NS_FLAG = 3  # 0 running, AFT_CONVERGED, AFT_STOPPED, AFT_NOT_FINITE, AFT_NOT_DEFINITE
comptime NS_ACC = 4  # 1 when the current line search accepted
comptime NS_TRY = 5  # the line search's tries so far
comptime NS_PEN = 6  # the penalty c (penalizer x weight total)
comptime NS_PREC = 7
comptime NS_RPREC = 8
comptime NS_Q = 9  # the ancillary parameter's penalized values (an integer): its slopes, or without any its intercept
comptime NS_LOC = 10  # where they begin among the parameters (an integer)
comptime NS_VEC = 16

comptime AFT_RUNNING = 0
#: NS_TRY on the last (converged-size) Newton step: above every halving count
comptime _LAST_STEP = UInt64(1) << 32
comptime AFT_CONVERGED = 1
comptime AFT_STOPPED = 2
comptime AFT_NOT_FINITE = 3
comptime AFT_NOT_DEFINITE = 4

comptime _LS_TRIES = 31
comptime _DAMP_TRIES = 20
comptime _DAMP0 = UInt64(0x3E45798EE2308C3A)  # 1.0e-8
comptime _TEN = UInt64(0x4024000000000000)  # 10.0
comptime _BIG = UInt64(0x7FE1CCF385EBC8A0)  # 1.0e308


@always_inline
def ns_b(big_p: Int) -> Int:
    return NS_VEC


@always_inline
def ns_delta(big_p: Int) -> Int:
    return NS_VEC + big_p


@always_inline
def ns_cb(big_p: Int) -> Int:
    return NS_VEC + 2 * big_p


@always_inline
def ns_grad(big_p: Int) -> Int:
    return NS_VEC + 3 * big_p


@always_inline
def ns_cgrad(big_p: Int) -> Int:
    return NS_VEC + 4 * big_p


@always_inline
def ns_y(big_p: Int) -> Int:
    return NS_VEC + 5 * big_p


@always_inline
def ns_hess(big_p: Int) -> Int:
    return NS_VEC + 6 * big_p


@always_inline
def ns_chess(big_p: Int) -> Int:
    return ns_hess(big_p) + big_p * big_p


@always_inline
def ns_neg(big_p: Int) -> Int:
    return ns_hess(big_p) + 2 * big_p * big_p


@always_inline
def ns_l(big_p: Int) -> Int:
    return ns_hess(big_p) + 3 * big_p * big_p


@always_inline
def ns_sums(big_p: Int) -> Int:
    return ns_hess(big_p) + 4 * big_p * big_p


@always_inline
def ns_len(big_p: Int, width: Int) -> Int:
    return ns_sums(big_p) + width


@always_inline
def aft_step_body(ns: WP64, at_b: Int, ll: Int, grad: Int, hess: Int, p: Int, big_p: Int):
    """The step of the column sums at the parameters ns[at_b ..] into ns[ll], ns[grad ..], ns[hess ..]: the packed
    triangle unpacked, then the penalty on the standardized slopes."""
    var s = ns_sums(big_p)
    ns[unsafe_offset=ll] = ns[unsafe_offset=s]
    for k in range(big_p):  # small-loop(P: parameters)
        ns[unsafe_offset=grad + k] = ns[unsafe_offset=s + 1 + k]
    for k in range(big_p):  # small-loop(P x P: the Hessian from its packed triangle)
        for l in range(k, big_p):
            var v = ns[unsafe_offset=s + 1 + big_p + tri_index(big_p, k, l)]
            ns[unsafe_offset=hess + k * big_p + l] = v
            ns[unsafe_offset=hess + l * big_p + k] = v
    var c = ns[unsafe_offset=NS_PEN]
    if not deq(c, D64_ZERO):
        for j in range(p):  # small-loop(p: the standardized slopes; the location's intercept is not penalized)
            var bj = ns[unsafe_offset=at_b + j]
            ns[unsafe_offset=ll] = dsub(ns[unsafe_offset=ll], dmul(dmul(D64_HALF, c), dmul(bj, bj)))
            ns[unsafe_offset=grad + j] = dsub(ns[unsafe_offset=grad + j], dmul(c, bj))
            ns[unsafe_offset=hess + j * big_p + j] = dsub(ns[unsafe_offset=hess + j * big_p + j], c)
        for a in range(Int(ns[unsafe_offset=NS_Q])):  # small-loop(the ancillary parameter's penalized values)
            var j = Int(ns[unsafe_offset=NS_LOC]) + a
            var bj = ns[unsafe_offset=at_b + j]
            ns[unsafe_offset=ll] = dsub(ns[unsafe_offset=ll], dmul(dmul(D64_HALF, c), dmul(bj, bj)))
            ns[unsafe_offset=grad + j] = dsub(ns[unsafe_offset=grad + j], dmul(c, bj))
            ns[unsafe_offset=hess + j * big_p + j] = dsub(ns[unsafe_offset=hess + j * big_p + j], c)


@always_inline
def aft_start_body(ns: WP64, p: Int, big_p: Int):
    """The step at the start, and its finiteness (a log-likelihood that is not finite stops the fit)."""
    aft_step_body(ns, ns_b(big_p), NS_LL, ns_grad(big_p), ns_hess(big_p), p, big_p)
    ns[unsafe_offset=NS_FLAG] = UInt64(AFT_RUNNING)
    if not dlt(dabs(ns[unsafe_offset=NS_LL]), _BIG):
        ns[unsafe_offset=NS_FLAG] = UInt64(AFT_NOT_FINITE)


@always_inline
def _factor(ns: WP64, big_p: Int) -> Bool:
    """The lower factor of ns[neg] into ns[l] (cholesky/chol_cell.mojo `chol_factor_d64`); False when it is not positive
    definite."""
    return chol_factor_d64(ns, ns_neg(big_p), ns_l(big_p), big_p) == 0


@always_inline
def _chol_solve(ns: WP64, big_p: Int):
    """delta solves L L^T delta = grad, y between the two substitutions."""
    chol_forward_d64(ns, ns_l(big_p), big_p, ns, ns_grad(big_p), 1, ns_y(big_p), 1)
    chol_backward_d64(ns, ns_l(big_p), big_p, ns, ns_y(big_p), 1, ns_delta(big_p), 1)


@always_inline
def aft_direction_body(ns: WP64, big_p: Int):
    """NEWTON 1-2 (survx/aft.mojo): the damped Cholesky direction, then the convergence test; resets the line
    search. Sets NS_FLAG to AFT_NOT_DEFINITE when no factor is found, AFT_CONVERGED when the step is small."""
    var neg = ns_neg(big_p)
    var hess = ns_hess(big_p)
    for q in range(big_p * big_p):  # small-loop(P x P)
        ns[unsafe_offset=neg + q] = dneg(ns[unsafe_offset=hess + q])
    var ok = _factor(ns, big_p)
    if not ok:
        var m = D64_ZERO
        for j in range(big_p):  # small-loop(P: the diagonal)
            m = dmax(m, dabs(ns[unsafe_offset=neg + j * big_p + j]))
        if not dgt(m, D64_ZERO):
            m = D64_ONE
        var mu = dmul(m, _DAMP0)
        for _ in range(_DAMP_TRIES):  # small-loop(the twenty pinned damping tries)
            for j in range(big_p):  # small-loop(P: the diagonal, damped)
                ns[unsafe_offset=neg + j * big_p + j] = dadd(dneg(ns[unsafe_offset=hess + j * big_p + j]), mu)
            if _factor(ns, big_p):
                ok = True
                break
            mu = dmul(mu, _TEN)
    if not ok:
        ns[unsafe_offset=NS_FLAG] = UInt64(AFT_NOT_DEFINITE)
        return
    _chol_solve(ns, big_p)
    var d = ns_delta(big_p)
    var g = ns_grad(big_p)
    var norm2 = D64_ZERO
    var decrement = D64_ZERO
    for k in range(big_p):  # small-loop(P: parameters)
        norm2 = dadd(norm2, dmul(ns[unsafe_offset=d + k], ns[unsafe_offset=d + k]))
        decrement = dadd(decrement, dmul(ns[unsafe_offset=g + k], ns[unsafe_offset=d + k]))
    decrement = dmul(D64_HALF, decrement)
    var precision = ns[unsafe_offset=NS_PREC]
    ns[unsafe_offset=NS_T] = D64_ONE
    ns[unsafe_offset=NS_ACC] = UInt64(0)
    ns[unsafe_offset=NS_TRY] = UInt64(0)
    if dlt(dsqrt(norm2), precision) or dlt(decrement, precision):
        # the step is small: take it as the LAST step (lifelines adds delta before its convergence test), then stop.
        # Returning the parameters before it left them sqrt(2 precision / |H|) from the optimum (survx_check: the
        # exponential intercept 1.2039693 for log(10/3) = 1.2039728 at precision 1e-9). The accept body stops at
        # this step, accepted or not, so the variance is still the Hessian at the returned parameters.
        ns[unsafe_offset=NS_TRY] = _LAST_STEP


@always_inline
def aft_candidate_body(ns: WP64, big_p: Int):
    """cb = b + t delta."""
    var b = ns_b(big_p)
    var d = ns_delta(big_p)
    var cb = ns_cb(big_p)
    var t = ns[unsafe_offset=NS_T]
    for k in range(big_p):  # small-loop(P: parameters)
        ns[unsafe_offset=cb + k] = dadd(ns[unsafe_offset=b + k], dmul(t, ns[unsafe_offset=d + k]))


@always_inline
def aft_accept_body(ns: WP64, p: Int, big_p: Int):
    """The candidate's step from the column sums at cb; accept it (finite and at least the current log-likelihood,
    a tie accepted: then the relative-change test) or halve t (31 tries, then the fit stops, not converged)."""
    aft_step_body(ns, ns_cb(big_p), NS_CLL, ns_cgrad(big_p), ns_chess(big_p), p, big_p)
    var cll = ns[unsafe_offset=NS_CLL]
    var ll = ns[unsafe_offset=NS_LL]
    if dlt(dabs(cll), _BIG) and dge(cll, ll):
        var change = dabs(dsub(cll, ll))
        var rel = ddiv(change, dabs(ll)) if not deq(ll, D64_ZERO) else change
        var b = ns_b(big_p)
        var cb = ns_cb(big_p)
        var g = ns_grad(big_p)
        var cg = ns_cgrad(big_p)
        var h = ns_hess(big_p)
        var ch = ns_chess(big_p)
        for k in range(big_p):  # small-loop(P: parameters)
            ns[unsafe_offset=b + k] = ns[unsafe_offset=cb + k]
            ns[unsafe_offset=g + k] = ns[unsafe_offset=cg + k]
        for q in range(big_p * big_p):  # small-loop(P x P)
            ns[unsafe_offset=h + q] = ns[unsafe_offset=ch + q]
        ns[unsafe_offset=NS_LL] = cll
        ns[unsafe_offset=NS_ACC] = UInt64(1)
        if dlt(rel, ns[unsafe_offset=NS_RPREC]) or ns[unsafe_offset=NS_TRY] == _LAST_STEP:
            ns[unsafe_offset=NS_FLAG] = UInt64(AFT_CONVERGED)
        return
    if ns[unsafe_offset=NS_TRY] == _LAST_STEP:
        # the last (small) step lowered the log-likelihood by rounding: keep the parameters, converged
        ns[unsafe_offset=NS_FLAG] = UInt64(AFT_CONVERGED)
        return
    ns[unsafe_offset=NS_T] = dmul(ns[unsafe_offset=NS_T], D64_HALF)
    ns[unsafe_offset=NS_TRY] = ns[unsafe_offset=NS_TRY] + 1
    if Int(ns[unsafe_offset=NS_TRY]) >= _LS_TRIES:
        ns[unsafe_offset=NS_FLAG] = UInt64(AFT_STOPPED)


def aft_state_errors(flag: Int, who: String) raises:
    """The refusal of a stopped fit's flag (the words of the float64 driver)."""
    if flag == AFT_NOT_FINITE:
        raise Error("ValueError: " + who + ": the log-likelihood is not finite at the starting point")
    if flag == AFT_NOT_DEFINITE:
        raise Error("ValueError: " + who + ": the Hessian of the log-likelihood could not be made negative definite "
                    + "(convergence halted); the covariates may be collinear or separate the events: try a penalizer")
