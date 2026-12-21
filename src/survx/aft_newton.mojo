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
                      the convergence test (survival/cox.mojo `cholesky`, `chol_solve`, statement for statement)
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
    D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dsqrt, dlt, dgt, dge, deq, dneg, dabs, dmax,
)
from survival.w64 import WP64
from survival.cox import tri_index
from cholesky.trsm_cell import trsm_term_d64, trsm_pivot_d64  # lane w530-t6: the one substitution cell (double words)

comptime NS_LL = 0  # the current log-likelihood (penalized)
comptime NS_CLL = 1  # the candidate's
comptime NS_T = 2  # the line search's t
comptime NS_FLAG = 3  # 0 running, AFT_CONVERGED, AFT_STOPPED, AFT_NOT_FINITE, AFT_NOT_DEFINITE
comptime NS_ACC = 4  # 1 when the current line search accepted
comptime NS_TRY = 5  # the line search's tries so far
comptime NS_PEN = 6  # the penalty c (penalizer x weight total)
comptime NS_PREC = 7
comptime NS_RPREC = 8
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
    ns[ll] = ns[s]
    for k in range(big_p):  # small-loop(P: parameters)
        ns[grad + k] = ns[s + 1 + k]
    for k in range(big_p):  # small-loop(P x P: the Hessian from its packed triangle)
        for l in range(k, big_p):
            var v = ns[s + 1 + big_p + tri_index(big_p, k, l)]
            ns[hess + k * big_p + l] = v
            ns[hess + l * big_p + k] = v
    var c = ns[NS_PEN]
    if not deq(c, D64_ZERO):
        for j in range(p):  # small-loop(p: the standardized slopes, the only penalized parameters)
            var bj = ns[at_b + j]
            ns[ll] = dsub(ns[ll], dmul(dmul(D64_HALF, c), dmul(bj, bj)))
            ns[grad + j] = dsub(ns[grad + j], dmul(c, bj))
            ns[hess + j * big_p + j] = dsub(ns[hess + j * big_p + j], c)


@always_inline
def aft_start_body(ns: WP64, p: Int, big_p: Int):
    """The step at the start, and its finiteness (a log-likelihood that is not finite stops the fit)."""
    aft_step_body(ns, ns_b(big_p), NS_LL, ns_grad(big_p), ns_hess(big_p), p, big_p)
    ns[NS_FLAG] = UInt64(AFT_RUNNING)
    if not dlt(dabs(ns[NS_LL]), _BIG):
        ns[NS_FLAG] = UInt64(AFT_NOT_FINITE)


@always_inline
def _cholesky(ns: WP64, big_p: Int, damp: Bool, mu: D64) -> Bool:
    """The lower factor of ns[neg] (+ mu on the diagonal when `damp`) into ns[l]; False when it is not positive
    definite (survival/cox.mojo `cholesky`)."""
    var a = ns_neg(big_p)
    var lw = ns_l(big_p)
    for q in range(big_p * big_p):  # small-loop(P x P: the factor starts at zero)
        ns[lw + q] = D64_ZERO
    for j in range(big_p):  # small-loop(P: columns of a P x P factor)
        var s = dadd(ns[a + j * big_p + j], mu) if damp else ns[a + j * big_p + j]
        for q in range(j):
            s = dsub(s, dmul(ns[lw + j * big_p + q], ns[lw + j * big_p + q]))
        if not dgt(s, D64_ZERO):
            return False
        var root = dsqrt(s)
        ns[lw + j * big_p + j] = root
        for i in range(j + 1, big_p):
            var v = ns[a + i * big_p + j]
            for q in range(j):
                v = dsub(v, dmul(ns[lw + i * big_p + q], ns[lw + j * big_p + q]))
            ns[lw + i * big_p + j] = ddiv(v, root)
    return True


@always_inline
def _chol_solve(ns: WP64, big_p: Int):
    """delta solves L L^T delta = grad (survival/cox.mojo `chol_solve`): each step and pivot is the substitution
    cell's double-word form (cholesky/trsm_cell.mojo `trsm_term_d64` / `trsm_pivot_d64`: one fused step, then the
    division; lane w530-t6: was `dsub(v, dmul(l, y))`, the product rounded first: bits change, host and every GPU
    alike)."""
    var lw = ns_l(big_p)
    var g = ns_grad(big_p)
    var y = ns_y(big_p)
    var x = ns_delta(big_p)
    for i in range(big_p):  # small-loop(P: forward substitution)
        var v = ns[g + i]
        for q in range(i):
            v = trsm_term_d64(ns[lw + i * big_p + q], ns[y + q], v)
        ns[y + i] = trsm_pivot_d64(v, ns[lw + i * big_p + i])
    for ii in range(big_p):  # small-loop(P: back substitution)
        var i = big_p - 1 - ii
        var v = ns[y + i]
        for q in range(i + 1, big_p):
            v = trsm_term_d64(ns[lw + q * big_p + i], ns[x + q], v)
        ns[x + i] = trsm_pivot_d64(v, ns[lw + i * big_p + i])


@always_inline
def aft_direction_body(ns: WP64, big_p: Int):
    """NEWTON 1-2 (survx/aft.mojo): the damped Cholesky direction, then the convergence test; resets the line
    search. Sets NS_FLAG to AFT_NOT_DEFINITE when no factor is found, AFT_CONVERGED when the step is small."""
    var neg = ns_neg(big_p)
    var hess = ns_hess(big_p)
    for q in range(big_p * big_p):  # small-loop(P x P)
        ns[neg + q] = dneg(ns[hess + q])
    var ok = _cholesky(ns, big_p, False, D64_ZERO)
    if not ok:
        var m = D64_ZERO
        for j in range(big_p):  # small-loop(P: the diagonal)
            m = dmax(m, dabs(ns[neg + j * big_p + j]))
        if not dgt(m, D64_ZERO):
            m = D64_ONE
        var mu = dmul(m, _DAMP0)
        for _ in range(_DAMP_TRIES):  # small-loop(the twenty pinned damping tries)
            if _cholesky(ns, big_p, True, mu):
                ok = True
                break
            mu = dmul(mu, _TEN)
    if not ok:
        ns[NS_FLAG] = UInt64(AFT_NOT_DEFINITE)
        return
    _chol_solve(ns, big_p)
    var d = ns_delta(big_p)
    var g = ns_grad(big_p)
    var norm2 = D64_ZERO
    var decrement = D64_ZERO
    for k in range(big_p):  # small-loop(P: parameters)
        norm2 = dadd(norm2, dmul(ns[d + k], ns[d + k]))
        decrement = dadd(decrement, dmul(ns[g + k], ns[d + k]))
    decrement = dmul(D64_HALF, decrement)
    var precision = ns[NS_PREC]
    ns[NS_T] = D64_ONE
    ns[NS_ACC] = UInt64(0)
    ns[NS_TRY] = UInt64(0)
    if dlt(dsqrt(norm2), precision) or dlt(decrement, precision):
        # the step is small: take it as the LAST step (lifelines adds delta before its convergence test), then stop.
        # Returning the parameters before it left them sqrt(2 precision / |H|) from the optimum (survx_check: the
        # exponential intercept 1.2039693 for log(10/3) = 1.2039728 at precision 1e-9). The accept body stops at
        # this step, accepted or not, so the variance is still the Hessian at the returned parameters.
        ns[NS_TRY] = _LAST_STEP


@always_inline
def aft_candidate_body(ns: WP64, big_p: Int):
    """cb = b + t delta."""
    var b = ns_b(big_p)
    var d = ns_delta(big_p)
    var cb = ns_cb(big_p)
    var t = ns[NS_T]
    for k in range(big_p):  # small-loop(P: parameters)
        ns[cb + k] = dadd(ns[b + k], dmul(t, ns[d + k]))


@always_inline
def aft_accept_body(ns: WP64, p: Int, big_p: Int):
    """The candidate's step from the column sums at cb; accept it (finite and at least the current log-likelihood,
    a tie accepted: then the relative-change test) or halve t (31 tries, then the fit stops, not converged)."""
    aft_step_body(ns, ns_cb(big_p), NS_CLL, ns_cgrad(big_p), ns_chess(big_p), p, big_p)
    var cll = ns[NS_CLL]
    var ll = ns[NS_LL]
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
            ns[b + k] = ns[cb + k]
            ns[g + k] = ns[cg + k]
        for q in range(big_p * big_p):  # small-loop(P x P)
            ns[h + q] = ns[ch + q]
        ns[NS_LL] = cll
        ns[NS_ACC] = UInt64(1)
        if dlt(rel, ns[NS_RPREC]) or ns[NS_TRY] == _LAST_STEP:
            ns[NS_FLAG] = UInt64(AFT_CONVERGED)
        return
    if ns[NS_TRY] == _LAST_STEP:
        # the last (small) step lowered the log-likelihood by rounding: keep the parameters, converged
        ns[NS_FLAG] = UInt64(AFT_CONVERGED)
        return
    ns[NS_T] = dmul(ns[NS_T], D64_HALF)
    ns[NS_TRY] = ns[NS_TRY] + 1
    if Int(ns[NS_TRY]) >= _LS_TRIES:
        ns[NS_FLAG] = UInt64(AFT_STOPPED)


def aft_state_errors(flag: Int, who: String) raises:
    """The refusal of a stopped fit's flag (the words of the float64 driver)."""
    if flag == AFT_NOT_FINITE:
        raise Error("ValueError: " + who + ": the log-likelihood is not finite at the starting point")
    if flag == AFT_NOT_DEFINITE:
        raise Error("ValueError: " + who + ": the Hessian of the log-likelihood could not be made negative definite "
                    + "(convergence halted); the covariates may be collinear or separate the events: try a penalizer")
