# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Student's t quantile and tail over float64 words (lane cov-nf-c-gpu-bayesbe, 2026-12-01, the GPU-gap round): the
bioequivalence body's (pharmadev/be_bodies.mojo) interval and TOST p-values, on the host loop and in the device kernel,
one body.

These are core/tails64.mojo's `student_sf2`, `_half_sf`, `tail_p`, `student_p` and `student_ppf` statement for
statement over core/d64_words.mojo: the same operation order, products through `dmul` (never fused), sqrt and
quotients IEEE. Every decision is a word comparison, false for NaN, as the host's `<` is.

Lane w530-t1 (2026-12-20): the incomplete beta, its continued fraction and front factor, its inverse and the Lanczos
log Gamma that stood here (word-for-word ports of core/tails64.mojo's) are deleted: they ARE the one float64 bodies of
core/special_d64.mojo now (`sd_betainc_core`, `sd_betaincinv_core`, log Gamma `dlgamma`), the public
`special.betainc` / `special.betaincinv`'s, called here; the starting value's power is the portable pow (`dpow`) where
this port had exp(p log x). Bits change on every column together.

No module state.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt,
    disnan, dlt, dgt, dge, deq, dneg,
)
from core.special_d64 import sd_betainc_core, sd_betaincinv_core

comptime BE_TAIL_TWO_SIDED = 0
comptime BE_TAIL_LESS = 1
comptime BE_TAIL_GREATER = 2


def be_student_sf2(dof: D64, t: D64) -> D64:
    """P(|T| > |t|) for Student's T with `dof` > 0 degrees of freedom; NaN for NaN or dof <= 0; 0 at an infinite t."""
    if disnan(t) or disnan(dof) or not dgt(dof, D64_ZERO):
        return D64_NAN
    var t2 = dmul(t, t)
    if t2 == D64_INF:
        return D64_ZERO
    var den = dadd(dof, t2)
    return sd_betainc_core(dmul(D64_HALF, dof), D64_HALF, ddiv(dof, den), ddiv(t2, den))


@always_inline
def _half_sf(x: D64, two: D64) -> D64:
    var h = dmul(D64_HALF, two)
    if dge(x, D64_ZERO):
        return h
    return dsub(D64_ONE, h)


def be_tail_p(x: D64, two: D64, alt: Int) -> D64:
    """The p-value of statistic x under the alternative from its two-sided tail `two`, clipped to [0, 1]."""
    if disnan(two) or disnan(x):
        return D64_NAN
    var pv = two
    if alt == BE_TAIL_GREATER:
        pv = _half_sf(x, two)
    elif alt == BE_TAIL_LESS:
        pv = _half_sf(dneg(x), two)
    if dgt(pv, D64_ONE):
        pv = D64_ONE
    if dlt(pv, D64_ZERO):
        pv = D64_ZERO
    return pv


def be_student_p(t: D64, dof: D64, alt: Int) -> D64:
    """Student's p-value of t with `dof` degrees of freedom (NaN for NaN or dof <= 0)."""
    var two = be_student_sf2(dof, t)
    if disnan(two):
        return D64_NAN
    return be_tail_p(t, two, alt)


def be_student_ppf(q: D64, dof: D64) -> D64:
    """The q-quantile of Student's T with `dof` degrees of freedom (SciPy's `stdtrit(dof, q)`): -inf at q = 0, +inf
    at q = 1, NaN for NaN, q outside [0, 1] or dof <= 0."""
    if disnan(q) or disnan(dof) or not dgt(dof, D64_ZERO) or dlt(q, D64_ZERO) or dgt(q, D64_ONE):
        return D64_NAN
    if deq(q, D64_HALF):
        return D64_ZERO
    if deq(q, D64_ZERO):
        return D64_NEG_INF
    if deq(q, D64_ONE):
        return D64_INF
    var upper = dgt(q, D64_HALF)
    var tail = dmul(D64_TWO, dsub(D64_ONE, q)) if upper else dmul(D64_TWO, q)
    var x = sd_betaincinv_core(tail, dmul(D64_HALF, dof), D64_HALF)
    var t = dsqrt(ddiv(dmul(dof, dsub(D64_ONE, x)), x))
    return t if upper else dneg(t)
