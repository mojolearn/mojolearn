# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TRAPEZOID RULE AND ITS SUM, written once (lane w530-t15, 2026-12-20; AGENTS.md "One body per operation").

Shared by more than one family, so it lives in core: scipy.integrate's trapezoid / cumulative_trapezoid / simpson
(signal/integ_body.mojo, the signal family's RUN), scikit-learn's metrics.auc (x_metrics/curve_out.mojo
`ax_chunk_unit` / `ax_final_unit`), the uplift curves' areas (causal/bodies.mojo `trapezoid`) and the integrated Brier
score (survival/metrics.mojo `trapezoid_term_body`). Before, each of the four wrote its own copy of the term (two of
them in a different order of operations: the survival copy halved the sum first) and auc kept the float-float sum to
itself.

Every value is a binary64 WORD (core/d64_words.mojo: the double unit on the host, NVIDIA and AMD, the correctly rounded
integer arithmetic in an Apple kernel; the same IEEE word everywhere).

  tz_term(d, ya, yb)   one trapezoid: d (ya + yb) / 2 (scipy.integrate.trapezoid's d * (y[1:] + y[:-1]) / 2.0)
  THE SUM. A run of terms is summed as a float-float (hi + lo, a two-sum per term: `tz_add`), ascending, from +0;
  runs are met ascending (`tz_meet`: hi by a two-sum of the run's hi, the run's lo and the error into lo), and the
  answer is hi + lo (`tz_value`). The runs are fixed by the caller from the term count and its run length only, so
  every column folds the same way. A NaN term, or an infinity, is flagged instead of summed (TZ_NAN, TZ_PINF,
  TZ_NINF; a partial sum that overflows is flagged as that infinity): a NaN, or +inf with -inf, answers NaN, else the
  infinity (the IEEE sum's answer). TZ_NEG / TZ_POS record the steps' signs for metrics.auc's direction rule.
No state; nothing here allocates, launches or reads Python.
"""
from core.d64_words import D64, D64_ZERO, D64_TWO, D64_NAN, D64_INF, D64_SIGN, dadd, dsub, dmul, ddiv, disnan

#: The flags of a sum (one Int): a negative step, a positive (or NaN) step, a NaN term, a +inf term or overflow, a
#: -inf term or overflow.
comptime TZ_NEG = 1
comptime TZ_POS = 2
comptime TZ_NAN = 4
comptime TZ_PINF = 8
comptime TZ_NINF = 16


@always_inline
def tz_term(d: D64, ya: D64, yb: D64) -> D64:
    """One trapezoid: (d (ya + yb)) / 2, every operation correctly rounded."""
    return ddiv(dmul(d, dadd(ya, yb)), D64_TWO)


@always_inline
def _tz_finite(v: D64) -> Bool:
    return (v & D64_INF) != D64_INF


@always_inline
def _tz_is_inf(v: D64) -> Bool:
    return (v & ~D64_SIGN) == D64_INF


@always_inline
def tz_two_sum(mut hi: D64, mut lo: D64, x: D64) -> Int:
    """hi + lo += x (a finite x) by a two-sum; returns TZ_PINF / TZ_NINF when hi + x is not finite, leaving hi and lo
    as they were, else 0."""
    var s = dadd(hi, x)
    if not _tz_finite(s):
        return TZ_NINF if (s >> UInt64(63)) != UInt64(0) else TZ_PINF
    var bb = dsub(s, hi)
    var e = dadd(dsub(hi, dsub(s, bb)), dsub(x, bb))
    lo = dadd(lo, e)
    hi = s
    return 0


@always_inline
def tz_step_sign(d: D64) -> Int:
    """metrics.auc's direction flag of one step d: TZ_POS for a positive or NaN step, TZ_NEG for a negative one, 0
    for a zero step."""
    if disnan(d):
        return TZ_POS
    if (d & ~D64_SIGN) == UInt64(0):
        return 0
    return TZ_NEG if (d >> UInt64(63)) != UInt64(0) else TZ_POS


@always_inline
def tz_add(term: D64, mut hi: D64, mut lo: D64) -> Int:
    """One term into the float-float sum (its flags: a NaN or infinite term is flagged, never summed)."""
    if disnan(term):
        return TZ_NAN
    if _tz_is_inf(term):
        return TZ_NINF if (term >> UInt64(63)) != UInt64(0) else TZ_PINF
    return tz_two_sum(hi, lo, term)


@always_inline
def tz_meet(mut hi: D64, mut lo: D64, run_hi: D64, run_lo: D64) -> Int:
    """A run's float-float sum met into the running one: hi by a two-sum, the run's lo into lo; the flags."""
    var f = tz_two_sum(hi, lo, run_hi)
    lo = dadd(lo, run_lo)
    return f


@always_inline
def tz_value(hi: D64, lo: D64, flags: Int) -> D64:
    """The sum's answer: NaN for a NaN term or +inf with -inf, else the flagged infinity, else hi + lo."""
    if (flags & TZ_NAN) != 0 or ((flags & TZ_PINF) != 0 and (flags & TZ_NINF) != 0):
        return D64_NAN
    if (flags & TZ_PINF) != 0:
        return D64_INF
    if (flags & TZ_NINF) != 0:
        return D64_INF | D64_SIGN
    return dadd(hi, lo)
