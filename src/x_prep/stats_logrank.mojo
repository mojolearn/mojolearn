# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF logrank WITH RIGHT-CENSORED TIMES (lane w816, 2026-12-24; SciPy 1.18.1 stats/_survival.py logrank), in the prep lane's
program model. x_prep/stats_transforms_entry.mojo stages them; their op words are rows of x_prep/stats_nulls.mojo's table
(SN_LOGRANK + LR_*). The term of one time and the answer are x_prep/stats_transforms.mojo's (`logrank_term`, SY_LOGRANK), the ones of
samples without censored times.

A SAMPLE is n rows (low, high) as CensoredData holds them: equal ends a death at that time, an infinite upper end a time after which the
subject was no longer seen. A subject lost at a time is at risk at it (SciPy's rule, Kaplan and Meier's). Two lines are made of it: its
times, and the times of its deaths with +inf for the others, so that sorted they stand at the end.

THE NUMBERS are binary64 words. No state, no allocation, no launch."""
from x_prep.common import FP, IP, p, st
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_summary import SU_BLOCK
from x_prep.stats_transforms import _place_of, logrank_term
from core.d64_words import D64_INF, D64_ONE, D64_ZERO, dadd, deq, disnan, dlt, dabs, dsub

comptime LR_ROWS = 0
comptime LR_SUM = 1
comptime LR_N = 2


def lr_rows_unit(t: Int, f: FP, q: IP):
    """q = [ROWS, TIMES, DEATHS, NANS, OTHERS]; t = row: its two lines, and a float word each, 1 for a row with a NaN and 1 for a row that is
    neither a known time nor a right-censored one."""
    var low = _get_d(f, p(q, 0) + 4 * t)
    var high = _get_d(f, p(q, 0) + 4 * t + 2)
    var none = disnan(low) or disnan(high)
    var ends = dlt(dabs(low), D64_INF)
    var known = ends and deq(low, high)
    var lost = ends and deq(high, D64_INF)
    _put_d(f, p(q, 1) + 2 * t, low)
    _put_d(f, p(q, 2) + 2 * t, low if known else D64_INF)
    st(f, p(q, 3) + t, Float32(1.0) if none else Float32(0.0))
    st(f, p(q, 4) + t, Float32(0.0) if none or known or lost else Float32(1.0))


def lr_sum_unit(t: Int, f: FP, q: IP):
    """q = [TX, nx, TY, ny, DX, DY, REC]; t = block over both samples' sorted deaths, X's places first. Each death's share of its time's
    term, less one for a death in X: the deaths expected in X beyond those seen, and their variance."""
    var nx = p(q, 1)
    var ny = p(q, 3)
    var beyond = D64_ZERO
    var variance = D64_ZERO
    for i in range(t * SU_BLOCK, min(nx + ny, (t + 1) * SU_BLOCK)):  # one block's places
        var at = _get_d(f, p(q, 4) + 2 * i) if i < nx else _get_d(f, p(q, 5) + 2 * (i - nx))
        if not dlt(at, D64_INF):
            continue  # (no death: a subject lost)
        var deaths = (_place_of(f, p(q, 4), nx, at, True) - _place_of(f, p(q, 4), nx, at, False)
                      + _place_of(f, p(q, 5), ny, at, True) - _place_of(f, p(q, 5), ny, at, False))
        var term = logrank_term(nx - _place_of(f, p(q, 0), nx, at, False), ny - _place_of(f, p(q, 2), ny, at, False), deaths)
        beyond = dadd(beyond, dsub(term[0], D64_ONE) if i < nx else term[0])
        variance = dadd(variance, term[1])
    _put_d(f, p(q, 6) + 4 * t, beyond)
    _put_d(f, p(q, 6) + 4 * t + 2, variance)


@always_inline
def run_lr_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == LR_ROWS:
        lr_rows_unit(t, f, q)
    elif OP == LR_SUM:
        lr_sum_unit(t, f, q)
