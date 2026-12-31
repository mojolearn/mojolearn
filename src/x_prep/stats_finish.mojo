# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAST STAGE OF THE STATISTICS THAT ENDED ON THE HOST (lane w1280, 2026-12-31), in the prep lane's program model
(x_prep/common.mojo): a test's binary64 answers from the words its score unit writes, one unit a test, so that a statistic computed
on the device is answered there. Their op words are the last rows of x_prep/stats_nulls.mojo's table (FI_BASE + FI_*,
core/prep_stage_words.mojo): no kind of launch is added.

The tails are core/tails_d64.mojo's, the bodies core/tails64.mojo names for host values: the same words as the host's pass over the
downloaded statistics gave, on every column. A NaN answer is the one quiet NaN word. No state, no allocation, no launch."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, deq, dfloor, dfrom_f32, dge, disnan, dle, dlt, dmul,
    dneg, dsqrt, dsub, dto_int,
)
from core.prep_stage_words import FI_BASE, FI_KS_WORD, FI_WORDS
from core.tails_d64 import D_TAIL_GREATER, D_TAIL_LESS, d_normal_p, d_stdtrit, d_student_p
from x_prep.common import FP, IP, canonical_nan, is_nan, ldi, p, raw, st, sti
from x_prep.stats_measures import _get_d, _put_d, _two_word, st_put64

comptime FI_RANK = 0
comptime FI_T = 1
comptime FI_T_INTERVAL = 2
comptime FI_SHARES = 3
comptime FI_KS = FI_KS_WORD - FI_BASE
comptime FI_COUNTS = 5
comptime FI_WHOLE = 6
comptime FI_PHI = 7
comptime FI_UNLESS = 8
comptime FI_NAN = 9
comptime FI_N = 10

#: the largest count a table's cell may hold, 2^53 (exact in binary64)
comptime _MAX_COUNT = UInt64(0x4340000000000000)

#: the p-values one unit of FI_SHARES reads: a run long enough that few units do, short enough that a small set still spreads
comptime FI_CHUNK = 1024


@always_inline
def _wide(f: FP, at: Int) -> D64:
    """A float32 answer widened exactly."""
    var v = raw(f, at)
    return D64_NAN if is_nan(v) else dfrom_f32(v)


@always_inline
def _whole(f: FP, at: Int) -> D64:
    """The 64-bit integer (0 or more) at words at, at + 1 (low, high) as the nearest double: one rounding, on every column."""
    return _two_word(ldi(f, at + 1), ldi(f, at) & 0xFFFFFFFF)


@always_inline
def _ratio(f: FP, at: Int) -> D64:
    """An exact null's p-value: the count at `at` over the total behind it, clipped to 1 (NaN for a total of 0)."""
    var total = _whole(f, at + 2)
    if deq(total, D64_ZERO):
        return D64_NAN
    var share = ddiv(_whole(f, at), total)
    return share if dlt(share, D64_ONE) else D64_ONE


def fi_rank_unit(t: Int, f: FP, q: IP):
    """q = [OUT, d, ALT, DST, EXACT]; t = feature. A rank test's answers from THE TAIL WORDS at OUT (x_prep/stats_tests.mojo): d
    statistics, d p-values and d z statistics, binary64: the exact null's ratio where the feature's kind is EXACT, else the normal
    tail of z by the alternative."""
    var at = p(q, 0)
    var d = p(q, 1)
    var dst = p(q, 3) + 2 * t
    var z = _wide(f, at + 2 * d + t)
    _put_d(f, dst, _wide(f, at + t))
    _put_d(f, dst + 4 * d, z)
    var exact = ldi(f, at + d + t) == p(q, 4)
    _put_d(f, dst + 2 * d, _ratio(f, at + 3 * d + 4 * t) if exact else d_normal_p(z, p(q, 2)))


def fi_t_unit(t: Int, f: FP, q: IP):
    """q = [OUT, d, ALT, DST, NULL]; t = feature. A t-test's five answers, d binary64 words each: the statistic, the p-value, the
    degrees of freedom, the standard error and the estimate. NULL -1: Student's tail; else a resampled null's count and total, two
    64-bit integers a feature."""
    var at = p(q, 0)
    var d = p(q, 1)
    var dst = p(q, 3) + 2 * t
    var stat = _wide(f, at + t)
    var df = _wide(f, at + 2 * d + t)
    _put_d(f, dst, stat)
    _put_d(f, dst + 4 * d, df)
    _put_d(f, dst + 6 * d, _wide(f, at + 3 * d + t))
    _put_d(f, dst + 8 * d, _wide(f, at + 4 * d + t))
    _put_d(f, dst + 2 * d, _ratio(f, p(q, 4) + 4 * t) if p(q, 4) != -1 else d_student_p(stat, df, p(q, 2)))


def fi_t_interval_unit(t: Int, f: FP, q: IP):
    """q = [DF, ERROR, ESTIMATE, LEVEL, ALT, DST, n]; t = element. TtestResult.confidence_interval (SciPy's `_t_confidence_interval`):
    'two-sided' Student's quantiles at (1 - level) / 2 and (1 + level) / 2, 'less' (-inf, the quantile at level), 'greater' (the
    quantile at 1 - level, inf), each times the standard error plus the estimate: n low bounds, then n high ones."""
    var df = _get_d(f, p(q, 0) + 2 * t)
    var error = _get_d(f, p(q, 1) + 2 * t)
    var estimate = _get_d(f, p(q, 2) + 2 * t)
    var level = _get_d(f, p(q, 3))
    var alt = p(q, 4)
    var rest = dsub(D64_ONE, level)
    if alt != D_TAIL_LESS and alt != D_TAIL_GREATER:
        rest = dmul(D64_HALF, rest)
    var low = D64_NEG_INF if alt == D_TAIL_LESS else d_stdtrit(df, rest)
    var high = D64_INF
    if alt != D_TAIL_GREATER:
        high = d_stdtrit(df, level if alt == D_TAIL_LESS else dsub(D64_ONE, rest))
    _put_d(f, p(q, 5) + 2 * t, dadd(dmul(low, error), estimate))
    _put_d(f, p(q, 5) + 2 * (p(q, 6) + t), dadd(dmul(high, error), estimate))


def fi_shares_unit(t: Int, f: FP, q: IP):
    """q = [P, n, DST, nb]; t = chunk of FI_CHUNK binary64 values. DST[t] = 1 where one of them is no number in [0, 1], and
    DST[nb + t] = 1 where one is 0 (else 0: float words a sum tree reads)."""
    var outside = Float32(0)
    var zero = Float32(0)
    for i in range(t * FI_CHUNK, min((t + 1) * FI_CHUNK, p(q, 1))):  # one chunk's values
        var v = _get_d(f, p(q, 0) + 2 * i)
        if not (dge(v, D64_ZERO) and dle(v, D64_ONE)):
            outside = Float32(1)
        if deq(v, D64_ZERO):
            zero = Float32(1)
    st(f, p(q, 2) + t, outside)
    st(f, p(q, 2) + p(q, 3) + t, zero)


def fi_ks_unit(t: Int, f: FP, q: IP):
    """q = [SIGNS, NUMBERS, KI, KF, DST, d, SIZE]; t = test. The answers of SC_OP_KS's two records (x_prep/ks_record.mojo: KI int words and KF
    floats a test): d statistics, p-values and places, then d signs, float32 and int32 (SIZE 1) or binary64 and 64-bit (SIZE 2)."""
    var signs = p(q, 0) + p(q, 2) * t
    var numbers = p(q, 1) + p(q, 3) * t
    var size = p(q, 6)
    var step = size * p(q, 5)
    var dst = p(q, 4) + size * t
    if size == 2:
        for k in range(3):  # small-loop(the three numbers)
            _put_d(f, dst + k * step, _wide(f, numbers + k))
        st_put64(f, dst + 3 * step, ldi(f, signs))
        return
    for k in range(3):  # small-loop(the three numbers)
        var v = raw(f, numbers + k)
        f.unsafe_store(dst + k * step, canonical_nan() if is_nan(v) else v)
    sti(f, dst + 3 * step, ldi(f, signs))


def fi_counts_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DST, FLAGS, n]; t = cell. A contingency table's binary64 cell as a count, its fraction dropped (SciPy reads int64).
    FLAGS[t] = 1 where it is no count (past 2^53, a NaN), FLAGS[n + t] = 1 where it is negative (float words)."""
    var v = _get_d(f, p(q, 0) + 2 * t)
    var counted = dge(v, dneg(_MAX_COUNT)) and dle(v, _MAX_COUNT)
    var negative = counted and dle(v, dneg(D64_ONE))
    _put_d(f, p(q, 1) + 2 * t, dfloor(v) if dge(v, D64_ZERO) else D64_ZERO)
    st(f, p(q, 2) + t, Float32(0) if counted else Float32(1))
    st(f, p(q, 2) + p(q, 3) + t, Float32(1) if negative else Float32(0))


def fi_whole_unit(t: Int, f: FP, q: IP):
    """q = [STAT, SRC, DST, SAID]; t = which. Binary64 value t at SRC as a 64-bit integer where the statistic is a number, else as it is,
    and (t 0) the int word SAID: 1 where they are integers. binomtest's k and n of one test (SciPy's int(k))."""
    var whole = not disnan(_get_d(f, p(q, 0)))
    var v = _get_d(f, p(q, 1) + 2 * t)
    if whole:
        st_put64(f, p(q, 2) + 2 * t, dto_int(v))
    else:
        _put_d(f, p(q, 2) + 2 * t, v)
    if t == 0:
        sti(f, p(q, 3), 1 if whole else 0)


def fi_phi_unit(t: Int, f: FP, q: IP):
    """q = [STAT, TOTAL, BY, DST, OWN]; t = 0. contingency.association from a table's chi-square (binary64) and total (float32):
    sqrt(phi^2 / by), phi^2 = STAT / TOTAL; by the binary64 word BY (Cramer's, Tschuprow's), or 1 + phi^2 (OWN 1: Pearson's)."""
    var phi2 = ddiv(_get_d(f, p(q, 0)), _wide(f, p(q, 1)))
    var by = dadd(D64_ONE, phi2) if p(q, 4) != 0 else _get_d(f, p(q, 2))
    _put_d(f, p(q, 3), dsqrt(ddiv(phi2, by)))


def fi_unless_unit(t: Int, f: FP, q: IP):
    """q = [COUNTS, k, DST, SRC0, SRC1, ..]; t = which. Binary64 answer t, from its own word SRCt: NaN where one of the k 64-bit counts
    (the missing values of each sample) is above 0."""
    var any = False
    for j in range(p(q, 1)):  # the samples
        any = any or ldi(f, p(q, 0) + 2 * j) != 0 or ldi(f, p(q, 0) + 2 * j + 1) != 0
    _put_d(f, p(q, 2) + 2 * t, D64_NAN if any else _get_d(f, p(q, 3 + t)))


def fi_nan_unit(t: Int, f: FP, q: IP):
    """q = [DST]; t = value. A binary64 answer that is NaN by definition."""
    _put_d(f, p(q, 0) + 2 * t, D64_NAN)


@always_inline
def run_fi_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of word FI_BASE + OP."""
    comptime assert FI_N == FI_WORDS, "x_prep: set FI_WORDS of core/prep_stage_words.mojo to x_prep/stats_finish.mojo FI_N"
    comptime if OP == FI_RANK:
        fi_rank_unit(t, f, q)
    elif OP == FI_T:
        fi_t_unit(t, f, q)
    elif OP == FI_T_INTERVAL:
        fi_t_interval_unit(t, f, q)
    elif OP == FI_SHARES:
        fi_shares_unit(t, f, q)
    elif OP == FI_KS:
        fi_ks_unit(t, f, q)
    elif OP == FI_COUNTS:
        fi_counts_unit(t, f, q)
    elif OP == FI_WHOLE:
        fi_whole_unit(t, f, q)
    elif OP == FI_PHI:
        fi_phi_unit(t, f, q)
    elif OP == FI_UNLESS:
        fi_unless_unit(t, f, q)
    elif OP == FI_NAN:
        fi_nan_unit(t, f, q)
