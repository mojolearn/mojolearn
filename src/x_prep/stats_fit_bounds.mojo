# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE FIT INSIDE BOUNDS (lane w810, 2026-12-24): scipy.stats.fit(dist, data, bounds) in the prep lane's program model
(x_prep/common.mojo). x_prep/stats_fit_bounds_entry.mojo stages them; their op words are rows of x_prep/stats_nulls.mojo's table
(SN_BOUNDED + FB_*).

THE SEARCH is the product's differential evolution (optimize/evolve_body.mojo): its population, streams, strategies, fold and
convergence test, unchanged, on the same words, which stand in this program's arena. Only the objective differs: there a member's value
is a saved program's, here it is a sample's, so it is a stage of its own: FB_ROW writes each trial as a parameter row, the density
stage of x_prep/stats_ktests.mojo (SK_DIST + the distribution, SK_DIST_NLL or SK_DIST_SPACING) sums every member's blocks of the sample
at once, and FB_TAKE adds them and keeps the better of the member and its trial.

A PARAMETER ROW's words are that stage's: two shapes, loc, scale, the third shape, the fourth. A parameter held (equal bounds) has its
bound's own binary64 word; the others are the population's float32 places inside their bounds, widened.

No state, no allocation, no launch.
"""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dadd, deq, dfrom_int, dgt, dlog, dmax, dmin, dmul, disnan, dsub, dw
from optimize.evolve_body import (
    DE_PARTNERS, DQ_E, DQ_MEMBERS, DQ_N, DQ_X, DS_BEST, DS_DONE, DS_STEP, de_fold_unit, de_judge_unit, de_mean_unit, de_place_unit,
    de_position, de_spread_unit, de_trial_of,
)
from optimize.linalg_body import PI
from std.memory import bitcast
from x_prep.common import FP, IP, ldi, p
from x_prep.stats_shared import SK_AD_REC
from x_prep.stats_measures import _get_d, _put_d

comptime FB_MOVE = 0
comptime FB_PLACE = 1
comptime FB_TRIAL = 2
comptime FB_ROW = 3
comptime FB_TAKE = 4
comptime FB_FOLD = 5
comptime FB_MEAN = 6
comptime FB_SPREAD = 7
comptime FB_JUDGE = 8
comptime FB_SUM = 9
comptime FB_N = 10

#: FB_ROW's sources: the first population, the trials, the best member of the last population
comptime FBR_FIRST = 0
comptime FBR_TRIAL = 1
comptime FBR_BEST = 2
#: what a value without a finite log density or spacing adds: 100 log(the largest float64), SciPy's `_nlff_and_penalty`
comptime _PENALTY = dw(70978.2712893384)


@always_inline
def fb_scratch(n: Int) -> Int:
    """A member's scratch words: its trial, its place, the partners' lists (`de_trial_of`'s)."""
    return 2 * n + 2 * (DE_PARTNERS + 1)


@always_inline
def _ints(f: FP, at: Int) -> PI:
    return (f.unsafe_offset(at)).unsafe_bitcast[Int32]()


def fb_move_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DST]: word t as it is."""
    f.unsafe_store(p(q, 1) + t, f.unsafe_load(p(q, 0) + t))


def fb_place_unit(t: Int, f: FP, q: IP):
    """q = [Q, A, S, GUESS, GIVEN]; t = i n + j: a coordinate of the first population (`de_place_unit`), the first member the guess's where
    one is GIVEN."""
    var words = _ints(f, p(q, 0))
    var n = Int(words[unsafe_offset=DQ_N])
    if t < n and p(q, 4) != 0:
        f.unsafe_store(p(q, 2) + Int(words[unsafe_offset=DQ_X]) + t, f.unsafe_load(p(q, 3) + t))
        return
    de_place_unit(t, f.unsafe_offset(p(q, 1)), words, f.unsafe_offset(p(q, 2)), f.unsafe_offset(p(q, 2)))


def fb_trial_unit(t: Int, f: FP, q: IP):
    """q = [Q, A, S, WS]; t = member: its trial in the first words of its scratch (`de_trial_of`)."""
    var words = _ints(f, p(q, 0))
    var s = f.unsafe_offset(p(q, 2))
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var n = Int(words[unsafe_offset=DQ_N])
    var step = Int(s[unsafe_offset=DS_STEP])
    var X = s.unsafe_offset(Int(words[unsafe_offset=DQ_X])).unsafe_offset(((step - 1) & 1) * Int(words[unsafe_offset=DQ_MEMBERS]) * n)
    de_trial_of(t, f.unsafe_offset(p(q, 1)), words, s, f.unsafe_offset(p(q, 3)).unsafe_offset(t * fb_scratch(n)), step, X, Int(s[unsafe_offset=DS_BEST]))


def fb_row_unit(t: Int, f: FP, q: IP):
    """q = [Q, A, S, WS, LIMITS, PLACES, wide, SOURCE, ROWS]; t = member (FBR_BEST: 0): its parameter row. LIMITS: the bounds as binary64
    words, lower then upper; PLACES: the word of the row each parameter is. After the search ended a trial's row holds no number for the
    scale, so its density blocks end at once."""
    var words = _ints(f, p(q, 0))
    var s = f.unsafe_offset(p(q, 2))
    var n = Int(words[unsafe_offset=DQ_N])
    var members = Int(words[unsafe_offset=DQ_MEMBERS])
    var wide = p(q, 6)
    var row = p(q, 8) + 2 * t * wide
    for k in range(wide):  # small-loop(a row's words)
        _put_d(f, row + 2 * k, D64_ONE if k == 3 else D64_ZERO)
    if p(q, 7) == FBR_TRIAL and s[unsafe_offset=DS_DONE] != Float32(0):
        _put_d(f, row + 6, D64_NAN)
        return
    var own = f.unsafe_offset(p(q, 3)).unsafe_offset(t * fb_scratch(n))
    var u = own
    if p(q, 7) == FBR_FIRST:
        u = s.unsafe_offset(Int(words[unsafe_offset=DQ_X])).unsafe_offset(t * n)
    elif p(q, 7) == FBR_BEST:
        u = s.unsafe_offset(Int(words[unsafe_offset=DQ_X])).unsafe_offset((((Int(s[unsafe_offset=DS_STEP]) - 1) & 1) * members + Int(s[unsafe_offset=DS_BEST])) * n)
    var x = own.unsafe_offset(n)
    de_position(u, f.unsafe_offset(p(q, 1)), words, x)
    for j in range(n):  # small-loop(the parameters)
        var lo = _get_d(f, p(q, 4) + 2 * j)
        var hi = _get_d(f, p(q, 4) + 2 * (n + j))
        var v = lo
        if not deq(lo, hi):
            v = dmin(hi, dmax(lo, f32_to_f64_bits(UInt64(bitcast[DType.uint32](x[unsafe_offset=j])))))
        _put_d(f, row + 2 * ldi(f, p(q, 5) + j), v)


@always_inline
def _summed(f: FP, rec: Int, nb: Int, rows: Int, wide: Int, count: Int, t: Int, mut lost: D64) -> D64:
    """Row t's penalized objective: `count` log(scale) less its blocks' sums, _PENALTY more for each value without a term, +inf outside the
    domain; `lost`: how many had none (infinite outside)."""
    var total = D64_ZERO
    lost = D64_ZERO
    for b in range(nb):  # the sample's blocks
        var at = rec + 2 * SK_AD_REC * (t * nb + b)
        if dgt(_get_d(f, at + 6), D64_ZERO):
            lost = D64_INF
            return D64_INF
        total = dadd(total, _get_d(f, at))
        lost = dadd(lost, dadd(_get_d(f, at + 2), _get_d(f, at + 4)))
    var value = dsub(dmul(dfrom_int(count), dlog(_get_d(f, rows + 2 * (t * wide + 3)))), total)
    value = dadd(value, dmul(lost, _PENALTY))
    return D64_INF if disnan(value) else value


def fb_take_unit(t: Int, f: FP, q: IP):
    """q = [Q, S, WS, REC, nb, ROWS, wide, COUNT, FIRST]; t = member: its value in the first population (FIRST), or its trial against it: the
    better one into the other half of the population (SciPy's rule: a trial as good is taken)."""
    var words = _ints(f, p(q, 0))
    var s = f.unsafe_offset(p(q, 1))
    if p(q, 8) == 0 and s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var lost = D64_ZERO
    var value = bitcast[DType.float32](f64_to_f32_bits(_summed(f, p(q, 3), p(q, 4), p(q, 5), p(q, 6), p(q, 7), t, lost)))
    var n = Int(words[unsafe_offset=DQ_N])
    var members = Int(words[unsafe_offset=DQ_MEMBERS])
    var values = s.unsafe_offset(Int(words[unsafe_offset=DQ_E]))
    values[unsafe_offset=2 * members + t] = Float32(1)  # counted by the fold
    if p(q, 8) != 0:
        values[unsafe_offset=t] = value
        return
    var old = (Int(s[unsafe_offset=DS_STEP]) - 1) & 1
    var mine = values[unsafe_offset=old * members + t]
    var places = s.unsafe_offset(Int(words[unsafe_offset=DQ_X]))
    var trial = f.unsafe_offset(p(q, 2)).unsafe_offset(t * fb_scratch(n))
    var accept = value <= mine
    values[unsafe_offset=(1 - old) * members + t] = value if accept else mine
    for j in range(n):  # small-loop(the parameters)
        places[unsafe_offset=((1 - old) * members + t) * n + j] = trial[unsafe_offset=j] if accept else places[unsafe_offset=(old * members + t) * n + j]


def fb_sum_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, ROWS, wide, COUNT, OUT]; t = row: its objective and how many values had no term."""
    var lost = D64_ZERO
    var value = _summed(f, p(q, 0), p(q, 1), p(q, 2), p(q, 3), p(q, 4), t, lost)
    _put_d(f, p(q, 5) + 4 * t, value)
    _put_d(f, p(q, 5) + 4 * t + 2, lost)


@always_inline
def run_fb_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == FB_MOVE:
        fb_move_unit(t, f, q)
    elif OP == FB_PLACE:
        fb_place_unit(t, f, q)
    elif OP == FB_TRIAL:
        fb_trial_unit(t, f, q)
    elif OP == FB_ROW:
        fb_row_unit(t, f, q)
    elif OP == FB_TAKE:
        fb_take_unit(t, f, q)
    elif OP == FB_SUM:
        fb_sum_unit(t, f, q)
    else:
        # evolve_body's own four, over q = [Q, A, S]
        var words = _ints(f, p(q, 0))
        var a = f.unsafe_offset(p(q, 1))
        var s = f.unsafe_offset(p(q, 2))
        comptime if OP == FB_FOLD:
            de_fold_unit(t, a, words, s, s)
        elif OP == FB_MEAN:
            de_mean_unit(t, a, words, s, s)
        elif OP == FB_SPREAD:
            de_spread_unit(t, a, words, s, s)
        else:
            de_judge_unit(t, a, words, s, s)
