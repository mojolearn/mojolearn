# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize's searches over many points at once (lane w750, 2026-12-23), one body per unit on both columns
(optimize/search_cells.mojo): `differential_evolution` and `brute`. Float32. The function is a program
(usermodel/eval.mojo), evaluated once per unit.

ONE GENERATION of differential evolution is five launches and no host read:
    de_trial_unit   a member: its trial vector (scipy's twelve strategies), its violation, its value, and the choice
                    between it and the member, into the other half of the population
    de_fold_unit    a chunk (DE_CHUNKS of them, whatever the device): its sum, its best member, its evaluations
    de_mean_unit    the chunks in order: the mean and the best member
    de_spread_unit  a chunk's squared distances from the mean
    de_judge_unit   the standard deviation, scipy's convergence test and the next generation's mutation factor
When the test holds, every later launch does nothing, so the caller reads the state now and then, not once a generation,
and the answer does not depend on when. That is updating='deferred'. With 'immediate' (`de_walk_unit`) each member reads the
ones before it in the same generation, a chain by definition: the generation is one unit, on one thread, and the other
four launches are the same.

THE DRAWS are the library's Philox streams (randstreams/stream.mojo), a function of the seed, the generation, the member
and the word's place, so the population is the same on every column:
    word 0 the fill point; 1 .. 5 the partners (distinct, never the member); 8 + j the crossover test of variable j;
    8 + n + j the replacement of a variable that left the box. The mutation factor: word 0 of member DE_DITHER.

THE PINNED DECISIONS:
  E1 the population lives in [0, 1]^n; x_j = lo_j + u_j (hi_j - lo_j), clamped to the bounds; an integral variable is
     lo_j - 1/2 + u_j (hi_j - lo_j + 1) rounded to the nearest integer, ties to even, inside its integer bounds.
  E2 a value that is a NaN counts as inf (never better than a number).
  E3 the best member is the one of least total violation, then least value, then smallest index.
  E4 sums run over a chunk in ascending order, then over the chunks in order."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import PF, PI, opt_abs, opt_clamp, opt_is_nan, opt_sqrt
from randstreams.stream import (
    RandStream, rs_block, rs_permutation_at, rs_stream_words, rs_u32_at, rs_uniform_word, rs_unit, rs_word,
)
from usermodel.eval import um_outputs, um_value

comptime DE_CHUNKS = 64
comptime DE_PARTNERS = 5
comptime DE_DITHER = UInt32(0xFFFFFFFF)
comptime DE_STREAM = UInt32(0xD1000000)  # the streams' high word, plus the step (at most 2^24 of them)
comptime DE_INIT_STREAM = UInt32(0xD0000000)

# ---- the strategies: 2 x the mutation, plus 1 for the exponential crossover
comptime DE_BEST1 = 0
comptime DE_RAND1 = 1
comptime DE_RANDTOBEST1 = 2
comptime DE_CURRENTTOBEST1 = 3
comptime DE_BEST2 = 4
comptime DE_RAND2 = 5

# ---- the call's ints
comptime DQ_N = 0
comptime DQ_PLAN = 1
comptime DQ_SLOTS = 2
comptime DQ_MEMBERS = 3
comptime DQ_STRATEGY = 4
comptime DQ_EXPONENTIAL = 5
comptime DQ_LIMITS = 6       # in `a`: lo, hi, then 1 for an integral variable (n words each)
comptime DQ_RULES = 7        # the constraint program's words in `a`
comptime DQ_RULE_COUNT = 8   # the values it answers (0: no constraint)
comptime DQ_RULE_SLOTS = 9
comptime DQ_RULE_LIMITS = 10  # in `a`: lb, ub, a word a value
comptime DQ_SEED_LO = 11
comptime DQ_SEED_HI = 12
comptime DQ_X = 13           # in `s`: the two halves of the population, members x n words each
comptime DQ_E = 14           # in `s`: the two halves of its values, members x (1 + rule count) words each, then a word a
                             # member: 1 when its last trial ran the program
comptime DQ_LATIN = 15       # the first population: 1 Latin hypercube, 0 uniform
comptime DQ_LEN = 16
# ---- its floats, the first words of `a`
comptime DF_MUTATE_LO = 0
comptime DF_MUTATE_SPAN = 1
comptime DF_CROSS = 2
comptime DF_TOL = 3
comptime DF_ATOL = 4
comptime DF_LEN = 5
# ---- the state, the first words of `s`
comptime DS_STEP = 0     # the populations scored: the last one is half (step - 1) mod 2
comptime DS_DONE = 1     # 1: converged
comptime DS_BEST = 2
comptime DS_SCALE = 3
comptime DS_MEAN = 4
comptime DS_INFINITE = 5  # 1: a member's value is not finite
comptime DS_NFEV = 6      # the evaluations, in units of 1 (their sum is the caller's without constraints)
comptime DS_LEAD = 7      # updating='immediate' of a program that calls the library: the best member so far (lane w1264)
comptime DS_PARTS = 8     # the chunks' words
comptime DE_PART = 6      # one chunk's: sum, infinite, best member, its violation, its value, evaluations
comptime DS_LEN = DS_PARTS + DE_CHUNKS * DE_PART


@always_inline
def _below(w: UInt32, count: Int) -> Int:
    """An integer of [0, count) from one word: the high word of w count."""
    return Int((UInt64(w) * UInt64(count)) >> UInt64(32))


@always_inline
def _nearest(x: Float32) -> Float32:
    """x rounded to an integer, ties to even (|x| under 2^22; a larger float32 of a bounded integer is one already)."""
    if not (opt_abs(x) < Float32(4194304)):
        return x
    return _nd_sub(_nd_add(x, Float32(12582912)), Float32(12582912))


@always_inline
def de_scratch(n: Int, slots: Int, rules: Int, rule_slots: Int) -> Int:
    """One member's scratch: its trial (n), its x (n), the partners (2 lists of 6), the rules' values, the larger
    program's, then (de_walk_unit) a trial's value and violations."""
    return 2 * n + 2 * (DE_PARTNERS + 1) + rules + 2 * max(slots, rule_slots) + 1 + rules


@always_inline
def de_position(u: PF, a: PF, q: PI, x: PF):
    """E1."""
    var n = Int(q[unsafe_offset=DQ_N])
    var lo = a.unsafe_offset(Int(q[unsafe_offset=DQ_LIMITS]))
    for j in range(n):  # small-loop(over the variables)
        var width = _nd_sub(lo[unsafe_offset=n + j], lo[unsafe_offset=j])
        var v = lo[unsafe_offset=j]
        if lo[unsafe_offset=2 * n + j] != Float32(0):
            # every integer of the bounds has a cell one unit wide
            v = _nearest(_nd_add(_nd_sub(lo[unsafe_offset=j], Float32(0.5)), _nd_mul(u[unsafe_offset=j], _nd_add(width, Float32(1)))))
        else:
            v = _nd_add(lo[unsafe_offset=j], _nd_mul(u[unsafe_offset=j], width))
        x[unsafe_offset=j] = opt_clamp(v, lo[unsafe_offset=j], lo[unsafe_offset=n + j])


@always_inline
def de_violations(c: PF, a: PF, q: PI, e: PF) -> Float32:
    """How far the constraint's values c lie outside its limits, into e's words behind the first; their sum."""
    var rules = Int(q[unsafe_offset=DQ_RULE_COUNT])
    var limits = a.unsafe_offset(Int(q[unsafe_offset=DQ_RULE_LIMITS]))
    var total = Float32(0)
    for k in range(rules):  # small-loop(over the rules)
        var under = _nd_sub(limits[unsafe_offset=k], c[unsafe_offset=k])
        var over = _nd_sub(c[unsafe_offset=k], limits[unsafe_offset=rules + k])
        var v = (under if under > Float32(0) else Float32(0))
        v = _nd_add(v, over if over > Float32(0) else Float32(0))
        if opt_is_nan(c[unsafe_offset=k]):
            v = _nd_inf()
        e[unsafe_offset=1 + k] = v
        total = _nd_add(total, v)
    return total


@always_inline
def de_worth(f: Float32) -> Float32:
    """E2."""
    return _nd_inf() if opt_is_nan(f) else f


@always_inline
def _score(u: PF, a: PF, q: PI, x: PF, own: PF, e: PF) -> Bool:
    """The value of a member (inf when it breaks a rule) and its violations into e; whether the program ran. (Of a function or a
    constraint that calls the library, lane w1264: optimize/many_asked_cells.mojo `_ask_value`.)"""
    var rules = Int(q[unsafe_offset=DQ_RULE_COUNT])
    de_position(u, a, q, x)
    if rules > 0:
        um_outputs(a.unsafe_offset(Int(q[unsafe_offset=DQ_RULES])), own.unsafe_offset(rules), x, own)
        if de_violations(own, a, q, e) > Float32(0):
            e[unsafe_offset=0] = _nd_inf()
            return False
    e[unsafe_offset=0] = de_worth(um_value(a.unsafe_offset(Int(q[unsafe_offset=DQ_PLAN])), own.unsafe_offset(rules), x))
    return True


@always_inline
def _violation(e: PF, rules: Int) -> Float32:
    var total = Float32(0)
    for k in range(rules):  # small-loop(over the rules)
        total = _nd_add(total, e[unsafe_offset=1 + k])
    return total


@always_inline
def _stream(q: PI, high: UInt32, low: UInt32) -> RandStream:
    return rs_stream_words(UInt32(q[unsafe_offset=DQ_SEED_LO].cast[DType.uint32]()), UInt32(q[unsafe_offset=DQ_SEED_HI].cast[DType.uint32]()), low,
                           high)


@always_inline
def de_place_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Word t of the first population: member t // n, variable j. scipy's Latin hypercube, one member in each of the
    `members` equal cells of every variable, or a uniform draw."""
    var n = Int(q[unsafe_offset=DQ_N])
    var members = Int(q[unsafe_offset=DQ_MEMBERS])
    var i = t // n
    var j = t - i * n
    var u = rs_unit(rs_u32_at(_stream(q, DE_INIT_STREAM, UInt32(2 * j)), UInt64(i)))
    if q[unsafe_offset=DQ_LATIN] != Int32(0):
        var cell = rs_permutation_at(_stream(q, DE_INIT_STREAM, UInt32(2 * j + 1)), UInt64(members), UInt64(i))
        u = _nd_div(_nd_add(Float32(Int(cell)), u), Float32(members))
    s[unsafe_offset=Int(q[unsafe_offset=DQ_X]) + t] = u


@always_inline
def de_score_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Member t of the first population."""
    var n = Int(q[unsafe_offset=DQ_N])
    var row = 1 + Int(q[unsafe_offset=DQ_RULE_COUNT])
    var E = s.unsafe_offset(Int(q[unsafe_offset=DQ_E]))
    var ran = _score(s.unsafe_offset(Int(q[unsafe_offset=DQ_X])).unsafe_offset(t * n), a, q, ws.unsafe_offset(n), ws.unsafe_offset(2 * n).unsafe_offset(2 * (DE_PARTNERS + 1)), E.unsafe_offset(t * row))
    E[unsafe_offset=2 * Int(q[unsafe_offset=DQ_MEMBERS]) * row + t] = Float32(1 if ran else 0)  # counted by the fold


@always_inline
def _partners(rand: RandStream, member: Int, members: Int, pick: PF, sorted: PF):
    """The partners of `member`: distinct members, none of them itself (a population of five has four: the fifth is the
    first again)."""
    sorted[unsafe_offset=0] = Float32(member)
    var held = 1
    for k in range(DE_PARTNERS):  # small-loop(the partners)
        if held >= members:
            pick[unsafe_offset=k] = pick[unsafe_offset=0]
            continue
        var r = _below(rs_u32_at(rand, UInt64(1 + k)), members - held)
        var at = 0
        while at < held and r >= Int(sorted[unsafe_offset=at]):  # small-loop(over the members already out, ascending)
            r += 1
            at += 1
        var i = held
        while i > at:  # small-loop(one insertion)
            sorted[unsafe_offset=i] = sorted[unsafe_offset=i - 1]
            i -= 1
        sorted[unsafe_offset=at] = Float32(r)
        pick[unsafe_offset=k] = Float32(r)
        held += 1


@always_inline
def _evolved(t: Int, a: PF, q: PI, s: PF, ws: PF, step: Int, X: PF, mine: PF, leader: Int, E2: PF,
             mut ran: Bool) -> Bool:
    """Member t's trial against the population X, whose best member is `leader` and whose values of member t are at
    `mine`: the trial in the first n words of ws, its value and violations at E2; whether scipy takes it."""
    var n = Int(q[unsafe_offset=DQ_N])
    de_trial_of(t, a, q, s, ws, step, X, leader)
    ran = _score(ws, a, q, ws.unsafe_offset(n), ws.unsafe_offset(2 * n).unsafe_offset(2 * (DE_PARTNERS + 1)), E2)
    return _taken(E2, mine, Int(q[unsafe_offset=DQ_RULE_COUNT]))


@always_inline
def de_trial_of(t: Int, a: PF, q: PI, s: PF, ws: PF, step: Int, X: PF, leader: Int):
    """Member t's trial vector against the population X, whose best member is `leader`, in the first n words of ws (after them
    n words and the partners' lists). Apart from its value, so that another objective than a program can give it (lane
    w810: x_prep/stats_fit_bounds.mojo, a sample's likelihood)."""
    var n = Int(q[unsafe_offset=DQ_N])
    var members = Int(q[unsafe_offset=DQ_MEMBERS])
    var trial = ws
    var pick = ws.unsafe_offset(2 * n)
    var rand = _stream(q, DE_STREAM + UInt32(step), UInt32(t))
    _partners(rand, t, members, pick, pick.unsafe_offset(DE_PARTNERS).unsafe_offset(1))
    var me = X.unsafe_offset(t * n)
    var best = X.unsafe_offset(leader * n)
    var r0 = X.unsafe_offset(Int(pick[unsafe_offset=0]) * n)
    var r1 = X.unsafe_offset(Int(pick[unsafe_offset=1]) * n)
    var r2 = X.unsafe_offset(Int(pick[unsafe_offset=2]) * n)
    var r3 = X.unsafe_offset(Int(pick[unsafe_offset=3]) * n)
    var r4 = X.unsafe_offset(Int(pick[unsafe_offset=4]) * n)
    var strategy = Int(q[unsafe_offset=DQ_STRATEGY])
    var scale = s[unsafe_offset=DS_SCALE]
    var cross = a[unsafe_offset=DF_CROSS]
    var fill = _below(rs_u32_at(rand, UInt64(0)), n)
    var exponential = q[unsafe_offset=DQ_EXPONENTIAL] != Int32(0)
    var open_ = True
    var four = rs_block(rand, UInt64(2))  # words 8 to 11: the generator makes four at a time
    for i in range(n):  # small-loop(over the variables)
        # the exponential crossover walks from the fill point; the binomial one tests every variable
        if i > 0 and i & 3 == 0:
            four = rs_block(rand, UInt64((8 + i) >> 2))
        var u = rs_unit(rs_word(four, i & 3))
        var j = i
        var taken = u < cross
        if exponential:
            j = (fill + i) % n
            open_ = open_ and (i == 0 or taken)
            taken = open_
        else:
            taken = taken or i == fill
        if not taken:
            trial[unsafe_offset=j] = me[unsafe_offset=j]
            continue
        var b = best[unsafe_offset=j]
        var d = _nd_sub(r0[unsafe_offset=j], r1[unsafe_offset=j])
        if strategy == DE_RAND1:
            b = r0[unsafe_offset=j]
            d = _nd_sub(r1[unsafe_offset=j], r2[unsafe_offset=j])
        elif strategy == DE_RANDTOBEST1:
            b = _nd_add(r0[unsafe_offset=j], _nd_mul(scale, _nd_sub(best[unsafe_offset=j], r0[unsafe_offset=j])))
            d = _nd_sub(r1[unsafe_offset=j], r2[unsafe_offset=j])
        elif strategy == DE_CURRENTTOBEST1:
            b = me[unsafe_offset=j]
            d = _nd_sub(_nd_add(_nd_sub(best[unsafe_offset=j], me[unsafe_offset=j]), r0[unsafe_offset=j]), r1[unsafe_offset=j])
        elif strategy == DE_BEST2:
            d = _nd_sub(_nd_sub(_nd_add(r0[unsafe_offset=j], r1[unsafe_offset=j]), r2[unsafe_offset=j]), r3[unsafe_offset=j])
        elif strategy == DE_RAND2:
            b = r0[unsafe_offset=j]
            d = _nd_sub(_nd_sub(_nd_add(r1[unsafe_offset=j], r2[unsafe_offset=j]), r3[unsafe_offset=j]), r4[unsafe_offset=j])
        var v = _nd_add(b, _nd_mul(scale, d))
        if not (v >= Float32(0) and v <= Float32(1)):
            v = rs_unit(rs_u32_at(rand, UInt64(8 + n + j)))
        trial[unsafe_offset=j] = v


@always_inline
def _taken(e: PF, mine: PF, rules: Int) -> Bool:
    """scipy's `_accept_trial` of the words e against `mine`."""
    if _violation(e, rules) > Float32(0):
        var lower = True  # every violation at most the member's (the rule for a trial that breaks one)
        for k in range(rules):  # small-loop(over the rules)
            lower = lower and e[unsafe_offset=1 + k] <= mine[unsafe_offset=1 + k]
        return lower
    return _violation(mine, rules) > Float32(0) or e[unsafe_offset=0] <= mine[unsafe_offset=0]


@always_inline
def de_trial_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Member t of the next population (module note), updating='deferred'."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var n = Int(q[unsafe_offset=DQ_N])
    var members = Int(q[unsafe_offset=DQ_MEMBERS])
    var row = 1 + Int(q[unsafe_offset=DQ_RULE_COUNT])
    var step = Int(s[unsafe_offset=DS_STEP])
    var old = (step - 1) & 1
    var X = s.unsafe_offset(Int(q[unsafe_offset=DQ_X])).unsafe_offset(old * members * n)
    var mine = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset((old * members + t) * row)
    var me = X.unsafe_offset(t * n)
    var trial = ws
    var X2 = s.unsafe_offset(Int(q[unsafe_offset=DQ_X])).unsafe_offset(((1 - old) * members + t) * n)
    var E2 = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset(((1 - old) * members + t) * row)
    var ran = False
    var accept = _evolved(t, a, q, s, ws, step, X, mine, Int(s[unsafe_offset=DS_BEST]), E2, ran)
    if not accept:
        for k in range(row):  # small-loop(over the member's words)
            E2[unsafe_offset=k] = mine[unsafe_offset=k]
    for j in range(n):  # small-loop(over the variables)
        X2[unsafe_offset=j] = trial[unsafe_offset=j] if accept else me[unsafe_offset=j]
    s[unsafe_offset=Int(q[unsafe_offset=DQ_E]) + 2 * members * row + t] = Float32(1 if ran else 0)  # counted by the fold


@always_inline
def de_walk_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The whole next population, updating='immediate': one unit, since every member's trial reads the members and the
    best one as the trials before it in the same generation left them."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var n = Int(q[unsafe_offset=DQ_N])
    var members = Int(q[unsafe_offset=DQ_MEMBERS])
    var rules = Int(q[unsafe_offset=DQ_RULE_COUNT])
    var row = 1 + rules
    var step = Int(s[unsafe_offset=DS_STEP])
    var old = (step - 1) & 1
    var X = s.unsafe_offset(Int(q[unsafe_offset=DQ_X])).unsafe_offset((1 - old) * members * n)
    var E = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset((1 - old) * members * row)
    var ran_at = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset(2 * members * row)
    var from_x = s.unsafe_offset(Int(q[unsafe_offset=DQ_X])).unsafe_offset(old * members * n)
    var from_e = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset(old * members * row)
    for k in range(members * n):  # native data loop (over the population)
        X[unsafe_offset=k] = from_x[unsafe_offset=k]
    for k in range(members * row):  # native data loop (over its values)
        E[unsafe_offset=k] = from_e[unsafe_offset=k]
    var fresh = ws.unsafe_offset(de_scratch(n, Int(q[unsafe_offset=DQ_SLOTS]), rules, Int(q[unsafe_offset=DQ_RULE_SLOTS]))).unsafe_offset(-Int(row))
    var leader = Int(s[unsafe_offset=DS_BEST])
    for i in range(members):  # native data loop (over the members: each trial reads the ones before it)
        var ran = False
        if _evolved(i, a, q, s, ws, step, X, E.unsafe_offset(i * row), leader, fresh, ran):
            for j in range(n):  # small-loop(over the variables)
                X[unsafe_offset=i * n + j] = ws[unsafe_offset=j]
            for k in range(row):  # small-loop(over the member's words)
                E[unsafe_offset=i * row + k] = fresh[unsafe_offset=k]
            if i != leader and _taken(fresh, E.unsafe_offset(leader * row), rules):
                leader = i
        ran_at[unsafe_offset=i] = Float32(1 if ran else 0)  # counted by the fold


@always_inline
def _chunk(t: Int, members: Int, mut first: Int, mut last: Int):
    """Chunk t's members: DE_CHUNKS chunks of equal length, the last ones short or empty."""
    var size = (members + DE_CHUNKS - 1) // DE_CHUNKS
    first = min(t * size, members)
    last = min(first + size, members)


@always_inline
def de_fold_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Chunk t of the population just scored: sum, best (E3) and evaluations."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var members = Int(q[unsafe_offset=DQ_MEMBERS])
    var rules = Int(q[unsafe_offset=DQ_RULE_COUNT])
    var row = 1 + rules
    var half = Int(s[unsafe_offset=DS_STEP]) & 1
    var E = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset(half * members * row)
    var ran = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset(2 * members * row)
    var first = 0
    var last = 0
    _chunk(t, members, first, last)
    var part = s.unsafe_offset(DS_PARTS).unsafe_offset(t * DE_PART)
    var total = Float32(0)
    var infinite = Float32(0)
    var best = -1
    var least_v = _nd_inf()
    var least = _nd_inf()
    var count = Float32(0)
    for i in range(first, last):  # native data loop (one chunk's members)
        var e = E[unsafe_offset=i * row]
        if not (opt_abs(e) < _nd_inf()):
            infinite = Float32(1)
        else:
            total = _nd_add(total, e)
        var v = _violation(E.unsafe_offset(i * row), rules)
        if best < 0 or v < least_v or (v == least_v and e < least):
            best = i
            least_v = v
            least = e
        count = _nd_add(count, ran[unsafe_offset=i])
    part[unsafe_offset=0] = total
    part[unsafe_offset=1] = infinite
    part[unsafe_offset=2] = Float32(best)
    part[unsafe_offset=3] = least_v
    part[unsafe_offset=4] = least
    part[unsafe_offset=5] = count


@always_inline
def de_mean_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The chunks put together."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var total = Float32(0)
    var infinite = Float32(0)
    var best = 0
    var least_v = _nd_inf()
    var least = _nd_inf()
    var count = s[unsafe_offset=DS_NFEV]
    for k in range(DE_CHUNKS):  # small-loop(the chunks, in order)
        var part = s.unsafe_offset(DS_PARTS).unsafe_offset(k * DE_PART)
        if part[unsafe_offset=2] < Float32(0):
            continue
        total = _nd_add(total, part[unsafe_offset=0])
        if part[unsafe_offset=1] != Float32(0):
            infinite = Float32(1)
        if k == 0 or part[unsafe_offset=3] < least_v or (part[unsafe_offset=3] == least_v and part[unsafe_offset=4] < least):
            best = Int(part[unsafe_offset=2])
            least_v = part[unsafe_offset=3]
            least = part[unsafe_offset=4]
        count = _nd_add(count, part[unsafe_offset=5])
    s[unsafe_offset=DS_MEAN] = _nd_div(total, Float32(Int(q[unsafe_offset=DQ_MEMBERS])))
    s[unsafe_offset=DS_INFINITE] = infinite
    s[unsafe_offset=DS_BEST] = Float32(best)
    s[unsafe_offset=DS_NFEV] = count


@always_inline
def de_spread_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Chunk t's sum of squared distances from the mean."""
    if s[unsafe_offset=DS_DONE] != Float32(0) or s[unsafe_offset=DS_INFINITE] != Float32(0):
        return
    var members = Int(q[unsafe_offset=DQ_MEMBERS])
    var row = 1 + Int(q[unsafe_offset=DQ_RULE_COUNT])
    var E = s.unsafe_offset(Int(q[unsafe_offset=DQ_E])).unsafe_offset((Int(s[unsafe_offset=DS_STEP]) & 1) * members * row)
    var first = 0
    var last = 0
    _chunk(t, members, first, last)
    var mean = s[unsafe_offset=DS_MEAN]
    var total = Float32(0)
    for i in range(first, last):  # native data loop (one chunk's members)
        var d = _nd_sub(E[unsafe_offset=i * row], mean)
        total = _nd_add(total, _nd_mul(d, d))
    s[unsafe_offset=DS_PARTS + t * DE_PART] = total


@always_inline
def de_judge_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """scipy's `converged` (std(E) <= atol + tol |mean(E)|) after a generation, and the next one's mutation factor."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var step = Int(s[unsafe_offset=DS_STEP])
    if step > 0 and s[unsafe_offset=DS_INFINITE] == Float32(0):
        var total = Float32(0)
        for k in range(DE_CHUNKS):  # small-loop(the chunks, in order)
            total = _nd_add(total, s[unsafe_offset=DS_PARTS + k * DE_PART])
        var spread = opt_sqrt(_nd_div(total, Float32(Int(q[unsafe_offset=DQ_MEMBERS]))))
        if spread <= _nd_add(a[unsafe_offset=DF_ATOL], _nd_mul(a[unsafe_offset=DF_TOL], opt_abs(s[unsafe_offset=DS_MEAN]))):
            s[unsafe_offset=DS_DONE] = Float32(1)
    s[unsafe_offset=DS_STEP] = Float32(step + 1)
    s[unsafe_offset=DS_SCALE] = rs_uniform_word(rs_u32_at(_stream(q, DE_STREAM + UInt32(step + 1), DE_DITHER), UInt64(0)),
                                  a[unsafe_offset=DF_MUTATE_LO], a[unsafe_offset=DF_MUTATE_SPAN])


@always_inline
def de_show_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Member t of the last population as a point (E1), into the other half's words: launched once, at the end."""
    var n = Int(q[unsafe_offset=DQ_N])
    var members = Int(q[unsafe_offset=DQ_MEMBERS])
    var last = (Int(s[unsafe_offset=DS_STEP]) - 1) & 1
    var X = s.unsafe_offset(Int(q[unsafe_offset=DQ_X]))
    de_position(X.unsafe_offset((last * members + t) * n), a, q, X.unsafe_offset(((1 - last) * members + t) * n))


# ---------------------------------------------------------------- brute

# ---- the call's ints; the axes (start, step: n words each) are the first words of `a`
comptime BQ_N = 0
comptime BQ_PLAN = 1
comptime BQ_TOTAL = 2
comptime BQ_COUNTS = 3   # the points of each axis, n words
# ---- `s`: the chunks' best (index, value), then the grid's values


@always_inline
def grid_point(t: Int, a: PF, q: PI, x: PF):
    """Point t of the grid (the last axis varies fastest)."""
    var n = Int(q[unsafe_offset=BQ_N])
    var left = t
    var j = n - 1
    while j >= 0:  # small-loop(over the axes, last first)
        var count = Int(q[unsafe_offset=BQ_COUNTS + j])
        var i = left % count
        left = left // count
        x[unsafe_offset=j] = _nd_add(a[unsafe_offset=j], _nd_mul(Float32(i), a[unsafe_offset=n + j]))
        j -= 1


@always_inline
def grid_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var n = Int(q[unsafe_offset=BQ_N])
    grid_point(t, a, q, ws)
    s[unsafe_offset=2 * DE_CHUNKS + t] = um_value(a.unsafe_offset(Int(q[unsafe_offset=BQ_PLAN])), ws.unsafe_offset(n), ws)


@always_inline
def grid_axis_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Word t of brute's `grid` (an axis a block of `total` words), after the values: launched with full_output."""
    var total = Int(q[unsafe_offset=BQ_TOTAL])
    var j = t // total
    grid_point(t - j * total, a, q, ws)
    s[unsafe_offset=2 * DE_CHUNKS + total + t] = ws[unsafe_offset=j]


@always_inline
def grid_fold_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Chunk t's smallest value and its first place (numpy's argmin: a NaN is smaller than every number)."""
    var first = 0
    var last = 0
    _chunk(t, Int(q[unsafe_offset=BQ_TOTAL]), first, last)
    var best = -1
    var least = Float32(0)
    for i in range(first, last):  # native data loop (one chunk's points)
        var f = s[unsafe_offset=2 * DE_CHUNKS + i]
        if best < 0 or f < least:
            best = i
            least = f
        if opt_is_nan(f):
            best = i
            least = f
            break
    s[unsafe_offset=2 * t] = Float32(best)
    s[unsafe_offset=2 * t + 1] = least


@always_inline
def grid_best_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The grid's best point where a session on a device keeps it (lane w1278): the chunks' folds in order, by the rule
    the entry reads them with on the host (optimize/global_fn_entry.mojo `brute_run`: the least value, the first of
    equals, a NaN before every number), and that point's n coordinates into s[t ..]: the unit's number is the place,
    one unit a call (`SearchRun.run`'s base). The same sums of the same words as the entry's own x."""
    var best = -1
    var least = Float32(0)
    for k in range(DE_CHUNKS):  # small-loop(the chunks, in order)
        var first = s[unsafe_offset=2 * k]
        if first < Float32(0):
            continue
        var f = s[unsafe_offset=2 * k + 1]
        if best < 0 or f < least or (opt_is_nan(f) and not opt_is_nan(least)):
            best = Int(first)
            least = f
    if best >= 0:
        grid_point(best, a, q, s.unsafe_offset(t))
