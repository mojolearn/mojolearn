# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MICRO-CLUSTERS OF A STREAM, BACKWARDS (lane w1419, 2027-01-01): the gradients in the rows, and in the record before them, of a number whose
gradients in the words of the record after them are given. Two functions, a launch each: the rows into the record again with a tape a row, then
the rows from the last to the first over that tape; and a third one for the micro-clusters that the rows that wait begin. And
`micro_told_pulled`, the gradients in the record of what micro_clusters tells of it, which the first two go on with.

WHAT IS HELD, being a decision: which micro-cluster a row went to, whether it was taken in or began one, which one went for it, which two were
joined, what a micro-cluster is (potential, outlier, none) and every time. WHAT IS LEFT is smooth (streaming/micro_cells.mojo `_joined_to`):

  a row taken in     with n, S and c the weight, the sum of squared distances and the centre before it (a DenStream's n and S faded first, by
                     `left`), p = 1 / (n + 1) and e = x - c:       n' = n + 1,   c' = c + p e,   S' = S + n p |e|^2
  two joined         with n1, S1, c1 the one that stays, n2, S2, c2 the other, p = n2 / (n1 + n2) and e = c2 - c1:
                                                                   n' = n1 + n2, c' = c1 + p e,  S' = S1 + S2 + n1 p |e|^2
  a row that begins  one: its centre is the row, its weight 1, its sum 0; what stood in its place is gone

So with N, Q and C the gradients in a micro-cluster's weight, sum and centre, from the last row to the first:

  the row began one  in x: C.  Then N = Q = C = 0 of that place; and where two were joined for it, with N', Q', C' those of the one that stays:
                     C2 = p C' + 2 Q' n1 p e,  C1 = (1 - p) C' - 2 Q' n1 p e,  Q1 = Q2 = Q',
                     N1 = N' - (C'.e) p / (n1 + n2) + Q' |e|^2 p^2,   N2 = N' + (C'.e) n1 / (n1 + n2)^2 + Q' |e|^2 (1 - p)^2
  the row was taken  in x: p C + 2 Q n p e.   C = (1 - p) C - 2 Q n p e,   N = (N - (C.e) p^2 + Q |e|^2 p^2) left,   Q = Q left

WHAT STANDS BEHIND THE MICRO-CLUSTERS (lane w1422). A CluStream's picture (time_gap) is a copy of them: behind the row it was taken at, its gradients
are added to theirs, and what the picture was before is gone. The rows that wait (n_samples_init = N): each is a word-for-word copy, so in x: the
gradient in its own words; and behind the last of them, where a micro-cluster began with n of them about their mean c, in each of these:
C / n + 2 Q (x - c), the micro-clusters having been free before.

A TAPE (MB_*) holds what a row's step cannot be read back from: what it did, where, the fading, and the words its micro-cluster, and the one that
took another in, held before it. THE STEPS ARE THE LEARNING'S OWN (`_clustream_row`, `_denstream_row`: one body): the tape is read off the record
before and after a row, so nothing is written into those steps and a call that takes no gradient pays nothing.

SERIAL, as the learning is. No allocation, no state outside the words."""
from core.d64_words import D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dfrom_int, dmul, dsqrt, dsub
from optimize.word_column import WordP
from streaming.micro_cells import (
    MK_CLUSTREAM, MT_FREE, MS_D, MS_GAP, MS_INIT, MS_KIND, MS_Q, MS_ROWS, MS_ROWS_HIGH, MU_BORN, MU_HEAD, MU_SPREAD, MU_STATE, MU_TIME, MU_TIMES, MU_WEIGHT,
    _clustream_row, _denstream_row, _fade, _waits, left_now, micro_words,
)
from streaming.words import TH_HEAD, place, put_place, put_rows_behind, rows_behind, whole

# ---- a row's tape: three plain integers, a float64, a plain integer, then the words of two micro-clusters
comptime MB_CODE = 0
comptime MB_PLACE = 1
comptime MB_JOINED = 2     # 1 + the micro-cluster that took another in before the row began in that one's place, 0 for none
comptime MB_LEFT = 3       # what fading left of the weight and the sum before the row was taken in; 1 of a CluStream
comptime MB_ROW = 4        # the rows the record had learned before it
comptime MB_HEAD = 5

comptime MC_TAKEN = 0
comptime MC_BEGUN = 1


def micro_tape_words(d: Int) -> Int:
    """The words of one row's tape."""
    return MB_HEAD + 2 * (MU_HEAD + d)


@always_inline
def micro_replayed(r: WordP, xs: WordP, first: Int, count: Int, tapes: WordP, before: WordP):
    """SC_MICRO_REPLAY. Rows first .. first + count - 1 into the record again, by the learning's own steps, and the tape of each. `before`: room for
    the record as it stands before a row."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var each = MU_HEAD + d
    var all = micro_words(d, q)
    var clustream = whole(r, MS_KIND) == MK_CLUSTREAM
    var behind = rows_behind(r, MS_ROWS, MS_ROWS_HIGH)
    var init = whole(r, MS_INIT)
    for i in range(count):  # the rows, in order
        var row = first + i
        var x = xs.unsafe_offset(row * d)
        var tape = tapes.unsafe_offset(row * (MB_HEAD + 2 * each))
        put_place(tape, MB_ROW, behind + i)
        if behind + i < init:
            _waits(r, x, d, q, behind + i)
            continue
        for k in range(all):  # the micro-clusters' words
            before[unsafe_offset=k] = r[unsafe_offset=k]
        var went = _clustream_row(r, x, d, q, behind + i) if clustream else _denstream_row(r, x, d, q, behind + i)
        var now = r.unsafe_offset(TH_HEAD + went * each)
        var was = before.unsafe_offset(TH_HEAD + went * each)
        # (a row that is taken in leaves a weight above 1: what fading left, and itself)
        var begun = deq(now[unsafe_offset=MU_WEIGHT], D64_ONE)
        put_place(tape, MB_CODE, MC_BEGUN if begun else MC_TAKEN)
        put_place(tape, MB_PLACE, went)
        var left = D64_ONE
        if not clustream and not begun:
            left = _fade(r, dsub(now[unsafe_offset=MU_TIME], was[unsafe_offset=MU_TIME]))
        tape[unsafe_offset=MB_LEFT] = left
        for k in range(each):  # what the micro-cluster held
            tape[unsafe_offset=MB_HEAD + k] = was[unsafe_offset=k]
        var joined = -1
        if clustream and begun:
            for j in range(q):  # the micro-clusters: the one that took another in has another weight
                var at = TH_HEAD + j * each + MU_WEIGHT
                if j != went and not deq(r[unsafe_offset=at], before[unsafe_offset=at]):
                    joined = j
        put_place(tape, MB_JOINED, joined + 1)
        if joined >= 0:
            for k in range(each):  # what that one held
                tape[unsafe_offset=MB_HEAD + each + k] = before[unsafe_offset=TH_HEAD + joined * each + k]
    put_rows_behind(r, MS_ROWS, MS_ROWS_HIGH, behind + count)


@always_inline
def micro_first_pulled(k: Int, r: WordP, bars: WordP):
    """SC_MICRO_FIRST_BACK. The gradients in micro-cluster k, which rows that waited began, to these rows' words (module note): a row is of one
    micro-cluster at most, so they are side by side."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var init = whole(r, MS_INIT)
    var each = MU_HEAD + d
    var rows = r.unsafe_offset(TH_HEAD + q * each)
    var in_rows = bars.unsafe_offset(TH_HEAD + q * each)
    var own = bars.unsafe_offset(TH_HEAD + k * each)
    var n = 0
    for j in range(init):  # the rows that waited
        if whole(rows, j * (d + 1)) == 1 + k:
            n += 1
    var spread = dmul(own[unsafe_offset=MU_SPREAD], D64_TWO)
    for f in range(d if n > 0 else 0):  # the features
        var sum = D64_ZERO
        for j in range(init):
            if whole(rows, j * (d + 1)) == 1 + k:
                sum = dadd(sum, rows[unsafe_offset=j * (d + 1) + 1 + f])
        var centre = ddiv(sum, dfrom_int(n))
        var share = ddiv(own[unsafe_offset=MU_HEAD + f], dfrom_int(n))
        for j in range(init):
            if whole(rows, j * (d + 1)) == 1 + k:
                var at = j * (d + 1) + 1 + f
                var turn = dmul(spread, dsub(rows[unsafe_offset=at], centre))
                in_rows[unsafe_offset=at] = dadd(in_rows[unsafe_offset=at], dadd(share, turn))
    for e in range(each):  # (the places were free before)
        own[unsafe_offset=e] = D64_ZERO


@always_inline
def micro_told_pulled(k: Int, w: WordP, centres: Int, weights: Int, radii: Int, bars: Int, strange: Int):
    """SC_MICRO_TELL_BACK. `micro_told` transposed, of micro-cluster k: from the gradients in what it told, runs of numbers at these places (0: not
    given), those in its words of the record, which stands first, to the record at `bars`. With n and S the weight and the sum it holds: a weight is
    n times what fading left, a radius r = sqrt(S / n) has dr/dS = 1 / (2 r n) and dr/dn = -r / (2 n). 1 to `strange` + k where the radius is 0 and
    has a gradient."""
    var d = whole(w, MS_D)
    var at = TH_HEAD + k * (MU_HEAD + d)
    var mu = w.unsafe_offset(at)
    var to = w.unsafe_offset(bars + at)
    put_place(w, strange + k, 0)
    for e in range(MU_HEAD + d):  # its words
        to[unsafe_offset=e] = D64_ZERO
    if whole(mu, MU_STATE) == MT_FREE:
        return
    for f in range(d if centres != 0 else 0):  # the features
        to[unsafe_offset=MU_HEAD + f] = w[unsafe_offset=centres + k * d + f]
    var in_weight = D64_ZERO
    if weights != 0:
        in_weight = dmul(w[unsafe_offset=weights + k], left_now(w, mu))
    if radii != 0 and not deq(w[unsafe_offset=radii + k], D64_ZERO):
        var g = w[unsafe_offset=radii + k]
        var n = mu[unsafe_offset=MU_WEIGHT]
        if deq(mu[unsafe_offset=MU_SPREAD], D64_ZERO):
            put_place(w, strange + k, 1)
            return
        var radius = dsqrt(ddiv(mu[unsafe_offset=MU_SPREAD], n))
        to[unsafe_offset=MU_SPREAD] = ddiv(g, dmul(D64_TWO, dmul(radius, n)))
        in_weight = dsub(in_weight, ddiv(dmul(g, radius), dmul(D64_TWO, n)))
    to[unsafe_offset=MU_WEIGHT] = in_weight


@always_inline
def micro_pulled(r: WordP, xs: WordP, first: Int, count: Int, tapes: WordP, bars: WordP, to: WordP):
    """SC_MICRO_BACK. Rows first + count - 1 down to first (module note). `bars`: the gradients in the record's words, laid out as the record; they
    stay in their words for the launch of the rows before, and behind the first row those in what has no gradient are 0. `to`: the gradients in
    the rows."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var each = MU_HEAD + d
    var gap = whole(r, MS_GAP)
    var init = whole(r, MS_INIT)
    for back in range(count):  # the rows, from the last to the first: each reads what the ones behind it left
        var row = first + count - 1 - back
        var tape = tapes.unsafe_offset(row * (MB_HEAD + 2 * each))
        var x = xs.unsafe_offset(row * d)
        var to_x = to.unsafe_offset(row * d)
        var learned = place(tape, MB_ROW)
        if gap > 0 and (learned + 1) % gap == 0:
            for k in range(q * each):  # the picture's words
                bars[unsafe_offset=TH_HEAD + k] = dadd(bars[unsafe_offset=TH_HEAD + k], bars[unsafe_offset=TH_HEAD + q * each + k])
                bars[unsafe_offset=TH_HEAD + q * each + k] = D64_ZERO
        if learned < init:
            # (behind the last of them the driver asked `micro_first_pulled`)
            var waited = bars.unsafe_offset(TH_HEAD + q * each + learned * (d + 1))
            for f in range(d):  # the features
                to_x[unsafe_offset=f] = waited[unsafe_offset=1 + f]
                waited[unsafe_offset=1 + f] = D64_ZERO
            continue
        var own = bars.unsafe_offset(TH_HEAD + place(tape, MB_PLACE) * each)
        var was = tape.unsafe_offset(MB_HEAD)
        if place(tape, MB_CODE) == MC_BEGUN:
            for f in range(d):  # the features: the row is the centre, and what stood there is gone
                to_x[unsafe_offset=f] = own[unsafe_offset=MU_HEAD + f]
                own[unsafe_offset=MU_HEAD + f] = D64_ZERO
            own[unsafe_offset=MU_WEIGHT] = D64_ZERO
            own[unsafe_offset=MU_SPREAD] = D64_ZERO
            var joined = place(tape, MB_JOINED) - 1
            if joined >= 0:
                # two were joined for it: `stays` took in the one that stood at the row's place
                var its = bars.unsafe_offset(TH_HEAD + joined * each)
                var stays = tape.unsafe_offset(MB_HEAD + each)
                var n1 = stays[unsafe_offset=MU_WEIGHT]
                var n2 = was[unsafe_offset=MU_WEIGHT]
                var both = dadd(n1, n2)
                var share = ddiv(n2, both)
                var rest = dsub(D64_ONE, share)
                var in_weight = its[unsafe_offset=MU_WEIGHT]
                var in_spread = its[unsafe_offset=MU_SPREAD]
                var pull = dmul(dmul(in_spread, dmul(n1, share)), D64_TWO)
                var apart = D64_ZERO
                var dot = D64_ZERO
                for f in range(d):  # the features
                    var e = dsub(was[unsafe_offset=MU_HEAD + f], stays[unsafe_offset=MU_HEAD + f])
                    var in_centre = its[unsafe_offset=MU_HEAD + f]
                    apart = dadd(apart, dmul(e, e))
                    dot = dadd(dot, dmul(in_centre, e))
                    var turn = dmul(pull, e)
                    own[unsafe_offset=MU_HEAD + f] = dadd(dmul(share, in_centre), turn)
                    its[unsafe_offset=MU_HEAD + f] = dsub(dmul(rest, in_centre), turn)
                var wide = dmul(in_spread, apart)
                own[unsafe_offset=MU_SPREAD] = in_spread
                own[unsafe_offset=MU_WEIGHT] = dadd(dadd(in_weight, ddiv(dmul(dot, n1), dmul(both, both))), dmul(wide, dmul(rest, rest)))
                its[unsafe_offset=MU_WEIGHT] = dadd(dsub(in_weight, ddiv(dmul(dot, share), both)), dmul(wide, dmul(share, share)))
        else:
            # the row was taken in: n what fading left of the weight
            var left = tape[unsafe_offset=MB_LEFT]
            var n = dmul(was[unsafe_offset=MU_WEIGHT], left)
            var part = ddiv(D64_ONE, dadd(n, D64_ONE))
            var kept = dsub(D64_ONE, part)
            var in_n = own[unsafe_offset=MU_WEIGHT]
            var in_s = own[unsafe_offset=MU_SPREAD]
            var twice = dmul(dmul(in_s, dmul(n, part)), D64_TWO)
            var far = D64_ZERO
            var along = D64_ZERO
            for f in range(d):  # the features
                var off = dsub(x[unsafe_offset=f], was[unsafe_offset=MU_HEAD + f])
                var in_c = own[unsafe_offset=MU_HEAD + f]
                far = dadd(far, dmul(off, off))
                along = dadd(along, dmul(in_c, off))
                var turned = dmul(twice, off)
                to_x[unsafe_offset=f] = dadd(dmul(part, in_c), turned)
                own[unsafe_offset=MU_HEAD + f] = dsub(dmul(kept, in_c), turned)
            var square = dmul(part, part)
            own[unsafe_offset=MU_WEIGHT] = dmul(dadd(dsub(in_n, dmul(along, square)), dmul(dmul(in_s, far), square)), left)
            own[unsafe_offset=MU_SPREAD] = dmul(in_s, left)
    if first == 0:
        # behind the first row: the settings, the kinds and the times are held
        for k in range(TH_HEAD):  # the settings
            bars[unsafe_offset=k] = D64_ZERO
        for j in range(init):  # where the rows that waited went
            bars[unsafe_offset=TH_HEAD + q * each + j * (d + 1)] = D64_ZERO
        for j in range(2 * q if gap > 0 else q):  # the micro-clusters, and those of the picture
            var at = TH_HEAD + j * each
            bars[unsafe_offset=at + MU_STATE] = D64_ZERO
            bars[unsafe_offset=at + MU_TIME] = D64_ZERO
            bars[unsafe_offset=at + MU_TIMES] = D64_ZERO
            bars[unsafe_offset=at + MU_BORN] = D64_ZERO
