# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLS OF THE MATRIX PROFILE over tsml/profile_cells.mojo: the profile of a series or of one against another, the distance profile of
one window, motifs and discords.

MOTIFS are found one after another: the window of the least profile value that is left, every window within the distance asked of it, each
at least the exclusion zone from the ones before, and then the profile without all of these. The picks of one motif are queued _PICKS at a
time with no wait between them; the host reads their places once a batch, to know whether there are more.

CARE: once per call; three launches a pick. No state."""
from formats.list_words import OK_FILL_INTS, OK_WITH, OW_ONE, OW_SUB
from tsml.request import (
    Answers, Request, TA_X, TA_Y, TF_FIRST, TF_POWER, TF_RATE, TF_SECOND, TP_COUNT, TP_GIVEN, TP_GIVEN2, TP_LEAST, TP_LESS_MEANS,
    TP_LIMIT, TP_NORMALIZED, TP_SIZE,
)
from std.math import isinf
from tsml.run import TsRun
from tsml.profile_cells import NO_NEIGHBOUR, NO_PLACE
from tsml.words import (
    MP_ROWS, PQ_A, PQ_B, PQ_IA, PQ_IB, PQ_LEFT, PQ_LEFT_AT, PQ_M, PQ_MA, PQ_MB, PQ_NA, PQ_NB, PQ_POWER, PQ_RIGHT, PQ_RIGHT_AT, PQ_WORDS, PQ_ZONE,
    SH_RUN, TK_KM_LENGTH, TK_MP_BEST, TK_MP_BLANK, TK_MP_DISTANCE, TK_MP_END, TK_MP_LIMIT, TK_MP_PICK, TK_MP_STATS, TK_MP_TAKE, TK_MP_WHERE,
)

#: the products of one launch, about: a launch a screen's driver lets end
comptime _WORK = 1 << 31
#: the picks queued between two looks
comptime _PICKS = 16


struct _Line(ImplicitlyCopyable, Movable):
    """A series less a number, its windows of m times, their means and inverse deviations."""
    var at: Int
    var times: Int
    var windows: Int
    var means: Int
    var overs: Int

    def __init__(out self, at: Int, times: Int, windows: Int, means: Int, overs: Int):
        self.at = at
        self.times = times
        self.windows = windows
        self.means = means
        self.overs = overs


def _given(mut r: TsRun, q: Request, k: Int, name: String) raises -> _Line:
    var x = q.array(k)
    if not x.given() or x.rank() != 1 or x.count() < 1:
        raise q.refused(name + " is one list of numbers")
    var at = r.array(x)
    r.check(at, x.count())
    return _Line(at, x.count(), 0, 0, 0)


struct Form(ImplicitlyCopyable, Movable):
    """How two windows are compared: `raw` 0 less their means and over their deviations, 1 as they are by the sum of squares, 2 by any
    power; the word of the power and of its inverse after it."""
    var raw: Int
    var at: Int

    def __init__(out self, mut r: TsRun, q: Request) raises:
        var p = q.real(TF_POWER)
        if q.whole(TP_LESS_MEANS) != 0:
            if p != 2.0:
                raise q.refused("p is read with normalize=False: normalized windows are compared by the euclidean distance, got p = "
                                + String(p))
            self.raw = 0
        else:
            if not (p >= 1.0) or isinf(p):
                raise q.refused("p is a finite number of 1 or more, got " + String(p))
            self.raw = 1 if p == 2.0 else 2
        self.at = r.numbers([p, 1.0 / p])


def formed[KIND: Int, BITS: Int = 0](mut r: TsRun, form: Form, count: Int, work: Int, a0: Int, a1: Int = 0, a2: Int = 0, a3: Int = 0,
                                     a4: Int = 0, a5: Int = 0, a6: Int = 0) raises:
    """A step in the windows' own form (tsml/profile_cells.mojo `raw_of`)."""
    if form.raw == 0:
        r.step[KIND, BITS](count, work, a0, a1, a2, a3, a4, a5, a6)
    elif form.raw == 1:
        r.step[KIND, BITS + 2](count, work, a0, a1, a2, a3, a4, a5, a6)
    else:
        r.step[KIND, BITS + 4](count, 50 * work, a0, a1, a2, a3, a4, a5, a6)


def _windowed(mut r: TsRun, q: Request, x: _Line, m: Int, off: Int, name: String) raises -> _Line:
    """The windows of x less the number at word `off`: what is taken off both sides changes no distance, and leaves the products small."""
    if m < 3:
        raise q.refused("a window has at least 3 times, got " + String(m))
    if m > x.times:
        raise q.refused("a window of " + String(m) + " times is longer than " + name + ", which has " + String(x.times))
    var at = r.m.take_words(x.times)
    r.step[OK_WITH, OW_SUB + OW_ONE](x.times, x.times, x.at, off, at)
    var windows = x.times - m + 1
    var means = r.m.take_words(windows)
    var overs = r.m.take_words(windows)
    r.step[TK_MP_STATS](windows, 3 * windows * m, at, m, means, overs)
    return _Line(at, x.times, windows, means, overs)


def _middle(mut r: TsRun, x: _Line) raises -> Int:
    """A word with the series' mean."""
    var total = r.folded(x.at, x.times)
    var share = r.number(1.0 / Float64(x.times))
    return r.inner(total, share, 1)


def _zone(m: Int) -> Int:
    """A quarter of a window, rounded up: windows that near each other are one."""
    return (m + 3) // 4


def stump(q: Request) raises -> Int:
    var r = TsRun(1 << 12, 1 << 14)
    var first = _given(r, q, TA_X, String("T_A"))
    var itself = not q.array(TA_Y).given()
    if q.whole(TP_GIVEN) != 0 and (q.whole(TP_NORMALIZED) != 0) != itself:  # (ignore_trivial, where it was given)
        if itself:
            raise q.refused("ignore_trivial=False compares every window with itself: give T_B, or leave it out")
        raise q.refused("ignore_trivial=True leaves out the windows near each other of one series: with T_B it is False")
    var second = first
    if not itself:
        second = _given(r, q, TA_Y, String("T_B"))
    r.checked(String(q.who), String("the series"))
    var m = q.whole(TP_SIZE)
    var off = _middle(r, first)
    var a = _windowed(r, q, first, m, off, String("T_A"))
    var b = a if itself else _windowed(r, q, second, m, off, String("T_B"))
    var d = List[Int](length=PQ_WORDS, fill=0)
    d[PQ_A] = a.at
    d[PQ_NA] = a.windows
    d[PQ_MA] = a.means
    d[PQ_IA] = a.overs
    d[PQ_B] = b.at
    d[PQ_NB] = b.windows
    d[PQ_MB] = b.means
    d[PQ_IB] = b.overs
    d[PQ_M] = m
    d[PQ_ZONE] = _zone(m) + 1
    d[PQ_RIGHT] = r.filled_ints(2 * a.windows, NO_NEIGHBOUR)
    d[PQ_LEFT] = d[PQ_RIGHT] + a.windows
    d[PQ_RIGHT_AT] = r.filled_ints(2 * a.windows, NO_PLACE)
    d[PQ_LEFT_AT] = d[PQ_RIGHT_AT] + a.windows
    var form = Form(r, q)
    d[PQ_POWER] = form.at
    var s = r.table(d)
    var low = d[PQ_ZONE] if itself else 1 - a.windows
    var diagonals = b.windows - low
    if diagonals > 0:
        var blocks = (a.windows + MP_ROWS - 1) // MP_ROWS
        var items = blocks * diagonals
        var work = 2 * m + 8 * MP_ROWS
        var most = max(1, min(items, _WORK // work))
        for pass_ in range(2):  # small-loop(the least, then where it is)
            for at in range(0, items, most):  # driver-loop: over the launches' ranges
                var count = min(most, items - at)
                if pass_ == 0:
                    if itself:
                        formed[TK_MP_BEST, 1](r, form, count, count * work, s, at, low, diagonals)
                    else:
                        formed[TK_MP_BEST](r, form, count, count * work, s, at, low, diagonals)
                elif itself:
                    formed[TK_MP_WHERE, 1](r, form, count, count * work, s, at, low, diagonals)
                else:
                    formed[TK_MP_WHERE](r, form, count, count * work, s, at, low, diagonals)
    var profile = r.m.take_words(a.windows)
    var places = r.m.take_ints(3 * a.windows)
    formed[TK_MP_END](r, form, a.windows, 20 * a.windows, s, profile, places, places + a.windows, places + 2 * a.windows)
    var answers = Answers(r.lent)
    var shape: List[Int] = [a.windows]
    answers.put(r, String("P"), shape, profile)
    answers.put_whole(r, String("I"), shape, places)
    if not itself:  # (of two series no neighbour is before or after)
        r.step[OK_FILL_INTS](2 * a.windows, 2 * a.windows, places + a.windows, -1)
    answers.put_whole(r, String("left_I"), shape, places + a.windows)
    answers.put_whole(r, String("right_I"), shape, places + 2 * a.windows)
    return answers.mint(r)


def mass(q: Request) raises -> Int:
    var r = TsRun(1 << 12, 1 << 14)
    var given = _given(r, q, TA_X, String("Q"))
    var series = _given(r, q, TA_Y, String("T"))
    r.checked(String(q.who), String("the series"))
    var m = given.times
    var off = _middle(r, series)
    var t = _windowed(r, q, series, m, off, String("T"))
    var query = _windowed(r, q, given, m, off, String("Q"))
    var form = Form(r, q)
    var own = form.at
    if form.raw == 0:
        own = r.m.take_words(2)
        r.copied(query.means, own, 1)
        r.copied(query.overs, own + 1, 1)
    var made = r.m.take_words(t.windows)
    formed[TK_MP_DISTANCE](r, form, t.windows, 2 * t.windows * m, query.at, m, t.at, t.means, t.overs, own, made)
    var answers = Answers(r.lent)
    answers.put(r, String("distance_profile"), [t.windows], made)
    return answers.mint(r)


def _picked[MOST: Bool](mut r: TsRun, numbers: Int, count: Int, limit: Int, zone: Int, value: Int, place: Int) raises:
    """The least (`MOST`: the greatest) finite of the numbers to word `value` and its place to int `place`, and what is within the zone of it
    taken out."""
    var held = r.mark()
    var runs = (count + SH_RUN - 1) // SH_RUN
    var best = r.m.take_words(runs)
    var where_ = r.m.take_ints(runs)
    comptime BITS = 1 if MOST else 0
    r.step[TK_MP_PICK, BITS](runs, count, numbers, count, best, where_)
    r.step[TK_MP_TAKE, BITS](1, runs, best, runs, where_, limit, value, place)
    r.step[TK_MP_BLANK](count, count, numbers, zone, place)
    r.back(held)


def _limit(mut r: TsRun, numbers: Int, count: Int, more: Int) raises -> Int:
    """A word with max(mean - 2 deviations, least) of the finite numbers, plus the word `more`."""
    var made = r.m.take_words(3)
    var held = r.mark()
    var runs = (count + SH_RUN - 1) // SH_RUN
    var parts = r.m.take_words(3 * runs)
    r.step[TK_MP_LIMIT](runs, 3 * count, numbers, count, parts, made)
    r.step[TK_MP_LIMIT, 1](1, 3 * runs, numbers, count, parts, made)
    r.step[TK_MP_LIMIT, 2](runs, 3 * count, numbers, count, parts, made)
    r.step[TK_MP_LIMIT, 3](1, runs, numbers, count, parts, made, more)
    r.back(held)
    return made


def motifs(q: Request) raises -> Int:
    var r = TsRun(1 << 12, 1 << 14)
    var series = _given(r, q, TA_X, String("T"))
    var given = q.array(TA_Y)
    if not given.given() or given.rank() != 1 or given.count() < 1 or given.count() > series.times - 2:
        raise q.refused("P is T's matrix profile, one number for each of its windows")
    r.checked(String(q.who), String("T"))
    var windows = given.count()
    var m = series.times - windows + 1
    var profile = r.array(given)  # (a window without a neighbour is at infinity)
    var most = q.at_least(TP_COUNT, String("max_motifs"), 1)
    var wide = q.at_least(TP_LIMIT, String("max_matches"), 1)
    var least = q.at_least(TP_LEAST, String("min_neighbors"), 1)
    var t = _windowed(r, q, series, m, _middle(r, series), String("T"))
    var atol = q.real(TF_RATE)  # (float 4 is atol here: what a match may be past max_distance)
    if not (atol >= 0.0):
        raise q.refused("atol is at least 0, got " + String(atol))
    var more = r.number(atol)
    var nothing = r.number(0.0)
    var cutoff = r.number(q.real(TF_SECOND)) if q.whole(TP_GIVEN2) != 0 else _limit(r, profile, windows, nothing)
    var fixed = r.number(q.real(TF_FIRST) + atol) if q.whole(TP_GIVEN) != 0 else -1
    var zone = _zone(m)
    var values = r.filled(most * wide, 0.0)
    var places = r.filled_ints(most * wide, -1)
    var found = 0
    var columns = 1
    var form = Form(r, q)
    var own = r.m.take_words(2) if form.raw == 0 else form.at
    var apart = r.m.take_words(windows)
    var value = r.m.take_words(_PICKS)
    var place = r.m.take_ints(_PICKS + 1)
    var held = r.mark()
    while found < most:  # driver-loop: over the motifs
        r.back(held)
        _picked[False](r, profile, windows, cutoff, zone, value, place + _PICKS)
        var candidate = r.read_ints(place + _PICKS, 1)[0]
        if candidate < 0:
            break
        if form.raw == 0:
            r.copied(t.means + candidate, own, 1)
            r.copied(t.overs + candidate, own + 1, 1)
        formed[TK_MP_DISTANCE](r, form, windows, 2 * windows * m, t.at + candidate, m, t.at, t.means, t.overs, own, apart)
        var limit = fixed if fixed >= 0 else _limit(r, apart, windows, more)
        var matches = 0
        while True:  # driver-loop: over the batches of picks
            for j in range(_PICKS):  # driver-loop: over the picks of a batch
                _picked[False](r, apart, windows, limit, zone, value + j, place + j)
                r.step[TK_MP_BLANK](windows, windows, profile, zone, place + j)
            var taken = r.read_ints(place, _PICKS)
            var here = 0
            while here < _PICKS and taken[here] >= 0:  # small-loop(the picks that are some)
                here += 1
            var kept = min(here, wide - matches)
            if kept > 0:
                r.copied(value, values + found * wide + matches, kept)
                _ints_copied(r, place, places + found * wide + matches, kept)
            matches += here
            if here < _PICKS:
                break
        if matches > least:
            columns = max(columns, min(matches, wide))
            found += 1
        else:
            r.step[OK_FILL_INTS](wide, wide, places + found * wide, -1)
    var answers = Answers(r.lent)
    # (a motif of fewer matches ends in places -1, whose distances are NaN)
    var shown = r.m.take_words(max(found * columns, 1))
    var named = r.m.take_ints(max(found * columns, 1))
    for k in range(found):  # driver-loop: over the motifs
        r.copied(values + k * wide, shown + k * columns, columns)
        _ints_copied(r, places + k * wide, named + k * columns, columns)
    r.step[TK_MP_TAKE, 2](found * columns, found * columns, shown, 0, named)
    answers.put(r, String("motif_distances"), [found, columns], shown)
    answers.put_whole(r, String("motif_indices"), [found, columns], named)
    return answers.mint(r)


def _ints_copied(mut r: TsRun, at: Int, to: Int, count: Int) raises:
    r.step[TK_KM_LENGTH, 1](count, count, at, to)


def discords(q: Request) raises -> Int:
    var r = TsRun(1 << 12, 1 << 14)
    var given = q.array(TA_X)
    if not given.given() or given.rank() != 1 or given.count() < 1:
        raise q.refused("P is a matrix profile, one list of numbers")
    var count = given.count()
    var profile = r.array(given)  # (a window without a neighbour is at infinity, and is no discord)
    var k = q.at_least(TP_COUNT, String("k"), 1)
    var zone = _zone(q.at_least(TP_SIZE, String("m"), 1))
    var values = r.m.take_words(k)
    var places = r.m.take_ints(k)
    for j in range(k):  # driver-loop: over the discords
        _picked[True](r, profile, count, values, zone, values + j, places + j)
    var taken = r.read_ints(places, k)
    var found = 0
    while found < k and taken[found] >= 0:  # small-loop(the discords found)
        found += 1
    var answers = Answers(r.lent)
    answers.put(r, String("distances"), [found], values)
    answers.put_whole(r, String("indices"), [found], places)
    return answers.mint(r)
