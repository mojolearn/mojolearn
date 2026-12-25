# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHICH PEAKS ARE KEPT (lane w842, 2026-12-24): find_peaks' distance rule and find_peaks_cwt's ridge lines, one function an
element of a step, called by the host's tasks and by the kernels of signal/design_run.mojo over one run of 64-bit words, so
every column makes the same words. Before, both were loops of the host.

THE DISTANCE RULE (PK_APART). SciPy's: from the highest peak down, a peak still kept drops every one nearer than the distance.
Of two peaks of one height the later counts as the higher, so the peaks have one order and the rule has one answer: a peak is
kept when no higher one near it is. That is decided in rounds. A peak with no undecided higher one near it is kept; one near a
kept peak is dropped. Element e decides what it can among its APART_RUN peaks, one after another until nothing changes, and
reads the others as the round before left them; the highest undecided peak of all is always decided, so the rounds end, and
in whatever order the decisions fall they are the same ones.
  The words: `count` places, `count` heights, two arrays of `count` states (a round reads one and writes the other), then a
  word a run: 0 while a peak of it is undecided, 1 once none is, 2 once both arrays say so.

THE RIDGE LINES. The rows of the transform are taken from the widest to the narrowest. A maximum of a row joins the line whose
last maximum is nearest, when that is within the row's reach (of two as near the older line), else begins one; a line that no
maximum joined for more rows than the gap allows ends. In a row every column is an element:
  PK_JOIN    whether the column is a maximum, and the line it joins: the columns out to the reach, both sides at once
  PK_GATHER  the line that stands at the column: the maxima that joined it, how many, the first and the last
  PK_SETTLE  the line that stands at the column for the next row
A line's number is (rows passed) n + the column it began at, so the older line has the lower number. At most one line stands
at a column, for a maximum there would have joined it; only a row whose reach is below 0 begins a line where one stands, and
the younger then waits behind the older one and was never joined (`_waiting`).
Then PK_RIDGE, a line: whether it is long enough and stands out from the noise around it, and PK_TALLY, a column: how many
lines were kept there. PK_BEGUN, a row: whether it has a maximum (read only when the gap allowed is below 0).
  The words (`Ridges`): the signal, the widths, the rows' lengths in points, their reaches, the line at each column (its number
  + 1; 0 none), what each column of the row found (0 nothing, 1 a line begun, 2 + the line joined), the transform, two words a
  line (its last row and the first maximum that joined it there; how many joined it and the last one's column), a word for
  each place of the transform: 1 where a kept line ends.

Nothing here allocates, launches or keeps state."""
from core.d64_words import (
    D64, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dge, dgt, dlt, dmul, dsub, dto_int,
)
from signal.design_cells import StepArgs
from signal.design_words import DW

comptime PK_FIRST = 96
comptime PK_APART = 96
comptime PK_JOIN = 97
comptime PK_GATHER = 98
comptime PK_SETTLE = 99
comptime PK_RIDGE = 100
comptime PK_TALLY = 101
comptime PK_BEGUN = 102

#: the peaks one element of PK_APART decides
comptime APART_RUN = 256
comptime APART_OPEN = UInt64(0)
comptime APART_KEPT = UInt64(1)
comptime APART_DROPPED = UInt64(2)

comptime _LOW = UInt64(0xFFFFFFFF)
comptime _SIGN = UInt64(1) << 63


@always_inline
def _int(w: DW, at: Int) -> Int:
    return Int(w.unsafe_load(at))


# ---------------------------------------------------------------- the distance rule


@always_inline
def _state(w: DW, a: StepArgs, low: Int, high: Int, k: Int) -> UInt64:
    """Peak k's state: this run's own as it is now, another's as the round before left it."""
    return w.unsafe_load((a.i2 if k >= low and k < high else a.i1) + k)


@always_inline
def _decided(w: DW, a: StepArgs, low: Int, high: Int, j: Int) -> UInt64:
    """What can be said of the open peak j."""
    var place = _int(w, j)
    var height = w.unsafe_load(a.i0 + j)
    var waits = False
    for side in range(2):  # the peaks before it, then those after it, the nearest first
        var step = -1 if side == 0 else 1
        var k = j + step
        while k >= 0 and k < a.i0:
            var apart = _int(w, k) - place
            if apart >= a.i3 or -apart >= a.i3:
                break
            var state = _state(w, a, low, high, k)
            if state == APART_KEPT:
                return APART_DROPPED
            if state == APART_OPEN:
                var other = w.unsafe_load(a.i0 + k)
                if dgt(other, height) or (deq(other, height) and k > j):
                    waits = True
                    break
            k += step
    return APART_OPEN if waits else APART_KEPT


@always_inline
def _apart(e: Int, w: DW, a: StepArgs):
    """Run e of the distance rule (module note): i0 the peaks, i1 the states read, i2 the states written, i3 the distance."""
    var mark = 4 * a.i0 + e
    var settled = _int(w, mark)
    if settled == 2:
        return
    var low = e * APART_RUN
    var high = min(low + APART_RUN, a.i0)
    for j in range(low, high):  # the run's peaks
        w.unsafe_store(a.i2 + j, w.unsafe_load(a.i1 + j))
    if settled == 1:
        w.unsafe_store(mark, UInt64(2))
        return
    var moved = True
    var open = 0
    while moved:  # until this run can say no more; every pass but the last decides a peak
        moved = False
        for turn in range(2):  # up, then down
            open = 0
            for t in range(high - low):  # the run's peaks
                var j = low + t if turn == 0 else high - 1 - t
                if w.unsafe_load(a.i2 + j) != APART_OPEN:
                    continue
                var now = _decided(w, a, low, high, j)
                if now == APART_OPEN:
                    open += 1
                else:
                    w.unsafe_store(a.i2 + j, now)
                    moved = True
    if open == 0:
        w.unsafe_store(mark, UInt64(1))


# ---------------------------------------------------------------- the ridge lines


struct Ridges(ImplicitlyCopyable, Movable):
    """The places of the words (module note), for n samples and `rows` widths."""
    var n: Int
    var rows: Int
    var widths: Int
    var points: Int
    var reach: Int
    var stands: Int
    var found: Int
    var z: Int
    var line: Int
    var ends: Int
    var total: Int

    @always_inline
    def __init__(out self, n: Int, rows: Int):
        self.n = n
        self.rows = rows
        self.widths = n
        self.points = n + rows
        self.reach = n + 2 * rows
        self.stands = n + 3 * rows
        self.found = 2 * n + 3 * rows
        self.z = 3 * n + 3 * rows
        self.line = self.z + rows * n
        self.ends = self.line + 2 * rows * n
        self.total = self.ends + rows * n

    @always_inline
    def number(self, row: Int, col: Int) -> Int:
        """The line that begins at a place of the transform."""
        return (self.rows - 1 - row) * self.n + col


@always_inline
def _reach(w: DW, at: Ridges, row: Int) -> Int:
    """The whole columns within the row's reach: -1 none, n at most."""
    var reach = w.unsafe_load(at.reach + row)
    if not dge(reach, D64_ZERO):
        return -1
    return at.n if dgt(reach, dfrom_int(at.n)) else dto_int(reach)


@always_inline
def _is_maximum(w: DW, at: Ridges, row: Int, col: Int) -> Bool:
    if col < 1 or col >= at.n - 1:
        return False
    var here = at.z + row * at.n + col
    var v = w.unsafe_load(here)
    return dgt(v, w.unsafe_load(here - 1)) and dgt(v, w.unsafe_load(here + 1))


@always_inline
def _join(col: Int, w: DW, a: StepArgs):
    """i0 n, i1 the rows, i2 the row."""
    var at = Ridges(a.i0, a.i1)
    var row = a.i2
    var mine = at.line + 2 * at.number(row, col)
    w.unsafe_store(at.ends + row * at.n + col, UInt64(0))
    w.unsafe_store(mine, UInt64(0))
    w.unsafe_store(mine + 1, UInt64(0))
    if not _is_maximum(w, at, row, col):
        w.unsafe_store(at.found + col, UInt64(0))
        return
    for away in range(_reach(w, at, row) + 1):  # the columns, the nearest first
        var before = w.unsafe_load(at.stands + col - away) if col - away >= 0 else UInt64(0)
        var after = w.unsafe_load(at.stands + col + away) if col + away < at.n else UInt64(0)
        if before == 0 or (after != 0 and after < before):
            before = after
        if before != 0:
            w.unsafe_store(at.found + col, before + 1)
            return
        if col - away < 0 and col + away >= at.n:
            break
    w.unsafe_store(at.found + col, UInt64(1))
    w.unsafe_store(mine, (UInt64(row) << 32) | UInt64(col))
    w.unsafe_store(mine + 1, (UInt64(1) << 32) | UInt64(col))


@always_inline
def _gather(col: Int, w: DW, a: StepArgs):
    """i0 n, i1 the rows, i2 the row."""
    var at = Ridges(a.i0, a.i1)
    var here = w.unsafe_load(at.stands + col)
    if here == 0:
        return
    var reach = _reach(w, at, a.i2)
    var count = 0
    var first = 0
    var last = 0
    for c in range(max(col - reach, 0), min(col + reach + 1, at.n)):  # the maxima that could have joined it
        if w.unsafe_load(at.found + c) == here + 1:
            if count == 0:
                first = c
            last = c
            count += 1
    if count == 0:
        return
    var mine = at.line + 2 * (Int(here) - 1)
    w.unsafe_store(mine, (UInt64(a.i2) << 32) | UInt64(first))
    w.unsafe_store(mine + 1, (((w.unsafe_load(mine + 1) >> 32) + UInt64(count)) << 32) | UInt64(last))


@always_inline
def _lives(w: DW, at: Ridges, a: StepArgs, line: Int) -> Bool:
    """Whether the line goes on after the row: SciPy counts the gaps from the row after the first with a maximum."""
    if a.i2 == a.i3:
        return True
    return not dgt(dfrom_int(Int(w.unsafe_load(at.line + 2 * line) >> 32) - a.i2), a.d0)


@always_inline
def _waiting(col: Int, w: DW, at: Ridges, a: StepArgs) -> UInt64:
    """The oldest line that began at this column, was never joined and still lives (its number + 1), or 0."""
    for row in range(at.rows - 1, a.i2 - 1, -1):  # from the oldest
        var line = at.number(row, col)
        if (w.unsafe_load(at.line + 2 * line + 1) >> 32) == 1 and _lives(w, at, a, line):
            return UInt64(line + 1)
    return UInt64(0)


@always_inline
def _settle(col: Int, w: DW, a: StepArgs):
    """i0 n, i1 the rows, i2 the row, i3 the first row with a maximum (-1: not asked, the gap is not below 0), i4 1 where a
    row's reach is below 0; d0 the gap."""
    var at = Ridges(a.i0, a.i1)
    var here = w.unsafe_load(at.stands + col)
    var found = w.unsafe_load(at.found + col)
    var now = here
    if here != 0:
        var mine = at.line + 2 * (Int(here) - 1)
        if Int(w.unsafe_load(mine) >> 32) == a.i2 and Int(w.unsafe_load(mine + 1) & _LOW) != col:
            now = 0  # it went on to another column
    if found > 1 and Int(w.unsafe_load(at.line + 2 * (Int(found) - 2) + 1) & _LOW) == col:
        now = found - 1
    elif found == 1 and now == 0:
        now = UInt64(at.number(a.i2, col) + 1)
    if now != 0 and not _lives(w, at, a, Int(now) - 1):
        now = 0
    if now == 0 and a.i4 != 0:
        now = _waiting(col, w, at, a)
    w.unsafe_store(at.stands + col, now)


@always_inline
def _rank(v: D64) -> UInt64:
    """A whole number that orders as the float64 does (a NaN last)."""
    var c = dcanon(v)
    return ~c if (c & _SIGN) != 0 else c | _SIGN


@always_inline
def _noise(w: DW, at: Int, count: Int, share: D64) -> D64:
    """The value at `share` of the way up the `count` sorted words from `at`, linear between two (scoreatpercentile). The
    k-th is found from its bits, the highest first: no word is moved."""
    var place = dmul(share, dfrom_int(count - 1))
    var k = min(dto_int(place), count - 1)
    var made = UInt64(0)
    for bit in range(63, -1, -1):
        var tried = made | (UInt64(1) << UInt64(bit))
        var below = 0
        for i in range(count):
            if _rank(w.unsafe_load(at + i)) < tried:
                below += 1
        if below <= k:
            made = tried
    var low = made ^ _SIGN if (made & _SIGN) != 0 else ~made
    var part = dsub(place, dfrom_int(k))
    if k + 1 >= count or deq(part, D64_ZERO):
        return low
    var upto = 0
    var next = ~UInt64(0)
    for i in range(count):
        var r = _rank(w.unsafe_load(at + i))
        if r <= made:
            upto += 1
        elif r < next:
            next = r
    if upto > k + 1:
        return low
    var high = next ^ _SIGN if (next & _SIGN) != 0 else ~next
    return dadd(low, dmul(dsub(high, low), part))


@always_inline
def _ridge(line: Int, w: DW, a: StepArgs):
    """i0 n, i1 the rows, i2 the window; d0 the least length, d1 the least ratio to the noise, d2 the noise's percentile over
    100. A window without a point keeps every line that is long enough: the driver refuses it then."""
    var at = Ridges(a.i0, a.i1)
    var many = w.unsafe_load(at.line + 2 * line + 1) >> 32
    if many == 0 or dlt(dfrom_int(Int(many)), a.d0):
        return
    var last = w.unsafe_load(at.line + 2 * line)
    var row = Int(last >> 32)
    var col = Int(last & _LOW)
    var low = max(col - a.i2 // 2, 0)
    var high = min(col + a.i2 // 2 + a.i2 % 2, at.n)
    if high > low:
        var noise = _noise(w, at.z + low, high - low, a.d2)
        if dlt(dabs(ddiv(w.unsafe_load(at.z + row * at.n + col), noise)), a.d1):
            return
    w.unsafe_store(at.ends + row * at.n + col, UInt64(1))


@always_inline
def _tally(col: Int, w: DW, a: StepArgs):
    """i0 n, i1 the rows; the answer where the row's findings stood."""
    var at = Ridges(a.i0, a.i1)
    var count = UInt64(0)
    for row in range(at.rows):
        count += w.unsafe_load(at.ends + row * at.n + col)
    w.unsafe_store(at.found + col, count)


@always_inline
def _begun(row: Int, w: DW, a: StepArgs):
    """i0 n, i1 the rows; the answer in the lines' words, which the row's own step writes later."""
    var at = Ridges(a.i0, a.i1)
    var any = UInt64(0)
    for col in range(1, at.n - 1):
        if _is_maximum(w, at, row, col):
            any = UInt64(1)
            break
    w.unsafe_store(at.line + row, any)


@always_inline
def peak_cell[CELL: Int](e: Int, w: DW, a: StepArgs):
    """Element e of the step CELL (module note)."""
    comptime if CELL == PK_APART:
        _apart(e, w, a)
    elif CELL == PK_JOIN:
        _join(e, w, a)
    elif CELL == PK_GATHER:
        _gather(e, w, a)
    elif CELL == PK_SETTLE:
        _settle(e, w, a)
    elif CELL == PK_RIDGE:
        _ridge(e, w, a)
    elif CELL == PK_TALLY:
        _tally(e, w, a)
    else:
        comptime assert CELL == PK_BEGUN, "signal/peak_cells.mojo: no such step"
        _begun(e, w, a)
