# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DATA OF AN AAA APPROXIMATION (lane w992, 2026-12-28): scipy's order of them, made on the call's own column: a datum whose
value is not finite does not count, the points rise by their real part and then by the imaginary one, and of equal points the
first one counts. A sort a part (the last one first: each keeps the order of equal keys), a mark a datum, one sum a run; the
data stay in this run's words, where interpolate/aaa_run.mojo's runs copy them from. The same cells in the same order on every
column (interpolate/aaa_cells.mojo). No other state."""
from core.d64_words import D64, D64_ZERO, dadd, dlt, dw
from core.fn_entry_kit import FnIntPtr
from core.z64_words import Z64, z_add, z_of
from interpolate.admit import InterpArray, ip_finite, ip_needed, ip_one
from interpolate.run import InterpRun
from interpolate.words import IC_AAA_ONCE, IC_AAA_PAIR, IC_AAA_SUMS, IC_TAKE, IP_RUN, InterpArgs


def _take[DEVICE: Bool](run: InterpRun[DEVICE], from_at: Int, to_at: Int, n: Int) raises:
    """The points and the values behind them, two arrays of n pairs, in the order of the run's places."""
    run.run[IC_TAKE](4 * n, 1, InterpArgs(from_at, to_at, 0, 0, n, n, 0, 0, 0, 2))


struct AaaData[DEVICE: Bool](Movable):
    """The data in order, and what their values add up to. The caller names it after the last run that reads its words."""
    var run: InterpRun[Self.DEVICE]
    #: where the points and the values are, pairs of words, and how many
    var z_at: Int
    var f_at: Int
    var count: Int
    #: whether x or y is complex
    var paired: Bool
    var sum: Z64
    var largest: D64
    #: with `logs`: the sum of the logarithms of the values' sizes, and how many values are 0
    var logs: D64
    var nothing: Int

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, where: String, logs: Bool) raises:
        """Arrays 0 (x) and 1 (y) of the request."""
        var x = InterpArray(a, q, 0)
        var y = InterpArray(a, q, 1)
        ip_needed(x, where, String("x"))
        ip_needed(y, where, String("y"))
        if len(y.dims) != 1:
            raise Error("ValueError: `y` must be 1-D.")
        if len(x.dims) != 1:
            raise Error("ValueError: `x` must be 1-D.")
        var n = x.count()
        if n != y.count():
            raise Error("ValueError: `x` be of size " + String(y.count()) + " but got size " + String(n) + ".")
        if n == 0:
            raise Error("ValueError: " + where + ": no value of y is finite")
        var x_step = 2 if x.pairs else 1
        var y_step = 2 if y.pairs else 1
        ip_finite(InterpArray(x.address, ip_one(n * x_step), x.lent), String("ValueError: `x` must be finite."))
        self.paired = x.pairs or y.pairs
        # the words: x and y as given; two rooms of the points and the values behind them; three of a word a datum; the sums
        var from_at = 4 * n
        var to_at = 8 * n
        var keys = 12 * n
        var beside = 13 * n
        var marks = 14 * n
        var sums_at = 15 * n
        var runs = (n + IP_RUN - 1) // IP_RUN
        self.run = InterpRun[Self.DEVICE](sums_at + 7 * runs)
        self.run.load(0, x.address, n * x_step, x.lent)
        self.run.load(2 * n, y.address, n * y_step, y.lent)
        self.run.run[IC_AAA_PAIR](n, 12, InterpArgs(0, 2 * n, x_step, y_step, from_at, from_at + 2 * n, keys, beside))
        if x.pairs:  # by the imaginary part first
            self.run.sort_places(beside, n)
            _take(self.run, from_at, to_at, n)
            swap(from_at, to_at)
            self.run.run[IC_TAKE](n, 1, InterpArgs(keys, marks, 0, 0, n, n, 0, 0, 0, 1))
            swap(keys, marks)
        self.run.sort_places(keys, n)
        _take(self.run, from_at, to_at, n)
        swap(from_at, to_at)
        self.run.run[IC_TAKE](n, 1, InterpArgs(keys, beside, 0, 0, n, n, 0, 0, 0, 1))
        self.run.run[IC_AAA_ONCE](n, 6, InterpArgs(from_at, beside, marks))
        self.run.run[IC_AAA_SUMS](runs, IP_RUN * (80 if logs else 30),
                                  InterpArgs(from_at + 2 * n, marks, 0, 0, n, sums_at, 1 if logs else 0))
        var parts = self.run.values(sums_at, 7 * runs)
        self.sum = z_of(D64_ZERO)
        self.largest = D64_ZERO
        self.logs = D64_ZERO
        self.nothing = 0
        self.count = 0
        var behind = 0
        for r in range(runs):  # small-loop(seven words a run, in order)
            self.sum = z_add(self.sum, Z64(dw(parts[7 * r]), dw(parts[7 * r + 1])))
            if dlt(self.largest, dw(parts[7 * r + 2])):
                self.largest = dw(parts[7 * r + 2])
            self.count += Int(parts[7 * r + 3])
            behind = max(behind, Int(parts[7 * r + 4]))
            self.logs = dadd(self.logs, dw(parts[7 * r + 5]))
            self.nothing += Int(parts[7 * r + 6])
        self.z_at = from_at
        self.f_at = from_at + 2 * n
        if self.count == 0:
            raise Error("ValueError: " + where + ": no value of y is finite")
        if behind != self.count:  # a point given twice: those that count, in their order, to the front
            self.run.sort_places(marks, n)
            _take(self.run, from_at, to_at, n)
            self.z_at = to_at
            self.f_at = to_at + 2 * n

    def points(self) -> InterpArray:
        """The points' words where they lie."""
        return InterpArray(self.run.address(self.z_at), ip_one(2 * self.count), Self.DEVICE)

    def lay(self, mut run: InterpRun[Self.DEVICE], z_at: Int, f_at: Int) raises:
        """The data into the words of another run, on the same queue."""
        run.load(z_at, self.run.address(self.z_at), 2 * self.count, Self.DEVICE)
        run.load(f_at, self.run.address(self.f_at), 2 * self.count, Self.DEVICE)

    def keep(mut self) raises:
        """Named after the last run that reads the words. Waits."""
        self.run.finish()
