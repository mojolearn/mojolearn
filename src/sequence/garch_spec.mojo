# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The words of a GARCH fit (`XS_GARCH`), read once a call by both executors (sequence/ops_impl.mojo `garch_impl`, the
host's, and sequence/fit_team_impl.mojo `garch_team_impl`, the devices'), and the operation code of its kernel.

  ip = [B, n, h, p, o, q, constant mean]                                      the plain form
       [.., stall iterations, stall drop in units of 1e-9]                    `fast`'s stop (word 7 < 0: the default)
       [.., .., density (sequence/garch_words.mojo)]
       [.., the power's float32 bits, hold_back, nl, kx, lo[nl], hi[nl]]      the general form

The general form is chosen by its words alone (a power other than 2, held-back observations, or a regression mean): its
kernel is another instance of the same body (`op_garch[D, True]`), so a fit without them compiles and pays for nothing
of it. Its mean is mu + sum_j b_j mean(y[t - hi_j .. t - lo_j - 1]) + sum_k c_k x[t, k] (arch's HARX: a lag of an 'ar'
mean is the window lo = lag - 1, hi = lag, a 'har' one lo = 0, hi = lag)."""
from std.memory import bitcast

from sequence.garch_words import (
    GARCH_DIST_COUNT, GARCH_DIST_NORMAL, GARCH_NP_GENERAL, GARCH_NP_PLAIN, garch_dist_shapes,
)

#: the kernels: OP_GARCH_LAW + density + GARCH_DIST_COUNT (general form); the plain normal fit keeps sequence/ops.mojo's
#: OP_GARCH. The regression mean's forecast and the series' scale are the range's last codes (sequence/garch_mean.mojo).
comptime OP_GARCH_LAW = 7830
comptime OP_GARCH_LAW_LAST = 7837
comptime OP_GARCH_MEAN = 7838
comptime OP_GARCH_SCALE = 7839
comptime OP_GARCH_LAST = 7839

comptime GARCH_WORDS_GENERAL = 14


@always_inline
def garch_op_density(op: Int) -> Int:
    return (op - OP_GARCH_LAW) % GARCH_DIST_COUNT


@always_inline
def garch_op_general(op: Int) -> Bool:
    return op - OP_GARCH_LAW >= GARCH_DIST_COUNT


struct GarchSpec(Copyable, Movable):
    var B: Int
    var n: Int
    var h: Int
    var p: Int
    var o: Int
    var q: Int
    var cm: Int
    var dist: Int
    var general: Bool
    var power: Float32
    var hold: Int
    var nl: Int
    var kx: Int
    #: the lag windows [lo[nl], hi[nl]], as the kernel reads them
    var windows: List[Float32]
    #: whether words 7 and 8 give `fast`'s stall stop
    var stall: Bool

    def __init__(out self, addresses: Int, ip: List[Int]) raises:
        var words = len(ip)
        self.general = words >= GARCH_WORDS_GENERAL
        if (addresses != (6 if self.general else 5)
                or (not self.general and words != 7 and words != 9 and words != 10)):
            raise Error("garch: requires 5 addresses and 7, 9 or 10 integer parameters, or 6 and at least 14")
        self.B = ip[0]
        self.n = ip[1]
        self.h = ip[2]
        self.p = ip[3]
        self.o = ip[4]
        self.q = ip[5]
        self.cm = ip[6]
        self.stall = words > 7 and (words == 9 or ip[7] >= 0)
        self.dist = ip[9] if words >= 10 else GARCH_DIST_NORMAL
        self.power = Float32(2.0)
        self.hold = 0
        self.nl = 0
        self.kx = 0
        self.windows = List[Float32]()
        if self.dist < 0 or self.dist >= GARCH_DIST_COUNT:
            raise Error("garch: unknown innovation distribution " + String(self.dist)
                        + " (0 normal, 1 Student-t, 2 skewed t, 3 generalized error)")
        if self.general:
            self.power = bitcast[DType.float32](UInt32(ip[10] & 0xFFFFFFFF))
            self.hold = ip[11]
            self.nl = ip[12]
            self.kx = ip[13]
            if not (self.power > Float32(0.0) and self.power < Float32(3.0e38)):
                raise Error("garch: the power is finite and positive")
            if self.hold < 0 or self.hold >= 1 << 24:
                raise Error("garch: hold_back must be between 0 and 16777215")
            if self.kx < 0 or (self.nl + self.kx > 0 and self.cm == 0):
                raise Error("garch: a regression mean has a constant")
            var windows = GarchWindows(ip, GARCH_WORDS_GENERAL, self.nl, self.hold)
            self.windows = windows.words.copy()
        var most = GARCH_NP_GENERAL if self.general else GARCH_NP_PLAIN
        if (self.B < 1 or self.n - self.hold < 10 or self.h < 1 or self.p < 0 or self.o < 0 or self.q < 0
                or self.p + self.o + self.q < 1 or max(self.p, max(self.o, self.q)) > 7 or self.search() > most):
            raise Error("garch: B >= 1, n >= 10, h >= 1, p + o + q >= 1 and at most " + String(most) + " parameters")

    def regressors(self) -> Int:
        """The coefficients of the mean after its constant."""
        return self.nl + self.kx

    def search(self) -> Int:
        """The coordinates of the search."""
        return (1 + self.p + self.o + self.q + (1 if self.cm != 0 else 0) + self.regressors()
                + garch_dist_shapes(self.dist))

    def width(self) -> Int:
        """The params row of one series: mu, the regression's coefficients, omega, alpha, gamma, beta, the shapes."""
        return 2 + self.regressors() + self.p + self.o + self.q + garch_dist_shapes(self.dist)

    def lag(self) -> Int:
        return max(self.p, max(self.o, self.q))


struct GarchWindows(Copyable, Movable):
    """The lag windows of a simulation's or a mean forecast's words, ip[at ..] = [lo[nl], hi[nl]], as the kernels read
    them, and the longest lag. `within` is the most observations a window may reach back."""
    var words: List[Float32]
    var longest: Int

    def __init__(out self, ip: List[Int], at: Int, nl: Int, within: Int) raises:
        if nl < 0 or len(ip) != at + 2 * nl:
            raise Error("garch: the lag windows do not match their count")
        self.longest = 0
        self.words = List[Float32](length=max(2 * nl, 1), fill=0.0)
        for j in range(nl):  # small-loop(the lag windows)
            var lo = ip[at + j]
            var hi = ip[at + nl + j]
            if lo < 0 or hi <= lo or hi > within:
                raise Error("garch: a lag window reaches before the series")
            self.words[j] = Float32(lo)
            self.words[nl + j] = Float32(hi)
            self.longest = max(self.longest, hi)
