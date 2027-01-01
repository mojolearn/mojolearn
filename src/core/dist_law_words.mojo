# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A DISTRIBUTION AS AN ARRAY (lane w805, 2026-12-23): scipy.stats' distribution objects (Normal, Uniform, Logistic, Binomial,
Mixture, what make_distribution, truncate, order_statistic, abs, exp and log answer, rv_histogram, rv_discrete(values=)) hold
one float64 array, the LAW, and every method is a function of it (core/dist_law_entry.mojo). The array's first axis is the
words below; its other axes are the shape of the distribution's parameters, so Normal(mu=[0, 1]) is one law of shape (12, 2).

THE LAW (its words, first axis):
  0 DL_MAGIC, 1 the number m of components, then the components one after another:
    CW_WEIGHT the component's weight (1 of a law that is no mixture)
    CW_BASE   its base law: a code of core/special_tails_eval.mojo (ST_NORM ..), DL_HIST or DL_POINTS
    CW_OPS    the number of transformations applied to it, CW_CORNERS the number K of its corner words (at least 2),
    CW_LOAD   the number of its table's words
    CW_S1 ..  three shape parameters
    K corner words: the two ends of its support, then the places inside it where its density has a jump or a cusp
    OPW words a transformation, in the order they were applied: its code DLO_*, then
      DLO_AFFINE  y = p1 + p2 x (p3 1: a scale that is not positive is outside the domain, rv_histogram's loc and scale)
      DLO_TRUNC   x between p1 and p2 only (p3 .. p6 the logs of F(p1), S(p1), F(p2), S(p2), p7 the log of the mass between);
                  DLO_TRUNC_FAR the same with a mass so small that only its logarithm is a float64
      DLO_ORDER   the p1-th smallest of p2 draws
      DLO_ABS |x|, DLO_EXP e^x, DLO_LOG log x, DLO_RECIP 1 / x (p1 1: x >= 0, -1: x <= 0), DLO_POWER x^p1 (an even p1 comes
      after DLO_ABS)
    the table: DL_HIST of n bins: n + 1 edges, n densities, the cdf and the survival function at the edges; DL_POINTS of n
      points: the points rising, their masses, the cdf and the survival function at each.
    A base law with FOUR shape parameters (lane w815: gausshyper, dpareto_lognorm; `dist_fourth`) has one word there in the
      table's place, the fourth shape: CW_LOAD is 1, and every law with at most three keeps the words it had. A base step copies
      that word's row behind its plan, where the law's own table reads a fourth shape (core/dist_law_run.mojo `LawRun.base`).

The structure (the counts and the codes) is one for the whole law, whatever its shape: the host reads it from the first
parameter. Host side only, once per call; no state."""
from core.d64_words import dv
from core.law_codes import ST_DIST_ROOM, ST_POISSON_BINOM
from core.law_kinds import dist_discrete, dist_fourth

#: the first word of a law
comptime DL_MAGIC = 805
comptime DL_HEAD = 2

comptime CW_WEIGHT = 0
comptime CW_BASE = 1
comptime CW_OPS = 2
comptime CW_CORNERS = 3
comptime CW_LOAD = 4
comptime CW_S1 = 5
comptime CW_FIXED = 8

#: the bases that are a table
comptime DL_HIST = 1000
comptime DL_POINTS = 1001

comptime OPW = 8
comptime DLO_AFFINE = 1
comptime DLO_TRUNC = 2
comptime DLO_TRUNC_FAR = 3
comptime DLO_ORDER = 4
comptime DLO_ABS = 5
comptime DLO_EXP = 6
comptime DLO_LOG = 7
comptime DLO_RECIP = 8
comptime DLO_POWER = 9

#: |x| evaluates its base at two points: a chain of more of them than this is refused
comptime DL_ABS_MAX = 8
#: the most points of a table (its construction compares every pair)
comptime DL_TABLE_MAX = 65536


struct LawPart(Copyable, Movable):
    """One component's structure and where its words begin."""

    var at: Int
    var base: Int
    var corners: Int
    var load: Int
    var ops: List[Int]

    def __init__(out self, at: Int, base: Int, corners: Int, load: Int, var ops: List[Int]):
        self.at = at
        self.base = base
        self.corners = corners
        self.load = load
        self.ops = ops^

    def corner_word(self) -> Int:
        return self.at + CW_FIXED

    def op_word(self, j: Int) -> Int:
        return self.at + CW_FIXED + self.corners + OPW * j

    def load_word(self) -> Int:
        return self.op_word(len(self.ops))

    def words(self) -> Int:
        return CW_FIXED + self.corners + OPW * len(self.ops) + self.load

    def is_table(self) -> Bool:
        return self.base >= DL_HIST

    def fourth(self) -> Bool:
        """The base law has a fourth shape parameter: the one word at `load_word` (once per step made, on the host)."""
        return self.base < DL_HIST and dist_fourth(self.base)

    def is_discrete(self) -> Bool:
        return self.base == DL_POINTS or (self.base < DL_HIST and dist_discrete(self.base))

    def has(self, code: Int) -> Bool:
        for op in self.ops:  # small-loop(the transformations of one component)
            if op == code:
                return True
        return False

    def plain(self) -> Bool:
        """No transformation but one shift and scale."""
        return len(self.ops) == 0 or (len(self.ops) == 1 and self.ops[0] == DLO_AFFINE)

    def searched(self) -> Bool:
        """Its quantile has no closed form in its base's: |x|, or a truncation far in a tail."""
        return self.has(DLO_ABS) or self.has(DLO_TRUNC_FAR)


struct Law(Movable):
    """A law's structure, the shape of its parameters and their number."""

    var words: Int
    var shape: List[Int]
    var count: Int
    var parts: List[LawPart]
    #: where a run's room holds its words (core/dist_law_run.mojo)
    var place: Int

    def __init__(out self, words: Int, var shape: List[Int], count: Int, var parts: List[LawPart], place: Int = 0):
        self.words = words
        self.shape = shape^
        self.count = count
        self.parts = parts^
        self.place = place

    def row(self, word: Int) -> Int:
        """The place of a word's values."""
        return self.place + word * self.count

    def alone(self, k: Int, ops: Int) -> Law:
        """Component k by itself, with its first `ops` transformations, over the same words."""
        var codes = List[Int]()
        for j in range(ops):  # small-loop(the transformations)
            codes.append(self.parts[k].ops[j])
        var parts = List[LawPart]()
        parts.append(LawPart(self.parts[k].at, self.parts[k].base, self.parts[k].corners, self.parts[k].load, codes^))
        return Law(self.words, self.shape.copy(), self.count, parts^, self.place)

    def discrete(self) -> Bool:
        return self.parts[0].is_discrete()

    def far(self) -> Bool:
        for part in self.parts:  # small-loop(the components)
            if part.has(DLO_TRUNC_FAR):
                return True
        return False

    def searched(self) -> Bool:
        return len(self.parts) > 1 or self.parts[0].searched()


def _count_word(words: List[UInt64], at: Int, most: Int) -> Int:
    """The whole number in word `at`, -1 where it is none from 0 to `most`."""
    if at >= len(words):
        return -1
    var v = dv(words[at])
    if not (v >= 0.0 and v <= Float64(most)):
        return -1
    var n = Int(v)
    return n if Float64(n) == v else -1


def law_parse(where: String, words: List[UInt64], var shape: List[Int], count: Int) raises -> Law:
    """The structure of a law whose first parameter's words are `words` (refused where the array is no law)."""
    var wrong = "ValueError: " + where + ": the array is no distribution of mojolearn.stats"
    if len(words) < DL_HEAD or _count_word(words, 0, 1000000) != DL_MAGIC:
        raise Error(wrong)
    var m = _count_word(words, 1, len(words))
    if m < 1:
        raise Error(wrong)
    var parts = List[LawPart]()
    var at = DL_HEAD
    for _ in range(m):  # small-loop(the components)
        var base = _count_word(words, at + CW_BASE, DL_POINTS)
        var ops = _count_word(words, at + CW_OPS, len(words))
        var corners = _count_word(words, at + CW_CORNERS, len(words))
        var load = _count_word(words, at + CW_LOAD, len(words))
        # (a number inside the codes' room that no law has is refused by the run, whose loops hold the laws: lane w1434)
        if base < 0 or (base >= ST_DIST_ROOM and base < DL_HIST) or ops < 0 or corners < 2 or load < 0:
            raise Error(wrong)
        # (a base law holds no table: one word where it has a fourth shape parameter, else none; poisson_binom, whose
        # parameter is a list, is no base of a law: make_distribution refuses it, as SciPy's)
        if base < DL_HIST and (load != (1 if dist_fourth(base) else 0) or base == ST_POISSON_BINOM):
            raise Error(wrong)
        var codes = List[Int]()
        for j in range(ops):  # small-loop(the transformations)
            var code = _count_word(words, at + CW_FIXED + corners + OPW * j, DLO_POWER)
            if code < DLO_AFFINE:
                raise Error(wrong)
            codes.append(code)
        var part = LawPart(at, base, corners, load, codes^)
        at += part.words()
        parts.append(part^)
    if at != len(words):
        raise Error(wrong)
    return Law(at, shape^, count, parts^)


# ================================================================ the steps a column runs (core/dist_law_run.mojo makes them)

#: a step's words: its kind, then
#:   DLS_CELL    the cell (core/dist_law_cells.mojo DLC_*), its units, its integers i0 .. i12
#:   DLS_BASE    the law's code, the elements, the method (special_tails_eval ST_CDF ..), the plan's place, the first shape
#:               parameter's place, the parameters' number, the points' place, the answers' place
#:   DLS_SUMMARY the code, the elements, the kind (stats_dist_eval DK_*), the plan's place, the first shape parameter's place,
#:               the parameters' number, the order's place, loc's, scale's, the answers' place
#:   DLS_REPEAT  how often, and how many of the steps that follow
comptime DLS_WORDS = 16
comptime DLS_CELL = 0
comptime DLS_BASE = 1
comptime DLS_SUMMARY = 2
comptime DLS_REPEAT = 3

#: THE REQUEST of a column's run (a `NativeDescriptorCall`, borrowed until return): addresses 0 the head's words (the plans, the
#: law's and the constants' words), 1 the steps, 2 .. 7 the caller's arrays, 8 .. 11 the answers; ints 0 the head's length, 1 the
#: words of the whole room, 2 the steps' number, then the place and the length of each array and answer, then DLR_LENT the lent
#: word (core/lent_operand.mojo: which of the caller's arrays lie on the device) and DLR_OUT_WORD the answers' dtype word where
#: they lie there too (0: host memory; bit DLR_HOME + k: answer k is host memory all the same, the numbers a refusal is told by);
#: both 0 on the CPU column. Every place counts 64-bit words from the room's start; the head is its end.
comptime DLR_HOME = 32
comptime DLR_ARRAYS = 6
comptime DLR_ANSWERS = 4
comptime DLR_ADDRESSES = 2 + DLR_ARRAYS + DLR_ANSWERS
comptime DLR_LENT = 3 + 2 * (DLR_ARRAYS + DLR_ANSWERS)
comptime DLR_OUT_WORD = DLR_LENT + 1
comptime DLR_INTS = DLR_LENT + 2


struct LawArgs(ImplicitlyCopyable, Movable):
    """A cell's integers; each cell names those it reads."""

    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var i6: Int
    var i7: Int
    var i8: Int
    var i9: Int
    var i10: Int
    var i11: Int
    var i12: Int

    def __init__(out self, i0: Int, i1: Int, i2: Int, i3: Int, i4: Int, i5: Int, i6: Int, i7: Int, i8: Int, i9: Int,
                 i10: Int, i11: Int, i12: Int):
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.i3 = i3
        self.i4 = i4
        self.i5 = i5
        self.i6 = i6
        self.i7 = i7
        self.i8 = i8
        self.i9 = i9
        self.i10 = i10
        self.i11 = i11
        self.i12 = i12
