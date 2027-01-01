# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STEPS OF A DISTRIBUTION OBJECT'S METHOD (lane w805, 2026-12-23). `LawRun` is the list of steps (core/dist_law_words.mojo
DLS_*) one method makes over one room of words, written here once per call on the host and run whole by the column's companion
(core/dist_law_host.mojo, core/dist_law_device.mojo); no value of a law or of an array is read here.

  law_tails      F and S of a law at points, or their logarithms: the points go back through the transformations, the base laws'
                 own bodies answer there, and the tails come forth again; a mixture adds its components
  law_density    the log density, the same way
  law_quantile   the numbers of given probabilities: the closed chain (the probability back through the transformations, the
                 base's quantile, the number forth), or a search of 64 halvings over the float64 numbers for a mixture, |x|, a
                 truncation far in a tail and a logarithm's inverse
  law_draws      a uniform a draw through the quantile (|x| and the maps after it are applied to the draw itself)
  LawMeans       means over a law: closed for a base law, shifted and scaled (core/stats_dist_eval.mojo's summaries) and for a
                 table; else the integral over the probabilities of each component, cut at the corners of its density and at
                 1/2, by the rule of core/contin_laws_moments.mojo
  law_mode       the densest number: closed where the base's is known, else the densest of 129 quantiles, the grid between its
                 two neighbours again, 22 times

Places above HEAD_AT are the head's (plans and constants), moved behind the room when the run is closed."""
from core.contin_d64 import (
    CONT_CAUCHY, CONT_EXPON, CONT_GUMBEL_L, CONT_GUMBEL_R, CONT_HALFCAUCHY, CONT_HALFNORM, CONT_LAPLACE, CONT_LOGISTIC,
    CONT_UNIFORM,
)
from core.quantile_nodes import quantile_node, QUANTILE_LOW
from core.d64_words import D64, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, dw
# (lane w1434) THE NUMBERS ALONE: this file writes a list of steps, which the laws' own unit runs (pce/ and sampling/ compile it too),
# so it imports no law's body, no cell's and no summary's
from core.dist_law_cell_words import (
    corner_count, corner_row, DLC_ABOUT, DLC_ACROSS, DLC_AT_ENDS, DLC_AT_SCALE, DLC_BACK, DLC_BINOM_MODE, DLC_BLOCKS,
    DLC_BREAKS, DLC_CHOOSE, DLC_CORNER,
    DLC_COUNT_UP, DLC_DENSITY, DLC_ENDS, DLC_EXP, DLC_FOLD, DLC_FORTH, DLC_GRID, DLC_HALVE, DLC_HIST_DENSITY,
    DLC_HIST_ENTROPY, DLC_HIST_MOMENT, DLC_HIST_QUANTILE, DLC_HIST_TAILS, DLC_LOG_MIX, DLC_LOG_PAIR, DLC_LOGS, DLC_MIDDLE,
    DLC_MIX, DLC_NODE, DLC_PAIR, DLC_PEAK, DLC_PICK, DLC_POINT, DLC_POINTS_ENTROPY, DLC_POINTS_MASS, DLC_POINTS_MOMENT,
    DLC_POINTS_QUANTILE, DLC_POINTS_TAILS, DLC_POWERS, DLC_PUT, DLC_REDUCE, DLC_SEARCH, DLC_SIDES, DLC_SIGNED, DLC_SORT,
    DLC_STANDARD, DLC_SURPRISE, DLC_TAILS, DLC_TO_LOGS, DLC_UNIFORM, DLC_UPRIGHT, LAW_NODES, LAW_SUM_BLOCK,
)
from core.dist_law_words import (
    Law, LawPart, CW_S1, CW_WEIGHT, DLO_ABS, DLO_AFFINE, DLO_EXP, DLO_LOG, DLO_ORDER, DLO_POWER, DLO_RECIP, DLO_TRUNC,
    DLO_TRUNC_FAR, DLR_ANSWERS, DLR_ARRAYS, DLS_BASE, DLS_CELL, DLS_REPEAT, DLS_SUMMARY, DLS_WORDS, DL_HIST,
    DL_POINTS,
)
from core.fn_f5_shared import f5_count
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.lent_operand import LENT_RECAST
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.same_ints import same_ints
from core.tails_operands import _put_operand, _put_operand_at
from core.law_codes import (
    LAW_ANGLIT, LAW_COSINE, LAW_HALFLOGISTIC, LAW_HYPSECANT, LAW_SEMICIRCULAR, ST_BINOM, ST_CDF, ST_ISF, ST_LOGCDF, ST_LOGPDF,
    ST_LOGSF, ST_MORE, ST_NORM, ST_PDF, ST_PPF, ST_SF, ST_T,
)
from core.stats_dist_words import DK_ENTROPY, DK_KURT, DK_MEAN, DK_MOMENT, DK_SKEW, DK_VAR
from core.tails_plan import (
    TAILS_PLAN_WORDS, TAILS_OPERANDS, TM_ABSENT, TP_BEYOND, TP_DEFAULT, TP_EXT, TP_FOURTH, TP_MODE, TP_N, TP_OPS,
    TP_OP_WORDS, TP_RANK,
)

#: a place of the head, before the run is closed
comptime HEAD_AT = 1 << 44
#: the halvings of a search: the ordered words of the float64 numbers are 2^64
comptime SEARCH_ROUNDS = 64
comptime MODE_GRID = 129
comptime MODE_STEP = 17
comptime MODE_ROUNDS = 22


struct Spread(Copyable, Movable):
    """The elements of a step: `runs` runs over `shape`, one run after another."""

    var runs: Int
    var shape: List[Int]

    def __init__(out self, runs: Int, var shape: List[Int]):
        self.runs = runs
        self.shape = shape^

    def count(self) -> Int:
        return self.runs * f5_count(self.shape)

    def wider(self, by: Int) -> Spread:
        return Spread(self.runs * by, self.shape.copy())


struct Pair(ImplicitlyCopyable, Movable):
    """Two arrays: the lower and the upper tail, or the ends of a support."""

    var low: Int
    var high: Int

    def __init__(out self, low: Int, high: Int):
        self.low = low
        self.high = high


struct LawRun(Movable):
    """One call's steps, head and room."""

    var head: List[UInt64]
    var steps: List[Int]
    var room: Int
    var arrays: List[Int]
    var array_places: List[Int]
    var answers: List[Int]
    var answer_places: List[Int]
    #: the plans made: their runs, their shapes' axes one after another behind their number, and their places
    var plan_keys: List[List[Int]]
    var plan_places: List[Int]
    #: which of `arrays` lie on the device, and the answers' dtype word where they do (core/dist_law_words.mojo DLR_LENT)
    var lent: Int
    var out_word: Int

    def __init__(out self):
        self.lent = 0
        self.out_word = 0
        self.head = List[UInt64]()
        self.steps = List[Int]()
        self.room = 0
        self.arrays = List[Int]()
        self.array_places = List[Int]()
        self.answers = List[Int]()
        self.answer_places = List[Int]()
        self.plan_keys = List[List[Int]]()
        self.plan_places = List[Int]()

    def hold(mut self, words: Int) -> Int:
        """`words` fresh words of the room."""
        var at = self.room
        self.room += words
        return at

    def put(mut self, words: List[UInt64]) -> Int:
        """Words of the head."""
        var at = len(self.head)
        self.head.extend(words.copy())
        return HEAD_AT + at

    def constant(mut self, word: D64, count: Int) -> Int:
        """A row of one number."""
        return self.put(List[UInt64](length=count, fill=word))

    def array(mut self, address: Int, count: Int, dtype_word: Int = 0) -> Int:
        """A caller's array of float64 numbers in the room (at most DLR_ARRAYS of them). `dtype_word`, the array's own, says whether
        it lies on the device (core/device_write.mojo) and whether its numbers there are float32, which are read as float64."""
        if on_device(dtype_word):
            self.lent |= 1 << len(self.arrays)
            if (dtype_word & ~DEVICE_ARRAY_BIT) == MEMBER_F32:
                self.lent |= 1 << (LENT_RECAST + len(self.arrays))
        var at = self.hold(count)
        self.arrays.append(address)
        self.array_places.append(at)
        self.array_places.append(count)
        return at

    def answer(mut self, at: Int, address: Int, count: Int):
        """`count` words of the room written out at the end (at most DLR_ANSWERS times)."""
        self.answers.append(address)
        self.answer_places.append(at)
        self.answer_places.append(count)

    def array_of[dtype: DType](mut self, values: List[Scalar[dtype]]) -> Int:
        """`array` of a list the caller keeps past the run."""
        return self.array(Int(values.unsafe_ptr()), len(values))

    def breaks(mut self, values: Int, count: Int, rule: Int, zero: Int, dst: Int):
        """How many of `count` numbers (or rows of two) at `values` break `rule` (core/dist_law_cells.mojo BREAKS_*), a float64 at
        `dst`; `zero`: a row of one 0."""
        var blocks = max((count + LAW_SUM_BLOCK - 1) // LAW_SUM_BLOCK, 1)
        var parts = self.hold(blocks)
        self.cell(DLC_BREAKS, blocks, values, count, rule, parts)
        self.cell(DLC_FOLD, 1, parts, blocks, 1, zero, dst)

    def answer_into[dtype: DType](mut self, at: Int, mut to: List[Scalar[dtype]]):
        """`answer` into a list the caller reads after the run: as many words as it holds."""
        self.answer(at, Int(to.unsafe_ptr()), len(to))

    def cell(mut self, code: Int, units: Int, i0: Int = 0, i1: Int = 0, i2: Int = 0, i3: Int = 0, i4: Int = 0, i5: Int = 0,
             i6: Int = 0, i7: Int = 0, i8: Int = 0, i9: Int = 0, i10: Int = 0, i11: Int = 0, i12: Int = 0):
        var words: List[Int] = [DLS_CELL, code, units, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12]
        self.steps.extend(words^)

    def base(mut self, law: Law, k: Int, method: Int, plan: Int, units: Int, points: Int, dst: Int):
        """Method `method` of component k's base law at the points (a law with a fourth shape parameter: `_with_fourth`)."""
        var place = plan
        if law.parts[k].fourth():
            place = self._with_fourth(law, k, plan)
        var words: List[Int] = [DLS_BASE, law.parts[k].base, units, method, place, law.row(law.parts[k].at + CW_S1),
                                law.count, points, dst, 0, 0, 0, 0, 0, 0, 0]
        self.steps.extend(words^)

    def summary(mut self, law: Law, k: Int, kind: Int, plan: Int, order: Int, loc: Int, scale: Int, dst: Int):
        var place = plan
        if law.parts[k].fourth():
            place = self._with_fourth(law, k, plan)
        var words: List[Int] = [DLS_SUMMARY, law.parts[k].base, law.count, kind, place, law.row(law.parts[k].at + CW_S1),
                                law.count, order, loc, scale, dst, 0, 0, 0, 0, 0]
        self.steps.extend(words^)

    def _with_fourth(mut self, law: Law, k: Int, plan: Int) -> Int:
        """(lane w815) The plan at `plan` again with the plan words of a fourth shape parameter and room behind it for that
        parameter's row, and the step that copies component k's row there: the laws' own tables read a fourth shape after the
        plan (core/special_tails_eval.mojo `plan_fourth`), so no kernel has one more argument. Host side, once per step made,
        for a law with four shape parameters alone; two components of one such plan each copy their own row before their step."""
        var found = -1
        for j in range(len(self.plan_places)):  # small-loop(the plans of one call)
            if self.plan_places[j] == plan:
                found = j
        if found < 0:
            return plan
        var key = self.plan_keys[found].copy()
        var rank = key[1]
        var shape = List[Int]()
        for d in range(rank):  # small-loop(the elements' axes)
            shape.append(key[4 + d])
        var over = List[Int]()
        for d in range(4 + rank, len(key)):  # small-loop(the law's axes)
            over.append(key[d])
        var wide = self.plan(Spread(key[0], shape^), over, (key[2] & 1) != 0, key[3] != 0, True)
        self.copy_to(law.row(law.parts[k].load_word()), wide + TAILS_PLAN_WORDS, law.count)
        return wide

    def repeat(mut self, count: Int) -> Int:
        """The steps up to `repeat_end` run `count` times."""
        var words: List[Int] = [DLS_REPEAT, count, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        self.steps.extend(words^)
        return len(self.steps)

    def repeat_end(mut self, begin: Int):
        self.steps[begin - DLS_WORDS + 2] = (len(self.steps) - begin) // DLS_WORDS

    def plan(mut self, at: Spread, over: List[Int], discrete: Bool = False, summary: Bool = False, fourth: Bool = False) -> Int:
        """The plan of elements over a law of shape `over`: operand 0 the elements' own array (a summary's order: one word), 1,
        2 and the third shape (5, or 4 of a discrete law) a law's rows, 3 and 4 of a summary loc and scale. `fourth` (lane
        w815, `_with_fourth`): the plan words of a fourth shape parameter over the law's shape too, and as many words behind
        the plan as the law has parameters, which a step fills."""
        var key: List[Int] = [at.runs, len(at.shape), (1 if discrete else 0) + (2 if fourth else 0), 1 if summary else 0]
        key.extend(at.shape.copy())
        key.extend(over.copy())
        for k in range(len(self.plan_keys)):  # small-loop(the plans of one call)
            if same_ints(self.plan_keys[k], key):
                return self.plan_places[k]
        var extents = List[Int]()
        if at.runs > 1:
            extents.append(at.runs)
        extents.extend(at.shape.copy())
        var words = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
        words[TP_N] = UInt64(at.count())
        words[TP_RANK] = UInt64(len(extents))
        for d in range(len(extents)):  # small-loop(the axes)
            words[TP_EXT + d] = UInt64(extents[d])
        for k in range(TAILS_OPERANDS):  # small-loop(the operand slots)
            words[TP_OPS + k * TP_OP_WORDS + TP_MODE] = UInt64(TM_ABSENT)
        words[TP_OPS + 4 * TP_OP_WORDS + TP_DEFAULT] = D64_ONE
        var first = List[Int]()  # (a list of its own: the call takes it beside `extents`)
        if not summary:
            first = extents.copy()
        _put_operand(words, 0, first, MEMBER_F64, extents)
        _put_operand(words, 1, over, MEMBER_F64, extents)
        _put_operand(words, 2, over, MEMBER_F64, extents)
        _put_operand(words, 4 if discrete else 5, over, MEMBER_F64, extents)
        if summary and not discrete:
            _put_operand(words, 3, over, MEMBER_F64, extents)
            _put_operand(words, 4, over, MEMBER_F64, extents)
        if fourth:
            _put_operand_at(words, TP_FOURTH, over, MEMBER_F64, extents)
            var held = f5_count(over)
            words[TP_BEYOND] = UInt64(held)
            for _ in range(held):  # small-loop(the law's parameters: the row a step copies here)
                words.append(UInt64(0))
        var place = self.put(words)
        self.plan_keys.append(key^)
        self.plan_places.append(place)
        return place

    def broadcast(mut self, address: Int, shape: List[Int], to: List[Int], dtype_word: Int) -> Int:
        """A caller's array over a broader shape; its dtype word: `array`."""
        var given = self.array(address, f5_count(shape), dtype_word)
        return self.spread(given, shape, to)

    def spread(mut self, given: Int, shape: List[Int], to: List[Int]) -> Int:
        if same_ints(shape, to):
            return given
        var n = f5_count(to)
        var words = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
        words[TP_N] = UInt64(n)
        words[TP_RANK] = UInt64(len(to))
        for d in range(len(to)):  # small-loop(the axes)
            words[TP_EXT + d] = UInt64(to[d])
        _put_operand(words, 0, shape, MEMBER_F64, to)
        var plan = self.put(words)
        var dst = self.hold(n)
        self.cell(DLC_PUT, n, plan, given, dst)
        return dst

    def copy_of(mut self, src: Int, count: Int) -> Int:
        """`count` words of the room again."""
        var dst = self.hold(count)
        self.copy_to(src, dst, count)
        return dst

    def copy_to(mut self, src: Int, dst: Int, count: Int):
        var flat = List[Int](length=1, fill=count)
        var none = List[Int]()
        self.cell(DLC_PUT, count, self.plan(Spread(1, flat^), none), src, dst)

    def run(mut self, compute: NativeDescriptorCall) raises:
        """The head behind the room, then the whole list on this library's column."""
        for k in range(len(self.steps)):  # small-loop(the steps' words, sixteen a step)
            if self.steps[k] >= HEAD_AT:
                self.steps[k] = self.steps[k] - HEAD_AT + self.room
        var addresses: List[Int] = [Int(self.head.unsafe_ptr()), Int(self.steps.unsafe_ptr())]
        var ints: List[Int] = [len(self.head), self.room + len(self.head), len(self.steps) // DLS_WORDS]
        for k in range(DLR_ARRAYS):  # small-loop(the arrays' slots)
            addresses.append(self.arrays[k] if k < len(self.arrays) else 0)
            ints.append(self.array_places[2 * k] if k < len(self.arrays) else 0)
            ints.append(self.array_places[2 * k + 1] if k < len(self.arrays) else 0)
        for k in range(DLR_ANSWERS):  # small-loop(the answers' slots)
            var given = k < len(self.answers)
            var at = self.answer_places[2 * k] if given else 0
            addresses.append(self.answers[k] if given else 0)
            ints.append(at - HEAD_AT + self.room if at >= HEAD_AT else at)
            ints.append(self.answer_places[2 * k + 1] if given else 0)
        ints.append(self.lent)
        ints.append(self.out_word)
        _ = native_descriptor_call(compute, 0, addresses, ints, List[Float64]())
        _ = len(self.head)  # (read by the companion through their addresses: named again past the call)
        _ = len(self.steps)


# ================================================================ a chain of transformations


struct Chain(Movable):
    """The points of each level of a component's transformations, the base's first, and each level's runs."""

    var points: List[Int]
    var runs: List[Int]

    def __init__(out self, var points: List[Int], var runs: List[Int]):
        self.points = points^
        self.runs = runs^


def _chain(mut r: LawRun, law: Law, k: Int, at: Spread, y: Int) -> Chain:
    """The points y back through component k's transformations."""
    var n = f5_count(at.shape)
    var depth = len(law.parts[k].ops)
    var points = List[Int](length=depth + 1, fill=y)
    var runs = List[Int](length=depth + 1, fill=at.runs)
    for back in range(depth):  # driver-loop: over the component's transformations, the last first
        var j = depth - 1 - back
        var op = law.parts[k].ops[j]
        runs[j] = runs[j + 1] * (2 if op == DLO_ABS else 1)
        var plan = r.plan(Spread(runs[j + 1], at.shape.copy()), law.shape)
        points[j] = r.hold(runs[j] * n)
        r.cell(DLC_POINT + op, runs[j] * n, plan, law.row(law.parts[k].op_word(j)), law.count, points[j + 1], points[j],
               runs[j + 1] * n)
    return Chain(points^, runs^)


def _table_rows(part: LawPart) -> Int:
    return (part.load - 3) // 4 if part.base == DL_HIST else part.load // 4


def _base_tails(mut r: LawRun, law: Law, k: Int, at: Spread, z: Int, log: Bool) -> Pair:
    var n = at.count()
    var f = r.hold(n)
    var s = r.hold(n)
    if law.parts[k].is_table():
        var cell = DLC_HIST_TAILS if law.parts[k].base == DL_HIST else DLC_POINTS_TAILS
        r.cell(cell, n, r.plan(at, law.shape), law.row(law.parts[k].load_word()), law.count, _table_rows(law.parts[k]), z, f, s)
    else:
        var discrete = law.parts[k].is_discrete()
        var plan = r.plan(at, law.shape, discrete)
        r.base(law, k, ST_LOGCDF if log and not discrete else ST_CDF, plan, n, z, f)
        r.base(law, k, ST_LOGSF if log and not discrete else ST_SF, plan, n, z, s)
        if not discrete:
            return Pair(f, s)
    if log:
        r.cell(DLC_TO_LOGS, n, f, s)
    return Pair(f, s)


def _tails_forth(mut r: LawRun, law: Law, k: Int, j: Int, at: Spread, chain: Chain, t: Pair, log: Bool):
    """The tails of transformation j's base as its own."""
    var op = law.parts[k].ops[j]
    if op == DLO_EXP or op == DLO_LOG or op == DLO_POWER:
        return  # (rising maps: the tails are the base's)
    var n = chain.runs[j + 1] * f5_count(at.shape)
    var plan = r.plan(Spread(chain.runs[j + 1], at.shape.copy()), law.shape)
    var body = DLO_TRUNC if op == DLO_TRUNC_FAR else op
    r.cell((DLC_LOGS if log else DLC_TAILS) + body, n, plan, law.row(law.parts[k].op_word(j)), law.count,
           chain.points[j + 1], t.low, t.high, n)


def _part_tails(mut r: LawRun, law: Law, k: Int, at: Spread, y: Int, log: Bool) -> Pair:
    var chain = _chain(r, law, k, at, y)
    var t = _base_tails(r, law, k, Spread(chain.runs[0], at.shape.copy()), chain.points[0], log)
    for j in range(len(law.parts[k].ops)):  # driver-loop: over the component's transformations
        _tails_forth(r, law, k, j, at, chain, t, log)
    return t


def law_tails(mut r: LawRun, law: Law, at: Spread, y: Int, log: Bool) -> Pair:
    """F and S of the law at the points y, or their logarithms."""
    if len(law.parts) == 1:
        return _part_tails(r, law, 0, at, y, log)
    var n = at.count()
    var total = Pair(r.hold(n), r.hold(n))
    var cell = DLC_LOG_MIX if log else DLC_MIX
    var plan = r.plan(at, law.shape)
    for k in range(len(law.parts)):  # driver-loop: over the mixture's components
        var t = _part_tails(r, law, k, at, y, log)
        var weight = law.row(law.parts[k].at + CW_WEIGHT)
        r.cell(cell, n, plan, weight, t.low, total.low, 1 if k == 0 else 0)
        r.cell(cell, n, plan, weight, t.high, total.high, 1 if k == 0 else 0)
    return total


def _part_density(mut r: LawRun, law: Law, k: Int, at: Spread, y: Int) -> Int:
    var chain = _chain(r, law, k, at, y)
    var base = Spread(chain.runs[0], at.shape.copy())
    var n = base.count()
    var d = r.hold(n)
    if law.parts[k].is_table():
        var cell = DLC_HIST_DENSITY if law.parts[k].base == DL_HIST else DLC_POINTS_MASS
        r.cell(cell, n, r.plan(base, law.shape), law.row(law.parts[k].load_word()), law.count, _table_rows(law.parts[k]),
               chain.points[0], d)
    else:
        r.base(law, k, ST_LOGPDF, r.plan(base, law.shape, law.parts[k].is_discrete()), n, chain.points[0], d)
    var last = -1  # the last order statistic, whose density needs the tails beneath it
    for j in range(len(law.parts[k].ops)):  # small-loop(the transformations)
        if law.parts[k].ops[j] == DLO_ORDER:
            last = j
    var t = Pair(0, 0)
    if last >= 0:
        t = _base_tails(r, law, k, base, chain.points[0], True)
    for j in range(len(law.parts[k].ops)):  # driver-loop: over the component's transformations
        var op = law.parts[k].ops[j]
        var m = chain.runs[j + 1] * f5_count(at.shape)
        var body = DLO_TRUNC if op == DLO_TRUNC_FAR else op
        r.cell(DLC_DENSITY + body, m, r.plan(Spread(chain.runs[j + 1], at.shape.copy()), law.shape),
               law.row(law.parts[k].op_word(j)), law.count, chain.points[j + 1], chain.points[j], d, m, t.low, t.high)
        if j < last:
            _tails_forth(r, law, k, j, at, chain, t, True)
    return d


def law_density(mut r: LawRun, law: Law, at: Spread, y: Int) -> Int:
    """The log density (of a discrete law the log mass) at the points y."""
    if len(law.parts) == 1:
        return _part_density(r, law, 0, at, y)
    var n = at.count()
    var total = r.hold(n)
    var plan = r.plan(at, law.shape)
    for k in range(len(law.parts)):  # driver-loop: over the mixture's components
        var d = _part_density(r, law, k, at, y)
        r.cell(DLC_LOG_MIX, n, plan, law.row(law.parts[k].at + CW_WEIGHT), d, total, 1 if k == 0 else 0)
    return total


def law_density_itself(mut r: LawRun, law: Law, at: Spread, y: Int) -> Int:
    """(lane w820) The density (of a discrete law the mass) of a plain law that is no table, by its base's own formula and not
    as the exponential of its logarithm: over the size of the one scale."""
    var n = at.count()
    var chain = _chain(r, law, 0, at, y)
    var plan = r.plan(at, law.shape, law.parts[0].is_discrete())
    var d = r.hold(n)
    r.base(law, 0, ST_PDF, plan, n, chain.points[0], d)
    if len(law.parts[0].ops) > 0:
        var loc = r.hold(law.count)
        var scale = r.hold(law.count)
        var sign = r.hold(law.count)
        r.cell(DLC_UPRIGHT, law.count, 0, law.row(law.parts[0].op_word(0)), law.count, loc, scale, sign)
        var over = r.hold(n)
        r.cell(DLC_ACROSS, n, r.plan(at, law.shape), scale, over)
        r.cell(DLC_STANDARD, n, d, over, 2)  # (over the square of the scale's root)
    return d


def law_ends(mut r: LawRun, law: Law) -> Pair:
    """The ends of the support, a row each."""
    var first = law.row(law.parts[0].corner_word())
    if len(law.parts) == 1:
        return Pair(first, first + law.count)
    var ends = Pair(r.hold(law.count), r.hold(law.count))
    for k in range(len(law.parts)):  # driver-loop: over the mixture's components
        var low = law.row(law.parts[k].corner_word())
        r.cell(DLC_ENDS, law.count, low, low + law.count, ends.low, ends.high, 1 if k == 0 else 0)
    return ends


# ================================================================ quantiles and draws


def _closed_quantile(mut r: LawRun, law: Law, at: Spread, given: Pair) -> Int:
    """The numbers of the probabilities `given` of a law of one component with a closed chain."""
    var n = at.count()
    var plan = r.plan(at, law.shape)
    var t = given
    var ops = len(law.parts[0].ops)
    for j in range(ops):  # small-loop(does a transformation change a probability?)
        var op = law.parts[0].ops[j]
        if op == DLO_AFFINE or op == DLO_TRUNC or op == DLO_ORDER or op == DLO_RECIP:
            t = Pair(r.copy_of(given.low, n), r.copy_of(given.high, n))
            break
    for back in range(ops):  # driver-loop: over the transformations, the last first
        var j = ops - 1 - back
        var op = law.parts[0].ops[j]
        if op == DLO_AFFINE or op == DLO_TRUNC or op == DLO_ORDER or op == DLO_RECIP:
            r.cell(DLC_BACK + op, n, plan, law.row(law.parts[0].op_word(j)), law.count, t.low, t.high)
    var x = r.hold(n)
    if law.parts[0].is_table():
        var cell = DLC_HIST_QUANTILE if law.parts[0].base == DL_HIST else DLC_POINTS_QUANTILE
        r.cell(cell, n, plan, law.row(law.parts[0].load_word()), law.count, _table_rows(law.parts[0]), t.low, t.high, x)
    elif law.parts[0].is_discrete():
        r.base(law, 0, ST_PPF, r.plan(at, law.shape, True), n, t.low, x)
    else:
        var by_low = r.hold(n)
        var by_high = r.hold(n)
        # (each element's quantile by its smaller tail alone: in the other array it is NaN, which a base answers at once)
        r.cell(DLC_SIDES, n, t.low, t.high, by_low, by_high)
        r.base(law, 0, ST_PPF, plan, n, by_low, by_low)
        r.base(law, 0, ST_ISF, plan, n, by_high, by_high)
        r.cell(DLC_PICK, n, t.low, t.high, by_low, by_high, x)
    forth(r, law, 0, at, x)
    return x


def forth(mut r: LawRun, law: Law, first: Int, at: Spread, x: Int):
    """Numbers of the base (or of transformation `first` - 1) through the transformations from `first` on."""
    if first >= len(law.parts[0].ops):
        return
    var n = at.count()
    var plan = r.plan(at, law.shape)
    for j in range(first, len(law.parts[0].ops)):  # driver-loop: over the component's transformations
        var op = law.parts[0].ops[j]
        if op != DLO_ORDER:
            r.cell(DLC_FORTH + (DLO_TRUNC if op == DLO_TRUNC_FAR else op), n, plan,
                   law.row(law.parts[0].op_word(j)), law.count, x)


def _searched_quantile(mut r: LawRun, law: Law, at: Spread, wanted: Pair, ends: Pair, log: Bool) -> Int:
    """The least number whose probability is reached, by 64 halvings; `wanted` the tails, or with `log` their logarithms."""
    var n = at.count()
    var low = r.hold(n)
    var high = r.hold(n)
    var x = r.hold(n)
    r.cell(DLC_SEARCH, n, r.plan(at, law.shape), ends.low, ends.high, low, high)
    var begin = r.repeat(SEARCH_ROUNDS)
    r.cell(DLC_MIDDLE, n, low, high, x)
    var t = law_tails(r, law, at, x, log)
    r.cell(DLC_HALVE, n, low, high, t.low, t.high, wanted.low, wanted.high)
    r.repeat_end(begin)
    r.cell(DLC_MIDDLE, n, low, high, x)
    return x


def quantile_of_tails(mut r: LawRun, law: Law, at: Spread, given: Pair, ends: Pair) -> Int:
    """The numbers of the probabilities `given` (lower and upper tails): closed, or searched."""
    if not law.searched():
        return _closed_quantile(r, law, at, given)
    if not law.far():
        return _searched_quantile(r, law, at, given, ends, False)
    var n = at.count()
    var logs = Pair(r.copy_of(given.low, n), r.copy_of(given.high, n))
    r.cell(DLC_TO_LOGS, n, logs.low, logs.high)
    return _searched_quantile(r, law, at, logs, ends, True)


#: what `law_quantile` is given: the lower tail, the upper one, or the logarithm of one
comptime GIVEN_LOWER = 0
comptime GIVEN_UPPER = 1
comptime GIVEN_LOG_LOWER = 2
comptime GIVEN_LOG_UPPER = 3


def law_quantile_closed(law: Law, kind: Int) -> Bool:
    """`law_quantile` answers these by the closed chain and not by its search."""
    return (kind < GIVEN_LOG_LOWER and not law.searched()
            and not (law.discrete() and kind == GIVEN_UPPER and not law.parts[0].is_table()))


def law_quantile(mut r: LawRun, law: Law, at: Spread, p: Int, kind: Int, by_search: Bool = False) -> Int:
    """The numbers of the probabilities p (GIVEN_*): NaN outside their range, the ends of the support at its ends. `by_search`
    (lane w820, SciPy's method='inversion'): the search where the chain is closed too."""
    var n = at.count()
    var ends = law_ends(r, law)
    var given = Pair(r.hold(n), r.hold(n))
    r.cell(DLC_PAIR if kind < GIVEN_LOG_LOWER else DLC_LOG_PAIR, n, p, given.low, given.high, kind % 2)
    var x: Int
    if kind >= GIVEN_LOG_LOWER:
        x = _searched_quantile(r, law, at, given, ends, True)
    elif not law.searched() and (by_search or not law_quantile_closed(law, kind)):
        x = _searched_quantile(r, law, at, given, ends, False)  # (a discrete base's isf: the first number past the tail)
    else:
        x = quantile_of_tails(r, law, at, given, ends)
    r.cell(DLC_AT_ENDS, n, r.plan(at, law.shape), ends.low, ends.high, p, x, kind)
    return x


def _part_draws(mut r: LawRun, law: Law, k: Int, at: Spread, given: Pair) -> Int:
    """Component k's number of each uniform: |x| and the maps past the last truncation and order statistic are applied to the
    number itself, which has their law."""
    var kept = 0
    for j in range(len(law.parts[k].ops)):  # small-loop(the transformations)
        var op = law.parts[k].ops[j]
        if op == DLO_TRUNC or op == DLO_TRUNC_FAR or op == DLO_ORDER:
            kept = j + 1
    var inner = law.alone(k, kept)
    var ends = Pair(r.constant(D64_NEG_INF, law.count), r.constant(D64_INF, law.count))
    var x = quantile_of_tails(r, inner, at, given, ends)
    var whole = law.alone(k, len(law.parts[k].ops))
    forth(r, whole, kept, at, x)
    return x


def law_draws(mut r: LawRun, law: Law, at: Spread, seed: UInt64, cumulative: List[UInt64]) -> Int:
    """A draw an element: the uniform of its place in the seed's stream through the quantile; a mixture's component by a second
    uniform between the `cumulative` weights."""
    var n = at.count()
    var word = r.constant(seed, 1)
    var given = Pair(r.hold(n), r.hold(n))
    r.cell(DLC_UNIFORM, n, word, given.low, 0, given.high)
    if len(law.parts) == 1:
        return _part_draws(r, law, 0, at, given)
    var chosen = r.hold(n)
    r.cell(DLC_UNIFORM, n, word, chosen, n, r.hold(n))
    var bounds = r.put(cumulative)
    var x = r.hold(n)
    for k in range(len(law.parts)):  # driver-loop: over the mixture's components
        var one = _part_draws(r, law, k, at, given)
        r.cell(DLC_CHOOSE, n, chosen, one, 0, x, bounds + k, bounds + k + 1, 1 if k == 0 else 0)
    return x


# ================================================================ means


struct Nodes(ImplicitlyCopyable, Movable):
    """The nodes of a component's integral: their number a parameter, tails, weights and numbers."""

    var count: Int
    var tails: Pair
    var weights: Int
    var numbers: Int

    def __init__(out self, count: Int, tails: Pair, weights: Int, numbers: Int):
        self.count = count
        self.tails = tails
        self.weights = weights
        self.numbers = numbers


def _rule_weight() -> D64:
    """The sum of the rule's weights (the same word on every column: core/d64_words.mojo)."""
    var total = D64_ZERO
    for j in range(LAW_NODES):  # small-loop(the rule's nodes, once per call)
        total = dadd(total, quantile_node(j - QUANTILE_LOW)[1])
    return total


struct LawMeans(Movable):
    """The means of one law over its parameters, a row each; what several of them need is made once."""

    var law: Law
    var zero: Int
    var ends: Pair
    #: each component's mean, variance, skewness and excess kurtosis, and its nodes: -1 until they are made
    var firsts: List[Int]
    var nodes: List[Nodes]
    var corners: Int
    var corner_count: Int
    var whole: Int
    #: (lane w820, SciPy's method='quadrature') every mean is the integral over the nodes, a base law's too
    var by_nodes: Bool

    def __init__(out self, mut r: LawRun, var law: Law, by_nodes: Bool = False):
        self.by_nodes = by_nodes
        self.zero = r.constant(D64_ZERO, law.count)
        self.ends = law_ends(r, law)
        self.firsts = List[Int](length=4 * len(law.parts), fill=-1)
        self.nodes = List[Nodes]()
        for _ in range(len(law.parts)):  # small-loop(the components)
            self.nodes.append(Nodes(0, Pair(0, 0), 0, 0))
        self.corners = -1
        self.corner_count = 0
        self.whole = 0
        self.law = law^

    def _batch(self) -> Spread:
        return Spread(1, self.law.shape.copy())

    def _own(self, k: Int) -> Bool:
        """Component k's means come from its base's own summaries or its table's rows (the sum over a table of points is what
        the integral is there)."""
        return self.law.parts[k].plain() and (not self.by_nodes or self.law.parts[k].base == DL_POINTS)

    def _sorted_corners(mut self, mut r: LawRun):
        """Every component's corners, rising, once per call."""
        if self.corners >= 0:
            return
        var count = self.law.count
        var held = 0
        for k in range(len(self.law.parts)):  # small-loop(the components)
            held += self.law.parts[k].corners
        self.corner_count = held
        self.corners = r.hold(held * count)
        var at = self.corners
        for k in range(len(self.law.parts)):  # driver-loop: over the components
            var words = self.law.parts[k].corners * count
            r.copy_to(self.law.row(self.law.parts[k].corner_word()), at, words)
            at += words
        r.cell(DLC_SORT, count, self.corners, held, count)
        self.whole = r.constant(_rule_weight(), 1)

    def component_nodes(mut self, mut r: LawRun, k: Int) -> Nodes:
        """Component k's nodes: between two corners and on each side of 1/2 the rule of core/contin_laws_moments.mojo."""
        if self.nodes[k].count > 0:
            return self.nodes[k]
        self._sorted_corners(r)
        var alone = self.law.alone(k, len(self.law.parts[k].ops))
        var count = self.law.count
        var at = Spread(self.corner_count, self.law.shape.copy())
        var log = alone.far()
        var t = law_tails(r, alone, at, self.corners, log)
        if log:
            r.cell(DLC_EXP, at.count(), t.low, t.low)
            r.cell(DLC_EXP, at.count(), t.high, t.high)
        var runs = 2 * (self.corner_count - 1) * LAW_NODES
        var spread = Spread(runs, self.law.shape.copy())
        var n = runs * count
        var tails = Pair(r.hold(n), r.hold(n))
        var weights = r.hold(n)
        r.cell(DLC_NODE, n, t.low, t.high, count, tails.low, tails.high, weights)
        var ends = Pair(alone.row(alone.parts[0].corner_word()), alone.row(alone.parts[0].corner_word()) + count)
        var numbers = quantile_of_tails(r, alone, spread, tails, ends)
        self.nodes[k] = Nodes(runs, tails, weights, numbers)
        return self.nodes[k]

    def _reduced(mut self, mut r: LawRun, k: Int, values: Int) -> Int:
        """The mean of values at component k's nodes."""
        var nodes = self.nodes[k]
        var dst = r.hold(self.law.count)
        r.cell(DLC_REDUCE, self.law.count, nodes.weights, values, nodes.count, self.law.count, self.whole, nodes.tails.low,
               nodes.tails.high, self.ends.low, dst)
        return dst

    def _power(mut self, mut r: LawRun, k: Int, centre: Int, n: Int) -> Int:
        """E (y - centre)^n of component k over its nodes."""
        var nodes = self.component_nodes(r, k)
        var at = Spread(nodes.count, self.law.shape.copy())
        var values = r.hold(at.count())
        r.cell(DLC_POWERS, at.count(), r.plan(at, self.law.shape), centre, nodes.numbers, values, n)
        return self._reduced(r, k, values)

    def _affine(self, k: Int) -> Int:
        """The row of component k's one shift and scale, -1 for none."""
        return self.law.row(self.law.parts[k].op_word(0)) if len(self.law.parts[k].ops) > 0 else -1

    def _table(mut self, mut r: LawRun, k: Int, centre: Int, n: Int) -> Int:
        """E (y - centre)^n of a table, shifted and scaled."""
        var count = self.law.count
        var row = self._affine(k)
        var loc = row + count if row >= 0 else self.zero
        var scale = row + 2 * count if row >= 0 else r.constant(D64_ONE, count)
        var dst = r.hold(count)
        r.cell(DLC_HIST_MOMENT if self.law.parts[k].base == DL_HIST else DLC_POINTS_MOMENT, count,
               self.law.row(self.law.parts[k].load_word()), count, _table_rows(self.law.parts[k]), loc, scale, centre, n, dst)
        return dst

    def _base(mut self, mut r: LawRun, k: Int, kind: Int, order: Int) -> Int:
        """A summary of a base law, shifted and scaled: the mean, the variance, the skewness, the excess kurtosis, a raw moment
        or the entropy, of a positive scale, then the sign."""
        var count = self.law.count
        var discrete = self.law.parts[k].is_discrete()
        var loc = r.hold(count)
        var scale = r.hold(count)
        var sign = r.hold(count)
        r.cell(DLC_UPRIGHT, count, 0, self._affine(k), count, loc, scale, sign)
        var dst = r.hold(count)
        r.summary(self.law, k, kind, r.plan(self._batch(), self.law.shape, discrete, True), r.constant(dw(Float64(order)), 1),
                  loc, scale, dst)
        if discrete and kind == DK_MEAN:
            # (a discrete law's summaries read no shift: it is the mean's alone)
            var centre = self._minus(r, loc)
            r.cell(DLC_POWERS, count, r.plan(self._batch(), self.law.shape), centre, dst, dst, 1)
        var power = 1 if kind == DK_MEAN or kind == DK_SKEW else (order if kind == DK_MOMENT else 0)
        r.cell(DLC_SIGNED, count, sign, dst, power)
        return dst

    def _minus(self, mut r: LawRun, row: Int) -> Int:
        """Minus a row."""
        var dst = r.copy_of(row, self.law.count)
        r.cell(DLC_SIGNED, self.law.count, r.constant(dw(-1.0), self.law.count), dst, 1)
        return dst

    def _first(mut self, mut r: LawRun, k: Int, which: Int) -> Int:
        """Component k's mean (0), variance (1), skewness (2) or excess kurtosis (3) of a plain base law."""
        if self.firsts[4 * k + which] < 0:
            var kind = DK_MEAN if which == 0 else (DK_VAR if which == 1 else (DK_SKEW if which == 2 else DK_KURT))
            var made = self._base(r, k, kind, 0)
            self.firsts[4 * k + which] = made
        return self.firsts[4 * k + which]

    def _part_about(mut self, mut r: LawRun, k: Int, centre: Int, n: Int) -> Int:
        """E (y - centre)^n of component k."""
        if self._own(k):
            if self.law.parts[k].is_table():
                return self._table(r, k, centre, n)
            if n <= 4:
                var mean = self._first(r, k, 0)
                var spread = self._first(r, k, 1)
                var skew = self._first(r, k, 2) if n >= 3 else self.zero
                var kurt = self._first(r, k, 3) if n >= 4 else self.zero
                var dst = r.hold(self.law.count)
                r.cell(DLC_ABOUT, self.law.count, mean, spread, skew, kurt, centre, dst, n)
                return dst
        return self._power(r, k, centre, n)

    def _mixed(mut self, mut r: LawRun, parts: List[Int]) -> Int:
        """The weighted sum of a row a component."""
        if len(parts) == 1:
            return parts[0]
        var total = r.hold(self.law.count)
        var plan = r.plan(self._batch(), self.law.shape)
        for k in range(len(parts)):  # driver-loop: over the components
            r.cell(DLC_MIX, self.law.count, plan, self.law.row(self.law.parts[k].at + CW_WEIGHT),
                   parts[k], total, 1 if k == 0 else 0)
        return total

    def about(mut self, mut r: LawRun, centre: Int, n: Int) -> Int:
        """E (y - centre)^n of the law, a row."""
        var parts = List[Int]()
        for k in range(len(self.law.parts)):  # driver-loop: over the components
            var one = self._part_about(r, k, centre, n)
            parts.append(one)
        return self._mixed(r, parts)

    def mean(mut self, mut r: LawRun) -> Int:
        var parts = List[Int]()
        for k in range(len(self.law.parts)):  # driver-loop: over the components
            var plain = self._own(k) and not self.law.parts[k].is_table()
            var one = self._first(r, k, 0) if plain else self._part_about(r, k, self.zero, 1)
            parts.append(one)
        return self._mixed(r, parts)

    def raw(mut self, mut r: LawRun, n: Int) -> Int:
        """E y^n: a base law's own closed form where it has one."""
        if n == 1:
            return self.mean(r)
        var parts = List[Int]()
        for k in range(len(self.law.parts)):  # driver-loop: over the components
            var closed = self.law.parts[k].plain() and not self.law.parts[k].is_table() and not self.law.parts[k].is_discrete()
            var one = self._base(r, k, DK_MOMENT, n) if closed else self._part_about(r, k, self.zero, n)
            parts.append(one)
        return self._mixed(r, parts)

    def shape_of(mut self, mut r: LawRun, which: Int) -> Int:
        """(lane w820, SciPy's method='formula') The skewness (2) or the excess kurtosis (3) of one plain base law, its own
        closed form: a fresh row."""
        return r.copy_of(self._first(r, 0, which), self.law.count)

    def entropy(mut self, mut r: LawRun) -> Int:
        """- E log f(y), over each component's nodes for a mixture."""
        var one = len(self.law.parts) == 1
        if one and self._own(0):
            if not self.law.parts[0].is_table():
                return self._base(r, 0, DK_ENTROPY, 0)
            var count = self.law.count
            var scale = r.hold(count)
            r.cell(DLC_UPRIGHT, count, 0, self._affine(0), count, r.hold(count), scale, r.hold(count))
            var dst = r.hold(count)
            r.cell(DLC_HIST_ENTROPY if self.law.parts[0].base == DL_HIST else DLC_POINTS_ENTROPY, count,
                   self.law.row(self.law.parts[0].load_word()), count, _table_rows(self.law.parts[0]), 0, scale, 0, 0, dst)
            return dst
        var parts = List[Int]()
        for k in range(len(self.law.parts)):  # driver-loop: over the components
            var nodes = self.component_nodes(r, k)
            var at = Spread(nodes.count, self.law.shape.copy())
            var d = law_density(r, self.law, at, nodes.numbers)
            var values = r.hold(at.count())
            r.cell(DLC_SURPRISE, at.count(), d, values)
            var reduced = self._reduced(r, k, values)
            parts.append(reduced)
        return self._mixed(r, parts)


def law_window(mut r: LawRun, law: Law, first: Int, numbers: Int, centre: Int, n: Int) -> Int:
    """A sum over the `numbers` whole numbers of a discrete law from the row `first` on: E (y - centre)^n, or for n < 0 the
    entropy."""
    var at = Spread(numbers, law.shape.copy())
    var total = at.count()
    var y = r.hold(total)
    r.cell(DLC_COUNT_UP, total, first, law.count, y)
    var d = law_density(r, law, at, y)
    var values = r.hold(total)
    if n < 0:
        r.cell(DLC_SURPRISE, total, d, values)
    else:
        r.cell(DLC_POWERS, total, r.plan(at, law.shape), centre, y, values, n)
    var blocks = (numbers + LAW_SUM_BLOCK - 1) // LAW_SUM_BLOCK
    var parts = r.hold(blocks * law.count)
    r.cell(DLC_BLOCKS, blocks * law.count, d, values, numbers, law.count, parts)
    var dst = r.hold(law.count)
    r.cell(DLC_FOLD, law.count, parts, blocks, law.count, law_ends(r, law).low, dst)
    return dst


# ================================================================ the mode


def _known_mode(base: Int) -> Int:
    """Twice the standardized place of a base law's one mode, -1 where it is not known here (once per call)."""
    if base == ST_NORM or base == ST_T:
        return 0
    if base < ST_MORE or base >= DL_HIST:
        return -1
    var row = base - ST_MORE
    if row == CONT_UNIFORM:
        return 1  # (every number of it is as dense: the middle, SciPy's answer)
    if (row == CONT_LOGISTIC or row == CONT_LAPLACE or row == CONT_CAUCHY or row == CONT_GUMBEL_R or row == CONT_GUMBEL_L
            or row == CONT_EXPON or row == CONT_HALFNORM or row == CONT_HALFCAUCHY or row == LAW_HALFLOGISTIC
            or row == LAW_HYPSECANT or row == LAW_COSINE or row == LAW_SEMICIRCULAR or row == LAW_ANGLIT):
        return 0
    return -1


def law_mode_closed(law: Law) -> Bool:
    """`law_mode` answers by a base law's known mode and not by its grid (once per call that names a method)."""
    if len(law.parts) != 1 or not law.parts[0].plain() or law.parts[0].is_table():
        return False
    return _known_mode(law.parts[0].base) >= 0 or (law.parts[0].base == ST_BINOM and len(law.parts[0].ops) == 0)


def law_mode(mut r: LawRun, law: Law, by_grid: Bool = False) -> Int:
    """The densest number, a row. `by_grid` (lane w820, SciPy's method='optimization'): the grid where the mode is known too."""
    var count = law.count
    var ends = law_ends(r, law)
    var part = law.parts[0].copy()
    if not by_grid and len(law.parts) == 1 and part.plain() and not part.is_table():
        var known = _known_mode(part.base)
        var dst = r.hold(count)
        if known >= 0:
            var affine = len(part.ops) > 0
            var loc = law.row(part.op_word(0)) + count if affine else r.constant(D64_ZERO, count)
            var scale = law.row(part.op_word(0)) + 2 * count if affine else r.constant(D64_ONE, count)
            r.cell(DLC_AT_SCALE, count, loc, scale, ends.low, dst, known)
            return dst
        if part.base == ST_BINOM and len(part.ops) == 0:
            r.cell(DLC_BINOM_MODE, count, law.row(part.at + CW_S1), count, dst)
            return dst
    var from_p = r.copy_of(r.constant(D64_ZERO, count), count)
    var to_p = r.copy_of(r.constant(D64_ONE, count), count)
    var mode = r.hold(count)
    _grid_round(r, law, ends, from_p, to_p, mode, MODE_GRID)
    var begin = r.repeat(MODE_ROUNDS)
    _grid_round(r, law, ends, from_p, to_p, mode, MODE_STEP)
    r.repeat_end(begin)
    return mode


def _grid_round(mut r: LawRun, law: Law, ends: Pair, from_p: Int, to_p: Int, mode: Int, points: Int):
    """The densest of `points` quantiles between two probabilities a parameter, and its neighbours as the next two."""
    var at = Spread(points, law.shape.copy())
    var n = at.count()
    var given = Pair(r.hold(n), r.hold(n))
    r.cell(DLC_GRID, n, from_p, to_p, points, law.count, given.low, given.high)
    var x = quantile_of_tails(r, law, at, given, ends)
    r.cell(DLC_AT_ENDS, n, r.plan(at, law.shape), ends.low, ends.high, given.low, x, GIVEN_LOWER)
    var d = law_density(r, law, at, x)
    r.cell(DLC_PEAK, law.count, from_p, to_p, points, law.count, given.low, d, x, mode)
