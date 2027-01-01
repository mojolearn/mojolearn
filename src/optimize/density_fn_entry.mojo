# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.stats.rv_continuous of a density behind the C interface (lane w805, 2026-12-23; SciPy 1.18.1): the entry table
"mojolearn.stats.density.v1" (core/schema/functions/stats_density.json), beside scipy.integrate's (optimize/quad_fn_entry.mojo),
whose columns, programs and tanhsinh it uses: `density_fn_entry_v1[False]` the CPU library's, `[True]` a GPU library's.

THE DENSITY is a UserObjective's saved program (never a method of the caller's language), of y = (x - loc) / scale, then args'
numbers: what a subclass of SciPy's writes as _pdf. optimize/density_cells.mojo's module note says how each method is made of it.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: stats.<distribution>.<method> and
stats.distribution_<method> are of laws this library knows; integrate.tanhsinh gives one integral and optimize.root_scalar one
root of a program itself, not of its integral.

THE OPERATIONS: 0 support, 1 pdf, 2 logpdf, 3 cdf, 4 logcdf, 5 sf, 6 logsf, 7 ppf, 8 isf, 9 moment, 10 mean, 11 var, 12 std,
13 stats, 14 entropy, 15 median, 16 interval, 17 expect, 18 rvs, 19 the ends of the support, checked (the object's fit), 20 nnlf
(args: theta), 21 fit (args: the shapes' starts, x: the data).
THE REQUEST:
  arrays 0 .. 5   ranks at ints 0 .. 5, extents at ints 8 + 8 k: 0 args (one array a program input), 1 x, q or confidence (of
                  support: the ends), 2 loc, 3 scale, 4 lb, 5 ub; addresses 6 the size's elements, 7 stats' letters
  ints 56 .. 61   the dtype words of arrays 0 .. 5, read for where they lie: an array on the device is read there (float32 widened
                  there), and the answers stay there; 62 whether they do of a call that lent none (the schema's "device_answers").
                  theta, a fit's starts and what it holds are the host's, and so is a fit's answer
  ints 72        the density's handle; 73 expect's function's; 74 the order; 75 the seed; 76 the seed given; 77 the count of the
                  size's elements, or of the letters; 78 conditional; 79 .. 83 whether fit's f0, f1, f2, floc, fscale are given,
                  84, 85 whether its loc and scale are
  floats 0        a; 1 b (NaN: infinite); 2 xtol; 3 .. 7 f0, f1, f2, floc, fscale; 8, 9 the starts of loc and scale
THE RESULT: a RESULT this entry mints. An integral or a root that did not reach its tolerance is told once, a UserWarning.
Python-free, no state."""
from max.gpu.host import DeviceBuffer

from core.d64_words import D64_INF, D64_NAN, D64_ONE, D64_ZERO, dfrom_int, dsqrt, dv, dw
from core.device_lent import LentAnswers, device_answer_end, device_view
from core.device_write import on_device
from core.fn_entry_kit import fn_numbers, fn_text
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint
from core.member_dtypes import MEMBER_F64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.session_context import sequence_ctx
from optimize.density_cells import (
    DA_DEVIATION, DA_ENTROPY, DA_EXPECTED, DA_KEPT, DA_KURTOSIS, DA_MEAN, DA_ROOT, DA_SKEWNESS, DA_VARIANCE, DB_LOWER,
    DB_RANGE, DB_ROOT, DB_UPPER, DB_WHOLE, DF_LOG, DF_NO_LB, DF_NO_LOC, DF_NO_UB, DF_SHARE, DF_UPPER, DG_LEN, DN_ANSWER,
    DN_BEGIN, DN_FIELDS, DN_HEIGHT, DN_KEEP, DN_NEXT, DN_POINT, DN_ROOT, DP_GIVEN, DP_HALF, DP_HIGH, DP_LOW, DP_UNIFORM,
    DS_LEN, DS_STATUS, DS_UNMET, DW_ENTROPY, DW_PLAIN, DW_POWER, DW_RAW, DW_SECOND, DN_BLOCK, DN_GATHER, DN_LIKELIHOOD,
    DN_LIKELY, DN_RECORD, DN_SAMPLE, DN_SEARCH, density_place, density_row,
)
from optimize.device_quad import QuadDevice
from optimize.host.host_quad import QuadHost
from optimize.quad_adaptive import QuadProgram
from optimize.quad_column import QuadColumn
from optimize.quad_elementwise import QUAD_GOES_ON_FOLDED, ElementsThere, QuadSource, _Elements, quad_default_rtol
from optimize.quad_fn_entry import _broadcast, _program, _served, _shape, _sources_there, _wide_there, _word_there
from optimize.fn_shared import opt_objective_plan
from optimize.quad_words import QuadArgs, TS_LEN
from usermodel.lower import um_plan_header
from usermodel.words import UH_D
# (lane w815: the search step's leaf, in the place of x_prep/stats_fit.mojo, another library's units)
from x_prep.stats_search_step import (
    SEARCH_RISE, SF_SEARCH_HEAD, SFS_ENDED, sf_search_points, sf_search_rows_at, sf_search_state, sf_search_words,
)

comptime DENSITY_FN_ABI = "mojolearn.stats.density.v1"
comptime DENSITY_FN_ADDRESSES = 8
comptime DENSITY_FN_INTS = 86
comptime DENSITY_FN_FLOATS = 10
comptime DENSITY_FN_OPERATION_COUNT = 22
comptime DENSITY_FN_OPERATIONS = "0 density_support -;1 density_pdf -;2 density_logpdf -;3 density_cdf -;4 density_logcdf -;5 density_sf -;6 density_logsf -;7 density_ppf -;8 density_isf -;9 density_moment -;10 density_mean -;11 density_var -;12 density_std -;13 density_stats -;14 density_entropy -;15 density_median -;16 density_interval -;17 density_expect -;18 density_rvs -;19 density_ends -;20 density_nnlf -;21 density_fit -"

comptime _SUPPORT = 0
comptime _PDF = 1
comptime _LOGPDF = 2
comptime _CDF = 3
comptime _LOGCDF = 4
comptime _SF = 5
comptime _LOGSF = 6
comptime _PPF = 7
comptime _ISF = 8
comptime _MOMENT = 9
comptime _MEAN = 10
comptime _VAR = 11
comptime _STD = 12
comptime _STATS = 13
comptime _ENTROPY = 14
comptime _MEDIAN = 15
comptime _INTERVAL = 16
comptime _EXPECT = 17
comptime _RVS = 18
comptime _ENDS = 19
comptime _NNLF = 20
comptime _FIT = 21

comptime _A_X = 1
comptime _A_LOC = 2
comptime _A_SCALE = 3
#: the shape parameters a fit holds, in loc's slot, whose own loc is a number
comptime _A_FARGS = 2
comptime _A_SIZE = 6
comptime _A_LETTERS = 7
comptime _I_THERE = 56
comptime _I_ANSWERS = 62
comptime _I_DENSITY = 72
comptime _I_SECOND = 73
comptime _I_ORDER = 74
comptime _I_SEED = 75
comptime _I_SEED_GIVEN = 76
comptime _I_COUNT = 77
comptime _I_CONDITIONAL = 78
comptime _I_HELD = 79
comptime _I_STARTED = 84
comptime _F_HELD = 3
comptime _F_START = 8
#: a fit: the shape parameters with an argument of their own (f0, f1, f2), the values of a sample, the integers of the search's
#: step before its places, the rounds between two looks at its end, SciPy's evaluations a free parameter
comptime _NAMED_SHAPES = 3
comptime _MOST_SAMPLE = 134217728
comptime _STEP_INTS = 8
comptime _ROUNDS = 32
comptime _SEARCH_LIMIT = 200
comptime _FINITE = Float64(1.7976931348623157e308)

#: tanhsinh's levels, SciPy's defaults, and an absolute error that only an integral of 0 needs
comptime _MIN_LEVEL = 2
comptime _MAX_LEVEL = 10
comptime _ATOL = Float64(1e-300)
#: the most steps of a quantile: a bisection alone narrows a bracket of any two float64 numbers in fewer than 2,200; one of a
#: usual support in 60
comptime _MOST_STEPS = 2200
comptime _MOST_ORDER = 1024

comptime _UNMET = "the integral of the density did not reach its tolerance: the result may be inaccurate (a jump, a singularity inside the support, or an integral that has no end)"


struct _Density[C: QuadColumn](Movable):
    """One call over its elements: the column, their words, and the launches of each step."""

    var column: Self.C
    var own: _Elements
    var second: Int
    var settings: Int
    var flags: Int
    var count: Int
    var first: Int
    var now: Int
    var unmet: Bool
    var at: List[Int]                             # the answers' addresses
    var into: List[DeviceBuffer[DType.uint64]]    # and, of answers that stay on the device, views of their words there

    def __init__(out self, var plans: List[UInt64], program: QuadProgram, second: Int, slots: Int, shape: List[Int],
                 sources: List[QuadSource], count: Int, flags: Int, var settings: List[UInt64], there: ElementsThere) raises:
        """`slots` the most words an evaluation of either program holds; `there` the arrays that lie on the device."""
        self.column = Self.C(plans^)
        self.own = _Elements(QuadProgram(program.at, slots, program.inputs, program.outputs), DN_FIELDS, TS_LEN + DS_LEN,
                             len(sources))
        self.second = second
        self.flags = flags
        self.count = count
        self.first = 0
        self.now = 0
        self.unmet = False
        self.at = List[Int]()
        self.into = List[DeviceBuffer[DType.uint64]]()
        self.own.place(self.column, shape, sources, count, _MAX_LEVEL, _ATOL, quad_default_rtol(0.75), there)
        self.settings = self.own.end
        self.own.end += DG_LEN
        self.column.room(self.settings, self.own.end)
        self.column.put(self.settings, settings^)

    def part(mut self) raises -> Bool:
        """The next part of the elements' words in place (one part unless they are many); False when none is left."""
        self.first += self.now
        self.now = min(self.own.together, self.count - self.first)
        if self.now <= 0:
            return False
        self.own.spread(self.column, self.first, self.now)
        return True

    def cell[CELL: Int](mut self, programs: Int, what: Int, flags: Int, i8: Int, slots: Bool) raises:
        var a = self.own.args()
        a.i5 = what
        a.i6 = self.settings
        a.i7 = flags
        a.i8 = i8
        self.column.run[CELL](self.now, self.own.program.slots if slots else 0,
                              programs * self.own.program.slots + 40, a)

    def integral(mut self, limits: Int, kept: Int, weight: Int = DW_PLAIN, power: Int = 0, more: Int = 0,
                 tell: Bool = True) raises:
        """The weighed integral of every element over its limits, into its kept value. `tell`: read whether one ended above its
        tolerance; the elements' words gather it over the kept values 0, 1, .. of one answer (DN_KEEP), so the last one reads it."""
        self.cell[DN_BEGIN](8, limits, self.flags | more, 0, True)
        self.own.integrate[Self.C, DN_POINT](self.column, self.now, _MIN_LEVEL, _MAX_LEVEL, weight + 256 * self.flags,
                                             self.second, power)
        self.cell[DN_KEEP](0, kept, 0, 0, False)
        if tell:
            self.told()

    def told(mut self) raises:
        """Whether an element's integral ended above its tolerance."""
        if self.unmet:
            return
        var words = self.own.column(self.column, self.now, TS_LEN + DS_UNMET)
        for e in range(len(words)):  # driver-loop: over the elements' status words (whether the call has a notice)
            if words[e] != UInt64(0):
                self.unmet = True
                return

    def goes_on(mut self) raises -> Bool:
        comptime if QUAD_GOES_ON_FOLDED:
            return self.own.meets(self.column, self.now, TS_LEN + DS_STATUS, 0, False)
        var words = self.own.column(self.column, self.now, TS_LEN + DS_STATUS)
        for e in range(len(words)):  # driver-loop: over the elements' status words (whether there is a next step)
            if words[e] != UInt64(0):
                return True
        return False

    def quantile(mut self, given: Int, more: Int = 0) raises:
        """The root of every element (optimize/density_cells.mojo DN_NEXT)."""
        var flags = self.flags | more
        self.cell[DN_ROOT](0, given, flags, self.first, False)
        for _ in range(_MOST_STEPS):  # driver-loop: over the steps of the roots
            if not self.goes_on():
                break
            self.cell[DN_BEGIN](8, DB_ROOT, flags, 0, True)
            self.own.integrate[Self.C, DN_POINT](self.column, self.now, _MIN_LEVEL, _MAX_LEVEL, begun=True)  # (read above)
            self.cell[DN_NEXT](8, 0, flags, 0, True)
        self.told()

    def give(mut self, which: Int) raises:
        """The part's numbers behind the elements' words into answer `which`, in host memory or on the device; waits."""
        if len(self.into) > 0:
            var part = self.into[which].create_sub_buffer[DType.uint64](self.first, self.now)
            self.column.take_device(self.own.end, self.now, part)
            return
        self.column.take_array(self.own.end, self.now, self.at[which] + 8 * self.first)

    def answer(mut self, what: Int, which: Int, more: Int = 0) raises:
        """The answers of this part into the call's answer `which`."""
        self.column.room(self.own.end, self.own.end + self.now)
        self.cell[DN_ANSWER](0, what, self.flags | more, self.own.end, False)
        self.give(which)

    def heights(mut self, more: Int) raises:
        self.column.room(self.own.end, self.own.end + self.now)
        self.cell[DN_HEIGHT](8, 0, self.flags | more, self.own.end, True)
        self.give(0)

    def taken(mut self, what: Int) raises -> UInt64:
        """The first element's answer, for the host."""
        self.column.room(self.own.end, self.own.end + self.now)
        self.cell[DN_ANSWER](0, what, self.flags, self.own.end, False)
        return self.column.take(self.own.end, 1)[0]

    def moments(mut self, order: Int, tell: Bool = True) raises:
        """The mean of y and its central moments up to `order` into the kept values."""
        for k in range(1, order + 1):  # small-loop(the orders, at most 4)
            self.integral(DB_WHOLE, k - 1, DW_POWER, k, tell=tell and k == order)


def _absent() -> QuadSource:
    return QuadSource(0, 1, List[Int](length=8, fill=0))


def _ends(f: F5FloatPtr, where: String) raises -> List[Float64]:
    """The support: a and b, a NaN (None) the infinite one."""
    var low = f[unsafe_offset=0] if f[unsafe_offset=0] == f[unsafe_offset=0] else -dv(D64_INF)
    var high = f[unsafe_offset=1] if f[unsafe_offset=1] == f[unsafe_offset=1] else dv(D64_INF)
    if not (low < high):
        raise Error("ValueError: " + where + ": the support must have a < b, got a = " + String(low) + ", b = "
                    + String(high))
    return [low, high]


def _pair(names: List[String], shape: List[Int], mut fields: List[ResultArray]):
    for k in range(len(names)):  # small-loop(the answers of one function)
        fields.append(f5_field(names[k], MEMBER_F64, shape, False))


def _pair_there(mut kept: LentAnswers, names: List[String], shape: List[Int], count: Int, mut at: List[Int],
                mut into: List[DeviceBuffer[DType.uint64]]) raises:
    """`_pair` of answers that stay on the device: the RESULT's own words there, their addresses and views of them."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
    else:
        for k in range(len(names)):  # small-loop(the answers of one function)
            at.append(kept.make(names[k].copy(), MEMBER_F64, shape, 8 * count, 0))
            into.append(device_view[DType.uint64](sequence_ctx(), at[k], count))


def _support(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """rv_continuous.support(loc, scale) of the ends the object holds: loc + scale a and loc + scale b."""
    var where = String("mojolearn.stats.density_support")
    var arrays: List[Int] = [_A_LOC, _A_SCALE]
    var given = List[Int]()
    for k in range(2):  # small-loop(two arrays)
        if a[unsafe_offset=arrays[k]] != 0:
            given.append(arrays[k])
    var shape = List[Int]()
    var sources = List[QuadSource]()
    _broadcast(given, a, q, where, shape, sources)
    if f5_count(_shape(q, _A_X)) != 2:
        raise Error("ValueError: " + where + ": ends must hold the two ends of the support")
    if f5_count(shape) != 1:
        raise Error("ValueError: " + where + ": loc and scale must be one number each")
    var ends = fn_numbers(a[unsafe_offset=_A_X], 2)
    var loc = fn_numbers(a[unsafe_offset=_A_LOC], 1)[0] if a[unsafe_offset=_A_LOC] != 0 else Float64(0.0)
    var scale = fn_numbers(a[unsafe_offset=_A_SCALE], 1)[0] if a[unsafe_offset=_A_SCALE] != 0 else Float64(1.0)
    var names: List[String] = [String("low"), String("high")]
    var fields = List[ResultArray]()
    _pair(names, shape, fields)
    for k in range(2):  # small-loop(two ends)
        var end = loc + scale * ends[k]
        if not (scale > 0.0) or loc != loc:
            end = dv(D64_NAN)
        f5_floats(f5_addr(fields[k]))[unsafe_offset=0] = end
    f5_mint(fields^, result)


def _where(operation: Int) -> String:
    """The public name of an operation, from the table's own list."""
    var table = String(DENSITY_FN_OPERATIONS)
    var rows = table.split(";")
    var row = String(rows[operation])
    var words = row.split(" ")
    return "mojolearn.stats." + String(words[1])


def _run[C: QuadColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """One method over its elements, on column C; where the launches ran."""
    if operation == _NNLF:
        return _nnlf[C](a, q, f, result)
    if operation == _FIT:
        return _fit[C](a, q, f, result)
    var where = _where(operation)
    var ends = _ends(f, where)
    # ---- the elements: x, loc, scale, lb, ub, then args, broadcast together (and with rvs' size)
    var shape = List[Int]()
    var sized = operation == _RVS and a[unsafe_offset=_A_SIZE] != 0 and q[unsafe_offset=_I_COUNT] > 0
    if sized:
        var size = fn_numbers(a[unsafe_offset=_A_SIZE], q[unsafe_offset=_I_COUNT])
        for k in range(len(size)):  # small-loop(the size's axes)
            if not (size[k] >= 0.0) or Float64(Int(size[k])) != size[k]:
                raise Error("ValueError: size must be made of non-negative integers")
            shape.append(Int(size[k]))
    var asked = shape.copy()
    var sources = List[QuadSource]()
    var flags = 0
    var present = List[Int]()
    for k in range(1, 1 + DN_FIELDS):  # small-loop(the five arrays)
        if a[unsafe_offset=k] != 0:
            present.append(k)
    if a[unsafe_offset=0] != 0:
        present.append(0)
    var found = List[QuadSource]()
    var there = ElementsThere()  # the arrays that lie on the device, and their float64 words
    var wide = List[DeviceBuffer[DType.uint64]]()
    if f5_count(shape) > 0:
        _broadcast(present, a, q, where, shape, found)
        _sources_there[_I_THERE](present, a, q, found, there, wide)
    var at = 0
    for k in range(1, 1 + DN_FIELDS):  # small-loop(the five arrays)
        if a[unsafe_offset=k] != 0 and at < len(found):
            sources.append(found[at].copy())
            at += 1
        else:
            sources.append(_absent())
            if k == _A_LOC:
                flags |= DF_NO_LOC
            elif k == 4:
                flags |= DF_NO_LB
            elif k == 5:
                flags |= DF_NO_UB
    while at < len(found):  # small-loop(the program's other inputs)
        sources.append(found[at].copy())
        at += 1
    if sized and _differ(asked, shape):
        raise Error("ValueError: " + where + ": size does not match the broadcast shape of the parameters")
    if len(shape) > 8:
        raise Error("ValueError: " + where + ": at most 8 axes are served")
    # ---- the answers' fields
    var letters = String("")
    var names = List[String]()
    if operation == _STATS:
        letters = fn_text(a[unsafe_offset=_A_LETTERS], q[unsafe_offset=_I_COUNT])
        var words: List[String] = [String("mean"), String("variance"), String("skewness"), String("kurtosis")]
        var marks: List[String] = [String("m"), String("v"), String("s"), String("k")]
        for k in range(4):  # small-loop(the four letters)
            if marks[k] in letters:
                names.append(words[k])
    elif operation == _INTERVAL:
        names = [String("low"), String("high")]
    else:
        names = [String("result")]
    var fields = List[ResultArray]()
    var count = f5_count(shape)
    var kept = LentAnswers((len(wide) > 0 or q[unsafe_offset=_I_ANSWERS] != 0) and count > 0)
    if not kept.there:
        _pair(names, shape, fields)
    if count == 0 or len(names) == 0:
        f5_mint(fields^, result)
        return -1
    # ---- the programs
    var plans = List[UInt64]()
    var program = _program(q[unsafe_offset=_I_DENSITY], "density", where, 1, len(sources) - DN_FIELDS, True, "x and args' numbers", plans)
    var slots = program.slots
    var second = 0
    if operation == _EXPECT and q[unsafe_offset=_I_SECOND] != 0:
        var other = _program(q[unsafe_offset=_I_SECOND], "func", where, 1, len(sources) - DN_FIELDS, True, "x and args' numbers", plans)
        second = other.at
        slots = max(slots, other.slots)
    var seed = UInt64(0)
    if operation == _RVS:
        seed = UInt64(q[unsafe_offset=_I_SEED]) if q[unsafe_offset=_I_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, where)
    var order = q[unsafe_offset=_I_ORDER]
    if operation == _MOMENT and (order < 0 or order > _MOST_ORDER):
        raise Error("ValueError: " + where + ": order must be from 0 to " + String(_MOST_ORDER) + ", got " + String(order))
    var rooted = (operation == _PPF or operation == _ISF or operation == _MEDIAN or operation == _INTERVAL
                  or operation == _RVS)
    if rooted and not (f[unsafe_offset=2] > 0.0):
        raise Error("ValueError: " + where + ": xtol must be positive")
    var settings: List[UInt64] = [dw(ends[0]), dw(ends[1]), dw(f[unsafe_offset=2]), seed]
    var d = _Density[C](plans^, program, second, slots, shape, sources, count, flags, settings^, there)
    if kept.there:
        _pair_there(kept, names, shape, count, d.at, d.into)
    else:
        for k in range(len(names)):  # small-loop(at most four answers)
            d.at.append(f5_addr(fields[k]))
    # ---- the parts of the elements (one unless they are many)
    while d.part():  # driver-loop: over the parts of the elements
        if operation == _PDF or operation == _LOGPDF:
            d.heights(DF_LOG if operation == _LOGPDF else 0)
        elif operation <= _LOGSF:
            var log = operation == _LOGCDF or operation == _LOGSF
            d.integral(DB_LOWER if operation <= _LOGCDF else DB_UPPER, 0)
            d.answer(DA_KEPT, 0, DF_LOG if log else 0)
        elif operation == _PPF or operation == _MEDIAN or operation == _RVS:
            d.quantile(DP_GIVEN if operation == _PPF else (DP_HALF if operation == _MEDIAN else DP_UNIFORM))
            d.answer(DA_ROOT, 0)
        elif operation == _ISF:
            d.quantile(DP_GIVEN, DF_UPPER)
            d.answer(DA_ROOT, 0)
        elif operation == _INTERVAL:
            d.quantile(DP_LOW)
            d.answer(DA_ROOT, 0)
            d.quantile(DP_HIGH)
            d.answer(DA_ROOT, 1)
        elif operation == _MOMENT:
            d.integral(DB_WHOLE, 0, DW_RAW, order)
            d.answer(DA_KEPT, 0)
        elif operation == _MEAN:
            d.moments(1)
            d.answer(DA_MEAN, 0)
        elif operation == _VAR or operation == _STD:
            d.moments(2)
            d.answer(DA_VARIANCE if operation == _VAR else DA_DEVIATION, 0)
        elif operation == _STATS:
            d.moments(4 if "k" in letters else (3 if "s" in letters else (2 if "v" in letters else 1)))
            for k in range(len(names)):  # small-loop(at most four answers)
                var what = DA_MEAN
                if names[k] == "variance":
                    what = DA_VARIANCE
                elif names[k] == "skewness":
                    what = DA_SKEWNESS
                elif names[k] == "kurtosis":
                    what = DA_KURTOSIS
                d.answer(what, k)
        elif operation == _ENTROPY:
            d.integral(DB_WHOLE, 0, DW_ENTROPY)
            d.answer(DA_ENTROPY, 0)
        else:  # expect
            var share = q[unsafe_offset=_I_CONDITIONAL] != 0
            if second != 0:
                d.integral(DB_RANGE, 0, DW_SECOND, tell=not share)
            else:
                d.integral(DB_RANGE, 0, DW_RAW, 1, tell=not share)
            if share:
                d.integral(DB_RANGE, 1)
            d.answer(DA_EXPECTED, 0, DF_SHARE if share else 0)
    if kept.there:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            for k in range(len(d.at)):  # small-loop(at most four answers)
                device_answer_end(sequence_ctx(), d.at[k], count, MEMBER_F64, k == len(d.at) - 1)
        kept.give_into(fields)
    _ = len(there.lent) + len(wide)  # (the arrays on the device: read by the run's first copies, whose wait is above)
    if d.unmet:
        var notices: List[String] = [where + ": " + _UNMET]
        result_notices_append(fields, notices, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)
    return d.column.ran()


def _sample_size(a: F5IntPtr, q: F5IntPtr, where: String, name: String) raises -> Int:
    var n = f5_count(_shape(q, _A_X)) if a[unsafe_offset=_A_X] != 0 else 0
    if n < 1:
        raise Error("ValueError: " + where + ": " + name + " must hold at least one value")
    if n > _MOST_SAMPLE:
        raise Error("ValueError: " + where + ": " + name + " may hold at most " + String(_MOST_SAMPLE) + " values")
    return n


def _sample_placed[C: QuadColumn](mut c: C, at: Int, a: F5IntPtr, q: F5IntPtr, n: Int, mut wide: List[DeviceBuffer[DType.uint64]]) raises:
    """The sample's n numbers into the column's words from `at`, from host memory or, on the device, from `wide`, which the caller keeps
    until a wait."""
    var word = q[unsafe_offset=_I_THERE + _A_X]
    if on_device(word):
        wide.append(_wide_there(a[unsafe_offset=_A_X], n, word))
        c.put_device(at, wide[0], n)
    else:
        c.put_array(at, a[unsafe_offset=_A_X], n)


def _held(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, m: Int, where: String) raises -> List[Float64]:
    """What a fit holds, SciPy's order (the m shape parameters, loc, scale), NaN for what it searches: f0, f1, f2, floc and fscale,
    and `fargs`, a number a shape parameter, NaN a free one."""
    var held = List[Float64](length=m + 2, fill=dv(D64_NAN))
    for k in range(_NAMED_SHAPES + 2):  # small-loop(f0, f1, f2, floc, fscale)
        if q[unsafe_offset=_I_HELD + k] == 0:
            continue
        if k < _NAMED_SHAPES and k >= m:
            raise Error("TypeError: Unknown arguments: f" + String(k) + ".")
        held[k if k < _NAMED_SHAPES else m + k - _NAMED_SHAPES] = f[unsafe_offset=_F_HELD + k]
    if a[unsafe_offset=_A_FARGS] != 0:
        var given = fn_numbers(a[unsafe_offset=_A_FARGS], f5_count(_shape(q, _A_FARGS)))
        if len(given) > m:
            raise Error("ValueError: " + where + ": fargs holds " + String(len(given)) + " numbers and the density has "
                        + String(m) + " shape parameters")
        for k in range(len(given)):  # small-loop(the shape parameters)
            if given[k] != given[k]:
                continue
            if held[k] == held[k]:
                raise Error("ValueError: " + where + ": f" + String(k) + " and fargs both hold shape parameter " + String(k))
            held[k] = given[k]
    return held^


def _density_program(handle: Int, where: String, mut plans: List[UInt64]) raises -> QuadProgram:
    """The density's program, whatever numbers it takes after x."""
    var probe = opt_objective_plan(handle, where, "density must be a mojolearn.optimize.UserObjective")
    return _program(handle, "density", where, 1, um_plan_header(probe, UH_D) - 1, True, "x and the shape parameters", plans)


def _nnlf[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """rv_continuous.nnlf(theta, x): theta the shape parameters, loc and scale."""
    var where = _where(_NNLF)
    var ends = _ends(f, where)
    var n = _sample_size(a, q, where, "x")
    if q[unsafe_offset=_I_DENSITY] == 0:
        raise Error("TypeError: " + where + ": give density, a mojolearn.optimize.UserObjective")
    var plans = List[UInt64]()
    var program = _density_program(q[unsafe_offset=_I_DENSITY], where, plans)
    var m = program.inputs - 1  # the shape parameters: the program's numbers after x
    var theta = fn_numbers(a[unsafe_offset=0], f5_count(_shape(q, 0)))
    if len(theta) != m + 2:
        raise Error("ValueError: " + where + ": theta holds the " + String(m) + " shape parameters, loc and scale: "
                    + String(m + 2) + " numbers, got " + String(len(theta)))
    var c = C(plans^)
    var nb = (n + DN_BLOCK - 1) // DN_BLOCK
    var wide = density_row(m)
    var row = List[UInt64](length=wide, fill=D64_ONE)
    for k in range(m + 2):  # small-loop(the parameters)
        row[density_place(k, m)] = dw(theta[k])
    var head: List[UInt64] = [dw(ends[0]), dw(ends[1]), D64_ZERO, D64_ZERO]
    var at_row = n
    var at_head = at_row + wide
    var records = at_head + DG_LEN
    var answer = records + DN_RECORD * nb
    c.room(0, answer + 1)
    var lent = List[DeviceBuffer[DType.uint64]]()  # the sample's words, of one that lies on the device
    _sample_placed(c, 0, a, q, n, lent)
    c.put(at_row, row^)
    c.put(at_head, head^)
    var words = QuadArgs(0, n, nb, at_row, m, records, at_head, 0, answer, program.at)
    c.run[DN_LIKELY](nb, program.slots, 8 * program.slots * DN_BLOCK, words)
    c.run[DN_LIKELIHOOD](1, 0, 3 * nb, words)
    var fields = List[ResultArray]()
    var kept = LentAnswers(len(lent) > 0)
    if kept.there:
        _word_there(c, kept, "result", MEMBER_F64, List[Int](), answer, 1, 0)
        kept.give_into(fields)
    else:
        var names: List[String] = [String("result")]
        _pair(names, List[Int](), fields)
        c.take_array(answer, 1, f5_addr(fields[0]))
    _ = len(lent)  # (read by the first copy, whose wait is above)
    f5_mint(fields^, result)
    return c.ran()


def _placed(low: Float64, high: Float64, a: Float64, b: Float64, mean: Float64, variance: Float64, own_mean: Float64,
            own_variance: Float64) -> List[Float64]:
    """SciPy's `_fit_loc_scale_support`: loc and scale by the sample's mean and variance against the density's own; where the
    support so placed does not hold the sample, one that does with a tenth of its range to spare."""
    var scale = dv(dsqrt(dw(variance / own_variance)))
    var loc = mean - scale * own_mean
    if not (abs(loc) <= _FINITE):
        loc = 0.0
    if not (scale > 0.0 and scale <= _FINITE):
        scale = 1.0
    if loc + a * scale < low and high < loc + b * scale:
        return [loc, scale]
    var width = high - low
    var margin = width * 0.1
    if b - a <= _FINITE:
        return [low - a - margin, (width + 2.0 * margin) / (b - a)]
    if a >= -_FINITE:
        return [low - a - margin, Float64(1.0)]
    return [high - b + margin, Float64(1.0)]


def _fit[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """rv_continuous.fit(data, *shapes, f0=, f1=, f2=, floc=, fscale=, loc=, scale=): scipy.optimize.fmin on the penalized negative
    log likelihood from SciPy's start (the shapes 1, loc and scale by `_placed`), over what is not held."""
    var where = _where(_FIT)
    var ends = _ends(f, where)
    var n = _sample_size(a, q, where, "data")
    if q[unsafe_offset=_I_DENSITY] == 0:
        raise Error("TypeError: " + where + ": give density, a mojolearn.optimize.UserObjective")
    var plans = List[UInt64]()
    var program = _density_program(q[unsafe_offset=_I_DENSITY], where, plans)
    var m = program.inputs - 1  # the shape parameters: the program's numbers after x
    var starts = fn_numbers(a[unsafe_offset=0], f5_count(_shape(q, 0)) if a[unsafe_offset=0] != 0 else 0)
    if len(starts) > m:
        raise Error("TypeError: Too many input arguments.")
    var held = _held(a, q, f, m, where)
    var free = List[Int]()  # by SciPy's order
    for k in range(m + 2):  # small-loop(the parameters)
        if held[k] != held[k]:
            free.append(k)
    if len(free) == 0:
        raise Error("ValueError: All parameters fixed. There is nothing to optimize.")
    # ---- the density's own mean and variance, its shapes 1, then the sample behind that element's words
    var flags = DF_NO_LOC | DF_NO_LB | DF_NO_UB
    var sources = List[QuadSource]()
    for _ in range(DN_FIELDS + m):  # small-loop(the element's words: the number 1, which its flags or its use set aside)
        sources.append(_absent())
    var settings: List[UInt64] = [dw(ends[0]), dw(ends[1]), D64_ZERO, D64_ZERO]
    var d = _Density[C](plans^, program, 0, program.slots, List[Int](), sources, 1, flags, settings^, ElementsThere())
    _ = d.part()
    d.moments(2, tell=False)  # (a fit gives no notice of these two)
    var own_mean = dv(d.taken(DA_MEAN))
    var own_variance = dv(d.taken(DA_VARIANCE))
    var count = len(free)
    var points = sf_search_points(count)
    var nb = (n + DN_BLOCK - 1) // DN_BLOCK
    var sample = d.own.end
    var centre = sample + n
    var summed = centre + 1
    var packed = summed + DN_RECORD
    var state_at = packed + (_STEP_INTS + count + 1) // 2
    var wide = density_row(m)
    var rows = state_at + sf_search_rows_at(count)
    var records = state_at + sf_search_words(count, wide)
    d.column.room(sample, records + DN_RECORD * nb * points)
    var lent = List[DeviceBuffer[DType.uint64]]()  # the sample's words, of one that lies on the device
    _sample_placed(d.column, sample, a, q, n, lent)
    d.column.put(centre, List[UInt64](length=1, fill=D64_ZERO))
    var words = QuadArgs(sample, n, nb, rows, m, records, d.settings, centre, summed, program.at)
    d.column.run[DN_SAMPLE](nb, 0, 6 * DN_BLOCK, words)
    d.column.run[DN_GATHER](DN_RECORD, 0, nb, words)
    var sums = d.column.take(summed, DN_RECORD)
    _ = len(lent)  # (read by the sample's copy, whose wait is above)
    if sums[4] != D64_ZERO:
        raise Error("ValueError: The data contains non-finite values.")
    var low = dv(sums[2])
    var high = dv(sums[3])
    var mean = dv(sums[0]) / Float64(n)
    d.column.put(centre, List[UInt64](length=1, fill=dw(mean)))
    d.column.run[DN_SAMPLE](nb, 0, 6 * DN_BLOCK, words)
    d.column.run[DN_GATHER](DN_RECORD, 0, nb, words)
    sums = d.column.take(summed, DN_RECORD)
    var placed = _placed(low, high, ends[0], ends[1], mean, dv(sums[1]) / Float64(n), own_mean, own_variance)
    # ---- the row the search starts from: held, else the caller's guess, else SciPy's
    var row = List[UInt64](length=wide, fill=D64_ONE)
    for k in range(m + 2):  # small-loop(the parameters)
        var v = Float64(1.0)
        if k >= m:
            v = placed[k - m]
            if q[unsafe_offset=_I_STARTED + k - m] != 0:
                v = f[unsafe_offset=_F_START + k - m]
        elif k < len(starts):
            v = starts[k]
        if held[k] == held[k]:
            v = held[k]
        row[density_place(k, m)] = dw(v)
    # ---- the state: fmin's first simplex as the rows of the points, then the row of what is held
    var step: List[Int] = [n, nb, 2 * records, 2 * state_at, count, 0, _SEARCH_LIMIT * count, wide]
    var places = List[Int](capacity=count)
    for j in range(count):  # small-loop(the free parameters)
        places.append(density_place(free[j], m))
        step.append(places[j])
    if len(step) % 2 == 1:
        step.append(0)
    d.column.put(state_at, sf_search_state(row, places, SEARCH_RISE))
    var pairs = List[UInt64](capacity=len(step) // 2)
    for k in range(len(step) // 2):  # small-loop(the step's integers, two a word)
        pairs.append(UInt64(step[2 * k]) | (UInt64(step[2 * k + 1]) << 32))
    d.column.put(packed, pairs^)
    var search = QuadArgs(packed)
    while True:  # driver-loop: over the search's rounds, its end read every _ROUNDS of them
        for _ in range(_ROUNDS):  # driver-loop: over the rounds between two looks
            d.column.run[DN_LIKELY](nb * points, program.slots, 8 * program.slots * DN_BLOCK, words)
            d.column.run[DN_SEARCH](1, 0, 200 * nb, search)
        if d.column.take(state_at, 1)[0] == dfrom_int(SFS_ENDED):
            break
    var ended = d.column.take(state_at + SF_SEARCH_HEAD, 1 + count)
    if not (dv(ended[0]) <= _FINITE):
        raise Error("FitError: Optimization converged to parameters that are outside the range allowed by the distribution.")
    var names: List[String] = [String("parameters")]
    var fields = List[ResultArray]()
    _pair(names, List[Int](length=1, fill=m + 2), fields)
    var to = f5_floats(f5_addr(fields[0]))
    for k in range(m + 2):  # small-loop(the parameters in SciPy's order)
        to[unsafe_offset=k] = dv(row[density_place(k, m)])
    for j in range(count):  # small-loop(the free ones)
        to[unsafe_offset=free[j]] = dv(ended[1 + j])
    f5_mint(fields^, result)  # (no notice of the start's two integrals: the search ends by the likelihood alone)
    return d.column.ran()


def _differ(x: List[Int], y: List[Int]) -> Bool:
    if len(x) != len(y):
        return True
    for k in range(len(x)):  # small-loop(the axes)
        if x[k] != y[k]:
            return True
    return False


def _checked(q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The object's construction: a density this library can evaluate and its support's ends."""
    var where = String("mojolearn.stats.rv_continuous")
    if q[unsafe_offset=_I_DENSITY] == 0:
        raise Error("TypeError: " + where + ": give the density as a saved program, density=mojolearn.optimize.UserObjective("
                    + "program=..) of x and the shape parameters; a subclass with its own methods (_pdf, _cdf) is not called, "
                    + "for no function of yours runs inside a computation. A distribution of finitely many values is "
                    + "rv_discrete(values=(xk, pk))")
    var ends = _ends(f, where)
    var names: List[String] = [String("ends")]
    var fields = List[ResultArray]()
    _pair(names, List[Int](length=1, fill=2), fields)
    var to = f5_floats(f5_addr(fields[0]))
    to[unsafe_offset=0] = ends[0]
    to[unsafe_offset=1] = ends[1]
    f5_mint(fields^, result)


def density_fn_run[DEVICE: Bool](operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """One public function over the request's words; its RESULT handle into `result`."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation == _SUPPORT:
        _support(a, q, result)
        return
    if operation == _ENDS:
        _checked(q, f, result)
        return
    var ran: Int
    comptime if DEVICE:
        ran = _run[QuadDevice](operation, a, q, f, result)
    else:
        ran = _run[QuadHost](operation, a, q, f, result)
    if ran >= 0:  # (-1: no element, no launch)
        _served[DEVICE](ran)


def density_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.density.v1" on the column DEVICE names (module note)."""
    try:
        if (na != DENSITY_FN_ADDRESSES or np != DENSITY_FN_INTS or nf != DENSITY_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: mojolearn density entry: the request layout differs")
        if operation < 0 or operation >= DENSITY_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn density entry: unknown operation " + String(operation))
        density_fn_run[DEVICE](operation, aa, pp, ff, result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
