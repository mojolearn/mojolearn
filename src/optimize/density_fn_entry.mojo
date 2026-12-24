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
13 stats, 14 entropy, 15 median, 16 interval, 17 expect, 18 rvs, 19 the ends of the support, checked (the object's fit).
THE REQUEST:
  arrays 0 .. 5   ranks at ints 0 .. 5, extents at ints 8 + 8 k: 0 args (one array a program input), 1 x, q or confidence (of
                  support: the ends), 2 loc, 3 scale, 4 lb, 5 ub; addresses 6 the size's elements, 7 stats' letters
  ints 72         the density's handle; 73 expect's function's; 74 the order; 75 the seed; 76 the seed given; 77 the count of the
                  size's elements, or of the letters; 78 conditional
  floats 0        a; 1 b (NaN: infinite); 2 xtol
THE RESULT: a RESULT this entry mints. An integral or a root that did not reach its tolerance is told once, a UserWarning.
Python-free, no state."""
from core.d64_words import D64_INF, D64_NAN, dv, dw
from core.fn_entry_kit import fn_numbers, fn_text
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint
from core.member_abi import MEMBER_F64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from optimize.density_cells import (
    DA_DEVIATION, DA_ENTROPY, DA_EXPECTED, DA_KEPT, DA_KURTOSIS, DA_MEAN, DA_ROOT, DA_SKEWNESS, DA_VARIANCE, DB_LOWER,
    DB_RANGE, DB_ROOT, DB_UPPER, DB_WHOLE, DF_LOG, DF_NO_LB, DF_NO_LOC, DF_NO_UB, DF_SHARE, DF_UPPER, DG_LEN, DN_ANSWER,
    DN_BEGIN, DN_FIELDS, DN_HEIGHT, DN_KEEP, DN_NEXT, DN_POINT, DN_ROOT, DP_GIVEN, DP_HALF, DP_HIGH, DP_LOW, DP_UNIFORM,
    DS_LEN, DS_STATUS, DS_UNMET, DW_ENTROPY, DW_PLAIN, DW_POWER, DW_RAW, DW_SECOND,
)
from optimize.device_quad import QuadDevice
from optimize.host.host_quad import QuadHost
from optimize.quad_adaptive import QuadProgram
from optimize.quad_column import QuadColumn
from optimize.quad_elementwise import QuadSource, _Elements, quad_default_rtol
from optimize.quad_fn_entry import _broadcast, _program, _served, _shape
from optimize.quad_words import TS_LEN

comptime DENSITY_FN_ABI = "mojolearn.stats.density.v1"
comptime DENSITY_FN_ADDRESSES = 8
comptime DENSITY_FN_INTS = 79
comptime DENSITY_FN_FLOATS = 3
comptime DENSITY_FN_OPERATION_COUNT = 20
comptime DENSITY_FN_OPERATIONS = "0 density_support -;1 density_pdf -;2 density_logpdf -;3 density_cdf -;4 density_logcdf -;5 density_sf -;6 density_logsf -;7 density_ppf -;8 density_isf -;9 density_moment -;10 density_mean -;11 density_var -;12 density_std -;13 density_stats -;14 density_entropy -;15 density_median -;16 density_interval -;17 density_expect -;18 density_rvs -;19 density_ends -"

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

comptime _A_X = 1
comptime _A_LOC = 2
comptime _A_SCALE = 3
comptime _A_SIZE = 6
comptime _A_LETTERS = 7
comptime _I_DENSITY = 72
comptime _I_SECOND = 73
comptime _I_ORDER = 74
comptime _I_SEED = 75
comptime _I_SEED_GIVEN = 76
comptime _I_COUNT = 77
comptime _I_CONDITIONAL = 78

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

    def __init__(out self, var plans: List[UInt64], program: QuadProgram, second: Int, slots: Int, shape: List[Int],
                 sources: List[QuadSource], count: Int, flags: Int, var settings: List[UInt64]) raises:
        """`slots` the most words an evaluation of either program holds."""
        self.column = Self.C(plans^)
        self.own = _Elements(QuadProgram(program.at, slots, program.inputs, program.outputs), DN_FIELDS, TS_LEN + DS_LEN,
                             len(sources))
        self.second = second
        self.flags = flags
        self.count = count
        self.first = 0
        self.now = 0
        self.unmet = False
        self.own.place(self.column, shape, sources, count, _MAX_LEVEL, _ATOL, quad_default_rtol(0.75))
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

    def integral(mut self, limits: Int, kept: Int, weight: Int = DW_PLAIN, power: Int = 0, more: Int = 0) raises:
        """The weighed integral of every element over its limits, into its kept value."""
        self.cell[DN_BEGIN](8, limits, self.flags | more, 0, True)
        self.own.integrate[Self.C, DN_POINT](self.column, self.now, _MIN_LEVEL, _MAX_LEVEL, weight + 256 * self.flags,
                                             self.second, power)
        self.cell[DN_KEEP](0, kept, 0, 0, False)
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
            self.own.integrate[Self.C, DN_POINT](self.column, self.now, _MIN_LEVEL, _MAX_LEVEL)
            self.cell[DN_NEXT](8, 0, flags, 0, True)
        self.told()

    def answer(mut self, what: Int, address: Int, more: Int = 0) raises:
        """The answers of this part into the caller's field at `address`."""
        self.column.room(self.own.end, self.own.end + self.now)
        self.cell[DN_ANSWER](0, what, self.flags | more, self.own.end, False)
        self.column.take_array(self.own.end, self.now, address + 8 * self.first)

    def heights(mut self, more: Int, address: Int) raises:
        self.column.room(self.own.end, self.own.end + self.now)
        self.cell[DN_HEIGHT](8, 0, self.flags | more, self.own.end, True)
        self.column.take_array(self.own.end, self.now, address + 8 * self.first)

    def moments(mut self, order: Int) raises:
        """The mean of y and its central moments up to `order` into the kept values."""
        for k in range(1, order + 1):  # small-loop(the orders, at most 4)
            self.integral(DB_WHOLE, k - 1, DW_POWER, k)


def _absent() -> QuadSource:
    return QuadSource(0, 1, List[Int](length=8, fill=0))


def _ends(f: F5FloatPtr, where: String) raises -> List[Float64]:
    """The support: a and b, a NaN (None) the infinite one."""
    var low = f[0] if f[0] == f[0] else -dv(D64_INF)
    var high = f[1] if f[1] == f[1] else dv(D64_INF)
    if not (low < high):
        raise Error("ValueError: " + where + ": the support must have a < b, got a = " + String(low) + ", b = "
                    + String(high))
    return [low, high]


def _pair(names: List[String], shape: List[Int], mut fields: List[ResultArray]):
    for k in range(len(names)):  # small-loop(the answers of one function)
        fields.append(f5_field(names[k], MEMBER_F64, shape, False))


def _support(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """rv_continuous.support(loc, scale) of the ends the object holds: loc + scale a and loc + scale b."""
    var where = String("mojolearn.stats.density_support")
    var arrays: List[Int] = [_A_LOC, _A_SCALE]
    var given = List[Int]()
    for k in range(2):  # small-loop(two arrays)
        if a[arrays[k]] != 0:
            given.append(arrays[k])
    var shape = List[Int]()
    var sources = List[QuadSource]()
    _broadcast(given, a, q, where, shape, sources)
    if f5_count(_shape(q, _A_X)) != 2:
        raise Error("ValueError: " + where + ": ends must hold the two ends of the support")
    if f5_count(shape) != 1:
        raise Error("ValueError: " + where + ": loc and scale must be one number each")
    var ends = fn_numbers(a[_A_X], 2)
    var loc = fn_numbers(a[_A_LOC], 1)[0] if a[_A_LOC] != 0 else Float64(0.0)
    var scale = fn_numbers(a[_A_SCALE], 1)[0] if a[_A_SCALE] != 0 else Float64(1.0)
    var names: List[String] = [String("low"), String("high")]
    var fields = List[ResultArray]()
    _pair(names, shape, fields)
    for k in range(2):  # small-loop(two ends)
        var end = loc + scale * ends[k]
        if not (scale > 0.0) or loc != loc:
            end = dv(D64_NAN)
        f5_floats(f5_addr(fields[k]))[0] = end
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
    var where = _where(operation)
    var ends = _ends(f, where)
    # ---- the elements: x, loc, scale, lb, ub, then args, broadcast together (and with rvs' size)
    var shape = List[Int]()
    var sized = operation == _RVS and a[_A_SIZE] != 0 and q[_I_COUNT] > 0
    if sized:
        var size = fn_numbers(a[_A_SIZE], q[_I_COUNT])
        for k in range(len(size)):  # small-loop(the size's axes)
            if not (size[k] >= 0.0) or Float64(Int(size[k])) != size[k]:
                raise Error("ValueError: size must be made of non-negative integers")
            shape.append(Int(size[k]))
    var asked = shape.copy()
    var sources = List[QuadSource]()
    var flags = 0
    var present = List[Int]()
    for k in range(1, 1 + DN_FIELDS):  # small-loop(the five arrays)
        if a[k] != 0:
            present.append(k)
    if a[0] != 0:
        present.append(0)
    var found = List[QuadSource]()
    if f5_count(shape) > 0:
        _broadcast(present, a, q, where, shape, found)
    var at = 0
    for k in range(1, 1 + DN_FIELDS):  # small-loop(the five arrays)
        if a[k] != 0 and at < len(found):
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
        letters = fn_text(a[_A_LETTERS], q[_I_COUNT])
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
    _pair(names, shape, fields)
    var count = f5_count(shape)
    if count == 0 or len(names) == 0:
        f5_mint(fields^, result)
        return -1
    # ---- the programs
    var plans = List[UInt64]()
    var program = _program(q[_I_DENSITY], "density", where, 1, len(sources) - DN_FIELDS, True, "x and args' numbers", plans)
    var slots = program.slots
    var second = 0
    if operation == _EXPECT and q[_I_SECOND] != 0:
        var other = _program(q[_I_SECOND], "func", where, 1, len(sources) - DN_FIELDS, True, "x and args' numbers", plans)
        second = other.at
        slots = max(slots, other.slots)
    var seed = UInt64(0)
    if operation == _RVS:
        seed = UInt64(q[_I_SEED]) if q[_I_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, where)
    var order = q[_I_ORDER]
    if operation == _MOMENT and (order < 0 or order > _MOST_ORDER):
        raise Error("ValueError: " + where + ": order must be from 0 to " + String(_MOST_ORDER) + ", got " + String(order))
    var rooted = (operation == _PPF or operation == _ISF or operation == _MEDIAN or operation == _INTERVAL
                  or operation == _RVS)
    if rooted and not (f[2] > 0.0):
        raise Error("ValueError: " + where + ": xtol must be positive")
    var settings: List[UInt64] = [dw(ends[0]), dw(ends[1]), dw(f[2]), seed]
    var d = _Density[C](plans^, program, second, slots, shape, sources, count, flags, settings^)
    # ---- the parts of the elements (one unless they are many)
    while d.part():  # driver-loop: over the parts of the elements
        var to = f5_addr(fields[0])
        if operation == _PDF or operation == _LOGPDF:
            d.heights(DF_LOG if operation == _LOGPDF else 0, to)
        elif operation <= _LOGSF:
            var log = operation == _LOGCDF or operation == _LOGSF
            d.integral(DB_LOWER if operation <= _LOGCDF else DB_UPPER, 0)
            d.answer(DA_KEPT, to, DF_LOG if log else 0)
        elif operation == _PPF or operation == _MEDIAN or operation == _RVS:
            d.quantile(DP_GIVEN if operation == _PPF else (DP_HALF if operation == _MEDIAN else DP_UNIFORM))
            d.answer(DA_ROOT, to)
        elif operation == _ISF:
            d.quantile(DP_GIVEN, DF_UPPER)
            d.answer(DA_ROOT, to)
        elif operation == _INTERVAL:
            d.quantile(DP_LOW)
            d.answer(DA_ROOT, to)
            d.quantile(DP_HIGH)
            d.answer(DA_ROOT, f5_addr(fields[1]))
        elif operation == _MOMENT:
            d.integral(DB_WHOLE, 0, DW_RAW, order)
            d.answer(DA_KEPT, to)
        elif operation == _MEAN:
            d.moments(1)
            d.answer(DA_MEAN, to)
        elif operation == _VAR or operation == _STD:
            d.moments(2)
            d.answer(DA_VARIANCE if operation == _VAR else DA_DEVIATION, to)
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
                d.answer(what, f5_addr(fields[k]))
        elif operation == _ENTROPY:
            d.integral(DB_WHOLE, 0, DW_ENTROPY)
            d.answer(DA_ENTROPY, to)
        else:  # expect
            if second != 0:
                d.integral(DB_RANGE, 0, DW_SECOND)
            else:
                d.integral(DB_RANGE, 0, DW_RAW, 1)
            if q[_I_CONDITIONAL] != 0:
                d.integral(DB_RANGE, 1)
            d.answer(DA_EXPECTED, to, DF_SHARE if q[_I_CONDITIONAL] != 0 else 0)
    if d.unmet:
        var notices: List[String] = [where + ": " + _UNMET]
        result_notices_append(fields, notices, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)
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
    if q[_I_DENSITY] == 0:
        raise Error("TypeError: " + where + ": give the density as a saved program, density=mojolearn.optimize.UserObjective("
                    + "program=..) of x and the shape parameters; a subclass with its own methods (_pdf, _cdf) is not called, "
                    + "for no function of yours runs inside a computation. A distribution of finitely many values is "
                    + "rv_discrete(values=(xk, pk))")
    var ends = _ends(f, where)
    var names: List[String] = [String("ends")]
    var fields = List[ResultArray]()
    _pair(names, List[Int](length=1, fill=2), fields)
    var to = f5_floats(f5_addr(fields[0]))
    to[0] = ends[0]
    to[1] = ends[1]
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
