# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""integrate.invariant_drift AND ITS TRANSPOSE behind the C interface: what conserved quantities do along a solution that was saved. The table
"mojolearn.sensitivity.drift.v1", one `NativeDescriptorCall` a column (sensitivity/function_rows_sensitivity.mojo names the instance);
core/schema/functions/integrate_invariants.json describes the functions, sensitivity/drift_cells.mojo the steps.

WHY HERE. A quantity is a caller's saved program read at many points, which this unit evaluates already, in float64 and in one launch; no solver is
touched, so an integration that asks nothing pays nothing, and every solver's answer, of whatever family, goes through the one function.

THE REQUEST (addresses, ints, floats):
  addresses  0 y; 1 args; 2 weights (float64); 3 t (float64, read on the host); 4 names' text; 5 the gradient in an answer (float64)
  ints       array k's rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9, k = 0 .. 3 and 5
             40 the answer that gradient is in (sensitivity/drift_cells.mojo DT_*)
             60 quantity's handle; 61 names' bytes, 62 their count; 63 a time axis is given, 64 it; 65 grid_axes; 66 tol is given;
             67 the caller keeps the answers on the device
  floats     0 tol; 1 cell
THE RESULT: a RESULT this entry mints.

y AND THE ANSWERS lie on the device where a session has them (float32 ones are widened there). With tol three numbers come home, which quantity is
beyond it first and when; without it none. One wait a call, one more with tol. Every function here once per call; no state."""
from std.math import ceildiv
from autograd.program_literals import ProgramLiterals
from core.cell_call import CellCall
from core.d64_words import D64, D64_ONE, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FnF64Ptr, FnIntPtr, FnResult, field_text, fn_numbers, fn_shape_text, fn_text
from core.lent_wide import LentWide
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from optimize.points_asked_plan import points_is_asked, points_plan
from optimize.program_work import program_work
from optimize.words import opt_range
from sensitivity.admit import SENS_MOST, SensGiven
from sensitivity.drift_cells import (
    DP_BLOCKS, DP_C, DP_EACH, DP_FACTOR, DP_FIRST, DP_G, DP_K, DP_M, DP_MANY, DP_N, DP_SB, DP_SC, DP_SCRATCH, DP_SLOTS, DP_ST, DP_T, DP_TIMES, DP_TOL,
    DP_WIDTH, DP_WORDS, DR_DRIFT, DR_FIRST, DR_FIRST_LAST, DR_FOLD, DR_LINEAR, DR_OWN, DR_PEAK, DR_PEAK_LAST, DR_PROGRAM, DR_PULL, DR_PULL_Y, DR_REACHED,
    DR_REACHED_LAST, DR_SHARED, DR_SIGNED, DR_SUMS, DR_TERMS, DR_TURNED, DR_VALUES, DR_WORST, DR_WORST_LAST, DS_ARGS, DS_TIMES, DS_WEIGHTS, DT_DRIFT,
    DT_MAX_DRIFT, DT_RELATIVE, DT_SCALE, DT_VALUES, DriftCells, dr_width,
)
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

comptime SENS_DR_ABI = "mojolearn.sensitivity.drift.v1"
comptime SENS_DR_OPERATION_COUNT = 2
comptime SENS_DR_OPERATIONS = "0 invariant_drift -;1 invariant_drift_vjp -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SENS_DR_ADDRESSES = 6
comptime SENS_DR_INTS = 68
comptime SENS_DR_FLOATS = 2

comptime _A_Y = 0
comptime _A_ARGS = 1
comptime _A_WEIGHTS = 2
comptime _A_T = 3
comptime _A_NAMES = 4
comptime _A_GRAD = 5
comptime _I_OF = 40
comptime _I_QUANTITY = 60
comptime _I_NAMES = 61
comptime _I_NAMES_COUNT = 62
comptime _I_AXIS_GIVEN = 63
comptime _I_AXIS = 64
comptime _I_GRID = 65
comptime _I_TOL_GIVEN = 66
comptime _I_THERE = 67
comptime _F_TOL = 0
comptime _F_CELL = 1


def _refused(where: String, text: String) -> Error:
    return Error("ValueError: " + where + ": " + text)


struct _Track(Movable):
    """A call read: where y's numbers lie (sensitivity/drift_cells.mojo THE TRAJECTORIES), and what the quantities are made of."""

    var y: SensGiven
    var args: SensGiven
    var weights: SensGiven
    var times: List[Float64]
    var lead: List[Int]   # the trajectories' axes
    var b: Int
    var t: Int
    var c: Int
    var g: Int
    var k: Int
    var m: Int
    var each: Bool        # args has a row a trajectory
    var sb: Int
    var st: Int
    var sc: Int
    var kind: Int         # DR_LINEAR, DR_VALUES (a program's) or DR_OWN
    var plan: List[Float32]
    var wide: ProgramLiterals
    var cell: Float64
    var there: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, where: String) raises:
        self.y = SensGiven(a, q, _A_Y)
        self.args = SensGiven(a, q, _A_ARGS)
        self.weights = SensGiven(a, q, _A_WEIGHTS)
        self.there = self.y.there or self.args.there or self.weights.there or q[unsafe_offset=_I_THERE] != 0
        self.lead = List[Int]()
        self.b = 1
        self.g = 1
        self.c = 1
        self.m = 0
        self.k = 0
        self.each = False
        self.kind = DR_OWN
        self.plan = List[Float32]()
        self.wide = ProgramLiterals()
        # where a time, a number and a cell lie
        var dims = self.y.x.dims.copy()
        var rank = len(dims)
        var grid = q[unsafe_offset=_I_GRID]
        var given = q[unsafe_offset=_I_AXIS_GIVEN] != 0
        if grid < 0 or (rank > 1 and grid > rank - 2) or (rank == 1 and grid > 0) or rank < 1:
            raise _refused(where, "y holds the states at the times, (..., times, n), with a grid behind them where grid_axes says so; got shape "
                + fn_shape_text(dims) + " with grid_axes=" + String(grid))
        var axis = max(rank - 2 - grid, 0)
        if given:
            axis = q[unsafe_offset=_I_AXIS]
            if axis < -rank or axis >= rank:
                raise _refused(where, "time_axis " + String(axis) + " is no axis of y, whose shape is " + fn_shape_text(dims))
            axis += rank if axis < 0 else 0
        self.t = dims[axis]
        self.sb = 1
        self.st = 1
        self.sc = 1
        if rank > 1:
            var own = rank - 1 - grid
            if grid == 0 and axis == rank - 1:
                own = rank - 2
            if axis != 0 and axis != own - 1 and not (grid == 0 and axis == rank - 1):
                raise _refused(where, "the times are y's first axis, the one before the states', or behind them the last; got time_axis=" + String(axis) + " of shape "
                    + fn_shape_text(dims))
            self.c = dims[own]
            for j in range(rank - grid, rank):  # small-loop(the grid's axes)
                self.g *= dims[j]
            for j in range(rank - grid):  # small-loop(y's other axes)
                if j != axis and j != own:
                    self.lead.append(dims[j])
                    self.b *= dims[j]
            self.sc = self.g
            self.st = self.c * self.g
            self.sb = self.t * self.c * self.g
            if axis > own:
                self.sc = self.t
                self.st = 1
                self.sb = self.t * self.c
            elif axis != own - 1:  # (the times first, the trajectories behind them)
                self.sb = self.c * self.g
                self.st = self.b * self.c * self.g
        if self.y.count() < 1:
            raise _refused(where, "y is empty, its shape " + fn_shape_text(dims))
        var t = SensGiven(a, q, _A_T)
        if t.x.rank() != 1 or t.x.dims[0] != self.t:
            raise _refused(where, "t holds a time for each of the " + String(self.t) + " of y, got shape " + fn_shape_text(t.x.dims)
                + "; y's times are its axis " + String(axis) + ": time_axis names another")
        self.times = fn_numbers(t.x.address, self.t)
        self.cell = f[unsafe_offset=_F_CELL]
        if not (self.cell > 0.0 and self.cell < 1.7976931348623157e308):
            raise _refused(where, "cell, the size of one cell of the grid, must be above 0 and finite, got " + String(self.cell))
        self._quantities(q, where)
        if self.b > SENS_MOST // self.t or self.b * self.t > SENS_MOST // max(self.g * max(self.k, self.m, 1), 1):
            raise _refused(where, "the quantities at every time and cell are more than 2147483647 numbers: give fewer times at a call")

    def _quantities(mut self, q: FnIntPtr, where: String) raises:
        """What is conserved: a program, weights, or the numbers of y themselves."""
        var handle = q[unsafe_offset=_I_QUANTITY]
        var weighted = self.weights.x.given()
        if handle != 0 and weighted:
            raise _refused(where, "give quantity, a program, or weights, not both")
        if self.args.x.given() and handle == 0:
            raise _refused(where, "args holds the numbers of quantity's program, and no quantity is given")
        if handle == 0:
            self.k = self.c
            if weighted:
                var dims = self.weights.x.dims.copy()
                var rank = len(dims)
                if rank < 1 or rank > 2 or dims[rank - 1] != self.c or self.weights.count() < 1:
                    raise _refused(where, "weights has a row for each quantity and a column for each of the " + String(self.c) + " numbers of a state, got shape "
                        + fn_shape_text(dims))
                self.k = dims[0] if rank == 2 else 1
                self.kind = DR_LINEAR
            return
        self.kind = DR_VALUES
        if self.args.x.given():
            var dims = self.args.x.dims.copy()
            var rank = len(dims)
            if rank < 1:
                raise _refused(where, "args holds the numbers of the program's inputs after t and the state, (count,), or a row for each trajectory")
            self.m = dims[rank - 1]
            self.each = rank > 1
            var fits = rank == 1 or rank == len(self.lead) + 1
            for j in range(rank - 1):  # small-loop(the trajectories' axes)
                fits = fits and dims[j] == self.lead[j]
            if not fits:
                raise _refused(where, "args is one row, (count,), or has the axes of y's trajectories before it, got shape " + fn_shape_text(dims))
        self.plan = points_plan(handle, where, "quantity must be a mojolearn.optimize.UserObjective", self.wide, 1, True)
        if points_is_asked(self.plan):
            raise _refused(where, "the program of quantity calls functions of the library: a conserved quantity is written from the operations of a Session alone")
        var takes = um_plan_header(self.plan, UH_D)
        if takes != 1 + self.c + self.m:
            raise _refused(where, "the program of quantity takes " + String(takes) + " numbers, and is given " + String(1 + self.c + self.m) + ": the time, the "
                + String(self.c) + " numbers of a state" + ((" and the " + String(self.m) + " of args") if self.m > 0 else String("")))
        self.k = um_plan_header(self.plan, UH_OUTN)

    def numbers(self) -> List[UInt64]:
        """The numbers that every step reads (DP_*), without those of a program."""
        var p = List[UInt64](length=DP_TIMES, fill=UInt64(0))
        p[DP_T] = UInt64(self.t)
        p[DP_G] = UInt64(self.g)
        p[DP_C] = UInt64(self.c)
        p[DP_K] = UInt64(self.k)
        p[DP_SB] = UInt64(self.sb)
        p[DP_ST] = UInt64(self.st)
        p[DP_SC] = UInt64(self.sc)
        p[DP_M] = UInt64(self.m)
        p[DP_EACH] = UInt64(1 if self.each else 0)
        p[DP_FACTOR] = dw(self.cell)
        p[DP_MANY] = UInt64(self.b * self.k)
        return p^

    def summed(self, n: Int, factor: D64) -> List[UInt64]:
        """Those of a sum of n terms, or of a walk over n times, in blocks; the whole is multiplied by `factor`."""
        var p = self.numbers()
        var width = dr_width(n)
        p[DP_N] = UInt64(n)
        p[DP_WIDTH] = UInt64(width)
        p[DP_BLOCKS] = UInt64(ceildiv(n, width))
        p[DP_FACTOR] = factor
        return p^

    def programmed(self, first: Int, words: Int, scratch: Int) -> List[UInt64]:
        """Those of a range of the points of a program: with the times and the plan behind them."""
        var p = self.numbers()
        p[DP_FIRST] = UInt64(first)
        p[DP_WORDS] = UInt64(words)
        p[DP_SLOTS] = UInt64(um_plan_header(self.plan, UH_SLOTS))
        p[DP_SCRATCH] = UInt64(scratch)
        for j in range(self.t):  # admission: the times
            p.append(dw(self.times[j]))
        p.extend(um_widen_plan(self.plan, self.wide))
        return p^


def _names(a: FnIntPtr, q: FnIntPtr, k: Int, where: String) raises -> List[String]:
    """A name a quantity: the caller's, or q0, q1, .."""
    var found = List[String]()
    if q[unsafe_offset=_I_NAMES_COUNT] == 0:
        for e in range(k):  # small-loop(the quantities)
            found.append("q" + String(e))
        return found^
    var joined = fn_text(a[unsafe_offset=_A_NAMES], q[unsafe_offset=_I_NAMES])
    for part in joined.split("\x1f"):  # small-loop(the names)
        found.append(String(part))
    if len(found) != k:
        raise _refused(where, "names holds " + String(len(found)) + " names for " + String(k) + " quantities")
    return found^


def _values[DEVICE: Bool](mut call: CellCall[DriftCells, DEVICE], own: _Track, y: Int, args: Int, weights: Int, values: Int, sizes: Int) raises:
    """Every quantity at every time, and the sum of the magnitudes of what it adds up."""
    var rows = own.b * own.t
    var source = y
    var terms = own.g
    if own.kind == DR_LINEAR:
        terms = own.c * own.g
    elif own.kind == DR_VALUES:
        var points = rows * own.g
        var words = um_plan_header(own.plan, UH_SLOTS) + own.c
        var most = opt_range(2 * words, points)
        source = call.room(points * own.k)
        var scratch = call.room(most * words)
        var work = program_work(own.plan) + 8 * (own.c + own.m)
        var first = 0
        while first < points:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, points - first)
            call.run[DR_PROGRAM](part, work, call.says(own.programmed(first, words, 0)), y, args, 0, source, scratch)
            first += part
    var p = own.summed(terms, dw(own.cell))
    var blocks = Int(p[DP_BLOCKS])
    var width = Int(p[DP_WIDTH])
    var numbers = call.says(p^)
    var units = rows * own.k * blocks
    var parts = values if blocks == 1 else call.room(units)
    var own_sizes = sizes if blocks == 1 else call.room(units)
    if own.kind == DR_LINEAR:
        call.run[DR_TERMS, DR_LINEAR](units, 4 * width, numbers, source, weights, 0, parts, own_sizes)
    elif own.kind == DR_VALUES:
        call.run[DR_TERMS, DR_VALUES](units, 2 * width, numbers, source, 0, 0, parts, own_sizes)
    else:
        call.run[DR_TERMS, DR_OWN](units, 2 * width, numbers, source, 0, 0, parts, own_sizes)
    if blocks > 1:
        call.run[DR_FOLD, 1](rows * own.k, 2 * blocks, numbers, parts, own_sizes, 0, values, sizes)


def _followed[DEVICE: Bool](mut call: CellCall[DriftCells, DEVICE], own: _Track, tol: Float64, values: Int, sizes: Int, scale: Int, drift: Int, relative: Int,
                            largest: Int, beyond: Int) raises:
    """Out of every quantity's values and sizes at every time: its scale, its drifts, the relative ones, the largest, and the first time beyond tol."""
    var many = own.b * own.k
    var p = own.summed(own.t, D64_ONE)
    p[DP_TOL] = dw(tol)
    var blocks = Int(p[DP_BLOCKS])
    var width = Int(p[DP_WIDTH])
    var numbers = call.says(p^)
    if blocks == 1:
        call.run[DR_PEAK](many, width, numbers, sizes, 0, 0, scale)
    else:
        var parts = call.room(many * blocks)
        call.run[DR_PEAK](many * blocks, width, numbers, sizes, 0, 0, parts)
        call.run[DR_PEAK_LAST](many, blocks, numbers, parts, 0, 0, scale)
    call.run[DR_DRIFT](many * own.t, 4, numbers, values, scale, 0, drift, relative)
    if blocks == 1:
        call.run[DR_WORST](many, 2 * width, numbers, drift, relative, 0, largest, beyond)
    else:
        var parts = call.room(many * blocks)
        var firsts = call.room(many * blocks)
        call.run[DR_WORST](many * blocks, 2 * width, numbers, drift, relative, 0, parts, firsts)
        call.run[DR_WORST_LAST](many, blocks, numbers, parts, firsts, 0, largest, beyond)


def _drift[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> Int:
    """invariant_drift(t, y, quantity, ...): its RESULT."""
    var where = String("mojolearn.integrate.invariant_drift")
    var own = _Track(a, q, f, where)
    var names = _names(a, q, own.k, where)
    var limited = q[unsafe_offset=_I_TOL_GIVEN] != 0
    var tol = f[unsafe_offset=_F_TOL] if limited else 0.0
    if limited and not (tol >= 0.0 and tol < 1.7976931348623157e308):
        raise _refused(where, "tol must be a finite number from 0 on, got " + String(tol))
    var fields = FnResult([String("values"), String("drift"), String("relative"), String("max_drift"), String("scale")], [FN_F64, FN_F64, FN_F64, FN_F64, FN_F64])
    var answers = LentAnswers(own.there)
    var call = CellCall[DriftCells, DEVICE]()
    var many = own.b * own.k
    var rows = many * own.t
    var whole = own.lead.copy()
    whole.append(own.t)
    whole.append(own.k)
    var each = own.lead.copy()
    each.append(own.k)
    var values = call.asked(answers.alloc(fields, 0, whole), rows, own.there)
    var drift = call.asked(answers.alloc(fields, 1, whole), rows, own.there)
    var relative = call.asked(answers.alloc(fields, 2, whole), rows, own.there)
    var largest = call.asked(answers.alloc(fields, 3, each), many, own.there)
    var scale = call.asked(answers.alloc(fields, 4, each), many, own.there)
    var y = call.given(own.y.x.address, own.y.count(), own.y.there)
    var args = call.given(own.args.x.address, own.args.count(), own.args.there) if own.m > 0 else 0
    var weights = call.given(own.weights.x.address, own.weights.count(), own.weights.there) if own.kind == DR_LINEAR else 0
    var sizes = call.room(rows)
    _values(call, own, y, args, weights, values, sizes)
    var beyond = call.room(many)
    _followed(call, own, tol, values, sizes, scale, drift, relative, largest, beyond)
    if limited:
        var of = own.summed(many, D64_ONE)
        var groups = Int(of[DP_BLOCKS])
        var of_first = call.says(of^)
        var found = call.room(groups)
        call.run[DR_FIRST](groups, dr_width(many), of_first, beyond, 0, 0, found)
        var told = call.room(3)
        call.run[DR_FIRST_LAST](1, groups, of_first, found, beyond, relative, told)
        var said = call.home(told)
        if Int(said[0]) < many:
            call.finish()
            raise _beyond(own, names, Int(said[0]), Int(said[1]), said[2], tol, where)
    call.finish()
    answers.give(fields)
    fields.fields.append(field_text(String("names"), names))
    return fields.mint()


def _beyond(own: _Track, names: List[String], which: Int, t: Int, far: Float64, tol: Float64, where: String) -> Error:
    """The refusal of a solution along which a quantity moves by more than tol."""
    var b = which // own.k
    var text = "'" + names[which - b * own.k] + "'" + (" of trajectory " + String(b) if own.b > 1 else String(""))
    if not (abs(far) < 1.7976931348623157e308):
        return _refused(where, text + " is no finite number at t = " + String(own.times[t]) + ": the solution did not get there, or the quantity is not defined there")
    return _refused(where, text + " has drifted by " + String(abs(far)) + " of its size at t = " + String(own.times[t]) + ", beyond tol = " + String(tol))


# ---------------------------------------------------------------- the transpose


def _sum_over[DEVICE: Bool, KIND: Int](mut call: CellCall[DriftCells, DEVICE], own: _Track, lines: Int, n: Int, factor: D64, src: Int, by: Int, weights: Int,
                                       dst: Int) raises:
    """`lines` sums of n terms into dst. `weights`: what a signed one reads too."""
    var p = own.summed(n, factor)
    var blocks = Int(p[DP_BLOCKS])
    var width = Int(p[DP_WIDTH])
    var numbers = call.says(p^)
    if blocks == 1:
        call.run[DR_SUMS, KIND](lines, 4 * width, numbers, src, by, weights, dst)
        return
    var parts = call.room(lines * blocks)
    call.run[DR_SUMS, KIND](lines * blocks, 4 * width, numbers, src, by, weights, parts)
    call.run[DR_FOLD, 0](lines, blocks, numbers, parts, 0, 0, dst)


def _from_values[DEVICE: Bool](mut call: CellCall[DriftCells, DEVICE], own: _Track, of: Int, y: Int, args: Int, weights: Int, given: Int) raises -> Int:
    """The gradients `given` in the answer `of` as those in the values, a number a row, and, of `relative` and `scale`, behind them as many in the sums of the
    magnitudes (sensitivity/drift_cells.mojo THE TRANSPOSE OF THE OTHER ANSWERS). What the forward call answered is made again where it is read."""
    var many = own.b * own.k
    var rows = many * own.t
    var numbers = call.says(own.numbers())
    if of == DT_DRIFT:
        var total = call.room(many)
        _sum_over[DEVICE, DS_TIMES](call, own, many, own.t, D64_ONE, given, 0, 0, total)
        var made = call.room(rows)
        call.run[DR_TURNED, DT_DRIFT](rows, 2, numbers, given, total, 0, made)
        return made
    var values = call.room(rows)
    var sizes = call.room(rows)
    var scale = call.room(many)
    var drift = call.room(rows)
    var relative = call.room(rows)
    var largest = call.room(many)
    var beyond = call.room(many)
    _values(call, own, y, args, weights, values, sizes)
    _followed(call, own, 0.0, values, sizes, scale, drift, relative, largest, beyond)
    # the time at which the largest number stands
    var src = drift if of == DT_MAX_DRIFT else sizes
    var most = largest if of == DT_MAX_DRIFT else scale
    var p = own.summed(own.t, D64_ONE)
    var blocks = Int(p[DP_BLOCKS])
    var width = Int(p[DP_WIDTH])
    var walk = call.says(p^)
    var at = call.room(many)
    if blocks == 1:
        call.run[DR_REACHED](many, width, walk, src, most, 0, at)
    else:
        var parts = call.room(many * blocks)
        call.run[DR_REACHED](many * blocks, width, walk, src, most, 0, parts)
        call.run[DR_REACHED_LAST](many, blocks, walk, parts, 0, 0, at)
    if of == DT_MAX_DRIFT:
        var made = call.room(rows)
        call.run[DR_TURNED, DT_MAX_DRIFT](rows, 4, numbers, drift, 0, given, made, at)
        return made
    var made = call.room(2 * rows)
    if of == DT_SCALE:
        call.run[DR_TURNED, DT_SCALE](rows, 2, numbers, 0, 0, given, made, at)
        return made
    var to_drift = call.room(rows)
    var shares = call.room(rows)
    call.run[DR_SHARED](rows, 4, numbers, given, scale, relative, to_drift, shares)
    var total = call.room(many)
    var to_size = call.room(many)
    _sum_over[DEVICE, DS_TIMES](call, own, many, own.t, D64_ONE, to_drift, 0, 0, total)
    _sum_over[DEVICE, DS_TIMES](call, own, many, own.t, D64_ONE, shares, 0, 0, to_size)
    call.run[DR_TURNED, DT_RELATIVE](rows, 2, numbers, to_drift, total, to_size, made, at)
    return made


def _drift_vjp[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> Int:
    """invariant_drift_vjp(t, y, grad, quantity, ..., of): its RESULT."""
    var where = String("mojolearn.integrate.invariant_drift_vjp")
    var own = _Track(a, q, f, where)
    var grad = SensGiven(a, q, _A_GRAD)
    var of = q[unsafe_offset=_I_OF]
    var signed = of == DT_RELATIVE or of == DT_SCALE
    var whole = own.lead.copy()
    if of != DT_MAX_DRIFT and of != DT_SCALE:  # (a number a quantity has no axis of times)
        whole.append(own.t)
    whole.append(own.k)
    var fits = grad.x.rank() == len(whole)
    for j in range(len(whole)):  # small-loop(the answer's axes)
        fits = fits and grad.x.dims[j] == whole[j]
    if not fits:
        raise _refused(where, "grad has the shape of the answer of invariant_drift that `of` names, here " + fn_shape_text(whole) + ", got "
            + fn_shape_text(grad.x.dims))
    var there = own.there or grad.there
    var fields = FnResult([String("grad_y"), String("grad_args"), String("grad_weights")], [FN_F64, FN_F64, FN_F64])
    var answers = LentAnswers(there)
    var call = CellCall[DriftCells, DEVICE]()
    var to_y = call.asked(answers.alloc(fields, 0, own.y.x.dims), own.y.count(), there)
    var y = call.given(own.y.x.address, own.y.count(), own.y.there)
    var args = call.given(own.args.x.address, own.args.count(), own.args.there) if own.m > 0 else 0
    var weights = call.given(own.weights.x.address, own.weights.count(), own.weights.there) if own.kind == DR_LINEAR else 0
    var given = call.given(grad.x.address, grad.count(), grad.there)
    if of != DT_VALUES:
        given = _from_values(call, own, of, y, args, weights, given)
    var points = own.b * own.t * own.g
    if own.kind == DR_VALUES:
        var slots = um_plan_header(own.plan, UH_SLOTS)
        var words = 2 * slots + own.c + um_plan_header(own.plan, UH_D)
        var most = opt_range(2 * words, points)
        var scratch = call.room(points * own.m + most * words)
        var work = (1 + 2 * own.k) * (program_work(own.plan) + 8 * (own.c + own.m))
        var first = 0
        while first < points:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, points - first)
            var numbers = call.says(own.programmed(first, words, points * own.m))
            if signed:
                call.run[DR_PULL, DR_SIGNED](part, work, numbers, y, args, given, to_y, scratch)
            else:
                call.run[DR_PULL](part, work, numbers, y, args, given, to_y, scratch)
            first += part
        if own.m > 0:
            var to_args = call.asked(answers.alloc(fields, 1, own.args.x.dims), own.args.count(), there)
            var owners = own.b if own.each else 1
            _sum_over[DEVICE, DS_ARGS](call, own, owners * own.m, points // owners, D64_ONE, scratch, 0, 0, to_args)
    else:
        var numbers = call.says(own.numbers())
        if own.kind == DR_OWN:
            if signed:
                call.run[DR_PULL_Y, DR_OWN + DR_SIGNED](points * own.c, 6, numbers, y, 0, given, to_y)
            else:
                call.run[DR_PULL_Y, DR_OWN](points * own.c, 4, numbers, 0, 0, given, to_y)
        else:
            var to_weights = call.asked(answers.alloc(fields, 2, own.weights.x.dims), own.weights.count(), there)
            if signed:
                call.run[DR_PULL_Y, DR_LINEAR + DR_SIGNED](points * own.c, 8 * own.k, numbers, y, weights, given, to_y)
                _sum_over[DEVICE, DS_WEIGHTS + DR_SIGNED](call, own, own.k * own.c, points, dw(own.cell), y, given, weights, to_weights)
            else:
                call.run[DR_PULL_Y, DR_LINEAR](points * own.c, 4 * own.k, numbers, 0, weights, given, to_y)
                _sum_over[DEVICE, DS_WEIGHTS](call, own, own.k * own.c, points, dw(own.cell), y, given, 0, to_weights)
    call.finish()
    answers.give(fields)
    return fields.mint()


def sensitivity_drift_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                       sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sensitivity.drift.v1" on the column DEVICE names (module note)."""
    try:
        if na != SENS_DR_ADDRESSES or np != SENS_DR_INTS or nf != SENS_DR_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.sensitivity drift entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        wide.ranked(_A_Y, 10 * _A_Y + 9, 10 * _A_Y)
        wide.ranked(_A_ARGS, 10 * _A_ARGS + 9, 10 * _A_ARGS)
        wide.ranked(_A_WEIGHTS, 10 * _A_WEIGHTS + 9, 10 * _A_WEIGHTS)
        wide.ranked(_A_GRAD, 10 * _A_GRAD + 9, 10 * _A_GRAD)
        var a = FnIntPtr(unsafe_from_address=wide.aa)
        var q = FnIntPtr(unsafe_from_address=wide.pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var made = 0
        if operation == 0:
            made = _drift[DEVICE](a, q, f)
        elif operation == 1:
            made = _drift_vjp[DEVICE](a, q, f)
        else:
            raise Error("RuntimeError: mojolearn.sensitivity drift entry: unknown operation " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = made  # (the C caller's word: the one write through its address)
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
