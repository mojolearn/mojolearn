# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SAMPLES (SALib's sample package): each makes points of the unit cube, one row a run of the model, and one last step takes every
number through its variable's distribution (SC_SCALE, a launch a distribution the problem has).

  sobol         the points A and B of one Sobol' sequence of 2 d dimensions, and A with each group's columns from B; with the second
                order's, B with each group's from A. N (G + 2) rows, or N (2 G + 2)
  morris        N trajectories of G + 1 points on a grid of levels; or the few of them that lie farthest apart
  fast_sampler  a curve of N points for each variable
  latin         a Latin hypercube, the one stats.qmc.LatinHypercube draws
  finite_diff   the points of a Sobol' sequence, each followed by it with one variable moved, d times
  ff            the two-level design of Sylvester's Hadamard matrix and its mirror, a column of either a variable or a dummy one

The sequences are randstreams/qmc.mojo's and the draws core/resample_index_map.mojo's, each a function of its place, so every number is
made by itself on every column. CARE: once per call; no loop over data here. No state."""
from core.cell_call import CellCall
from core.d64_math import choose_exact
from core.d64_words import dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FnF64Ptr, FnIntPtr, FnResult
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from randstreams.qmc import QmcTable, latin_table, qmc_fill_device, qmc_fill_host, sobol_table
from sensitivity.admit import (
    SA_X, SENS_MOST, SF_DELTA, SQ_LEVELS, SQ_LOCAL, SQ_N, SQ_OPTIMAL, SQ_SCRAMBLE, SQ_SECOND, SQ_SEED_GIVEN, SQ_SKIP, SQ_THERE, SensProblem,
    sens_design_width, sens_key, sens_points, sens_refused, sens_seed, sens_whole,
)
from sensitivity.cells import SensCells
from sensitivity.words import (
    SC_ARRANGE, SC_ASCEND, SC_BEST, SC_COMBINE, SC_CORNER, SC_CURVE, SC_DISTANCE, SC_ORDER, SC_ROWS, SC_SCALE, SC_SPREAD, SC_STEPPED, SC_WALK,
    SD_KINDS, SD_LOGNORM, SD_NORM, SENS_SUMS_KEPT, SENS_SUMS_MOST,
)

#: the digits of a point of the sequences, as stats.sobol_indices takes them
comptime _BITS = 64
#: the choices of trajectories that are all looked at, and those of one unit
comptime _CHOICES_MOST = 4194304
comptime _CHOICES_UNIT = 1024


def _filled[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], table: QmcTable, first: Int, n: Int, d: Int) raises -> Int:
    """Points first .. first + n - 1 of a quasi-random table (randstreams/qmc.mojo), by rows, as float64 words of the call's own."""
    var made = call.room(n * d)
    comptime if DEVICE:
        qmc_fill_device[DType.uint64](sequence_ctx(), table, UInt64(first), n, call.kept[made].at())
    else:
        qmc_fill_host[DType.uint64](table, UInt64(first), n, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=call.place(made)))
    return made


def _scaled[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], problem: SensProblem, table: Int, unit: Int, rows: Int, there: Bool,
                          result: Int) raises:
    """The answer X of `rows` points `unit` of the cube, and the call's end."""
    var d = problem.d
    var fields = FnResult([String("X")], [FN_F64])
    var answers = LentAnswers(there)
    var x = call.asked(answers.alloc(fields, 0, [rows, d]), rows * d, there)
    var p = call.says([UInt64(d)])
    comptime for KIND in range(SD_KINDS):
        if problem.has(KIND):
            call.run[SC_SCALE, KIND](rows * d, 64, p, unit, table, 0, x)
    call.finish()
    answers.give(fields)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _table[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], problem: SensProblem) raises -> Int:
    return call.says(problem.words())


def _fits(rows: Int, d: Int, who: String) raises:
    if rows > SENS_MOST // d:
        raise sens_refused(who, String(rows) + " rows of " + String(d) + " variables hold more than 2147483647 numbers")


def _unbounded(problem: SensProblem) -> Bool:
    return problem.has(SD_NORM) or problem.has(SD_LOGNORM)


def scale_samples[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scale_samples(params, problem)."""
    var who = String("scale_samples")
    var problem = SensProblem(a, q, who)
    var x = sens_points(a, q, SA_X, problem.d, String("params"), who)
    var call = CellCall[SensCells, DEVICE]()
    var table = _table(call, problem)
    var unit = call.given(x.x.address, x.count(), x.there)
    _scaled(call, problem, table, unit, x.x.dims[0], x.there or q[unsafe_offset=SQ_THERE] != 0, result)


def sample_sobol[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var who = String("sample.sobol")
    var problem = SensProblem(a, q, who)
    var n = sens_whole(q, SQ_N, 1, String("N"), who)
    var skip = sens_whole(q, SQ_SKIP, 0, String("skip_values"), who)
    var scramble = q[unsafe_offset=SQ_SCRAMBLE] != 0
    var second = q[unsafe_offset=SQ_SECOND] != 0
    if not scramble and skip == 0 and _unbounded(problem):
        raise sens_refused(who, "the sequence without scramble begins at 0, where a 'norm' or 'lognorm' variable is infinite: give skip_values "
            + "of at least 1, or scramble=True")
    var d = problem.d
    var step = (2 * problem.groups if second else problem.groups) + 2
    _fits(n * step, d, who)
    var call = CellCall[SensCells, DEVICE]()
    var table = _table(call, problem)
    var points = _filled(call, sobol_table(2 * d, scramble, sens_seed(q, who), _BITS, on_device=not MEMBER_ROUTE_COLUMN_HOST), skip, n, 2 * d)
    var unit = call.room(n * step * d)
    call.run[SC_ARRANGE](n * step * d, 8, call.says([UInt64(d), UInt64(problem.groups), UInt64(step), UInt64(1 if second else 0)]), points,
                         table, 0, unit)
    _scaled(call, problem, table, unit, n * step, q[unsafe_offset=SQ_THERE] != 0, result)


def sample_latin[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var who = String("sample.latin")
    var problem = SensProblem(a, q, who)
    var n = sens_whole(q, SQ_N, 1, String("N"), who)
    _fits(n, problem.d, who)
    var call = CellCall[SensCells, DEVICE]()
    var table = _table(call, problem)
    var unit = _filled(call, latin_table(problem.d, 1, True, sens_seed(q, who), UInt64(0), n), 0, n, problem.d)
    _scaled(call, problem, table, unit, n, q[unsafe_offset=SQ_THERE] != 0, result)


def sample_finite_diff[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("sample.finite_diff")
    var problem = SensProblem(a, q, who)
    var n = sens_whole(q, SQ_N, 1, String("N"), who)
    var skip = sens_whole(q, SQ_SKIP, 0, String("skip_values"), who)
    var delta = f[unsafe_offset=SF_DELTA]
    if not (delta > 0.0 and delta < 0.5):
        raise sens_refused(who, "delta is a step in the unit cube, above 0 and below 0.5, got " + String(delta))
    var scramble = q[unsafe_offset=SQ_SEED_GIVEN] != 0
    if not scramble and skip == 0 and _unbounded(problem):
        raise sens_refused(who, "the sequence begins at 0, where a 'norm' or 'lognorm' variable is infinite: give skip_values of at least 1")
    var d = problem.d
    _fits(n * (d + 1), d, who)
    var call = CellCall[SensCells, DEVICE]()
    var table = _table(call, problem)
    var points = _filled(call, sobol_table(d, scramble, sens_seed(q, who), _BITS, on_device=not MEMBER_ROUTE_COLUMN_HOST), skip, n, d)
    var unit = call.room(n * (d + 1) * d)
    call.run[SC_STEPPED](n * (d + 1) * d, 8, call.says([UInt64(d), dw(delta)]), points, 0, 0, unit)
    _scaled(call, problem, table, unit, n * (d + 1), q[unsafe_offset=SQ_THERE] != 0, result)


def sample_fast[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var who = String("sample.fast_sampler")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var n = sens_whole(q, SQ_N, 1, String("N"), who)
    var harmonics = sens_whole(q, SQ_LEVELS, 1, String("M"), who)
    if n <= 4 * harmonics * harmonics:
        raise sens_refused(who, "N must be above 4 M^2, " + String(4 * harmonics * harmonics) + " for M=" + String(harmonics) + ", got " + String(n))
    var d = problem.d
    _fits(n * d, d, who)
    var omega = (n - 1) // (2 * harmonics)
    var call = CellCall[SensCells, DEVICE]()
    var table = _table(call, problem)
    var unit = call.room(n * d * d)
    var p = call.says([UInt64(n), UInt64(d), UInt64(omega), UInt64(omega // (2 * harmonics)), sens_key(sens_seed(q, who), 1)])
    call.run[SC_CURVE](n * d * d, 64, p, 0, 0, 0, unit)
    _scaled(call, problem, table, unit, n * d, q[unsafe_offset=SQ_THERE] != 0, result)


def sample_ff[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var who = String("sample.ff")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    problem.bounded(who, String("a two-level design takes every variable at its ends"))
    var runs = sens_design_width(problem.d)
    problem.widened(runs)
    _fits(2 * runs, runs, who)
    var call = CellCall[SensCells, DEVICE]()
    var table = _table(call, problem)
    var unit = call.room(2 * runs * runs)
    call.run[SC_CORNER](2 * runs * runs, 8, call.says([UInt64(runs), UInt64(runs)]), 0, 0, 0, unit)
    _scaled(call, problem, table, unit, 2 * runs, q[unsafe_offset=SQ_THERE] != 0, result)


def _farthest[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], unit: Int, n: Int, many: Int, width: Int, d: Int, local: Bool,
                            who: String) raises -> Int:
    """The points of the `many` trajectories of n whose distances' squares add up to the most, in the order they were drawn. `local`:
    of the n sets each grown from one trajectory; else of every choice."""
    if n > 32768:
        raise sens_refused(who, "optimal_trajectories compares every two of the N trajectories: at most 32768, got " + String(n))
    var apart = call.room(n * n)
    call.run[SC_DISTANCE](n * n, 8 * width * width * d, call.says([UInt64(n), UInt64(width), UInt64(d)]), unit, 0, 0, apart)
    var sets = n
    var stride = many
    var choices = 0
    if not local:
        var left = 1.0
        for k in range(many):  # small-loop(those taken: the count of choices)
            left = left * Float64(n - k) / Float64(k + 1)
        if left > Float64(_CHOICES_MOST):
            raise sens_refused(who, "there are more than " + String(_CHOICES_MOST) + " choices of " + String(many) + " trajectories of "
                + String(n) + " to look at: give local_optimization=True")
        choices = choose_exact(n, many)
        sets = (choices + _CHOICES_UNIT - 1) // _CHOICES_UNIT
        stride = 2 * many
    var sums = 0  # SENS_SUMS_KEPT: n words a set, behind the members
    comptime if SENS_SUMS_KEPT:
        if local and n * n <= SENS_SUMS_MOST:
            sums = n
    var members = call.room(sets * (stride + sums))
    var totals = call.room(sets)
    if local:
        call.run[SC_SPREAD](sets, 2 * n * many * (1 if sums > 0 else many), call.says([UInt64(n), UInt64(many), UInt64(sums)]), apart,
                            0, 0, members, totals)
    else:
        var p = call.says([UInt64(n), UInt64(many), UInt64(choices), UInt64(_CHOICES_UNIT)])
        call.run[SC_COMBINE](sets, _CHOICES_UNIT * many * many, p, apart, 0, 0, members, totals)
    var best = call.room(many)
    call.run[SC_BEST](sets, 2 * sets, call.says([UInt64(sets), UInt64(many), UInt64(stride)]), members, totals, 0, best)
    var order = call.room(many)
    call.run[SC_ASCEND](many, many, call.says([UInt64(many)]), best, 0, 0, order)
    var made = call.room(many * width * d)
    call.run[SC_ROWS](many * width * d, 2, call.says([UInt64(width * d)]), unit, order, 0, made)
    return made


def sample_morris[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var who = String("sample.morris")
    var problem = SensProblem(a, q, who)
    problem.bounded(who, String("the grid of levels holds both ends of every variable"))
    var n = sens_whole(q, SQ_N, 1, String("N"), who)
    var levels = sens_whole(q, SQ_LEVELS, 2, String("num_levels"), who)
    if levels % 2 != 0:
        raise sens_refused(who, "num_levels must be even, so that each level has another half the levels away, got " + String(levels))
    var many = q[unsafe_offset=SQ_OPTIMAL]
    if many != -1 and (many < 2 or many >= n):
        raise sens_refused(who, "optimal_trajectories is None or from 2 to below N, got " + String(many) + " of " + String(n))
    var d = problem.d
    var groups = problem.groups
    if groups < 2 and problem.grouped():
        raise sens_refused(who, "all variables are in one group, and a trajectory would hold one step: give at least two groups")
    var width = groups + 1
    _fits(n * width, d, who)
    var seed = sens_seed(q, who)
    var call = CellCall[SensCells, DEVICE]()
    var table = _table(call, problem)
    var order = call.room(n * groups)
    call.run[SC_ORDER](n * groups, 64 * groups, call.says([UInt64(groups), sens_key(seed, 1)]), 0, 0, 0, order)
    var unit = call.room(n * width * d)
    var p = call.says([UInt64(d), UInt64(groups), UInt64(levels), sens_key(seed, 2), sens_key(seed, 3)])
    call.run[SC_WALK](n * width * d, 128, p, order, table, 0, unit)
    var rows = n * width
    if many != -1:
        unit = _farthest(call, unit, n, many, width, d, q[unsafe_offset=SQ_LOCAL] != 0, who)
        rows = many * width
    _scaled(call, problem, table, unit, rows, q[unsafe_offset=SQ_THERE] != 0, result)
