# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.moo behind the C interface: the table "mojolearn.moo.functions.v1" (core/schema/functions/moo.json).

  0 minimize               1 non_dominated_sort     2 crowding_distance      3 is_non_dominated       4 hypervolume
  5 gd, gd_plus, igd, igd_plus, spread (QM_INDICATOR)                        6 scalarize              7 get_reference_directions
  8 nondominated_partitioning                       9 crowding_distance_vjp 10 hypervolume_vjp       11 indicator_vjp         12 scalarize_vjp

THE REQUEST. Array k has address k, its rank at int 10 k, its extents behind it, its dtype word at int 10 k + 9:
  0 F, Y or xl       1 CV, rank, ref_point, pf, weights or xu       2 ideal_point or ref_dirs       3 a gradient given, or sampling       4 epsilon
  5 ref_points, whose three places are 69, 70 and 78       6 minimize's weights, 79, 80 and 88 (`_slot`)
The whole numbers and the settings: QM_* and FM_* below. The work is float64 on every column. A float32 or int32 array on the device is widened
there (core/lent_wide.mojo). Of a call that was lent an array on the device the answers stay there, as do those of a caller that keeps them (QM_THERE).

The bounds xl and xu are the host's: 2 D numbers that decide whether the call is refused, brought home and counted where they lie on the device.
Python-free; no state; each function of this file once per call."""
from autograd.program_literals import ProgramLiterals
from core.d64_words import dw
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_home, lent_marks
from core.device_write import on_device
from core.fn_entry_kit import field_i64
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_lent, f5_mint, f5_rank_shape, f5_shape_text,
)
from core.host_finite_scan import host_all_finite_f64
from core.lent_wide import LentWide
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.seed_none import SEED_NONE_SOLVER, seed_of_none
from core.session_context import sequence_ctx
from optimize.points_asked_plan import points_plan
from optimize.word_column import WordColumn
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_OUTN
from moo.box_body import moo_box_count
from moo.cells import MooDevice, MooHost
from moo.direction_cells import moo_direction_count
from moo.evolve import MooTask, moo_evolve_on
from moo.run import (
    IN_SPREAD, MooArray, moo_boxes_on, moo_crowding_on, moo_directions_on, moo_indicator_on, moo_mask_on, moo_scalarize_on, moo_sort_on,
    moo_spread_on, moo_volume_on,
)
from moo.volume_cells import MOO_FACE_STEPS, moo_face_work
from moo.words import (
    MA_MOEAD, MA_NSGA3, MA_RNSGA2, MA_SPEA2, MG_ETA_CROSS, MG_ETA_MUTATE, MG_LEN, MG_NEAR, MG_OBJECTIVE, MG_PROB_CROSS, MG_PROB_MUTATE, MG_PROB_NEAR, MG_RHO,
    MG_SEED, MG_THETA, MK_EPSILON, MK_PBI, MK_TCHEBYCHEFF, MK_WEIGHTED_SUM, MOO_GENERATIONS, MZ_FRONT, MZ_NO,
)

comptime MOO_FN_ABI = "mojolearn.moo.functions.v1"
comptime MOO_FN_OPERATION_COUNT = 13
comptime MOO_FN_OPERATIONS = "0 minimize -;1 non_dominated_sort -;2 crowding_distance -;3 is_non_dominated -;4 hypervolume -;5 indicator -;6 scalarize -;7 get_reference_directions -;8 nondominated_partitioning -;9 crowding_distance_vjp -;10 hypervolume_vjp -;11 indicator_vjp -;12 scalarize_vjp -"
comptime MOO_FN_ADDRESSES = 7
comptime MOO_FN_INTS = 91
comptime MOO_FN_FLOATS = 9

# ---- the arrays
comptime AM_ROWS = 0
comptime AM_SECOND = 1
comptime AM_THIRD = 2
comptime AM_GIVEN = 3
comptime AM_BOUNDS = 4
comptime AM_AIMS = 5
comptime AM_WEIGHTS = 6
# ---- the whole numbers
comptime QM_FUNC = 50
comptime QM_ALGORITHM = 51
comptime QM_MEMBERS = 52      # -1: none
comptime QM_GENERATIONS = 53
comptime QM_CONSTRAINTS = 54
comptime QM_SEED = 55         # -1: none
comptime QM_THERE = 56
comptime QM_NEAR = 57
comptime QM_METHOD = 58       # -1: none
comptime QM_LARGEST = 59
comptime QM_ONCE = 60
comptime QM_PARTITIONS = 61   # -1: none
comptime QM_DIMS = 62
comptime QM_OBJECTIVE = 63
comptime QM_INDICATOR = 64
comptime QM_ETA_CROSS = 65    # 1 where the setting is given
comptime QM_PROB_CROSS = 66
comptime QM_PROB_MUTATE = 67
comptime QM_SCALED = 68       # (69 .. 78: array 5; 79 .. 88: array 6)
comptime QM_MEASURED = 89     # MZ_*, -1: none
comptime QM_ENDS = 90
# ---- the settings
comptime FM_ETA_CROSS = 0
comptime FM_PROB_CROSS = 1
comptime FM_ETA_MUTATE = 2
comptime FM_PROB_MUTATE = 3
comptime FM_PROB_NEAR = 4
comptime FM_THETA = 5
comptime FM_RHO = 6
comptime FM_SCALING = 7
comptime FM_EPSILON = 8

comptime _MOST = 2147483647
comptime _MOST_STRONG = 4096       # SPEA2 keeps the distances between every two of 2 pop_size members, and their order: 8 pop_size^2 words
comptime _MOST_DIRECTIONS = 16384  # MOEA/D compares the neighbourhoods of every two directions before its first generation
comptime _where_root = "mojolearn.moo."


struct _Answers(Movable):
    """The answers of a call: a field of the RESULT each, or device words of the call's."""

    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], dtype: Int = MEMBER_F64) raises -> MooArray:
        """One more, of 64-bit words, and where it is written."""
        if self.made.there and f5_count(shape) > 0:
            return MooArray(self.made.make(name.copy(), dtype, shape, 8 * f5_count(shape), len(self.fields)), True, True)
        var field = f5_field(name, dtype, shape, False)
        var at = f5_addr(field)
        self.fields.append(field^)
        return MooArray(at, True, False)

    def mint(mut self, result: Int) raises:
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        f5_mint(own^, result)


# ---------------------------------------------------------------- what is asked


@always_inline
def _slot(k: Int) -> Int:
    """Where array k's rank stands, its extents and, 9 on, its dtype word behind it."""
    return 10 * k + (19 if k >= AM_AIMS else 0)


def _shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, _slot(k), _slot(k) + 1)


def _array(a: F5IntPtr, q: F5IntPtr, k: Int) -> MooArray:
    """Array k where it lies, float64 words."""
    return MooArray(a[unsafe_offset=k], True, a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=_slot(k) + 9]))


def _finite(x: MooArray, count: Int, name: String, where: String) raises:
    """An array holds finite numbers: one scan where it lies."""
    if count < 1:
        return
    var fine: Bool
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        fine = host_all_finite_f64(f5_floats(x.address), count)
    else:
        if x.there:
            fine = (lent_marks[DType.uint64](sequence_ctx(), x.address, count) & (LENT_NAN | LENT_INFINITE)) == 0
        else:
            fine = host_all_finite_f64(f5_floats(x.address), count)
    if not fine:
        raise Error("ValueError: " + where + ": " + name + " must hold finite numbers")


struct _Rows(Movable):
    """An array of a row a point and a column an objective."""

    var x: MooArray
    var n: Int
    var m: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, k: Int, name: String, least: Int, where: String) raises:
        """`least`: the fewest columns."""
        if a[unsafe_offset=k] == 0:
            raise Error("TypeError: " + where + ": " + name + " is required")
        var shape = _shape(q, k)
        if len(shape) != 2 or shape[0] < 1 or shape[1] < least:
            raise Error("ValueError: " + where + ": " + name + " must hold a row for each point and a column for each objective, (n, M) with M at least "
                        + String(least) + ", got shape " + f5_shape_text(shape))
        self.x = _array(a, q, k)
        self.n = shape[0]
        self.m = shape[1]
        if self.n > _MOST // (8 * self.m):
            raise Error("ValueError: " + where + ": " + name + " holds more numbers than one call takes")
        _finite(self.x, self.n * self.m, name, where)


def _line(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, count: Int, what: String, where: String) raises -> MooArray:
    """Array k, `count` finite numbers, `what` each; none where it is not given."""
    if a[unsafe_offset=k] == 0:
        return MooArray()
    var shape = _shape(q, k)
    if f5_count(shape) != count:
        raise Error("ValueError: " + where + ": " + name + " must hold " + what + ", (" + String(count) + ",), got shape " + f5_shape_text(shape))
    var x = _array(a, q, k)
    _finite(x, count, name, where)
    return x


def _required(x: MooArray, name: String, where: String) raises -> MooArray:
    if x.address == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")
    return x


def _count(q: F5IntPtr, slot: Int, name: String, least: Int, most: Int, where: String) raises -> Int:
    var v = q[unsafe_offset=slot]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def _setting(f: F5FloatPtr, slot: Int, name: String, least: Float64, most: Float64, where: String) raises -> Float64:
    var v = f[unsafe_offset=slot]
    if not (v >= least and v <= most):
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def _home(x: MooArray, count: Int) raises -> List[Float64]:
    """The numbers of a setting's array, by which the host decides."""
    return lent_home[DType.float64](x.address, count) if x.there else f5_lent[DType.float64](x.address, count)


# ---------------------------------------------------------------- the functions of a set of points


def _sort[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "non_dominated_sort"
    var f = _Rows(a, q, AM_ROWS, String("F"), 1, where)
    var broken = _line(a, q, AM_SECOND, String("CV"), f.n, String("a number for each row of F"), where)
    var answers = _Answers(f.x.there or broken.there)
    var to = answers.add(String("rank"), [f.n], MEMBER_I64)
    var fronts = moo_sort_on[C](f.x, f.n, f.m, broken, to)
    answers.fields.append(field_i64(String("n_fronts"), fronts))
    answers.mint(result)


def _ranks(a: F5IntPtr, q: F5IntPtr, n: Int, where: String) raises -> MooArray:
    """The rank of each row; none where it is not given. They are compared with each other alone, so the words of numbers serve."""
    return _line(a, q, AM_SECOND, String("rank"), n, String("a number for each row of F"), where)


def _crowding[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_where_root) + ("crowding_distance_vjp" if pulls else "crowding_distance")
    var f = _Rows(a, q, AM_ROWS, String("F"), 1, where)
    var rank = _ranks(a, q, f.n, where)
    var seed = MooArray()
    if pulls:
        seed = _required(_line(a, q, AM_GIVEN, String("grad_distance"), f.n, String("a number for each row of F"), where), String("grad_distance"), where)
    var answers = _Answers(f.x.there or rank.there or seed.there)
    var to = answers.add(String("grad_F"), [f.n, f.m]) if pulls else answers.add(String("distance"), [f.n])
    moo_crowding_on[C](f.x, f.n, f.m, rank, q[unsafe_offset=QM_ONCE] != 0, seed, to)
    answers.mint(result)


def _mask[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var y = _Rows(a, q, AM_ROWS, String("Y"), 1, String(_where_root) + "is_non_dominated")
    var answers = _Answers(y.x.there)
    var to = answers.add(String("mask"), [y.n], MEMBER_I64)
    moo_mask_on[C](y.x, y.n, y.m, q[unsafe_offset=QM_LARGEST] != 0, q[unsafe_offset=QM_ONCE] != 0, to)
    answers.mint(result)


def _volume[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_where_root) + ("hypervolume_vjp" if pulls else "hypervolume")
    var f = _Rows(a, q, AM_ROWS, String("F"), 2, where)
    if f.m > 3 and f.n > _MOST // (64 * f.m * f.m) // f.n:
        raise Error("ValueError: " + where + ": F holds " + String(f.n) + " rows; the lists of " + String(f.m) + " objectives pass what one call takes")
    if moo_face_work(f.n, f.m) > MOO_FACE_STEPS:
        raise Error("ValueError: " + where + ": the exact volume of " + String(f.n) + " points in " + String(f.m) + " objectives may take n (n / 2)^(M - 3) "
                    + "steps for each of them, more than one call is given (8 times that is at most 4294967296): give fewer points, those that no "
                    + "other dominates (is_non_dominated), or fewer objectives")
    var name = String("ref_point")
    var bound = _required(_line(a, q, AM_SECOND, name, f.m, String("a number for each objective"), where), name, where)
    var seed = MooArray()
    if pulls:
        seed = _required(_line(a, q, AM_GIVEN, String("grad_value"), 1, String("one number"), where), String("grad_value"), where)
    var answers = _Answers(f.x.there or bound.there or seed.there)
    var to: MooArray
    var to_bound = MooArray()
    if pulls:
        to = answers.add(String("grad_F"), [f.n, f.m])
        to_bound = answers.add(String("grad_ref_point"), _shape(q, AM_SECOND))
    else:
        to = answers.add(String("value"), List[Int]())
    moo_volume_on[C](f.x, f.n, f.m, bound, q[unsafe_offset=QM_LARGEST] != 0, seed, to, to_bound)
    answers.mint(result)


def _indicator_name(which: Int) -> String:
    var names: List[String] = [String("gd"), String("gd_plus"), String("igd"), String("igd_plus"), String("spread")]
    return names[which].copy()


def _indicator[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var which = q[unsafe_offset=QM_INDICATOR]
    var where = String(_where_root) + (String("indicator_vjp") if pulls else _indicator_name(which))
    var f = _Rows(a, q, AM_ROWS, String("F"), 1, where)
    var k = 0
    var front = MooArray()
    if which != IN_SPREAD or a[unsafe_offset=AM_SECOND] != 0:
        var pf = _Rows(a, q, AM_SECOND, String("pf"), 1, where)
        if pf.m != f.m:
            raise Error("ValueError: " + where + ": pf has " + String(pf.m) + " objectives and F " + String(f.m))
        k = pf.n
        front = pf.x
    if which == IN_SPREAD and (f.m != 2 or f.n < 2):
        raise Error("ValueError: " + where + ": the spread is of two objectives and at least two points, got F of shape (" + String(f.n) + ", "
                    + String(f.m) + ")")
    var seed = MooArray()
    if pulls:
        seed = _required(_line(a, q, AM_GIVEN, String("grad_value"), 1, String("one number"), where), String("grad_value"), where)
    var answers = _Answers(f.x.there or front.there or seed.there)
    var to = answers.add(String("grad_F"), [f.n, f.m]) if pulls else answers.add(String("value"), List[Int]())
    if which == IN_SPREAD:
        moo_spread_on[C](f.x, f.n, front, k, seed, to)
    else:
        var to_front = MooArray()
        if pulls:
            to_front = answers.add(String("grad_pf"), [k, f.m])
        moo_indicator_on[C](which, f.x, f.n, front, k, f.m, seed, to, to_front)
    answers.mint(result)


# ---------------------------------------------------------------- the scalarizations


def _words(f: F5FloatPtr, q: F5IntPtr, where: String) raises -> List[UInt64]:
    """The settings a scalarization reads, among a population step's."""
    var words = List[UInt64](length=MG_LEN, fill=UInt64(0))
    words[MG_THETA] = dw(_setting(f, FM_THETA, String("theta"), 0.0, 1.0e300, where))
    words[MG_RHO] = dw(_setting(f, FM_RHO, String("rho"), 0.0, 1.0e300, where))
    return words^  # (MG_D and MG_WIDE: moo/evolve.mojo's)


def _scalarize[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, pulls: Bool, result: Int) raises:
    var where = String(_where_root) + ("scalarize_vjp" if pulls else "scalarize")
    var kind = q[unsafe_offset=QM_METHOD]
    if a[unsafe_offset=AM_ROWS] == 0:
        raise Error("TypeError: " + where + ": F is required")
    var shape = _shape(q, AM_ROWS)
    if len(shape) < 1 or f5_count(shape) < 1:
        raise Error("ValueError: " + where + ": F must hold the objectives along its last axis, (..., M), got shape " + f5_shape_text(shape))
    var m = shape[len(shape) - 1]
    var n = f5_count(shape) // m
    var lead = List[Int]()
    for e in range(len(shape) - 1):  # small-loop(the axes before the objectives)
        lead.append(shape[e])
    var x = _array(a, q, AM_ROWS)
    _finite(x, n * m, String("F"), where)
    var each = String("a number for each objective")
    var weights = _required(_line(a, q, AM_SECOND, String("weights"), m, each, where), String("weights"), where)
    var point = _line(a, q, AM_THIRD, String("ideal_point"), m, each, where)
    var bounds = _line(a, q, AM_BOUNDS, String("epsilon"), m, each, where)
    if kind == MK_EPSILON:
        if point.address != 0:
            raise Error("ValueError: " + where + ": ideal_point is not read with method='epsilon_constraint', which takes the bounds epsilon")
        point = _required(bounds, String("epsilon"), where)
    elif bounds.address != 0:
        raise Error("ValueError: " + where + ": epsilon is read with method='epsilon_constraint' alone; the others take ideal_point")
    elif point.address != 0 and kind == MK_WEIGHTED_SUM:
        raise Error("ValueError: " + where + ": ideal_point is not read with method='weighted_sum', whose minima do not depend on it")
    var words = _words(f, q, where)
    words[MG_OBJECTIVE] = UInt64(_count(q, QM_OBJECTIVE, String("objective"), 0, m - 1, where))
    var seed = MooArray()
    if pulls:
        seed = _required(_line(a, q, AM_GIVEN, String("grad_outputs"), n, String("a number for each row of F"), where), String("grad_outputs"), where)
    var answers = _Answers(x.there or weights.there or point.there or seed.there)
    var to: MooArray
    var to_weights = MooArray()
    var to_point = MooArray()
    if pulls:
        to = answers.add(String("grad_F"), shape)
        to_weights = answers.add(String("grad_weights"), _shape(q, AM_SECOND))
        to_point = answers.add(String("grad_point"), [m if point.address != 0 else 0])
    else:
        to = answers.add(String("value"), lead)
    moo_scalarize_on[C](kind, x, n, m, weights, point, words^, seed, to, to_weights, to_point)
    answers.mint(result)


# ---------------------------------------------------------------- directions and boxes


def _directions[C: WordColumn](q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "get_reference_directions"
    var m = _count(q, QM_DIMS, String("n_dim"), 2, 64, where)
    if q[unsafe_offset=QM_PARTITIONS] == -1:
        raise Error("TypeError: " + where + ": n_partitions is required: how many parts each axis is divided in")
    var partitions = _count(q, QM_PARTITIONS, String("n_partitions"), 1, 1 << 20, where)
    var rows = moo_direction_count(m, partitions, 1 << 24)
    if rows > 1 << 24:
        raise Error("ValueError: " + where + ": " + String(partitions) + " partitions of " + String(m) + " objectives make more than 16777216 directions")
    var scaled = q[unsafe_offset=QM_SCALED] != 0
    var scaling = _setting(f, FM_SCALING, String("scaling"), 0.0, 1.0, where) if scaled else 1.0
    var answers = _Answers(q[unsafe_offset=QM_THERE] != 0)
    moo_directions_on[C](m, partitions, rows, scaled, scaling, answers.add(String("ref_dirs"), [rows, m]))
    answers.mint(result)


def _boxes[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "nondominated_partitioning"
    var y = _Rows(a, q, AM_ROWS, String("Y"), 2, where)
    var name = String("ref_point")
    var bound = _required(_line(a, q, AM_SECOND, name, y.m, String("a number for each objective"), where), name, where)
    var boxes = moo_box_count(y.n, y.m, 1 << 24)
    if boxes > 1 << 24 or 2 * boxes > _MOST // y.m:
        raise Error("ValueError: " + where + ": " + String(y.n) + " outcomes of " + String(y.m) + " objectives divide the region in more than 16777216 "
                    + "boxes: give the ones that no other dominates (is_non_dominated)")
    var answers = _Answers(y.x.there or bound.there)
    moo_boxes_on[C](y.x, y.n, y.m, bound, answers.add(String("hypercell_bounds"), [2, boxes, y.m]))
    answers.mint(result)


# ---------------------------------------------------------------- the evolution


def _minimize[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "minimize"
    if q[unsafe_offset=QM_FUNC] == 0:
        raise Error("TypeError: " + where + ": problem must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of one point, (D,)")
    var wide = ProgramLiterals()
    var program = points_plan(q[unsafe_offset=QM_FUNC], where, "problem must be a mojolearn.optimize.UserObjective", wide, 1, False)
    var d = um_plan_header(program, UH_D)
    var constraints = _count(q, QM_CONSTRAINTS, String("n_ieq_constr"), 0, 1 << 20, where)
    var m = um_plan_header(program, UH_OUTN) - constraints
    if m < 2:
        raise Error("ValueError: " + where + ": the program of problem answers " + String(m + constraints) + " numbers, " + String(constraints)
                    + " of them constraints; at least two objectives are needed (of one take optimize.differential_evolution)")
    var algorithm = q[unsafe_offset=QM_ALGORITHM]
    var each = String("a number for each variable of the program")
    var low = _home(_required(_line(a, q, AM_ROWS, String("xl"), d, each, where), String("xl"), where), d)
    var high = _home(_required(_line(a, q, AM_SECOND, String("xu"), d, each, where), String("xu"), where), d)
    for j in range(d):  # small-loop(the variables)
        if not (low[j] <= high[j]):
            raise Error("ValueError: " + where + ": variable " + String(j) + " has the bounds " + String(low[j]) + " and " + String(high[j])
                        + "; the lower one must not be above the upper one")
    var directions = MooArray()
    var count = 0
    var directed = algorithm == MA_NSGA3 or algorithm == MA_MOEAD
    if a[unsafe_offset=AM_THIRD] != 0:
        if not directed:
            raise Error("ValueError: " + where + ": ref_dirs is for algorithm='nsga3' or 'moead'; the others have no reference directions")
        var rows = _Rows(a, q, AM_THIRD, String("ref_dirs"), 2, where)
        if rows.m != m:
            raise Error("ValueError: " + where + ": ref_dirs has " + String(rows.m) + " columns and the program " + String(m) + " objectives")
        directions = rows.x
        count = rows.n
    elif directed:
        raise Error("TypeError: " + where + ": algorithm='" + ("nsga3" if algorithm == MA_NSGA3 else "moead") + "' needs ref_dirs, a direction a row: "
                    + "get_reference_directions('das-dennis', " + String(m) + ", n_partitions)")
    var members = q[unsafe_offset=QM_MEMBERS]
    if members == -1:
        members = count if directed else 100
    if a[unsafe_offset=AM_AIMS] != 0:
        if algorithm != MA_RNSGA2:
            raise Error("ValueError: " + where + ": ref_points is for algorithm='rnsga2' alone; 'nsga3' and 'moead' take ref_dirs")
        var aims = _Rows(a, q, AM_AIMS, String("ref_points"), 2, where)
        if aims.m != m:
            raise Error("ValueError: " + where + ": ref_points has " + String(aims.m) + " columns and the program " + String(m) + " objectives")
        directions = aims.x
        count = aims.n
    elif algorithm == MA_RNSGA2:
        raise Error("TypeError: " + where + ": algorithm='rnsga2' needs ref_points, the objectives you would like, a point a row")
    if members < 2 or members > 1 << 20:
        raise Error("ValueError: " + where + ": pop_size must be from 2 to 1048576, got " + String(members))
    if algorithm == MA_MOEAD and members != count:
        raise Error("ValueError: " + where + ": MOEA/D has a member a direction: pop_size must be None or " + String(count) + ", got " + String(members))
    if algorithm == MA_MOEAD and members > _MOST_DIRECTIONS:
        raise Error("ValueError: " + where + ": MOEA/D takes at most " + String(_MOST_DIRECTIONS) + " directions, got " + String(members))
    if algorithm == MA_SPEA2 and members > _MOST_STRONG:
        raise Error("ValueError: " + where + ": pop_size must be at most " + String(_MOST_STRONG) + " with algorithm='spea2', which keeps the distances "
                    + "between every two members, got " + String(members))
    var ends = q[unsafe_offset=QM_ENDS] != 0
    var measured = q[unsafe_offset=QM_MEASURED]
    if algorithm != MA_RNSGA2 and (ends or a[unsafe_offset=AM_WEIGHTS] != 0):
        raise Error("ValueError: " + where + ": weights and extreme_points_as_reference_points are for algorithm='rnsga2' alone")
    if measured != -1 and algorithm != MA_RNSGA2 and algorithm != MA_SPEA2:
        raise Error("ValueError: " + where + ": normalization is for algorithm='rnsga2' and 'spea2'; the others measure no distance by it")
    if measured == -1:
        measured = MZ_FRONT if algorithm == MA_RNSGA2 else MZ_NO
    if algorithm == MA_RNSGA2 and count + (m if ends else 0) > _MOST // (16 * members):
        raise Error("ValueError: " + where + ": ref_points holds " + String(count) + " points; with " + String(members) + " members that passes what one "
                    + "call takes")
    var generations = _count(q, QM_GENERATIONS, String("n_gen"), 1, MOO_GENERATIONS, where)
    var seed = q[unsafe_offset=QM_SEED]
    if seed == -1:
        seed = Int(seed_of_none(SEED_NONE_SOLVER, where) & 0xFFFFFFFF)
    elif seed < 0 or seed > 4294967295:
        raise Error("ValueError: " + where + ": seed must be from 0 to 4294967295, got " + String(seed))
    var task = MooTask(algorithm, members, d, m, constraints, generations, seed)
    if 4 * members > _MOST // max(d, m + constraints):
        raise Error("ValueError: " + where + ": a population of " + String(members) + " members of " + String(d) + " variables passes 2147483647 numbers")
    task.settings = _words(f, q, where)
    # (each algorithm's own: the spread and the share of the crossover)
    var eta = 15.0
    if directed:
        eta = 30.0 if algorithm == MA_NSGA3 else 20.0
    var share = 1.0 if directed else 0.9
    if q[unsafe_offset=QM_ETA_CROSS] != 0:
        eta = _setting(f, FM_ETA_CROSS, String("eta_crossover"), 0.0, 1.0e6, where)
    if q[unsafe_offset=QM_PROB_CROSS] != 0:
        share = _setting(f, FM_PROB_CROSS, String("prob_crossover"), 0.0, 1.0, where)
    var moves = 1.0 / Float64(d)
    if q[unsafe_offset=QM_PROB_MUTATE] != 0:
        moves = _setting(f, FM_PROB_MUTATE, String("prob_mutation"), 0.0, 1.0, where)
    task.settings[MG_ETA_CROSS] = dw(eta)
    task.settings[MG_PROB_CROSS] = dw(share)
    task.settings[MG_ETA_MUTATE] = dw(_setting(f, FM_ETA_MUTATE, String("eta_mutation"), 0.0, 1.0e6, where))
    task.settings[MG_PROB_MUTATE] = dw(moves)
    task.settings[MG_PROB_NEAR] = dw(_setting(f, FM_PROB_NEAR, String("prob_neighbor_mating"), 0.0, 1.0, where))
    task.settings[MG_SEED] = UInt64(seed)
    if algorithm == MA_MOEAD:
        task.near = min(_count(q, QM_NEAR, String("n_neighbors"), 2, 1 << 20, where), members)
        task.settings[MG_NEAR] = UInt64(task.near)
        task.kind = q[unsafe_offset=QM_METHOD]
        if task.kind == -1:
            task.kind = MK_TCHEBYCHEFF if m == 2 else MK_PBI
    if algorithm == MA_RNSGA2:
        task.epsilon = _setting(f, FM_EPSILON, String("epsilon"), 0.0, 1.0e300, where)
        task.ends = ends
        task.weights = _line(a, q, AM_WEIGHTS, String("weights"), m, String("a number for each objective"), where)
        if task.weights.address != 0:
            var told = _home(task.weights, m)
            var some = False
            for k in range(m):  # small-loop(the objectives)
                if told[k] < 0.0:
                    raise Error("ValueError: " + where + ": weights must not be below 0, got " + String(told[k]))
                some = some or told[k] > 0.0
            if not some:
                raise Error("ValueError: " + where + ": weights must have a number above 0")
    task.measured = measured
    for j in range(d):  # small-loop(the variables)
        task.table.append(dw(low[j]))
    for j in range(d):  # small-loop(the variables)
        task.table.append(dw(high[j]))
    task.directions = directions
    task.count = count
    if a[unsafe_offset=AM_GIVEN] != 0:
        var starts = _Rows(a, q, AM_GIVEN, String("sampling"), 1, where)
        if starts.m != d or starts.n > members:
            raise Error("ValueError: " + where + ": sampling must hold at most " + String(members) + " points of " + String(d) + " variables, got shape ("
                        + String(starts.n) + ", " + String(starts.m) + ")")
        task.starts = starts.x
        task.given = starts.n
    var answers = _Answers(q[unsafe_offset=QM_THERE] != 0 or directions.there or task.starts.there or task.weights.there)
    task.x = answers.add(String("X"), [members, d])
    task.f = answers.add(String("F"), [members, m])
    task.g = answers.add(String("G"), [members, constraints])
    task.broken = answers.add(String("CV"), [members])
    task.rank = answers.add(String("rank"), [members], MEMBER_I64)
    moo_evolve_on[C](task, program, wide, where)
    answers.fields.append(field_i64(String("nfev"), members * generations))
    answers.mint(result)


# ---------------------------------------------------------------- the entry


def _run[C: WordColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == 0:
        _minimize[C](a, q, f, result)
    elif operation == 1:
        _sort[C](a, q, result)
    elif operation == 2 or operation == 9:
        _crowding[C](a, q, operation == 9, result)
    elif operation == 3:
        _mask[C](a, q, result)
    elif operation == 4 or operation == 10:
        _volume[C](a, q, operation == 10, result)
    elif operation == 5 or operation == 11:
        _indicator[C](a, q, operation == 11, result)
    elif operation == 6 or operation == 12:
        _scalarize[C](a, q, f, operation == 12, result)
    elif operation == 7:
        _directions[C](q, f, result)
    elif operation == 8:
        _boxes[C](a, q, result)
    else:
        raise Error("RuntimeError: mojolearn moo entry: unknown operation " + String(operation))


def moo_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.moo.functions.v1" (module note)."""
    try:
        if na != MOO_FN_ADDRESSES or np != MOO_FN_INTS or nf != MOO_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn moo entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 and int32 numbers on the device widened there)
        for k in range(MOO_FN_ADDRESSES):  # small-loop(the arrays)
            wide.ranked(k, _slot(k) + 9, _slot(k))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[MooHost](operation, f5_ints(wide.aa), f5_ints(wide.pp), f5_floats(ff), result)
        else:
            _run[MooDevice](operation, f5_ints(wide.aa), f5_ints(wide.pp), f5_floats(ff), result)
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
