# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF mojolearn.ot: the table "mojolearn.ot.functions.v1", one entry on every column (ot/function_rows_ot.mojo routes
it; core/schema/functions/ot.json and the ot_*.json beside it describe the public functions over it).

THE OPERATIONS: 0 dist, 1 emd (emd, emd2), 2 emd_1d (emd_1d, emd2_1d), 3 wasserstein_1d, 4 sinkhorn (sinkhorn, sinkhorn2),
5 empirical_sinkhorn (and 2), 6 empirical_sinkhorn_divergence, 7 sinkhorn_unbalanced (and 2), 8 partial_wasserstein (and 2),
9 entropic_partial_wasserstein, 10 barycenter (and barycenter_sinkhorn), 11 free_support_barycenter, 12 gromov_wasserstein (and 2),
13 entropic_gromov_wasserstein (and 2), 14 sliced (and max sliced), 15 plan_vjp, 16 transport_new, 17 sinkhorn_transport_fit,
18 emd_transport_fit, 19 transport_map (and inverse_transport_map).
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (OT_ADDRESSES): 0 a, 1 b, 2 M, 3 the first points, 4 the second, 5 the coordinates' weights or a barycenter's, 6 C1,
    7 C2, 8 a plan or a start (G0, X_init, G, coupling_), 9 a gradient, projections, a reference plan c or the known points,
    10 and 11 the starts of the scalings, or the labels, 12 reg_m; 13 and 14 the measures' points and weights, array lists
  ints (OT_INTS): of array k its dtype word at 10 k, its rank at 10 k + 1, its extents from 10 k + 2 on; 130 the form (0 the plan,
    1 the cost), 131 method, 132 the most iterations, 133 log, 134 a choice of the function's own, 135 metric, 136 p is given,
    137 a count of the function's own, 138 the seed, 139 warn, 140 the checks of the marginals, 141 the loss or the
    regularization's kind, 142 the solver or the cost's norm, 143 how a gradient is taken (the rule's alone: ot/rules_ot.mojo),
    144 armijo, 145 m is given, 146 center_dual (plan_vjp's center)
  floats (OT_FLOATS): 0 reg, 1 the tolerance, 2 tau, 3 p, 4 the mass m or limit_max, 5 epsilon0, 6 and 7 the relative and the
    absolute tolerance
THE RESULT: fields minted here, float32; every sum is made in binary64. An answer of a call that was lent an array on the device
stays there.

A COST MATRIX between points is spatial.distance.cdist's own answer, asked through the library's exported function (core/verify_c.mojo,
as metrics/silhouette_forms.mojo asks for its distances), so no distance is written here; one made from points on the device is made
there. CARE: once per call. No state: a second binary compiling this file holds nothing."""
from core.c_array_block import CArrayBlock
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_lent import LentAnswers, on_device_array
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_lent
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SchemaValue
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import result_at
from core.verify_c import verify_c_function_call, verify_c_function_find, verify_c_result_free
from ot.adjoint import plan_pulled
from ot.average import Cloud, free_support_average, projected_average
from ot.exact import levelled, partial_transport, transport_plan
from ot.gromov import GromovPlan, gromov_entropic, gromov_exact, gromov_space
from ot.line import LineSide, line_costs, line_plan, line_transport
from ot.run import OtRun, ot_sized
from ot.scaling import (
    SM_EPSILON, SM_LOG, SM_STABILIZED, Scaled, ScalingAsk, costs_of, factor_of, partial_plan, plan_of, scaled, softened_plan,
)
from ot.words import (
    OK_LABELS, OK_LEAST, OK_MOVE, OK_NORMAL, OK_OUTER, OK_UNIT, OK_WITH, OM_EXP, OM_LOG1P, OM_SQUARE, OM_XLOGX, OW_ADD, OW_DIV,
    OW_GREATEST, OW_KL, OW_MUL, OW_ONE, OW_POWER, OW_SUB, SQ_ERR, SQ_NITER,
)
from std.math import isinf

comptime OT_ABI = "mojolearn.ot.functions.v1"
comptime OT_OPERATION_COUNT = 20
comptime OT_OPERATIONS = "0 dist -;1 emd -;2 emd_1d -;3 wasserstein_1d -;4 sinkhorn -;5 empirical_sinkhorn -;6 empirical_sinkhorn_divergence -;7 sinkhorn_unbalanced -;8 partial_wasserstein -;9 entropic_partial_wasserstein -;10 barycenter -;11 free_support_barycenter -;12 gromov_wasserstein -;13 entropic_gromov_wasserstein -;14 sliced_wasserstein_distance -;15 plan_vjp -;16 transport_new -;17 sinkhorn_transport_fit -;18 emd_transport_fit -;19 transport_map -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime OT_ADDRESSES = 15
comptime OT_INTS = 150
comptime OT_FLOATS = 8

comptime _A_A = 0
comptime _A_B = 1
comptime _A_M = 2
comptime _A_X = 3
comptime _A_Y = 4
comptime _A_W = 5
comptime _A_C1 = 6
comptime _A_C2 = 7
comptime _A_PLAN = 8
comptime _A_OTHER = 9
comptime _A_START_F = 10
comptime _A_START_G = 11
comptime _A_REG_M = 12
comptime _A_POINTS = 13
comptime _A_WEIGHTS = 14
comptime _Q_FORM = 130
comptime _Q_METHOD = 131
comptime _Q_MOST = 132
comptime _Q_LOG = 133
comptime _Q_CHOICE = 134
comptime _Q_METRIC = 135
comptime _Q_P_GIVEN = 136
comptime _Q_COUNT = 137
comptime _Q_SEED = 138
comptime _Q_WARN = 139
comptime _Q_CHECK = 140
comptime _Q_KIND = 141
comptime _Q_SOLVER = 142
comptime _Q_ARMIJO = 144
comptime _Q_M_GIVEN = 145
comptime _Q_CENTER = 146
comptime _F_REG = 0
comptime _F_STOP = 1
comptime _F_TAU = 2
comptime _F_P = 3
comptime _F_MASS = 4
comptime _F_EPSILON0 = 5
comptime _F_REL = 6
comptime _F_ABS = 7

#: spatial.distance's metrics by their codes (neighbors/impl/distance/detail/distance_cells.mojo PD_*; the schema's spellings)
comptime _MINKOWSKI = 4


struct _Request(ImplicitlyCopyable, Movable):
    """The request's three lists of words."""
    var a: FnIntPtr
    var q: FnIntPtr
    var f: FnF64Ptr
    var who: StaticString

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, who: StaticString):
        self.a = a
        self.q = q
        self.f = f
        self.who = who

    def array(self, k: Int) raises -> FnArray:
        return fn_array(self.a, self.q, k, 10 * k + 1, 10 * k)

    def whole(self, k: Int) -> Int:
        return self.q[unsafe_offset=k]

    def real(self, k: Int) -> Float64:
        return self.f[unsafe_offset=k]

    def refused(self, text: String) -> Error:
        return Error("ValueError: mojolearn." + String(self.who) + ": " + text)


struct _Answers(Movable):
    """The RESULT's fields in the order they are put."""
    var fields: FnResult
    var lent: LentAnswers

    def __init__(out self, there: Bool):
        self.fields = FnResult(List[String](), List[Int]())
        self.lent = LentAnswers(there)

    def put(mut self, mut r: OtRun, name: String, shape: List[Int], at: Int) raises:
        """The numbers from word `at` on."""
        var which = self.fields.named(name.copy(), FN_F32)
        r.give(self.fields, self.lent, which, shape, at)

    def put_whole(mut self, mut r: OtRun, name: String, shape: List[Int], at: Int) raises:
        """The int32 words from `at` on."""
        var which = self.fields.named(name.copy(), FN_I32)
        r.give_ints(self.fields, self.lent, which, shape, at)

    def warn(mut self, q: _Request, text: String):
        if q.whole(_Q_WARN) != 0:
            self.fields.notice(MEMBER_NOTICE_CATEGORY_USER, "mojolearn." + String(q.who) + ": " + text)

    def mint(mut self, mut r: OtRun) raises -> Int:
        r.settle()
        self.lent.give(self.fields)
        return self.fields.mint()


# ---------------------------------------------------------------- what a call is given


def _matrix(mut r: OtRun, q: _Request, k: Int, name: String, mut rows: Int, mut columns: Int) raises -> Int:
    """Array k, a matrix: its word and its extents."""
    var x = q.array(k)
    if not x.given() or x.rank() != 2 or x.dims[0] < 1 or x.dims[1] < 1:
        raise q.refused(name + " is a matrix of at least one row and one column")
    rows = x.dims[0]
    columns = x.dims[1]
    var at = r.array(x)
    r.check(at, rows * columns)
    return at


def _weights(mut r: OtRun, q: _Request, k: Int, name: String, count: Int) raises -> Int:
    """The weights of array k, `count` of them; not given, or empty: one share each of a mass of 1."""
    var x = q.array(k)
    if not x.given() or x.count() == 0:
        return r.filled(count, 1.0 / Float64(count))
    if x.rank() != 1 or x.count() != count:
        raise q.refused(name + " holds one weight for each of the " + String(count) + " places of its side")
    var at = r.array(x)
    r.check(at, count, True)
    return at


def _second_weights(mut r: OtRun, q: _Request, n: Int, mut problems: Int) raises -> Int:
    """b, (n,), or (n, h), a problem a column: h lists of n, one after another."""
    var x = q.array(_A_B)
    problems = 1
    if not x.given() or x.count() == 0 or x.rank() < 2:
        return _weights(r, q, _A_B, String("b"), n)
    if x.rank() != 2 or x.dims[0] != n:
        raise q.refused("b is (n,), or (n, h) with a problem a column, n the columns of M")
    problems = x.dims[1]
    var at = r.array(x)
    r.check(at, n * problems, True)
    return r.turned(at, n, problems)


def _points(q: _Request, k: Int, name: String) raises -> FnArray:
    """Array k, a point a row; a list of numbers is points on a line."""
    var x = q.array(k)
    if not x.given() or x.rank() < 1 or x.rank() > 2 or x.count() < 1:
        raise q.refused(name + " holds a point a row, (n, d); (n,) for points on a line")
    if x.rank() == 1:
        x.dims.append(1)
    return x^


def _metric_name(code: Int) -> String:
    var names: List[String] = [
        "euclidean", "sqeuclidean", "cityblock", "chebyshev", "minkowski", "cosine", "correlation", "canberra", "braycurtis",
        "jensenshannon", "seuclidean", "mahalanobis", "hamming", "jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule",
    ]
    return names[code].copy()


def _lend(mut block: CArrayBlock, key: String, given: FnArray) raises:
    """An array of the request handed on where it lies."""
    var x = given.copy()
    if on_device_array(x):
        block.add_described(key, device_lend_record(x.address, x.dtype, x.dims), device_lend_word(x.dtype), x.dims)
    else:
        block.add(key, x.address, x.dtype, x.dims)


def _costs(mut r: OtRun, q: _Request, x: FnArray, y: FnArray) raises -> Int:
    """The cost of every point of x to every one of y by the call's metric, p and w (module note): the word of the matrix."""
    if x.dims[1] != y.dims[1]:
        raise q.refused("the points of the two sides have as many coordinates, got " + String(x.dims[1]) + " and " + String(y.dims[1]))
    var metric = q.whole(_Q_METRIC)
    var keys: List[String] = [String("metric")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, _metric_name(metric)))
    if metric == _MINKOWSKI and q.whole(_Q_P_GIVEN) != 0:
        keys.append(String("p"))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, q.real(_F_P), String("")))
    var block = CArrayBlock()
    _lend(block, String("XA"), x)
    _lend(block, String("XB"), y)
    var w = q.array(_A_W)
    if w.given():
        _lend(block, String("w"), w)
    var handle = verify_c_function_call(verify_c_function_find(String("spatial.distance.cdist")), keys, values, block.keys, block.datas,
                                        block.ranks, block.shapes, block.dtypes, 0, 0)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    var count = x.dims[0] * y.dims[0]
    var at = 0
    try:
        var made = result_at(handle)
        if len(made[].arrays) < 1 or made[].arrays[0].rows != x.dims[0]:
            raise Error("RuntimeError: mojolearn.ot entry: cdist did not answer the points' distances")
        if made[].arrays[0].on_device():
            r.lent = True
            at = r.m.lend_words(made[].arrays[0].device_word(0), count, FN_F32, FN_F64)
            r.settle()  # (the answer is freed below)
        else:
            var dims: List[Int] = [count]
            at = r.array(FnArray(Int(made[].arrays[0].data.unsafe_ptr()), FN_F32, dims^))
    except error:
        verify_c_result_free(handle)
        raise error^
    verify_c_result_free(handle)
    r.check(at, count)
    return at


def _looked(mut r: OtRun, q: _Request) raises:
    """The refusal of a value that is none, or of a negative weight, before the first iteration. Waits."""
    r.checked(String(q.who), String("the arrays"))


# ---------------------------------------------------------------- 0 .. 3: costs, exact plans, a line


def _dist(q: _Request) raises -> Int:
    var x = _points(q, _A_X, String("x1"))
    var y = x.copy()
    if q.array(_A_Y).given():
        y = _points(q, _A_Y, String("x2"))
    var r = OtRun(x.dims[0] * y.dims[0], x.dims[0] * y.dims[0])
    var at = _costs(r, q, x, y)
    var out = _Answers(r.lent)
    out.put(r, String("M"), [x.dims[0], y.dims[0]], at)
    return out.mint(r)


def _centre(mut r: OtRun, u: Int, v: Int, a: Int, b: Int, m: Int, n: Int) raises:
    """The duals moved by one number, up here and down there, so that both sides' weighted means are one (POT's center_dual). Waits."""
    var first = r.inner(u, a, m)
    var second = r.inner(v, b, n)
    var total_a = r.folded(a, m)
    var total_b = r.folded(b, n)
    var ends: List[Float64] = [r.read(first, 1)[0], r.read(second, 1)[0], r.read(total_a, 1)[0], r.read(total_b, 1)[0]]
    var by = (ends[1] - ends[0]) / (ends[2] + ends[3])
    var both = r.numbers([by, -by])
    r.step[OK_WITH, OW_ADD + OW_ONE](m, m, u, both, u)
    r.step[OK_WITH, OW_ADD + OW_ONE](n, n, v, both + 1, v)


def _ended(mut answers: _Answers, q: _Request, state: Int):
    if state != 1:
        answers.warn(q, String("numItermax reached before optimality. Try to increase numItermax."))


def _emd(q: _Request) raises -> Int:
    var given = q.array(_A_M)
    var r = OtRun(given.count(), 4 * given.count())
    var m = 0
    var n = 0
    var cost = _matrix(r, q, _A_M, String("M"), m, n)
    var a = _weights(r, q, _A_A, String("a"), m)
    var second = q.array(_A_B)
    if second.rank() > 1:
        raise q.refused("b is one list of weights: give each problem a call")
    var b = _weights(r, q, _A_B, String("b"), n)
    _looked(r, q)
    var even = levelled(r, a, b, m, n, String(q.who), q.whole(_Q_CHECK) != 0)
    var moved = transport_plan(r, a, even, cost, m, n, q.whole(_Q_MOST))
    var out = _Answers(r.lent)
    var value = r.inner(moved.plan, cost, m * n)
    var log = q.whole(_Q_LOG) != 0
    if q.whole(_Q_FORM) == 0:
        out.put(r, String("G"), [m, n], moved.plan)
        if log:
            out.put(r, String("cost"), List[Int](), value)
    else:
        out.put(r, String("cost"), List[Int](), value)
        if log:
            out.put(r, String("G"), [m, n], moved.plan)
    if log:
        if q.whole(_Q_CENTER) != 0:
            _centre(r, moved.u, moved.v, a, even, m, n)
        out.put(r, String("u"), [m], moved.u)
        out.put(r, String("v"), [n], moved.v)
        var code = r.filled_ints(1, moved.state)
        out.put_whole(r, String("result_code"), List[Int](), code)
    _ended(out, q, moved.state)
    return out.mint(r)


def _line_power(q: _Request) raises -> Float64:
    """The power of the distance on a line that the metric's cost is."""
    var metric = q.whole(_Q_METRIC)
    if metric == 1:
        return 2.0
    if metric == _MINKOWSKI:
        if not (q.real(_F_P) >= 1.0) or isinf(q.real(_F_P)):
            raise q.refused("p is a finite number of 1 or more: with less, the sorted plan is not the best")
        return q.real(_F_P)
    return 1.0


def _line_values(mut r: OtRun, q: _Request, k: Int, name: String) raises -> Tuple[Int, Int]:
    """(the word of the numbers of a list on a line, how many)."""
    var x = q.array(k)
    if not x.given() or x.count() < 1 or x.rank() > 2 or (x.rank() == 2 and x.dims[1] != 1):
        raise q.refused(name + " holds numbers on a line, (n,) or (n, 1)")
    var at = r.array(x)
    r.check(at, x.count())
    return (at, x.count())


def _emd_1d(q: _Request) raises -> Int:
    var r = OtRun(4096, 4096)
    var x = _line_values(r, q, _A_X, String("x_a"))
    var y = _line_values(r, q, _A_Y, String("x_b"))
    var n = x[1]
    var m = y[1]
    var weighted_a = q.array(_A_A).given() and q.array(_A_A).count() > 0
    var weighted_b = q.array(_A_B).given() and q.array(_A_B).count() > 0
    var a = _weights(r, q, _A_A, String("a"), n)
    var b = _weights(r, q, _A_B, String("b"), m)
    _looked(r, q)
    if weighted_a or weighted_b:
        _ = levelled(r, a, b, n, m, String(q.who), q.whole(_Q_CHECK) != 0)
    var made = line_transport(r, LineSide(x[0], n, a if weighted_a else -1, 0), LineSide(y[0], m, b if weighted_b else -1, 0), 1,
                              _line_power(q))
    var log = q.whole(_Q_LOG) != 0
    var value = line_costs(r, made, 1)
    var out = _Answers(r.lent)
    var plan = 0
    if q.whole(_Q_FORM) == 0 or log:
        ot_sized(String(q.who), n * m)
        plan = line_plan(r, made, n, m)
    if q.whole(_Q_FORM) == 0:
        out.put(r, String("G"), [n, m], plan)
        if log:
            out.put(r, String("cost"), List[Int](), value)
    else:
        out.put(r, String("cost"), List[Int](), value)
        if log:
            out.put(r, String("G"), [n, m], plan)
    return out.mint(r)


def _side(mut r: OtRun, q: _Request, k: Int, weights: Int, name: String, mut columns: Int) raises -> LineSide:
    """A side of wasserstein_1d: values (n,) or (n, d), a problem a column, and weights of that shape, or (n,) for all."""
    var x = q.array(k)
    if not x.given() or x.rank() < 1 or x.rank() > 2 or x.count() < 1:
        raise q.refused(name + "_values holds numbers, (n,), or (n, d) with a problem a column")
    var n = x.dims[0]
    var d = x.dims[1] if x.rank() == 2 else 1
    if columns > 0 and d != columns:
        raise q.refused("u_values and v_values have as many columns, got " + String(columns) + " and " + String(d))
    columns = d
    var at = r.array(x)
    r.check(at, n * d)
    var values = r.turned(at, n, d) if d > 1 else at
    var w = q.array(weights)
    if not w.given() or w.count() == 0:
        return LineSide(values, n, -1, 0)
    if w.rank() > 2 or w.dims[0] != n or (w.rank() == 2 and w.dims[1] != d):
        raise q.refused(name + "_weights has the shape of " + name + "_values, or is one list for all columns")
    var given = r.array(w)
    r.check(given, w.count(), True)
    if w.rank() == 2 and d > 1:
        return LineSide(values, n, r.turned(given, n, d), n)
    return LineSide(values, n, given, 0)


def _wasserstein_1d(q: _Request) raises -> Int:
    var r = OtRun(4096, 4096)
    var columns = 0
    var x = _side(r, q, _A_X, _A_A, String("u"), columns)
    var y = _side(r, q, _A_Y, _A_B, String("v"), columns)
    var p = q.real(_F_P)
    if not (p >= 1.0) or isinf(p):
        raise q.refused("p is a finite number of 1 or more: with less, the sorted plan is not the best")
    _looked(r, q)
    var made = line_transport(r, x, y, columns, p)
    var value = line_costs(r, made, columns)
    var out = _Answers(r.lent)
    var shape = List[Int]()
    if q.array(_A_X).rank() == 2:
        shape.append(columns)
    out.put(r, String("cost"), shape, value)
    return out.mint(r)


# ---------------------------------------------------------------- 4 .. 7: Sinkhorn


def _regularized(q: _Request) raises -> Float64:
    var reg = q.real(_F_REG)
    if not (reg > 0.0) or isinf(reg):
        raise q.refused("reg is a finite number above 0, got " + String(reg))
    return reg


def _asked(q: _Request, m: Int, n: Int, a: Int, b: Int, cost: Int) raises -> ScalingAsk:
    var ask = ScalingAsk(m, n, a, b, cost, _regularized(q), q.whole(_Q_METHOD), q.whole(_Q_MOST), q.real(_F_STOP))
    if ask.method == SM_STABILIZED or ask.method == SM_EPSILON:
        if not (q.real(_F_TAU) > 1.0):
            raise q.refused("tau is above 1")
        ask.tau = q.real(_F_TAU)
    if ask.method == SM_EPSILON:
        ask.epsilon0 = max(q.real(_F_EPSILON0), ask.reg)
        ask.inner = q.whole(_Q_COUNT)
        if ask.inner < 1:
            raise q.refused("numInnerItermax is at least 1")
    return ask^


def _told(mut answers: _Answers, q: _Request, made: Scaled):
    """The notices of a run that met a number that is none, or did not end."""
    if made.none():
        answers.warn(q, String("numerical errors: a scaling is not a finite number, and the iteration stopped at the one before it. ")
                     + "Try a larger reg, or method='sinkhorn_log' where it is offered")
    elif made.unfinished():
        answers.warn(q, String("Sinkhorn did not converge. You might want to increase the number of iterations `numItermax` or the ")
                     + "regularization parameter `reg`.")


def _scaling_log(mut r: OtRun, mut answers: _Answers, made: Scaled, reg: Float64) raises:
    """err, niter, u, v, alpha and beta: a problem a column where there are several."""
    var h = made.problems
    var each = List[Int]()
    if h > 1:
        each.append(h)
    var places = r.read_ints(made.s + SQ_NITER, 2)  # (SQ_ERR stands behind SQ_NITER)
    answers.put(r, String("err"), each, places[SQ_ERR - SQ_NITER])
    answers.put_whole(r, String("niter"), each, places[0])
    var logs: List[Int] = [made.log_u, made.log_v]
    var names: List[String] = [String("u"), String("v"), String("alpha"), String("beta")]
    var by = r.number(reg)
    for form in range(2):  # small-loop(the scalings, then the potentials)
        for side in range(2):  # small-loop(the two sides)
            var count = made.m if side == 0 else made.n
            var at = logs[side]
            if form == 0:
                at = r.mapped[OM_EXP](at, h * count)
            else:
                at = r.joined[OW_MUL + OW_ONE](at, by, h * count)
            var shape: List[Int] = [count]
            if h > 1:
                at = r.turned(at, h, count)
                shape.append(h)
            answers.put(r, names[2 * form + side], shape, at)


def _starts(mut r: OtRun, q: _Request, mut ask: ScalingAsk) raises:
    """warmstart: the logarithms of the scalings to begin from."""
    var f = q.array(_A_START_F)
    var g = q.array(_A_START_G)
    if not f.given() and not g.given():
        return
    if not f.given() or not g.given() or f.count() != ask.m or g.count() != ask.n:
        raise q.refused("warmstart is a pair, the logarithms of the scalings of a's " + String(ask.m) + " places and of b's "
                        + String(ask.n))
    ask.start_f = r.array(f)
    ask.start_g = r.array(g)
    r.check(ask.start_f, ask.m)
    r.check(ask.start_g, ask.n)


def _with_entropy(mut r: OtRun, value: Int, plan: Int, a: Int, b: Int, m: Int, n: Int, reg: Float64) raises -> Int:
    """The linear cost at word `value`, and reg times the plan's divergence from a b'."""
    var apart = r.m.take_words(m * n)
    r.step[OK_OUTER](m * n, m * n, a, b, apart, n)
    var each = r.joined[OW_KL](plan, apart, m * n)
    var sum = r.folded(each, m * n)
    var by = r.number(reg)
    var part = r.joined[OW_MUL](sum, by, 1)
    return r.joined[OW_ADD](value, part, 1)


def _even_columns(mut r: OtRun, a: Int, b: Int, m: Int, n: Int, problems: Int) raises -> Int:
    """b with every problem's weights brought to the sum of a, where the two agree to 1e-5 of it: the word they stand at. Weights that
    sum to 1 in float32 are off by a few units in the eighth digit, and against a stopThr of 1e-9 no iteration on them would end.
    Sums further apart stay as they are: the run cannot meet both, and says that it did not converge. Waits."""
    var total_a = r.folded(a, m)
    var totals_b = r.folded(b, n, problems)
    var sum_a = r.read(total_a, 1)[0]
    var sums = r.read(totals_b, problems)
    var by = List[Float64](capacity=problems)
    var off = False
    for k in range(problems):  # small-loop(the problems' totals)
        var near = sums[k] > 0.0 and sums[k] != sum_a and abs(sums[k] - sum_a) <= 1e-5 * sum_a
        by.append(sum_a / sums[k] if near else 1.0)
        off = off or near
    if not off:
        return b
    var factors = r.numbers(by)
    var ones = r.filled(n, 1.0)
    var wide = r.m.take_words(problems * n)
    r.step[OK_OUTER](problems * n, problems * n, factors, ones, wide, n)
    return r.joined[OW_MUL](b, wide, problems * n)


def _balanced(mut r: OtRun, q: _Request, ask: ScalingAsk) raises -> Int:
    """sinkhorn and sinkhorn2, and their forms from points: the RESULT."""
    var made = scaled(r, ask)
    var out = _Answers(r.lent)
    var h = ask.problems
    if q.whole(_Q_FORM) == 0 and h == 1:
        var plan = plan_of(r, made)
        out.put(r, String("P"), [ask.m, ask.n], plan)
    else:
        var value = costs_of(r, made)
        if q.whole(_Q_CHOICE) != 0:  # returnCost='total'
            if h > 1:
                raise q.refused("returnCost='total' takes one problem a call: b of one list")
            var plan = plan_of(r, made)
            value = _with_entropy(r, value, plan, ask.a, ask.b, ask.m, ask.n, ask.reg)
        var shape = List[Int]()
        if h > 1:
            shape.append(h)
        out.put(r, String("P") if q.whole(_Q_FORM) == 0 else String("W"), shape, value)
    if q.whole(_Q_LOG) != 0:
        _scaling_log(r, out, made, ask.reg)
    _told(out, q, made)
    return out.mint(r)


def _sinkhorn(q: _Request) raises -> Int:
    var given = q.array(_A_M)
    var r = OtRun(given.count(), 4 * given.count())
    var m = 0
    var n = 0
    var cost = _matrix(r, q, _A_M, String("M"), m, n)
    var a = _weights(r, q, _A_A, String("a"), m)
    var problems = 1
    var b = _second_weights(r, q, n, problems)
    var ask = _asked(q, m, n, a, b, cost)
    ask.problems = problems
    _starts(r, q, ask)
    _looked(r, q)
    ask.b = _even_columns(r, a, b, m, n, problems)
    return _balanced(r, q, ask)


def _empirical(q: _Request) raises -> Int:
    var x = _points(q, _A_X, String("X_s"))
    var y = _points(q, _A_Y, String("X_t"))
    var m = x.dims[0]
    var n = y.dims[0]
    var r = OtRun(m * n, 4 * m * n)
    var cost = _costs(r, q, x, y)
    var a = _weights(r, q, _A_A, String("a"), m)
    var b = _weights(r, q, _A_B, String("b"), n)
    var ask = _asked(q, m, n, a, b, cost)
    _starts(r, q, ask)
    _looked(r, q)
    ask.b = _even_columns(r, a, b, m, n, 1)
    return _balanced(r, q, ask)


def _divergence(q: _Request) raises -> Int:
    """The cost between the two clouds less the mean of each with itself, not below 0."""
    var x = _points(q, _A_X, String("X_s"))
    var y = _points(q, _A_Y, String("X_t"))
    var m = x.dims[0]
    var n = y.dims[0]
    var r = OtRun(m * n, 4 * m * n)
    var a = _weights(r, q, _A_A, String("a"), m)
    var b = _weights(r, q, _A_B, String("b"), n)
    _looked(r, q)
    b = _even_columns(r, a, b, m, n, 1)
    var values = List[Int]()
    var said = List[Scaled]()
    for pair in range(3):  # driver-loop: over the three problems
        var from_points = x.copy() if pair < 2 else y.copy()
        var to_points = y.copy() if pair != 1 else x.copy()
        var cost = _costs(r, q, from_points, to_points)
        var rows = m if pair < 2 else n
        var columns = n if pair != 1 else m
        var first = a if pair < 2 else b
        var second = b if pair != 1 else a
        var ask = _asked(q, rows, columns, first, second, cost)
        if pair == 0:
            _looked(r, q)
        var made = scaled(r, ask)
        var value = costs_of(r, made)
        if q.whole(_Q_CHOICE) != 0:  # returnCost='total'
            var plan = plan_of(r, made)
            value = _with_entropy(r, value, plan, first, second, rows, columns, ask.reg)
        values.append(value)
        said.append(made^)
    r.checked(String(q.who), String("the arrays"))
    var selves = r.joined[OW_ADD](values[1], values[2], 1)
    var words = r.numbers([0.5, 0.0])
    var half = r.joined[OW_MUL](selves, words, 1)
    var apart = r.joined[OW_SUB](values[0], half, 1)
    var out = _Answers(r.lent)
    var none = List[Int]()
    var kept = r.joined[OW_GREATEST](apart, words + 1, 1)  # (rounding leaves a little below 0 for two equal clouds)
    out.put(r, String("divergence"), none, kept)
    if q.whole(_Q_LOG) != 0:
        out.put(r, String("sinkhorn_loss_ab"), none, values[0])
        out.put(r, String("sinkhorn_loss_a"), none, values[1])
        out.put(r, String("sinkhorn_loss_b"), none, values[2])
    for k in range(3):  # small-loop(the three problems)
        if said[k].kind[0] != 2:
            _told(out, q, said[k])
            break
    return out.mint(r)


def _relaxations(q: _Request) raises -> List[Float64]:
    """reg_m: one number for both marginals, or one each."""
    var x = q.array(_A_REG_M)
    if not x.given() or x.count() < 1 or x.count() > 2:
        raise q.refused("reg_m is one number, or a pair, one for each marginal")
    var words = fn_lent[DType.float64](x.address, x.count())
    var both: List[Float64] = [words[0], words[x.count() - 1]]
    if not (both[0] > 0.0) or not (both[1] > 0.0):
        raise q.refused("reg_m is above 0 (infinity holds the marginal)")
    return both^


def _unbalanced(q: _Request) raises -> Int:
    var given = q.array(_A_M)
    var r = OtRun(given.count(), 4 * given.count())
    var m = 0
    var n = 0
    var cost = _matrix(r, q, _A_M, String("M"), m, n)
    var a = _weights(r, q, _A_A, String("a"), m)
    var problems = 1
    var b = _second_weights(r, q, n, problems)
    var ask = _asked(q, m, n, a, b, cost)
    ask.problems = problems
    ask.relaxed = True
    ask.reg_m = _relaxations(q)
    var kl = q.whole(_Q_KIND) == 0  # reg_type
    var c = q.array(_A_OTHER)
    if kl:
        ask.reference = 1
        if c.given():
            if c.rank() != 2 or c.dims[0] != m or c.dims[1] != n:
                raise q.refused("c is a reference plan of M's shape")
            ask.reference = 2
            ask.reference_at = r.array(c)
            r.check(ask.reference_at, m * n, True)
    elif c.given():
        raise q.refused("c is the reference of reg_type='kl'")
    _starts(r, q, ask)
    _looked(r, q)
    var made = scaled(r, ask)
    var out = _Answers(r.lent)
    if q.whole(_Q_FORM) == 0 and problems == 1:
        var plan = plan_of(r, made)
        out.put(r, String("P"), [m, n], plan)
    else:
        var value = costs_of(r, made)
        if q.whole(_Q_CHOICE) != 0:  # returnCost='total'
            if problems > 1:
                raise q.refused("returnCost='total' takes one problem a call: b of one list")
            var plan = plan_of(r, made)
            value = _unbalanced_total(r, ask, kl, value, plan)
        var shape = List[Int]()
        if problems > 1:
            shape.append(problems)
        out.put(r, String("P") if q.whole(_Q_FORM) == 0 else String("W"), shape, value)
    if q.whole(_Q_LOG) != 0:
        _scaling_log(r, out, made, ask.reg)
    _told(out, q, made)
    return out.mint(r)


def _unbalanced_total(mut r: OtRun, ask: ScalingAsk, kl: Bool, linear: Int, plan: Int) raises -> Int:
    """<P, M> + reg Omega(P) + reg_m1 KL(P 1, a) + reg_m2 KL(P' 1, b): Omega the divergence from the reference, or the sum of
    P log P - P."""
    var cells = ask.m * ask.n
    var each: Int
    if not kl:
        each = r.mapped[OM_XLOGX](plan, cells)
    else:
        var reference = ask.reference_at
        if ask.reference == 1:
            reference = r.m.take_words(cells)
            r.step[OK_OUTER](cells, cells, ask.a, ask.b, reference, ask.n)
        each = r.joined[OW_KL](plan, reference, cells)
    var sum = r.folded(each, cells)
    var by = r.number(ask.reg)
    var part = r.joined[OW_MUL](sum, by, 1)
    var total = r.joined[OW_ADD](linear, part, 1)
    var turned = r.turned(plan, ask.m, ask.n)
    for side in range(2):  # small-loop(the two marginals)
        if isinf(ask.reg_m[side]):
            continue
        var lines = ask.m if side == 0 else ask.n
        var sums = r.folded(plan if side == 0 else turned, ask.n if side == 0 else ask.m, lines)
        var gaps = r.joined[OW_KL](sums, ask.a if side == 0 else ask.b, lines)
        var gap = r.folded(gaps, lines)
        var times = r.number(ask.reg_m[side])
        var share = r.joined[OW_MUL](gap, times, 1)
        total = r.joined[OW_ADD](total, share, 1)
    return total


# ---------------------------------------------------------------- 8, 9: partial transport


def _partial_mass(q: _Request, sum_a: Float64, sum_b: Float64) raises -> Float64:
    """m, or the smaller of the two sums."""
    var least = min(sum_a, sum_b)
    if q.whole(_Q_M_GIVEN) == 0:
        return least
    var mass = q.real(_F_MASS)
    if not (mass >= 0.0):
        raise Error("ValueError: Problem infeasible. Parameter m should be greater than 0.")
    if mass > least * (1.0 + 1e-6):
        raise Error("ValueError: Problem infeasible. Parameter m should lower or equal than min(|a|_1, |b|_1).")
    return min(mass, least)


def _partial(q: _Request, entropic: Bool) raises -> Int:
    var given = q.array(_A_M)
    var r = OtRun(given.count(), 6 * given.count())
    var m = 0
    var n = 0
    var cost = _matrix(r, q, _A_M, String("M"), m, n)
    var a = _weights(r, q, _A_A, String("a"), m)
    var b = _weights(r, q, _A_B, String("b"), n)
    _looked(r, q)
    var total_a = r.folded(a, m)
    var total_b = r.folded(b, n)
    var sum_a = r.read(total_a, 1)[0]
    var sum_b = r.read(total_b, 1)[0]
    var mass = _partial_mass(q, sum_a, sum_b)
    var out = _Answers(r.lent)
    var log = q.whole(_Q_LOG) != 0
    var none = List[Int]()
    if entropic:
        if not (mass > 0.0):
            raise q.refused("m is above 0")
        var ask = ScalingAsk(m, n, a, b, cost, _regularized(q), SM_LOG, q.whole(_Q_MOST), q.real(_F_STOP))
        ask.mass = mass
        var made = scaled(r, ask)
        var factor = factor_of(r, made)
        var plan = partial_plan(r, made, factor)
        out.put(r, String("P"), [m, n], plan)
        if log:
            var value = r.inner(plan, cost, m * n)
            out.put(r, String("partial_w_dist"), none, value)
            var places = r.read_ints(made.s + SQ_NITER, 2)
            out.put(r, String("err"), none, places[SQ_ERR - SQ_NITER])
            out.put_whole(r, String("niter"), none, places[0])
        if made.none():
            _told(out, q, made)
        return out.mint(r)
    var idle = q.whole(_Q_COUNT)
    var made = partial_transport(r, a, b, cost, m, n, sum_a, sum_b, mass, idle, q.whole(_Q_MOST))
    var value = r.inner(made.plan, cost, m * n)
    if q.whole(_Q_FORM) == 0:
        out.put(r, String("G"), [m, n], made.plan)
        if log:
            out.put(r, String("cost"), none, value)
    else:
        out.put(r, String("cost"), none, value)
        if log:
            out.put(r, String("G"), [m, n], made.plan)
    if log:
        # what one more unit of a_i, of b_j or of m costs: with a_i the idle sinks' share grows, with b_j the idle sources'
        var both = r.joined[OW_ADD](made.idle_u, made.idle_v, 1)
        var minus = r.number(-1.0)
        var u = r.joined[OW_ADD + OW_ONE](made.u, made.idle_v, m)
        var v = r.joined[OW_ADD + OW_ONE](made.v, made.idle_u, n)
        var by_m = r.joined[OW_MUL](both, minus, 1)
        out.put(r, String("u"), [m], u)
        out.put(r, String("v"), [n], v)
        out.put(r, String("m_dual"), none, by_m)
    _ended(out, q, made.state)
    return out.mint(r)


# ---------------------------------------------------------------- 10, 11: barycenters


def _host_numbers(mut answers: _Answers, name: String, values: List[Float64]) raises:
    """A few numbers the host goes on by, as a float64 field."""
    var which = answers.fields.named(name.copy(), FN_F64)
    var address = answers.fields.alloc(which, [len(values)])
    var to = fn_lent[DType.float64](address, len(values))
    for k in range(len(values)):  # small-loop(a number an iteration that was looked at)
        to[k] = values[k]


def _barycenter(q: _Request) raises -> Int:
    var given = q.array(_A_X)
    if not given.given() or given.rank() != 2 or given.count() < 1:
        raise q.refused("A holds a histogram a column, (dim, n_hists)")
    var dim = given.dims[0]
    var h = given.dims[1]
    var r = OtRun(dim * dim, 4 * dim * (dim + h))
    var m = 0
    var n = 0
    var cost = _matrix(r, q, _A_M, String("M"), m, n)
    if m != dim or n != dim:
        raise q.refused("M is the cost between the " + String(dim) + " places of the histograms")
    var data = r.array(given)
    r.check(data, dim * h, True)
    var turned = r.turned(data, dim, h)
    var weights = _weights(r, q, _A_W, String("weights"), h)
    _looked(r, q)
    var method = q.whole(_Q_METHOD)
    if method == SM_STABILIZED and not (q.real(_F_TAU) > 1.0):
        raise q.refused("tau is above 1")
    var made = projected_average(r, turned, cost, weights, dim, h, _regularized(q), q.whole(_Q_MOST), q.real(_F_STOP), method,
                                 q.real(_F_TAU))
    var out = _Answers(r.lent)
    out.put(r, String("a"), [dim], made.at)
    if q.whole(_Q_LOG) != 0:
        _host_numbers(out, String("err"), made.errors)
        var which = out.fields.named(String("niter"), FN_I64)
        out.fields.alloc_ints(which, List[Int](), [made.niter])
    if made.none:
        out.warn(q, String("numerical errors: a number is not finite. Try a larger reg, or method='sinkhorn_log' where it is offered"))
    elif not made.settled:
        out.warn(q, String("Sinkhorn did not converge. You might want to increase the number of iterations `numItermax` or the ")
                 + "regularization parameter `reg`.")
    return out.mint(r)


def _free_support(q: _Request) raises -> Int:
    var points = fn_array_list(q.a[unsafe_offset=_A_POINTS])
    var masses = fn_array_list(q.a[unsafe_offset=_A_WEIGHTS])
    if len(points) < 1 or len(points) != len(masses):
        raise q.refused("measures_locations and measures_weights hold one array a measure, got " + String(len(points)) + " and "
                        + String(len(masses)))
    var r = OtRun(4096, 4096)
    var k = 0
    var d = 0
    var start = _matrix(r, q, _A_PLAN, String("X_init"), k, d)
    var clouds = List[Cloud]()
    for c in range(len(points)):  # driver-loop: over the measures
        if points[c].rank() != 2 or points[c].dims[1] != d or points[c].dims[0] < 1:
            raise q.refused("each measure's locations are (n, " + String(d) + "), as X_init's points")
        var count = points[c].dims[0]
        if masses[c].rank() != 1 or masses[c].count() != count:
            raise q.refused("each measure's weights are one a location")
        var at = r.array(points[c])
        r.check(at, count * d)
        var w = r.array(masses[c])
        r.check(w, count, True)
        clouds.append(Cloud(at, w, count))
    var b = _weights(r, q, _A_B, String("b"), k)
    var shares = _weights(r, q, _A_W, String("weights"), len(points))
    _looked(r, q)
    var made = free_support_average(r, clouds, start, b, shares, k, d, q.whole(_Q_MOST), q.real(_F_STOP), 100000)
    var out = _Answers(r.lent)
    out.put(r, String("X"), [k, d], made.at)
    if q.whole(_Q_LOG) != 0:
        _host_numbers(out, String("displacement_square_norms"), made.errors)
    return out.mint(r)


# ---------------------------------------------------------------- 12, 13: Gromov-Wasserstein


def _gromov(q: _Request, entropic: Bool) raises -> Int:
    var m = 0
    var n = 0
    var across = 0
    var first = q.array(_A_C1)
    var r = OtRun(first.count(), 8 * first.count())
    var c1 = _matrix(r, q, _A_C1, String("C1"), m, across)
    if across != m:
        raise q.refused("C1 is a square matrix")
    var c2 = _matrix(r, q, _A_C2, String("C2"), n, across)
    if across != n:
        raise q.refused("C2 is a square matrix")
    var p = _weights(r, q, _A_A, String("p"), m)
    var given_q = _weights(r, q, _A_B, String("q"), n)
    var start = -1
    var g0 = q.array(_A_PLAN)
    if g0.given():
        if g0.rank() != 2 or g0.dims[0] != m or g0.dims[1] != n:
            raise q.refused("G0 is a plan of " + String(m) + " rows and " + String(n) + " columns")
        start = r.array(g0)
        r.check(start, m * n, True)
    _looked(r, q)
    var weights = levelled(r, p, given_q, m, n, String(q.who), True)
    var space = gromov_space(r, c1, c2, p, weights, m, n, q.whole(_Q_KIND), q.whole(_Q_CHOICE))
    var out = _Answers(r.lent)
    var log = q.whole(_Q_LOG) != 0
    var none = List[Int]()
    var made: GromovPlan
    if entropic:
        made = gromov_entropic(r, space, start, _regularized(q), q.whole(_Q_MOST), q.real(_F_STOP), q.whole(_Q_SOLVER) == 1, 1000, 1e-9)
    else:
        made = gromov_exact(r, space, start, q.whole(_Q_MOST), q.real(_F_REL), q.real(_F_ABS), 100000, log,
                            q.whole(_Q_ARMIJO) != 0)
    var value = r.number(made.value)
    if q.whole(_Q_FORM) == 0:
        out.put(r, String("T"), [m, n], made.plan)
        if log:
            out.put(r, String("gw_dist"), none, value)
    else:
        out.put(r, String("gw_dist"), none, value)
        if log:
            out.put(r, String("T"), [m, n], made.plan)
    if log:
        if not entropic:
            out.put(r, String("u"), [m], made.u)
            out.put(r, String("v"), [n], made.v)
        var count = r.filled_ints(1, made.niter)
        out.put_whole(r, String("niter"), none, count)
    if not made.settled:
        out.warn(q, String("the plan still moved at the last iteration: increase max_iter"))
    return out.mint(r)


# ---------------------------------------------------------------- 14: sliced distances


def _sliced(q: _Request) raises -> Int:
    var x = _points(q, _A_X, String("X_s"))
    var y = _points(q, _A_Y, String("X_t"))
    var n = x.dims[0]
    var m = y.dims[0]
    var d = x.dims[1]
    if y.dims[1] != d:
        raise q.refused("X_s and X_t must have the same number of dimensions, got " + String(d) + " and " + String(y.dims[1]))
    var p = q.real(_F_P)
    if not (p >= 1.0) or isinf(p):
        raise q.refused("p is a finite number of 1 or more")
    var r = OtRun(4096, 4096)
    var x_at = r.array(x)
    var y_at = r.array(y)
    r.check(x_at, n * d)
    r.check(y_at, m * d)
    var lines = q.whole(_Q_COUNT)
    var given = q.array(_A_OTHER)
    var projections: Int
    if given.given():
        if given.rank() != 2 or given.dims[0] != d or given.dims[1] < 1:
            raise q.refused("projections holds a direction a column, (" + String(d) + ", n_projections)")
        lines = given.dims[1]
        projections = r.array(given)
        r.check(projections, d * lines)
    else:
        if lines < 1:
            raise q.refused("n_projections is at least 1")
        # directions of normal draws, a column each, over their length
        var raw = r.m.take_words(d * lines)
        r.step[OK_NORMAL](d * lines, 200 * d * lines, raw, q.whole(_Q_SEED))
        var columns = r.turned(raw, d, lines)
        var squares = r.mapped[OM_SQUARE](columns, d * lines)
        var lengths = r.folded(squares, d, lines)
        projections = r.m.take_words(d * lines)
        r.step[OK_UNIT](d * lines, 20 * d * lines, raw, lengths, 0, lines, projections)
    var weighted_a = q.array(_A_A).given() and q.array(_A_A).count() > 0
    var weighted_b = q.array(_A_B).given() and q.array(_A_B).count() > 0
    var a = _weights(r, q, _A_A, String("a"), n) if weighted_a else -1
    var b = _weights(r, q, _A_B, String("b"), m) if weighted_b else -1
    _looked(r, q)
    var directions = r.turned(projections, d, lines)
    var x_on = r.product(directions, x_at, lines, n, d)
    var y_on = r.product(directions, y_at, lines, m, d)
    var made = line_transport(r, LineSide(x_on, n, a, 0), LineSide(y_on, m, b, 0), lines, p)
    var costs = line_costs(r, made, lines)
    var value: Int
    if q.whole(_Q_CHOICE) != 0:
        value = r.folded[True](costs, lines)
    else:
        var sum = r.folded(costs, lines)
        var count = r.number(Float64(lines))
        value = r.joined[OW_DIV](sum, count, 1)
    if p != 1.0:
        var root = r.number(1.0 / p)
        value = r.joined[OW_POWER](value, root, 1)
    var out = _Answers(r.lent)
    out.put(r, String("distance"), List[Int](), value)
    if q.whole(_Q_LOG) != 0:
        out.put(r, String("projections"), [d, lines], projections)
        out.put(r, String("projected_emds"), [lines], costs)
    return out.mint(r)


# ---------------------------------------------------------------- 15: the adjoint of a plan


def _plan_vjp(q: _Request) raises -> Int:
    var given = q.array(_A_PLAN)
    var r = OtRun(given.count(), 6 * given.count())
    var m = 0
    var n = 0
    var plan = _matrix(r, q, _A_PLAN, String("G"), m, n)
    var rows = 0
    var columns = 0
    var grad = _matrix(r, q, _A_OTHER, String("grad"), rows, columns)
    if rows != m or columns != n:
        raise q.refused("grad has the plan's shape")
    var reg = q.real(_F_REG)
    if not (reg >= 0.0) or isinf(reg):
        raise q.refused("reg is a finite number, 0 for an exact plan")
    var relaxed = q.array(_A_REG_M).given()
    var reg_m: List[Float64] = [0.0, 0.0]
    if relaxed:
        if reg == 0.0:
            raise q.refused("reg_m belongs to a regularized plan: reg is above 0")
        reg_m = _relaxations(q)
    _looked(r, q)
    var made = plan_pulled(r, plan, grad, m, n, reg, reg_m, relaxed, q.whole(_Q_CENTER) != 0)
    var to_a = made.a
    var to_b = made.b
    if relaxed:
        # a_i gets x_i r_i / a_i, r the plan's sums
        var a = _weights(r, q, _A_A, String("a"), m)
        var b = _weights(r, q, _A_B, String("b"), n)
        var ratio_a = r.joined[OW_DIV](made.rows, a, m)
        var ratio_b = r.joined[OW_DIV](made.columns, b, n)
        to_a = r.joined[OW_MUL](made.a, ratio_a, m)
        to_b = r.joined[OW_MUL](made.b, ratio_b, n)
    var out = _Answers(r.lent)
    out.put(r, String("M"), [m, n], made.cost)
    out.put(r, String("a"), [m], to_a)
    out.put(r, String("b"), [n], to_b)
    return out.mint(r)


# ---------------------------------------------------------------- 16 .. 19: domain adaptation


def _transport_names() -> List[String]:
    return [String("cost_"), String("coupling_"), String("mu_s"), String("mu_t"), String("xs_"), String("xt_"), String("alpha_"),
            String("beta_"), String("transp_Xs_")]


def _transport_new() raises -> Int:
    """What a transport object holds before its fit: nothing."""
    var names = _transport_names()
    var count = len(names)
    var fields = FnResult(names^, List[Int](length=count, fill=FN_F32))
    for k in range(count):  # small-loop(the object's arrays)
        _ = fields.alloc(k, [0])
    return fields.mint()


def _normalized(mut r: OtRun, q: _Request, cost: Int, cells: Int) raises -> Int:
    """The cost matrix by its norm: 0 as it is, 1 over its median, 2 over its greatest, 3 log(1 + C), 4 that twice."""
    var norm = q.whole(_Q_SOLVER)
    if norm == 0:
        return cost
    if norm >= 3:
        var once = r.mapped[OM_LOG1P](cost, cells)
        return once if norm == 3 else r.mapped[OM_LOG1P](once, cells)
    var by: Int
    if norm == 2:
        by = r.folded[True](cost, cells)
    else:
        # (the middle one, or the mean of the two)
        var order = r.m.order(cost, cells)
        # (the two stand side by side in the order: one wait reads them)
        var middle = r.read_ints(order + (cells - 1) // 2, 2 - cells % 2)
        var sum = r.joined[OW_ADD](cost + middle[0], cost + middle[1 - cells % 2], 1)
        var half = r.number(0.5)
        by = r.joined[OW_MUL](sum, half, 1)
    return r.joined[OW_DIV + OW_ONE](cost, by, cells)


def _transport_fit(q: _Request, entropic: Bool) raises -> Int:
    var x = _points(q, _A_X, String("Xs"))
    var y = _points(q, _A_Y, String("Xt"))
    var m = x.dims[0]
    var n = y.dims[0]
    var cells = m * n
    var r = OtRun(cells, 6 * cells)
    var plain = _costs(r, q, x, y)
    _looked(r, q)
    var cost = _normalized(r, q, plain, cells)
    var ys = q.array(_A_START_F)
    var yt = q.array(_A_START_G)
    var limit = q.real(_F_MASS)
    if ys.given() and yt.given() and not isinf(limit):
        if ys.count() != m or yt.count() != n:
            raise q.refused("ys and yt hold one label a sample")
        var first = r.labels(ys)
        var second = r.labels(yt)
        var most = r.folded[True](cost, cells)
        var by = r.number(limit)
        var word = r.joined[OW_MUL](most, by, 1)
        r.step[OK_LABELS](cells, 2 * cells, cost, first, second, n, word)
    var a = r.filled(m, 1.0 / Float64(m))
    var b = r.filled(n, 1.0 / Float64(n))
    var out = _Answers(r.lent)
    var plan: Int
    var alpha: Int
    var beta: Int
    if entropic:
        var ask = _asked(q, m, n, a, b, cost)
        if q.whole(_Q_CHOICE) == 1 and q.whole(_Q_SOLVER) != 0:
            raise q.refused("out_of_sample_map='continuous' asks the cost of new points, which norm made of the fitted ones: use "
                            + "norm=None or out_of_sample_map='ferradans'")
        var made = scaled(r, ask)
        plan = plan_of(r, made)
        var reg = r.number(ask.reg)
        alpha = r.joined[OW_MUL + OW_ONE](made.log_u, reg, m)
        beta = r.joined[OW_MUL + OW_ONE](made.log_v, reg, n)
        _told(out, q, made)
    else:
        var moved = transport_plan(r, a, b, cost, m, n, q.whole(_Q_MOST))
        plan = moved.plan
        alpha = moved.u
        beta = moved.v
        _centre(r, alpha, beta, a, b, m, n)
        _ended(out, q, moved.state)
    var x_at = r.array(x)
    var y_at = r.array(y)
    var names = _transport_names()
    out.put(r, names[0], [m, n], cost)
    out.put(r, names[1], [m, n], plan)
    out.put(r, names[2], [m], a)
    out.put(r, names[3], [n], b)
    out.put(r, names[4], [m, x.dims[1]], x_at)
    out.put(r, names[5], [n, y.dims[1]], y_at)
    out.put(r, names[6], [m], alpha)
    out.put(r, names[7], [n], beta)
    if q.whole(_Q_FORM) == 0:
        out.put(r, names[8], [0], 0)
    else:  # fit_transform: the fitted samples themselves, by the plan
        var moved_at = _shared(r, plan, y_at, m, n, y.dims[1])
        out.put(r, names[8], [m, y.dims[1]], moved_at)
    return out.mint(r)


def _shared(mut r: OtRun, plan: Int, image: Int, rows: Int, across: Int, d: Int) raises -> Int:
    """Each row's mean of the image points by the plan's masses: rows x d."""
    var sums = r.folded(plan, across, rows)
    var ones = r.filled(max(rows, d), 1.0)
    var over = r.joined[OW_DIV](ones, sums, rows)
    var factor = r.m.take_words(rows * d)
    r.step[OK_OUTER](rows * d, rows * d, over, ones, factor, d)
    var turned = r.turned(image, across, d)
    var sent = r.product(plan, turned, rows, d, across)
    return r.joined[OW_MUL](sent, factor, rows * d)


def _transport_map(q: _Request) raises -> Int:
    """transform, and with the form 1 inverse_transform: the points asked for, by the plan (the fitted points themselves) or by the map
    beyond them. Arrays: the points at 3, xs_ at 9, xt_ at 4, coupling_ at 8, the image side's potential at 1."""
    var back = q.whole(_Q_FORM) != 0
    var asked = _points(q, _A_X, String("Xt") if back else String("Xs"))
    var held = q.array(_A_PLAN)
    if not held.given() or held.rank() != 2:
        raise Error("ValueError: mojolearn." + String(q.who) + ": this transport is not fitted yet: call fit(Xs=.., Xt=..) first")
    var m = held.dims[0]
    var n = held.dims[1]
    var known_given = _points(q, _A_Y if back else _A_OTHER, String("the fitted points"))
    var image_given = _points(q, _A_OTHER if back else _A_Y, String("the fitted points"))
    var d = known_given.dims[1]
    if asked.dims[1] != d:
        raise q.refused("the points have " + String(d) + " coordinates, got " + String(asked.dims[1]))
    var rows = asked.dims[0]
    var r = OtRun(4096, 4 * held.count())
    var x = r.array(asked)
    r.check(x, rows * d)
    var known = r.array(known_given)
    var image = r.array(image_given)
    var plan = r.array(held)
    if back:
        plan = r.turned(plan, m, n)
        var turn = m
        m = n
        n = turn
    _looked(r, q)
    var same = rows == m
    if same:
        var gaps = r.joined[OW_SUB](x, known, m * d)
        var gap = r.greatest(gaps, m * d)
        same = r.read(gap, 1)[0] == 0.0
    var made: Int
    if same:
        made = _shared(r, plan, image, m, n, d)
    elif q.whole(_Q_CHOICE) == 1:  # 'continuous': the entropic map
        var potential = q.array(_A_B)
        if potential.count() != n:
            raise q.refused("out_of_sample_map='continuous' needs the potentials of a regularized fit")
        var g = r.array(potential)
        var cost = _costs(r, q, asked, image_given)
        var reg = _regularized(q)
        var word = r.number(reg)
        var log_v = r.joined[OW_DIV + OW_ONE](g, word, n)
        var shares = softened_plan(r, cost, rows, n, reg, log_v)
        made = _shared(r, shares, image, rows, n, d)
    else:  # 'ferradans': the move of the nearest fitted point
        var moved = _shared(r, plan, image, m, n, d)
        var apart = _costs(r, q, asked, known_given)
        var nearest = r.m.take_ints(rows)
        r.step[OK_LEAST](rows, rows * m, apart, 0, nearest, m)
        made = r.m.take_words(rows * d)
        r.step[OK_MOVE](rows * d, 4 * rows * d, x, moved, nearest, known, made, d)
    var out = _Answers(r.lent)
    out.put(r, String("transp_Xt") if back else String("transp_Xs"), [rows, d], made)
    return out.mint(r)


# ---------------------------------------------------------------- the entry


def _who(operation: Int, form: Int, choice: Int) -> StaticString:
    """The public function's name, for a refusal's words."""
    if operation == 0:
        return "ot.dist"
    if operation == 1:
        return "ot.emd" if form == 0 else "ot.emd2"
    if operation == 2:
        return "ot.emd_1d" if form == 0 else "ot.emd2_1d"
    if operation == 3:
        return "ot.wasserstein_1d"
    if operation == 4:
        return "ot.sinkhorn" if form == 0 else "ot.sinkhorn2"
    if operation == 5:
        return "ot.bregman.empirical_sinkhorn" if form == 0 else "ot.bregman.empirical_sinkhorn2"
    if operation == 6:
        return "ot.bregman.empirical_sinkhorn_divergence"
    if operation == 7:
        return "ot.sinkhorn_unbalanced" if form == 0 else "ot.sinkhorn_unbalanced2"
    if operation == 8:
        return "ot.partial.partial_wasserstein" if form == 0 else "ot.partial.partial_wasserstein2"
    if operation == 9:
        return "ot.partial.entropic_partial_wasserstein"
    if operation == 10:
        return "ot.barycenter" if form == 0 else "ot.bregman.barycenter_sinkhorn"
    if operation == 11:
        return "ot.lp.free_support_barycenter"
    if operation == 12:
        return "ot.gromov.gromov_wasserstein" if form == 0 else "ot.gromov.gromov_wasserstein2"
    if operation == 13:
        return "ot.gromov.entropic_gromov_wasserstein" if form == 0 else "ot.gromov.entropic_gromov_wasserstein2"
    if operation == 14:
        return "ot.sliced_wasserstein_distance" if choice == 0 else "ot.max_sliced_wasserstein_distance"
    if operation == 15:
        return "ot.plan_vjp"
    if operation == 17:
        return "ot.da.SinkhornTransport"
    if operation == 18:
        return "ot.da.EMDTransport"
    return "ot.da"


def ot_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                   sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.ot.functions.v1" (module note)."""
    try:
        if na != OT_ADDRESSES or np != OT_INTS or nf != OT_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.ot entry: the request layout differs")
        if operation < 0 or operation >= OT_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.ot entry: unknown operation " + String(operation))
        var ints = FnIntPtr(unsafe_from_address=pp)
        var q = _Request(FnIntPtr(unsafe_from_address=aa), ints, FnF64Ptr(unsafe_from_address=ff),
                         _who(operation, ints[unsafe_offset=_Q_FORM], ints[unsafe_offset=_Q_CHOICE]))
        var handle: Int
        if operation == 0:
            handle = _dist(q)
        elif operation == 1:
            handle = _emd(q)
        elif operation == 2:
            handle = _emd_1d(q)
        elif operation == 3:
            handle = _wasserstein_1d(q)
        elif operation == 4:
            handle = _sinkhorn(q)
        elif operation == 5:
            handle = _empirical(q)
        elif operation == 6:
            handle = _divergence(q)
        elif operation == 7:
            handle = _unbalanced(q)
        elif operation == 8 or operation == 9:
            handle = _partial(q, operation == 9)
        elif operation == 10:
            handle = _barycenter(q)
        elif operation == 11:
            handle = _free_support(q)
        elif operation == 12 or operation == 13:
            handle = _gromov(q, operation == 13)
        elif operation == 14:
            handle = _sliced(q)
        elif operation == 15:
            handle = _plan_vjp(q)
        elif operation == 16:
            handle = _transport_new()
        elif operation == 17 or operation == 18:
            handle = _transport_fit(q, operation == 17)
        else:
            handle = _transport_map(q)
        FnIntPtr(unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
