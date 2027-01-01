# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF mojolearn.sindy: the table "mojolearn.sindy.functions.v1" (core/schema/functions/sindy.json), one entry on every
column. sindy/admit.mojo states the request.

  0 .. 7    a feature library as one array: polynomial_library, fourier_library, identity_library, custom_library, concat_library,
            tensored_library, generalized_library, pde_library
  8 .. 10   a differentiation method: finite_difference, smoothed_finite_difference, spectral_derivative
  11 .. 16  an optimizer: stlsq, sr3, ssr, frols, constrained_sr3, ensemble_optimizer
  17 model_feature_names   18 library_transform  19 library_transform_vjp   20 library_feature_names   21 differentiate
  22 sparse_regression   23 sparse_regression_vjp
  24 fit_model   25 fit_model_vjp   26 predict_model   27 predict_model_vjp   28 score_model   29 score_model_vjp   30 simulate_model
  31 model_equations   32 model_program   33 model_coefficients
  34 sindy_derivative, one more differentiation method

The arithmetic is float64 on every column (sindy/run.mojo); the arrays of a caller are float32, times float32 or float64, and an array lent on
the device is read there and its answers stay there.

WHAT COMES HOME of a call on the device. Counted in a session's record (core/device_lent.mojo `lent_home`, `lent_home_counted`): the times of
a spline's derivative and those a simulation is asked at, the controls, the start and the coefficients of a simulation with controls, and
the coefficients that become a text or a program. Not
counted, by that module's rule for the few words a run decides by: the first two times of a spectral derivative, the counts of samples
kept and of words that are no number (one a run of them, at most 1,024), and the turns each regression took, which are a host field.
Python-free; no state; once per call."""
from core.device_lent import LentAnswers, lent_home
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_lent_text, f5_mint, f5_shape_text, f5_text_field,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from randstreams.stream import rs_permutation_at, rs_stream
from sindy.admit import (
    A_COEF, A_GRAD, A_SLOPE, A_START, A_T, A_THETA, A_U, A_X, A_X0, A_Y, F_ATOL, F_RTOL, I_AS_ARGS, I_CONTROLS, I_DEGREE, I_DISCRETE, I_FEATURES_COUNT,
    I_INTEGRATOR, I_PATH, I_PRECISION, I_TRANSPOSE, SINDY_ADDRESSES, SINDY_FLOATS, SINDY_INTS, T_PATH, coefficients_admitted, lengths_of, library_of, library_words, make_custom, make_ensemble, make_joined, make_library, make_method, make_optimizer, make_spatial, make_spline, make_subsets, method_of, refused, rows_admitted,
    rule_admitted, rule_of, samples_admitted, shape_of, there, times_admitted,
)
from sindy.column import SindyDevice, SindyHost
from sindy.library import SindyLibrary, SindyTable, equation_text, library_expand
from sindy.program import CONTROL_HELD, CONTROL_NONE, model_record, save_record, without_zeros
from sindy.run import SindyAlong, SindyData, SindyDerivative, SindyPlaces, SindyRegression, SindyRule, SindyRun, SindyScore, place_axis, spans_words
from sindy.simulate import mapped, simulated
from sindy.words import (
    DF_FINITE, DF_SMOOTHED, DF_SPECTRAL, DF_SPLINE, DF_TREND, LB_CONCAT, LB_FOURIER, LB_IDENTITY, LB_POLYNOMIAL, LB_TENSOR, OP_CONSTRAINED, OP_FROLS, OP_SR3, OP_SSR, OP_STLSQ,
    SC_KEEP,
)
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn

comptime SINDY_FN_ABI = "mojolearn.sindy.functions.v1"
comptime SINDY_FN_POLYNOMIAL = 0
comptime SINDY_FN_FOURIER = 1
comptime SINDY_FN_IDENTITY = 2
comptime SINDY_FN_CUSTOM = 3
comptime SINDY_FN_CONCAT = 4
comptime SINDY_FN_TENSORED = 5
comptime SINDY_FN_GENERALIZED = 6
comptime SINDY_FN_PDE = 7
comptime SINDY_FN_FINITE = 8
comptime SINDY_FN_SMOOTHED = 9
comptime SINDY_FN_SPECTRAL = 10
comptime SINDY_FN_STLSQ = 11
comptime SINDY_FN_SR3 = 12
comptime SINDY_FN_SSR = 13
comptime SINDY_FN_FROLS = 14
comptime SINDY_FN_CONSTRAINED = 15
comptime SINDY_FN_ENSEMBLE = 16
comptime SINDY_FN_MODEL_NAMES = 17
comptime SINDY_FN_TRANSFORM = 18
comptime SINDY_FN_TRANSFORM_VJP = 19
comptime SINDY_FN_NAMES = 20
comptime SINDY_FN_DIFFERENTIATE = 21
comptime SINDY_FN_REGRESSION = 22
comptime SINDY_FN_REGRESSION_VJP = 23
comptime SINDY_FN_FIT = 24
comptime SINDY_FN_FIT_VJP = 25
comptime SINDY_FN_PREDICT = 26
comptime SINDY_FN_PREDICT_VJP = 27
comptime SINDY_FN_SCORE = 28
comptime SINDY_FN_SCORE_VJP = 29
comptime SINDY_FN_SIMULATE = 30
comptime SINDY_FN_EQUATIONS = 31
comptime SINDY_FN_PROGRAM = 32
comptime SINDY_FN_COEFFICIENTS = 33
comptime SINDY_FN_DERIVATIVE = 34
comptime SINDY_FN_MIOSR = 35
comptime SINDY_FN_WEAK = 36
comptime SINDY_FN_OPERATION_COUNT = 37
comptime SINDY_FN_OPERATIONS = "0 polynomial_library -;1 fourier_library -;2 identity_library -;3 custom_library -;4 concat_library -;5 tensored_library -;6 generalized_library -;7 pde_library -;8 finite_difference -;9 smoothed_finite_difference -;10 spectral_derivative -;11 stlsq -;12 sr3 -;13 ssr -;14 frols -;15 constrained_sr3 -;16 ensemble_optimizer -;17 model_feature_names -;18 library_transform -;19 library_transform_vjp -;20 library_feature_names -;21 differentiate -;22 sparse_regression -;23 sparse_regression_vjp -;24 fit_model -;25 fit_model_vjp -;26 predict_model -;27 predict_model_vjp -;28 score_model -;29 score_model_vjp -;30 simulate_model -;31 model_equations -;32 model_program -;33 model_coefficients -;34 sindy_derivative -;35 miosr -;36 weak_pde_library -"

#: how many controls a model that does not say its own is tried with
comptime _MOST_CONTROLS = 64


struct _Answers(Movable):
    """The float32 answers of a call: a field of the RESULT each, or device words of the call's where an array was lent there."""

    var made: LentAnswers
    var fields: List[ResultArray]
    var at: List[Int]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()
        self.at = List[Int]()

    def add(mut self, name: String, shape: List[Int]) raises:
        if self.made.there:
            self.at.append(self.made.make(name.copy(), MEMBER_F32, shape, 4 * f5_count(shape), len(self.fields)))
            return
        var field = f5_field(name, MEMBER_F32, shape, False)
        self.at.append(f5_addr(field))
        self.fields.append(field^)

    def skip(mut self):
        """An answer this call has not: nothing is given to address 0."""
        self.at.append(0)

    def mint(mut self, var more: List[ResultArray], result: Int) raises:
        """The RESULT: these, then `more`."""
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        for k in range(len(more)):  # small-loop(the call's few counts)
            own.append(more[k].copy())
        f5_mint(own^, result)


def _object(name: String, words: List[UInt32], result: Int) raises:
    """An object's one array."""
    var field = f5_field(name, MEMBER_U32, List[Int](length=1, fill=len(words)), False)
    f5_fill(field, words)
    var fields = List[ResultArray]()
    fields.append(field^)
    f5_mint(fields^, result)


def _needs(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: mojolearn.sindy." + where + ": " + name + " is required")


def _same_shape(q: F5IntPtr, k: Int, shape: List[Int], name: String, of: String, where: String) raises:
    var given = shape_of(q, k)
    if f5_shape_text(given) != f5_shape_text(shape):
        raise refused(where, name + " has the shape of " + of + ", " + f5_shape_text(shape) + ", got " + f5_shape_text(given))


def _answer_shape(given: List[Int], dims: List[Int], columns: Int) -> List[Int]:
    """x's shape with `columns` numbers in the place of the states; one number a sample stays a line where x was one."""
    if len(given) == 1 and columns == 1:
        return given.copy()
    var shape = dims.copy()
    shape[len(shape) - 1] = columns
    return shape^


# ---------------------------------------------------------------- the features


def _rows_shape(a: F5IntPtr, q: F5IntPtr, g: SindyData, lib: SindyLibrary, columns: Int, where: String) raises -> List[Int]:
    """`columns` numbers for each sample, in x's axes, or for each box of a weak library."""
    var rows = rows_admitted(a, q, g, lib, where)
    if len(lib.weak) > 0:
        return [rows, columns]
    var shape = g.dims.copy()
    shape[len(shape) - 1] = columns
    return shape^


def _transform_on[C: WordColumn](mut run: SindyRun, dst: Int, there: Bool) raises:
    var plans = List[UInt64]()
    swap(plans, run.table.plans)
    var c = C(run.places.at, 0)
    c.programs(plans^, List[Float32]())
    run.features(c)
    c.give(run.theta, run.rows * run.p, dst, False, there)
    c.finish()


def _transform(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """library_transform."""
    var where = String("library_transform")
    var method = SindyDerivative(DF_FINITE, 2, 1, 0)
    var g = samples_admitted(a, q, f, method, False, where)
    var lib = library_of(a, q, g.dims, g.states, g.controls, where)
    var shape = _rows_shape(a, q, g, lib, len(lib.features), where)
    var answers = _Answers(g.there())
    answers.add("theta", shape)
    var run = SindyRun(g^, lib, method, False, False)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _transform_on[SindyHost](run, answers.at[0], answers.made.there)
    else:
        _transform_on[SindyDevice](run, answers.at[0], answers.made.there)
    answers.mint(List[ResultArray](), result)


def _transform_vjp_on[C: WordColumn](mut run: SindyRun, given: Int, grad: Int, grad_there: Bool, at: List[Int], there: Bool) raises:
    var plans = List[UInt64]()
    swap(plans, run.table.plans)
    var c = C(run.places.at, 0)
    c.programs(plans^, List[Float32]())
    run.features(c)
    var n = run.data.samples
    c.load(given, grad, run.rows * run.p, False, grad_there)
    run.pulled(c, given, 0)
    c.give(run.x_bar, n * run.data.states, at[0], False, there)
    c.give(run.u_bar, n * run.data.controls, at[1], False, there)
    c.finish()


def _transform_vjp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """library_transform_vjp."""
    var where = String("library_transform_vjp")
    _needs(a, A_GRAD, "grad", where)
    var method = SindyDerivative(DF_FINITE, 2, 1, 0)
    var g = samples_admitted(a, q, f, method, False, where)
    var lib = library_of(a, q, g.dims, g.states, g.controls, where)
    var shape = _rows_shape(a, q, g, lib, len(lib.features), where)
    _same_shape(q, A_GRAD, shape, "grad", "the features", where)
    var grad_there = there(a, q, A_GRAD)
    var answers = _Answers(g.there() or grad_there)
    answers.add("grad_x", shape_of(q, A_X))
    if g.controls > 0:
        answers.add("grad_u", shape_of(q, A_U))
    else:
        answers.skip()
    var run = SindyRun(g^, lib, method, False, True)
    var given = run.places.part(run.rows * run.p)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _transform_vjp_on[SindyHost](run, given, a[unsafe_offset=A_GRAD], grad_there, answers.at, answers.made.there)
    else:
        _transform_vjp_on[SindyDevice](run, given, a[unsafe_offset=A_GRAD], grad_there, answers.at, answers.made.there)
    answers.mint(List[ResultArray](), result)


def _texts(name: String, texts: List[String], result: Int) raises:
    var fields = List[ResultArray]()
    fields.append(f5_text_field(name, texts, 1))
    f5_mint(fields^, result)


def _named_library(a: F5IntPtr, q: F5IntPtr, states: Int, where: String) raises -> SindyLibrary:
    """The library of a model asked for its names, its text or its program: `states` inputs, and the controls the call says or, where it does not
    (-1), the fewest with which the library has coef's columns."""
    var controls = q[unsafe_offset=I_CONTROLS]
    if controls < -1:
        raise refused(where, "n_control_features must not be negative")
    if states < 1:
        raise refused(where, "the state holds at least one number: give n_features, or feature_names")
    if controls >= 0:
        return library_of(a, q, List[Int](), states, controls, where)
    var shape = shape_of(q, A_COEF)
    var columns = shape[len(shape) - 1]
    var lib = library_of(a, q, List[Int](), states, 0, where) if not _short(a, q, states, 0, where) else SindyLibrary(List[String](), states, 0)
    var more = 0
    while len(lib.features) < columns and more < _MOST_CONTROLS:  # small-loop(the controls a model may have)
        more += 1
        if not _short(a, q, states, more, where):
            lib = library_of(a, q, List[Int](), states, more, where)
    if len(lib.features) != columns:
        raise refused(where, "coef has " + String(columns) + " columns, and the library has as many features over no count of controls: give the "
                      + "feature_library the model was fitted with")
    return lib^


def _short(a: F5IntPtr, q: F5IntPtr, states: Int, controls: Int, where: String) -> Bool:
    """Whether the library cannot be written over so few inputs (it chooses one behind them)."""
    try:
        _ = library_of(a, q, List[Int](), states, controls, where)
        return False
    except:
        return True


# ---------------------------------------------------------------- a derivative alone


def _linear(method: SindyDerivative, where: String) raises:
    """Refuses the way back through a derivative that is no fixed matrix times the samples."""
    if method.kind == DF_SPLINE:
        raise Error("NotImplementedError: mojolearn.sindy." + where + ": a smoothing spline chooses its knots by the samples, so its derivative has no "
                    + "transposed product: take another differentiation method, or give x_dot")


def _slope_on[C: WordColumn](g: SindyData, mut along: SindyAlong, coords: Int, spans: Int, step_at: Int, src: Int, dst: Int, seen: Int, words: Int,
                              back: Bool, samples: Int, samples_there: Bool, at: List[Int], there: Bool) raises:
    """`samples`: where a transposed product is taken at those of a caller's (0: it does not depend on them)."""
    var c = C(words, 0)
    c.put(spans, spans_words(g.starts))
    place_axis(c, g, coords, step_at)
    along.make(c, 0.0 if g.t_at != 0 else g.step)
    if samples != 0:
        c.load(src, samples, along.count, False, samples_there)
        along.smooth(c, src, seen, False, g.starts)
    c.load(src, g.x_at, along.count, False, g.x_there)
    var smooths = along.method.smooths()
    if back:
        along.slope(c, src, dst if not smooths else seen, True)
        if smooths:
            along.smooth(c, seen, dst, True, g.starts)
    else:
        if smooths:
            along.smooth(c, src, seen, False, g.starts)
        along.slope(c, seen if smooths else src, dst, False)
        if along.method.drop:
            c.run[SC_KEEP](along.count, 0, 0, 4, QuadArgs(dst, 0, 0, along.band.windows, 0, along.band.n, along.band.inner))
        if smooths:
            c.give(seen, along.count, at[1], False, there)
    c.give(dst, along.count, at[0], False, there)
    c.finish()


def _differentiate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """differentiate, or its transposed product."""
    var where = String("differentiate")
    _needs(a, A_X, "x", where)
    var method = method_of(a, q, where)
    var shape = shape_of(q, A_X)
    var rank = len(shape)
    if rank < 1 or f5_count(shape) < 1:
        raise refused(where, "x must hold at least one sample")
    var axis = method.axis + rank if method.axis < 0 else method.axis
    if axis < 0 or axis >= rank:
        raise refused(where, "the method's axis " + String(method.axis) + " is no axis of x, whose shape is " + f5_shape_text(shape))
    var inner = 1
    for e in range(axis + 1, rank):  # small-loop(the axes behind)
        inner *= shape[e]
    var back = q[unsafe_offset=I_TRANSPOSE] != 0
    if back and method.drop:
        raise refused(where, "drop_endpoints answers NaN at the ends, which has no transposed product")
    if back:
        _linear(method, where)
    var samples = a[unsafe_offset=A_Y]
    if samples != 0 and not (back and method.kind == DF_TREND):
        raise refused(where, "samples are those at which a trend filter's transposed product is taken; no other method asks for them")
    if back and method.kind == DF_TREND:
        if samples == 0:
            raise refused(where, "the transposed product of a trend filter depends on the samples it filtered: give them as samples")
        _same_shape(q, A_Y, shape, "samples", "x", where)
    var g = SindyData()
    g.times = shape[axis]
    g.x_at = a[unsafe_offset=A_X]
    g.x_there = there(a, q, A_X)
    g.starts = lengths_of(a, q, g.times, method.least(), where)
    if len(g.starts) > 2 and method.kind == DF_SPECTRAL:
        raise refused(where, "SpectralDerivative takes one trajectory: leave lengths out")
    times_admitted(a, q, 1.0, g, where)
    var count = f5_count(shape)
    var places = SindyPlaces()
    var coords = places.part(g.times)
    var spans = places.part(len(g.starts) + 1)
    var step_at = places.part(1)
    var src = places.part(count)
    var dst = places.part(count)
    var smooths = method.smooths()
    var seen = places.part(count) if smooths else 0
    var along = SindyAlong(method, g.times, inner, count, coords, spans, places)
    var answers = _Answers(g.x_there or g.t_there or there(a, q, A_Y))
    answers.add("x_dot", shape)
    if smooths and not back:
        answers.add("smoothed_x", shape)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _slope_on[SindyHost](g, along, coords, spans, step_at, src, dst, seen, places.at, back, samples, there(a, q, A_Y), answers.at, answers.made.there)
    else:
        _slope_on[SindyDevice](g, along, coords, spans, step_at, src, dst, seen, places.at, back, samples, there(a, q, A_Y), answers.at,
                               answers.made.there)
    answers.mint(List[ResultArray](), result)


# ---------------------------------------------------------------- a regression alone


def _masks(rule: SindyRule, p: Int) -> List[UInt64]:
    """The features each model of an ensemble has, p numbers of 0 or 1 a model: the first `drop` of a shuffle of its own are left out (stream
    models + m of the seed; the samples are drawn from stream m)."""
    var masks = List[UInt64]()
    if rule.models == 0 or rule.drop == 0:
        return masks^
    for m in range(rule.models):  # driver-loop: over the ensemble's models
        var first = len(masks)
        for _ in range(p):  # small-loop(the features)
            masks.append(UInt64(1))
        var s = rs_stream(UInt64(rule.seed), UInt64(rule.models + m))
        for k in range(rule.drop):  # small-loop(those left out)
            masks[first + Int(rs_permutation_at(s, UInt64(p), UInt64(k)))] = UInt64(0)
    return masks^


def _start_of(a: F5IntPtr, q: F5IntPtr, targets: Int, p: Int, one: Bool, where: String) raises -> Bool:
    """Whether a first guess was given, checked."""
    if a[unsafe_offset=A_START] == 0:
        return False
    var shape = shape_of(q, A_START)
    if f5_count(shape) != targets * p or not ((len(shape) == 2 and shape[0] == targets) or (one and len(shape) == 1)):
        raise refused(where, "initial_guess has the shape of the coefficients, (" + String(targets) + ", " + String(p) + "), got " + f5_shape_text(shape))
    return True


def _turns[C: WordColumn](mut c: C, reg: SindyRegression) raises -> List[Int32]:
    """The turns each regression took."""
    var words = c.take(reg.turns, 1 if reg.rule.code == OP_CONSTRAINED else reg.models * reg.q)
    var turns = List[Int32](capacity=len(words))
    for k in range(len(words)):  # small-loop(the regressions)
        turns.append(Int32(Int(words[k])))
    return turns^


def _whole_field(name: String, values: List[Int32]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_I32, List[Int](length=1, fill=len(values)), False)
    f5_fill(field, values)
    return field^


def _regress_on[C: WordColumn](a: F5IntPtr, q: F5IntPtr, reg: SindyRegression, theta: Int, y: Int, words: Int, masks: List[UInt64], at: List[Int],
                                there_too: Bool, where: String) raises -> List[Int32]:
    var c = C(words, 0)
    c.load(theta, a[unsafe_offset=A_THETA], reg.n * reg.p, False, there(a, q, A_THETA))
    c.load(y, a[unsafe_offset=A_Y], reg.n * reg.q, False, there(a, q, A_Y))
    if reg.start != 0:
        c.load(reg.start, a[unsafe_offset=A_START], reg.p * reg.q, False, there(a, q, A_START))
    reg.solve(c, theta, y, 0, masks, where)
    c.give(reg.coef, reg.p * reg.q, at[0], False, there_too)
    if len(at) > 1:
        c.give(reg.each, reg.models * reg.p * reg.q, at[1], False, there_too)
    var turns = _turns(c, reg)
    c.finish()
    return turns^


struct _Table(Movable):
    """The features and the targets of a regression a caller gives."""

    var n: Int
    var p: Int
    var q: Int
    var one: Bool   # y is a line: so are the coefficients

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        _needs(a, A_THETA, "theta", where)
        _needs(a, A_Y, "y", where)
        var left = shape_of(q, A_THETA)
        var right = shape_of(q, A_Y)
        if len(left) != 2 or f5_count(left) < 1:
            raise refused(where, "theta is (samples, features), got shape " + f5_shape_text(left))
        if len(right) < 1 or len(right) > 2 or right[0] != left[0] or f5_count(right) < 1:
            raise refused(where, "y is (samples,) or (samples, targets) with theta's " + String(left[0]) + " samples, got shape " + f5_shape_text(right))
        self.n = left[0]
        self.p = left[1]
        self.one = len(right) == 1
        self.q = 1 if self.one else right[1]

    def coef_shape(self) -> List[Int]:
        var shape = List[Int]()
        if not self.one:
            shape.append(self.q)
        shape.append(self.p)
        return shape^


def _regression(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """sparse_regression."""
    var where = String("sparse_regression")
    var t = _Table(a, q, where)
    var rule = rule_of(a, q, where)
    rule_admitted(rule, t.n, t.p, t.q, where)
    var masks = _masks(rule, t.p)
    var started = _start_of(a, q, t.q, t.p, t.one, where)
    var models = rule.models
    var places = SindyPlaces()
    var theta = places.part(t.n * t.p)
    var y = places.part(t.n * t.q)
    var reg = SindyRegression(rule^, t.n, t.p, t.q, started, False, places)
    var answers = _Answers(there(a, q, A_THETA) or there(a, q, A_Y))
    answers.add("coef", t.coef_shape())
    if models > 0:
        var shape = t.coef_shape()
        shape.insert(0, models)
        answers.add("coef_list", shape)
    var turns: List[Int32]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        turns = _regress_on[SindyHost](a, q, reg, theta, y, places.at, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    else:
        turns = _regress_on[SindyDevice](a, q, reg, theta, y, places.at, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    var more = List[ResultArray]()
    more.append(_whole_field("n_iter", turns))
    answers.mint(more^, result)


def _asked_back[C: WordColumn](mut c: C, a: F5IntPtr, q: F5IntPtr, reg: SindyRegression) raises:
    """What the way back of a regression reads of the call: the coefficients, their gradient, the fit's first guess."""
    c.load(reg.coef, a[unsafe_offset=A_COEF], reg.p * reg.q, False, there(a, q, A_COEF))
    c.load(reg.bar, a[unsafe_offset=A_GRAD], reg.p * reg.q, False, there(a, q, A_GRAD))
    if reg.start != 0:
        c.load(reg.start, a[unsafe_offset=A_START], reg.p * reg.q, False, there(a, q, A_START))


def _regress_back_on[C: WordColumn](a: F5IntPtr, q: F5IntPtr, reg: SindyRegression, theta: Int, y: Int, words: Int, masks: List[UInt64],
                                     at: List[Int], there_too: Bool, where: String) raises:
    var c = C(words, 0)
    c.load(theta, a[unsafe_offset=A_THETA], reg.n * reg.p, False, there(a, q, A_THETA))
    c.load(y, a[unsafe_offset=A_Y], reg.n * reg.q, False, there(a, q, A_Y))
    _asked_back(c, a, q, reg)
    reg.pulled(c, theta, y, 0, masks, where)
    c.give(reg.theta_bar, reg.n * reg.p, at[0], False, there_too)
    c.give(reg.y_bar, reg.n * reg.q, at[1], False, there_too)
    c.finish()


def _regression_vjp(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """sparse_regression_vjp."""
    var where = String("sparse_regression_vjp")
    var t = _Table(a, q, where)
    _needs(a, A_COEF, "coef", where)
    _needs(a, A_GRAD, "grad", where)
    _same_shape(q, A_COEF, t.coef_shape(), "coef", "the coefficients", where)
    _same_shape(q, A_GRAD, t.coef_shape(), "grad", "the coefficients", where)
    var rule = rule_of(a, q, where)
    rule_admitted(rule, t.n, t.p, t.q, where)
    var masks = _masks(rule, t.p)
    var started = _start_of(a, q, t.q, t.p, t.one, where)
    var places = SindyPlaces()
    var theta = places.part(t.n * t.p)
    var y = places.part(t.n * t.q)
    var reg = SindyRegression(rule^, t.n, t.p, t.q, started, True, places)
    var answers = _Answers(there(a, q, A_THETA) or there(a, q, A_Y) or there(a, q, A_COEF) or there(a, q, A_GRAD))
    answers.add("grad_theta", shape_of(q, A_THETA))
    answers.add("grad_y", shape_of(q, A_Y))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _regress_back_on[SindyHost](a, q, reg, theta, y, places.at, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    else:
        _regress_back_on[SindyDevice](a, q, reg, theta, y, places.at, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    answers.mint(List[ResultArray](), result)


# ---------------------------------------------------------------- the model


def _fit_on[C: WordColumn](mut run: SindyRun, reg: SindyRegression, start: Int, start_there: Bool, masks: List[UInt64], at: List[Int], there_too: Bool,
                            where: String) raises -> List[Int32]:
    var plans = List[UInt64]()
    swap(plans, run.table.plans)
    var c = C(run.places.at, 0)
    c.programs(plans^, List[Float32]())
    run.features(c)
    run.targets(c)
    if reg.start != 0:
        c.load(reg.start, start, reg.p * reg.q, False, start_there)
    reg.solve(c, run.theta, run.y, run.keep, masks, where)
    c.give(reg.coef, reg.p * reg.q, at[0], False, there_too)
    if len(at) > 1:
        c.give(reg.each, reg.models * reg.p * reg.q, at[1], False, there_too)
    var turns = _turns(c, reg)
    c.finish()
    return turns^


def _fit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """fit_model."""
    var where = String("SINDy.fit")
    var method = method_of(a, q, where)
    var g = samples_admitted(a, q, f, method, True, where)
    var lib = library_of(a, q, g.dims, g.states, g.controls, where)
    var p = len(lib.features)
    var d = g.states
    var n = rows_admitted(a, q, g, lib, where)
    var rule = rule_of(a, q, where)
    rule_admitted(rule, n, p, d, where)
    var masks = _masks(rule, p)
    var started = _start_of(a, q, d, p, False, where)
    var models = rule.models
    var answers = _Answers(g.there())
    answers.add("coef", [d, p])
    if models > 0:
        answers.add("coef_list", [models, d, p])
    var run = SindyRun(g^, lib, method, True, False)
    var reg = SindyRegression(rule^, n, p, d, started, False, run.places)
    var start = a[unsafe_offset=A_START]
    var start_there = there(a, q, A_START)
    var turns: List[Int32]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        turns = _fit_on[SindyHost](run, reg, start, start_there, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    else:
        turns = _fit_on[SindyDevice](run, reg, start, start_there, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    var more = List[ResultArray]()
    more.append(_whole_field("n_iter", turns))
    answers.mint(more^, result)


def _gives_back(mut answers: _Answers, q: F5IntPtr, g: SindyData) raises:
    """The gradients in x, in a given x_dot and in the controls: places 0, 1 and 2."""
    answers.add("grad_x", shape_of(q, A_X))
    if g.slope_at != 0:
        answers.add("grad_x_dot", shape_of(q, A_SLOPE))
    else:
        answers.skip()
    if g.controls > 0:
        answers.add("grad_u", shape_of(q, A_U))
    else:
        answers.skip()


def _give_back[C: WordColumn](mut c: C, run: SindyRun, y_bar: Int, at: List[Int], there_too: Bool) raises:
    var n = run.data.samples
    c.give(run.x_bar, n * run.data.states, at[0], False, there_too)
    c.give(run.y_samples_bar if run.y_samples_bar != 0 else y_bar, n * run.data.states, at[1], False, there_too)
    c.give(run.u_bar, n * run.data.controls, at[2], False, there_too)


def _fit_back_on[C: WordColumn](a: F5IntPtr, q: F5IntPtr, mut run: SindyRun, reg: SindyRegression, masks: List[UInt64], at: List[Int], there_too: Bool,
                                 where: String) raises:
    var plans = List[UInt64]()
    swap(plans, run.table.plans)
    var c = C(run.places.at, 0)
    c.programs(plans^, List[Float32]())
    run.features(c)
    run.targets(c)
    _asked_back(c, a, q, reg)
    reg.pulled(c, run.theta, run.y, run.keep, masks, where)
    run.pulled(c, reg.theta_bar, reg.y_bar)
    _give_back(c, run, reg.y_bar, at, there_too)
    c.finish()


def _fit_vjp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """fit_model_vjp."""
    var where = String("fit_model_vjp")
    _needs(a, A_GRAD, "grad", where)
    var method = method_of(a, q, where)
    var g = samples_admitted(a, q, f, method, True, where)
    if g.slope_at == 0 and not g.discrete:
        _linear(method, where)
    var lib = library_of(a, q, g.dims, g.states, g.controls, where)
    var p = len(lib.features)
    var d = g.states
    var n = rows_admitted(a, q, g, lib, where)
    if coefficients_admitted(a, q, p, where) != d:
        raise refused(where, "coef has a row for each of the " + String(d) + " states")
    _same_shape(q, A_GRAD, [d, p], "grad", "coef", where)
    var rule = rule_of(a, q, where)
    rule_admitted(rule, n, p, d, where)
    var masks = _masks(rule, p)
    var started = _start_of(a, q, d, p, False, where)
    var answers = _Answers(g.there() or there(a, q, A_COEF) or there(a, q, A_GRAD))
    _gives_back(answers, q, g)
    var run = SindyRun(g^, lib, method, True, True)
    var reg = SindyRegression(rule^, n, p, d, started, True, run.places)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _fit_back_on[SindyHost](a, q, run, reg, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    else:
        _fit_back_on[SindyDevice](a, q, run, reg, masks, answers.at, answers.made.there, "mojolearn.sindy." + where)
    answers.mint(List[ResultArray](), result)


def _predict_on[C: WordColumn](a: F5IntPtr, q: F5IntPtr, mut run: SindyRun, s: SindyScore, at: List[Int], there_too: Bool) raises:
    """A prediction; its score (where the run has targets); and, where asked, the way back of either."""
    var plans = List[UInt64]()
    swap(plans, run.table.plans)
    var c = C(run.places.at, 0)
    c.programs(plans^, List[Float32]())
    run.features(c)
    c.load(s.coef, a[unsafe_offset=A_COEF], s.p * s.q, False, there(a, q, A_COEF))
    var back = s.answers_bar != 0
    var scored = run.y != 0
    if scored:
        run.targets(c)
    if scored or not back:
        s.predict(c, run.theta)
    if scored:
        s.judge(c, run.y, run.keep)
    if not back:
        c.give(s.score if scored else s.answers, 1 if scored else s.n * s.q, at[0], False, there_too)
        c.finish()
        return
    if scored:
        c.load(s.bar, a[unsafe_offset=A_GRAD], 1, False, there(a, q, A_GRAD))
        s.judged_back(c, run.y, run.keep)
    else:
        c.load(s.answers_bar, a[unsafe_offset=A_GRAD], s.n * s.q, False, there(a, q, A_GRAD))
    s.pulled(c, run.theta)
    run.pulled(c, s.theta_bar, s.y_bar)
    _give_back(c, run, s.y_bar, at, there_too)
    c.give(s.coef_bar, s.p * s.q, at[3], False, there_too)
    c.finish()


def _predict(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, scored: Bool, back: Bool, result: Int) raises:
    """predict_model, score_model and their gradients."""
    var where = String("SINDy.score") if scored else String("SINDy.predict")
    if back:
        where = String("score_model_vjp") if scored else String("predict_model_vjp")
        _needs(a, A_GRAD, "grad", where)
    var method = method_of(a, q, where) if scored else SindyDerivative(DF_FINITE, 2, 1, 0)
    var g = samples_admitted(a, q, f, method, scored, where)
    if back and scored and g.slope_at == 0 and not g.discrete:
        _linear(method, where)
    var lib = library_of(a, q, g.dims, g.states, g.controls, where)
    var p = len(lib.features)
    var targets = coefficients_admitted(a, q, p, where)
    var n = rows_admitted(a, q, g, lib, where)
    if scored and targets != g.states:
        raise refused(where, "coef has a row for each of the " + String(g.states) + " states")
    var answered: List[Int] = [n, targets]
    if len(lib.weak) == 0:
        answered = _answer_shape(shape_of(q, A_X), g.dims, targets)
    if back and scored:
        _same_shape(q, A_GRAD, List[Int](), "grad", "the score", where)
    elif back:
        _same_shape(q, A_GRAD, answered, "grad", "the prediction", where)
    var answers = _Answers(g.there() or there(a, q, A_COEF) or (back and there(a, q, A_GRAD)))
    if back:
        _gives_back(answers, q, g)
        answers.add("grad_coef", [targets, p])
    elif scored:
        answers.add("score", List[Int]())
    else:
        answers.add("x_dot", answered)
    var run = SindyRun(g^, lib, method, scored, back)
    var s = SindyScore(n, p, targets, scored, back, run.places)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _predict_on[SindyHost](a, q, run, s, answers.at, answers.made.there)
    else:
        _predict_on[SindyDevice](a, q, run, s, answers.at, answers.made.there)
    answers.mint(List[ResultArray](), result)


def _simulate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """simulate_model."""
    var where = String("SINDy.simulate")
    _needs(a, A_X0, "x0", where)
    _needs(a, A_T, "t", where)
    var start = shape_of(q, A_X0)
    if len(start) != 1 or start[0] < 1:
        raise refused(where, "x0 is the state at the first time, (states,), got shape " + f5_shape_text(start))
    var d = start[0]
    var discrete = q[unsafe_offset=I_DISCRETE] != 0
    var controls = 0
    var rows = 0
    if a[unsafe_offset=A_U] != 0:
        var shape = shape_of(q, A_U)
        if len(shape) < 1 or len(shape) > 2 or f5_count(shape) < 1:
            raise refused(where, "u is (controls,), held through the whole time, or (times, controls), got shape " + f5_shape_text(shape))
        controls = shape[len(shape) - 1]
        rows = shape[0] if len(shape) == 2 else 1
    var lib = library_of(a, q, List[Int](), d, controls, where)
    if lib.spatial:
        raise Error("NotImplementedError: mojolearn.sindy.SINDy.simulate: a model with derivatives in space is no ordinary differential equation of "
                    + "one state: give its right-hand side, predict, to a solver of the field")
    if coefficients_admitted(a, q, len(lib.features), where) != d:
        raise refused(where, "coef has a row for each of the " + String(d) + " numbers of x0")
    var shape = shape_of(q, A_T)
    var wide = (q[unsafe_offset=10 * A_T] & ~DEVICE_ARRAY_BIT) == MEMBER_F64
    var count = f5_count(shape)
    var times = List[Float64]()
    if there(a, q, A_T):  # (the few times a solver is asked at are the driver's own)
        if wide:
            times = lent_home[DType.float64](a[unsafe_offset=A_T], count)
        else:
            var home = lent_home(a[unsafe_offset=A_T], count)
            for k in range(count):  # admission: the times
                times.append(Float64(home[k]))
    else:
        times = f5_lent[DType.float64](a[unsafe_offset=A_T], count)
    var steps = count
    if discrete:
        if count != 1 or len(shape) > 1 or not (times[0] >= 1.0) or not (times[0] <= 1.0e9) or Float64(Int(times[0])) != times[0]:
            raise refused(where, "For discrete time model, t must be an integer (indicating the number of steps to predict)")
        steps = Int(times[0])
        if controls > 0 and rows < steps - 1:
            raise refused(where, "u has a row a step: at least " + String(steps - 1) + ", got " + String(rows))
    else:
        if len(shape) != 1 or count < 2:
            raise refused(where, "t is (times,), at least two of them, got shape " + f5_shape_text(shape))
        for k in range(1, count):  # admission: the times
            if not (times[k] > times[k - 1]):
                raise refused(where, "Values in t should be in strictly increasing order.")
        if controls > 0 and rows != 1 and rows != count:
            raise refused(where, "u is one row, or a row for each of the " + String(count) + " times, got " + String(rows))
    var x0_there = there(a, q, A_X0)
    var coef_there = there(a, q, A_COEF)
    var u_there = there(a, q, A_U)
    var table = SindyTable(lib)
    var answers = _Answers(x0_there or coef_there or u_there)
    answers.add("x", [steps, d])
    var dst = answers.at[0]
    var stays = answers.made.there
    if discrete:
        # (the row of controls at the last state moves none that is asked for: it is not read)
        var u_at = a[unsafe_offset=A_U]
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            mapped[SindyHost](lib, table, a[unsafe_offset=A_COEF], coef_there, a[unsafe_offset=A_X0], x0_there, steps, u_at, u_there, dst, stays)
        else:
            mapped[SindyDevice](lib, table, a[unsafe_offset=A_COEF], coef_there, a[unsafe_offset=A_X0], x0_there, steps, u_at, u_there, dst, stays)
        answers.mint(List[ResultArray](), result)
        return
    var names: List[String] = ["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"]
    var method = names[q[unsafe_offset=I_INTEGRATOR]].copy()
    var held = List[Float32]()
    if controls > 0:
        held = lent_home(a[unsafe_offset=A_U], rows * controls) if u_there else f5_lent[DType.float32](a[unsafe_offset=A_U], rows * controls)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        simulated[SindyHost](lib, table, a[unsafe_offset=A_COEF], coef_there, a[unsafe_offset=A_X0], x0_there, times, Int(held.unsafe_ptr()), controls,
                             rows, method, f[unsafe_offset=F_RTOL], f[unsafe_offset=F_ATOL], dst, stays, "mojolearn.sindy." + where)
    else:
        simulated[SindyDevice](lib, table, a[unsafe_offset=A_COEF], coef_there, a[unsafe_offset=A_X0], x0_there, times, Int(held.unsafe_ptr()), controls,
                               rows, method, f[unsafe_offset=F_RTOL], f[unsafe_offset=F_ATOL], dst, stays, "mojolearn.sindy." + where)
    _ = len(held)
    answers.mint(List[ResultArray](), result)


def _coefficients_home(a: F5IntPtr, q: F5IntPtr) raises -> List[Float32]:
    """The coefficients on the host: for the text of the equations and for a program that holds them as its numbers."""
    var count = f5_count(shape_of(q, A_COEF))
    if there(a, q, A_COEF):
        return lent_home(a[unsafe_offset=A_COEF], count)
    return f5_lent[DType.float32](a[unsafe_offset=A_COEF], count)


def _states_of(a: F5IntPtr, q: F5IntPtr, where: String) raises -> Int:
    """The rows of coef: a model of the states has one for each."""
    if a[unsafe_offset=A_COEF] == 0:
        raise Error("NotFittedError: mojolearn.sindy." + where + ": the model has no coefficients yet: call fit first, or give coef")
    var shape = shape_of(q, A_COEF)
    if len(shape) != 2:
        raise refused(where, "coef has a row a target and a column a feature, got shape " + f5_shape_text(shape))
    return shape[0]


def _equations(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """model_equations."""
    var where = String("SINDy.equations")
    var precision = q[unsafe_offset=I_PRECISION]
    if precision < 0 or precision > 15:
        raise refused(where, "precision must be from 0 to 15")
    var lib = _named_library(a, q, _states_of(a, q, where), where)
    if q[unsafe_offset=I_DISCRETE] != 0:  # (a map's inputs are those of step k: the library is written over such names)
        var names = List[String]()
        for k in range(lib.states + lib.controls):  # small-loop(the inputs)
            names.append(lib.names[k] + "[k]")
        lib = library_expanded(a, q, names, lib.states, lib.controls, where)
    var p = len(lib.features)
    var targets = coefficients_admitted(a, q, p, where)
    var coef = _coefficients_home(a, q)
    var lines = List[String]()
    for j in range(targets):  # small-loop(the equations)
        var row = List[Float32](capacity=p)
        row.extend(Span(coef)[j * p : (j + 1) * p])
        lines.append(equation_text(row, lib, precision))
    _texts("equations", lines, result)


def _program(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """model_program."""
    var where = String("SINDy.to_program")
    var states = _states_of(a, q, where)
    var lib = _named_library(a, q, states, where)
    if lib.spatial:
        raise Error("NotImplementedError: mojolearn.sindy.SINDy.to_program: a derivative in space is no function of one state")
    _ = coefficients_admitted(a, q, len(lib.features), where)
    var numbers = List[Float32]()
    if q[unsafe_offset=I_AS_ARGS] == 0:
        numbers = without_zeros(lib, _coefficients_home(a, q), states)
    var record = model_record(lib, numbers, states, CONTROL_HELD if lib.controls > 0 else CONTROL_NONE)
    var path = f5_lent_text(a[unsafe_offset=T_PATH], q[unsafe_offset=I_PATH])
    if path.byte_length() > 0:
        save_record(path, record)
    var fields = List[ResultArray]()
    var ints = f5_field("int_words", MEMBER_I64, List[Int](length=1, fill=len(record.ints)), False)
    f5_fill(ints, record.ints)
    fields.append(ints^)
    var floats = f5_field("float_words", MEMBER_F32, List[Int](length=1, fill=len(record.floats)), False)
    f5_fill(floats, record.floats)
    fields.append(floats^)
    var params = f5_field("parameters", MEMBER_F32, List[Int](length=1, fill=len(record.params)), False)
    f5_fill(params, record.params)
    fields.append(params^)
    f5_mint(fields^, result)


def _copied_on[C: WordColumn](address: Int, count: Int, on: Bool, dst: Int, there_too: Bool) raises:
    var c = C(count + 1, 0)
    c.load(1, address, count, False, on)
    c.give(1, count, dst, False, there_too)
    c.finish()


def _coefficients(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """model_coefficients: the coefficients a model holds, as they are."""
    _ = _states_of(a, q, "SINDy.coefficients")
    var shape = shape_of(q, A_COEF)
    var answers = _Answers(there(a, q, A_COEF))
    answers.add("coefficients", shape)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _copied_on[SindyHost](a[unsafe_offset=A_COEF], f5_count(shape), answers.made.there, answers.at[0], answers.made.there)
    else:
        _copied_on[SindyDevice](a[unsafe_offset=A_COEF], f5_count(shape), answers.made.there, answers.at[0], answers.made.there)
    answers.mint(List[ResultArray](), result)


def _names(a: F5IntPtr, q: F5IntPtr, of_model: Bool, result: Int) raises:
    """library_feature_names, over n_features inputs or as many as are named, and (`of_model`) model_feature_names, over a model's states."""
    var where = String("get_feature_names")
    var states: Int
    if of_model:
        states = _states_of(a, q, where)
    else:
        states = q[unsafe_offset=I_DEGREE] if q[unsafe_offset=I_DEGREE] != 0 else q[unsafe_offset=I_FEATURES_COUNT]
    var lib = _named_library(a, q, states, where)
    var names = List[String](capacity=len(lib.features))
    for k in range(len(lib.features)):  # small-loop(the features)
        names.append(lib.features[k].name.copy())
    _texts("feature_names", names, result)


def library_expanded(a: F5IntPtr, q: F5IntPtr, names: List[String], states: Int, controls: Int, where: String) raises -> SindyLibrary:
    """The call's library over inputs of those names."""
    return library_expand(library_words(a, q, where), names, states, controls, "mojolearn.sindy." + where)


def _built(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The objects."""
    if operation <= SINDY_FN_IDENTITY:
        var codes: List[Int] = [LB_POLYNOMIAL, LB_FOURIER, LB_IDENTITY]
        _object("feature_library",make_library(codes[operation], a, q), result)
    elif operation == SINDY_FN_CUSTOM:
        _object("feature_library",make_custom(a, q), result)
    elif operation <= SINDY_FN_GENERALIZED:
        var codes: List[Int] = [LB_CONCAT, LB_TENSOR, 0]
        _object("feature_library",make_joined(codes[operation - SINDY_FN_CONCAT], a, q), result)
    elif operation == SINDY_FN_PDE:
        _object("feature_library",make_spatial(a, q, f, False), result)
    elif operation <= SINDY_FN_SPECTRAL:
        var codes: List[Int] = [DF_FINITE, DF_SMOOTHED, DF_SPECTRAL]
        _object("differentiation_method",make_method(codes[operation - SINDY_FN_FINITE], q), result)
    elif operation <= SINDY_FN_CONSTRAINED:
        var codes: List[Int] = [OP_STLSQ, OP_SR3, OP_SSR, OP_FROLS, OP_CONSTRAINED]
        _object("optimizer", make_optimizer(codes[operation - SINDY_FN_STLSQ], a, q, f), result)
    else:
        _object("optimizer", make_ensemble(a, q), result)


def sindy_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sindy.functions.v1" (module note)."""
    try:
        if na != SINDY_ADDRESSES or np != SINDY_INTS or nf != SINDY_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn sindy entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation >= 0 and operation <= SINDY_FN_ENSEMBLE:
            _built(operation, a, q, f, result)
        elif operation == SINDY_FN_TRANSFORM:
            _transform(a, q, f, result)
        elif operation == SINDY_FN_TRANSFORM_VJP:
            _transform_vjp(a, q, f, result)
        elif operation == SINDY_FN_NAMES or operation == SINDY_FN_MODEL_NAMES:
            _names(a, q, operation == SINDY_FN_MODEL_NAMES, result)
        elif operation == SINDY_FN_DIFFERENTIATE:
            _differentiate(a, q, f, result)
        elif operation == SINDY_FN_REGRESSION:
            _regression(a, q, result)
        elif operation == SINDY_FN_REGRESSION_VJP:
            _regression_vjp(a, q, result)
        elif operation == SINDY_FN_FIT:
            _fit(a, q, f, result)
        elif operation == SINDY_FN_FIT_VJP:
            _fit_vjp(a, q, f, result)
        elif operation >= SINDY_FN_PREDICT and operation <= SINDY_FN_SCORE_VJP:
            _predict(a, q, f, operation >= SINDY_FN_SCORE, operation == SINDY_FN_PREDICT_VJP or operation == SINDY_FN_SCORE_VJP, result)
        elif operation == SINDY_FN_SIMULATE:
            _simulate(a, q, f, result)
        elif operation == SINDY_FN_EQUATIONS:
            _equations(a, q, result)
        elif operation == SINDY_FN_PROGRAM:
            _program(a, q, result)
        elif operation == SINDY_FN_DERIVATIVE:
            _object("differentiation_method", make_spline(q, f), result)
        elif operation == SINDY_FN_MIOSR:
            _object("optimizer", make_subsets(a, q, f), result)
        elif operation == SINDY_FN_WEAK:
            _object("feature_library", make_spatial(a, q, f, True), result)
        elif operation == SINDY_FN_COEFFICIENTS:
            _coefficients(a, q, result)
        else:
            raise Error("RuntimeError: mojolearn sindy entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
