# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.odr behind the C interface: the table "mojolearn.odr.functions.v1" (core/schema/functions/odr.json), scipy.odr's interface.

  1 odr              the fit of a model to arrays
  2 odr_vjp          the gradient, in the data, of a number whose gradient in the fit's beta and delta is given
  3 make_data        a Data as one array                       4 make_real_data   the same by standard deviations or covariances
  5 make_model       a Model as one array                      6 the ready models (I_READY)
  7 the model, or a derivative of it (I_WHICH), at beta and x  8 a Data's weights (I_WHICH: 0 we, 1 wd)
  9 run_odr          the fit of a Model to a Data             10 restart_odr      the same with more iterations
 11 set_job          job's digits

A model is a UserObjective over a saved mojolearn.ops program, never a function of the caller's language.

THE REQUEST (ODR_FN_ADDRESSES, _INTS, _FLOATS): odr/admit.mojo names every word. Arrays are float32 but work, the last run's work and polynomial's powers (float64) and the
two packed objects (uint32). Array k: address k, its rank int k, its extents from int 16 + 8 k, its dtype word int 144 + k.

The fit is in float64 on every column (odr/solve.mojo); the answers of the data's size are float32, and of a call that was lent an array they stay
on the device. Python-free; no state; each function of this file once per call."""
from core.d64_words import dsqrt64, dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import field_f64, field_i64
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_singles, f5_text_field,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_U32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from odr.admit import (
    A_ARGS, A_BETA0, A_DATA, A_GRAD_BETA, A_GRAD_DELTA, A_MODEL, A_SCLD, A_X, F_ORDER, I_FULL, I_JOB, I_JOB_GIVEN, I_POWERS,
    I_POWERS_COUNT, I_READY, I_SET, I_WHICH, admit_data, admit_fix, admit_job, admit_model, admit_problem, admit_programs, admit_restart,
    odr_doubles, odr_shape, odr_there,
)
from odr.asked import OdrAskedDevice, OdrAskedHost
from odr.column import OdrColumn
from odr.device import OdrDevice
from odr.host_run import OdrHost
from odr.packed import OdrData, OdrModel, data_of, model_of, ready_parameters
from odr.solve import OdrProblem, OdrRun
from odr.words import (
    OC_MATRIX, OC_WEIGHT, ODR_NOT_FULL_RANK, OH_F, OH_LE, OH_V, RM_POLYNOMIAL, RM_PROGRAM, WF_DIAGONAL, WF_DIAGONALS, WF_MATRICES, WF_MATRIX,
    WF_NONE, WF_POINTS, WR_LEN, weight_each, weight_words,
)
from optimize.quad_words import QuadArgs

comptime ODR_FN_ABI = "mojolearn.odr.functions.v1"
comptime ODR_FN_FIT = 1
comptime ODR_FN_VJP = 2
comptime ODR_FN_DATA = 3
comptime ODR_FN_REAL_DATA = 4
comptime ODR_FN_MODEL = 5
comptime ODR_FN_READY = 6
comptime ODR_FN_VALUES = 7
comptime ODR_FN_WEIGHTS = 8
comptime ODR_FN_RUN = 9
comptime ODR_FN_RESTART = 10
comptime ODR_FN_JOB = 11
comptime ODR_FN_OPERATION_COUNT = 12  # one past the highest code
comptime ODR_FN_OPERATIONS = "1 odr -;2 odr_vjp -;3 make_data -;4 make_real_data -;5 make_model -;6 ready_model -;7 model_values -;8 data_weights -;9 run_odr -;10 restart_odr -;11 set_job -"
comptime ODR_FN_ADDRESSES = 16
comptime ODR_FN_INTS = 181
comptime ODR_FN_FLOATS = 4

comptime _MOST_POWERS = 64
#: of run_odr and restart_odr, whose y is in their Data and has no rank here: 1 for a caller that keeps the answers of the data's
#: size on the device (the schema's "device_answers")
comptime _I_KEEP = 1


def _put(name: String, values: List[Float64], shape: List[Int]) raises -> ResultArray:
    """A float32 field."""
    var field = f5_field(name, MEMBER_F32, shape, False)
    var singles = List[Float32](capacity=len(values))
    for k in range(len(values)):  # PACK: the parameters' numbers
        singles.append(Float32(values[k]))
    f5_fill(field, singles)
    return field^


def _packed(name: String, words: List[UInt32]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_U32, List[Int](length=1, fill=len(words)), False)
    f5_fill(field, words)
    return field^


struct _Places(Movable):
    """The answers of the data's size: a field of the RESULT each, or device words of the call's."""

    var made: LentAnswers
    var fields: List[ResultArray]
    var at: List[Int]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()
        self.at = List[Int]()

    def add(mut self, name: String, shape: List[Int], stays: Bool, dtype: Int = MEMBER_F32) raises:
        """One more, of a call whose answers stay on the device or not."""
        if stays:
            var bytes = (8 if dtype == MEMBER_F64 else 4) * f5_count(shape)
            self.at.append(self.made.make(name.copy(), dtype, shape, bytes, len(self.fields)))
            return
        var field = f5_field(name, dtype, shape, False)
        self.at.append(f5_addr(field))
        self.fields.append(field^)

    def hand(mut self) -> List[ResultArray]:
        """All of them: the first fields of the RESULT, moved (a RESULT's fields are read by their names)."""
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        return own^


# ---------------------------------------------------------------- a fit


def _fit_on[C: OdrColumn](mut run: OdrRun, full: Bool, mut places: _Places, mut variances: List[Float64], where: String) raises -> List[Float64]:
    """The fit on column C: beta; the variances' matrix; and, `full`, the arrays of the data's size where `places` says."""
    var plans = List[UInt64]()
    var singles = List[Float32]()
    swap(plans, run.g.plans)
    swap(singles, run.g.singles)
    var c = C(plans^, singles^, run.total)
    run.open(c, where)
    if full and run.g.fcn_error == 0.0:  # (no ndigit was given, and the answer says it)
        run.measure(c)
    run.minimize(c, where)
    if run.g.variance != 2:
        variances = run.variances(c)
    var beta = List[Float64](capacity=run.g.p)
    var words = c.take(run.beta, run.g.p)
    for k in range(run.g.p):  # small-loop(the parameters)
        beta.append(dv(words[k]))
    if full:
        var n = run.g.data.n
        var m = run.g.data.m
        run.answered(c)
        var there = places.made.there
        c.give(run.delta, m, n, places.at[0], there)
        c.give(run.eps, run.g.data.q, n, places.at[1], there)
        c.give(run.plus, m, n, places.at[2], there)
        c.give(run.plus + n * m, run.g.data.q, n, places.at[3], there)
        # `work` (odr/words.mojo WR_*)
        words.append(dw(run.radius))
        words.append(dw(run.alpha))
        words.append(dw(run.penalty if run.g.implicit else 0.0))
        words.append(dw(Float64(run.iterations)))
        c.put(run.state, words^)
        c.give_words(run.delta, m, n, places.at[4], there)
        c.give_words(run.state, 1, run.g.p + WR_LEN, places.at[4] + 8 * n * m, there)
    c.finish()
    return beta^


def _reasons(info: Int) -> List[String]:
    """scipy.odr's words of info."""
    var reasons = List[String]()
    if info >= ODR_NOT_FULL_RANK:
        reasons.append("Problem is not full rank at solution")
    var ended = info % 10
    if ended == 1:
        reasons.append("Sum of squares convergence")
    elif ended == 2:
        reasons.append("Parameter convergence")
    elif ended == 3:
        reasons.append("Both sum of squares and parameter convergence")
    else:
        reasons.append("Iteration limit reached")
    return reasons^


def _fit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, packed: Bool, restarts: Bool, full: Bool, result: Int) raises:
    """odr, run_odr and restart_odr."""
    var g = admit_problem(a, q, f, where, packed)
    if restarts:
        admit_restart(a, q, g, where)
    var p = g.p
    var x_shape = g.data.x_shape()
    var y_shape = g.data.y_shape()
    var there = g.data.x_there or g.data.y_there or g.data.we_there or g.data.wd_there or g.args_there or g.work_there
    if packed:  # (a Data and a Model are host words: a session on a device says that it keeps the answers)
        there = there or q[unsafe_offset=_I_KEEP] != 0
    var places = _Places(there)
    if full:
        places.add("delta", x_shape, there)
        places.add("eps", y_shape, there)
        places.add("xplus", x_shape, there)
        places.add("y", y_shape, there)
        places.add("work", List[Int](length=1, fill=g.data.m * g.data.n + p + WR_LEN), there, MEMBER_F64)
    var run = OdrRun(g^, False)
    var variances = List[Float64](length=p * p + 1, fill=0.0)
    var beta: List[Float64]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if run.g.asks:
            beta = _fit_on[OdrAskedHost](run, full, places, variances, where)
        else:
            beta = _fit_on[OdrHost](run, full, places, variances, where)
    else:
        if run.g.asks:
            beta = _fit_on[OdrAskedDevice](run, full, places, variances, where)
        else:
            beta = _fit_on[OdrDevice](run, full, places, variances, where)
    # the residual variance: the sum of squares over the degrees of freedom, the observations less the parameters they determine
    var freedom = run.observed - (run.free_parameters() - run.undetermined)
    var spread = run.sum / Float64(freedom) if freedom > 0 else run.sum
    var deviations = List[Float64](capacity=p)
    for k in range(p):  # small-loop(the parameters)
        deviations.append(dsqrt64(variances[k * p + k] * spread))
    var condition = variances.pop()
    var square: List[Int] = [p, p]
    var fields = places.hand()
    fields.append(_put("beta", beta, List[Int](length=1, fill=p)))
    fields.append(_put("sd_beta", deviations, List[Int](length=1, fill=p)))
    fields.append(_put("cov_beta", variances, square))
    if full:
        fields.append(field_f64("res_var", spread))
        fields.append(field_f64("sum_square", run.sum))
        fields.append(field_f64("sum_square_delta", run.near))
        fields.append(field_f64("sum_square_eps", run.far))
        fields.append(field_f64("inv_condnum", condition))
        fields.append(field_f64("rel_error", run.g.fcn_error))
        fields.append(field_i64("info", run.info))
        fields.append(f5_text_field("stopreason", _reasons(run.info), 1))
    f5_mint(fields^, result)


# ---------------------------------------------------------------- its gradient


def _weight_shape(form: Int, k: Int, n: Int) -> List[Int]:
    """The shape a weight of `form` was given in."""
    if form == WF_DIAGONAL:
        return [k]
    if form == WF_POINTS:
        return [n]
    if form == WF_MATRIX:
        return [k, k]
    if form == WF_DIAGONALS:
        return [k, n]
    if form == WF_MATRICES:
        return [k, k, n]
    return List[Int]()


def _give_weight[C: OdrColumn](mut c: C, at: Int, form: Int, k: Int, n: Int, address: Int, there: Bool) raises:
    """A weight's numbers, an observation's together where each has its own, in the shape it was given in."""
    if weight_each(form):
        c.give(at, weight_words(form, k, n) // n, n, address, there)
    else:
        c.give(at, 1, weight_words(form, k, n), address, there)


def _pull_on[C: OdrColumn](mut run: OdrRun, given: List[Float64], delta_at: Int, delta_there: Bool, places: _Places, where: String) raises:
    var plans = List[UInt64]()
    var singles = List[Float32]()
    swap(plans, run.g.plans)
    swap(singles, run.g.singles)
    var c = C(plans^, singles^, run.total)
    run.open(c, where)
    run.minimize(c, where)
    if not run.pulled(c, given, delta_at, delta_there):
        c.finish()
        raise Error("ValueError: " + where + ": the fit is not a strict minimum at the solution (a parameter the data does not determine, or an "
                    + "iteration limit reached first), so it has no derivative there")
    var n = run.g.data.n
    var m = run.g.data.m
    var q = run.g.data.q
    var there = places.made.there
    c.give(run.grads, m, n, places.at[0], there)
    c.give(run.grads + n * m, q, n, places.at[1], there)
    if run.g.nargs > 0:
        c.give(run.args_grad(), 1, run.g.nargs, places.at[2], there)
    if run.g.data.we != WF_NONE:
        _give_weight(c, run.we_grad(), run.g.data.we, q, n, places.at[3], there)
    if run.g.data.wd != WF_NONE:
        _give_weight(c, run.wd_grad(), run.g.data.wd, m, n, places.at[4], there)
    c.finish()


def _vjp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """odr_vjp: the fit again, then the adjoint of its equations."""
    var where = String("mojolearn.odr.odr_vjp")
    if a[unsafe_offset=A_GRAD_BETA] == 0:
        raise Error("TypeError: " + where + ": grad_beta is required")
    var g = admit_problem(a, q, f, where, False, True)
    var p = g.p
    var given_shape = odr_shape(q, A_GRAD_BETA)
    if len(given_shape) != 1 or given_shape[0] != p:
        raise Error("ValueError: " + where + ": grad_beta has the shape of beta, (" + String(p) + ",), got " + f5_shape_text(given_shape))
    var given = odr_doubles(a, q, A_GRAD_BETA)
    var x_shape = g.data.x_shape()
    var delta_at = a[unsafe_offset=A_GRAD_DELTA]
    var delta_there = odr_there(a, q, A_GRAD_DELTA)
    if delta_at != 0 and f5_shape_text(odr_shape(q, A_GRAD_DELTA)) != f5_shape_text(x_shape):
        raise Error("ValueError: " + where + ": grad_delta has the shape of x, " + f5_shape_text(x_shape) + ", got "
                    + f5_shape_text(odr_shape(q, A_GRAD_DELTA)))
    var there = (g.data.x_there or g.data.y_there or g.data.we_there or g.data.wd_there or g.args_there or delta_there
                 or odr_there(a, q, A_GRAD_BETA))
    var implicit = g.data.implicit
    var places = _Places(there)
    places.add("grad_x", x_shape, there)
    if implicit:
        places.at.append(0)
    else:
        places.add("grad_y", g.data.y_shape(), there)
    if g.nargs > 0:
        places.add("grad_extra_args", odr_shape(q, A_ARGS), there)
    else:
        places.at.append(0)
    if g.data.we != WF_NONE:
        places.add("grad_we", _weight_shape(g.data.we, g.data.q, g.data.n), there)
    else:
        places.at.append(0)
    if g.data.wd != WF_NONE:
        places.add("grad_wd", _weight_shape(g.data.wd, g.data.m, g.data.n), there)
    else:
        places.at.append(0)
    var run = OdrRun(g^, True)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if run.g.asks:
            _pull_on[OdrAskedHost](run, given, delta_at, delta_there, places, where)
        else:
            _pull_on[OdrHost](run, given, delta_at, delta_there, places, where)
    else:
        if run.g.asks:
            _pull_on[OdrAskedDevice](run, given, delta_at, delta_there, places, where)
        else:
            _pull_on[OdrDevice](run, given, delta_at, delta_there, places, where)
    var fields = places.hand()
    f5_mint(fields^, result)


# ---------------------------------------------------------------- the objects


def _data(a: F5IntPtr, q: F5IntPtr, real: Bool, result: Int) raises:
    """make_data and make_real_data: the array, and x and y as they were taken."""
    var where = String("mojolearn.odr.RealData") if real else String("mojolearn.odr.Data")
    var data = admit_data(a, q, where, real)
    admit_fix(a, q, data, "fix", where)
    var fields = List[ResultArray]()
    fields.append(_packed("data", data.packed()))
    for k in range(2):  # small-loop(x, then y)
        var shape = odr_shape(q, A_X + k)
        var field = f5_field(String("x") if k == 0 else String("y"), MEMBER_F32, shape, False)
        var words = List[Float32]()
        words.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=A_X + k]), length=f5_count(shape)))
        f5_fill(field, words)
        fields.append(field^)
    f5_mint(fields^, result)


def _model(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """make_model."""
    var model = admit_model(a, q, "mojolearn.odr.Model")
    if a[unsafe_offset=A_ARGS] != 0:
        var words = f5_singles(a[unsafe_offset=A_ARGS])
        for k in range(f5_count(odr_shape(q, A_ARGS))):  # small-loop(args' numbers)
            model.args.append(words[unsafe_offset=k])
    var fields = List[ResultArray]()
    fields.append(_packed("model", model.packed()))
    f5_mint(fields^, result)


def _ready(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The ready models."""
    var model = OdrModel(q[unsafe_offset=I_READY])
    if model.ready == RM_POLYNOMIAL:
        var where = String("mojolearn.odr.polynomial")
        if q[unsafe_offset=I_POWERS] == 1:
            var order = f[unsafe_offset=F_ORDER]
            if not (order >= 1.0) or not (order <= Float64(_MOST_POWERS)) or Float64(Int(order)) != order:
                raise Error("ValueError: " + where + ": order must be a whole number from 1 to 64, or a list of the powers, got " + String(order))
            for k in range(Int(order)):  # small-loop(the powers)
                model.powers.append(Float32(k + 1))
        else:
            var count = q[unsafe_offset=I_POWERS_COUNT]
            if count < 1 or count > _MOST_POWERS:
                raise Error("ValueError: " + where + ": order must hold from 1 to 64 powers, got " + String(count))
            for k in range(count):  # small-loop(the powers)
                var power = f5_floats(a[unsafe_offset=A_SCLD])[unsafe_offset=k]
                if not (abs(power) <= 1024.0):
                    raise Error("ValueError: " + where + ": a power must be a number of size at most 1024, got " + String(power))
                model.powers.append(Float32(power))
    var fields = List[ResultArray]()
    fields.append(_packed("model", model.packed()))
    f5_mint(fields^, result)


def _values_on[C: OdrColumn](mut run: OdrRun, which: Int, address: Int, there: Bool, where: String) raises:
    var plans = List[UInt64]()
    var singles = List[Float32]()
    swap(plans, run.g.plans)
    swap(singles, run.g.singles)
    var c = C(plans^, singles^, run.total)
    run.open(c, where)
    var n = run.g.data.n
    var q = run.g.data.q
    if which == 0:
        run.values(c, 0, run.beta, run.delta, run.eps, q, False)
        c.give(run.eps, q, n, address, there)
    else:
        run.slopes(c)
        if which == 1:
            c.give(run.at(OH_F), q * run.g.p, n, address, there)
        else:
            c.give(run.at(OH_V), q * run.g.data.m, n, address, there)
    c.finish()


def _values(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The model of a Model array at beta and x, or its derivative in one of them."""
    var which = q[unsafe_offset=I_WHICH]
    var where = String("mojolearn.odr.Model")
    if a[unsafe_offset=A_BETA0] == 0 or a[unsafe_offset=A_X] == 0:
        raise Error("TypeError: " + where + ": beta and x are required")
    var model = model_of(a[unsafe_offset=A_MODEL], f5_count(odr_shape(q, A_MODEL)), where)
    var data = OdrData()
    var shape = odr_shape(q, A_X)
    if (len(shape) != 1 and len(shape) != 2) or f5_count(shape) < 1:
        raise Error("ValueError: " + where + ": x must be (n,), or (m, n) with a row for each of its m variables, got shape " + f5_shape_text(shape))
    data.x_rank = len(shape)
    data.n = shape[len(shape) - 1]
    data.m = shape[0] if len(shape) == 2 else 1
    data.x_at = a[unsafe_offset=A_X]
    data.x_there = odr_there(a, q, A_X)
    data.implicit = True  # (no responses are read)
    var at_beta = odr_shape(q, A_BETA0)
    if len(at_beta) != 1 or at_beta[0] < 1:
        raise Error("ValueError: " + where + ": beta must be the parameters, (p,), got shape " + f5_shape_text(at_beta))
    var g = OdrProblem(data^)
    g.p = at_beta[0]
    if model.ready != RM_PROGRAM and g.p != ready_parameters(model.ready, g.data.m, len(model.powers)):
        raise Error("ValueError: " + where + ": beta holds " + String(g.p) + " numbers; this model has "
                    + String(ready_parameters(model.ready, g.data.m, len(model.powers))) + " parameters")
    g.beta0 = odr_doubles(a, q, A_BETA0)
    g.held = List[Bool](length=g.p, fill=False)
    g.nargs = len(model.args)
    g.args = model.args.copy()
    g.given = True
    g.scale_delta = 1  # (no step is taken: no scale is worked out)
    admit_programs(g, model^, 0, where, which != 0)
    var answer = List[Int]()  # (q, p, n) or (q, m, n), an axis of one response or of a one-dimensional x left out
    if g.data.q > 1:
        answer.append(g.data.q)
    if which == 1:
        answer.append(g.p)
    elif which == 2 and g.data.x_rank == 2:
        answer.append(g.data.m)
    answer.append(g.data.n)
    var places = _Places(g.data.x_there)
    places.add("values", answer, g.data.x_there)
    var run = OdrRun(g^, False)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if run.g.asks:
            _values_on[OdrAskedHost](run, which, places.at[0], places.made.there, where)
        else:
            _values_on[OdrHost](run, which, places.at[0], places.made.there, where)
    else:
        if run.g.asks:
            _values_on[OdrAskedDevice](run, which, places.at[0], places.made.there, where)
        else:
            _values_on[OdrDevice](run, which, places.at[0], places.made.there, where)
    var fields = places.hand()
    f5_mint(fields^, result)


def _weights_on[C: OdrColumn](run: OdrRun, form: Int, kind: Int, address: Int, there: Int, where: String) raises:
    """The weight's matrices out of its factors: `there` its numbers, `address` the answer."""
    var c = C(List[UInt64](), List[Float32](), run.total)
    c.put(0, run.head.copy())
    var k = run.g.data.q
    var n = run.g.data.n
    c.load(run.we_given, there, 1, weight_words(form, k, n), False)
    var units = n if weight_each(form) else 1
    c.run[OC_WEIGHT](units, k * k, 0, 8 * k * k * (k + 1), QuadArgs(i0=run.we_given, i1=run.at(OH_LE), i2=form, i3=kind, i4=k, i5=n))
    var diagonal = form != WF_MATRIX and form != WF_MATRICES
    c.run[OC_MATRIX](units, 0, 0, 2 * k * k * k, QuadArgs(i0=run.at(OH_LE), i1=run.at(OH_F), i2=k, i3=1 if diagonal else 0))
    _give_weight(c, run.at(OH_F), form, k, n, address, False)
    c.finish()


def _weights(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """A Data's we or wd as weights: what it was given, or what its standard deviations or covariances make. 1 where none was."""
    var where = String("mojolearn.odr.Data")
    var data = data_of(a[unsafe_offset=A_DATA], f5_count(odr_shape(q, A_DATA)), where)
    var of_x = q[unsafe_offset=I_WHICH] == 1
    var form = data.wd if of_x else data.we
    var kind = data.wd_kind if of_x else data.we_kind
    var there = data.wd_at if of_x else data.we_at
    var k = data.m if of_x else data.q
    var n = data.n
    var fields = List[ResultArray]()
    var field = f5_field("weights", MEMBER_F32, _weight_shape(form, k, n), False)
    if form == WF_NONE:
        f5_fill(field, List[Float32](length=1, fill=Float32(1)))
    else:
        # a column of the one weight: its numbers and factors where a fit has the response's, its matrices in the Jacobian's place
        var one = OdrData()
        one.n = n
        one.q = k
        one.we = form
        one.implicit = True
        var g = OdrProblem(one^)
        g.p = k
        var run = OdrRun(g^, False)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _weights_on[OdrHost](run, form, kind, f5_addr(field), there, where)
        else:
            _weights_on[OdrDevice](run, form, kind, f5_addr(field), there, where)
    fields.append(field^)
    f5_mint(fields^, result)


def _job(q: F5IntPtr, result: Int) raises:
    """set_job: job with the digits given put in."""
    var where = String("mojolearn.odr.set_job")
    var digits = admit_job(q[unsafe_offset=I_JOB] if q[unsafe_offset=I_JOB_GIVEN] != 0 else 0, where)
    var job = 0
    var place = 1
    for k in range(5):  # small-loop(the digits)
        var v = q[unsafe_offset=I_SET + k]
        if v > 9:
            v = -2
        job += place * (digits[k] if v == -1 else (v if v >= 0 else 9))
        place *= 10
    _ = admit_job(job, where)
    var fields = List[ResultArray]()
    fields.append(field_i64("job", job))
    f5_mint(fields^, result)


def odr_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.odr.functions.v1" (module note)."""
    try:
        if na != ODR_FN_ADDRESSES or np != ODR_FN_INTS or nf != ODR_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn odr entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == ODR_FN_FIT:
            _fit(a, q, f, "mojolearn.odr.odr", False, False, q[unsafe_offset=I_FULL] != 0, result)
        elif operation == ODR_FN_VJP:
            _vjp(a, q, f, result)
        elif operation == ODR_FN_DATA:
            _data(a, q, False, result)
        elif operation == ODR_FN_REAL_DATA:
            _data(a, q, True, result)
        elif operation == ODR_FN_MODEL:
            _model(a, q, result)
        elif operation == ODR_FN_READY:
            _ready(a, q, f, result)
        elif operation == ODR_FN_VALUES:
            _values(a, q, result)
        elif operation == ODR_FN_WEIGHTS:
            _weights(a, q, result)
        elif operation == ODR_FN_RUN:
            _fit(a, q, f, "mojolearn.odr.ODR", True, False, True, result)
        elif operation == ODR_FN_RESTART:
            _fit(a, q, f, "mojolearn.odr.ODR", True, True, True, result)
        elif operation == ODR_FN_JOB:
            _job(q, result)
        else:
            raise Error("RuntimeError: mojolearn odr entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
