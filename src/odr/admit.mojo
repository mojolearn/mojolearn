# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A CALL OF mojolearn.odr ASKS, read and checked once a call: the request's words (odr/odr_fn_entry.mojo states them), the data out of the
arrays or of a packed Data, the model out of its programs or of a packed Model, and the settings, in the problem the driver solves
(odr/solve.mojo `OdrProblem`). Host; no state."""
from autograd.program_literals import ProgramLiterals
from checks.numerics import _nd_inf
from core.d64_words import dpow, dsqrt64, dv, dw
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_home, lent_marks
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_lent, f5_rank_shape, f5_shape_text, f5_singles
from core.host_finite_scan import host_all_finite_f32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from odr.observation import odr_observed
from odr.packed import OdrData, OdrModel, data_of, model_of, ready_parameters, ready_plan, weight_form
from odr.solve import ODR_PENALTY, ODR_UNIT, OdrProblem
from odr.words import (
    RM_PROGRAM, WF_DIAGONAL, WF_MATRICES, WF_MATRIX, WF_NONE, WF_NUMBER, WK_COVARIANCE, WK_DEVIATION, WK_WEIGHT, WR_ALPHA, WR_ITERATIONS, WR_LEN,
    WR_PENALTY, WR_RADIUS,
)
from odr.adjoint_cells import adjoint_asks
from odr.cells import odr_quotients_most
from optimize.points_asked_cells import PA_LEAST_TOL, PA_UNIT
from optimize.points_asked_plan import points_is_asked, points_one, points_plan, points_remade, points_weighed
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

# ---- the request
comptime A_X = 0
comptime A_Y = 1
comptime A_WE = 2          # sy of a RealData
comptime A_WD = 3          # sx
comptime A_BETA0 = 4       # covy of a RealData
comptime A_DELTA0 = 5      # covx
comptime A_IFIXB = 6
comptime A_IFIXX = 7       # fix of a Data
comptime A_SCLB = 8
comptime A_SCLD = 9        # polynomial's powers
comptime A_WORK = 10
comptime A_ARGS = 11
comptime A_GRAD_BETA = 12  # of odr_vjp; of a fit stpb
comptime A_GRAD_DELTA = 13 # of odr_vjp; of a fit stpd
comptime A_DATA = 14
comptime A_MODEL = 15
comptime A_STPB = A_GRAD_BETA
comptime A_STPD = A_GRAD_DELTA
comptime A_LAST_WORK = A_X  # of restart_odr, whose x is in its Data: what the last run answered as work
comptime I_EXTENTS = 16
comptime I_DTYPE = 144
comptime I_FCN = 160       # the programs' handles, 0: none
comptime I_JOB_GIVEN = 163
comptime I_JOB = 164
comptime I_MAXIT = 165     # -1: none
comptime I_FULL = 166
comptime I_ITER = 167
comptime I_READY = 168
comptime I_WHICH = 169
comptime I_IMPLICIT = 170
comptime I_POWERS = 171    # 1: one number, 2: an array of I_POWERS_COUNT
comptime I_POWERS_COUNT = 172
comptime I_SET = 173       # set_job's five words, -1: none
comptime I_NDIGIT = I_SET  # of a fit: -1 none
comptime I_TAUFAC = 178   # whether the three numbers are given
comptime I_SSTOL = 179
comptime I_PARTOL = 180
comptime F_TAUFAC = 0
comptime F_SSTOL = 1
comptime F_PARTOL = 2
comptime F_ORDER = 3

#: ODRPACK's defaults for float64: its rounding unit to the powers 1/2, 2/3 and, of an implicit model, 1/3
comptime _SSTOL = Float64(1.4901161193847656e-08)
comptime _PARTOL = Float64(3.666852862501036e-11)
comptime _PARTOL_IMPLICIT = Float64(6.055454452393343e-06)
#: the same rule (the unit to the powers 1/2 and 2/3) by float32's unit, of a model whose values are float32 numbers
comptime _SSTOL_SINGLE = Float64(3.4526698300124393e-04)
comptime _PARTOL_SINGLE = Float64(2.42218178095e-05)
comptime ODR_MAXIT = 50
comptime ODR_MAXIT_IMPLICIT = 100  # (of a restart too; SciPy's page says 50, ODRPACK's program takes 100)
comptime ODR_MORE = 10
comptime _MOST_ITERATIONS = 16777216
comptime _MOST = 2147483647


def odr_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def odr_there(a: F5IntPtr, q: F5IntPtr, k: Int) -> Bool:
    return a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])


def _finite(address: Int, count: Int, there: Bool, what: String, where: String) raises:
    var fine: Bool
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        fine = host_all_finite_f32(f5_singles(address), count)
    else:
        if there:
            fine = (lent_marks(sequence_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
        else:
            fine = host_all_finite_f32(f5_singles(address), count)
    if not fine:
        raise Error("ValueError: " + where + ": " + what + " must hold finite numbers")


def _whole_y(address: Int, there: Bool, where: String) raises -> Int:
    """y given as one number: the count of an implicit model's equations."""
    var v = lent_home(address, 1)[0] if there else f5_singles(address)[unsafe_offset=0]
    if not (v >= Float32(1)) or not (v <= Float32(16777216)) or Float32(Int(v)) != v:
        raise Error("ValueError: " + where + ": y must be the responses, (n,) or (q, n), or, for an implicit model, the whole number q of its "
                    + "equations an observation, got " + String(v))
    return Int(v)


def _weight_of(a: F5IntPtr, q: F5IntPtr, k: Int, size: Int, n: Int, name: String, axis: String, where: String) raises -> Int:
    if a[unsafe_offset=k] == 0:
        return WF_NONE
    return weight_form(odr_shape(q, k), size, n, name, axis, where)


def admit_fix(a: F5IntPtr, q: F5IntPtr, mut data: OdrData, name: String, where: String) raises:
    """fix, or ifixx: which numbers of x are exact."""
    if a[unsafe_offset=A_IFIXX] == 0:
        return
    var shape = odr_shape(q, A_IFIXX)
    if len(shape) == 1 and shape[0] == data.m:
        data.fix = 1
    elif f5_shape_text(shape) == f5_shape_text(data.x_shape()):
        data.fix = 2
    else:
        raise Error("ValueError: " + where + ": " + name + " must have the shape of x, " + f5_shape_text(data.x_shape()) + ", or be (" + String(data.m)
                    + ",), got " + f5_shape_text(shape))
    data.fix_at = a[unsafe_offset=A_IFIXX]


def admit_data(a: F5IntPtr, q: F5IntPtr, where: String, real: Bool = False) raises -> OdrData:
    """x, y and their weights (`real`: their standard deviations or covariances)."""
    if a[unsafe_offset=A_X] == 0 or a[unsafe_offset=A_Y] == 0:
        raise Error("TypeError: " + where + ": x and y are required")
    var data = OdrData()
    var shape = odr_shape(q, A_X)
    if len(shape) != 1 and len(shape) != 2:
        raise Error("ValueError: " + where + ": x must be (n,), or (m, n) with a row for each of its m variables, got shape " + f5_shape_text(shape))
    data.x_rank = len(shape)
    data.n = shape[len(shape) - 1]
    data.m = shape[0] if len(shape) == 2 else 1
    if data.n < 1 or data.m < 1 or data.n > _MOST:
        raise Error("ValueError: " + where + ": x holds no observation, or more than 2147483647")
    data.x_at = a[unsafe_offset=A_X]
    data.x_there = odr_there(a, q, A_X)
    _finite(data.x_at, data.m * data.n, data.x_there, "x", where)
    var response = odr_shape(q, A_Y)
    data.y_there = odr_there(a, q, A_Y)
    if len(response) == 0:
        data.implicit = True
        data.q = _whole_y(a[unsafe_offset=A_Y], data.y_there, where)
        data.y_rank = 0
        data.y_there = False
    else:
        if len(response) > 2 or response[len(response) - 1] != data.n or response[0] < 1:
            raise Error("ValueError: " + where + ": y must hold a number, or a column of q, for each of the " + String(data.n)
                        + " observations of x: (n,) or (q, n), got shape " + f5_shape_text(response))
        data.y_rank = len(response)
        data.q = response[0] if len(response) == 2 else 1
        data.y_at = a[unsafe_offset=A_Y]
        _finite(data.y_at, data.q * data.n, data.y_there, "y", where)
    data.we = _weight_of(a, q, A_WE, data.q, data.n, String("sy") if real else String("we"), "q", where)
    data.wd = _weight_of(a, q, A_WD, data.m, data.n, String("sx") if real else String("wd"), "m", where)
    data.we_at = a[unsafe_offset=A_WE]
    data.wd_at = a[unsafe_offset=A_WD]
    data.we_there = odr_there(a, q, A_WE)
    data.wd_there = odr_there(a, q, A_WD)
    if real:
        _deviations(a, q, data, where)
    return data^


def _deviations(a: F5IntPtr, q: F5IntPtr, mut data: OdrData, where: String) raises:
    """RealData's sx, sy, covx and covy as forms and kinds."""
    data.we_kind = WK_DEVIATION
    data.wd_kind = WK_DEVIATION
    if data.we == WF_MATRIX and data.q == 1:
        data.we = WF_DIAGONAL  # (one row of one number)
    if data.wd == WF_MATRIX and data.m == 1:
        data.wd = WF_DIAGONAL
    if data.we == WF_MATRIX or data.we == WF_MATRICES or data.wd == WF_MATRIX or data.wd == WF_MATRICES:
        raise Error("ValueError: " + where + ": sx and sy are standard deviations, one number each: give a covariance matrix as covx or covy")
    if a[unsafe_offset=A_BETA0] != 0:
        if data.we != WF_NONE:
            raise Error("ValueError: cannot set both sy and covy")
        data.we = _weight_of(a, q, A_BETA0, data.q, data.n, "covy", "q", where)
        data.we_kind = WK_COVARIANCE
        data.we_at = a[unsafe_offset=A_BETA0]
    if a[unsafe_offset=A_DELTA0] != 0:
        if data.wd != WF_NONE:
            raise Error("ValueError: cannot set both sx and covx")
        data.wd = _weight_of(a, q, A_DELTA0, data.m, data.n, "covx", "m", where)
        data.wd_kind = WK_COVARIANCE
        data.wd_at = a[unsafe_offset=A_DELTA0]
    if data.we == WF_NONE:
        data.we_kind = WK_WEIGHT
    if data.wd == WF_NONE:
        data.wd_kind = WK_WEIGHT


def admit_model(a: F5IntPtr, q: F5IntPtr, where: String) raises -> OdrModel:
    """fcn, fjacb and fjacd as programs. args stay in the request."""
    if q[unsafe_offset=I_FCN] == 0:
        raise Error("TypeError: " + where + ": give fcn, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of beta and x that "
                    + "answers the model at x")
    var names: List[String] = ["fcn", "fjacb", "fjacd"]
    var model = OdrModel()
    for k in range(3):  # small-loop(the three programs)
        var literals = ProgramLiterals()
        var plan = List[Float32]()
        if q[unsafe_offset=I_FCN + k] != 0:
            plan = points_plan(q[unsafe_offset=I_FCN + k], where, names[k] + " must be a mojolearn.optimize.UserObjective", literals, 1)
        model.program(plan^, literals)
    model.implicit = q[unsafe_offset=I_IMPLICIT] > 0
    return model^


def admit_programs(mut g: OdrProblem, var model: OdrModel, responses: Int, where: String, derives: Bool = True, pulls: Bool = False) raises:
    """The model's programs for one observation. `responses`: the numbers of one, 0 for what the program answers. `derives`: the call
    takes the model's derivatives; `pulls`: and its second ones (odr_vjp)."""
    var m = g.data.m
    var n = g.data.n
    if model.ready != RM_PROGRAM:
        var literals = ProgramLiterals()
        var made = odr_observed(ready_plan(model.ready, m, model.powers, where), literals, g.p, m, n, 0, where, "the ready model")
        if responses > 0 and responses != made.outputs:
            raise Error("ValueError: " + where + ": the ready model answers " + String(made.outputs) + " numbers for an observation; y has "
                        + String(responses))
        g.data.q = made.outputs
        g.program(made^)
        g.no_program()
        g.no_program()
        return
    var names: List[String] = ["fcn", "fjacb", "fjacd"]
    var weighed = List[Float32]()
    for k in range(3):  # small-loop(the three programs)
        if not model.given(k):
            g.no_program()
            continue
        var plan = model.plans[k].copy()
        if points_is_asked(plan):
            g.asks = True
            if k == 0:  # (the model's values are float32 numbers: their error is known, and `measure` would look for it between them)
                g.single = True
                g.fcn_error = max(g.fcn_error, PA_UNIT)
            plan = _asked_observation(plan, g, k == 0, derives and k == 0, where, names[k])
            if pulls and k == 0:
                weighed = points_weighed(plan, adjoint_asks(g.p, m))
        var made = odr_observed(plan^, model.literals[k], g.p, m, n, g.nargs, where, names[k])
        var wanted = responses
        var held = String("y has ")
        if k > 0:
            wanted = g.data.q * (g.p if k == 1 else m)
            held = String("the derivative in beta has ") if k == 1 else String("the derivative in x has ")
        if wanted > 0 and made.outputs != wanted:
            raise Error("ValueError: " + where + ": the program of " + names[k] + " answers " + String(made.outputs)
                        + " numbers for an observation; " + held + String(wanted))
        if k == 0:
            g.data.q = made.outputs
        g.program(made^)
    if len(weighed) > 0:
        g.weigh(um_widen_plan(weighed, ProgramLiterals()), um_plan_header(weighed, UH_SLOTS))


def _asked_observation(plan: List[Float32], g: OdrProblem, model: Bool, derived: Bool, where: String, name: String) raises -> List[Float32]:
    """The asking plan of one observation of a program that calls functions of the library (optimize/points_asked_plan.mojo), which was
    saved over one or, SciPy's form, over all of them. `model`: it is fcn, whose differences a fit may take; `derived`: or whose own
    derivative. A step of differences that float32 values cannot show is refused."""
    var n = g.data.n
    var m = g.data.m
    var d = um_plan_header(plan, UH_D)
    var evaluations = 1  # (a unit's words are sized by it: the differences' only where a fit takes them)
    if model and (len(g.step_beta) > 0 or g.step_delta != 0):
        evaluations = odr_quotients_most(g.p, m)
        var least = g.step_delta_number if g.step_delta == 1 else 1.0
        for k in range(len(g.step_beta)):  # small-loop(the parameters)
            least = min(least, g.step_beta[k])
        if least < PA_LEAST_TOL:
            raise Error("ValueError: " + where + ": the program of fcn calls functions of the library, whose answers are float32 numbers: a "
                        + "step of " + String(least) + " of a number's size is lost in them. Give stpb and stpd of at least 2**-20 "
                        + "(9.5e-07) or an ndigit of at most 7, or none of them, for the program's own derivative")
    if d == g.p + m + g.nargs:
        return points_remade(plan, evaluations, derived)
    if n > 1 and m == 1 and d == g.p + n + g.nargs and um_plan_header(plan, UH_OUTN) == n:
        return points_one(plan, n, evaluations, where, name)
    raise Error("ValueError: " + where + ": the program of " + name + " calls functions of the library and takes " + String(d)
                + " numbers; save it over one observation (beta, then the " + String(m) + " numbers of its x, then extra_args': "
                + String(g.p + m + g.nargs) + ")" + (", or over all " + String(n) + " of a one-dimensional x" if m == 1 else ""))


def odr_doubles(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[Float64]:
    """Array k, a float32 number a parameter, in float64: the driver's own, brought home where the array lies on the device,
    counted (core/device_lent.mojo `lent_home`; lane w1433: it came home and no record said so)."""
    var count = f5_count(odr_shape(q, k))
    var values = List[Float64](capacity=count)
    if odr_there(a, q, k):
        var home = lent_home(a[unsafe_offset=k], count)
        for e in range(count):  # small-loop(the parameters)
            values.append(Float64(home[e]))
        return values^
    var given = f5_lent[DType.float32](a[unsafe_offset=k], count)
    for e in range(len(given)):  # small-loop(the parameters)
        values.append(Float64(given[e]))
    return values^


def _given(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, p: Int, where: String) raises:
    """Array k holds a number a parameter."""
    var shape = odr_shape(q, k)
    if len(shape) != 1 or shape[0] != p:
        raise Error("ValueError: " + where + ": " + name + " must hold a number for each of the " + String(p) + " parameters, got shape "
                    + f5_shape_text(shape))


def _tolerance(q: F5IntPtr, f: F5FloatPtr, given: Int, at: Int, default: Float64) -> Float64:
    """ODRPACK's rule: a value not in (0, 1) asks for the default."""
    var v = f[unsafe_offset=at]
    if q[unsafe_offset=given] == 0 or not (v > 0.0) or not (v < 1.0):
        return default
    return v


def _single_tolerance(q: F5IntPtr, f: F5FloatPtr, given: Int, at: Int, default: Float64, name: String, where: String) raises -> Float64:
    """`_tolerance` of a fit whose model calls functions of the library."""
    var v = _tolerance(q, f, given, at, default)
    if v < PA_LEAST_TOL:
        raise Error("ValueError: " + where + ": a program of the model calls functions of the library, whose answers are float32 numbers: "
                    + name + " must be at least 2**-20 (9.5e-07), got " + String(v))
    return v


def admit_job(job: Int, where: String) raises -> List[Int]:
    """The five digits of job: fit_type, deriv, var_calc, del_init, restart."""
    var digits = List[Int]()
    var rest = job
    for _ in range(5):  # small-loop(the digits)
        digits.append(rest % 10)
        rest //= 10
    if job < 0 or rest != 0 or digits[0] > 2 or digits[1] > 3 or digits[2] > 2 or digits[3] > 1 or digits[4] > 1:
        raise Error("ValueError: " + where + ": job is five digits, restart (0, 1), del_init (0, 1), var_calc (0 to 2), deriv (0 to 3) and fit_type "
                    + "(0 to 2), got " + String(job))
    return digits^


def _parameters(a: F5IntPtr, q: F5IntPtr, model: OdrModel, mut g: OdrProblem, where: String) raises:
    """beta0, ifixb and sclb."""
    if a[unsafe_offset=A_BETA0] != 0:
        var shape = odr_shape(q, A_BETA0)
        if len(shape) != 1 or shape[0] < 1:
            raise Error("ValueError: " + where + ": beta0 must be the parameters' start, (p,), got shape " + f5_shape_text(shape))
        g.beta0 = odr_doubles(a, q, A_BETA0)
        if model.ready != RM_PROGRAM and len(g.beta0) != ready_parameters(model.ready, g.data.m, len(model.powers)):
            raise Error("ValueError: " + where + ": beta0 holds " + String(len(g.beta0)) + " numbers; this model has "
                        + String(ready_parameters(model.ready, g.data.m, len(model.powers))) + " parameters")
    elif model.ready != RM_PROGRAM:
        g.beta0 = List[Float64](length=ready_parameters(model.ready, g.data.m, len(model.powers)), fill=1.0)  # (SciPy's estimate of its ready models)
    else:
        raise Error("ValueError: " + where + ": must specify beta0 or provide an estimater with the model (an estimate is a function of the caller's "
                    + "and is not called: only a ready model has one)")
    g.p = len(g.beta0)
    g.held = List[Bool](length=g.p, fill=False)
    if a[unsafe_offset=A_IFIXB] != 0:
        _given(a, q, A_IFIXB, "ifixb", g.p, where)
        var held = odr_doubles(a, q, A_IFIXB)
        for k in range(g.p):  # small-loop(the parameters)
            g.held[k] = held[k] == 0.0
    if a[unsafe_offset=A_SCLB] != 0:
        _given(a, q, A_SCLB, "sclb", g.p, where)
        g.scale_beta = odr_doubles(a, q, A_SCLB)
        _positive(g.scale_beta, "sclb", where)


def _positive(values: List[Float64], name: String, where: String) raises:
    for k in range(len(values)):  # small-loop(the parameters)
        if not (values[k] > 0.0) or not (values[k] < Float64(_nd_inf())):
            raise Error("ValueError: " + where + ": " + name + " must hold positive numbers")


def _steps(a: F5IntPtr, q: F5IntPtr, model: OdrModel, central: Bool, mut g: OdrProblem, where: String) raises:
    """stpb, stpd and ndigit: a derivative is taken by differences where its steps are given, or both where fcn's good digits are. The steps
    ndigit asks for are ODRPACK's: 10^(-ndigit / 2 - 2), a hundredth of the error's square root, and of a central difference 10^(-ndigit / 3)."""
    g.central = central
    var digits = q[unsafe_offset=I_NDIGIT]
    var step = 0.0
    if digits >= 2:  # (ODRPACK's rule: fewer say nothing)
        var power = 1.0
        for _ in range(min(digits, 16)):  # small-loop(the digits; 10^16 is exact)
            power *= 10.0
        g.fcn_error = max(1.0 / power, ODR_UNIT)
        step = dv(dpow(dw(1.0 / power), dw(1.0 / 3.0))) if central else dsqrt64(1.0 / power) / 100.0
    if a[unsafe_offset=A_STPB] != 0:
        if g.given and model.given(1):
            raise Error("ValueError: " + where + ": stpb holds the steps of differences, and fjacb is the derivative in beta: give one of them")
        _given(a, q, A_STPB, "stpb", g.p, where)
        g.step_beta = odr_doubles(a, q, A_STPB)
        _positive(g.step_beta, "stpb", where)
    elif step > 0.0:
        g.step_beta = List[Float64](length=g.p, fill=step)
    if a[unsafe_offset=A_STPD] != 0:
        if g.given and model.given(2):
            raise Error("ValueError: " + where + ": stpd holds the steps of differences, and fjacd is the derivative in x: give one of them")
        var shape = odr_shape(q, A_STPD)
        g.step_delta_at = a[unsafe_offset=A_STPD]
        if len(shape) == 1 and shape[0] == g.data.m:
            g.step_delta = 2
        elif f5_shape_text(shape) == f5_shape_text(g.data.x_shape()):
            g.step_delta = 3
        else:
            raise Error("ValueError: " + where + ": stpd must have the shape of x, " + f5_shape_text(g.data.x_shape()) + ", or be ("
                        + String(g.data.m) + ",), got " + f5_shape_text(shape))
    elif step > 0.0:
        g.step_delta = 1
        g.step_delta_number = step


def admit_state(a: F5IntPtr, q: F5IntPtr, k: Int, mut g: OdrProblem, where: String) raises:
    """Array k, the `work` an earlier fit of the same data and model answered: its corrections stay where they are, its parameters and the numbers
    of the next step come to the driver."""
    var corrections = g.data.m * g.data.n
    if a[unsafe_offset=k] == 0 or f5_count(odr_shape(q, k)) != corrections + g.p + WR_LEN:
        raise Error("ValueError: " + where + ": a restart goes on from the work an earlier fit of this data and model answered, "
                    + String(corrections + g.p + WR_LEN) + " numbers")
    g.work_at = a[unsafe_offset=k]
    g.work_there = odr_there(a, q, k)
    var at = g.work_at + 8 * corrections
    var words: List[UInt64]
    if g.work_there:
        words = lent_home[DType.uint64](at, g.p + WR_LEN)  # (the parameters and the run's numbers, counted; the corrections stay)
    else:
        words = f5_lent[DType.uint64](at, g.p + WR_LEN)
    var numbers = List[Float64](capacity=WR_LEN)
    g.start = List[Float64](capacity=g.p)
    for e in range(g.p + WR_LEN):  # small-loop(the parameters, then the four numbers)
        var v = dv(words[e])
        if not (abs(v) < Float64(_nd_inf())) or (e >= g.p and v < 0.0):
            raise Error("ValueError: " + where + ": work is not what an earlier fit answered")
        if e < g.p:
            g.start.append(v)
        else:
            numbers.append(v)
    if numbers[WR_ITERATIONS] > Float64(_MOST):
        raise Error("ValueError: " + where + ": work is not what an earlier fit answered")
    g.radius = numbers[WR_RADIUS]
    g.alpha = numbers[WR_ALPHA]
    g.begun = Int(numbers[WR_ITERATIONS])
    if g.implicit and numbers[WR_PENALTY] > 0.0:
        g.penalty = numbers[WR_PENALTY]


def admit_restart(a: F5IntPtr, q: F5IntPtr, mut g: OdrProblem, where: String) raises:
    """restart_odr's own: iter more iterations, from the work of the last run."""
    if a[unsafe_offset=A_LAST_WORK] == 0:
        raise Error("OdrError: cannot restart: run() has not been called before")
    var more = q[unsafe_offset=I_ITER] if q[unsafe_offset=I_ITER] >= 0 else ODR_MORE
    if more > _MOST_ITERATIONS:
        raise Error("ValueError: " + where + ": iter must be at most 16777216, got " + String(more))
    admit_state(a, q, A_LAST_WORK, g, where)
    g.maxit = more


def _corrections(a: F5IntPtr, q: F5IntPtr, mut g: OdrProblem, where: String) raises:
    """delta0 and scld."""
    var whole = f5_shape_text(g.data.x_shape())
    if a[unsafe_offset=A_DELTA0] != 0:
        var shape = odr_shape(q, A_DELTA0)
        if f5_shape_text(shape) != whole:
            raise Error("ValueError: " + where + ": delta0 must have the shape of x, " + whole + ", got " + f5_shape_text(shape))
        g.delta0_at = a[unsafe_offset=A_DELTA0]
        _finite(g.delta0_at, g.data.m * g.data.n, False, "delta0", where)
    if a[unsafe_offset=A_SCLD] == 0:
        return
    var shape = odr_shape(q, A_SCLD)
    g.scale_delta_at = a[unsafe_offset=A_SCLD]
    if len(shape) == 0:
        g.scale_delta = 1
        g.scale_delta_number = Float64(f5_singles(g.scale_delta_at)[unsafe_offset=0])
    elif len(shape) == 1 and shape[0] == g.data.m:
        g.scale_delta = 2
    elif f5_shape_text(shape) == whole:
        g.scale_delta = 3
    else:
        raise Error("ValueError: " + where + ": scld must have the shape of x, " + whole + ", or be (" + String(g.data.m) + ",), got "
                    + f5_shape_text(shape))


def admit_problem(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, packed: Bool, pulls: Bool = False) raises -> OdrProblem:
    """A fit's problem: of the request's own arrays and programs, or (`packed`) of a Data and a Model. `pulls`: of odr_vjp, which takes no steps."""
    var data: OdrData
    var model: OdrModel
    if packed:
        data = data_of(a[unsafe_offset=A_DATA], f5_count(odr_shape(q, A_DATA)), where)
        model = model_of(a[unsafe_offset=A_MODEL], f5_count(odr_shape(q, A_MODEL)), where)
    else:
        data = admit_data(a, q, where)
        model = admit_model(a, q, where)
    admit_fix(a, q, data, "ifixx", where)  # (over a Data's own fix)
    var g = OdrProblem(data^)
    _parameters(a, q, model, g, where)
    _corrections(a, q, g, where)
    if packed:
        g.nargs = len(model.args)
        g.args = model.args.copy()
    elif a[unsafe_offset=A_ARGS] != 0:
        g.nargs = f5_count(odr_shape(q, A_ARGS))
        g.args_at = a[unsafe_offset=A_ARGS] if g.nargs > 0 else 0
        g.args_there = odr_there(a, q, A_ARGS)
    # job
    var digits = admit_job(q[unsafe_offset=I_JOB] if q[unsafe_offset=I_JOB_GIVEN] != 0 else 0, where)
    g.implicit = model.implicit or digits[0] == 1
    g.ordinary = digits[0] == 2
    g.given = q[unsafe_offset=I_JOB_GIVEN] == 0 or digits[1] >= 2
    g.compared = q[unsafe_offset=I_JOB_GIVEN] != 0 and digits[1] == 2
    g.variance = digits[2]
    if g.implicit and g.ordinary:
        raise Error("ValueError: " + where + ": an implicit model has no ordinary least squares fit (fit_type 2): it is fitted by the errors in x")
    if g.implicit != g.data.implicit:
        if g.implicit:
            raise Error("ValueError: " + where + ": an implicit model takes the whole number q of its equations an observation as y")
        raise Error("ValueError: " + where + ": y must hold the responses: a whole number is an implicit model's (implicit=True, or fit_type 1)")
    if q[unsafe_offset=I_JOB_GIVEN] != 0 and digits[1] >= 2 and model.ready == RM_PROGRAM and not (model.given(1) or model.given(2)):
        raise Error("ValueError: " + where + ": deriv 2 and 3 take fjacb and fjacd, and neither is given")
    if digits[3] == 1 and g.delta0_at == 0 and a[unsafe_offset=A_WORK] == 0:
        raise Error("ValueError: " + where + ": del_init 1 starts from the corrections given: give delta0, or work, whose first numbers they are")
    if not pulls:
        _steps(a, q, model, digits[1] == 1, g, where)
    if g.implicit:
        if g.data.we != WF_NONE:
            if g.data.we != WF_NUMBER:
                raise Error("ValueError: " + where + ": the weight of an implicit model is one positive number, the first penalty")
            var v = lent_home(g.data.we_at, 1)[0] if g.data.we_there else f5_singles(g.data.we_at)[unsafe_offset=0]
            if g.data.we_kind == WK_DEVIATION:
                v = Float32(1) / (v * v)
            if not (v > Float32(0)) or not (v < _nd_inf()):
                raise Error("ValueError: " + where + ": the weight of an implicit model is one positive number, the first penalty")
            g.penalty = Float64(v)
            g.data.we = WF_NONE
        else:
            g.penalty = ODR_PENALTY
    var responses = g.data.q
    admit_programs(g, model^, responses, where, True, pulls)
    # the settings
    var taufac = f[unsafe_offset=F_TAUFAC]
    g.taufac = taufac if q[unsafe_offset=I_TAUFAC] != 0 and taufac > 0.0 and taufac <= 1.0 else 1.0
    g.sstol = _tolerance(q, f, I_SSTOL, F_SSTOL, _SSTOL)
    g.partol = _tolerance(q, f, I_PARTOL, F_PARTOL, _PARTOL_IMPLICIT if g.implicit else _PARTOL)
    if g.single:  # (the model's values are float32 numbers: ODRPACK's defaults by their unit, and no tolerance under what they show)
        g.sstol = _single_tolerance(q, f, I_SSTOL, F_SSTOL, _SSTOL_SINGLE, "sstol", where)
        g.partol = _single_tolerance(q, f, I_PARTOL, F_PARTOL, _PARTOL_SINGLE, "partol", where)
    g.maxit = q[unsafe_offset=I_MAXIT]
    if g.maxit < 0:
        g.maxit = ODR_MAXIT_IMPLICIT if g.implicit else (ODR_MORE if digits[4] == 1 else ODR_MAXIT)
    if g.maxit > _MOST_ITERATIONS:
        raise Error("ValueError: " + where + ": maxit must be at most 16777216, got " + String(g.maxit))
    if digits[4] == 1:
        admit_state(a, q, A_WORK, g, where)
    elif a[unsafe_offset=A_WORK] != 0:
        if digits[3] != 1:
            raise Error("ValueError: " + where + ": work is read by a restart (job's first digit, set_job(restart=1)), or for the corrections it "
                        + "begins with (set_job(del_init=1))")
        if g.delta0_at != 0:
            raise Error("ValueError: " + where + ": delta0 and work both give the corrections to start from: give one of them")
        if f5_count(odr_shape(q, A_WORK)) < g.data.m * g.data.n:
            raise Error("ValueError: " + where + ": work begins with a correction for every number of x, " + String(g.data.m * g.data.n) + ", got "
                        + String(f5_count(odr_shape(q, A_WORK))) + " numbers")
        g.work_at = a[unsafe_offset=A_WORK]
        g.work_there = odr_there(a, q, A_WORK)
    return g^
