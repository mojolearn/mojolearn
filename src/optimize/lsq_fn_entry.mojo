# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""least_squares, curve_fit and nnls behind the C interface (lane w730; scipy.optimize's functions of these names).

THE FUNCTION is a UserObjective, minimize's own form of a caller's function (a saved mojolearn.ops program:
optimize/fn_shared.mojo `opt_objective_plan`), never a Python callable. least_squares' program takes the variables (its
inputs in order, x0 their words) and answers the residual VECTOR; curve_fit's takes the data xdata as its first input
and the parameters as the others (scipy's f(xdata, *params)) and answers the model at every point: the data is bound as
the program's constants once per call (usermodel/lower.mojo `um_bind_first_input`). An adapter passes the program's
handle and the arrays, nothing else.

WHERE THE WORK RUNS (lane w749, 2026-12-23; AGENTS.md "a GPU request is never silently served on the CPU"; the device
forms are lane w749b's). One problem is one chain of trust-region or active-set steps, each reading the last: that
chain is driver code on the host, over n unknowns. What it asks of the DATA runs on the column's own device:
  least_squares, curve_fit   the cost of a trial point and the model [J | r] of an accepted one, one thread a data
        point, the model reduced on the device by its QR to its (n + 1) x (n + 1) triangle, whatever the numbers of points
        and unknowns; and on that triangle, there, the factorizations, the solves and the products of every step, LSMR
        (tr_solver='lsmr') and curve_fit's covariance, of a Jacobian without full rank too (optimize/lsq_model.mojo,
        lane w1006; optimize/lsq_small.mojo, lsq_products.mojo), of which vectors of n words come home
        (optimize/lsq_body.mojo `LsqProblem`'s point form; optimize/lsq_device.mojo, and optimize/lsq_point.mojo, its
        host twin of the same words in the CPU library). A problem that has no point form (a program whose residuals
        are not one expression a data point; curve_fit's sigma given as a covariance matrix) asks the same two things
        of optimize/lsq_whole.mojo, a thread a word of each instruction (lane w842). A program that calls functions of
        the library is replayed for both (optimize/lsq_asked.mojo, lane w1255): one replay a trial point, one pull a
        residual for a model.
  nnls   a problem with more rows than columns is reduced by ONE QR factorization of [A | b] on the column's device
        (`_nnls_tall`, audit w749a) and the active set works on the n x n triangle; a problem with no more rows
        than columns keeps A on the device and asks it for the dual A^T (b - A x) and for each passive set's
        factorization (`nnls_wide`: optimize/nnls_device.mojo, and its host twin). Neither says anything: no pass
        over A runs on the CPU in a GPU library.

WHAT COMES TO THE HOST AND WHAT STAYS (lane w1278, the residency record). The unknowns are the host's: the start (x0,
p0), the solution and its gradient, and curve_fit's covariance of them, are host words, n or n x n of them, and a
start lent on the device comes home once, counted (the functions' docs say it). The data never does: curve_fit's
xdata and ydata are read where they lie (lane w922), and least_squares' fun and jac, the two answers of the data's
size, stay on the device for a call whose start was lent there (`_rows_there`). A solve whose iterate itself stays on
the device needs each loop over the unknowns of optimize/lsq_body.mojo's three drivers and of lsq_region.mojo as a
launch over the model's strip, and each trial's decisions from a few numbers read back: not written.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; every function's own words):
  arrays 0  x0 | xdata | A; 1 the lower bounds | ydata | b; 2 the upper bounds | p0; 3 sigma; 4, 5 curve_fit's bounds
  address 10 the x_scale array (float64 values), int 78 its count
  ints  72  the function's UserObjective handle; 79 the method (-1 None, 0 trf, 1 lm, 2 dogbox); 80 the loss;
        84 max_nfev, maxfev or maxiter (-1: None); 77 x_scale's form (0 None, 1 'jac', 2 a number, 3 the array);
        73 absolute_sigma, 74 check_finite (-1 None), 75 nan_policy (0 None, 1 'raise', 2 'omit'); 81, 82, 83 ftol, xtol, gtol given
        (not None); least_squares: 85 tr_solver (1 'lsmr'), and the lengths of tr_options' numbers and keys in 74 and 75
        (addresses 8 and 9); curve_fit: 85 full_output
  floats 0, 1, 2 ftol, xtol, gtol; 3 f_scale; 4 x_scale's number
Python-free, no state; once per call: one copy of the program's plan and of each array the solve keeps."""
from checks.numerics import _nd_div, _nd_inf, _nd_mul
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_count, f5_field, f5_text_field, f5_addr, f5_mint, f5_shape_text,
)
from std.math import ceildiv
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_abi import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE, MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray
from optimize.fn_shared import (
    I_ARGS, opt_args_behind, opt_int, opt_options, opt_shape, opt_where, opt_with_args,
)
from optimize.asked_programs import GivenProgram
from optimize.asked_run import AskedObjective, asked_objective_of
from optimize.lsq_asked import LsqReplay  # lane w1255
from optimize.lsq_whole import lsq_lower_factor  # lane w842
from optimize.lsq_body import (
    LsqProblem, LsqAnswer, LsqSettings, lsq_lm, lsq_active,
    lsq_make_feasible, nnls_reduce, nnls_size, nnls_solve, nnls_wide, LSQ_BAD_START, LSQ_QR_MOST_COLUMNS,
)
from core.device_lent import lent_home  # lane w922: xdata, ydata, A and b that lie on the device
from core.device_lent import LentAnswers, device_view, publish_words  # lane w1278: least_squares' fun and jac left there
from core.device_write import on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.lent_parts import I_DTYPE, LentParts
from optimize.lsq_device import lsq_device_finite
from optimize.lsq_device import _ctx, _up, lsq_device_kept, lsq_rows_enqueue  # lane w1278 (`_rows_there`)
from optimize.row_answers import opt_rows_launch  # lane w1278: the rows' gather
from optimize.lsq_lsmr_body import LsmrSettings, lsmr_defaults, lsq_dogbox_by, lsq_trf_by
from optimize.lsq_cells import lsq_at, LSQ_EPS, LOSS_LINEAR, WEIGHT_NONE, WEIGHT_ROWS, WEIGHT_LOWER
from usermodel.jacobian import replayed_plan
from usermodel.lower import um_plan_header, um_bind_first_input
from usermodel.words import UH_D, UH_OUTN

comptime OPTIMIZE_FN_LEAST_SQUARES = 10
comptime OPTIMIZE_FN_CURVE_FIT = 11
comptime OPTIMIZE_FN_NNLS = 12
comptime LSQ_FN_FIRST = 10
comptime LSQ_FN_LAST = 12

comptime _A_X_SCALE = 10
comptime _I_FUN = 72
comptime _I_ABSOLUTE = 73
comptime _I_CHECK_FINITE = 74
comptime _I_NAN_POLICY = 75
comptime _I_X_SCALE = 77
comptime _I_X_SCALE_COUNT = 78
comptime _I_METHOD = 79
comptime _I_LOSS = 80
comptime _I_FTOL_GIVEN = 81
comptime _I_XTOL_GIVEN = 82
comptime _I_GTOL_GIVEN = 83
comptime _I_LIMIT = 84
comptime _I_TR_SOLVER = 85      # 1: 'lsmr' (lane w787)
comptime _I_FULL = 85           # full_output (curve_fit; least_squares' tr_solver)
comptime _I_TR_COUNT = 74      # tr_options (least_squares; these two are curve_fit's 74 and 75 there)
comptime _I_TR_KEYS = 75
comptime _F_FTOL = 0
comptime _F_XTOL = 1
comptime _F_GTOL = 2
comptime _F_F_SCALE = 3
comptime _F_X_SCALE = 4
#: least_squares with 'lm' as leastsq asks for it (optimize/inner_call.mojo): the first step's factor, 0 (every other
#: request's) for scipy's 100
comptime LSQ_F_FACTOR = 5

comptime _TRF = 0
comptime _LM = 1
comptime _DOGBOX = 2
comptime _RAISE = 1  # nan_policy: 1 'raise', 2 'omit'
comptime _MOST = 16777216
comptime _EPS64 = 2.220446049250313e-16
comptime _U = MutPointer[Float32, MutUntrackedOrigin]
#: curve_fit's notice of a covariance it could not estimate (SciPy's OptimizeWarning words)
comptime _COVARIANCE_NOTICE = "Covariance of the parameters could not be estimated"


def _taken(address: Int, count: Int) -> List[Float32]:
    """The caller's `count` words as a list the solve owns (once per call)."""
    var l = List[Float32](capacity=count)
    l.extend(Span(unsafe_ptr=_U(unsafe_from_address=address), length=count))
    return l^


def _one(count: Int) -> List[Int]:
    return List[Int](length=1, fill=count)


def _side(a: F5IntPtr, q: F5IntPtr, slot: Int, n: Int, none: Float32, mut dst: List[Float32]) raises:
    """One side of scipy's bounds (`prepare_bounds`): absent `none`, one number for every variable, or n of them."""
    if a[unsafe_offset=slot] == 0:
        for _ in range(n):  # admission: the variables
            dst.append(none)
        return
    var shape = opt_shape(q, slot)
    var count = f5_count(shape)
    if len(shape) > 1 or (len(shape) == 1 and count != n):
        raise Error("ValueError: Inconsistent shapes between bounds and `x0`.")
    var src = _U(unsafe_from_address=a[unsafe_offset=slot])
    for k in range(n):  # admission: the variables' bounds
        dst.append(src[unsafe_offset=k] if len(shape) == 1 else src[unsafe_offset=0])


def _bounds(a: F5IntPtr, q: F5IntPtr, lower: Int, upper: Int, n: Int, mut bounded: Bool) raises -> List[Float32]:
    """lb then ub (2 n words); `bounded`: some side is finite."""
    var b = List[Float32](capacity=2 * n)
    _side(a, q, lower, n, -_nd_inf(), b)
    _side(a, q, upper, n, _nd_inf(), b)
    bounded = False
    for k in range(n):  # admission: the variables' bounds
        if not (b[k] < b[n + k]):
            raise Error("ValueError: Each lower bound must be strictly less than each upper bound.")
        if b[k] > -_nd_inf() or b[n + k] < _nd_inf():
            bounded = True
    return b^


def _scale(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, n: Int, lm: Bool, mut jac: Bool) raises -> List[Float32]:
    """scipy's `check_x_scale`: n factors, 1 for None with trf; `jac`: the columns' norms scale (None with lm)."""
    var form = q[unsafe_offset=_I_X_SCALE]
    jac = form == 1 or (form == 0 and lm)
    var s = List[Float32](length=n, fill=Float32(1))
    if form < 2:
        return s^
    if form == 3 and q[unsafe_offset=_I_X_SCALE_COUNT] != n:
        raise Error("ValueError: Inconsistent shapes between `x_scale` and `x0`.")
    for k in range(n):  # admission: the variables' scales
        var v = f[unsafe_offset=_F_X_SCALE]
        if form == 3:
            v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_X_SCALE])[unsafe_offset=k]
        s[k] = Float32(v)
        if not (s[k] > Float32(0)) or not (s[k] < _nd_inf()):
            raise Error("ValueError: `x_scale` must be 'jac' or array_like with positive numbers.")
    return s^


def _tolerance(given: Bool, v: Float64) -> Float32:
    """scipy's tolerance in float32: 0 (never met) for None or one under float64's epsilon, else at least float32's
    epsilon, below which a relative change of float32 values does not show."""
    if not given or not (v >= _EPS64):
        return Float32(0)
    var t = Float32(v)
    return t if t > LSQ_EPS else LSQ_EPS


def _f_scale(f: F5FloatPtr, where: String) raises -> Float32:
    var v = Float32(f[unsafe_offset=_F_F_SCALE])
    if not (v > Float32(0)) or not (v < _nd_inf()):
        raise Error("ValueError: " + where + ": f_scale must be a positive number, got " + String(f[unsafe_offset=_F_F_SCALE]))
    return v


def _limit(q: F5IntPtr, default: Int, what: String, where: String) raises -> Int:
    var v = q[unsafe_offset=_I_LIMIT]
    if v < 0:
        return default
    if v > _MOST:
        raise Error("ValueError: " + where + ": " + what + " must be at most 16777216, got " + String(v))
    return v


def _message(status: Int) -> String:
    """scipy/optimize/_lsq/least_squares.py TERMINATION_MESSAGES."""
    if status == 1:
        return "`gtol` termination condition is satisfied."
    if status == 2:
        return "`ftol` termination condition is satisfied."
    if status == 3:
        return "`xtol` termination condition is satisfied."
    if status == 4:
        return "Both `ftol` and `xtol` termination conditions are satisfied."
    return "The maximum number of function evaluations is exceeded."


def leastsq_code(status: Int) -> Int:
    """leastsq's ier of a least_squares status: 1 ftol, 2 xtol, 3 both, 4 gtol, 5 maxfev."""
    if status == 1:
        return 4
    if status == 2:
        return 1
    if status == 3:
        return 2
    return 3 if status == 4 else 5


def leastsq_message(code: Int, xtol: Float64, ftol: Float64, gtol: Float64, maxfev: Int) -> String:
    """scipy/optimize/_minpack_py.py `leastsq`."""
    var steps = " relative error between two consecutive iterates is at most " + String(xtol)
    var sums = "Both actual and predicted relative reductions in the sum of squares\n  are at most " + String(ftol)
    if code == 1:
        return sums
    if code == 2:
        return "The" + steps
    if code == 3:
        return sums + " and the" + steps
    if code == 4:
        return ("The cosine of the angle between func(x) and any column of the\n  Jacobian is at most " + String(gtol)
                + " in absolute value")
    return "Number of calls to function has reached maxfev = " + String(maxfev) + "."


def _put(name: String, src: List[Float32], shape: List[Int]) -> ResultArray:
    """One field of a list's words."""
    var field = f5_field(name, MEMBER_F32, shape, False)
    var dst = _U(unsafe_from_address=f5_addr(field))
    for k in range(len(src)):  # PACK: the field's words
        dst[unsafe_offset=k] = src[k]
    return field^


def _put_one(name: String, v: Float32) -> ResultArray:
    var field = f5_field(name, MEMBER_F32, List[Int](), False)
    _U(unsafe_from_address=f5_addr(field))[unsafe_offset=0] = v
    return field^


def _put_int(name: String, v: Int) -> ResultArray:
    var field = f5_field(name, MEMBER_I32, List[Int](), False)
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(field))[unsafe_offset=0] = Int32(v)
    return field^


def _asked_words(asked: AskedObjective) -> Int:
    """The words of every input of a replayed program together."""
    var total = 0
    for k in range(len(asked.inputs)):  # small-loop(the program's inputs)
        total += asked.inputs[k]
    return total


# ---------------------------------------------------------------- least_squares


def _rows_there(mut problem: LsqProblem, x: List[Float32], fun_at: Int, jac_at: Int) raises:
    """least_squares' fun and jac of a call whose start was lent on the device (lane w1278): the rows [J | r] at x are
    made by the launches `LsqProblem.answer` has them made by, and parted THERE, by two launches of the rows' gather
    (optimize/row_answers.mojo), into the RESULT's own device words: the points' residuals at device `fun_at`, the
    points x n Jacobian at device `jac_at`. No row comes home (a host call's come home once, and a session that reads
    them sent them up again). The solve's point goes up as every evaluation's does; one wait. Once per such call; a
    CPU library, lent nothing on a device, compiles none of it."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var n = problem.n
        var m = problem.points
        var ctx = _ctx()
        var dx = _up(ctx, Int(x.unsafe_ptr()), n)
        lsq_rows_enqueue(ctx, problem.dev, dx, problem.flags, problem.loss, problem.f_scale)
        var drows = lsq_device_kept(problem.dev, False)
        var fun = device_view[DType.float32](ctx, fun_at, m)
        var jac = device_view[DType.float32](ctx, jac_at, m * n)
        opt_rows_launch[DType.float32](ctx, drows, fun, n, 1, n + 1, m)
        opt_rows_launch[DType.float32](ctx, drows, jac, 0, n, n + 1, m)
        publish_words(ctx, fun_at, m, MEMBER_F32)
        publish_words(ctx, jac_at, m * n, MEMBER_F32)
        ctx.synchronize()
        _ = fun^  # views: the words are the answer's own
        _ = jac^
        _ = drows^  # (the solve's own buffer, held to its end)
        _ = dx^
        _ = len(x)  # read through its address by the upload above


def _tr_settings(a: F5IntPtr, q: F5IntPtr, lm: Bool, dogbox: Bool, where: String,
                 mut notices: List[String]) raises -> LsmrSettings:
    """tr_solver, and tr_options for 'lsmr' ('exact', and method 'lm', do not read them, as scipy's): scipy's lsmr's
    own keywords, and trf's regularize."""
    var t = lsmr_defaults(q[unsafe_offset=_I_TR_SOLVER] == 1 and not lm)
    if not t.on:
        return t^
    var v = opt_options(a, q, _I_TR_COUNT, _I_TR_KEYS)
    for k in range(len(v.keys)):  # small-loop(the caller's option keys: a handful)
        var x = Float32(v.values[k])
        if v.keys[k] == "maxiter":
            t.maxiter = opt_int(v.values[k], "tr_options['maxiter']", where)
            if t.maxiter < 1 or t.maxiter > _MOST:
                raise Error("ValueError: " + where + ": tr_options['maxiter'] must be in [1, 16777216], got "
                            + String(t.maxiter))
            continue
        if not (x >= Float32(0)) or not (x < _nd_inf()):
            raise Error("ValueError: " + where + ": tr_options['" + v.keys[k] + "'] must be a number of 0 or more")
        if v.keys[k] == "damp":
            t.damp = x
        elif v.keys[k] == "atol":
            t.atol = x
        elif v.keys[k] == "btol":
            t.btol = x
        elif v.keys[k] == "conlim":
            t.conlim = x
        elif v.keys[k] == "regularize":
            t.regularize = x != Float32(0)
            if dogbox:
                notices.append("The keyword 'regularize' in `tr_options` is not relevant for 'dogbox' method.")
        elif v.keys[k] == "show":
            if x != Float32(0):
                raise Error("NotImplementedError: " + where + ": tr_options['show']=True is not available (nothing is "
                            + "printed)")
        else:
            raise Error("TypeError: lsmr() got an unexpected keyword argument '" + v.keys[k] + "'")
    return t^


def _least_squares(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy/optimize/_lsq/least_squares.py `least_squares`, in its order."""
    var where = opt_where("least_squares")
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved "
                    + "mojolearn.ops program that answers the residual vector")
    # lane w1255: a program that calls the library has no plan; it is replayed (optimize/lsq_asked.mojo), and the header of its
    # counts stands for the plan. Which of the two is asked of a program without a plan alone (audit w1253a)
    var asked = AskedObjective()
    var there = LentParts()  # lane w1318: args given as a tensor that lies on the device: read there, as curve_fit's xdata is
    var args = opt_args_behind(a, q, f, I_ARGS, there)
    var given = GivenProgram(q[unsafe_offset=_I_FUN])
    if not given.packed:
        asked = asked_objective_of(q[unsafe_offset=_I_FUN])
    var plan = List[Float32]()
    if asked.on:
        plan = replayed_plan(_asked_words(asked) - len(args) - there.room, asked.outputs)
    else:
        plan = opt_with_args(given.take(where, "fun must be a mojolearn.optimize.UserObjective"), args, where, there.room)
    var lm = q[unsafe_offset=_I_METHOD] == _LM
    if lm and q[unsafe_offset=_I_LOSS] != LOSS_LINEAR:
        raise Error("ValueError: method='lm' supports only 'linear' loss function.")
    if q[unsafe_offset=_I_LIMIT] == 0:
        raise Error("ValueError: `max_nfev` must be None or positive integer.")
    if a[unsafe_offset=0] == 0:
        raise Error("TypeError: " + where + ": x0 is required")
    var shape = opt_shape(q, 0)
    if len(shape) > 1:
        raise Error("ValueError: `x0` must have at most 1 dimension.")
    var n = f5_count(shape)
    if n < 1:
        raise Error("ValueError: " + where + ": x0 is empty")
    var bounded = False
    var bounds = _bounds(a, q, 1, 2, n, bounded)
    if lm and bounded:
        raise Error("ValueError: Method 'lm' doesn't support bounds.")
    # lane w1278: a start lent on the device (the schema's "device_read") comes home here, once and counted
    # (core/device_lent.mojo `lent_home`): the trust-region steps are taken on the host, a vector of the unknowns at a
    # time (module note), and the function's doc says so. What such a call leaves on the device is fun and jac, the
    # arrays of the data's size (`_rows_there`). One bit test a call
    var x_there = on_device(q[unsafe_offset=I_DTYPE])
    var x = List[Float32]()
    if x_there:
        x = lent_home(a[unsafe_offset=0], n)
    else:
        x = _taken(a[unsafe_offset=0], n)
    for k in range(n):  # admission: the start inside the bounds
        if not (x[k] >= bounds[k] and x[k] <= bounds[n + k]):
            raise Error("ValueError: Initial guess is outside of provided bounds")
    var jac = False
    var scale = _scale(a, q, f, n, lm, jac)
    var notices = List[String]()
    var low = 0
    for k in range(3):  # small-loop(the three tolerances)
        if q[unsafe_offset=_I_FTOL_GIVEN + k] == 0 or not (f[unsafe_offset=_F_FTOL + k] >= _EPS64):
            low += 1
            if q[unsafe_offset=_I_FTOL_GIVEN + k] != 0:
                var name = String("ftol") if k == 0 else (String("xtol") if k == 1 else String("gtol"))
                notices.append("Setting `" + name + "` below the machine epsilon (2.22e-16) effectively disables the "
                               + "corresponding termination condition.")
    if lm and low > 0:
        raise Error("ValueError: All tolerances must be higher than machine epsilon (2.22e-16) for method 'lm'.")
    if low == 3:
        raise Error("ValueError: At least one of the tolerances must be higher than machine epsilon (2.22e-16).")
    var d = um_plan_header(plan, UH_D)
    if d != n:
        raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the program of fun takes "
                    + String(d) + " (the words of its inputs)")
    var m = um_plan_header(plan, UH_OUTN)
    if lm and m < n:
        raise Error("ValueError: Method 'lm' doesn't work when the number of residuals is less than the number of "
                    + "variables.")
    var o = LsqSettings(_tolerance(q[unsafe_offset=_I_FTOL_GIVEN] != 0, f[unsafe_offset=_F_FTOL]), _tolerance(q[unsafe_offset=_I_XTOL_GIVEN] != 0, f[unsafe_offset=_F_XTOL]),
                        _tolerance(q[unsafe_offset=_I_GTOL_GIVEN] != 0, f[unsafe_offset=_F_GTOL]), q[unsafe_offset=_I_LOSS], _f_scale(f, where), jac,
                        _limit(q, 100 * n, "max_nfev", where))
    var dogbox = q[unsafe_offset=_I_METHOD] == _DOGBOX
    var inner = _tr_settings(a, q, lm, dogbox, where, notices)
    if bounded and not dogbox:  # dogbox starts on a bound as it is given
        lsq_make_feasible(lsq_at(Int(x.unsafe_ptr())), lsq_at(Int(bounds.unsafe_ptr())),
                          lsq_at(Int(bounds.unsafe_ptr())).unsafe_offset(n), n, False)
    var problem = LsqProblem(plan^, List[Float32](), List[Float32](length=1, fill=Float32(1)), WEIGHT_NONE,
                             inner.on and not lm, asked.on)
    if there.any():
        problem.lend(there.address[0], there.count[0], 0)  # (the plan's last constants, or the replay's one given input)
    var ans = LsqAnswer(x^)
    # lane w749b: the data is read through `problem` on the column's own device (optimize/lsq_body.mojo `LsqProblem`);
    # the result's own fun and jac come home once, after the solve, into the result's arrays
    # (lane w1278: of a call whose start was lent on the device they stay there, the RESULT's own device words: `made`;
    # a host call's two fields are `rows`, as they were)
    var rows_there = (x_there or there.any()) and m > 0
    var made = LentAnswers(rows_there)
    var rows = List[ResultArray]()  # fun, then jac
    var fun_at = 0
    var jac_at = 0
    var jshape: List[Int] = [m, n]
    if rows_there:
        fun_at = made.make("fun", MEMBER_F32, _one(m), 4 * m, 2)  # (after x and cost)
        jac_at = made.make("jac", MEMBER_F32, jshape, 4 * m * n, 2)
    else:
        rows.append(f5_field("fun", MEMBER_F32, _one(m), False))
        rows.append(f5_field("jac", MEMBER_F32, jshape, False))
    try:
        if asked.on:
            problem.replays(LsqReplay(asked.path, where, n, m, 0, args^))
        problem.open(o.loss, o.f_scale)
        if lm:
            lsq_lm(problem, ans, o, scale^, Float32(f[unsafe_offset=LSQ_F_FACTOR]) if f[unsafe_offset=LSQ_F_FACTOR] != 0.0 else Float32(100))
        elif dogbox:
            lsq_dogbox_by(problem, ans, o, inner, scale^, bounds)
        else:
            lsq_trf_by(problem, ans, o, inner, scale^, bounds, bounded)
        if ans.status != LSQ_BAD_START:
            if rows_there:
                _rows_there(problem, ans.x, fun_at, jac_at)
            else:
                problem.answer(ans.x, lsq_at(f5_addr(rows[0])), lsq_at(f5_addr(rows[1])))
        problem.count_crossed()
    finally:
        problem.close()
    if ans.status == LSQ_BAD_START:
        raise Error("ValueError: Residuals are not finite in the initial point.")
    var active = f5_field("active_mask", MEMBER_I32, _one(n), True)
    if bounded:
        lsq_active(lsq_at(Int(ans.x.unsafe_ptr())), lsq_at(Int(bounds.unsafe_ptr())),
                   lsq_at(Int(bounds.unsafe_ptr())).unsafe_offset(n), n, o.xtol,
                   MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(active)))
    _ = len(bounds)
    var ok = f5_field("success", MEMBER_U8, List[Int](), True)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(ok))[unsafe_offset=0] = UInt8(1) if ans.status > 0 else UInt8(0)
    var texts = List[String]()
    texts.append(_message(ans.status))
    var fields = List[ResultArray]()
    fields.append(_put("x", ans.x, _one(n)))
    fields.append(_put_one("cost", ans.cost))
    if rows_there:
        made.give_into(fields)  # (published and waited for by `_rows_there`: fun, then jac, in these two places)
    else:
        var jf = rows.pop()
        fields.append(rows.pop())
        fields.append(jf^)
    fields.append(_put("grad", ans.g, _one(n)))
    fields.append(_put_one("optimality", ans.optimality))
    fields.append(active^)
    fields.append(_put_int("nfev", ans.nfev))
    fields.append(_put_int("njev", ans.njev))
    fields.append(_put_int("status", ans.status))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(ok^)
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER)
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- curve_fit


def _start(bounds: List[Float32], n: Int) -> List[Float32]:
    """scipy's `_initialize_feasible`: 1, the middle of two finite bounds, or 1 inside a single one."""
    var p = List[Float32](length=n, fill=Float32(1))
    for k in range(n):  # admission: the parameters
        var lo = bounds[k]
        var hi = bounds[n + k]
        if lo > -_nd_inf() and hi < _nd_inf():
            p[k] = _nd_mul(Float32(0.5), lo + hi)
        elif lo > -_nd_inf():
            p[k] = lo + Float32(1)
        elif hi < _nd_inf():
            p[k] = hi - Float32(1)
    return p^


def _inverses(address: Int, m: Int) -> List[Float32]:
    """1 / sigma of m points, across the host's workers (admission: the weights every column is handed)."""
    var w = List[Float32](length=m, fill=Float32(0))
    var w_at = Int(w.unsafe_ptr())
    var tasks = host_predict_task_count_work(m, m)
    var chunk = ceildiv(m, tasks)

    def task(u: Int) {imm address, imm w_at, imm m, imm chunk}:
        for i in range(u * chunk, min(m, (u + 1) * chunk)):  # admission: one host task's errors
            lsq_at(w_at)[unsafe_offset=i] = _nd_div(Float32(1), lsq_at(address)[unsafe_offset=i])

    host_parallelize(task, tasks)
    return w^


def _finite32(address: Int, count: Int, there: Bool) raises -> Bool:
    """Whether `count` float32 words are finite: the host's scan, or the device's over words that lie there."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:
            return lsq_device_finite(address, count)
    return host_all_finite_f32(_U(unsafe_from_address=address), count)


def _data(address: Int, count: Int, there: Bool, looks: Bool) raises -> List[Float32]:
    """curve_fit's xdata or ydata as a list the solve owns: `_taken`; of words on the device the same brought home where
    the host looks into them (`looks`), else NO word: the device's own words stand behind the plan's
    (usermodel/lower.mojo `um_bind_first_input`'s `behind`; optimize/lsq_device.mojo `lsq_device_open`). Lane w996:
    was a list of `count` zeros, which the binding copied into the plan and nothing read."""
    if not there:
        return _taken(address, count)
    if looks:
        return lent_home(address, count)
    return List[Float32]()


def _curve_fit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy/optimize/_minpack_py.py `curve_fit`, in its order."""
    var where = opt_where("curve_fit")
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give f, a mojolearn.optimize.UserObjective over a saved "
                    + "mojolearn.ops program of the data and the parameters")
    var asked = AskedObjective()  # lane w1255, as in `_least_squares`
    var given = GivenProgram(q[unsafe_offset=_I_FUN])
    if not given.packed:
        asked = asked_objective_of(q[unsafe_offset=_I_FUN])
    var whole = List[Float32]()
    if not asked.on:
        whole = given.take(where, "f must be a mojolearn.optimize.UserObjective")
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0:
        raise Error("TypeError: " + where + ": xdata and ydata are required")
    var x_count = f5_count(opt_shape(q, 0))
    var y_shape = opt_shape(q, 1)
    var m = f5_count(y_shape)
    if m == 0:
        raise Error("ValueError: `ydata` must not be empty!")
    var check = q[unsafe_offset=_I_CHECK_FINITE] != 0 if q[unsafe_offset=_I_CHECK_FINITE] >= 0 else q[unsafe_offset=_I_NAN_POLICY] == 0
    # lane w922: xdata and ydata that lie on the device are tested there and read there (`x_there`, `y_there`). Only data
    # that nan_policy looks into (a value of it is not finite) comes home: the points left out are the host's lists
    var x_there = on_device(q[unsafe_offset=I_DTYPE])
    var y_there = on_device(q[unsafe_offset=I_DTYPE + 1])
    var finite = _finite32(a[unsafe_offset=1], m, y_there) and _finite32(a[unsafe_offset=0], x_count, x_there)
    if check and not finite:
        raise Error("ValueError: array must not contain infs or NaNs")
    var holes = List[Bool]()  # nan_policy='omit': the points left out (empty: none)
    var used = m              # the points that count
    var looks = not check and not finite and q[unsafe_offset=_I_NAN_POLICY] != 0
    var data = _data(a[unsafe_offset=0], x_count, x_there, looks)
    var ydata = List[Float32]()
    if looks or not y_there:
        ydata = _data(a[unsafe_offset=1], m, y_there, looks)
    x_there = x_there and not looks
    y_there = y_there and not looks
    if looks and (_has_nan(data) or _has_nan(ydata)):
        if q[unsafe_offset=_I_NAN_POLICY] == _RAISE:
            raise Error("ValueError: The input contains nan values")
        holes = _holes(data, ydata, used, where)
        _fill_holes(data, ydata, holes)
    var plan = List[Float32]()
    if asked.on:  # (its first input is the data, as a plan's: the words of `um_bind_first_input`)
        if len(asked.inputs) < 2:
            raise Error("ValueError: " + where + ": xdata: the program has one input; it needs the data as its first input "
                        + "and the parameters as the others")
        if asked.inputs[0] != x_count:
            raise Error("ValueError: " + where + ": xdata: the program's first input holds " + String(asked.inputs[0])
                        + " values, the data " + String(x_count))
        plan = replayed_plan(_asked_words(asked) - x_count, asked.outputs)
    else:
        plan = um_bind_first_input(whole, data, where + ": xdata", x_count if x_there else 0)
    var n = um_plan_header(plan, UH_D)
    if um_plan_header(plan, UH_OUTN) != m:
        raise Error("ValueError: " + where + ": the program of f answers " + String(um_plan_header(plan, UH_OUTN))
                    + " values; ydata holds " + String(m))
    var bounded = False
    var bounds = _bounds(a, q, 4, 5, n, bounded)
    var p = List[Float32]()
    if a[unsafe_offset=2] != 0:
        if f5_count(opt_shape(q, 2)) != n:
            raise Error("ValueError: " + where + ": p0 holds " + String(f5_count(opt_shape(q, 2)))
                        + " parameters; the program of f takes " + String(n) + " beside xdata")
        p = _taken(a[unsafe_offset=2], n)
    else:
        p = _start(bounds, n)
    var lm = q[unsafe_offset=_I_METHOD] == _LM or (q[unsafe_offset=_I_METHOD] < 0 and not bounded)
    if lm and bounded:
        raise Error("ValueError: Method 'lm' only works for unconstrained problems. Use 'trf' instead.")
    if lm and q[unsafe_offset=_I_LOSS] != LOSS_LINEAR:
        raise Error("ValueError: method='lm' supports only 'linear' loss function.")
    if q[unsafe_offset=_I_LIMIT] == 0:
        raise Error("ValueError: " + where + ": maxfev must be None or a positive integer")
    # sigma: the errors (one, or one a point), or the covariance matrix
    var weight = WEIGHT_NONE
    var w = List[Float32](length=1, fill=Float32(1))
    if a[unsafe_offset=3] != 0:
        var s = opt_shape(q, 3)
        var count = f5_count(s)
        var src = _U(unsafe_from_address=a[unsafe_offset=3])
        if count == 1 or (len(s) == 1 and count == m):
            weight = WEIGHT_ROWS
            if count == m:
                w = _inverses(a[unsafe_offset=3], m)
            else:
                w = List[Float32](length=m, fill=_nd_div(Float32(1), src[unsafe_offset=0]))
        elif len(s) == 2 and s[0] == m and s[1] == m:
            weight = WEIGHT_LOWER
            w = _taken(a[unsafe_offset=3], m * m)
            for i in range(m if len(holes) > 0 else 0):  # admission: a point left out is independent of the others
                for j in range(m):  # admission: one row
                    if holes[i] or holes[j]:
                        w[i * m + j] = Float32(1) if i == j else Float32(0)
            if not lsq_lower_factor(w, m):
                raise Error("ValueError: `sigma` must be positive definite.")
        else:
            raise Error("ValueError: `sigma` has incorrect shape.")
    if len(holes) > 0:
        # a point left out has weight 0: its residual and its Jacobian row are 0 and it counts in no degree of freedom
        if weight == WEIGHT_NONE:
            weight = WEIGHT_ROWS
            w = List[Float32](length=m, fill=Float32(1))
        for i in range(m):  # admission: the points left out
            if holes[i]:
                if weight == WEIGHT_ROWS:
                    w[i] = Float32(0)
                else:
                    w[i * m + i] = _nd_inf()  # the substitution divides by it: 0
    if lm and used != 1 and n > used:
        raise Error("TypeError: The number of func parameters=" + String(n) + " must not exceed the number of data "
                    + "points=" + String(used))
    if lm and n > used:
        raise Error("TypeError: Improper input: func input vector length N=" + String(n) + " must not exceed func "
                    + "output vector length M=" + String(used))
    for k in range(n):  # admission: the start inside the bounds
        if not (p[k] >= bounds[k] and p[k] <= bounds[n + k]):
            raise Error("ValueError: Initial guess is outside of provided bounds")
    var jac = False
    var scale = _scale(a, q, f, n, lm, jac)
    var small = Float64(1.49012e-8) if lm else Float64(1e-8)
    var ftol = f[unsafe_offset=_F_FTOL] if q[unsafe_offset=_I_FTOL_GIVEN] != 0 else small
    var xtol = f[unsafe_offset=_F_XTOL] if q[unsafe_offset=_I_XTOL_GIVEN] != 0 else small
    var gtol = f[unsafe_offset=_F_GTOL] if q[unsafe_offset=_I_GTOL_GIVEN] != 0 else (Float64(0) if lm else Float64(1e-8))
    var limit = _limit(q, 200 * (n + 1) if lm else 100 * n, "maxfev", where)
    var o = LsqSettings(_tolerance(True, ftol), _tolerance(True, xtol), _tolerance(True, gtol), q[unsafe_offset=_I_LOSS],
                        _f_scale(f, where), jac, limit)
    if not lm and o.ftol == Float32(0) and o.xtol == Float32(0) and o.gtol == Float32(0):
        raise Error("ValueError: At least one of the tolerances must be higher than machine epsilon (2.22e-16).")
    var dogbox = q[unsafe_offset=_I_METHOD] == _DOGBOX
    if bounded and not dogbox:
        lsq_make_feasible(lsq_at(Int(p.unsafe_ptr())), lsq_at(Int(bounds.unsafe_ptr())),
                          lsq_at(Int(bounds.unsafe_ptr())).unsafe_offset(n), n, False)
    var problem = LsqProblem(plan^, ydata^, w^, weight, False, asked.on)
    if x_there or y_there:
        problem.lend(a[unsafe_offset=0] if x_there else 0, x_count, a[unsafe_offset=1] if y_there else 0)
    var ans = LsqAnswer(p^)
    # lane w749b: the data is read through `problem` on the column's own device (optimize/lsq_body.mojo `LsqProblem`);
    # the covariance reads the solve's last model (its n x n triangle), never the data, on the same device
    var fvec = List[Float32]()  # full_output: the weighted residuals at the answer
    var square: List[Int] = [n, n]
    var cov = f5_field("pcov", MEMBER_F32, square, False)
    var known = False
    try:
        if asked.on:  # (data on the device is no word of `data`: `lsq_device_open` hands its address on)
            problem.replays(LsqReplay(asked.path, where, n, m, 1, data^))
        problem.open(o.loss, o.f_scale)
        if lm:
            lsq_lm(problem, ans, o, scale^, Float32(100))
        elif dogbox:
            lsq_dogbox_by(problem, ans, o, lsmr_defaults(False), scale^, bounds)
        else:
            lsq_trf_by(problem, ans, o, lsmr_defaults(False), scale^, bounds, bounded)
        if q[unsafe_offset=_I_FULL] != 0 and ans.status > 0:
            fvec = problem.residuals(ans.x)
        # (no more points than parameters: the residuals' variance, and so the covariance, is not determined)
        if ans.status > 0 and (q[unsafe_offset=_I_ABSOLUTE] != 0 or used > n):
            known = problem.covariance(lsq_at(f5_addr(cov)))
            if not known and not lm:
                # scipy's after least_squares; its lm answers inf
                problem.pseudo_covariance(lsq_at(f5_addr(cov)))
                known = True
        problem.count_crossed()
    finally:
        problem.close()
    _ = len(bounds)
    if ans.status == LSQ_BAD_START:
        raise Error("ValueError: Residuals are not finite in the initial point.")
    if ans.status == 0:
        raise Error("RuntimeError: Optimal parameters not found: "
                    + ("Number of calls to function has reached maxfev = " + String(limit) + "." if lm else _message(0)))
    var cp = _U(unsafe_from_address=f5_addr(cov))
    if known and q[unsafe_offset=_I_ABSOLUTE] == 0:
        var s2 = _nd_div(_nd_mul(Float32(2), ans.cost), Float32(used - n))
        for k in range(n * n):  # PACK: the covariance in the data's units
            cp[unsafe_offset=k] = _nd_mul(s2, cp[unsafe_offset=k])
    var fields = List[ResultArray]()
    fields.append(_put("popt", ans.x, _one(n)))
    if not known:
        for k in range(n * n):  # PACK: scipy's inf where the covariance is not determined
            cp[unsafe_offset=k] = _nd_inf()
    fields.append(cov^)
    if q[unsafe_offset=_I_FULL] != 0:
        var kept = List[Float32](capacity=used)
        for i in range(m):  # PACK: scipy fits without the points left out, so its fvec has none of them
            if len(holes) == 0 or not holes[i]:
                kept.append(fvec[i])
        var ier = leastsq_code(ans.status) if lm else ans.status
        var texts = List[String]()
        texts.append(leastsq_message(ier, xtol, ftol, gtol, limit) if lm else _message(ans.status))
        fields.append(_put_int("nfev", ans.nfev))
        fields.append(_put("fvec", kept, _one(len(kept))))
        fields.append(f5_text_field("mesg", texts, 0))
        fields.append(_put_int("ier", ier))
    var notices = List[String]()
    var categories = List[Int]()
    if not known:
        notices.append(String(_COVARIANCE_NOTICE))
        categories.append(MEMBER_NOTICE_CATEGORY_OPTIMIZE)
    if len(notices) > 0:
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)


def _holes(xs: List[Float32], ys: List[Float32], mut used: Int, where: String) raises -> List[Bool]:
    """scipy's nan_policy='omit': the points i whose ydata or any xdata[..., i] is a NaN; `used` counts the others.
    xdata's last axis is the points', as scipy takes it."""
    var m = len(ys)
    var x_count = len(xs)
    if x_count % m != 0:
        raise Error("ValueError: " + where + ": nan_policy='omit' needs xdata's last axis to be the points of ydata ("
                    + String(m) + "); xdata holds " + String(x_count) + " values")
    var holes = List[Bool](length=m, fill=False)
    used = 0
    for i in range(m):  # admission: the points
        var hole = ys[i] != ys[i]
        for r in range(x_count // m):  # admission: one point's coordinates
            hole = hole or xs[r * m + i] != xs[r * m + i]
        holes[i] = hole
        if not hole:
            used += 1
    if used == 0:
        raise Error("ValueError: `ydata` must not be empty!")
    return holes^


def _fill_holes(mut x: List[Float32], mut y: List[Float32], holes: List[Bool]):
    """A point left out takes the first kept point's coordinates and value: the program stays finite there, whatever
    its domain, and its length stays the program's; the point's weight is 0."""
    var m = len(y)
    var keep = 0
    while holes[keep]:  # admission: the first kept point (`_holes` refused a set without one)
        keep += 1
    for i in range(m):  # admission: the points
        if holes[i]:
            y[i] = y[keep]
            for r in range(len(x) // m):  # admission: one point's coordinates
                x[r * m + i] = x[r * m + keep]


def _has_nan(src: List[Float32]) -> Bool:
    """Whether an array of the call holds a NaN (nan_policy only; an infinity is not one)."""
    for k in range(len(src)):  # admission: the array's words
        if src[k] != src[k]:
            return True
    return False


# ---------------------------------------------------------------- nnls


def _nnls_tall(m: Int, n: Int) -> Bool:
    """Whether nnls reduces its problem by a QR factorization first: [A | b] must be tall (the tree's QR factors a
    matrix of at least as many rows as columns) and within the QR's column limit. A size rule of the factorization, on
    every column alike; no other shape is treated differently.

    THE REDUCTION (audit w749a; on the device whole since lane w759: optimize/lsq_body.mojo `nnls_reduce`): R of the QR
    of [A | b], (n + 1) x (n + 1). Its leading n x n triangle and the first n words of its last column are a
    nonnegative least-squares problem with the SAME minimizer (Q is orthogonal: |A x - b|^2 = |R_A x - d|^2 + tail^2,
    tail the last diagonal word), so the active-set loop that follows reads n words a row and never A again. A and b
    are uploaded as the caller gave them and put side by side on the device; the CPU library runs the host twin of the
    same words."""
    return m > n and n + 1 <= LSQ_QR_MOST_COLUMNS


def _nnls(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """scipy/optimize/_nnls.py `nnls`, in its order."""
    var sa = opt_shape(q, 0)
    var sb = opt_shape(q, 1)
    var a_there = on_device(q[unsafe_offset=I_DTYPE])  # lane w922: A, b on the device are read there; x is the active set's, on the host
    var b_there = on_device(q[unsafe_offset=I_DTYPE + 1])
    if (f5_count(sa) > 0 and not _finite32(a[unsafe_offset=0], f5_count(sa), a_there)) or (
            f5_count(sb) > 0 and not _finite32(a[unsafe_offset=1], f5_count(sb), b_there)):
        raise Error("ValueError: array must not contain infs or NaNs")
    if len(sa) != 2:
        raise Error("ValueError: Expected a 2D array, but the shape of A is " + f5_shape_text(sa))
    if len(sb) > 2 or (len(sb) == 2 and sb[1] != 1):
        raise Error("ValueError: Expected a 1D array,(or 2D with one column), but the, shape of b is "
                    + f5_shape_text(sb))
    var m = sa[0]
    var n = sa[1]
    var rows = f5_count(sb)
    if m != rows:
        raise Error("ValueError: Incompatible dimensions. The first dimension of A is " + String(m)
                    + ", while the shape of b is " + f5_shape_text(_one(rows)))
    var x = f5_field("x", MEMBER_F32, _one(n), True)
    var rnorm = Float32(0)
    if n == 0 or m == 0:
        if m > 0:
            rnorm = nnls_size(a[unsafe_offset=1], m, b_there)
    else:
        var most = q[unsafe_offset=_I_LIMIT] if q[unsafe_offset=_I_LIMIT] > 0 else 3 * n  # scipy: None or 0
        var enough = True
        if _nnls_tall(m, n):
            # audit w749a: the pass over A's rows is one QR on the column's device (`_nnls_tall`'s note); the active set
            # then works on the n x n triangle (n words a row, the parameters' count), on every column the same
            var r = nnls_reduce(a[unsafe_offset=0], a[unsafe_offset=1], m, n, a_there, b_there)
            var wide = n + 1
            var small = List[Float32](length=n * n + n, fill=Float32(0))  # the triangle, then d
            for i in range(n):  # small-loop(over the parameters: the triangle's rows; below the diagonal stays 0)
                for j in range(i, n):  # small-loop(over the parameters)
                    small[i * n + j] = r[i * wide + j]
                small[n * n + i] = r[i * wide + n]
            var tri = lsq_at(Int(small.unsafe_ptr()))
            enough = nnls_solve(tri, tri.unsafe_offset(n * n), n, n, most, lsq_at(f5_addr(x)), rnorm, m, r[n * wide + n])
            _ = len(small)
        else:
            # lane w749b: no more rows than columns (or more columns than the reducing QR takes): A stays on the
            # column's device, which answers the dual and each passive set's factorization (optimize/lsq_body.mojo
            # `nnls_wide`); nothing runs over A on the CPU in a GPU library, so the notice this branch raised is gone
            enough = nnls_wide(a[unsafe_offset=0], a[unsafe_offset=1], m, n, most, lsq_at(f5_addr(x)), rnorm, a_there, b_there)
        if not enough:
            raise Error("RuntimeError: Maximum number of iterations reached.")
    var fields = List[ResultArray]()
    fields.append(x^)
    fields.append(_put_one("rnorm", rnorm))
    f5_mint(fields^, result)


def lsq_fn_run(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Operations 10 .. 12 of the optimize function entry (module note)."""
    if operation == OPTIMIZE_FN_LEAST_SQUARES:
        _least_squares(a, q, f, result)
    elif operation == OPTIMIZE_FN_CURVE_FIT:
        _curve_fit(a, q, f, result)
    else:
        _nnls(a, q, result)
