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
forms are lane w749b's). One problem is one chain of trust-region or active-set steps, each reading the last. For
least_squares and curve_fit the chain's statements over the n unknowns run on the column's own device too (lane w1328:
optimize/lsq_drive_cells.mojo's stages over the solve's strip), and the host keeps the order of the launches
(optimize/lsq_drive.mojo); nnls' active set is host code over n unknowns. What a chain asks of the DATA runs on the
column's own device:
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

WHAT COMES TO THE HOST AND WHAT STAYS (lanes w1278 and w1328, the residency record). Of least_squares and curve_fit
nothing of the unknowns' size crosses during a solve: a start lent on the device (x0, p0) is copied into the solve's
strip there, the steps are taken there, and a call that was lent an array leaves its answers there, the RESULT's own
device words: x, cost, fun, jac, grad, optimality and active_mask; popt, pcov and fvec; leastsq's cov_x
(`_answers_there`, `_fit_there`). The data never crosses: curve_fit's xdata and ydata are read where they lie (lane
w922). WHAT THE HOST READS: the head of the strip, 52 words, between two decisions of the launches' order (about one
read a trial point: optimize/lsq_drive.mojo's module note), from which the status, nfev and njev of the answer are
taken; and what it SENDS UP once: x_scale and bounds given as numbers of the call, and a host start. Audit w1334:
bounds given as tensors on the device are checked and placed there (`_bounds_lent`: one launch, two flags read: whether
a lower bound is not below its upper one, whether a side is finite; scipy's refusals in scipy's words), and a call
that was lent them keeps its answers there; curve_fit's sigma of one error a point (or one error) given there is
inverted there (`lsq_inverse_there`); whether nan_policy has a NaN to act on is found where the data lies
(`_nan32`: one word read), so 'raise' refuses and an infinity alone changes nothing with no word of the data read.
Lane w1343: the points that nan_policy='omit' leaves out are found and cut on the device (two words read: the first kept
point and how many there are), and sigma given as a covariance matrix is factored there (one flag read), of a host call
too: optimize/lsq_admit_there.mojo. A CPU library keeps its lists (`_holes`, `_fill_holes`, `lsq_lower_factor`). A host
call's answers come home once, after the solve, behind ONE wait.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; every function's own words):
  arrays 0  x0 | xdata | A; 1 the lower bounds | ydata | b; 2 the upper bounds | p0; 3 sigma; 4, 5 curve_fit's bounds
  address 10 the x_scale array (float64 values), int 78 its count
  ints  72  the function's UserObjective handle; 79 the method (-1 None, 0 trf, 1 lm, 2 dogbox); 80 the loss;
        84 max_nfev, maxfev or maxiter (-1: None); 77 x_scale's form (0 None, 1 'jac', 2 a number, 3 the array);
        73 absolute_sigma, 74 check_finite (-1 None), 75 nan_policy (0 None, 1 'raise', 2 'omit'); 81, 82, 83 ftol, xtol, gtol given
        (not None); least_squares: 85 tr_solver (1 'lsmr'), and the lengths of tr_options' numbers and keys in 74 and 75
        (addresses 8 and 9); curve_fit: 85 full_output
  floats 0, 1, 2 ftol, xtol, gtol; 3 f_scale; 4 x_scale's number

THE WORD OF A CALL (lane S10e). curve_fit and nnls are float32. least_squares is float32, or with dtype='float64' (int 40, the schema's spellings as
solve_ivp's) float64 on every column: x0, the bounds and args as they were given, the program's numbers as they were written
(usermodel/lower.mojo `um_widen_plan`), the answers float64, by the same methods, solvers and losses. Two things are refused in words: a
program that calls functions of the library, whose replay is a Session's, and a gradient in a recording Session
(optimize/rules_solvers.mojo): a Session's tensors are float32.
Python-free, no state; once per call: one copy of the program's plan and of each array the solve keeps."""
from checks.numerics import _nd_div, _nd_inf
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_count, f5_field, f5_floats, f5_ints, f5_lent, f5_text_field, f5_addr, f5_mint, f5_shape_text,
)
from std.math import ceildiv
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE, MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray
from optimize.fn_shared import (
    A_ARGS, F_ARGS, I_ARGS, opt_args_behind, opt_int, opt_options, opt_shape, opt_where, opt_with_args,
)
from optimize.asked_programs import GivenProgram
from optimize.asked_run import AskedObjective, asked_objective_of
from optimize.lsq_asked import LsqReplay  # lane w1255
from optimize.grouped_jacobian import structure_words  # lane w1354
from optimize.lsq_whole import lsq_lower_factor  # lane w842
from max.gpu.host import DeviceBuffer  # audit w1334: what a call holds on the device to its one wait
from optimize.lsq_body import (
    LsqForm, LsqProblem, LsqSettings, nnls_reduce, nnls_size, nnls_solve, nnls_wide, LSQ_QR_MOST_COLUMNS,
)
from optimize.lsq_steps import lsq_active, lsq_feasible_start, lsq_make_feasible
from optimize.ivp_lent import StepperGiven  # lane S10e: an array of the call in the solve's word, where it lies
from optimize.stepper_call import STEPPER_FLOAT64, stepper_bytes, stepper_dtype, stepper_words
from core.width_num import Num, neps, ninf, nint
from optimize.width_vectors import word_at
from pkpd.width_steps import oint, om, oword
from optimize.lsq_admit_there import OmitThere, lsq_covariance_there  # lane w1343
from core.device_lent import LentAnswers, device_view, publish_words  # lane w1278: least_squares' fun and jac left there
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.device_zero import enqueue_fill_addr  # lane w1328: scipy's inf where a covariance on the device is not determined
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.lent_parts import I_DTYPE, LentParts
from optimize.lsq_device import lsq_device_finite, lsq_device_nan
from optimize.lsq_device import _ctx, lsq_device_kept  # lane w1278 (`_rows_there`)
from optimize.row_answers import opt_rows_launch  # lane w1278: the rows' gather
# lane w1328: the solve's strip and the order of its launches; the head's words the entry reads; the stages it queues
# (audit w1334: bounds and errors that lie on the device, checked and prepared there)
from optimize.lsq_drive import (
    BOUNDS_CROSSED, BOUNDS_FINITE, LsqDrive, lsq_bounds_there, lsq_dogbox, lsq_inverse_there, lsq_lm, lsq_trf,
)
from optimize.lsq_drive_words import (
    DH_COST, DH_NFEV, DH_NJEV, DH_OPTIMALITY, DH_OUTSIDE, DH_RANK, DH_STATUS, DV_HIT, DV_X, OPT_INSIDE, ST_ACTIVE,
    ST_RANK, ST_START, dv_at,
)
from optimize.lsq_lsmr_body import LsmrSettings, lsmr_defaults
from optimize.lsq_cells import lsq_at, LSQ_BAD_START, LOSS_LINEAR, WEIGHT_NONE, WEIGHT_ROWS, WEIGHT_LOWER
from usermodel.jacobian import replayed_plan
from usermodel.lower import um_plan_header, um_bind_first_input, um_widen_plan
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
comptime _I_WORD = 40           # least_squares' dtype (the schema's spellings: 0 None, 1 'float32', 2 'float64'; no array of it has these extents)
comptime _ADDRESSES = 18        # the addresses of a request of this table
comptime _A_SPARSITY = 3        # least_squares' jac_sparsity (float32, on the host)
comptime _I_SPARSITY_ROWS = 32  # and its two extents, where array 3's stand (64 to 71 are the extents of args, of up to eight axes)
comptime _F_FTOL = 0
comptime _F_XTOL = 1
comptime _F_GTOL = 2
comptime _F_F_SCALE = 3
comptime _F_X_SCALE = 4
#: least_squares with 'lm' as leastsq asks for it (optimize/inner_call.mojo): the first step's factor, 0 (every other
#: request's) for scipy's 100
comptime LSQ_F_FACTOR = 5
#: least_squares with 'lm' as leastsq's full_output asks for it (lane w1328): not 0: answer cov_x too, (J^T J)^-1 of the
#: solve's last model where the Jacobian has full rank (no field where it has not)
comptime LSQ_F_COV = 6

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


def _side[W: DType](a: F5IntPtr, q: F5IntPtr, slot: Int, n: Int, none: Scalar[W], mut dst: List[Scalar[W]]) raises:
    """One side of scipy's bounds (`prepare_bounds`): absent `none`, one number for every variable, or n of them."""
    if a[unsafe_offset=slot] == 0:
        for _ in range(n):  # admission: the variables
            dst.append(none)
        return
    var shape = opt_shape(q, slot)
    var count = f5_count(shape)
    if len(shape) > 1 or (len(shape) == 1 and count != n):
        raise Error("ValueError: Inconsistent shapes between bounds and `x0`.")
    var src = stepper_words[W](a[unsafe_offset=slot])
    for k in range(n):  # admission: the variables' bounds
        dst.append(src[unsafe_offset=k] if len(shape) == 1 else src[unsafe_offset=0])


def _bounds[W: DType = DType.float32](a: F5IntPtr, q: F5IntPtr, lower: Int, upper: Int, n: Int, mut bounded: Bool) raises -> List[Scalar[W]]:
    """lb then ub (2 n words); `bounded`: some side is finite."""
    var b = List[Scalar[W]](capacity=2 * n)
    var none = ninf[W]()
    _side[W](a, q, lower, n, (-none).w, b)
    _side[W](a, q, upper, n, none.w, b)
    bounded = False
    for k in range(n):  # admission: the variables' bounds
        var low = Num[W](b[k])
        var high = Num[W](b[n + k])
        if not (low < high):
            raise Error("ValueError: Each lower bound must be strictly less than each upper bound.")
        if low > -none or high < none:
            bounded = True
    return b^


def _side_words(a: F5IntPtr, q: F5IntPtr, slot: Int, n: Int) raises -> Int:
    """The words one side of the bounds is given in: 0 absent, 1 one number for every variable, or n (`_side`'s rule
    and its refusal)."""
    if a[unsafe_offset=slot] == 0:
        return 0
    var shape = opt_shape(q, slot)
    if len(shape) > 1 or (len(shape) == 1 and f5_count(shape) != n):
        raise Error("ValueError: Inconsistent shapes between bounds and `x0`.")
    return n if len(shape) == 1 else 1


def _bounds_lent[W: DType = DType.float32](a: F5IntPtr, q: F5IntPtr, lower: Int, upper: Int, n: Int, mut bounded: Bool,
                                           mut held: List[DeviceBuffer[W]]) raises -> List[Scalar[W]]:
    """`_bounds` of a call that was lent a side of its bounds as a tensor on the device (audit w1334; arrays `lower`
    and `upper`, their dtype words I_DTYPE + the array's number): scipy's two tests are made where the bounds lie
    (optimize/lsq_drive.mojo `lsq_bounds_there`: one launch, two flags read, no bound read) and refused in scipy's
    words; the bounds, placed side by side on the device with the feasible start behind them, are appended to `held`,
    from which the solve's strip takes them (`LsqDrive.bounds_from`). The list answered holds NO bound (-inf, inf): the
    host decides nothing by a bound of such a call (the start's place is the START stage's, the active mask the ACTIVE
    stage's)."""
    var lows = _side_words(a, q, lower, n)
    var highs = _side_words(a, q, upper, n)
    var marks = lsq_bounds_there(a[unsafe_offset=lower], lows, on_device(q[unsafe_offset=I_DTYPE + lower]),
                                 a[unsafe_offset=upper], highs, on_device(q[unsafe_offset=I_DTYPE + upper]), n, held)
    if (marks & BOUNDS_CROSSED) != 0:
        raise Error("ValueError: Each lower bound must be strictly less than each upper bound.")
    bounded = (marks & BOUNDS_FINITE) != 0
    var none = ninf[W]()
    var b = List[Scalar[W]](length=2 * n, fill=(-none).w)
    for k in range(n):  # admission: the upper side's stand-ins
        b[n + k] = none.w
    return b^


@always_inline
def _lent_side(a: F5IntPtr, q: F5IntPtr, slot: Int) -> Bool:
    """Whether a side of the bounds was given as a tensor on the device (one bit test)."""
    return a[unsafe_offset=slot] != 0 and on_device(q[unsafe_offset=I_DTYPE + slot])


def _scale[W: DType = DType.float32](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, n: Int, lm: Bool, mut jac: Bool) raises -> List[Scalar[W]]:
    """scipy's `check_x_scale`: n factors, 1 for None with trf; `jac`: the columns' norms scale (None with lm)."""
    var form = q[unsafe_offset=_I_X_SCALE]
    jac = form == 1 or (form == 0 and lm)
    var s = List[Scalar[W]](length=n, fill=oint[W](1))
    if form < 2:
        return s^
    if form == 3 and q[unsafe_offset=_I_X_SCALE_COUNT] != n:
        raise Error("ValueError: Inconsistent shapes between `x_scale` and `x0`.")
    for k in range(n):  # admission: the variables' scales
        var v = f[unsafe_offset=_F_X_SCALE]
        if form == 3:
            v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_X_SCALE])[unsafe_offset=k]
        s[k] = oword[W](v)
        if not (Num[W](s[k]) > nint[W](0)) or not (Num[W](s[k]) < ninf[W]()):
            raise Error("ValueError: `x_scale` must be 'jac' or array_like with positive numbers.")
    return s^


def _tolerance[W: DType = DType.float32](given: Bool, v: Float64) -> Scalar[W]:
    """scipy's tolerance in the solve's word: 0 (never met) for None or one under float64's epsilon, else at least the word's
    epsilon, below which a relative change of its values does not show."""
    if not given or not (v >= _EPS64):
        return oint[W](0)
    var t = Num[W](oword[W](v))
    return t.w if t > neps[W]() else neps[W]().w


def _f_scale[W: DType = DType.float32](f: F5FloatPtr, where: String) raises -> Scalar[W]:
    var v = Num[W](oword[W](f[unsafe_offset=_F_F_SCALE]))
    if not (v > nint[W](0)) or not (v < ninf[W]()):
        raise Error("ValueError: " + where + ": f_scale must be a positive number, got " + String(f[unsafe_offset=_F_F_SCALE]))
    return v.w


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


def _put[W: DType](name: String, src: List[Scalar[W]], shape: List[Int]) -> ResultArray:
    """One field of a list's words, in their width."""
    var field = f5_field(name, stepper_dtype[W](), shape, False)
    var dst = stepper_words[W](f5_addr(field))
    for k in range(len(src)):  # PACK: the field's words
        dst[unsafe_offset=k] = src[k]
    return field^


def _put_one[W: DType](name: String, v: Scalar[W]) -> ResultArray:
    var field = f5_field(name, stepper_dtype[W](), List[Int](), False)
    stepper_words[W](f5_addr(field))[unsafe_offset=0] = v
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


def _rows_there[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], fun_at: Int, jac_at: Int) raises:
    """fun and jac of a call that keeps its answers on the device (lane w1278): the rows [J | r] at the solve's x, which
    lies in its strip (lane w1328: nothing goes up for them), are made by the launches a host call's are made by, and
    parted THERE, by two launches of the rows' gather (optimize/row_answers.mojo), into the RESULT's own device words: the
    points' residuals at device `fun_at`, the points x n Jacobian at device `jac_at` (0: not asked: curve_fit's fvec is
    the residuals alone). No row comes home. Enqueued: the caller waits once for all its answers. A CPU library, lent
    nothing on a device, compiles none of it."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var n = problem.n
        var m = problem.points
        var ctx = _ctx()
        problem.rows_queue(drive.words, dv_at(n, DV_X), False)
        var drows = lsq_device_kept(problem.dev, False)
        var fun = device_view[W](ctx, fun_at, m)
        opt_rows_launch[W](ctx, drows, fun, n, 1, n + 1, m)
        publish_words(ctx, fun_at, m, stepper_dtype[W]())
        if jac_at != 0:
            var jac = device_view[W](ctx, jac_at, m * n)
            opt_rows_launch[W](ctx, drows, jac, 0, n, n + 1, m)
            publish_words(ctx, jac_at, m * n, stepper_dtype[W]())
            _ = jac^  # a view: the words are the answer's own
        _ = fun^
        _ = drows^  # (the solve's own buffer, held to its end)


def _answers_there[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], mut made: LentAnswers, m: Int, full: Bool) raises:
    """least_squares' answers of a call that was lent an array, left on the device (lane w1328): x, cost, fun, jac,
    grad, optimality and active_mask as the RESULT's own device words, the first seven fields, each copied or gathered
    there from the solve's words and published; `full` (leastsq's full_output, a Jacobian of full rank): cov_x behind the
    RESULT's host fields, from the solve's last model. One wait for all of them, `look`'s, which brings the head as the
    solve left it (lm: its END stage's optimality and njev). A CPU library compiles none of it."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var n = problem.n
        var jshape: List[Int] = [m, n]
        var scratch = List[DeviceBuffer[W]]()  # the covariance's own words, to the wait below
        var word = stepper_dtype[W]()
        var bytes = stepper_bytes[W]()
        drive.stage[ST_ACTIVE](problem)
        drive.leave(dv_at(n, DV_X), n, made.make("x", word, _one(n), bytes * n, 0))
        drive.leave(DH_COST, 1, made.make("cost", word, List[Int](), bytes, 0))
        var fun_at = made.make("fun", word, _one(m), bytes * m, 0)
        var jac_at = made.make("jac", word, jshape, bytes * m * n, 0)
        drive.leave_grad(problem, made.make("grad", word, _one(n), bytes * n, 0))
        drive.leave(DH_OPTIMALITY, 1, made.make("optimality", word, List[Int](), bytes, 0))
        drive.leave_codes(dv_at(n, DV_HIT), n, made.make("active_mask", MEMBER_I32, _one(n), 4 * n, 0))
        if full:
            var square: List[Int] = [n, n]
            var cov_at = made.make("cov_x", word, square, bytes * n * n, 5)  # (behind nfev, njev, status, message, success)
            problem.model.covariance_there(cov_at, scratch)
            publish_words(_ctx(), cov_at, n * n, word)
        _rows_there(problem, drive, fun_at, jac_at)  # (after the covariance: of a problem that is not reduced the rows are the model)
        drive.look()
        _ = len(scratch)  # read by the launches above: named after the wait


def _fit_there(mut problem: LsqProblem[DType.float32], mut drive: LsqDrive[DType.float32], mut made: LentAnswers, mut omitted: OmitThere, m: Int,
               used: Int, lm: Bool, asked_cov: Bool, absolute: Bool, full_output: Bool) raises -> Bool:
    """curve_fit's answers of a call that was lent an array, left on the device (lane w1328): popt from the solve's
    strip; pcov from the solve's last model, (J^T J)^-1 where the Jacobian has full rank (the RANK stage's word, one
    read), its generalized inverse after trf and dogbox where it has not, times the residuals' variance unless
    `absolute`, or scipy's inf where it is not determined (`asked_cov` False: no more points than parameters; lm
    without full rank); `full_output`: fvec, the residuals, behind nfev (scipy fits without the points left out, so of a
    call that leaves some out, `omitted`, the kept points' alone). Whether the covariance is known is answered. One wait
    for all of them."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
    else:
        var n = problem.n
        var ctx = _ctx()
        var square: List[Int] = [n, n]
        var scratch = List[DeviceBuffer[DType.float32]]()  # the covariance's own words, to the wait below
        var known = False
        var full = False
        if asked_cov:
            drive.stage[ST_RANK](problem)
            drive.look()
            full = drive.code(DH_RANK) != 0
        drive.leave(dv_at(n, DV_X), n, made.make("popt", MEMBER_F32, _one(n), 4 * n, 0))
        var cov_at = made.make("pcov", MEMBER_F32, square, 4 * n * n, 0)
        if full:
            problem.model.covariance_there(cov_at, scratch)
            known = True
        elif asked_cov and not lm:
            # scipy's after least_squares; its lm answers inf
            problem.model.pseudo_covariance_there(cov_at, problem.points)
            known = True
        if known and not absolute:
            drive.scale_there(cov_at, n * n, used - n)  # the covariance in the data's units
        elif known:
            publish_words(ctx, cov_at, n * n, MEMBER_F32)
        else:
            enqueue_fill_addr[DType.float32](ctx, cov_at, n * n, _nd_inf())
        if full_output and omitted.on:
            problem.rows_queue(drive.words, dv_at(n, DV_X), False)
            var drows = lsq_device_kept(problem.dev, False)
            omitted.residuals_there(drows, n + 1, made.make("fvec", MEMBER_F32, _one(used), 4 * used, 1))
            _ = drows^  # (the solve's own buffer, held to its end)
        elif full_output:
            _rows_there(problem, drive, made.make("fvec", MEMBER_F32, _one(m), 4 * m, 1), 0)  # (behind nfev)
        ctx.synchronize()
        _ = len(scratch)  # read by the launches above: named after the wait
        return known


def _tr_settings[W: DType](a: F5IntPtr, q: F5IntPtr, lm: Bool, dogbox: Bool, sparse: Bool, where: String,
                           mut notices: List[String]) raises -> LsmrSettings[W]:
    """tr_solver, and tr_options for 'lsmr' ('exact', and method 'lm', do not read them, as scipy's): scipy's lsmr's
    own keywords, and trf's regularize."""
    var t = lsmr_defaults[W]((q[unsafe_offset=_I_TR_SOLVER] == 1 or sparse) and not lm)
    if not t.on:
        return t^
    var v = opt_options(a, q, _I_TR_COUNT, _I_TR_KEYS)
    for k in range(len(v.keys)):  # small-loop(the caller's option keys: a handful)
        var number = Num[W](oword[W](v.values[k]))
        var x = number.w
        if v.keys[k] == "maxiter":
            t.maxiter = opt_int(v.values[k], "tr_options['maxiter']", where)
            if t.maxiter < 1 or t.maxiter > _MOST:
                raise Error("ValueError: " + where + ": tr_options['maxiter'] must be in [1, 16777216], got "
                            + String(t.maxiter))
            continue
        if not (number >= nint[W](0)) or not (number < ninf[W]()):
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
            t.regularize = number != nint[W](0)
            if dogbox:
                notices.append("The keyword 'regularize' in `tr_options` is not relevant for 'dogbox' method.")
        elif v.keys[k] == "show":
            if number != nint[W](0):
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
    # (the form of a problem reads the plan's float32 words; a float64 solve then takes them widened, and args' numbers as they were given)
    var form = LsqForm(plan^, asked.on or a[unsafe_offset=_A_SPARSITY] != 0)
    if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:  # lane S10e: which word, one test a call
        if asked.on:
            raise Error("ValueError: " + where + ": dtype='float64' takes a program of mojolearn.ops alone; this one calls functions of the library, whose "
                        + "numbers are a Session's, float32")
        var words = um_widen_plan(form.pp, given.wide)
        _args_as_given(a, q, f, len(args), words)
        _in_word[DType.uint64](a, q, f, result, where, form, words^, asked, there, args^)
    else:
        var words = form.take()
        _in_word[DType.float32](a, q, f, result, where, form, words^, asked, there, args^)


def _args_as_given(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, count: Int, mut words: List[UInt64]):
    """The `count` numbers of args, a bound plan's last words (`opt_with_args`), as the float64 numbers the call gave (`opt_args` rounded them for
    a float32 program). Args on the device are float32 there."""
    var first = len(words) - count
    for k in range(count):  # admission: args' numbers, once per call
        var number = f[unsafe_offset=F_ARGS] if q[unsafe_offset=I_ARGS] < 0 else f5_floats(a[unsafe_offset=A_ARGS])[unsafe_offset=k]
        words[first + k] = oword[DType.uint64](number)


def _in_word[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int, where: String, form: LsqForm, var words: List[Scalar[W]],
                       mut asked: AskedObjective, there: LentParts, var args: List[Float32]) raises:
    """least_squares in the word W: x0 and the bounds in that width where they lie (themselves where they came in it: optimize/ivp_lent.mojo
    `StepperGiven`), the numbers of args on the device too."""
    var x0 = StepperGiven[W](a[unsafe_offset=0], f5_count(opt_shape(q, 0)) if a[unsafe_offset=0] != 0 else 0, q[unsafe_offset=I_DTYPE])
    var lower = StepperGiven[W](a[unsafe_offset=1], f5_count(opt_shape(q, 1)) if a[unsafe_offset=1] != 0 else 0, q[unsafe_offset=I_DTYPE + 1])
    var upper = StepperGiven[W](a[unsafe_offset=2], f5_count(opt_shape(q, 2)) if a[unsafe_offset=2] != 0 else 0, q[unsafe_offset=I_DTYPE + 2])
    var addresses = List[Int](capacity=_ADDRESSES)
    for k in range(_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(a[unsafe_offset=k])
    addresses[0] = x0.address
    addresses[1] = lower.address
    addresses[2] = upper.address
    var behind = StepperGiven[W](there.address[0] if there.any() else 0, there.count[0] if there.any() else 0, DEVICE_ARRAY_BIT | MEMBER_F32)
    _solve[W](f5_ints(Int(addresses.unsafe_ptr())), q, f, result, where, form, words^, asked, behind.address, there.count[0] if there.any() else 0,
              args^)
    _ = len(addresses)  # (read through their addresses by the solve, which has waited)
    _ = x0^
    _ = lower^
    _ = upper^
    _ = behind^


def _solve[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int, where: String, form: LsqForm, var words: List[Scalar[W]],
                     mut asked: AskedObjective, args_at: Int, args_there: Int, var args: List[Float32]) raises:
    """`_least_squares` behind its program: `form` and `words`, what the solve runs of it; the `args_there` numbers of args that lie on the device,
    at `args_at` in the word W (0: none do)."""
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
    # audit w1334: bounds given as tensors on the device are checked and placed there (`_bounds_lent`); one bit test a
    # side, and a call with host bounds does what it did
    var bounds_there = List[DeviceBuffer[W]]()
    var lent_bounds = _lent_side(a, q, 1) or _lent_side(a, q, 2)
    var bounds = List[Scalar[W]]()
    if lent_bounds:
        bounds = _bounds_lent[W](a, q, 1, 2, n, bounded, bounds_there)
    else:
        bounds = _bounds[W](a, q, 1, 2, n, bounded)
    if lm and bounded:
        raise Error("ValueError: Method 'lm' doesn't support bounds.")
    # lane w1328: a start lent on the device (the schema's "device_read") stays there: it is copied into the solve's
    # strip on the device (`LsqDrive`), where the steps are taken, and whether it lies inside the bounds is the START
    # stage's flag, read with the first cost. (Lane w1278 brought it home, counted.) One bit test a call
    var x_there = on_device(q[unsafe_offset=I_DTYPE])
    var x = List[Scalar[W]]()
    if not x_there:
        x = f5_lent[W](a[unsafe_offset=0], n)
        for k in range(0 if lent_bounds else n):  # admission: the start inside the bounds (bounds on the device: the START stage's flag)
            if not (Num[W](x[k]) >= Num[W](bounds[k]) and Num[W](x[k]) <= Num[W](bounds[n + k])):
                raise Error("ValueError: Initial guess is outside of provided bounds")
    var jac = False
    var scale = _scale[W](a, q, f, n, lm, jac)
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
    var d = form.n
    if d != n:
        raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the program of fun takes "
                    + String(d) + " (the words of its inputs)")
    var m = form.points
    if lm and m < n:
        raise Error("ValueError: Method 'lm' doesn't work when the number of residuals is less than the number of "
                    + "variables.")
    var o = LsqSettings[W](_tolerance[W](q[unsafe_offset=_I_FTOL_GIVEN] != 0, f[unsafe_offset=_F_FTOL]),
                           _tolerance[W](q[unsafe_offset=_I_XTOL_GIVEN] != 0, f[unsafe_offset=_F_XTOL]),
                           _tolerance[W](q[unsafe_offset=_I_GTOL_GIVEN] != 0, f[unsafe_offset=_F_GTOL]), q[unsafe_offset=_I_LOSS], _f_scale[W](f, where), jac,
                           _limit(q, 100 * n, "max_nfev", where))
    var dogbox = q[unsafe_offset=_I_METHOD] == _DOGBOX
    # lane w1354: jac_sparsity, with scipy's three rules of it
    var structure = List[Scalar[W]]()
    if a[unsafe_offset=_A_SPARSITY] != 0:
        if lm:
            raise Error("ValueError: method='lm' does not support `jac_sparsity`.")
        if q[unsafe_offset=_I_TR_SOLVER] == 2:
            raise Error("ValueError: tr_solver='exact' is incompatible with `jac_sparsity`.")
        if asked.on:
            raise Error("ValueError: " + where + ": the program of fun calls functions of the library, whose derivative is a pull a residual: it "
                        + "takes no jac_sparsity")
        if q[unsafe_offset=_I_SPARSITY_ROWS] != m or q[unsafe_offset=_I_SPARSITY_ROWS + 1] != n:
            raise Error("ValueError: `jac_sparsity` has wrong shape.")
        structure = structure_words[W](a[unsafe_offset=_A_SPARSITY], m, n)
    # (SciPy: a structure asks for 'lsmr' where no solver was named)
    var inner = _tr_settings[W](a, q, lm, dogbox, len(structure) > 0, where, notices)
    # scipy's `make_strictly_feasible` of a start on a bound, for trf (dogbox starts on a bound as it is given). Audit
    # w1334: of a host start with host bounds it is made HERE, as before lane w1328 (which launched the START stage
    # for every call, a launch such a call did not pay); the START stage is launched only where the start, or the
    # bounds it is tested against, lie on the device
    var inside = bounded and not dogbox
    var start_there = x_there or lent_bounds
    if inside and not start_there:
        lsq_make_feasible[W](word_at[W](Int(x.unsafe_ptr())), word_at[W](Int(bounds.unsafe_ptr())),
                             word_at[W](Int(bounds.unsafe_ptr())).unsafe_offset(n), n, False)
    var problem = LsqProblem[W](form, words^, List[Scalar[W]](), List[Scalar[W]](length=1, fill=oint[W](1)), WEIGHT_NONE,
                                inner.on and not lm, structure^)
    if args_there > 0:
        problem.lend(args_at, args_there, 0)  # (the plan's last constants, or the replay's one given input)
    # lane w749b: the data is read through `problem` on the column's own device (optimize/lsq_body.mojo `LsqProblem`).
    # Lane w1328: the unknowns are the solve's strip's, on the same column (optimize/lsq_drive.mojo). Of a call that was
    # lent an array (its start, or args) the answers stay there, the RESULT's own device words (`made`): x, cost, fun,
    # jac, grad, optimality and active_mask, in their places; a host call's come home once, after the solve. The
    # status and the two counts are the head's words, which the host reads in both
    var kept = (x_there or args_there > 0 or lent_bounds) and m > 0
    var made = LentAnswers(kept)
    var jshape: List[Int] = [m, n]
    var factor = oword[W](f[unsafe_offset=LSQ_F_FACTOR]) if f[unsafe_offset=LSQ_F_FACTOR] != 0.0 else oint[W](100)
    var with_cov = lm and f[unsafe_offset=LSQ_F_COV] != 0.0  # (leastsq's full_output, through optimize/inner_call.mojo)
    var fields = List[ResultArray]()  # the fields before nfev: a host call's; of a call that keeps its answers, none
    var cov = List[ResultArray]()     # leastsq's cov_x of a host call, where the Jacobian has full rank
    var status = 0
    var nfev = 0
    var njev = 0
    var x_place = dv_at(n, DV_X)
    try:
        if asked.on:
            problem.replays(LsqReplay[W](asked.path, where, n, m, 0, args^))
        problem.open(o.loss, o.f_scale)
        var drive = LsqDrive[W](n, m, o, x, a[unsafe_offset=0] if x_there else 0, scale, bounds, bounded, lm, factor, inner,
                                dogbox)
        if lent_bounds:
            drive.bounds_from(bounds_there[0], False)
        if start_there:
            drive.stage[ST_START](problem, OPT_INSIDE if inside else 0)
        if lm:
            lsq_lm(problem, drive, o)
        elif dogbox:
            lsq_dogbox(problem, drive, o, inner)
        else:
            lsq_trf(problem, drive, o, inner, bounded)
        if drive.code(DH_OUTSIDE) != 0:
            raise Error("ValueError: Initial guess is outside of provided bounds")
        status = drive.code(DH_STATUS)
        if status != LSQ_BAD_START:
            if kept:
                # (whether the Jacobian has full rank is the RANK stage's word: one read, which the answers' places
                # depend on)
                var full = False
                if with_cov:
                    drive.stage[ST_RANK](problem)
                    drive.look()
                    full = drive.code(DH_RANK) != 0
                _answers_there(problem, drive, made, m, full)
            else:
                var active = f5_field("active_mask", MEMBER_I32, _one(n), True)
                var fun = f5_field("fun", stepper_dtype[W](), _one(m), False)
                var jac = f5_field("jac", stepper_dtype[W](), jshape, False)
                if with_cov:
                    # (audit w1334: the covariance itself says whether the Jacobian has full rank, scipy's None for
                    # another: the RANK stage and its read were made before it for nothing. Before the rows: of a
                    # problem that is not reduced the rows are the model)
                    var square: List[Int] = [n, n]
                    var c = f5_field("cov_x", stepper_dtype[W](), square, False)
                    if problem.covariance(word_at[W](f5_addr(c))):
                        cov.append(c^)
                # audit w1334: ONE wait for the rows, the solution, the gradient and the head as the solve left it
                # (lm: its END stage's optimality and njev); before, each waited for itself
                var rows = problem.answer_queue(drive.words, x_place)
                var solution = drive.take_queue(x_place, n)
                var gradient = drive.grad_queue(problem)
                var codes = List[Scalar[W]]()  # bounds that lie on the device (no residual: nothing is kept there)
                if bounded and lent_bounds:
                    drive.stage[ST_ACTIVE](problem)
                    codes = drive.take_queue(dv_at(n, DV_HIT), n)
                drive.look()
                if bounded and lent_bounds:
                    var mask = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(active))
                    for k in range(n):  # PACK: the active mask's codes
                        mask[unsafe_offset=k] = Int32(Num[W](codes[k]).count())
                elif bounded:
                    lsq_active[W](word_at[W](Int(solution.unsafe_ptr())), word_at[W](Int(bounds.unsafe_ptr())),
                                  word_at[W](Int(bounds.unsafe_ptr())).unsafe_offset(n), n, o.xtol,
                                  MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(active)))
                problem.answer_part(rows, word_at[W](f5_addr(fun)), word_at[W](f5_addr(jac)))
                fields.append(_put("x", solution, _one(n)))
                fields.append(_put_one("cost", drive.h(DH_COST).w))
                fields.append(fun^)
                fields.append(jac^)
                fields.append(_put("grad", gradient, _one(n)))
                fields.append(_put_one("optimality", drive.h(DH_OPTIMALITY).w))
                fields.append(active^)
            nfev = drive.code(DH_NFEV)
            njev = drive.code(DH_NJEV)
        problem.count_crossed()
        drive.close()
    finally:
        problem.close()
    _ = len(bounds)
    _ = len(scale)
    _ = len(x)
    _ = len(bounds_there)  # (the bounds on the device: read by the strip's copy, named past the solve)
    if status == LSQ_BAD_START:
        raise Error("ValueError: Residuals are not finite in the initial point.")
    var ok = f5_field("success", MEMBER_U8, List[Int](), True)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(ok))[unsafe_offset=0] = UInt8(1) if status > 0 else UInt8(0)
    var texts = List[String]()
    texts.append(_message(status))
    fields.append(_put_int("nfev", nfev))
    fields.append(_put_int("njev", njev))
    fields.append(_put_int("status", status))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(ok^)
    if len(cov) > 0:
        fields.append(cov.pop())
    made.give_into(fields)  # (published and waited for above; nothing for a host call)
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER)
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- curve_fit


def _start(bounds: List[Float32], n: Int) -> List[Float32]:
    """scipy's `_initialize_feasible`: 1, the middle of two finite bounds, or 1 inside a single one."""
    var p = List[Float32](length=n, fill=Float32(1))
    for k in range(n):  # admission: the parameters
        p[k] = lsq_feasible_start[DType.float32](bounds[k], bounds[n + k]).w  # (the one body: bounds on the device take it there)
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


def _nan32(address: Int, count: Int, there: Bool) raises -> Bool:
    """Whether `count` float32 words hold a NaN (nan_policy only; an infinity is not one): the host's scan, or the
    device's over words that lie there (audit w1334: one launch and one word read; before, such data came home for
    the scan)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:
            return lsq_device_nan(address, count)
    var src = _U(unsafe_from_address=address)
    for k in range(count):  # admission: the array's words
        if src[unsafe_offset=k] != src[unsafe_offset=k]:
            return True
    return False


def _points_last(x_count: Int, m: Int, where: String) raises:
    """nan_policy='omit' cuts points: xdata's last axis is the points', as scipy takes it."""
    if x_count % m != 0:
        raise Error("ValueError: " + where + ": nan_policy='omit' needs xdata's last axis to be the points of ydata ("
                    + String(m) + "); xdata holds " + String(x_count) + " values")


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
    # lane w922: xdata and ydata that lie on the device are tested there and read there (`x_there`, `y_there`).
    # Audit w1334: whether nan_policy has a NaN to act on is found where the data lies too (`_nan32`: of data on the
    # device one launch and one word read): 'raise' refuses, and an infinity alone leaves no point out, with no word
    # of the data read (before, data that was not finite came home for that test). Lane w1343: the points 'omit' leaves
    # out are cut on the device in a GPU library (`omitted`), whose data then lies there, a host call's too; `holes` is a
    # CPU library's
    var x_there = on_device(q[unsafe_offset=I_DTYPE])
    var y_there = on_device(q[unsafe_offset=I_DTYPE + 1])
    var finite = _finite32(a[unsafe_offset=1], m, y_there) and _finite32(a[unsafe_offset=0], x_count, x_there)
    if check and not finite:
        raise Error("ValueError: array must not contain infs or NaNs")
    var holes = List[Bool]()  # nan_policy='omit': the points left out (empty: none)
    var used = m              # the points that count
    var looks = False         # 'omit', and a NaN is there
    if not check and not finite and q[unsafe_offset=_I_NAN_POLICY] != 0:
        looks = _nan32(a[unsafe_offset=1], m, y_there) or _nan32(a[unsafe_offset=0], x_count, x_there)
        if looks and q[unsafe_offset=_I_NAN_POLICY] == _RAISE:
            raise Error("ValueError: The input contains nan values")
    var lent = x_there or y_there  # the call was lent an array: its answers stay on the device
    var x_at = a[unsafe_offset=0]
    var y_at = a[unsafe_offset=1]
    # the data as lists the solve owns; of words on the device none: they stand behind the plan's (usermodel/lower.mojo
    # `um_bind_first_input`'s `behind`; optimize/lsq_device.mojo `lsq_device_open`; lane w996)
    var data = List[Float32]()
    var ydata = List[Float32]()
    var omitted = OmitThere()
    if looks:
        _points_last(x_count, m, where)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            data = _taken(x_at, x_count)
            ydata = _taken(y_at, m)
            holes = _holes(data, ydata, used)
            _fill_holes(data, ydata, holes)
        else:
            omitted.cut(x_at, x_count, x_there, y_at, m, y_there)
            used = omitted.used
            if used == 0:
                raise Error("ValueError: `ydata` must not be empty!")
            x_at = omitted.x_at()
            y_at = omitted.y_at()
            x_there = True
            y_there = True
    else:
        if not x_there:
            data = _taken(x_at, x_count)
        if not y_there:
            ydata = _taken(y_at, m)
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
    # audit w1334: bounds given as tensors on the device are checked and placed there, as least_squares' (and with no
    # p0 the feasible start is made there too: `LsqDrive.bounds_from`)
    var bounds_there = List[DeviceBuffer[DType.float32]]()
    var lent_bounds = _lent_side(a, q, 4) or _lent_side(a, q, 5)
    var bounds = List[Float32]()
    if lent_bounds:
        bounds = _bounds_lent(a, q, 4, 5, n, bounded, bounds_there)
    else:
        bounds = _bounds(a, q, 4, 5, n, bounded)
    # lane w1328: p0 lent on the device stays there, as least_squares' x0 does (the START stage says whether it lies
    # inside the bounds)
    var p_there = a[unsafe_offset=2] != 0 and on_device(q[unsafe_offset=I_DTYPE + 2])
    var p = List[Float32]()
    if a[unsafe_offset=2] != 0:
        if f5_count(opt_shape(q, 2)) != n:
            raise Error("ValueError: " + where + ": p0 holds " + String(f5_count(opt_shape(q, 2)))
                        + " parameters; the program of f takes " + String(n) + " beside xdata")
        if not p_there:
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
    # sigma: the errors (one, or one a point), or the covariance matrix. Audit w1334: errors given as a tensor on the
    # device are inverted there (`lsq_inverse_there`: the weights the solve reads, made where it reads them). Lane w1343:
    # so are the errors of a fit that leaves points out, and a covariance matrix is factored on the device in a GPU
    # library, whichever side it was given on
    var weight = WEIGHT_NONE
    var w = List[Float32](length=1, fill=Float32(1))
    var weights_there = List[DeviceBuffer[DType.float32]]()
    var w_at = 0  # the weights' device address, where they were made there
    if a[unsafe_offset=3] != 0:
        var s = opt_shape(q, 3)
        var count = f5_count(s)
        var s_there = on_device(q[unsafe_offset=I_DTYPE + 3])
        var s_at = a[unsafe_offset=3]
        lent = lent or s_there
        if count == 1 or (len(s) == 1 and count == m):
            weight = WEIGHT_ROWS
            if omitted.on:
                w_at = omitted.weights(s_at, count, s_there, weights_there)
            elif s_there:
                w_at = lsq_inverse_there(s_at, count, m, weights_there)
            elif count == m:
                w = _inverses(s_at, m)
            else:
                w = List[Float32](length=m, fill=_nd_div(Float32(1), _U(unsafe_from_address=s_at)[unsafe_offset=0]))
        elif len(s) == 2 and s[0] == m and s[1] == m:
            weight = WEIGHT_LOWER
            var definite = False
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                w = _taken(s_at, m * m)
                for i in range(m if len(holes) > 0 else 0):  # admission: a point left out is independent of the others
                    for j in range(m):  # admission: one row
                        if holes[i] or holes[j]:
                            w[i * m + j] = Float32(1) if i == j else Float32(0)
                definite = lsq_lower_factor(w, m)
            else:
                w_at = lsq_covariance_there(s_at, m, s_there, omitted, weights_there)
                definite = w_at != 0
            if not definite:
                raise Error("ValueError: `sigma` must be positive definite.")
        else:
            raise Error("ValueError: `sigma` has incorrect shape.")
    elif omitted.on:
        weight = WEIGHT_ROWS
        w_at = omitted.weights(0, 0, False, weights_there)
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
    var start_there = p_there or lent_bounds  # the start, or the bounds it is tested against, lie on the device: the START stage's
    for k in range(0 if start_there else n):  # admission: the start inside the bounds
        if not (p[k] >= bounds[k] and p[k] <= bounds[n + k]):
            raise Error("ValueError: Initial guess is outside of provided bounds")
    var jac = False
    var scale = _scale(a, q, f, n, lm, jac)
    var small = Float64(1.49012e-8) if lm else Float64(1e-8)
    var ftol = f[unsafe_offset=_F_FTOL] if q[unsafe_offset=_I_FTOL_GIVEN] != 0 else small
    var xtol = f[unsafe_offset=_F_XTOL] if q[unsafe_offset=_I_XTOL_GIVEN] != 0 else small
    var gtol = f[unsafe_offset=_F_GTOL] if q[unsafe_offset=_I_GTOL_GIVEN] != 0 else (Float64(0) if lm else Float64(1e-8))
    var limit = _limit(q, 200 * (n + 1) if lm else 100 * n, "maxfev", where)
    var o = LsqSettings[DType.float32](_tolerance(True, ftol), _tolerance(True, xtol), _tolerance(True, gtol), q[unsafe_offset=_I_LOSS],
                                       _f_scale(f, where), jac, limit)
    if not lm and o.ftol == Float32(0) and o.xtol == Float32(0) and o.gtol == Float32(0):
        raise Error("ValueError: At least one of the tolerances must be higher than machine epsilon (2.22e-16).")
    var dogbox = q[unsafe_offset=_I_METHOD] == _DOGBOX
    # scipy's `make_strictly_feasible` of a start on a bound, for trf: of a host start with host bounds made HERE (audit
    # w1334, as in `_least_squares`: no START stage is launched for such a call)
    var inside = bounded and not dogbox
    if inside and not start_there:
        lsq_make_feasible[DType.float32](lsq_at(Int(p.unsafe_ptr())), lsq_at(Int(bounds.unsafe_ptr())),
                                         lsq_at(Int(bounds.unsafe_ptr())).unsafe_offset(n), n, False)
    var form = LsqForm(plan^, asked.on or weight == WEIGHT_LOWER)
    var words = form.take()
    var problem = LsqProblem[DType.float32](form, words^, ydata^, w^, weight, False, List[Float32]())
    if x_there or y_there:
        problem.lend(x_at if x_there else 0, x_count, y_at if y_there else 0)
    if w_at != 0:
        problem.lend_weights(w_at)
    # lane w749b: the data is read through `problem` on the column's own device (optimize/lsq_body.mojo `LsqProblem`);
    # the covariance reads the solve's last model (its n x n triangle), never the data, on the same device.
    # Lane w1328: the parameters are the solve's strip's, on the same column. Of a call that was lent an array, popt, pcov
    # and fvec stay there, the RESULT's own device words (`made`); a
    # host call's come home once, after the solve
    var full_output = q[unsafe_offset=_I_FULL] != 0
    var absolute = q[unsafe_offset=_I_ABSOLUTE] != 0
    var kept = lent or p_there or lent_bounds
    var made = LentAnswers(kept)
    var fields = List[ResultArray]()  # popt and pcov of a host call; of a call that keeps its answers, none
    var fvec = List[Float32]()        # full_output of a host call: the weighted residuals at the answer
    var square: List[Int] = [n, n]
    var known = False
    var status = 0
    var nfev = 0
    try:
        if asked.on:  # (data on the device is no word of `data`: `lsq_device_open` hands its address on)
            problem.replays(LsqReplay[DType.float32](asked.path, where, n, m, 1, data^))
        problem.open(o.loss, o.f_scale)
        var inner = lsmr_defaults[DType.float32](False)
        var drive = LsqDrive[DType.float32](n, m, o, p, a[unsafe_offset=2] if p_there else 0, scale, bounds, bounded, lm, Float32(100),
                                            inner, dogbox)
        if lent_bounds:
            drive.bounds_from(bounds_there[0], a[unsafe_offset=2] == 0)  # (no p0: the feasible start made beside them)
        if start_there:
            drive.stage[ST_START](problem, OPT_INSIDE if inside else 0)
        if lm:
            lsq_lm(problem, drive, o)
        elif dogbox:
            lsq_dogbox(problem, drive, o, inner)
        else:
            lsq_trf(problem, drive, o, inner, bounded)
        if drive.code(DH_OUTSIDE) != 0:
            raise Error("ValueError: Initial guess is outside of provided bounds")
        status = drive.code(DH_STATUS)
        nfev = drive.code(DH_NFEV)
        if status > 0:
            # (no more points than parameters: the residuals' variance, and so the covariance, is not determined)
            var asked_cov = absolute or used > n
            if kept:
                known = _fit_there(problem, drive, made, omitted, m, used, lm, asked_cov, absolute, full_output)
            else:
                var cov = f5_field("pcov", MEMBER_F32, square, False)
                var cp = _U(unsafe_from_address=f5_addr(cov))
                if asked_cov:
                    known = problem.covariance(lsq_at(f5_addr(cov)))
                    if not known and not lm:
                        # scipy's after least_squares; its lm answers inf
                        problem.pseudo_covariance(lsq_at(f5_addr(cov)))
                        known = True
                if known and not absolute:
                    var s2 = _nd_div(om(Float32(2), drive.h(DH_COST).w), Float32(used - n))
                    for k in range(n * n):  # PACK: the covariance in the data's units
                        cp[unsafe_offset=k] = om(s2, cp[unsafe_offset=k])
                if not known:
                    for k in range(n * n):  # PACK: scipy's inf where the covariance is not determined
                        cp[unsafe_offset=k] = _nd_inf()
                # audit w1334: ONE wait for popt and full_output's rows (before, each waited for itself; lm's END
                # stage, which this call reads nothing of, is not waited for at all)
                var rows = List[Float32]()
                if full_output and omitted.on:  # (a GPU library's host call: the kept points' residuals alone come home)
                    comptime if not MEMBER_ROUTE_COLUMN_HOST:
                        problem.rows_queue(drive.words, dv_at(n, DV_X), False)
                        var drows = lsq_device_kept(problem.dev, False)
                        fvec = omitted.residuals_queue(drows, n + 1)
                        _ = drows^  # (the solve's own buffer, held to its end)
                elif full_output:
                    rows = problem.answer_queue(drive.words, dv_at(n, DV_X))
                var popt = drive.take_queue(dv_at(n, DV_X), n)
                drive.look()
                if full_output and not omitted.on:
                    fvec = problem.residuals_part(rows)
                fields.append(_put("popt", popt, _one(n)))
                fields.append(cov^)
        problem.count_crossed()
        drive.close()
    finally:
        problem.close()
    _ = len(bounds)
    _ = len(scale)
    _ = len(p)
    _ = len(bounds_there)   # (what the call made on the device: read by the solve, named past it)
    _ = len(weights_there)
    _ = omitted.used
    if status == LSQ_BAD_START:
        raise Error("ValueError: Residuals are not finite in the initial point.")
    if status == 0:
        raise Error("RuntimeError: Optimal parameters not found: "
                    + ("Number of calls to function has reached maxfev = " + String(limit) + "." if lm else _message(0)))
    if full_output:
        var ier = leastsq_code(status) if lm else status
        var texts = List[String]()
        texts.append(leastsq_message(ier, xtol, ftol, gtol, limit) if lm else _message(status))
        fields.append(_put_int("nfev", nfev))
        if not kept:
            var counted = List[Float32](capacity=used)
            for i in range(len(fvec)):  # PACK: scipy fits without the points left out, so its fvec has none of them
                if len(holes) == 0 or not holes[i]:
                    counted.append(fvec[i])
            fields.append(_put("fvec", counted, _one(len(counted))))
        fields.append(f5_text_field("mesg", texts, 0))
        fields.append(_put_int("ier", ier))
    made.give_into(fields)  # (published and waited for by `_fit_there`; nothing for a host call)
    var notices = List[String]()
    var categories = List[Int]()
    if not known:
        notices.append(String(_COVARIANCE_NOTICE))
        categories.append(MEMBER_NOTICE_CATEGORY_OPTIMIZE)
    if len(notices) > 0:
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)


def _holes(xs: List[Float32], ys: List[Float32], mut used: Int) raises -> List[Bool]:
    """scipy's nan_policy='omit' in a CPU library: the points i whose ydata or any xdata[..., i] is a NaN; `used` counts
    the others. (`_points_last` has passed; a GPU library's: optimize/lsq_admit_there.mojo `OmitThere`.)"""
    var m = len(ys)
    var x_count = len(xs)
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
