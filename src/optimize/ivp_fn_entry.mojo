# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""integrate.solve_ivp behind the C interface (lane w741; scipy/integrate/_ivp/ivp.py `solve_ivp`): operation 13 of the
optimize family's function entry, whose program form and family table it uses (the integrations are the table's
operation 6: optimize/ivp_body.mojo on both columns); and integrate.odeint, operation 15 (`odeint_run`), LSODA.

THE FUNCTION f(t, y, *args) and the events are UserObjectives, minimize's own form of a caller's function (a saved
mojolearn.ops program: optimize/fn_shared.mojo `opt_objective_plan`), never a Python callable: the first input holds t
(one value), the second y (n values), the others args' numbers in order; f's program answers dy/dt (n values), the
events' one value an event, all of them in one program, with scipy's attributes `terminal` and `direction` as
arguments of the call. The Jacobian of BDF and Radau is f's program differentiated, or jac: one more program, which
answers the n x n matrix a row a component of f, or that matrix itself.

A BATCH: y0 (B, n) integrates B initial states at once, one device thread or host task slice a state, each with its own
steps. At t_eval, what a state does not reach is NaN; without it, t and y are lists of one array a state.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; this function's own words):
  arrays 0  y0; 1 t_span; 2 t_eval; 3 args; 4 terminal; 5 direction (float32, float64, float64, float32, float64 twice)
  ints  72  f's UserObjective handle; 73 the events' (0: none); 79 the method; 76 first_step given;
        77 rtol's form (0 a number, 1 an array), 78 atol's; 80, 81 the arrays' lengths (addresses 8, 9);
        75 jac's form (IVJ_*), 74 its UserObjective handle; 82, 83 the matrix's length and columns (address 10)
  floats 0  first_step; 1 max_step; 2 rtol; 3 atol
  ints  56, 59  the dtype words of y0 and args, float32 or float64, which a session may lend on the device (lane w922a)
        70  dtype (0 None, 1 'float32', 2 'float64')
        66  reset's UserObjective handle; 69 the count of event_times (address 7) (lane S5: optimize/hybrid_call.mojo); float 11 reset_steps
  the words of a call with linear, mass, M, fun_implicit, linear_solver or preconditioner: optimize/stiff_call.mojo's

THE WORD OF A CALL (lane S10) is float32, or with dtype='float64' a float64 on every column (optimize/ivp_body.mojo `WideStepper`), of
odeint too (lane S10c): y0 and args as they were given, the program's numbers as they were written (usermodel/lower.mojo
`um_widen_plan`), the tableau, the times and the tolerances, whose floor is 100 EPS of the word. `ivp_plan_of` lays out both.
Python-free, no state. Once per call: one copy of the programs' plans. THE RUN AND THE ANSWER are
optimize/stepper_answer.mojo's, what stays on a device among it."""
from checks.numerics import _nd_inf
from core.device_lent import device_view, publish_words
from core.device_write import on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.asked_programs import GivenProgram  # lane w1253: programs that call the library
from optimize.asked_step_cells import STEP_ASK_EVENTS, STEP_ASK_FUN, STEP_ASK_JAC, step_scratch_words
from optimize.asked_stepper import AskedSteps
from optimize.device import _opt_ctx, _up_i32, _up_words
from optimize.grouped_jacobian import structure_words
from optimize.hybrid_call import resets_at_steps, resets_given, resets_laid, resets_scheduled
from optimize.ivp_body import ivp_saved_words
from optimize.ivp_lent import StepperGiven, StepperHeld, ivp_gather_launch
from optimize.lent_parts import I_DTYPE
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_singles, f5_words32, f5_count, f5_field, f5_floats, f5_ints, f5_text_field, f5_addr, f5_mint, f5_shape_text,
)
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_ODEINT, MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import result_notices_append
from core.result_store import ResultArray, result_field_free
from optimize.fn_shared import opt_shape
from optimize.stepper_answer import (  # the run and its answer, and the checks of a call whose steps are the solver's own
    STEPPER_ROOM, STEPPER_STEPS, StepperPlan, stepper_answer, stepper_finite, stepper_first_step, stepper_one_rtol,
    stepper_rtol_floor, stepper_rtol_min, stepper_span, stepper_tiny,
)
from core.width_words import uge
from optimize.stepper_call import STEPPER_FLOAT64, stepper_bytes, stepper_dtype, stepper_launch, stepper_words
from optimize.stepper_field import stepper_int
from pkpd.ode_bodies import ode_rk_stages
from pkpd.width_steps import oint, omax, onumber, oword
from usermodel.arith import word_int
from core.rk_tableau import rk23_words, dop853_words  # lane w883: the tableaus' one home
from optimize.lsoda_body import LSODA_NOTES, ivs_implicit
from optimize.lsoda_table import ADAMS_ORDERS, BDF_ORDERS, LsodaOptions, lsoda_words, vode_option_words
from optimize.words import (
    IV_N, IV_NT, IV_NE, IV_METHOD, IV_PB, IV_FUN, IV_EVENTS, IV_ARGS, IV_TIMES,
    IV_SIGNS, IV_LIMITS, IV_NARGS, IV_FUN_SLOTS, IV_EVENT_SLOTS, IV_RECORD, IV_STEPS, IV_ROOM, IV_LEN,
    IV_JAC_FORM, IV_JAC, IV_JAC_SLOTS, IVJ_EXACT, IVJ_PROGRAM, IVJ_CONSTANT, IVJ_COLUMNS, IVJ_GROUPS, IV_NOTES,
    IVP_METHOD_LSODA, IV_JAC_ARGS, IV_JAC_NARGS, IVP_METHOD_VODE, IV_CONTROL, IV_STOP_ROW, IV_ASKS, IV_ASK_LAST, IV_ASK_POINT, IV_ASK_ROOM,
    IV_WIDE,
)
from optimize.stiff_call import stiff_asked, stiff_ivp_run  # lane S11
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_RK23, PK_METHOD_DOP853, PK_METHOD_RADAU
from pkpd.ode_bodies import ode_implicit
from optimize.stepper_call import (  # what every stepper admits and answers
    stepper_attribute, stepper_checked, stepper_limits, stepper_plan, stepper_times, stepper_tolerance, stepper_wrong,
)
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUTN, UH_SLOTS

comptime OPTIMIZE_FN_SOLVE_IVP = 13
comptime OPTIMIZE_FN_ODEINT = 15  # scipy's older name for the same integrations (`odeint_run`)

comptime _WHERE = "mojolearn.integrate.solve_ivp"
comptime _I_FUN = 72
comptime _I_EVENTS = 73
comptime _I_JAC = 74
comptime _I_JAC_FORM = 75  # IVJ_* (optimize/words.mojo), as the schema's forms write it
comptime _I_FIRST_GIVEN = 76
comptime _I_RTOL = 77
comptime _I_ATOL = 78
comptime _I_METHOD = 79
comptime _I_RTOL_COUNT = 80
comptime _I_ATOL_COUNT = 81
comptime _I_JAC_COUNT = 82
comptime _I_JAC_COLS = 83
comptime _I_RTOL_NONE = 82  # odeint's own four
comptime _I_ATOL_NONE = 83
comptime _I_FULL_OUTPUT = 84
comptime _I_TFIRST = 85
comptime _I_DENSE = 85  # solve_ivp's dense_output (lane w813)
comptime _I_KEPT = 84   # solve_ivp's kept output is asked (lane w1100; the schema's "kept_output"; odeint's full_output word)
comptime _KEPT_FIELD = "steps_kept"
comptime _I_ADJOINT = 71  # solve_ivp's adjoint (the schema's spellings: 0 None, 1 'discrete', 2 'continuous')
comptime _ADJOINT_CONTINUOUS = 2
comptime _I_WORD = 70  # solve_ivp's dtype (the schema's spellings: 0 None, 1 'float32', 2 'float64')
comptime _IVP_ADDRESSES = 18  # the addresses of a request of this table
comptime _I_MOST_STEPS = 73  # and mxstep, mxordn and mxords, where solve_ivp's request has its events' handle, whether
comptime _I_ADAMS_ORDER = 76  # first_step is given, and the method
comptime _I_BDF_ORDER = 79
comptime _A_RTOL = 8
comptime _A_ATOL = 9
comptime _A_JAC = 10
comptime _A_SPARSITY = 6  # solve_ivp's jac_sparsity (float32, on the host) and its two extents
comptime _I_SPARSITY_ROWS = 67
comptime _I_EVENT_TIMES = 69  # lane S5: solve_ivp's event_times (address 7, float64, on the host) and reset's UserObjective
comptime _I_RESET = 66  # (70 is solve_ivp's dtype)
comptime _A_EVENT_TIMES = 7
comptime _F_FIRST = 0
comptime _F_MAX = 1
comptime _F_RTOL = 2
comptime _F_ATOL = 3
comptime _F_LBAND = 4     # LSODA's: the band's two sides (-1: None), then the shortest step (solve_ivp: -1: None)
comptime _F_MIN_STEP = 6
comptime _F_COL_DERIV = 7  # odeint's
comptime _F_RESET_STEPS = 11  # lane S14a: reset_steps (8 to 10 are optimize/stiff_call.mojo's)


def ivp_structure(address: Int, rows: Int, cols: Int, order: Int) raises -> Int:
    """jac_sparsity's host address, of `order` states: refused in SciPy's words where its extents are others."""
    if rows != order or cols != order:
        raise Error("ValueError: `jac_sparsity` is expected to have shape (" + String(order) + ", " + String(order) + "), but actually has ("
                    + String(rows) + ", " + String(cols) + ").")
    return address


def solve_ivp_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `solve_ivp`."""
    var steps = resets_at_steps(f[unsafe_offset=_F_RESET_STEPS], q[unsafe_offset=_I_RESET], String(_WHERE))  # lane S14a
    if stiff_asked(a, q, f):  # lane S11: one large state, its linear systems sparse or matrix-free (optimize/stiff_call.mojo)
        stiff_ivp_run(a, q, f, result)  # (its word, y0 and args are read there)
        return
    var notices = List[String]()
    var own = LsodaOptions()
    var given = String("")  # of the options that only LSODA reads
    _band(f, own, "lband", "uband", String(_WHERE), given)
    if f[unsafe_offset=_F_MIN_STEP] >= 0.0:
        own.min_step = f[unsafe_offset=_F_MIN_STEP]
        given += ("" if given.byte_length() == 0 else ", ") + "`min_step`"
    elif f[unsafe_offset=_F_MIN_STEP] != -1.0:
        raise Error("ValueError: " + String(_WHERE) + ": min_step must be a number of at least 0, or None")
    if q[unsafe_offset=_I_DENSE] != 0 and a[unsafe_offset=0] != 0 and len(opt_shape(q, 0)) != 1:
        raise Error("ValueError: " + String(_WHERE) + ": dense_output takes one initial state, y0 of shape (n,)")
    if a[unsafe_offset=_A_SPARSITY] != 0:
        var states = opt_shape(q, 0)
        var order = states[len(states) - 1] if a[unsafe_offset=0] != 0 and len(states) > 0 else 0
        own.structure = ivp_structure(a[unsafe_offset=_A_SPARSITY], q[unsafe_offset=_I_SPARSITY_ROWS], q[unsafe_offset=_I_SPARSITY_ROWS + 1], order)
    resets_given(q[unsafe_offset=_I_RESET], a[unsafe_offset=_A_EVENT_TIMES], q[unsafe_offset=_I_EVENT_TIMES], String(_WHERE), own.resets)
    own.resets.steps = steps
    # (lane S5: a recording node's call with resets keeps their rows, under the kept field's name: optimize/stepper_answer.mojo `reset_rows`.
    # Lane w1478: of a float64 solve too, in its own word (`reset_rows[W]`): its rule reads them as float64 numbers,
    # optimize/rules_hybrid_ivp.mojo IN FLOAT64. One compare fewer a call)
    own.resets.logged = own.resets.on and q[unsafe_offset=_I_KEPT] != 0 and a[unsafe_offset=0] != 0
    # lane w1100 (audit w1100a): THE KEPT OUTPUT (core/function_call.mojo FUNCTION_KEEPS_OUTPUT; the schema's "kept_output").
    # A Session's recording node whose input requires a gradient writes 1 into this int; the derivative of a 'Radau' step
    # reads the step's stages off its interpolant (optimize/rules_implicit_ivp.mojo), so such a call of one state keeps its
    # steps' rows as dense_output=True does and answers them under the kept field's name, with no `ts` (the rows' own heads
    # hold the times). No other caller sets the int: one compare for every other call, and nothing more is kept or made.
    # Under adjoint='continuous', and beside events, no rule reads a step (audit w1100b): none is kept.
    # Lane w1463: a FLOAT64 solve by 'Radau' keeps them too, in its own word (its rule reads them as float64 numbers:
    # optimize/rules_implicit_ivp.mojo IN FLOAT64); before, a float64 solve had no discrete gradient and kept none
    var keeps = (q[unsafe_offset=_I_KEPT] != 0 and q[unsafe_offset=_I_DENSE] == 0
                 and q[unsafe_offset=_I_ADJOINT] != _ADJOINT_CONTINUOUS and q[unsafe_offset=_I_EVENTS] == 0 and not own.resets.on
                 and q[unsafe_offset=_I_METHOD] == PK_METHOD_RADAU
                 and a[unsafe_offset=0] != 0 and len(opt_shape(q, 0)) == 1)
    var fields: List[ResultArray]
    if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:  # lane S10: which word, one test a call
        fields = _in_word[DType.uint64](a, q, f, table, own, given, notices, q[unsafe_offset=_I_DENSE] != 0 or keeps)
    else:
        fields = _in_word[DType.float32](a, q, f, table, own, given, notices, q[unsafe_offset=_I_DENSE] != 0 or keeps)
    if keeps:
        var at = 0
        while at < len(fields):  # small-loop(the answer's ten or so fields, once per such call)
            if fields[at].name == "ts":
                var unasked = fields.pop(at)
                result_field_free(unasked)  # (its device words, when y0 was lent on the device; nothing of a host field)
                continue
            if fields[at].name == "interpolants":
                fields[at].name = String(_KEPT_FIELD)
            at += 1
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _with_states(a: F5IntPtr, y0: Int, args: Int) -> List[Int]:
    """The request's addresses with those of y0 and args in the integration's word."""
    var addresses = List[Int](capacity=_IVP_ADDRESSES)
    for k in range(_IVP_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(a[unsafe_offset=k])
    addresses[0] = y0
    addresses[3] = args
    return addresses^


def _in_word[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, own: LsodaOptions, given: String,
                       mut notices: List[String], dense: Bool) raises -> List[ResultArray]:
    """solve_ivp's answer in the word W: y0 and args in that width where they lie (themselves where they came in it)."""
    var y0 = StepperGiven[W](a[unsafe_offset=0], f5_count(opt_shape(q, 0)) if a[unsafe_offset=0] != 0 else 0, q[unsafe_offset=I_DTYPE])
    var args = StepperGiven[W](a[unsafe_offset=3], f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0, q[unsafe_offset=I_DTYPE + 3])
    var addresses = _with_states(a, y0.address, args.address)
    var held = StepperHeld[W](ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3) != 0)
    var fields = _ivp_fields(f5_ints(Int(addresses.unsafe_ptr())), q, f, table, String(_WHERE), "fun", False, own, given, notices, dense,
                             held)
    _ = len(addresses)  # (read through their addresses by the integration)
    _ = y0^
    _ = args^
    return fields^


def _band(f: F5FloatPtr, mut own: LsodaOptions, lower: String, upper: String, where: String, mut given: String) raises:
    """The Jacobian's band: J[i, j] is 0 unless j - upper <= i <= j + lower. Where one side is given the other is 0, as
    scipy has it. -1: None. `given` takes the names of the sides that are."""
    var names: List[String] = [lower, upper]
    var sides = List[Int]()
    for k in range(2):  # small-loop(the band's two sides)
        var v = f[unsafe_offset=_F_LBAND + k]
        if v != -1.0:
            if not (v >= 0.0) or v > 16777216.0 or Float64(Int(v)) != v:
                raise Error("ValueError: " + where + ": " + names[k] + " must be a whole number of at least 0, or None")
            given += ("" if given.byte_length() == 0 else ", ") + "`" + names[k] + "`"
        sides.append(Int(v))
    if sides[0] < 0 and sides[1] < 0:
        return
    own.lower = max(sides[0], 0)
    own.upper = max(sides[1], 0)


#: `ivp_plan`'s `lent`: y0 lies on the device; args do
comptime IVP_LENT_Y0 = 1
comptime IVP_LENT_ARGS = 2


def ivp_lent_bits(q: F5IntPtr, y0: Int, args: Int) -> Int:
    """The bits IVP_LENT_* of a request whose ints `y0` and `args` are those arrays' dtype words."""
    return (IVP_LENT_Y0 if on_device(q[unsafe_offset=y0]) else 0) | (IVP_LENT_ARGS if on_device(q[unsafe_offset=args]) else 0)


def _program(mut asked: AskedSteps, kind: Int, mut given: GivenProgram, name: String, n: Int, nargs: Int, where: String, t_last: Bool,
             numbers: String) raises -> List[Float32]:
    """A program of the call as the kernels run it (`stepper_checked`), or, where the call's programs are replayed (lane
    w1253), the header that stands in its place. Once a program."""
    if asked.on:
        return asked.admit(kind, given.handle, name, n, nargs, numbers)
    return stepper_checked(given.take(where, stepper_wrong(name)), name, n, nargs, where, t_last, numbers)


def _launch_steps[W: DType](method: Int, n: Int, slots: Int) -> Int:
    """The steps one launch takes a state (optimize/stepper_call.mojo `stepper_launch`). An operation of a step here: a stage's sum over
    the stages before it, and the values one evaluation of f writes; of an implicit method its iterations' evaluations and products with the
    inverse, one Jacobian (a sweep a column) and one inverse, 3 m^3 operations of order m (Radau: of orders n and 2 n)."""
    if ivs_implicit(method):
        var radau = method == PK_METHOD_RADAU
        var iterations = 6 * (3 * slots + 5 * n * n) if radau else 4 * (slots + n * n)
        return stepper_launch[W](STEPPER_STEPS, iterations + n * slots + (27 if radau else 3) * n * n * n)
    var stages = ode_rk_stages(method) + 1
    return stepper_launch[W](STEPPER_STEPS, stages * (stages * n + slots))


def ivp_plan[W: DType = DType.float32](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, fun_name: String, t_last: Bool, own: LsodaOptions,
                                       own_given: String, mut notices: List[String], lent: Int = 0) raises -> StepperPlan[W]:
    """`ivp_plan_of` of the program the call names."""
    var own_fun = GivenProgram(q[unsafe_offset=_I_FUN])
    var own_events = GivenProgram(q[unsafe_offset=_I_EVENTS])
    return ivp_plan_of[W](a, q, f, where, fun_name, t_last, own, own_given, notices, own_fun, own_events, lent)


def ivp_plan_of[W: DType = DType.float32](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, fun_name: String, t_last: Bool, own: LsodaOptions,
                                          own_given: String, mut notices: List[String], mut own_fun: GivenProgram, mut own_events: GivenProgram,
                                          lent: Int) raises -> StepperPlan[W]:
    """The call read, in scipy's order of refusals (t_span, t_eval, then the solver's own checks of y0, max_step,
    the tolerances and first_step), then the programs, which take t before y, or after it with `t_last`. `own`: what
    only LSODA reads, `own_given` the names of what the caller gave of it. `lent`: IVP_LENT_*, the arrays on the device. W: the
    word of the call (module note); y0 and args lie in it."""
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var clock = stepper_span[W](a[unsafe_offset=1], opt_shape(q, 1), where)
    var times = List[Scalar[W]]()
    if a[unsafe_offset=2] != 0:
        times = stepper_times[W](f5_floats(a[unsafe_offset=2]), opt_shape(q, 2), clock.t0, clock.tf)
    var y_shape = opt_shape(q, 0)
    if len(y_shape) != 1 and len(y_shape) != 2:
        raise Error("ValueError: `y0` must be 1-dimensional.")
    var is_batch = len(y_shape) == 2
    var B = y_shape[0] if is_batch else 1
    var n = y_shape[len(y_shape) - 1]
    if B < 1 or n < 1:
        raise Error("ValueError: " + where + ": y0 is empty")
    if not stepper_finite[W](a[unsafe_offset=0], B * n, lent & IVP_LENT_Y0 != 0):
        raise Error("ValueError: All components of the initial state `y0` must be finite.")
    var method = q[unsafe_offset=_I_METHOD]
    var max_step = f[unsafe_offset=_F_MAX]
    if not (max_step > Float64(0)):
        raise Error("ValueError: `max_step` must be positive.")
    var tol = List[Scalar[W]](capacity=2 * n)
    stepper_tolerance(a[unsafe_offset=_A_RTOL], q[unsafe_offset=_I_RTOL], q[unsafe_offset=_I_RTOL_COUNT], f[unsafe_offset=_F_RTOL], n, "ValueError: " + where + ": rtol must be a "
               + "number or hold one for each of the " + String(n) + " components of y0", tol)
    var jac_form = q[unsafe_offset=_I_JAC_FORM]
    var multistep = method == IVP_METHOD_LSODA or method == IVP_METHOD_VODE
    var banded = multistep and own.lower >= 0
    if banded and (own.lower >= n or own.upper >= n):  # ODEPACK's own refusal
        raise Error("ValueError: " + where + ": the Jacobian's band must be narrower than the " + String(n)
                    + " components of y0, got " + String(own.lower) + " diagonals below the main one and "
                    + String(own.upper) + " above")
    var idle = String("")  # scipy's `warn_extraneous`
    if jac_form != IVJ_EXACT and not ivs_implicit(method):
        jac_form = IVJ_EXACT
        idle = "`jac`"
    # lane w1354: jac_sparsity, of solve_ivp's 'Radau' and 'BDF' where the Jacobian is f's own (`own.structure`: its (n, n) numbers)
    if own.structure != 0 and (jac_form != IVJ_EXACT or not ode_implicit(method)):
        idle += ("" if idle.byte_length() == 0 else ", ") + "`jac_sparsity`"
    elif own.structure != 0:
        jac_form = IVJ_GROUPS
    if own_given.byte_length() > 0 and not multistep:
        idle += ("" if idle.byte_length() == 0 else ", ") + own_given
    if idle.byte_length() > 0:
        notices.append("The following arguments have no effect for a chosen solver: " + idle + ".")
    stepper_rtol_floor(tol, n, notices)
    if ode_implicit(method):
        stepper_one_rtol(tol, n, String("BDF") if method == PK_METHOD_BDF else String("Radau"), where)
    stepper_tolerance(a[unsafe_offset=_A_ATOL], q[unsafe_offset=_I_ATOL], q[unsafe_offset=_I_ATOL_COUNT], f[unsafe_offset=_F_ATOL], n, "ValueError: `atol` has wrong shape.", tol)
    for i in range(n, 2 * n):  # admission: atol
        if not uge(tol[i], oint[W](0)):
            raise Error("ValueError: `atol` must be positive.")
    var first_step = stepper_first_step(q[unsafe_offset=_I_FIRST_GIVEN] != 0, f[unsafe_offset=_F_FIRST], clock)
    if jac_form == IVJ_CONSTANT and (q[unsafe_offset=_I_JAC_COLS] != n or q[unsafe_offset=_I_JAC_COUNT] != n * n):
        var cols = q[unsafe_offset=_I_JAC_COLS]
        var given = List[Int](length=1, fill=q[unsafe_offset=_I_JAC_COUNT])
        if cols > 0:
            given = [q[unsafe_offset=_I_JAC_COUNT] // cols, cols]
        var wanted: List[Int] = [n, n]
        raise Error("ValueError: `jac` is expected to have shape " + f5_shape_text(wanted) + ", but actually has "
                    + f5_shape_text(given) + ".")
    if q[unsafe_offset=_I_EVENTS] == 0 and (a[unsafe_offset=4] != 0 or a[unsafe_offset=5] != 0):
        raise Error("ValueError: " + where + ": terminal and direction describe events, and none are given")
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give " + fun_name + ", a mojolearn.optimize.UserObjective over a saved "
                    + "mojolearn.ops program of t and y that answers dy/dt")
    # the programs, after everything a call can be refused for without them
    var nargs = f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0
    var asked = AskedSteps()
    # lane w1253: once a call. Where one of the call's programs calls the library, each of them is replayed
    # (optimize/asked_stepper.mojo), given args there: args lent on the device are read where they lie. Each program is looked
    # up here, once, and its plan taken below
    var jac_given = jac_form == IVJ_PROGRAM or jac_form == IVJ_COLUMNS
    var own_jac = GivenProgram(q[unsafe_offset=_I_JAC] if jac_given else 0)
    if own_fun.asks() or own_events.asks() or own_jac.asks():
        if W != DType.float32:
            raise Error("ValueError: " + where + ": a program of this call calls functions of the library, which is run in float32: "
                        + "leave dtype to its default")
        asked.on = True
        asked.where = where.copy()
        asked.t_last = t_last
        if nargs > 0 and lent & IVP_LENT_ARGS != 0:
            asked.args_there = a[unsafe_offset=3]
        elif nargs > 0:
            asked.args.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=3]), length=nargs))
        asked.own_jac_args = own.own_jac_args
        for k in range(len(own.jac_args)):  # admission: the numbers of the Jacobian's own program
            asked.jac_args.append(Float32(own.jac_args[k]))
    var fun = _program(asked, STEP_ASK_FUN, own_fun, fun_name, n, nargs, where, t_last, "args")
    if um_plan_header(fun, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of " + fun_name + " answers " + String(um_plan_header(fun, UH_OUTN))
                    + " values; dy/dt has the " + String(n) + " of y0")
    var jac = List[Float32]()  # the program's plan
    var jac_numbers = List[Scalar[W]]()  # or the matrix's numbers, or jac_sparsity's (optimize/grouped_jacobian.mojo)
    var jac_slots = 0
    if jac_form == IVJ_PROGRAM or jac_form == IVJ_COLUMNS:
        var jac_name = String("Dfun") if fun_name == "func" else String("jac")
        jac = _program(asked, STEP_ASK_JAC, own_jac, jac_name, n, len(own.jac_args) if own.own_jac_args else nargs, where, t_last,
                       "jac_params" if own.own_jac_args else "args")
        jac_slots = um_plan_header(jac, UH_SLOTS)
        if banded:  # scipy's packed form, a row a diagonal
            if um_plan_header(jac, UH_OUTN) != (own.lower + own.upper + 1) * n:
                raise Error("ValueError: " + where + ": the program of " + jac_name + " answers "
                            + String(um_plan_header(jac, UH_OUTN)) + " values; a Jacobian with " + String(own.lower)
                            + " diagonals below the main one and " + String(own.upper) + " above has "
                            + String((own.lower + own.upper + 1) * n) + ", d f_i / d y_j at [i - j + "
                            + String(own.upper) + ", j]")
        elif um_plan_header(jac, UH_OUTN) != n * n:
            raise Error("ValueError: " + where + ": the program of " + jac_name + " answers " + String(um_plan_header(jac, UH_OUTN))
                        + " values; the Jacobian of " + String(n) + " components has " + String(n * n)
                        + ", d f_i / d y_j at [i, j]")
    elif jac_form == IVJ_CONSTANT:
        for k in range(n * n):  # admission: the matrix
            jac_numbers.append(oword[W](f5_floats(a[unsafe_offset=_A_JAC])[unsafe_offset=k]))
    elif jac_form == IVJ_GROUPS:
        if asked.on:
            raise Error("ValueError: " + where + ": a program of this call calls functions of the library, whose derivative is a pull a row: it "
                        + "takes no jac_sparsity")
        var structure = structure_words(own.structure, n, n)
        for k in range(len(structure)):  # admission: whole numbers
            jac_numbers.append(oword[W](Float64(structure[k])))
    var events = List[Float32]()
    var ne = 0
    if q[unsafe_offset=_I_EVENTS] != 0:
        events = _program(asked, STEP_ASK_EVENTS, own_events, "events", n, nargs, where, t_last, "args")
        ne = um_plan_header(events, UH_OUTN)
    # (a rank word is read only of an array that was given: the solver classes' requests use the others' ints themselves)
    var terminal_shape = opt_shape(q, 4) if a[unsafe_offset=4] != 0 else List[Int]()
    var direction_shape = opt_shape(q, 5) if a[unsafe_offset=5] != 0 else List[Int]()
    var limits = stepper_limits(stepper_attribute(a[unsafe_offset=4], terminal_shape, ne, "terminal", String(_WHERE)))
    var direction = stepper_attribute(a[unsafe_offset=5], direction_shape, ne, "direction", String(_WHERE))
    var gates = ne  # lane S5: the events of the program; the scheduled times are one more, the last, that no count ends
    if own.resets.on:
        resets_scheduled(own.resets, asked.on, where, ne, direction, limits)
    # the call's floats: IC_*, then the parts the ints place
    var nt = len(times)
    var stepwise = a[unsafe_offset=2] == 0
    var p = List[Int](length=IV_LEN, fill=0)
    var c = List[Scalar[W]]()
    c.append(oword[W](clock.t0))
    c.append(oword[W](1.0 if clock.tf >= clock.t0 else -1.0))
    c.append(clock.span)
    c.append(tol[0])
    c.append(omax(oword[W](max_step), stepper_tiny[W]()))
    c.append(first_step)
    p[IV_PB] = len(c)
    c.extend(tol^)
    if method == IVP_METHOD_LSODA:
        c.extend(lsoda_words[W](own, clock.t0, clock.tf))
    elif method == IVP_METHOD_VODE:
        c.extend(vode_option_words[W](own, clock.t0, clock.tf))
    else:
        # the method's coefficient words (core/rk_tableau.mojo; none for RK45, BDF and Radau)
        if method == PK_METHOD_RK23:
            c.extend(rk23_words[W]())
        elif method == PK_METHOD_DOP853:
            c.extend(dop853_words[W]())
        for k in range(len(own.control)):  # small-loop(the four numbers of the step-size control)
            c.append(oword[W](own.control[k]))
        p[IV_CONTROL] = 1 if len(own.control) > 0 else 0
    p[IV_FUN] = len(c)
    p[IV_FUN_SLOTS] = um_plan_header(fun, UH_SLOTS)
    stepper_plan(c, fun, own_fun.wide)
    p[IV_JAC_FORM] = jac_form
    p[IV_JAC] = len(c)
    p[IV_JAC_SLOTS] = jac_slots
    stepper_plan(c, jac, own_jac.wide)
    c.extend(jac_numbers^)
    p[IV_EVENTS] = len(c)
    if gates > 0:
        p[IV_EVENT_SLOTS] = um_plan_header(events, UH_SLOTS)
    stepper_plan(c, events, own_events.wide)
    p[IV_ARGS] = len(c)
    p[IV_NARGS] = nargs
    var args_there = a[unsafe_offset=3] if nargs > 0 and lent & IVP_LENT_ARGS != 0 else 0
    if nargs > 0 and args_there == 0:
        c.extend(Span(unsafe_ptr=stepper_words[W](a[unsafe_offset=3]), length=nargs))
    p[IV_JAC_ARGS] = len(c) if own.own_jac_args else p[IV_ARGS]
    p[IV_JAC_NARGS] = len(own.jac_args) if own.own_jac_args else nargs
    for k in range(len(own.jac_args)):  # admission: the numbers of the Jacobian's own program
        c.append(oword[W](own.jac_args[k]))
    p[IV_TIMES] = len(c)
    c.extend(times^)
    p[IV_SIGNS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(oword[W](direction[e]))
    p[IV_LIMITS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(stepper_int[W](word_int(limits[e])))
    p[IV_N] = n
    p[IV_NT] = nt
    p[IV_NE] = ne
    p[IV_METHOD] = method
    p[IV_RECORD] = 1 if stepwise else 0
    p[IV_WIDE] = 1 if W == DType.uint64 else 0
    p[IV_STEPS] = _launch_steps[W](method, n, p[IV_FUN_SLOTS])
    p[IV_ROOM] = (p[IV_STEPS] if B == 1 else STEPPER_ROOM) + ne
    if own.resets.on:
        resets_laid(own.resets, p, c, clock, n, nargs, gates, 0, where)
    if own.notes:
        p[IV_NOTES] = LSODA_NOTES
    p[IV_STOP_ROW] = 1 if own.stop_row else 0
    if asked.on:
        # lane w1253: the scratch of every program is the asking one, with the kept step; the tapes' place is set a round
        if jac_form == IVJ_EXACT and ivs_implicit(method):  # (f's own derivative: its pulls, in a row of their own)
            asked.sloped = STEP_ASK_FUN
        p[IV_ASKS] = len(c)
        p[IV_ASK_LAST] = 1 if t_last else 0
        p[IV_ASK_POINT] = 1 + n
        p[IV_ASK_ROOM] = asked.room()
        p[IV_FUN_SLOTS] = step_scratch_words(1 + n, p[IV_ASK_ROOM], ivp_saved_words(method, n, ne))
        p[IV_JAC_SLOTS] = 1
        var replayed = StepperPlan[W](p^, c^, clock, B, is_batch, lent & IVP_LENT_Y0 != 0, 0, own.own_jac_args)
        swap(replayed.asked, asked)
        replayed.lay()
        return replayed^
    var plan = StepperPlan[W](p^, c^, clock, B, is_batch, lent & IVP_LENT_Y0 != 0, args_there, own.own_jac_args)
    plan.logged = own.resets.logged
    plan.lay()
    return plan^


def _ivp_fields[W: DType, //](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, where: String, fun_name: String,
                              t_last: Bool, own: LsodaOptions, own_given: String,
                              mut notices: List[String], dense: Bool, mut held: StepperHeld[W], gathers: Bool = False) raises -> List[ResultArray]:
    """solve_ivp's answer: `ivp_plan` reads the call, optimize/stepper_answer.mojo runs it and makes the fields. `held` says the
    word."""
    var plan = ivp_plan[W](a, q, f, where, fun_name, t_last, own, own_given, notices,
                        ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3))
    return stepper_answer(plan, a[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=2], table, dense, own.notes, held, gathers)


# ---------------------------------------------------------------- odeint


def _field_address(fields: List[ResultArray], name: String) raises -> Int:
    for k in range(len(fields)):  # small-loop(the answer's ten or so fields)
        if fields[k].name == name:
            return f5_addr(fields[k])
    raise Error("RuntimeError: mojolearn.integrate.odeint: solve_ivp answered no " + name)


def _count(fields: List[ResultArray], name: String) raises -> Int:
    """The first number of one of the answer's int32 fields."""
    return Int(f5_words32(_field_address(fields, name))[unsafe_offset=0])


def _information[W: DType, //](notes: List[Scalar[W]], row: List[Int], t0: Float64, along: Float64, message: String,
                 mut fields: List[ResultArray]) raises:
    """scipy's infodict: a value for each time after the first (`row`: the distinct time each is), from LSODA's words
    of the distinct times (optimize/lsoda_body.mojo `lsoda_answered`). Of an integration that stopped, the time it went
    toward has the words at the stop (IV_STOP_ROW); a time after that is NaN, or 0 for a count."""
    var count = len(row) - 1
    var real: List[String] = ["hu", "tcur", "tsw"]
    for w in range(3):  # small-loop(the real numbers)
        var field = f5_field("infodict." + real[w], MEMBER_F64, List[Int](length=1, fill=count), False)
        var dst = f5_floats(f5_addr(field))
        for k in range(count):  # PACK: the times
            var v = onumber(notes[row[k + 1] * LSODA_NOTES + w])
            dst[unsafe_offset=k] = v if w == 0 else t0 + (v if along > 0.0 else -v)
        fields.append(field^)
    var whole: List[String] = ["nst", "nfe", "nje", "nqu", "mused"]
    for w in range(5):  # small-loop(the counts)
        var field = f5_field("infodict." + whole[w], MEMBER_I32, List[Int](length=1, fill=count), False)
        var dst = f5_words32(f5_addr(field))
        for k in range(count):  # PACK: the times
            var v = onumber(notes[row[k + 1] * LSODA_NOTES + 3 + w])
            dst[unsafe_offset=k] = Int32(Int(v)) if v == v else Int32(0)
        fields.append(field^)
    var texts = List[String]()
    texts.append(message)
    fields.append(f5_text_field("infodict.message", texts, 0))


def _order(value: Int, highest: Int, name: String, where: String) raises -> Int:
    """mxordn or mxords, as LSODA reads them: 0 is the highest order, and a larger one is that."""
    if value < 0:
        raise Error("ValueError: " + where + ": " + name + " must be at least 0, got " + String(value))
    return highest if value == 0 else min(value, highest)


def _rows_there[W: DType, //](mut held: StepperHeld[W], row: List[Int], y0: Int, y0_there: Bool, shape: List[Int], wide: Int, distinct: Int,
                              mut fields: List[ResultArray]) raises:
    """odeint's y, `shape` (times, n), on the device: each time's row of the held ones (`wide` words; of one distinct time
    none was made, and every row is y0's); the call's one last wait."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        var n = shape[1]
        var index = List[Int32](capacity=len(row))
        for k in range(len(row)):  # admission: the times
            index.append(Int32(row[k]))
        var rows = _up_i32(ctx, index)
        var start = _up_words[W](ctx, y0, n, y0_there)
        var address = held.made.make(String("y"), stepper_dtype[W](), shape, stepper_bytes[W]() * len(row) * n, 0)
        var dst = device_view[W](ctx, address, len(row) * n)
        var src = device_view[W](ctx, held.states if distinct > 1 else address, distinct * wide)
        ivp_gather_launch[W](ctx, src, rows, start, dst, n, wide, held.reached, len(row))
        publish_words(ctx, address, len(row) * n, stepper_dtype[W]())
        held.give(fields)
        _ = rows^
        _ = start^
        _ = src^
        _ = dst^


def odeint_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `odeint`: its signature and form of answer over LSODA, which it is in scipy (optimize/lsoda_body.mojo).
    The request is solve_ivp's (dtype too), but for ints 82 and 83, whether rtol and atol are None, 84 full_output, 85 tfirst, 73
    mxstep, 76 mxordn, 79 mxords, float 6 hmin and 7 col_deriv, address 2 t, the times, t[0] that of y0, address 4
    tcrit, and address 1 none."""
    if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:  # which word, one test a call
        _odeint[DType.uint64](a, q, f, table, result)
    else:
        _odeint[DType.float32](a, q, f, table, result)


def _odeint[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`odeint_run` in the word W, y0 and args in it where they lie."""
    var where = String("mojolearn.integrate.odeint")
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=2] == 0:
        raise Error("TypeError: " + where + ": y0 and t are required")
    var y_shape = opt_shape(q, 0)
    if len(y_shape) > 1:
        raise Error("ValueError: " + where + ": y0 must be 1-dimensional, got shape " + f5_shape_text(y_shape)
                    + " (solve_ivp takes a batch of initial states)")
    var t_shape = opt_shape(q, 2)
    if len(t_shape) != 1 or t_shape[0] < 1:
        raise Error("ValueError: " + where + ": t must be a 1-dimensional array of one time or more, got shape "
                    + f5_shape_text(t_shape))
    var n = f5_count(y_shape)
    var count = t_shape[0]
    var t = f5_floats(a[unsafe_offset=2])
    var given_y0 = StepperGiven[W](a[unsafe_offset=0], n, q[unsafe_offset=I_DTYPE])
    var given_args = StepperGiven[W](a[unsafe_offset=3], f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0, q[unsafe_offset=I_DTYPE + 3])
    # the times without repeats, and the one each row is at
    var times = List[Float64](capacity=count)
    var row = List[Int](capacity=count)
    times.append(t[unsafe_offset=0])
    row.append(0)
    for k in range(1, count):  # admission: the times
        if t[unsafe_offset=k] != t[unsafe_offset=k - 1]:
            if not (abs(t[unsafe_offset=k]) < Float64(_nd_inf())) or (len(times) > 1
                                                        and (t[unsafe_offset=k] > t[unsafe_offset=k - 1]) != (times[1] > times[0])):
                raise Error("ValueError: The values in t must be monotonically increasing or monotonically decreasing; "
                            + "repeated values are allowed.")
            times.append(t[unsafe_offset=k])
        row.append(len(times) - 1)
    var distinct = len(times)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var stopped = False  # (before the last time: the last notice says so)
    var shape: List[Int] = [count, n]
    # lane w922a: y0 or args on the device: so is y, made there of the held rows (`_rows_there`)
    var held = StepperHeld[W](n > 0 and ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3) != 0)
    var y = f5_field("y", stepper_dtype[W](), List[Int](length=1, fill=1) if held.stays else shape.copy(), False)
    var dst = f5_addr(y)
    var own = LsodaOptions()
    var given = String("")
    _band(f, own, "ml", "mu", where, given)
    own.adams_order = _order(q[unsafe_offset=_I_ADAMS_ORDER], ADAMS_ORDERS, "mxordn", where)
    own.bdf_order = _order(q[unsafe_offset=_I_BDF_ORDER], BDF_ORDERS, "mxords", where)
    own.most_steps = q[unsafe_offset=_I_MOST_STEPS]
    own.min_step = f[unsafe_offset=_F_MIN_STEP]
    own.notes = q[unsafe_offset=_I_FULL_OUTPUT] != 0
    own.stop_row = True
    if own.most_steps < 0 or own.most_steps > 16777216 or not (own.min_step >= 0.0):
        raise Error("ValueError: " + where + ": mxstep must be in [0, 16777216] and hmin at least 0")
    if a[unsafe_offset=4] != 0:  # tcrit
        var critical = opt_shape(q, 4)
        if len(critical) > 1:
            raise Error("ValueError: " + where + ": tcrit must be 1-dimensional, got shape " + f5_shape_text(critical))
        for k in range(f5_count(critical)):  # admission: the critical times
            own.critical.append(f5_floats(a[unsafe_offset=4])[unsafe_offset=k])
    var notes = List[Scalar[W]](length=distinct * LSODA_NOTES, fill=oint[W](0))
    var along = 1.0
    var message = String("Nothing was done; the integration time was 0.")
    if distinct == 1:
        if not held.stays:
            for k in range(count):  # PACK: y0 at every time
                for i in range(n):  # PACK: the components
                    stepper_words[W](dst)[unsafe_offset=k * n + i] = stepper_words[W](given_y0.address)[unsafe_offset=i]
    else:
        var span: List[Float64] = [times[0], times[distinct - 1]]
        var addresses = List[Int](capacity=16)
        for k in range(16):  # small-loop(the request's addresses)
            addresses.append(a[unsafe_offset=k])
        addresses[0] = given_y0.address
        addresses[3] = given_args.address
        addresses[1] = Int(span.unsafe_ptr())
        addresses[2] = Int(times.unsafe_ptr())
        var ints = List[Int](capacity=86)
        for k in range(86):  # small-loop(the request's integers)
            ints.append(q[unsafe_offset=k])
        ints[0] = 2  # a batch of one: a row it does not reach is NaN, not left out
        ints[8] = 1
        ints[9] = n
        ints[1] = 1
        ints[16] = 2
        ints[24] = distinct
        addresses[4] = 0
        own.first_time = abs(times[1] - times[0])
        along = span[1] - span[0]
        ints[_I_EVENTS] = 0
        ints[_I_METHOD] = IVP_METHOD_LSODA
        if ints[_I_JAC_FORM] == IVJ_PROGRAM and f[unsafe_offset=_F_COL_DERIV] != 0.0:
            ints[_I_JAC_FORM] = IVJ_COLUMNS
        ints[_I_JAC_COUNT] = 0
        ints[_I_JAC_COLS] = 0
        var floats = List[Float64](capacity=8)
        for k in range(8):  # small-loop(the request's floats)
            floats.append(f[unsafe_offset=k])
        if q[unsafe_offset=_I_RTOL_NONE] != 0:
            ints[_I_RTOL] = 0
            floats[_F_RTOL] = max(1.49012e-8, onumber(stepper_rtol_min[W]()))  # scipy's, where the word has it
        if q[unsafe_offset=_I_ATOL_NONE] != 0:
            ints[_I_ATOL] = 0
            floats[_F_ATOL] = 1.49012e-8  # scipy's
        if not (f[unsafe_offset=_F_FIRST] >= 0.0) or not (f[unsafe_offset=_F_MAX] >= 0.0):
            raise Error("ValueError: " + where + ": h0 and hmax must be numbers of at least 0")
        ints[_I_FIRST_GIVEN] = 1 if f[unsafe_offset=_F_FIRST] > 0.0 else 0
        floats[_F_FIRST] = min(f[unsafe_offset=_F_FIRST], abs(span[1] - span[0]))
        floats[_F_MAX] = f[unsafe_offset=_F_MAX] if f[unsafe_offset=_F_MAX] > 0.0 else Float64(_nd_inf())
        var found = _ivp_fields(f5_ints(Int(addresses.unsafe_ptr())), f5_ints(Int(ints.unsafe_ptr())),
                                f5_floats(Int(floats.unsafe_ptr())), table, where, "func", q[unsafe_offset=_I_TFIRST] == 0, own, given,
                                notices, False, held, True)
        _ = len(span)  # (read through their addresses by the integration)
        _ = len(times)
        _ = len(addresses)
        _ = len(ints)
        _ = len(floats)
        if not held.stays:
            var src = _field_address(found, "y")  # (1, n, distinct)

            def pack(k: Int) {imm row, imm src, imm dst, imm n, imm distinct}:
                for i in range(n):  # PACK: one time's components
                    stepper_words[W](dst)[unsafe_offset=k * n + i] = stepper_words[W](src)[unsafe_offset=i * distinct + row[k]]

            host_parallelize(pack, count, count * n)
            for k in range(count):  # PACK: y0 itself at its own time (a step's polynomial meets it only within the tolerance)
                if row[k] > 0:
                    break
                for i in range(n):  # PACK: the components
                    stepper_words[W](dst)[unsafe_offset=k * n + i] = stepper_words[W](given_y0.address)[unsafe_offset=i]
        if own.notes:
            var words = stepper_words[W](_field_address(found, "notes"))
            for k in range(LSODA_NOTES, distinct * LSODA_NOTES):  # PACK: the words of the times after the first
                notes[k] = words[unsafe_offset=k]
        message = "Integration successful."
        if _count(found, "status") != 0:
            message = String("The integration stopped before the last time: its step fell below the spacing of ")
            message += "float64 " if W == DType.uint64 else "float32 "
            message += "numbers, mxstep steps did not reach the next time, or a value was not finite; the row of the time "
            message += "it went toward holds the state where it stopped, and the rows after it are NaN."
            notices.append(message + " Run with full_output = 1 to get quantitative information.")
            stopped = True
        _ = len(found)
    if held.stays:
        _rows_there(held, row, given_y0.address, on_device(q[unsafe_offset=I_DTYPE]), shape, n + (LSODA_NOTES if own.notes else 0), distinct, fields)
    else:
        fields.append(y^)
    if own.notes:
        _information(notes, row, times[0], along, message, fields)
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER)  # (what was asked for: the plan's)
        if stopped:
            categories[len(notices) - 1] = MEMBER_NOTICE_CATEGORY_ODEINT
        result_notices_append(fields, notices, categories)
    _ = given_y0^  # the copies, read by the integration and the rows above
    _ = given_args^
    f5_mint(fields^, result)
