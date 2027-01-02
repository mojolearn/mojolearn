# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.integrate's ode and complex_ode (_ode.py), and the ends of an OdeSolution: operations 24 to 32 of the optimize
family's function entry (lane w813, 2026-12-24), on the integrations of the family table's operation 6 (optimize/
ivp_body.mojo). An OdeSolution's values are optimize/dense_fn_run.mojo's.

EACH INTEGRATOR WORD RUNS ITS OWN METHOD:
  vode, zvode  VODE (optimize/vode_body.mojo): variable coefficients, method 'adams' (order 1 to 12) or 'bdf' (1 to 5);
               Newton's iteration where a Jacobian is given or asked for, else functional iteration, as SciPy chooses.
               zvode's norms are of the complex components; its program takes and answers re, im in turn
  lsoda        LSODA (optimize/lsoda_body.mojo)
  dopri5       RK45's tableau, dop853 DOP853's, each with the step-size control of Hairer's program of that name and its four
               numbers (pkpd/ode_bodies.mojo RK_*)

BETWEEN TWO CALLS vode, zvode and lsoda go on: the object holds the integrator's workspace (`words`, `counts`: the history,
the step, the order, the matrices) and `origin`, the time it began at and its direction. A step may end past the time asked
for, where the state is the last step's interpolant (ITASK 1); `step` takes one step and answers where it ends (ITASK 2);
`relax` answers the end of the first step at or past the time (ITASK 3). A new initial value or integrator forgets the
workspace. dopri5 and dop853 begin anew at every call, as SciPy's do, and have neither step nor relax.
A call that fails leaves the workspace of the call before it.

THE SETTINGS set_integrator answers (float64): the word (IW_*), 1 adams or 2 bdf, nsteps, the two orders, max_step, min_step,
first_step (0: none), lband, uband (-1: none), with_jacobian, rtol's count, atol's, the RK_* words of dopri5 and dop853 (0 for
the others), then the tolerances' numbers; and behind them, with dtype='float64' alone, one word more, STEPPER_FLOAT64 (lane S10c): the
integration is then in float64, and so is the workspace.

THE REQUEST is solve_ivp's (optimize/ivp_fn_entry.mojo), read by its own `ivp_plan`, with these words:
  24 ode_solution_ends      array 12 ts (its count int 84)
  25 ode_integrator         ints 73 the word, 74 the method, 75 nsteps given, 76 its value, 77 order (0: none), 82, 83 the
                            orders' caps; rtol and atol as solve_ivp's; floats 0 first_step, 1 max_step, 4 lband, 5 uband, 6
                            min_step, 7 safety, 8 ifactor, 9 dfactor, 10 beta (0: the pair's own); int 84 dtype, 85 with_jacobian
  26 ode_initial_value      arrays 0 y (its dtype int 84), 1 t
  27 ode_f_params, ode_jac_params   array 3; int 73 whose they are (1: jac's)
  28 ode_integrate          arrays 0 y, 1 t, 2 the time asked for, 3 f's numbers, 4 the settings (absent: vode's), 5 jac's
                            numbers, 6 words (their dtype int 81), 7 counts, 8 origin (its count int 80); ints 72 f, 74, 75, 82, 83 jac, 73 step,
                            76 relax, 84 y's dtype, 85 complex
  29 ode_successful, 30 ode_return_code   int 73 the code
  31 ode_new                nothing: what an ode holds before anything is set
  32 ode_solout             array 4 the settings (a function never comes this far: the schema refuses it in words)
THE INTEGERS an object holds are int64 to a caller (the counts are int32 words of the workspace), as every language reads them
back.
Python-free, no state; once per call."""
from core.device_lent import LentAnswers, device_view, words_home
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, F5Request, f5_count, f5_field, f5_fill, f5_lent, f5_mint
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device import _opt_ctx
from core.member_dtypes import MEMBER_C128, MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import ResultArray, result_notices_append
from core.width_words import ult
from optimize.fn_shared import opt_put_flag, opt_ran_on_cpu, opt_shape
from optimize.ivp_body import _FS_LEN, _FS_T
from optimize.ivp_fn_entry import ivp_plan
from optimize.lsoda_body import _LS_HU
from optimize.lsoda_table import ADAMS_ORDERS, BDF_ORDERS, LsodaOptions
from optimize.ode_solver_entry import _launch, _one, _orders_held, ode_words_at
from optimize.stepper_answer import _words_field, stepper_rtol_min  # the one floor of a relative tolerance
from optimize.stepper_call import STEPPER_FLOAT64, stepper_bytes, stepper_words
from optimize.vode_body import VO_HU
from optimize.words import (
    IC_DIR, IC_FIRST_STEP, IC_SPAN, IN_FAIL, IN_STATE, IN_STEPS, IN_TIMES, IV_FLOATS, IV_NT, IV_PAST, IV_TIMES,
    IVP_FAILED, IVP_FINISHED, IVP_METHOD_LSODA, IVP_METHOD_VODE, IVP_RUNNING, LSODA_NO_SCALE, VODE_CONVERGENCE,
    VODE_ERROR_TEST,
)
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK45
from pkpd.ode_bodies import PK_ODE_TOO_SMALL, RK_BETA, RK_CONTROL_LEN, RK_DFACTOR, RK_IFACTOR, RK_SAFETY
from pkpd.width_steps import ofinite, oint, om, onum, onumber, os, oword

comptime ODE_CLASS_FIRST = 24
comptime ODE_CLASS_LAST = 32
comptime _WHERE = "mojolearn.integrate.ode"
comptime _A_TS = 12
comptime _A_WORDS = 6
comptime _A_COUNTS = 7
comptime _A_ORIGIN = 8
comptime _I_COMPLEX = 85
comptime _I_WORDS_DTYPE = 81
comptime _ADDRESSES = 18
comptime _INTS = 86
comptime _FLOATS = 16

comptime IW_VODE = 1
comptime IW_ZVODE = 2
comptime IW_LSODA = 3
comptime IW_DOPRI5 = 4
comptime IW_DOP853 = 5

comptime _S_WORD = 0
comptime _S_METHOD = 1
comptime _S_STEPS = 2
comptime _S_ADAMS = 3
comptime _S_BDF = 4
comptime _S_MAX = 5
comptime _S_MIN = 6
comptime _S_FIRST = 7
comptime _S_LOWER = 8
comptime _S_UPPER = 9
comptime _S_JACOBIAN = 10
comptime _S_RTOLS = 11
comptime _S_ATOLS = 12
comptime _S_CONTROL = 13
comptime _S_HEAD = _S_CONTROL + RK_CONTROL_LEN

#: nsteps is below this
comptime _NEVER = 16777216
#: the steps one launch takes (it bounds the record between two of them; where a launch ends changes no word)
comptime _TAKEN = 512
comptime _FAR = 1e30


def _numbers(a: F5IntPtr, q: F5IntPtr, k: Int, address: Int, scale: Int = 1) raises -> List[Float64]:
    """Array k's float64 numbers (`scale` 2: complex ones, a pair each)."""
    return f5_lent[DType.float64](a[unsafe_offset=address], scale * f5_count(opt_shape(q, k)) if a[unsafe_offset=address] != 0 else 0)


def _put(name: String, values: List[Float64], dtype: Int, var shape: List[Int]) raises -> ResultArray:
    """The numbers as a field; complex128: a pair each."""
    var field = f5_field(name, dtype, shape, False)
    f5_fill(field, values)
    return field^


def _vector(name: String, values: List[Float64]) raises -> ResultArray:
    var count = len(values)
    return _put(name, values, MEMBER_F64, List[Int](length=1, fill=count))


def _single(name: String, value: Float64) raises -> ResultArray:
    return _put(name, List[Float64](length=1, fill=value), MEMBER_F64, List[Int]())


def _whole(name: String, value: Int) raises -> ResultArray:
    """One int64 number."""
    var field = f5_field(name, MEMBER_I64, List[Int](), False)
    f5_fill(field, List[Int64](length=1, fill=Int64(value)))
    return field^


def _held_state[W: DType, //](words: List[Scalar[W]], counts: List[Int32], mut fields: List[ResultArray]) raises:
    """The integrator's workspace as the object holds it, in the integration's word; empty: none has begun."""
    fields.append(_words_field("words", words, List[Int](length=1, fill=len(words))))
    var held = List[Int64](capacity=len(counts))
    for k in range(len(counts)):  # small-loop(a dozen ints and the pivots)
        held.append(Int64(counts[k]))
    var ints = f5_field("counts", MEMBER_I64, List[Int](length=1, fill=len(held)), False)
    f5_fill(ints, held)
    fields.append(ints^)


def _ends(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """t_min and t_max of an OdeSolution's times, checked as the class's constructor checks them."""
    var ts = f5_lent[DType.float64](a[unsafe_offset=_A_TS], q[unsafe_offset=84])
    var n = len(ts)
    if n < 2:
        raise Error("ValueError: Numbers of time stamps and interpolants don't match.")
    var up = True
    var down = True
    for k in range(1, n):  # admission: the times' order
        up = up and ts[k] > ts[k - 1]
        down = down and ts[k] < ts[k - 1]
    if not (up or down or (n == 2 and ts[0] == ts[1])):
        raise Error("ValueError: `ts` must be strictly increasing or decreasing.")
    var fields = List[ResultArray]()
    fields.append(_single("t_min", min(ts[0], ts[n - 1])))
    fields.append(_single("t_max", max(ts[0], ts[n - 1])))
    opt_ran_on_cpu(fields, "the two ends of the times are written out")
    f5_mint(fields^, result)


def _integrator(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy's `ode.set_integrator`: the word's own defaults where an option is None."""
    var where = String(_WHERE) + ".set_integrator"
    var word = q[unsafe_offset=73]
    var pairs = word >= IW_DOPRI5
    var wide = q[unsafe_offset=84] == STEPPER_FLOAT64  # dtype
    var least = onumber(stepper_rtol_min[DType.uint64]()) if wide else onumber(stepper_rtol_min[DType.float32]())
    var steps = q[unsafe_offset=76] if q[unsafe_offset=75] != 0 else 500
    if steps < 1 or steps > _NEVER - 1:
        raise Error("ValueError: " + where + ": nsteps must be in [1, 16777215], got " + String(steps))
    if q[unsafe_offset=77] < 0 or q[unsafe_offset=82] < 0 or q[unsafe_offset=83] < 0:
        raise Error("ValueError: " + where + ": order, max_order_ns and max_order_s must be nonnegative (0: the method's own)")
    var control = List[Float64](length=RK_CONTROL_LEN, fill=0.0)
    if pairs:  # 0 is the program's own number, as in Hairer's; dop853's two factors are those SciPy documents for it
        control[RK_SAFETY] = f[unsafe_offset=7] if f[unsafe_offset=7] != 0.0 else 0.9
        control[RK_IFACTOR] = f[unsafe_offset=8] if f[unsafe_offset=8] != 0.0 else (6.0 if word == IW_DOP853 else 10.0)
        control[RK_DFACTOR] = f[unsafe_offset=9] if f[unsafe_offset=9] != 0.0 else (0.3 if word == IW_DOP853 else 0.2)
        control[RK_BETA] = f[unsafe_offset=10]
        if (not (control[RK_SAFETY] > 1e-4 and control[RK_SAFETY] < 1.0) or not (control[RK_IFACTOR] >= 1.0)
                or not (control[RK_DFACTOR] > 0.0 and Float32(control[RK_DFACTOR]) < Float32(1))  # (1: a refused step again)
                or not (control[RK_BETA] >= 0.0 and control[RK_BETA] <= 0.2)):
            raise Error("ValueError: " + where + ": safety must be in (0.0001, 1), ifactor at least 1, dfactor in (0, 1) and beta "
                        + "in [0, 0.2]")
    elif f[unsafe_offset=7] != 0.0 or f[unsafe_offset=8] != 0.0 or f[unsafe_offset=9] != 0.0 or f[unsafe_offset=10] != 0.0:
        raise Error("TypeError: " + where + ": safety, ifactor, dfactor and beta are options of 'dopri5' and 'dop853', not of "
                    + "'vode', 'zvode' and 'lsoda'")
    var adams = q[unsafe_offset=77] if q[unsafe_offset=77] > 0 else (q[unsafe_offset=82] if q[unsafe_offset=82] > 0 else ADAMS_ORDERS)
    var bdf = q[unsafe_offset=77] if q[unsafe_offset=77] > 0 else (q[unsafe_offset=83] if q[unsafe_offset=83] > 0 else BDF_ORDERS)
    var method = q[unsafe_offset=74] if q[unsafe_offset=74] > 0 else 1
    var capped = ((q[unsafe_offset=82] != 0 and q[unsafe_offset=82] != ADAMS_ORDERS)  # (the schema's own defaults are the two methods' highest orders)
                  or (q[unsafe_offset=83] != 0 and q[unsafe_offset=83] != BDF_ORDERS))
    if pairs and (q[unsafe_offset=74] > 0 or q[unsafe_offset=77] > 0 or capped or f[unsafe_offset=4] >= 0.0 or f[unsafe_offset=5] >= 0.0 or f[unsafe_offset=6] > 0.0 or q[unsafe_offset=85] != 0):
        raise Error("TypeError: " + where + ": method, order, max_order_ns, max_order_s, lband, uband, min_step and "
                    + "with_jacobian are options of 'vode', 'zvode' and 'lsoda', not of 'dopri5' and 'dop853'")
    if word == IW_LSODA and (q[unsafe_offset=74] > 0 or q[unsafe_offset=77] > 0):
        raise Error("TypeError: " + where + ": 'lsoda' chooses between the two methods by itself: method and order are options "
                    + "of 'vode' and 'zvode'; max_order_ns and max_order_s cap its orders")
    if word < IW_LSODA and capped:
        raise Error("TypeError: " + where + ": max_order_ns and max_order_s are options of 'lsoda'; order caps that of 'vode' "
                    + "and 'zvode'")
    adams = min(adams, ADAMS_ORDERS)  # (VODE takes the smaller, too)
    bdf = min(bdf, BDF_ORDERS)
    var rtol = List[Float64]()
    var atol = List[Float64]()
    for side in range(2):  # small-loop(the two tolerances)
        var numbers: List[Float64] = [f[unsafe_offset=2 + side]]
        if q[unsafe_offset=78 + side] == 1:  # an array (ints 78, 79 the forms, 80, 81 the counts)
            numbers = f5_lent[DType.float64](a[unsafe_offset=8 + side], q[unsafe_offset=80 + side])
        for k in range(len(numbers)):  # admission: the tolerances
            if not (numbers[k] >= 0.0):
                raise Error("ValueError: " + where + ": rtol and atol must be nonnegative")
            if side == 0:
                rtol.append(max(numbers[k], least))
            else:
                atol.append(numbers[k])
    if not (f[unsafe_offset=0] >= 0.0) or not (f[unsafe_offset=1] >= 0.0) or not (f[unsafe_offset=6] >= 0.0):
        raise Error("ValueError: " + where + ": first_step, max_step and min_step must be nonnegative")
    var s: List[Float64] = [Float64(word), Float64(method), Float64(steps), Float64(adams), Float64(bdf), f[unsafe_offset=1], f[unsafe_offset=6], f[unsafe_offset=0],
                            f[unsafe_offset=4], f[unsafe_offset=5], Float64(q[unsafe_offset=85]), Float64(len(rtol)), Float64(len(atol))]
    s.extend(Span(control))
    s.extend(Span(rtol))
    s.extend(Span(atol))
    if wide:
        s.append(Float64(STEPPER_FLOAT64))
    var fields = List[ResultArray]()
    fields.append(_vector("settings", s))
    _held_state(List[Float32](), List[Int32](), fields)
    opt_ran_on_cpu(fields, "the object's settings are written out, nothing is computed")
    f5_mint(fields^, result)


def _default_settings() -> List[Float64]:
    """scipy's ode without set_integrator: vode, Adams, rtol 1e-6 (float32's floor here), atol 1e-12."""
    return [Float64(IW_VODE), 1.0, 500.0, Float64(ADAMS_ORDERS), Float64(BDF_ORDERS), 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 1.0, 1.0,
            0.0, 0.0, 0.0, 0.0, onumber(stepper_rtol_min[DType.float32]()), 1e-12]


def _code(word: Int, fail: Int) -> Int:
    """scipy's return code of a failed integration."""
    if word >= IW_DOPRI5:
        return -3
    if fail == LSODA_NO_SCALE:
        return -6
    if fail == VODE_ERROR_TEST:
        return -4
    if fail == PK_ODE_TOO_SMALL and word != IW_LSODA:
        return -1  # (VODE goes on without moving in t until nsteps is spent)
    return -5


def _notice(word: Int, code: Int) -> String:
    """scipy's warning: the integrator's class and its message."""
    var names: List[String] = ["vode", "zvode", "lsoda", "dopri5", "dop853"]
    var said: String
    if word >= IW_DOPRI5:
        said = "larger nsteps is needed" if code == -2 else "step size becomes too small"
    elif word == IW_LSODA:
        var texts: List[String] = [
            "Excess work done on this call (perhaps wrong Dfun type).", "Excess accuracy requested (tolerances too small).",
            "Illegal input detected (internal error).", "Repeated error test failures (internal error).",
            "Repeated convergence failures (perhaps bad Jacobian or tolerances).",
            "Error weight became zero during problem.",
        ]
        said = texts[-1 - code].copy()
    else:
        var texts: List[String] = [
            "Excess work done on this call. (Perhaps wrong MF.)", "Excess accuracy requested. (Tolerances too small.)",
            "Illegal input detected. (See printed message.)", "Repeated error test failures. (Check all input.)",
            "Repeated convergence failures. (Perhaps bad Jacobian supplied or wrong choice of MF or tolerances.)",
            "Error weight became zero during problem. (Solution component i vanished, and ATOL or ATOL(i) = 0.)",
        ]
        said = texts[-1 - code].copy()
    return names[word - 1] + ": " + said


def _settings(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[Float64]:
    """The settings the call gives, or the default integrator's where it gives none (scipy's ode without set_integrator)."""
    var s = _numbers(a, q, 4, 4)
    if len(s) == 0:
        s = _default_settings()
    # The settings are the caller's own numbers (`_integrator` answered them): the counts say where the tolerances stand, the
    # orders reach into the methods' tables and the word into the texts, so a list that is not one is refused here, once.
    elif (len(s) < _S_HEAD or not (s[_S_WORD] >= Float64(IW_VODE) and s[_S_WORD] <= Float64(IW_DOP853))
            or not (s[_S_STEPS] >= 1.0 and s[_S_STEPS] < Float64(_NEVER))
            or not (s[_S_ADAMS] >= 1.0 and s[_S_ADAMS] <= Float64(ADAMS_ORDERS))
            or not (s[_S_BDF] >= 1.0 and s[_S_BDF] <= Float64(BDF_ORDERS))
            or (Float64(len(s) - _S_HEAD) != s[_S_RTOLS] + s[_S_ATOLS]
                and not (Float64(len(s) - _S_HEAD - 1) == s[_S_RTOLS] + s[_S_ATOLS] and s[len(s) - 1] == Float64(STEPPER_FLOAT64)))):
        raise Error("ValueError: " + where + ": settings are not those that set_integrator answered")
    return s^


def _request(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, s: List[Float64], n: Int, span: List[Float64], rtol: List[Float64],
             atol: List[Float64]) -> F5Request:
    """solve_ivp's request over the object's numbers: the state, the parameters and the method are the caller's to lay. The three lists outlive it."""
    var r = F5Request(a, _ADDRESSES, q, _INTS, f, _FLOATS)
    r.lend(1, span)
    r.a[2] = 0
    r.a[4] = 0
    r.a[5] = 0
    r.lend(8, rtol)
    r.lend(9, atol)
    r.q[77] = 1
    r.q[78] = 1
    r.q[80] = n
    r.q[81] = n
    r.q[73] = 0  # solve_ivp's events
    r.q[76] = 0
    r.f[0] = s[_S_FIRST]
    r.f[1] = s[_S_MAX] if s[_S_MAX] > 0.0 else Float64.MAX
    r.f[4] = s[_S_LOWER]
    r.f[5] = s[_S_UPPER]
    r.f[6] = s[_S_MIN]
    return r^


def _f_params[W: DType](a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[Scalar[W]]:
    """f's numbers, float64 as the object keeps them, in the word of the integration."""
    var given = _numbers(a, q, 3, 3)
    var args = List[Scalar[W]](capacity=len(given))
    for k in range(len(given)):  # admission: the numbers
        args.append(oword[W](given[k]))
        if ofinite(oword[DType.uint64](given[k])) and not ofinite(args[k]):
            raise Error("ValueError: " + where + ": f_params[" + String(k) + "] is too large for float32, which the integration is in")
    return args^


def _pair[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, s: List[Float64], begin: List[Float64], paired: Bool,
                    span: List[Float64], rtol: List[Float64], atol: List[Float64], where: String, result: Int) raises:
    """`integrate` by 'dopri5' or 'dop853' in the word W (float64: dtype='float64', lane S10c): begun anew at every call, as SciPy's, so the object
    keeps no workspace of theirs."""
    var word = Int(s[_S_WORD])
    var n = len(begin)
    var state = List[Scalar[W]](capacity=n)
    for i in range(n):  # admission: the state
        state.append(oword[W](begin[i]))
    var args = _f_params[W](a, q, where)
    var r = _request(a, q, f, s, n, span, rtol, atol)
    r.lend(0, state)
    r.lend(3, args)
    if len(args) == 0:
        r.a[3] = 0
    r.q[79] = PK_METHOD_RK45 if word == IW_DOPRI5 else PK_METHOD_DOP853
    r.q[75] = 0  # (the two pairs read no Jacobian; scipy's take it and never call it)
    var own = LsodaOptions()
    for k in range(RK_CONTROL_LEN):  # small-loop(the four numbers of the step-size control)
        own.control.append(s[_S_CONTROL + k])  # (rounded to the call's word where the block is laid)
    var unsaid = List[String]()
    var plan = ivp_plan[W](r.addresses_view(), r.ints_view(), r.floats_view(), where, "f", False, own, String(""), unsaid)
    _ = len(r.a) + len(r.q) + len(r.f) + len(args)  # read through the request above
    var along = 1.0 if span[1] >= span[0] else -1.0
    plan.c[IC_FIRST_STEP] = oword[W](s[_S_FIRST])
    var none = List[Scalar[W]](length=1, fill=Scalar[W](0))
    var start = Int(state.unsafe_ptr())
    var words = List[Scalar[W]](length=plan.words, fill=Scalar[W](0))
    var counts = List[Int32](length=plan.ints, fill=Int32(0))
    _ = _launch(table, plan, start, words, counts, none, 0, False)  # f there and the first step's size
    # lane w922a: on a GPU the workspace goes up once and stays there from launch to launch
    var room = LentAnswers(False)
    var kept = 0  # its device address (0: on the host)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = _opt_ctx()
        kept = room.room(plan.words * (stepper_bytes[W]() // 4))
        var there = device_view[W](ctx, kept, plan.words)
        ctx.enqueue_copy(dst_buf=there, src_ptr=words.unsafe_ptr())  # (`words` outlives the first launch's wait)
        _ = there^
        plan.lend(1 << 4, 0)
    var left = Int(s[_S_STEPS])
    var ended = Int(counts[IN_STATE])
    var t = span[0]
    while left > 0 and ended != IVP_FINISHED and ended != IVP_FAILED:  # driver-loop: over the launches
        var record = _launch(table, plan, start, words, counts, none, min(left, _TAKEN), True, kept)
        left -= min(left, _TAKEN)
        ended = Int(counts[IN_STATE])
        var taken = Int(counts[IN_STEPS])
        if taken > 0:
            var row = (taken - 1) * (1 + n)
            t = plan.clock.at(record[row])
            for i in range(n):  # PACK: the state at the last step
                state[i] = record[row + 1 + i]
    _ = len(words) + len(room.rooms)  # the workspace, read by the launches
    var code = _code(word, Int(counts[IN_FAIL])) if ended == IVP_FAILED else (1 if ended == IVP_FINISHED else -2)
    var origin: List[Float64] = [span[0], along]
    _answered(_answer_state[W](state, paired), t, code, List[Float32](), List[Int32](), origin, word, result)


def _answered[W: DType, //](var y: ResultArray, t: Float64, code: Int, words: List[Scalar[W]], counts: List[Int32], origin: List[Float64], word: Int,
                            result: Int) raises:
    """What `integrate` leaves in the object."""
    var fields = List[ResultArray]()
    fields.append(y^)
    fields.append(_single("t", t))
    fields.append(_whole("code", code))
    _held_state(words, counts, fields)
    fields.append(_vector("origin", origin))
    if code < 0:
        var notices: List[String] = [_notice(word, code)]
        result_notices_append(fields, notices, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _integrate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `ode.integrate(t, step, relax)`."""
    var where = String(_WHERE) + ".integrate"
    var s = _settings(a, q, where)
    var word = Int(s[_S_WORD])
    var paired = q[unsafe_offset=_I_COMPLEX] != 0 or word == IW_ZVODE
    if word == IW_ZVODE and q[unsafe_offset=_I_COMPLEX] != 0:
        raise Error("ValueError: " + where + ": zvode must be used with ode, not complex_ode")
    var given = q[unsafe_offset=84] == MEMBER_C128
    if a[unsafe_offset=0] == 0 or f5_count(opt_shape(q, 0)) == 0:
        raise Error("ValueError: " + where + ": no initial value: call set_initial_value(y, t) first")
    if given and not paired:
        raise Error("ValueError: " + where + ": a complex state needs set_integrator('zvode'), or complex_ode")
    var y = _numbers(a, q, 0, 0, 2 if given else 1)
    var begin = List[Float64](capacity=2 * len(y))
    for i in range(len(y)):  # admission: the state
        begin.append(y[i])
        if paired and not given:
            begin.append(0.0)
    var n = len(begin)
    var t0 = _one(a, q, 1, "t")
    var t1 = _one(a, q, 2, "the time to integrate to")
    var multistep = word <= IW_LSODA
    var wide = len(s) == _S_HEAD + Int(s[_S_RTOLS]) + Int(s[_S_ATOLS]) + 1  # (`_settings`: the last word of a float64 integrator)
    var given_words = f5_count(opt_shape(q, _A_WORDS)) if a[unsafe_offset=_A_WORDS] != 0 else 0
    if multistep and given_words > 0 and q[unsafe_offset=_I_WORDS_DTYPE] != (MEMBER_F64 if wide else MEMBER_F32):
        raise Error("ValueError: " + where + ": words and counts are not the state of this integrator and f")  # (of the other precision)
    var held = f5_lent[DType.int64](a[unsafe_offset=_A_COUNTS], f5_count(opt_shape(q, _A_COUNTS)) if a[unsafe_offset=_A_COUNTS] != 0 else 0)
    var counts = List[Int32](capacity=len(held))
    for k in range(len(held)):  # small-loop(a dozen ints and the pivots)
        if held[k] < Int64(Int32.MIN) or held[k] > Int64(Int32.MAX):
            raise Error("ValueError: " + where + ": words and counts are not the state of this integrator and f")
        counts.append(Int32(held[k]))
    var origin = f5_lent[DType.float64](a[unsafe_offset=_A_ORIGIN], q[unsafe_offset=80])
    var begun = multistep and given_words > 0 and len(origin) == 2
    if not begun:
        origin = [t0, 1.0 if t1 >= t0 else -1.0]
    if t1 == t0 and not begun:  # nothing to do, as the solvers answer it
        var same: ResultArray
        if wide:
            same = _answer_state[DType.float64](begin, paired)
        else:
            same = _answer_state[DType.float32](_narrowed(begin), paired)
        _answered(same^, t0, 2 if multistep else 1, List[Float32](), List[Int32](), origin, word, result)
        return
    # solve_ivp's request over these numbers
    var span: List[Float64] = [origin[0], t1]
    var count = Int(s[_S_RTOLS])
    var others = Int(s[_S_ATOLS])
    if (count != 1 and count != n and 2 * count != n) or (others != 1 and others != n and 2 * others != n):
        raise Error("ValueError: " + where + ": rtol and atol hold one number, or one for each component of the state")
    var rtol = List[Float64](capacity=n)
    var atol = List[Float64](capacity=n)
    for i in range(n):  # admission: the components' tolerances (a complex component's two parts have one)
        rtol.append(s[_S_HEAD + (0 if count == 1 else (i if count == n else i // 2))])
        atol.append(s[_S_HEAD + count + (0 if others == 1 else (i if others == n else i // 2))])
    if not multistep:
        if wide:
            _pair[DType.uint64](a, q, f, table, s, begin, paired, span, rtol, atol, where, result)
        else:
            _pair[DType.float32](a, q, f, table, s, begin, paired, span, rtol, atol, where, result)
    elif wide:
        _multistep[DType.uint64](a, q, f, table, s, begin, paired, span, rtol, atol, begun, given_words, counts^, origin, t0, t1, where, result)
    else:
        _multistep[DType.float32](a, q, f, table, s, begin, paired, span, rtol, atol, begun, given_words, counts^, origin, t0, t1, where, result)


def _multistep[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, s: List[Float64], begin: List[Float64], paired: Bool,
                         span: List[Float64], rtol: List[Float64], atol: List[Float64], begun: Bool, given_words: Int, var counts: List[Int32],
                         origin: List[Float64], t0: Float64, t1: Float64, where: String, result: Int) raises:
    """`integrate` by 'vode', 'zvode' or 'lsoda' in the word W (float64: dtype='float64', lane S10c), which goes on from the object's workspace."""
    var word = Int(s[_S_WORD])
    var n = len(begin)
    var zero = oint[W](0)
    var single = q[unsafe_offset=73] != 0
    var relaxed = q[unsafe_offset=76] != 0 and not single
    var words = List[Scalar[W]](capacity=given_words)
    if given_words > 0:
        words.extend(Span(unsafe_ptr=stepper_words[W](a[unsafe_offset=_A_WORDS]), length=given_words))
    var state = List[Scalar[W]](capacity=n)
    for i in range(n):  # admission: the state
        state.append(oword[W](begin[i]))
    var args = _f_params[W](a, q, where)
    var r = _request(a, q, f, s, n, span, rtol, atol)
    r.lend(0, state)
    r.lend(3, args)
    if len(args) == 0:
        r.a[3] = 0
    r.q[79] = IVP_METHOD_LSODA if word == IW_LSODA else IVP_METHOD_VODE
    var own = LsodaOptions()
    if s[_S_LOWER] >= 0.0 or s[_S_UPPER] >= 0.0:
        own.lower = max(Int(s[_S_LOWER]), 0)
        own.upper = max(Int(s[_S_UPPER]), 0)
    own.min_step = max(s[_S_MIN], 0.0)
    own.adams_order = Int(s[_S_ADAMS])
    own.bdf_order = Int(s[_S_BDF])
    own.bdf = s[_S_METHOD] == 2.0
    own.newton = q[unsafe_offset=75] != 0 or s[_S_JACOBIAN] != 0.0 or own.lower >= 0  # (SciPy's choice of miter)
    own.paired = word == IW_ZVODE
    own.own_jac_args = True
    own.jac_args = _numbers(a, q, 5, 5)
    var unsaid = List[String]()
    var plan = ivp_plan[W](r.addresses_view(), r.ints_view(), r.floats_view(), where, "f", False, own, String(""), unsaid)
    _ = len(r.a) + len(r.q) + len(r.f) + len(span) + len(rtol) + len(atol) + len(args)  # read through the request above
    var along = origin[1]
    var target = oword[W](along * (t1 - origin[0]))  # as the solver keeps times
    plan.c[IC_DIR] = oword[W](along)
    plan.c[IC_SPAN] = target
    plan.c[IC_FIRST_STEP] = oword[W](s[_S_FIRST])
    var reached = List[Scalar[W]](length=1, fill=zero)
    if begun and (len(words) != plan.words or len(counts) != plan.ints or not _orders_held(plan, words)):
        raise Error("ValueError: " + where + ": words and counts are not the state of this integrator and f")
    var start = Int(state.unsafe_ptr())
    if not begun:
        words = List[Scalar[W]](length=plan.words, fill=zero)
        counts = List[Int32](length=plan.ints, fill=Int32(0))
        _ = _launch(table, plan, start, words, counts, reached, 0, False)  # f there and the first step's size
    var before = List[Scalar[W]]()  # (a GPU library's launches leave `words` as it is: below)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        before = words.copy()
    var before_counts = counts.copy()
    var code = 2
    # what is behind the last step cannot be answered any more (VODE's and LSODA's own test)
    var hu = words[ode_words_at[W](n) + (_LS_HU if word == IW_LSODA else VO_HU)]
    if begun and not single and ult(target, os(words[_FS_T], om(hu, onum[W, 1.0001]()))):
        code = -3
    counts[IN_STATE] = Int32(IVP_RUNNING)
    counts[IN_TIMES] = Int32(0)
    plan.p[IV_PAST] = 1
    if single:
        plan.c[IC_SPAN] = onum[W, _FAR]()
    elif not relaxed:  # the state at the time itself
        plan.p[IV_TIMES] = len(plan.c)
        plan.c.append(target)
        plan.p[IV_FLOATS] = len(plan.c)
        plan.p[IV_NT] = 1
        reached = List[Scalar[W]](length=n, fill=zero)
    var left = 1 if single else Int(s[_S_STEPS])
    var ended = Int(counts[IN_STATE])
    var t = t0
    if begun:
        t = origin[0] + along * onumber(words[_FS_T])
        for i in range(n):  # PACK: where the last call's steps ended
            state[i] = words[_FS_LEN + i]
    # lane w922a: on a GPU the workspace goes up once, stays there from launch to launch and comes home once, after the last
    # (it crossed twice at every launch)
    var room = LentAnswers(False)
    var kept = 0  # its device address (0: on the host)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if code > 0 and left > 0 and ended != IVP_FINISHED and ended != IVP_FAILED:
            var ctx = _opt_ctx()
            kept = room.room(plan.words * (stepper_bytes[W]() // 4))
            var there = device_view[W](ctx, kept, plan.words)
            ctx.enqueue_copy(dst_buf=there, src_ptr=words.unsafe_ptr())  # (`words` outlives the first launch's wait)
            _ = there^
            plan.lend(1 << 4, 0)
    while code > 0 and left > 0 and ended != IVP_FINISHED and ended != IVP_FAILED:  # driver-loop: over the launches
        var record = _launch(table, plan, start, words, counts, reached, min(left, _TAKEN), True, kept)
        left -= min(left, _TAKEN)
        ended = Int(counts[IN_STATE])
        var taken = Int(counts[IN_STEPS])
        if taken > 0:
            var row = (taken - 1) * (1 + n)
            t = origin[0] + along * onumber(record[row])
            for i in range(n):  # PACK: the state at the last step
                state[i] = record[row + 1 + i]
    if ended == IVP_FAILED:
        code = _code(word, Int(counts[IN_FAIL]))
    elif code > 0 and ended == IVP_FINISHED:
        if not relaxed and not single:
            t = t1
            for i in range(n):  # PACK: the interpolant at the time asked for
                state[i] = reached[i]
    elif code > 0 and not single:
        code = -1
    if ended == IVP_FAILED:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            words = before^
        counts = before_counts^
    elif kept != 0:
        words = words_home[W](kept, plan.words)
    _ = len(room.rooms)  # the workspace kept above, read by the launches and the line before this one
    _answered(_answer_state[W](state, paired), t, code, words, counts, origin, word, result)


def _narrowed(numbers: List[Float64]) -> List[Float32]:
    """A state in float32."""
    var state = List[Float32](capacity=len(numbers))
    for i in range(len(numbers)):  # admission: the state
        state.append(Float32(numbers[i]))
    return state^


def _answer_state[W: DType](state: List[Scalar[W]], paired: Bool) raises -> ResultArray:
    """The state as float64, or as complex128 from its pairs. W: float32, or a float64 as itself or as its 64 bits."""
    var y = List[Float64](capacity=len(state))
    for i in range(len(state)):  # PACK: the state
        comptime if W == DType.uint64:
            y.append(onumber(state[i]))
        else:
            y.append(Float64(state[i]))
    var count = len(state) // 2 if paired else len(state)
    return _put("y", y, MEMBER_C128 if paired else MEMBER_F64, List[Int](length=1, fill=count))


def _initial_value(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """scipy's `ode.set_initial_value(y, t)`: a scalar y is one component."""
    var shape = opt_shape(q, 0)
    if a[unsafe_offset=0] == 0 or len(shape) > 1:
        raise Error("ValueError: " + String(_WHERE) + ".set_initial_value: y must be a number or 1-dimensional")
    var paired = q[unsafe_offset=84] == MEMBER_C128
    var y = _numbers(a, q, 0, 0, 2 if paired else 1)
    var count = len(y) // 2 if paired else len(y)
    var fields = List[ResultArray]()
    fields.append(_put("y", y, MEMBER_C128 if paired else MEMBER_F64, List[Int](length=1, fill=count)))
    fields.append(_single("t", _one(a, q, 1, "t") if a[unsafe_offset=1] != 0 else 0.0))
    fields.append(_whole("code", 1))
    _held_state(List[Float32](), List[Int32](), fields)
    opt_ran_on_cpu(fields, "the state given is written out, nothing is computed")
    f5_mint(fields^, result)


def ode_class_run(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """Operations 24 to 32 (module note)."""
    if operation == 24:
        _ends(a, q, result)
    elif operation == 25:
        _integrator(a, q, f, result)
    elif operation == 26:
        _initial_value(a, q, result)
    elif operation == 27:
        var numbers = _numbers(a, q, 3, 3)  # (a float64 integration reads them as they were given)
        var fields = List[ResultArray]()
        fields.append(_vector("f_params" if q[unsafe_offset=73] == 0 else "jac_params", numbers))
        opt_ran_on_cpu(fields, "the program's parameters are written out, nothing is computed")
        f5_mint(fields^, result)
    elif operation == 28:
        _integrate(a, q, f, table, result)
    elif operation == 29:
        var fields = List[ResultArray]()
        fields.append(opt_put_flag("success", q[unsafe_offset=73] > 0))
        opt_ran_on_cpu(fields, "one word is tested")
        f5_mint(fields^, result)
    elif operation == 31:  # an ode before anything is set: vode's settings, no state, no parameters
        var none = List[Float64]()
        var fields = List[ResultArray]()
        fields.append(_vector("settings", _default_settings()))
        fields.append(_vector("y", none))
        fields.append(_single("t", 0.0))
        fields.append(_vector("f_params", none))
        fields.append(_vector("jac_params", none))
        fields.append(_whole("code", 1))
        _held_state(List[Float32](), List[Int32](), fields)
        fields.append(_vector("origin", none))
        opt_ran_on_cpu(fields, "an object's first settings are written out")
        f5_mint(fields^, result)
    elif operation == 32:
        var s = _settings(a, q, String(_WHERE) + ".set_solout")
        if Int(s[_S_WORD]) < IW_DOPRI5:
            raise Error("ValueError: selected integrator does not support solout, choose another one")
        var fields = List[ResultArray]()
        fields.append(_vector("settings", s))
        opt_ran_on_cpu(fields, "the object's settings are written out, nothing is computed")
        f5_mint(fields^, result)
    else:
        var fields = List[ResultArray]()
        fields.append(_whole("return_code", q[unsafe_offset=73]))
        opt_ran_on_cpu(fields, "one word is written out")
        f5_mint(fields^, result)
