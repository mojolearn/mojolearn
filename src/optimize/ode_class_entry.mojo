# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.integrate's OdeSolution (_ivp/common.py), ode and complex_ode (_ode.py): operations 23 to 30 of the optimize family's
function entry (lane w813, 2026-12-24), on the integrations solve_ivp runs (the family table's operation 6). No second body.

ODE_SOLUTION. A solution is the problem and the times its solver stepped at (`ts`, solve_ivp's own steps): its value at a
time is solve_ivp's answer there with t_eval, number for number, so a call integrates once however many times it is asked for.

ODE. Each integrator word runs its own method, from (t, y) to the time asked for:
  vode, zvode  a multistep method of variable order and step in Nordsieck's form, method 'adams' (order 1 to 12) or 'bdf' (1
               to 5): the formulas of optimize/lsoda_body.mojo held to that one family, LSODA's change of method put out of
               reach in the state's own words before the first step (`_hold_family`)
  lsoda        LSODA as it is
  dopri5       RK45's tableau, dop853 DOP853's
zvode's state is complex: the program takes and answers 2 n real values, re and im in turn, as scipy's complex_ode hands
them to a real method.

THE SETTINGS set_integrator answers (float64): the word (IW_*), 1 adams or 2 bdf, nsteps, the two orders, max_step, min_step,
first_step (0: none), lband, uband (-1: none), with_jacobian, rtol's count, atol's, then their numbers.

THE REQUEST is solve_ivp's (optimize/ivp_fn_entry.mojo), read by its own `ivp_plan`, with these words:
  23 ode_solution_evaluate  array 2 the times asked for, 12 ts (its count int 84)
  24 ode_solution_ends      array 12 ts
  25 ode_integrator         ints 73 the word, 74 the method, 75 nsteps given, 76 its value, 77 order (0: none), 82, 83 the
                            orders' caps; rtol and atol as solve_ivp's; floats 0 first_step, 1 max_step, 4 lband, 5 uband, 6
                            min_step; int 85 with_jacobian
  26 ode_initial_value      arrays 0 y (its dtype int 84), 1 t
  27 ode_f_params, ode_jac_params   array 3; int 73 whose they are (1: jac's)
  28 ode_integrate          arrays 0 y, 1 t, 2 the time asked for, 3 f's numbers, 4 the settings (absent: vode's), 5 jac's
                            numbers; ints 72 f, 74, 75, 82, 83 jac, 73 step, 76 relax, 84 y's dtype, 85 complex
  29 ode_successful, 30 ode_return_code   int 73 the code
  31 ode_new                nothing: what an ode holds before anything is set
Python-free, no state; once per call."""
from std.builtin.sort import sort
from core.fn_f5_shared import F5IntPtr, F5FloatPtr, f5_addr, f5_count, f5_field, f5_mint
from core.member_abi import MEMBER_C128, MEMBER_F32, MEMBER_F64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import ResultArray, result_notices_append
from optimize.fn_shared import opt_put_flag, opt_put_int, opt_shape
from optimize.ivp_body import _FS_LEN
from optimize.ivp_fn_entry import IvpPlan, _ivp_fields, ivp_plan
from optimize.lsoda_body import _LS_ICOUNT, _LS_METH, _LS_SWITCHED, ivs_layout
from optimize.lsoda_table import ADAMS_ORDERS, BDF_ORDERS, LsodaOptions
from optimize.ode_solver_entry import _launch, _one
from optimize.words import (
    IN_FAIL, IN_LEN, IN_STATE, IN_STEPS, IV_STEPS, IVP_FAILED, IVP_FINISHED, IVP_METHOD_LSODA, LSODA_EXCESS, LSODA_NO_SCALE,
)
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK45

comptime ODE_CLASS_FIRST = 23
comptime ODE_CLASS_LAST = 31
comptime _WHERE = "mojolearn.integrate.ode"
comptime _A_TS = 12
comptime _I_COMPLEX = 85
comptime _ADDRESSES = 17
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
comptime _S_HEAD = 13

#: steps no integration of this entry takes (nsteps is at most this)
comptime _NEVER = 16777216
#: the steps one launch takes (it bounds the record between two of them; where a launch ends changes no word)
comptime _TAKEN = 512
#: scipy's smallest rtol of a float32 integration (optimize/ivp_fn_entry.mojo's floor)
comptime _RTOL_MIN = 1.1920928955078125e-05
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _numbers(a: F5IntPtr, q: F5IntPtr, k: Int, address: Int, scale: Int = 1) raises -> List[Float64]:
    """Array k's float64 numbers (`scale` 2: complex ones, a pair each)."""
    var l = List[Float64]()
    if a[address] != 0:
        l.extend(Span(unsafe_ptr=_F64P(unsafe_from_address=a[address]), length=scale * f5_count(opt_shape(q, k))))
    return l^


def _put(name: String, values: List[Float64], dtype: Int, var shape: List[Int]) -> ResultArray:
    """The numbers as a field; complex128: a pair each."""
    var field = f5_field(name, dtype, shape, False)
    var dst = _F64P(unsafe_from_address=f5_addr(field))
    for i in range(len(values)):  # PACK: the field's numbers
        dst[i] = values[i]
    return field^


def _single(name: String, value: Float64) -> ResultArray:
    return _put(name, List[Float64](length=1, fill=value), MEMBER_F64, List[Int]())


struct _Request(Movable):
    """A request of solve_ivp's layout over lists of this entry's, which outlive the calls it is given to."""

    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr):
        self.a = List[Int](capacity=_ADDRESSES)
        self.q = List[Int](capacity=_INTS)
        self.f = List[Float64](capacity=_FLOATS)
        for k in range(_ADDRESSES):  # small-loop(the request's addresses)
            self.a.append(a[k])
        for k in range(_INTS):  # small-loop(the request's ints)
            self.q.append(q[k])
        for k in range(_FLOATS):  # small-loop(the request's floats)
            self.f.append(f[k])

    def lend(mut self, slot: Int, values: List[Float64]):
        """A list of numbers as the 1-D array `slot`."""
        self.a[slot] = Int(values.unsafe_ptr())
        self.q[slot] = 1
        self.q[8 + 8 * slot] = len(values)

    def ints(self) -> F5IntPtr:
        return F5IntPtr(unsafe_from_address=Int(self.q.unsafe_ptr()))

    def addresses(self) -> F5IntPtr:
        return F5IntPtr(unsafe_from_address=Int(self.a.unsafe_ptr()))

    def floats(self) -> F5FloatPtr:
        return F5FloatPtr(unsafe_from_address=Int(self.f.unsafe_ptr()))


# ---------------------------------------------------------------- OdeSolution


def _solution_times(a: F5IntPtr, q: F5IntPtr) raises -> List[Float64]:
    """ts, checked as the class's constructor checks it."""
    if a[_A_TS] == 0 or q[84] < 2:
        raise Error("ValueError: Numbers of time stamps and interpolants don't match.")
    var ts = List[Float64]()
    ts.extend(Span(unsafe_ptr=_F64P(unsafe_from_address=a[_A_TS]), length=q[84]))
    var up = True
    var down = True
    for k in range(1, len(ts)):  # admission: the times' order
        up = up and ts[k] > ts[k - 1]
        down = down and ts[k] < ts[k - 1]
    if not (up or down or (len(ts) == 2 and ts[0] == ts[1])):
        raise Error("ValueError: `ts` must be strictly increasing or decreasing.")
    return ts^


def _solution_evaluate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `OdeSolution.__call__`: (n,) at one time, (n, m) at m, in any order."""
    var where = String("mojolearn.integrate.OdeSolution")
    var ts = _solution_times(a, q)
    var shape = opt_shape(q, 2)
    if a[2] == 0 or len(shape) > 1:
        raise Error("ValueError: `t` must be a float or a 1-D array.")
    var asked = _numbers(a, q, 2, 2)
    var m = len(asked)
    var first = ts[0]
    var last = ts[len(ts) - 1]
    var low = min(first, last)
    var high = max(first, last)
    # the times rising along the integration, each once: solve_ivp takes them in that order
    var order = List[Int](capacity=m)
    for k in range(m):  # admission: the times
        if not (asked[k] >= low and asked[k] <= high):
            raise Error("ValueError: " + where + ": the solution answers between " + String(low) + " and " + String(high)
                        + ", got " + String(asked[k]))
        order.append(k)

    var rising = last >= first

    def before(x: Int, y: Int) {imm asked, imm rising} -> Bool:
        return asked[x] < asked[y] if rising else asked[x] > asked[y]

    var span = Span(order)
    sort(span, before)
    var times = List[Float64](capacity=m)
    var place = List[Int](length=m, fill=0)
    for k in range(m):  # admission: the times without repeats
        if len(times) == 0 or asked[order[k]] != times[len(times) - 1]:
            times.append(asked[order[k]])
        place[order[k]] = len(times) - 1
    var n = f5_count(opt_shape(q, 0))
    var out_shape: List[Int] = [n]
    if len(shape) == 1:
        out_shape.append(m)
    var fields = List[ResultArray]()
    if m == 0:
        fields.append(f5_field("y", MEMBER_F32, out_shape, False))
        f5_mint(fields^, result)
        return
    var r = _Request(a, q, f)
    r.lend(2, times)
    r.a[4] = 0  # (t_min and t_max: solve_ivp's words of events there)
    r.a[5] = 0
    r.q[73] = 0
    var own = _lsoda_options(f)
    var unsaid = List[String]()  # (solve_ivp said them)
    var answer = _ivp_fields(r.addresses(), r.ints(), r.floats(), table, where, "fun", False, own, String(""), unsaid)
    _ = len(r.a) + len(r.q) + len(r.f) + len(times)  # read through the request above
    var states = List[Float32]()
    for k in range(len(answer)):  # small-loop(the answer's fields)
        if answer[k].name == "y":
            if answer[k].cols != len(times):
                raise Error("RuntimeError: " + where + ": the integration did not come to the times asked for")
            states.extend(Span(unsafe_ptr=MutPointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=f5_addr(answer[k])), length=n * len(times)))
    var field = f5_field("y", MEMBER_F32, out_shape, False)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f5_addr(field))
    for i in range(n):  # PACK: a row a component
        for k in range(m):  # PACK: the times in the caller's order
            dst[i * m + k] = states[i * len(times) + place[k]]
    fields.append(field^)
    f5_mint(fields^, result)


def _lsoda_options(f: F5FloatPtr) -> LsodaOptions:
    """What only LSODA reads of solve_ivp's request, already admitted by the call that made the solution."""
    var own = LsodaOptions()
    if f[4] >= 0.0 or f[5] >= 0.0:
        own.lower = max(Int(f[4]), 0)
        own.upper = max(Int(f[5]), 0)
    own.min_step = max(f[6], 0.0)
    return own^


# ---------------------------------------------------------------- ode, complex_ode


def _integrator(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy's `ode.set_integrator`: the word's own defaults where an option is None."""
    var where = String(_WHERE) + ".set_integrator"
    var word = q[73]
    var pairs = word >= IW_DOPRI5
    var steps = q[76] if q[75] != 0 else 500
    if steps < 1 or steps > _NEVER - 1:
        raise Error("ValueError: " + where + ": nsteps must be in [1, 16777215], got " + String(steps))
    var adams = q[77] if q[77] > 0 else (q[82] if q[82] > 0 else ADAMS_ORDERS)
    var bdf = q[77] if q[77] > 0 else (q[83] if q[83] > 0 else BDF_ORDERS)
    var method = q[74] if q[74] > 0 else 1
    if pairs and (q[74] > 0 or q[77] > 0 or q[82] > 0 or q[83] > 0 or f[4] >= 0.0 or f[5] >= 0.0 or f[6] > 0.0):
        raise Error("TypeError: " + where + ": method, order, max_order_ns, max_order_s, lband, uband and min_step are options "
                    + "of 'vode', 'zvode' and 'lsoda', not of 'dopri5' and 'dop853'")
    if word == IW_LSODA and q[74] > 0:
        raise Error("TypeError: " + where + ": 'lsoda' chooses between the two methods by itself: method is an option of "
                    + "'vode' and 'zvode'")
    if adams > ADAMS_ORDERS:
        adams = ADAMS_ORDERS  # (VODE takes the smaller, too)
    if bdf > BDF_ORDERS:
        bdf = BDF_ORDERS
    var rtol = List[Float64]()
    var atol = List[Float64]()
    for side in range(2):  # small-loop(the two tolerances)
        var numbers = List[Float64]()
        if q[77 + 1 + side] == 1:  # an array (ints 78, 79 the forms, 80, 81 the counts)
            numbers.extend(Span(unsafe_ptr=_F64P(unsafe_from_address=a[8 + side]), length=q[80 + side]))
        else:
            numbers.append(f[2 + side])
        for k in range(len(numbers)):  # admission: the tolerances
            if not (numbers[k] >= 0.0):
                raise Error("ValueError: " + where + ": rtol and atol must be nonnegative")
            if side == 0:
                rtol.append(max(numbers[k], _RTOL_MIN))
            else:
                atol.append(numbers[k])
    if not (f[0] >= 0.0) or not (f[1] >= 0.0) or not (f[6] >= 0.0):
        raise Error("ValueError: " + where + ": first_step, max_step and min_step must be nonnegative")
    var s: List[Float64] = [Float64(word), Float64(method), Float64(steps), Float64(adams), Float64(bdf), f[1], f[6], f[0],
                            f[4], f[5], Float64(q[85]), Float64(len(rtol)), Float64(len(atol))]
    s.extend(Span(rtol))
    s.extend(Span(atol))
    var count = len(s)
    var fields = List[ResultArray]()
    fields.append(_put("settings", s, MEMBER_F64, List[Int](length=1, fill=count)))
    f5_mint(fields^, result)


def _default_settings() -> List[Float64]:
    """scipy's ode without set_integrator: vode, Adams, rtol 1e-6 (float32's floor here), atol 1e-12."""
    return [Float64(IW_VODE), 1.0, 500.0, Float64(ADAMS_ORDERS), Float64(BDF_ORDERS), 0.0, 0.0, 0.0, -1.0, -1.0, 1.0, 1.0, 1.0,
            _RTOL_MIN, 1e-12]


def _hold_family(mut words: List[Float32], n: Int, bdf: Bool):
    """LSODA's state before its first step, held to one family: the steps until a change is looked at are more than any call
    takes, and BDF is entered as `_step` enters it after a change of method."""
    var o = ivs_layout[IVP_METHOD_LSODA](n, _FS_LEN, IN_LEN, Float32(0), Float32(0), Float32(0))
    words[o.rr + _LS_ICOUNT] = Float32(_NEVER)
    if bdf:
        words[o.rr + _LS_METH] = Float32(2)
        words[o.rr + _LS_SWITCHED] = Float32(1)


def _code(word: Int, state: Int, fail: Int) -> Int:
    """scipy's return code of the integrator: positive where it came to an end."""
    if state == IVP_FAILED:
        if word >= IW_DOPRI5:
            return -3
        if fail == LSODA_NO_SCALE:
            return -6
        return -1 if fail == LSODA_EXCESS else -5
    return 1 if word >= IW_DOPRI5 else 2


def _integrate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `ode.integrate(t, step, relax)`."""
    var where = String(_WHERE) + ".integrate"
    var s = _numbers(a, q, 4, 4)
    if len(s) < _S_HEAD:
        s = _default_settings()
    var word = Int(s[_S_WORD])
    var paired = q[_I_COMPLEX] != 0 or word == IW_ZVODE
    if word == IW_ZVODE and q[_I_COMPLEX] != 0:
        raise Error("ValueError: " + where + ": zvode must be used with ode, not complex_ode")
    var given = q[84] == MEMBER_C128
    if a[0] == 0 or f5_count(opt_shape(q, 0)) == 0:
        raise Error("ValueError: " + where + ": no initial value: call set_initial_value(y, t) first")
    if given and not paired:
        raise Error("ValueError: " + where + ": a complex state needs set_integrator('zvode'), or complex_ode")
    var y = _numbers(a, q, 0, 0, 2 if given else 1)
    var state = List[Float32](capacity=2 * len(y))
    for i in range(len(y)):  # admission: the state
        state.append(Float32(y[i]))
        if paired and not given:
            state.append(Float32(0))
    var n = len(state)
    var t0 = _one(a, q, 1, "t")
    var t1 = _one(a, q, 2, "the time to integrate to")
    var fields = List[ResultArray]()
    if t1 == t0:  # nothing to do, as the solvers answer it
        fields.append(_answer_state(state, paired))
        fields.append(_single("t", t0))
        fields.append(opt_put_int("code", 1 if word >= IW_DOPRI5 else 2))
        f5_mint(fields^, result)
        return
    if a[5] != 0:
        _same_numbers(a, q, where)
    # solve_ivp's request over these numbers
    var span: List[Float64] = [t0, t1]
    var count = Int(s[_S_RTOLS])
    var others = Int(s[_S_ATOLS])
    var rtol = List[Float64](capacity=n)
    var atol = List[Float64](capacity=n)
    if (count != 1 and count != n and 2 * count != n) or (others != 1 and others != n and 2 * others != n):
        raise Error("ValueError: " + where + ": rtol and atol hold one number, or one for each component of the state")
    for i in range(n):  # admission: the components' tolerances (a complex component's two parts have one)
        rtol.append(s[_S_HEAD + (0 if count == 1 else (i if count == n else i // 2))])
        atol.append(s[_S_HEAD + count + (0 if others == 1 else (i if others == n else i // 2))])
    var r = _Request(a, q, f)
    r.a[0] = Int(state.unsafe_ptr())
    r.q[0] = 1
    r.q[8] = n
    r.lend(1, span)
    r.a[2] = 0
    r.a[4] = 0
    r.a[5] = 0
    r.a[8] = Int(rtol.unsafe_ptr())
    r.a[9] = Int(atol.unsafe_ptr())
    r.q[77] = 1
    r.q[78] = 1
    r.q[80] = n
    r.q[81] = n
    r.q[73] = 0  # solve_ivp's events
    r.q[76] = 1 if s[_S_FIRST] > 0.0 and s[_S_FIRST] <= abs(t1 - t0) else 0
    if s[_S_JACOBIAN] == 0.0:
        r.q[75] = 0
    r.f[0] = s[_S_FIRST]
    r.f[1] = s[_S_MAX] if s[_S_MAX] > 0.0 else Float64.MAX
    r.f[4] = s[_S_LOWER]
    r.f[5] = s[_S_UPPER]
    r.f[6] = s[_S_MIN]
    var multistep = word <= IW_LSODA
    r.q[79] = IVP_METHOD_LSODA if multistep else (PK_METHOD_RK45 if word == IW_DOPRI5 else PK_METHOD_DOP853)
    if not multistep:
        r.q[75] = 0  # (the two pairs read no Jacobian; scipy's take it and never call it)
    var own = LsodaOptions()
    if multistep:
        own = _lsoda_options(r.floats())
        own.adams_order = Int(s[_S_ADAMS])
        own.bdf_order = Int(s[_S_BDF])
    var unsaid = List[String]()
    var plan = ivp_plan(r.addresses(), r.ints(), r.floats(), where, "f", False, own, String(""), unsaid)
    _ = len(r.a) + len(r.q) + len(r.f) + len(span) + len(rtol) + len(atol)  # read through the request above
    var words = List[Float32](length=plan.words, fill=Float32(0))
    var counts = List[Int32](length=plan.ints, fill=Int32(0))
    var none = List[Float32](length=1, fill=Float32(0))
    var start = Int(state.unsafe_ptr())
    _ = _launch(table, plan, start, words, counts, none, 0, False)  # f there and the first step's size
    if word == IW_VODE or word == IW_ZVODE:
        _hold_family(words, n, s[_S_METHOD] == 2.0)
    var single = q[73] != 0 and multistep  # integrate(t, step=True)
    var left = 1 if single else Int(s[_S_STEPS])
    var ended = Int(counts[IN_STATE])
    var t = t0
    while left > 0 and ended != IVP_FINISHED and ended != IVP_FAILED:  # driver-loop: over the launches of at most _TAKEN steps
        var record = _launch(table, plan, start, words, counts, none, min(left, _TAKEN), True)
        left -= min(left, _TAKEN)
        ended = Int(counts[IN_STATE])
        var taken = Int(counts[IN_STEPS])
        if taken > 0:
            var row = (taken - 1) * (1 + n)
            t = plan.clock.at(record[row])
            for i in range(n):  # PACK: the state at the last step
                state[i] = record[row + 1 + i]
    var code = _code(word, ended, Int(counts[IN_FAIL]))
    var notices = List[String]()
    if ended != IVP_FINISHED and ended != IVP_FAILED and not single:
        code = -2 if word >= IW_DOPRI5 else -1
        notices.append(_name(word) + (": larger nsteps is needed" if word >= IW_DOPRI5 else ": Excess work done on this call. "
                                      + "(Perhaps wrong MF.)"))
    elif code == -3:
        notices.append(_name(word) + ": step size becomes too small")
    elif code < 0:
        notices.append(_name(word) + (": Error weight became zero during problem. (Solution component i vanished, and ATOL or "
                                      + "ATOL(i) = 0.)" if code == -6 else ": Repeated convergence failures. (Perhaps bad "
                                      + "Jacobian supplied or wrong choice of MF or tolerances.)"))
    fields.append(_answer_state(state, paired))
    fields.append(_single("t", t))
    fields.append(opt_put_int("code", code))
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _answer_state(state: List[Float32], paired: Bool) -> ResultArray:
    """The state as float64, or as complex128 from its pairs."""
    var y = List[Float64](capacity=len(state))
    for i in range(len(state)):  # PACK: the state
        y.append(Float64(state[i]))
    var count = len(state) // 2 if paired else len(state)
    return _put("y", y, MEMBER_C128 if paired else MEMBER_F64, List[Int](length=1, fill=count))


def _name(word: Int) -> String:
    var names: List[String] = ["vode", "zvode", "lsoda", "dopri5", "dop853"]
    return names[word - 1].copy()


def _same_numbers(a: F5IntPtr, q: F5IntPtr, where: String) raises:
    """set_jac_params' numbers are f's: one integration gives its programs one set."""
    var count = f5_count(opt_shape(q, 5))
    var same = a[3] != 0 and f5_count(opt_shape(q, 3)) == count
    if same:
        var fs = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[3])
        var js = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[5])
        for k in range(count):  # small-loop(the programs' numbers)
            same = same and fs[k] == js[k]
    if count > 0 and not same:
        raise Error("ValueError: " + where + ": jac's program takes the numbers f's takes: set_jac_params must hold what "
                    + "set_f_params holds")


def _initial_value(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """scipy's `ode.set_initial_value(y, t)`: a scalar y is one component."""
    var shape = opt_shape(q, 0)
    if a[0] == 0 or len(shape) > 1:
        raise Error("ValueError: " + String(_WHERE) + ".set_initial_value: y must be a number or 1-dimensional")
    var paired = q[84] == MEMBER_C128
    var y = _numbers(a, q, 0, 0, 2 if paired else 1)
    var fields = List[ResultArray]()
    var count = len(y) // 2 if paired else len(y)
    fields.append(_put("y", y, MEMBER_C128 if paired else MEMBER_F64, List[Int](length=1, fill=count)))
    fields.append(_single("t", _one(a, q, 1, "t") if a[1] != 0 else 0.0))
    fields.append(opt_put_int("code", 1))
    f5_mint(fields^, result)


def ode_class_run(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """Operations 23 to 31 (module note)."""
    if operation == 23:
        _solution_evaluate(a, q, f, table, result)
    elif operation == 24:
        var ts = _solution_times(a, q)
        var fields = List[ResultArray]()
        fields.append(_single("t_min", min(ts[0], ts[len(ts) - 1])))
        fields.append(_single("t_max", max(ts[0], ts[len(ts) - 1])))
        f5_mint(fields^, result)
    elif operation == 25:
        _integrator(a, q, f, result)
    elif operation == 26:
        _initial_value(a, q, result)
    elif operation == 27:
        var numbers = List[Float64]()
        if a[3] != 0:
            var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[3])
            for k in range(f5_count(opt_shape(q, 3))):  # admission: the numbers
                numbers.append(Float64(src[k]))
        var fields = List[ResultArray]()
        var count = len(numbers)
        fields.append(_put("f_params" if q[73] == 0 else "jac_params", numbers, MEMBER_F64, List[Int](length=1, fill=count)))
        f5_mint(fields^, result)
    elif operation == 28:
        _integrate(a, q, f, table, result)
    elif operation == 29:
        var fields = List[ResultArray]()
        fields.append(opt_put_flag("success", q[73] > 0))
        f5_mint(fields^, result)
    elif operation == 31:  # an ode before anything is set: vode's settings, no state, no parameters
        var fields = List[ResultArray]()
        var s = _default_settings()
        var count = len(s)
        var none = List[Float64]()
        fields.append(_put("settings", s, MEMBER_F64, List[Int](length=1, fill=count)))
        fields.append(_put("y", none, MEMBER_F64, List[Int](length=1, fill=0)))
        fields.append(_single("t", 0.0))
        fields.append(_put("f_params", none, MEMBER_F64, List[Int](length=1, fill=0)))
        fields.append(_put("jac_params", none, MEMBER_F64, List[Int](length=1, fill=0)))
        fields.append(opt_put_int("code", 1))
        f5_mint(fields^, result)
    else:
        var fields = List[ResultArray]()
        fields.append(opt_put_int("return_code", q[73]))
        f5_mint(fields^, result)
