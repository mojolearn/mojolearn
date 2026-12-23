# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize_scalar, root_scalar, brentq, bisect and newton behind the C interface (lane w730; scipy.optimize's functions
of one variable). THE FUNCTION is a UserObjective, minimize's own form of a caller's function (a saved mojolearn.ops
program of one input value and one output value: optimize/fn_shared.mojo `opt_objective_plan`), never a Python
callable; its derivative is the program's (the reverse sweep of usermodel/eval.mojo) or a second program's.

HOST FUNCTIONS ON EVERY COLUMN, as linear_sum_assignment: one solve is one chain of evaluations of one float32
variable, each choosing the next, so there is nothing to split; newton's many starts are the independent units and run
across the host's workers. The bodies: optimize/scalar_body.mojo and optimize/root_body.mojo, float32.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; every function's own words):
  arrays 0  bracket (minimize_scalar, root_scalar) or x0 (newton); 1 bounds (minimize_scalar)
  ints  72  the function's UserObjective handle; 73 fprime's, 76 fprime2's (0: none); 75 fprime=True, 74 fprime2=True;
        77 x0 given, 78 x1 given, 80 xtol (or tol) given, 81 rtol given; 79 the method (-1: None);
        80 also full_output (brentq, bisect, newton, whose tolerances are always given);
        84 maxiter (-1: the method's own); 85 disp; 82, 83 and addresses 8, 9 the options dict
  floats 0  x0 (root_scalar) or a (brentq, bisect); 1 x1 or b; 2 xtol or tol; 3 rtol
Python-free, no state; one copy of each program's plan per call, the scratch allocated once per solving task."""
from std.math import ceildiv
from checks.numerics import _nd_inf
from core.fn_f5_shared import F5IntPtr, F5FloatPtr, f5_count, f5_field, f5_text_field, f5_addr, f5_mint
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_abi import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE, MEMBER_NOTICE_CATEGORY_RUNTIME
from core.result_array import result_notices_append
from core.result_store import ResultArray
from optimize.fn_shared import (
    OptOptions, opt_options, opt_int, opt_unknown, opt_where, opt_shape, opt_objective_plan, opt_one_value,
)
from optimize.linalg_body import PF, opt_abs
from optimize.root_body import (
    OptSlopeFn, root_bracketed, root_newton, root_secant, RR_X, RR_IT, RR_CALLS, RR_FLAG, RR_NOTE, RR_AUX, RR_LEN,
    RF_CONVERGED, RF_SIGN, RF_LIMIT, RF_VALUE, RN_ZERO_SLOPE, RN_SECANT, ROOT_BISECT, ROOT_BRENTQ, ROOT_BRENTH,
    ROOT_RIDDER, ROOT_TOMS748, ROOT_NEWTON, ROOT_SECANT, ROOT_HALLEY,
)
from optimize.scalar_body import (
    OptScalarFn, opt_scalar_min, opt_scalar_bounded, SR_X, SR_F, SR_NIT, SR_NFEV, SR_FLAG, SR_LEN, SF_OK, SF_MAXITER,
    SF_NAN, SF_BRACKET, SF_BRACKET_LIMIT, SF_BRACKET_VALUES,
)
from usermodel.eval import um_value, um_value_grad
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_SLOTS

comptime OPTIMIZE_FN_MINIMIZE_SCALAR = 5
comptime OPTIMIZE_FN_ROOT_SCALAR = 6
comptime OPTIMIZE_FN_BRENTQ = 7
comptime OPTIMIZE_FN_BISECT = 8
comptime OPTIMIZE_FN_NEWTON = 9
comptime SCALAR_FN_FIRST = 5
comptime SCALAR_FN_LAST = 9

comptime _I_FUN = 72
comptime _I_FPRIME = 73
comptime _I_FPRIME2_SELF = 74
comptime _I_FPRIME_SELF = 75
comptime _I_FPRIME2 = 76
comptime _I_X0_GIVEN = 77
comptime _I_X1_GIVEN = 78
comptime _I_METHOD = 79
comptime _I_FULL_OUTPUT = 80
comptime _I_XTOL_GIVEN = 80
comptime _I_RTOL_GIVEN = 81
comptime _I_MAXITER = 84
comptime _I_DISP = 85
comptime _F_X0 = 0
comptime _F_X1 = 1
comptime _F_XTOL = 2
comptime _F_RTOL = 3

comptime _BRENT = 0
comptime _BOUNDED = 1
comptime _GOLDEN = 2

comptime _MOST = 16777216
comptime _U = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct _ProgramFn(Copyable, Movable, OptScalarFn):
    """A lowered program of one variable. (A struct field cannot expose AnyOrigin: the pointers are held untracked;
    the caller's lists outlive every call.)"""

    var plan: _U
    var scr: _U
    var x: _U

    @always_inline
    def at(self, t: Float32) -> Float32:
        self.x[0] = t
        return um_value(self.plan.unsafe_origin_cast[MutAnyOrigin](), self.scr.unsafe_origin_cast[MutAnyOrigin](),
                        self.x.unsafe_origin_cast[MutAnyOrigin]())


@fieldwise_init
struct _SlopeFn(Copyable, Movable, OptSlopeFn):
    """A lowered program with its derivatives: `d` the slope's program, or none (`own`: the function's own reverse
    sweep); `d2` the second derivative's, or none (`own2`: the slope program's reverse sweep)."""

    var f: _ProgramFn
    var d: _U
    var d2: _U
    var own: Bool
    var own2: Bool
    var has2: Bool

    @always_inline
    def at(self, t: Float32) -> Float32:
        return self.f.at(t)

    def eval(self, t: Float32, dst: PF):
        var scr = self.f.scr.unsafe_origin_cast[MutAnyOrigin]()
        var x = self.f.x.unsafe_origin_cast[MutAnyOrigin]()
        x[0] = t
        if self.own:
            dst[0] = um_value_grad(self.f.plan.unsafe_origin_cast[MutAnyOrigin](), scr, x, dst + 1)
        else:
            dst[0] = um_value(self.f.plan.unsafe_origin_cast[MutAnyOrigin](), scr, x)
            if self.own2:
                dst[1] = um_value_grad(self.d.unsafe_origin_cast[MutAnyOrigin](), scr, x, dst + 2)
            else:
                dst[1] = um_value(self.d.unsafe_origin_cast[MutAnyOrigin](), scr, x)
        if self.has2:
            dst[2] = um_value(self.d2.unsafe_origin_cast[MutAnyOrigin](), scr, x)


def _plan_of(handle: Int, name: String, where: String) raises -> List[Float32]:
    """The plan of the function given as `name`: one variable, one value."""
    if handle == 0:
        raise Error("TypeError: " + where + ": no function: give " + name + ", a mojolearn.optimize.UserObjective over a "
                    + "saved mojolearn.ops program of one variable")
    var plan = opt_objective_plan(handle, where, name + " must be a mojolearn.optimize.UserObjective")
    var d = um_plan_header(plan, UH_D)
    if d != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + String(d)
                    + " values; a function of one variable takes one")
    opt_one_value(plan, where, name)
    return plan^


@always_inline
def _words(l: List[Float32]) -> _U:
    """The words of a list the caller keeps alive (named again after its last use)."""
    return _U(unsafe_from_address=Int(l.unsafe_ptr()))


def _scalar_field(name: String, v: Float32) -> ResultArray:
    var f = f5_field(name, MEMBER_F32, List[Int](), False)
    _U(unsafe_from_address=f5_addr(f))[0] = v
    return f^


def _int_field(name: String, v: Int) -> ResultArray:
    var f = f5_field(name, MEMBER_I32, List[Int](), False)
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))[0] = Int32(v)
    return f^


def _flag_field(name: String, v: Bool) -> ResultArray:
    var f = f5_field(name, MEMBER_U8, List[Int](), True)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(f))[0] = UInt8(1) if v else UInt8(0)
    return f^


def _mint(var fields: List[ResultArray], notices: List[String], category: Int, result: Int) raises:
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=category)
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- minimize_scalar


def _minimize_scalar(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy/optimize/_minimize.py `minimize_scalar`, in its order."""
    var where = opt_where("minimize_scalar")
    var plan = _plan_of(q[_I_FUN], "fun", where)
    var method = q[_I_METHOD]
    if method < 0:
        method = _BRENT if a[1] == 0 else _BOUNDED
    if a[1] != 0 and method != _BOUNDED:
        raise Error("ValueError: Use of `bounds` is incompatible with 'method="
                    + (String("golden") if method == _GOLDEN else String("brent")) + "'.")
    var xtol = Float64(1e-5)
    if method == _BRENT:
        xtol = 1.48e-8
    elif method == _GOLDEN:
        xtol = 1.4901161193847656e-08
    var maxiter = 5000 if method == _GOLDEN else 500
    var options = opt_options(a, q)
    var key = String("xatol") if method == _BOUNDED else String("xtol")
    var notices = List[String]()
    var category = MEMBER_NOTICE_CATEGORY_OPTIMIZE
    if q[_I_XTOL_GIVEN] != 0:
        xtol = f[_F_XTOL]
        if method == _BOUNDED and not options.has("xatol"):
            notices.append("Method 'bounded' does not support relative tolerance in x; defaulting to absolute "
                           + "tolerance.")
            category = MEMBER_NOTICE_CATEGORY_RUNTIME
    if options.given:
        var seen = 0
        var known = List[String]()
        known.append(key)
        known.append("maxiter")
        known.append("disp")
        var k = options.find(key, seen)
        if k >= 0:
            xtol = options.values[k]
        k = options.find("maxiter", seen)
        if k >= 0:
            maxiter = opt_int(options.values[k], "options['maxiter']", where)
        k = options.find("disp", seen)
        if k >= 0 and options.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['disp'] is not available (nothing is printed: "
                        + "read the result's message, success and nit)")
        if seen != len(options.keys):
            notices.append(opt_unknown(options, known))
    if not (xtol >= 0.0):
        raise Error("ValueError: tolerance should be >= 0, got " + String(xtol))
    if maxiter < 0 or maxiter > _MOST:
        raise Error("ValueError: " + where + ": options['maxiter'] must be in [0, 16777216], got " + String(maxiter))
    var scr = List[Float32](length=2 * um_plan_header(plan, UH_SLOTS) + 1 + SR_LEN, fill=Float32(0))
    var slots = 2 * um_plan_header(plan, UH_SLOTS)
    var fun = _ProgramFn(_words(plan), _words(scr), _words(scr) + slots)
    var r = (_words(scr) + slots + 1).unsafe_origin_cast[MutAnyOrigin]()
    if method == _BOUNDED:
        if a[1] == 0:
            raise Error("ValueError: The `bounds` parameter is mandatory for method `bounded`.")
        if f5_count(opt_shape(q, 1)) != 2:
            raise Error("ValueError: bounds must have two elements.")
        var b = _U(unsafe_from_address=a[1])
        if not (opt_abs(b[0]) < _nd_inf()) or not (opt_abs(b[1]) < _nd_inf()):
            raise Error("ValueError: Optimization bounds must be finite scalars.")
        if b[0] > b[1]:
            raise Error("ValueError: The lower bound exceeds the upper bound.")
        opt_scalar_bounded(fun, b[0], b[1], Float32(xtol), maxiter, r)
    else:
        var points = 2
        var p0 = Float32(0)
        var p1 = Float32(1)
        var p2 = Float32(0)
        if a[0] != 0:
            points = f5_count(opt_shape(q, 0))
            if points != 2 and points != 3:
                raise Error("ValueError: Bracketing interval must be length 2 or 3 sequence.")
            var b = _U(unsafe_from_address=a[0])
            p0 = b[0]
            p1 = b[1]
            if points == 3:
                p2 = b[2]
                if p0 > p2:
                    p2 = b[0]
                    p0 = b[2]
                if not (p0 < p1 and p1 < p2):
                    raise Error("ValueError: Bracketing values (xa, xb, xc) do not fulfill this requirement: "
                                + "(xa < xb) and (xb < xc)")
        if method == _GOLDEN:
            opt_scalar_min[_ProgramFn, True](fun, points, p0, p1, p2, Float32(xtol), maxiter, r)
        else:
            opt_scalar_min[_ProgramFn, False](fun, points, p0, p1, p2, Float32(xtol), maxiter, r)
    _ = len(plan)
    var flag = Int(r[SR_FLAG])
    if flag == SF_BRACKET_VALUES:
        raise Error("ValueError: Bracketing values (xa, xb, xc) do not fulfill this requirement: (f(xb) < f(xa)) and "
                    + "(f(xb) < f(xc))")
    if flag == SF_BRACKET_LIMIT:
        raise Error("RuntimeError: No valid bracket was found before the iteration limit was reached. Consider trying "
                    + "different initial points or increasing `maxiter`.")
    var text = String("NaN result encountered.")
    if flag == SF_BRACKET:
        text = String("The algorithm terminated without finding a valid bracket. Consider trying different initial "
                      + "points.")
    elif method == _BOUNDED and flag != SF_NAN:
        text = String("Solution found.") if flag == SF_OK else String("Maximum number of function calls reached.")
    elif flag == SF_MAXITER:
        text = String("\nMaximum number of iterations exceeded")
    elif flag == SF_OK:
        text = ("\nOptimization terminated successfully;\nThe returned value satisfies the termination criteria\n"
                + "(using xtol = " + String(xtol) + " )")
    var texts = List[String]()
    texts.append(text)
    var fields = List[ResultArray]()
    fields.append(_scalar_field("fun", r[SR_F]))
    fields.append(_scalar_field("x", r[SR_X]))
    fields.append(_int_field("nit", Int(r[SR_NIT])))
    fields.append(_int_field("nfev", Int(r[SR_NFEV])))
    fields.append(_flag_field("success", flag == SF_OK))
    fields.append(f5_text_field("message", texts, 0))
    if method == _BOUNDED:
        fields.append(_int_field("status", flag))
    _ = len(scr)
    _mint(fields^, notices, category, result)


# ---------------------------------------------------------------- the roots


def _method_name(method: Int) -> String:
    if method == ROOT_BISECT:
        return "bisect"
    if method == ROOT_BRENTQ:
        return "brentq"
    if method == ROOT_BRENTH:
        return "brenth"
    if method == ROOT_RIDDER:
        return "ridder"
    if method == ROOT_TOMS748:
        return "toms748"
    if method == ROOT_NEWTON:
        return "newton"
    if method == ROOT_SECANT:
        return "secant"
    return "halley"


def _nan_text(x: Float32) -> String:
    return "The function value at x=" + String(x) + " is NaN; solver cannot continue."


def _bracket_checks(xtol: Float64, rtol: Float64, maxiter: Int) raises:
    """`_zeros_py.py`'s refusals of a bracketing method's tolerances."""
    if not (xtol > 0.0):
        raise Error("ValueError: xtol too small (" + String(xtol) + " <= 0)")
    if not (rtol >= 8.881784197001252e-16):
        raise Error("ValueError: rtol too small (" + String(rtol) + " < 8.88178e-16)")
    if maxiter < 0 or maxiter > _MOST:
        raise Error("ValueError: maxiter must be >= 0" + (String("") if maxiter < 0 else String(" (at most 16777216)")))


def _solve_bracket(plan: List[Float32], method: Int, lo: Float32, hi: Float32, xtol: Float64, rtol: Float64,
                   maxiter: Int, mut r: List[Float32]) raises:
    """One bracketing solve into r (RR_*); a pair of ends without a sign change is refused in scipy's words."""
    _bracket_checks(xtol, rtol, maxiter)
    if method == ROOT_TOMS748:
        if maxiter < 1:
            raise Error("ValueError: maxiter must be greater than 0")
        if not (opt_abs(lo) < _nd_inf()):
            raise Error("ValueError: a is not finite " + String(lo))
        if not (opt_abs(hi) < _nd_inf()):
            raise Error("ValueError: b is not finite " + String(hi))
        if lo >= hi:
            raise Error("ValueError: a and b are not an interval [" + String(lo) + ", " + String(hi) + "]")
    var slots = 2 * um_plan_header(plan, UH_SLOTS)
    var scr = List[Float32](length=slots + 1, fill=Float32(0))
    var fun = _ProgramFn(_words(plan), _words(scr), _words(scr) + slots)
    root_bracketed(fun, method, lo, hi, Float32(xtol), Float32(rtol), maxiter,
                   _words(r).unsafe_origin_cast[MutAnyOrigin]())
    _ = len(scr)
    if Int(r[RR_FLAG]) == RF_SIGN:
        raise Error("ValueError: f(a) and f(b) must have different signs")


def _unused_notice(method: Int, bracket: Bool, x0: Bool, x1: Bool, slope: Bool, second: Bool,
                   mut notices: List[String]):
    """A notice naming the given arguments the method does not read (scipy ignores them unsaid; its minimize warns in
    these words)."""
    var open_ = method >= ROOT_NEWTON
    var text = String("")
    if bracket and open_:
        text += ", bracket"
    if x0 and not open_:
        text += ", x0"
    if x1 and method != ROOT_SECANT:
        text += ", x1"
    if slope and method != ROOT_NEWTON and method != ROOT_HALLEY:
        text += ", fprime"
    if second and method != ROOT_HALLEY:
        text += ", fprime2"
    if text.byte_length() > 0:
        notices.append("Method " + _method_name(method) + " does not use " + String(text[byte=2:text.byte_length()])
                       + ".")


def _root_scalar(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy/optimize/_root_scalar.py `root_scalar`, in its order."""
    var where = opt_where("root_scalar")
    var plan = _plan_of(q[_I_FUN], "f", where)
    var has_slope = q[_I_FPRIME] != 0 or q[_I_FPRIME_SELF] != 0
    var has_second = q[_I_FPRIME2] != 0 or q[_I_FPRIME2_SELF] != 0
    var has_x0 = q[_I_X0_GIVEN] != 0
    var method = q[_I_METHOD]
    if method < 0:
        if a[0] != 0:
            method = ROOT_BRENTQ
        elif has_x0:
            if has_slope:
                method = ROOT_HALLEY if has_second else ROOT_NEWTON
            else:
                method = ROOT_SECANT if q[_I_X1_GIVEN] != 0 else ROOT_NEWTON
        else:
            raise Error("ValueError: Unable to select a solver as neither bracket nor starting point provided.")
    var open_ = method >= ROOT_NEWTON
    var xtol = Float64(1.48e-8) if open_ else Float64(2e-12)
    var rtol = Float64(0.0) if open_ else Float64(8.881784197001252e-16)
    var maxiter = 50 if open_ else 100
    if q[_I_XTOL_GIVEN] != 0:
        xtol = f[_F_XTOL]
    if q[_I_RTOL_GIVEN] != 0:
        rtol = f[_F_RTOL]
    if q[_I_MAXITER] >= 0:
        maxiter = q[_I_MAXITER]
    var options = opt_options(a, q)
    if options.given:
        var seen = 0
        var known = List[String]()
        known.append("xtol")
        known.append("rtol")
        known.append("maxiter")
        var k = options.find("xtol", seen)
        if k >= 0:
            xtol = options.values[k]
        k = options.find("rtol", seen)
        if k >= 0:
            rtol = options.values[k]
        k = options.find("maxiter", seen)
        if k >= 0:
            maxiter = opt_int(options.values[k], "options['maxiter']", where)
        if seen != len(options.keys):
            raise Error("TypeError: " + where + ": options takes xtol, rtol and maxiter, got "
                        + options.keys_text())
    var r = List[Float32](length=RR_LEN, fill=Float32(0))
    if not open_:
        if a[0] == 0:
            raise Error("ValueError: Bracket needed for " + _method_name(method))
        if f5_count(opt_shape(q, 0)) < 2:
            raise Error("ValueError: " + where + ": bracket must hold two numbers")
        var b = _U(unsafe_from_address=a[0])
        _solve_bracket(plan, method, b[0], b[1], xtol, rtol, maxiter, r)
    else:
        if not has_x0:
            raise Error("ValueError: x0 must not be None for " + _method_name(method))
        if method == ROOT_HALLEY and not has_slope:
            raise Error("ValueError: fprime must be specified for halley")
        if method == ROOT_HALLEY and not has_second:
            raise Error("ValueError: fprime2 must be specified for halley")
        _open_checks(xtol, rtol, maxiter)
        var start = List[Float32](length=1, fill=Float32(f[_F_X0]))
        _solve_open(plan, q, method, where, Int(start.unsafe_ptr()), 1, Float32(f[_F_X1]),
                    method == ROOT_SECANT and q[_I_X1_GIVEN] != 0, xtol, rtol, maxiter, r)
        _ = len(start)
    _ = len(plan)
    var notices = List[String]()
    _open_notice(r, 0, notices)
    _unused_notice(method, a[0] != 0, has_x0, q[_I_X1_GIVEN] != 0, has_slope, has_second, notices)
    var fields = List[ResultArray]()
    fields.append(_scalar_field("root", r[RR_X]))
    _root_results(r, method, method == ROOT_NEWTON and q[_I_FPRIME] == 0, fields)
    _mint(fields^, notices, MEMBER_NOTICE_CATEGORY_RUNTIME, result)


def _root_results(r: List[Float32], method: Int, own_slope: Bool, mut fields: List[ResultArray]):
    """scipy's RootResults beside the root: iterations, function_calls, converged, flag and method. `own_slope`: the
    value and the slope came from one evaluation of the program, which counts once."""
    var flag = Int(r[RR_FLAG])
    var calls = Int(r[RR_CALLS])
    if own_slope:
        calls = (calls + 1) // 2
    var texts = List[String]()
    texts.append(String("converged") if flag == RF_CONVERGED else (
        _nan_text(r[RR_X]) if flag == RF_VALUE else String("convergence error")))
    var names = List[String]()
    names.append(_method_name(method))
    fields.append(_int_field("iterations", Int(r[RR_IT])))
    fields.append(_int_field("function_calls", calls))
    fields.append(_flag_field("converged", flag == RF_CONVERGED))
    fields.append(f5_text_field("flag", texts, 0))
    fields.append(f5_text_field("method", names, 0))


def _bracket_root(name: String, method: Int, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """`brentq` and `bisect`: the root, or scipy's errors (a NaN value; no convergence with disp)."""
    var where = opt_where(name)
    var plan = _plan_of(q[_I_FUN], "f", where)
    var r = List[Float32](length=RR_LEN, fill=Float32(0))
    var maxiter = q[_I_MAXITER]
    _solve_bracket(plan, method, Float32(f[_F_X0]), Float32(f[_F_X1]), f[_F_XTOL], f[_F_RTOL], maxiter, r)
    _ = len(plan)
    if Int(r[RR_FLAG]) == RF_VALUE:
        raise Error("ValueError: " + _nan_text(r[RR_X]))
    if Int(r[RR_FLAG]) == RF_LIMIT and q[_I_DISP] != 0:
        raise Error("RuntimeError: Failed to converge after " + String(maxiter) + " iterations.")
    var fields = List[ResultArray]()
    fields.append(_scalar_field("root", r[RR_X]))
    if q[_I_FULL_OUTPUT] != 0:
        _root_results(r, method, False, fields)
    f5_mint(fields^, result)


def _open_checks(tol: Float64, rtol: Float64, maxiter: Int) raises:
    """`newton`'s refusals of its tolerances."""
    if not (tol > 0.0):
        raise Error("ValueError: tol too small (" + String(tol) + " <= 0)")
    if not (rtol >= 0.0):
        raise Error("ValueError: rtol must be >= 0, got " + String(rtol))
    if maxiter < 1 or maxiter > _MOST:
        raise Error("ValueError: maxiter must be greater than 0"
                    + (String("") if maxiter < 1 else String(" (at most 16777216)")))


def _open_notice(r: List[Float32], t: Int, mut notices: List[String]):
    """scipy's RuntimeWarning of a stop without convergence (start t's words)."""
    var note = Int(r[t * RR_LEN + RR_NOTE])
    if note == RN_ZERO_SLOPE:
        notices.append("Derivative was zero.")
    elif note == RN_SECANT:
        notices.append("Tolerance of " + String(r[t * RR_LEN + RR_AUX]) + " reached.")


def _solve_open(plan: List[Float32], q: F5IntPtr, method: Int, where: String, x0: Int, count: Int, x1: Float32,
                has_x1: Bool, tol: Float64, rtol: Float64, maxiter: Int, mut r: List[Float32]) raises:
    """newton, halley or secant from each of the `count` starts at x0 into r (RR_LEN words a start), the starts split
    across the host's workers, each task with its own scratch."""
    var d = List[Float32](length=1, fill=Float32(0))
    var d2 = List[Float32](length=1, fill=Float32(0))
    var own = q[_I_FPRIME] == 0
    var slots = um_plan_header(plan, UH_SLOTS)
    if method != ROOT_SECANT and not own:
        d = _plan_of(q[_I_FPRIME], "fprime", where)
        slots = max(slots, um_plan_header(d, UH_SLOTS))
    var own2 = method == ROOT_HALLEY and q[_I_FPRIME2] == 0
    if own2 and own:
        raise Error("ValueError: " + where + ": fprime2=True needs fprime as a program (its derivative is the second "
                    + "one); give fprime, or fprime2, as a mojolearn.optimize.UserObjective")
    var has2 = method == ROOT_HALLEY and not own2
    if has2:
        d2 = _plan_of(q[_I_FPRIME2], "fprime2", where)
        slots = max(slots, um_plan_header(d2, UH_SLOTS))
    var per = 2 * slots + 1
    var tasks = host_predict_task_count_work(count, count * len(plan) * maxiter)
    var chunk = ceildiv(count, tasks)
    var plan_at = Int(plan.unsafe_ptr())
    var d_at = Int(d.unsafe_ptr())
    var d2_at = Int(d2.unsafe_ptr())
    var r_at = Int(r.unsafe_ptr())
    var tol32 = Float32(tol)
    var rtol32 = Float32(rtol)

    def task(u: Int) {imm plan_at, imm d_at, imm d2_at, imm r_at, imm x0, imm count, imm chunk, imm per, imm method,
                      imm own, imm own2, imm has2, imm x1, imm has_x1, imm tol32, imm rtol32, imm maxiter}:
        var scr = List[Float32](length=per + 3, fill=Float32(0))
        var words = _U(unsafe_from_address=Int(scr.unsafe_ptr()))
        var fun = _ProgramFn(_U(unsafe_from_address=plan_at), words, words + per - 1)
        var slope = _SlopeFn(fun.copy(), _U(unsafe_from_address=d_at), _U(unsafe_from_address=d2_at), own, own2, has2)
        var starts = _U(unsafe_from_address=x0)
        for t in range(u * chunk, min(count, (u + 1) * chunk)):  # native data loop (one host task's starts)
            var row = (_U(unsafe_from_address=r_at) + t * RR_LEN).unsafe_origin_cast[MutAnyOrigin]()
            var dv = (words + per).unsafe_origin_cast[MutAnyOrigin]()
            if method == ROOT_SECANT:
                root_secant(fun, starts[t], x1, has_x1, tol32, rtol32, maxiter, row)
            elif method == ROOT_HALLEY:
                root_newton[_SlopeFn, True](slope, starts[t], tol32, rtol32, maxiter, dv, row)
            else:
                root_newton[_SlopeFn, False](slope, starts[t], tol32, rtol32, maxiter, dv, row)
        _ = len(scr)

    host_parallelize(task, tasks)
    _ = len(plan)
    _ = len(d)
    _ = len(d2)
    _ = len(r)


def _newton(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy/optimize/_zeros_py.py `newton`: Newton-Raphson with fprime, Halley with fprime2 too, else the secant
    method; an array x0 solves from each start."""
    var where = opt_where("newton")
    var plan = _plan_of(q[_I_FUN], "func", where)
    var tol = f[_F_XTOL]
    var maxiter = q[_I_MAXITER]
    _open_checks(tol, f[_F_RTOL], maxiter)
    if a[0] == 0:
        raise Error("TypeError: " + where + ": x0 is required")
    var shape = opt_shape(q, 0)
    var count = f5_count(shape)
    if count < 1:
        raise Error("ValueError: " + where + ": x0 is empty")
    var has_slope = q[_I_FPRIME] != 0 or q[_I_FPRIME_SELF] != 0
    var method = ROOT_SECANT
    if has_slope:
        method = ROOT_HALLEY if (q[_I_FPRIME2] != 0 or q[_I_FPRIME2_SELF] != 0) else ROOT_NEWTON
    elif q[_I_FPRIME2] != 0 or q[_I_FPRIME2_SELF] != 0:
        raise Error("ValueError: " + where + ": fprime2 needs fprime (Halley's method uses both)")
    var x1 = Float32(f[_F_X1])
    var has_x1 = q[_I_X1_GIVEN] != 0
    if has_x1 and method != ROOT_SECANT:
        raise Error("ValueError: " + where + ": x1 is the secant method's second start; leave it out with fprime")
    if has_x1 and count > 1:
        raise Error("ValueError: " + where + ": x1 is one second start; give it with one x0")
    if has_x1 and _U(unsafe_from_address=a[0])[0] == x1:
        raise Error("ValueError: x1 and x0 must be different")
    var r = List[Float32](length=count * RR_LEN, fill=Float32(0))
    _solve_open(plan, q, method, where, a[0], count, x1, has_x1, tol, f[_F_RTOL], maxiter, r)
    _ = len(plan)
    var root = f5_field("root", MEMBER_F32, shape, False)
    var dst = _U(unsafe_from_address=f5_addr(root))
    var failed = 0
    var flat = 0
    for t in range(count):  # driver-loop: over the starts (PACK of the solves' rows)
        dst[t] = r[t * RR_LEN + RR_X]
        if Int(r[t * RR_LEN + RR_FLAG]) != RF_CONVERGED:
            failed += 1
            if Int(r[t * RR_LEN + RR_NOTE]) == RN_ZERO_SLOPE:
                flat += 1
    var notices = List[String]()
    if count == 1 and failed == 1:
        _open_notice(r, 0, notices)
        if q[_I_DISP] != 0:
            raise Error("RuntimeError: " + (notices[0] + " " if len(notices) > 0 else String(""))
                        + "Failed to converge after " + String(Int(r[RR_IT])) + " iterations, value is "
                        + String(r[RR_X]) + ".")
    elif flat > 0:
        notices.append((String("all") if flat == count else String("some")) + " derivatives were zero")
    elif failed > 0:
        var text = ((String("all") if failed == count else String("some")) + " failed to converge after "
                    + String(maxiter) + " iterations")
        if failed == count:
            raise Error("RuntimeError: " + text)
        notices.append(text)
    var fields = List[ResultArray]()
    fields.append(root^)
    if q[_I_FULL_OUTPUT] != 0:
        if count == 1:
            _root_results(r, method, method == ROOT_NEWTON and q[_I_FPRIME] == 0, fields)
        else:
            # scipy's array form: which starts converged, and which stopped at a zero derivative
            var oks = f5_field("converged", MEMBER_U8, shape, True)
            var zeros = f5_field("zero_der", MEMBER_U8, shape, True)
            var ok_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(oks))
            var zero_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(zeros))
            for t in range(count):  # driver-loop: over the starts (PACK of the solves' rows)
                if Int(r[t * RR_LEN + RR_FLAG]) == RF_CONVERGED:
                    ok_at[t] = UInt8(1)
                elif Int(r[t * RR_LEN + RR_NOTE]) != 0:
                    zero_at[t] = UInt8(1)
            fields.append(oks^)
            fields.append(zeros^)
    _mint(fields^, notices, MEMBER_NOTICE_CATEGORY_RUNTIME, result)


def scalar_fn_run(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Operations 5 .. 9 of the optimize function entry (module note)."""
    if operation == OPTIMIZE_FN_MINIMIZE_SCALAR:
        _minimize_scalar(a, q, f, result)
    elif operation == OPTIMIZE_FN_ROOT_SCALAR:
        _root_scalar(a, q, f, result)
    elif operation == OPTIMIZE_FN_BRENTQ:
        _bracket_root("brentq", ROOT_BRENTQ, q, f, result)
    elif operation == OPTIMIZE_FN_BISECT:
        _bracket_root("bisect", ROOT_BISECT, q, f, result)
    else:
        _newton(a, q, f, result)
