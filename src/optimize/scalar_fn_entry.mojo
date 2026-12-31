# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize_scalar, root_scalar, brentq, bisect and newton behind the C interface (lane w730; scipy.optimize's functions
of one variable). THE FUNCTION is a UserObjective, minimize's own form of a caller's function (a saved mojolearn.ops
program of one input value and one output value: optimize/fn_shared.mojo `opt_objective_plan`), never a Python
callable; its derivative is the program's (the reverse sweep of usermodel/eval.mojo) or a second program's.

WHERE THEY RUN: one solve is one chain of evaluations of one float32 variable, each choosing the next, so there is
nothing to split: a host function on every column (a GPU library says so where the program holds an array of data,
`_on_host`). newton's many starts are independent units: a device thread each in a GPU library, across the host's
workers in a CPU one (`_solve_open`). The bodies: optimize/scalar_body.mojo, optimize/root_body.mojo and
optimize/open_root_body.mojo, float32.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; every function's own words):
  arrays 0  bracket (minimize_scalar, root_scalar) or x0 (newton); 1 bounds (minimize_scalar)
  ints  72  the function's UserObjective handle; 73 fprime's, 76 fprime2's (0: none); 75 fprime=True, 74 fprime2=True;
        77 x0 given, 78 x1 given, 80 xtol (or tol) given, 81 rtol given; 79 the method (-1: None);
        80 also full_output (brentq, bisect, newton, whose tolerances are always given);
        84 maxiter (-1: the method's own); 85 disp; 82, 83 and addresses 8, 9 the options dict
  floats 0  x0 (root_scalar) or a (brentq, bisect); 1 x1 or b; 2 xtol or tol; 3 rtol
Python-free, no state; one copy of each program's plan per call, the scratch allocated once per solving task."""
from checks.numerics import _nd_inf
from core.fn_f5_shared import F5IntPtr, F5FloatPtr, f5_count, f5_field, f5_text_field, f5_addr
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_abi import MEMBER_F32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE, MEMBER_NOTICE_CATEGORY_RUNTIME
from core.result_store import ResultArray
from optimize.fn_shared import (
    I_ARGS, OptOptions, opt_args, opt_options, opt_int, opt_unknown, opt_where, opt_shape, opt_objective_plan, opt_one_value,
    opt_with_args,
)
from optimize.fn_shared import opt_put_one as _scalar_field, opt_put_int as _int_field, opt_put_flag as _flag_field
from optimize.fn_shared import opt_mint_noted as _mint
from core.device_lent import lent_home  # lane w922: many starts that lie on the device
from core.device_write import on_device
from optimize.fn_shared import opt_ran_on_cpu
from optimize.lent_parts import I_DTYPE, LentParts
from optimize.row_answers import RowAnswers
from optimize.asked_one import AskedOne  # lane w1253: a program that calls the library
from optimize.asked_programs import asked_calls, asked_plan
from optimize.linalg_body import opt_abs
from optimize.open_root_body import (
    NF_LEN, NF_RTOL, NF_TOL, NF_X1, NQ_HAS2, NQ_HAS_X1, NQ_LEN, NQ_MAXITER, NQ_OWN, NQ_OWN2, NQ_PLAN, NQ_SECOND,
    NQ_SLOPE, NQ_SLOTS, NQ_X0, open_scratch,
)
from optimize.open_root_body import OptProgramFn as _ProgramFn
from optimize.one_device import OneFn, one_check, one_holds_data  # lane w996: a program that holds data, on the device
from optimize.root_body import root_newton, root_secant
from optimize.root_body import (
    root_bracketed, RR_X, RR_IT, RR_CALLS, RR_FLAG, RR_NOTE, RR_AUX, RR_LEN, RF_CONVERGED, RF_SIGN, RF_LIMIT, RF_VALUE,
    RN_ZERO_SLOPE, RN_SECANT, ROOT_BISECT, ROOT_BRENTQ, ROOT_BRENTH, ROOT_RIDDER, ROOT_TOMS748, ROOT_NEWTON,
    ROOT_SECANT, ROOT_HALLEY,
)
from optimize.scalar_body import (
    opt_scalar_min, opt_scalar_bounded, SR_X, SR_F, SR_NIT, SR_NFEV, SR_FLAG, SR_LEN, SF_OK, SF_MAXITER, SF_NAN,
    SF_BRACKET, SF_BRACKET_LIMIT, SF_BRACKET_VALUES,
)
from optimize.search_cells import SU_OPEN_HALLEY, SU_OPEN_NEWTON, SU_OPEN_SECANT
from optimize.search_request import block_put
from optimize.search_run import SearchRun
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_NCONST, UH_NINST, UH_SLOTS

comptime OPTIMIZE_FN_MINIMIZE_SCALAR = 5
comptime OPTIMIZE_FN_ROOT_SCALAR = 6
comptime OPTIMIZE_FN_BRENTQ = 7
comptime OPTIMIZE_FN_BISECT = 8
comptime OPTIMIZE_FN_NEWTON = 9
comptime SCALAR_FN_FIRST = 5
comptime SCALAR_FN_LAST = 9
#: lane w804: root_scalar's three other bracketing methods under SciPy's own names, brentq's request
comptime OPTIMIZE_FN_BRENTH = 16
comptime OPTIMIZE_FN_RIDDER = 17
comptime OPTIMIZE_FN_TOMS748 = 18

comptime _I_FUN = 72
comptime _I_FPRIME = 73
comptime _I_FPRIME2_SELF = 74
comptime _I_FPRIME_SELF = 75
comptime _I_FPRIME2 = 76
comptime _I_X0_GIVEN = 77
comptime _I_X1_GIVEN = 78
comptime _I_METHOD = 79
comptime _I_K = 79  # toms748's k (its own function, whose method is its name)
comptime _I_FULL_OUTPUT = 80
comptime _I_XTOL_GIVEN = 80
comptime _I_RTOL_GIVEN = 81
comptime _I_MAXITER = 84
comptime _I_DISP = 85
comptime _F_X0 = 0
comptime _F_X1 = 1
comptime _F_XTOL = 2
comptime _F_RTOL = 3

#: where these solves ran, for a session's record on a GPU library (fn_shared.mojo `opt_ran_on_cpu`)
comptime _ONE_NUMBER = "a function of one number is evaluated one point at a time, each point chosen from the last"

comptime _BRENT = 0
comptime _BOUNDED = 1
comptime _GOLDEN = 2

comptime _MOST = 16777216
comptime _TOMS_K_MOST = 100  # scipy's TOMS748Solver._K_MAX
comptime _U= MutPointer[Float32, MutUntrackedOrigin]


def _data_there(plan: List[Float32]) -> Bool:
    """Whether this library evaluates the program on a device (lane w996; optimize/one_device.mojo): a GPU library,
    of a program that holds an array of data. A chain of evaluations of one number, each choosing the next, stays
    CPU work by nature; what is data-sized, each evaluation, is the device's."""
    comptime if HOST_RAN_REPORTS:
        return one_holds_data(plan)
    return False


def _on_host(plan: List[Float32], name: String) -> String:
    """What a GPU library says of ONE start of newton that was lent on a device and solved over a program that holds an
    ARRAY of data (more constant words than its instructions have scalar operands): each evaluation ran on the CPU.
    Every other solve over one number evaluates such a program on the device (`_data_there`) and says nothing."""
    comptime if HOST_RAN_REPORTS:
        if um_plan_header(plan, UH_NCONST) > 2 * um_plan_header(plan, UH_NINST):
            return host_ran_text("optimize." + name, "every evaluation of the program over its "
                                 + String(um_plan_header(plan, UH_NCONST)) + " words of data",
                                 "a function of one number is evaluated one point at a time")
    return String("")


def _plan_of(handle: Int, name: String, where: String, args: List[Float32]) raises -> List[Float32]:
    """The plan of the function given as `name`, `args` bound: one variable, one value."""
    if handle == 0:
        raise Error("TypeError: " + where + ": no function: give " + name + ", a mojolearn.optimize.UserObjective over a "
                    + "saved mojolearn.ops program of one variable")
    if asked_calls(handle):
        return asked_plan(1, 1)  # lane w1253: it calls the library: replayed (optimize/asked_programs.mojo), its sizes checked there
    var plan = opt_with_args(opt_objective_plan(handle, where, name + " must be a mojolearn.optimize.UserObjective"), args,
                             where)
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


# ---------------------------------------------------------------- minimize_scalar


def _minimize_scalar(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy/optimize/_minimize.py `minimize_scalar`, in its order."""
    var where = opt_where("minimize_scalar")
    var args = opt_args(a, q, f, I_ARGS)
    var plan = _plan_of(q[unsafe_offset=_I_FUN], "fun", where, args)
    var asks = asked_calls(q[unsafe_offset=_I_FUN])  # lane w1253: once a call; the evaluator is chosen here
    var method = q[unsafe_offset=_I_METHOD]
    if method < 0:
        method = _BRENT if a[unsafe_offset=1] == 0 else _BOUNDED
    if a[unsafe_offset=1] != 0 and method != _BOUNDED:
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
    if q[unsafe_offset=_I_XTOL_GIVEN] != 0:
        xtol = f[unsafe_offset=_F_XTOL]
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
    var fun = _ProgramFn(_words(plan), _words(scr), _words(scr).unsafe_offset(slots))
    var r = (_words(scr).unsafe_offset(slots).unsafe_offset(1)).unsafe_origin_cast[MutAnyOrigin]()
    # lane w996: a program that holds data is evaluated on the library's column (optimize/one_device.mojo), the same
    # body over it; one test a call
    var there = _data_there(plan)
    var failed = List[Float32](length=1, fill=Float32(0))
    if method == _BOUNDED:
        if a[unsafe_offset=1] == 0:
            raise Error("ValueError: The `bounds` parameter is mandatory for method `bounded`.")
        if f5_count(opt_shape(q, 1)) != 2:
            raise Error("ValueError: bounds must have two elements.")
        var b = _U(unsafe_from_address=a[unsafe_offset=1])
        if not (opt_abs(b[unsafe_offset=0]) < _nd_inf()) or not (opt_abs(b[unsafe_offset=1]) < _nd_inf()):
            raise Error("ValueError: Optimization bounds must be finite scalars.")
        if b[unsafe_offset=0] > b[unsafe_offset=1]:
            raise Error("ValueError: The lower bound exceeds the upper bound.")
        if asks:
            var asked = AskedOne(q[unsafe_offset=_I_FUN], "fun", args, where)
            opt_scalar_bounded(asked, b[unsafe_offset=0], b[unsafe_offset=1], Float32(xtol), maxiter, r)
            asked.finish()
        elif there:
            var dev = OneFn[HOST_RAN_REPORTS](plan, plan, plan, False, False, False, False, _words(failed))
            opt_scalar_bounded(dev,b[unsafe_offset=0], b[unsafe_offset=1], Float32(xtol), maxiter, r)
        else:
            opt_scalar_bounded(fun, b[unsafe_offset=0], b[unsafe_offset=1], Float32(xtol), maxiter, r)
    else:
        var points = 2
        var p0 = Float32(0)
        var p1 = Float32(1)
        var p2 = Float32(0)
        if a[unsafe_offset=0] != 0:
            points = f5_count(opt_shape(q, 0))
            if points != 2 and points != 3:
                raise Error("ValueError: Bracketing interval must be length 2 or 3 sequence.")
            var b = _U(unsafe_from_address=a[unsafe_offset=0])
            p0 = b[unsafe_offset=0]
            p1 = b[unsafe_offset=1]
            if points == 3:
                p2 = b[unsafe_offset=2]
                if p0 > p2:
                    p2 = b[unsafe_offset=0]
                    p0 = b[unsafe_offset=2]
                if not (p0 < p1 and p1 < p2):
                    raise Error("ValueError: Bracketing values (xa, xb, xc) do not fulfill this requirement: "
                                + "(xa < xb) and (xb < xc)")
        if asks:
            var asked = AskedOne(q[unsafe_offset=_I_FUN], "fun", args, where)
            if method == _GOLDEN:
                opt_scalar_min[AskedOne, True](asked, points, p0, p1, p2, Float32(xtol), maxiter, r)
            else:
                opt_scalar_min[AskedOne, False](asked, points, p0, p1, p2, Float32(xtol), maxiter, r)
            asked.finish()
        elif there:
            var dev = OneFn[HOST_RAN_REPORTS](plan, plan, plan, False, False, False, False, _words(failed))
            if method == _GOLDEN:
                opt_scalar_min[OneFn[HOST_RAN_REPORTS], True](dev, points, p0, p1, p2, Float32(xtol), maxiter, r)
            else:
                opt_scalar_min[OneFn[HOST_RAN_REPORTS], False](dev, points, p0, p1, p2, Float32(xtol), maxiter, r)
        elif method == _GOLDEN:
            opt_scalar_min[_ProgramFn, True](fun, points, p0, p1, p2, Float32(xtol), maxiter, r)
        else:
            opt_scalar_min[_ProgramFn, False](fun, points, p0, p1, p2, Float32(xtol), maxiter, r)
    one_check(failed, where)
    _ = len(plan)
    var flag = Int(r[unsafe_offset=SR_FLAG])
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
    fields.append(_scalar_field("fun", r[unsafe_offset=SR_F]))
    fields.append(_scalar_field("x", r[unsafe_offset=SR_X]))
    fields.append(_int_field("nit", Int(r[unsafe_offset=SR_NIT])))
    fields.append(_int_field("nfev", Int(r[unsafe_offset=SR_NFEV])))
    fields.append(_flag_field("success", flag == SF_OK))
    fields.append(f5_text_field("message", texts, 0))
    if method == _BOUNDED:
        fields.append(_int_field("status", flag))
    _ = len(scr)
    opt_ran_on_cpu(fields, _ONE_NUMBER)
    _mint(fields^, notices, category, result, String(""))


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


def _solve_bracket(plan: List[Float32], handle: Int, args: List[Float32], where: String, method: Int, lo: Float32,
                   hi: Float32, xtol: Float64, rtol: Float64, maxiter: Int, mut r: List[Float32], k: Int = 1) raises:
    """One bracketing solve into r (RR_*); a pair of ends without a sign change is refused in scipy's words. `k`:
    toms748's. `handle`, `args`: f's, read again only where its program calls the library (lane w1253)."""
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
        if k < 1:
            raise Error("ValueError: k too small (" + String(k) + " < 1)")
    var slots = 2 * um_plan_header(plan, UH_SLOTS)
    var scr = List[Float32](length=slots + 1, fill=Float32(0))
    var fun = _ProgramFn(_words(plan), _words(scr), _words(scr).unsafe_offset(slots))
    if asked_calls(handle):  # lane w1253: a program that calls the library, replayed (optimize/asked_programs.mojo)
        var asked = AskedOne(handle, "f", args, where)
        root_bracketed(asked, method, lo, hi, Float32(xtol), Float32(rtol), maxiter, k,
                       _words(r).unsafe_origin_cast[MutAnyOrigin]())
        asked.finish()
    elif _data_there(plan):  # lane w996: a program that holds data, on the library's column (optimize/one_device.mojo)
        var failed = List[Float32](length=1, fill=Float32(0))
        var dev = OneFn[HOST_RAN_REPORTS](plan, plan, plan, False, False, False, False, _words(failed))
        root_bracketed(dev, method, lo, hi, Float32(xtol), Float32(rtol), maxiter, k,
                       _words(r).unsafe_origin_cast[MutAnyOrigin]())
        one_check(failed, String("mojolearn.optimize: a bracketing root search"))
    else:
        root_bracketed(fun, method, lo, hi, Float32(xtol), Float32(rtol), maxiter, k,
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
    var args = opt_args(a, q, f, I_ARGS)
    var plan = _plan_of(q[unsafe_offset=_I_FUN], "f", where, args)
    var has_slope = q[unsafe_offset=_I_FPRIME] != 0 or q[unsafe_offset=_I_FPRIME_SELF] != 0
    var has_second = q[unsafe_offset=_I_FPRIME2] != 0 or q[unsafe_offset=_I_FPRIME2_SELF] != 0
    var has_x0 = q[unsafe_offset=_I_X0_GIVEN] != 0
    var method = q[unsafe_offset=_I_METHOD]
    if method < 0:
        if a[unsafe_offset=0] != 0:
            method = ROOT_BRENTQ
        elif has_x0:
            if has_slope:
                method = ROOT_HALLEY if has_second else ROOT_NEWTON
            else:
                method = ROOT_SECANT if q[unsafe_offset=_I_X1_GIVEN] != 0 else ROOT_NEWTON
        else:
            raise Error("ValueError: Unable to select a solver as neither bracket nor starting point provided.")
    var open_ = method >= ROOT_NEWTON
    var xtol = Float64(1.48e-8) if open_ else Float64(2e-12)
    var rtol = Float64(0.0) if open_ else Float64(8.881784197001252e-16)
    var maxiter = 50 if open_ else 100
    if q[unsafe_offset=_I_XTOL_GIVEN] != 0:
        xtol = f[unsafe_offset=_F_XTOL]
    if q[unsafe_offset=_I_RTOL_GIVEN] != 0:
        rtol = f[unsafe_offset=_F_RTOL]
    if q[unsafe_offset=_I_MAXITER] >= 0:
        maxiter = q[unsafe_offset=_I_MAXITER]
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
        if a[unsafe_offset=0] == 0:
            raise Error("ValueError: Bracket needed for " + _method_name(method))
        if f5_count(opt_shape(q, 0)) < 2:
            raise Error("ValueError: " + where + ": bracket must hold two numbers")
        var b = _U(unsafe_from_address=a[unsafe_offset=0])
        _solve_bracket(plan, q[unsafe_offset=_I_FUN], args, where, method, b[unsafe_offset=0], b[unsafe_offset=1], xtol, rtol, maxiter, r)
    else:
        if not has_x0:
            raise Error("ValueError: x0 must not be None for " + _method_name(method))
        if method == ROOT_HALLEY and not has_slope:
            raise Error("ValueError: fprime must be specified for halley")
        if method == ROOT_HALLEY and not has_second:
            raise Error("ValueError: fprime2 must be specified for halley")
        _open_checks(xtol, rtol, maxiter)
        var start = List[Float32](length=1, fill=Float32(f[unsafe_offset=_F_X0]))
        var none = RowAnswers(False)
        _solve_open(plan, q, method, where, Int(start.unsafe_ptr()), 1, Float32(f[unsafe_offset=_F_X1]),
                    method == ROOT_SECANT and q[unsafe_offset=_I_X1_GIVEN] != 0, xtol, rtol, maxiter, r, args, none)
        _ = len(start)
    _ = len(plan)
    var notices = List[String]()
    _open_notice(r, 0, notices)
    _unused_notice(method, a[unsafe_offset=0] != 0, has_x0, q[unsafe_offset=_I_X1_GIVEN] != 0, has_slope, has_second, notices)
    var fields = List[ResultArray]()
    fields.append(_scalar_field("root", r[RR_X]))
    _root_results(r, method, method == ROOT_NEWTON and q[unsafe_offset=_I_FPRIME] == 0, fields)
    opt_ran_on_cpu(fields, _ONE_NUMBER)
    _mint(fields^, notices, MEMBER_NOTICE_CATEGORY_RUNTIME, result, String(""))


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


def _bracket_root(name: String, method: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """`brentq` and `bisect`: the root, or scipy's errors (a NaN value; no convergence with disp)."""
    var where = opt_where(name)
    var args = opt_args(a, q, f, I_ARGS)
    var plan = _plan_of(q[unsafe_offset=_I_FUN], "f", where, args)
    var r =List[Float32](length=RR_LEN, fill=Float32(0))
    var maxiter = q[unsafe_offset=_I_MAXITER]
    var notices = List[String]()
    var k = q[unsafe_offset=_I_K] if method == ROOT_TOMS748 else 1
    if k > _TOMS_K_MOST:  # scipy's warning, and its cap
        k = _TOMS_K_MOST
        notices.append("toms748: Overriding k: ->" + String(k))
    _solve_bracket(plan, q[unsafe_offset=_I_FUN], args, where, method, Float32(f[unsafe_offset=_F_X0]), Float32(f[unsafe_offset=_F_X1]), f[unsafe_offset=_F_XTOL], f[unsafe_offset=_F_RTOL], maxiter, r, k)
    _ = len(plan)
    if Int(r[RR_FLAG]) == RF_VALUE:
        raise Error("ValueError: " + _nan_text(r[RR_X]))
    if Int(r[RR_FLAG]) == RF_LIMIT and q[unsafe_offset=_I_DISP] != 0:
        raise Error("RuntimeError: Failed to converge after " + String(maxiter) + " iterations.")
    var fields = List[ResultArray]()
    fields.append(_scalar_field("root", r[RR_X]))
    if q[unsafe_offset=_I_FULL_OUTPUT] != 0:
        _root_results(r, method, False, fields)
    opt_ran_on_cpu(fields, _ONE_NUMBER)
    _mint(fields^, notices, MEMBER_NOTICE_CATEGORY_RUNTIME, result, String(""))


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
                has_x1: Bool, tol: Float64, rtol: Float64, maxiter: Int, mut r: List[Float32],
                args: List[Float32], mut kept: RowAnswers) raises:
    """newton, halley or secant from each of the `count` starts at x0 into r (RR_LEN words a start): one start is a
    chain of steps on one number and runs on the host; many starts are the independent units of one launch, a device
    thread each in a GPU library, split over the cores in a CPU one (optimize/open_root_body.mojo). `kept.there`: the
    starts lie on the device (lane w922), are read there, and their rows are held for the field that stays."""
    var d = List[Float32](length=1, fill=Float32(0))
    var d2 = List[Float32](length=1, fill=Float32(0))
    var own = q[unsafe_offset=_I_FPRIME] == 0
    var slots = um_plan_header(plan, UH_SLOTS)
    if method != ROOT_SECANT and not own:
        d = _plan_of(q[unsafe_offset=_I_FPRIME], "fprime", where, args)
        slots = max(slots, um_plan_header(d, UH_SLOTS))
    var own2 = method == ROOT_HALLEY and q[unsafe_offset=_I_FPRIME2] == 0
    if own2 and own:
        raise Error("ValueError: " + where + ": fprime2=True needs fprime as a program (its derivative is the second "
                    + "one); give fprime, or fprime2, as a mojolearn.optimize.UserObjective")
    var has2 = method == ROOT_HALLEY and not own2
    if has2:
        d2 = _plan_of(q[unsafe_offset=_I_FPRIME2], "fprime2", where, args)
        slots = max(slots, um_plan_header(d2, UH_SLOTS))
    # lane w1253: once a call. Where one of the call's programs calls the library, each of them is replayed
    if (asked_calls(q[unsafe_offset=_I_FUN]) or (method != ROOT_SECANT and not own and asked_calls(q[unsafe_offset=_I_FPRIME]))
            or (has2 and asked_calls(q[unsafe_offset=_I_FPRIME2]))):
        r = _open_asked(q, method, where, x0, count, x1, has_x1, Float32(tol), Float32(rtol), maxiter, args, own, own2, has2,
                        kept)
        return
    var a =List[Float32](length=NF_LEN, fill=Float32(0))
    a[NF_TOL] = Float32(tol)
    a[NF_RTOL] = Float32(rtol)
    a[NF_X1] = x1
    var words = List[Int32](length=NQ_LEN, fill=Int32(0))
    words[NQ_X0] = Int32(len(a))
    var parts = LentParts()
    if kept.there:
        _ = parts.hold(a, x0, count)
    else:
        a.extend(Span(unsafe_ptr=_U(unsafe_from_address=x0), length=count))
    words[NQ_PLAN] = Int32(block_put(a, plan))
    words[NQ_SLOPE] = Int32(block_put(a, d))
    words[NQ_SECOND] = Int32(block_put(a, d2))
    words[NQ_SLOTS] = Int32(slots)
    words[NQ_OWN] = Int32(1 if own else 0)
    words[NQ_OWN2] = Int32(1 if own2 else 0)
    words[NQ_HAS2] = Int32(1 if has2 else 0)
    words[NQ_HAS_X1] = Int32(1 if has_x1 else 0)
    words[NQ_MAXITER] = Int32(maxiter)
    var work = len(plan) * maxiter
    if count == 1 and not kept.there and _data_there(plan):
        # lane w996: one start over a program that holds data: the chain of steps here, each evaluation on the
        # library's column (optimize/one_device.mojo); was every evaluation in one host thread, with a notice
        r = _open_one(plan, d, d2, method, own, own2, has2, _U(unsafe_from_address=x0)[unsafe_offset=0], x1, has_x1,
                      Float32(tol), Float32(rtol), maxiter, where)
    elif count == 1:
        r = _open_run[False](a^, words^, method, 1, slots, work, parts, kept)
    else:
        r = _open_run[HOST_RAN_REPORTS](a^, words^, method, count, slots, work, parts, kept)


def _open_one(plan: List[Float32], d: List[Float32], d2: List[Float32], method: Int, own: Bool, own2: Bool,
              has2: Bool, start: Float32, x1: Float32, has_x1: Bool, tol: Float32, rtol: Float32, maxiter: Int,
              where: String) raises -> List[Float32]:
    """One start of newton, halley or secant over a program that holds data (lane w996): the bodies
    optimize/open_root_body.mojo's unit calls (`root_secant`, `root_newton`), with the same arguments, over the
    program on the library's column (optimize/one_device.mojo `OneFn`). The start's RR_LEN result words."""
    var r = List[Float32](length=RR_LEN, fill=Float32(0))
    var point = List[Float32](length=3, fill=Float32(0))
    var failed = List[Float32](length=1, fill=Float32(0))
    var dev = OneFn[HOST_RAN_REPORTS](plan, d, d2, own, method != ROOT_SECANT, own2, has2, _words(failed))
    var into = _words(r).unsafe_origin_cast[MutAnyOrigin]()
    if method == ROOT_SECANT:
        root_secant(dev, start, x1, has_x1, tol, rtol, maxiter, into)
    elif method == ROOT_HALLEY:
        root_newton[OneFn[HOST_RAN_REPORTS], True](dev, start, tol, rtol, maxiter,
                                                   _words(point).unsafe_origin_cast[MutAnyOrigin](), into)
    else:
        root_newton[OneFn[HOST_RAN_REPORTS], False](dev, start, tol, rtol, maxiter,
                                                    _words(point).unsafe_origin_cast[MutAnyOrigin](), into)
    one_check(failed, where)
    _ = len(point)
    return r^


def _open_asked(q: F5IntPtr, method: Int, where: String, x0: Int, count: Int, x1: Float32, has_x1: Bool, tol: Float32,
                rtol: Float32, maxiter: Int, args: List[Float32], own: Bool, own2: Bool, has2: Bool,
                mut kept: RowAnswers) raises -> List[Float32]:
    """newton, halley or secant where a program calls the library (lane w1253): the bodies `_open_one` runs, over the
    replayed programs (optimize/asked_programs.mojo `AskedOne`), RR_LEN result words a start. The starts one after another:
    an evaluation is a call of the library, and the library runs one call at a time. `kept.there`: the starts lie on the
    device; the chains are chosen on the host, so they come home once (counted), and the rows go back to where the answer
    stays."""
    var starts = List[Float32]()
    if kept.there:
        starts = lent_home(x0, count)
    else:
        starts.extend(Span(unsafe_ptr=_U(unsafe_from_address=x0), length=count))
    var r = List[Float32](length=count * RR_LEN, fill=Float32(0))
    var point = List[Float32](length=3, fill=Float32(0))
    var slope = q[unsafe_offset=_I_FPRIME] if method != ROOT_SECANT and not own else 0
    var asked = AskedOne(q[unsafe_offset=_I_FUN], "f", args, where, own and method != ROOT_SECANT, slope, own2,
                         q[unsafe_offset=_I_FPRIME2] if has2 else 0)
    for t in range(count):  # driver-loop: over the starts (each a chain of calls of the library)
        var into = _words(r).unsafe_offset(t * RR_LEN).unsafe_origin_cast[MutAnyOrigin]()
        if method == ROOT_SECANT:
            root_secant(asked, starts[t], x1, has_x1, tol, rtol, maxiter, into)
        elif method == ROOT_HALLEY:
            root_newton[AskedOne, True](asked, starts[t], tol, rtol, maxiter,
                                        _words(point).unsafe_origin_cast[MutAnyOrigin](), into)
        else:
            root_newton[AskedOne, False](asked, starts[t], tol, rtol, maxiter,
                                         _words(point).unsafe_origin_cast[MutAnyOrigin](), into)
    asked.finish()
    _ = len(point)
    if kept.there:
        var one = List[Float32](length=1, fill=Float32(0))
        var none = List[Int32](length=1, fill=Int32(0))
        var s = SearchRun[HOST_RAN_REPORTS](one^, none^, count * RR_LEN, 1, 1, 1)
        s.write(0, r)
        kept.hold(s)
    return r^


def _open_run[DEVICE: Bool](var a: List[Float32], var q: List[Int32], method: Int, count: Int, slots: Int,
                            work: Int, parts: LentParts, mut kept: RowAnswers) raises -> List[Float32]:
    var s = SearchRun[DEVICE](a^, q^, count * RR_LEN, open_scratch(slots), count, work)
    s.lend(parts)
    if method == ROOT_SECANT:
        s.run[SU_OPEN_SECANT](count)
    elif method == ROOT_HALLEY:
        s.run[SU_OPEN_HALLEY](count)
    else:
        s.run[SU_OPEN_NEWTON](count)
    if kept.there:
        kept.hold(s)
    return s.words(0, count * RR_LEN)


def _newton(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """scipy/optimize/_zeros_py.py `newton`: Newton-Raphson with fprime, Halley with fprime2 too, else the secant
    method; an array x0 solves from each start."""
    var where = opt_where("newton")
    var args = opt_args(a, q, f, I_ARGS)
    var plan = _plan_of(q[unsafe_offset=_I_FUN], "func", where, args)
    var tol = f[unsafe_offset=_F_XTOL]
    var maxiter = q[unsafe_offset=_I_MAXITER]
    _open_checks(tol, f[unsafe_offset=_F_RTOL], maxiter)
    if a[unsafe_offset=0] == 0:
        raise Error("TypeError: " + where + ": x0 is required")
    var shape = opt_shape(q, 0)
    var count = f5_count(shape)
    if count < 1:
        raise Error("ValueError: " + where + ": x0 is empty")
    var has_slope = q[unsafe_offset=_I_FPRIME] != 0 or q[unsafe_offset=_I_FPRIME_SELF] != 0
    var method = ROOT_SECANT
    if has_slope:
        method = ROOT_HALLEY if (q[unsafe_offset=_I_FPRIME2] != 0 or q[unsafe_offset=_I_FPRIME2_SELF] != 0) else ROOT_NEWTON
    # (as scipy: fprime2 without fprime, and x1 with it, are arguments of the methods that do not run, and are not read)
    var x1 = Float32(f[unsafe_offset=_F_X1])
    var has_x1 = q[unsafe_offset=_I_X1_GIVEN] != 0 and method == ROOT_SECANT
    if has_x1 and count > 1:
        raise Error("ValueError: " + where + ": x1 is one second start; give it with one x0")
    # lane w922: many starts on the device are read there and answered there; one start is a chain the CPU runs (module
    # note), so its one number comes home
    var lent = on_device(q[unsafe_offset=I_DTYPE])
    var kept = RowAnswers(lent and count > 1)
    var one = List[Float32]()
    var x0 = a[unsafe_offset=0]
    if lent and count == 1:
        one = lent_home(a[unsafe_offset=0], 1)
        x0 = Int(one.unsafe_ptr())
    if has_x1 and _U(unsafe_from_address=x0)[unsafe_offset=0] == x1:
        raise Error("ValueError: x1 and x0 must be different")
    var r = List[Float32](length=count * RR_LEN, fill=Float32(0))
    _solve_open(plan, q, method, where, x0, count, x1, has_x1, tol, f[unsafe_offset=_F_RTOL], maxiter, r, args, kept)
    _ = len(plan)
    _ = len(one)
    var root = f5_field("root", MEMBER_F32, shape, False)
    var dst = _U(unsafe_from_address=f5_addr(root))
    var failed = 0
    var flat = 0
    for t in range(count):  # driver-loop: over the starts (PACK of the solves' rows)
        dst[unsafe_offset=t] = r[t * RR_LEN + RR_X]
        if Int(r[t * RR_LEN + RR_FLAG]) != RF_CONVERGED:
            failed += 1
            if Int(r[t * RR_LEN + RR_NOTE]) == RN_ZERO_SLOPE:
                flat += 1
    var notices = List[String]()
    if count == 1 and failed == 1:
        _open_notice(r, 0, notices)
        if q[unsafe_offset=_I_DISP] != 0:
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
    if kept.there:
        kept.row(fields, "root", RR_X, 1, RR_LEN, count, shape)
    else:
        fields.append(root^)
    if q[unsafe_offset=_I_FULL_OUTPUT] != 0:
        if count == 1:
            _root_results(r, method, method == ROOT_NEWTON and q[unsafe_offset=_I_FPRIME] == 0, fields)
        else:
            # scipy's array form: which starts converged, and which stopped at a zero derivative
            var oks = f5_field("converged", MEMBER_U8, shape, True)
            var zeros = f5_field("zero_der", MEMBER_U8, shape, True)
            var ok_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(oks))
            var zero_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(zeros))
            for t in range(count):  # driver-loop: over the starts (PACK of the solves' rows)
                if Int(r[t * RR_LEN + RR_FLAG]) == RF_CONVERGED:
                    ok_at[unsafe_offset=t] = UInt8(1)
                elif Int(r[t * RR_LEN + RR_NOTE]) != 0:
                    zero_at[unsafe_offset=t] = UInt8(1)
            fields.append(oks^)
            fields.append(zeros^)
    kept.give(fields)
    if count == 1:
        opt_ran_on_cpu(fields, _ONE_NUMBER)
    _mint(fields^, notices, MEMBER_NOTICE_CATEGORY_RUNTIME, result,
          _on_host(plan, "newton") if (count == 1 and kept.there) else String(""))  # (lane w996: else on the device)


def scalar_fn_run(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Operations 5 .. 9 and 16 .. 18 of the optimize function entry (module note)."""
    if operation == OPTIMIZE_FN_MINIMIZE_SCALAR:
        _minimize_scalar(a, q, f, result)
    elif operation == OPTIMIZE_FN_ROOT_SCALAR:
        _root_scalar(a, q, f, result)
    elif operation == OPTIMIZE_FN_BRENTQ:
        _bracket_root("brentq", ROOT_BRENTQ, a, q, f, result)
    elif operation == OPTIMIZE_FN_BISECT:
        _bracket_root("bisect", ROOT_BISECT, a, q, f, result)
    elif operation == OPTIMIZE_FN_BRENTH:
        _bracket_root("brenth", ROOT_BRENTH, a, q, f, result)
    elif operation == OPTIMIZE_FN_RIDDER:
        _bracket_root("ridder", ROOT_RIDDER, a, q, f, result)
    elif operation == OPTIMIZE_FN_TOMS748:
        _bracket_root("toms748", ROOT_TOMS748, a, q, f, result)
    else:
        _newton(a, q, f, result)
