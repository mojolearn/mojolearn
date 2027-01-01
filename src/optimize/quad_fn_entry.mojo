# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's quadrature behind the C interface (lane w751): the entry table "mojolearn.integrate.functions.v1"
(core/schema/functions/integrate_quad.json), one entry on the column its library is of: `integrate_fn_entry_v1[False]`
the CPU library's, `[True]` a GPU library's, whose launches run on that GPU. A call whose launches ran elsewhere than
asked is refused (`_served`), never answered.

THE INTEGRAND is a UserObjective (optimize/fn_shared.mojo `opt_objective_plan`), never a Python callable: a program
whose inputs are the variables of integration in scipy's order, then args' numbers. The limits of dblquad and tplquad,
and the ranges of nquad, are numbers or such programs.

THE REQUEST (every function's own words):
  arrays 0 .. 7   ranks at ints 0 .. 7, extents at ints 8 + 8 k; 8, 9 an options dict (optimize/fn_shared.mojo)
                  0 args (quad, dblquad, tplquad, nquad, quad_vec, cubature, fixed_quad, tanhsinh, nsum);
                  1 points (quad, quad_vec, cubature) or nquad's ranges; 2 a, 3 b (cubature, tanhsinh, nsum, qmc_quad);
                  4 step (nsum); 5 quad's wvar; 6 newton_cotes' positions or nquad's wvar; 7 nquad's weight, a text of
                  int 74 bytes and int 75 items (0: one word), with limlst in int 76
  ints 72         the integrand's handle; 73 full_output (qmc_quad, tanhsinh, nsum: log); 74 limit (max_subdivisions, n, n_points); 75 the enum word
                  (quad's weight, quad_vec's norm, cubature's rule); 76 quad_vec's quadrature; 77 whether 74 (or
                  newton_cotes' order) is given; 78, 79, 80, 81 the handles of gfun, hfun, qfun, rfun, or 78 nquad's
                  ranges, or qmc_quad's qrng; 82, 83 the options' count and keys; 84 equal (newton_cotes), mu
                  (roots_legendre), minlevel (tanhsinh), n_estimates (qmc_quad); 84, 85, 86 quad's maxp1, limlst and
                  complex_func; 85, 86 atol and rtol given (tanhsinh), or the
                  numbers and the columns of nquad's ranges and of newton_cotes' positions (a param's array, at its
                  address)
                  76 and 78 to 81 (lane w1318): what of tanhsinh, nsum, fixed_quad and qmc_quad stays on the device (_I_ANSWERS,
                  _I_THERE)
                  (solve_bvp's own words: `_solve_bvp`; interpolate.ppoly's: `_ppoly`;
                  interpolate.approximate_taylor_polynomial's: `_taylor`)
  floats 0        a; 1 b; 2 the absolute tolerance; 3 the relative one; 4 .. 7 gfun, hfun, qfun, rfun as numbers
Python-free, no state. Once per call: one copy of each program's plan."""
from max.gpu.host import DeviceBuffer
from core.d64_math import dcospi
from core.d64_words import D64_INF, D64_NAN, dadd, dcanon, ddiv, deq, dexp, dlog, dmul, dsqrt64, dsub, dv, dw
from core.device_lent import LentAnswers, device_answer_end, device_view
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_mint, f5_rank_shape, f5_shape_text,
    f5_lent_text, f5_text_field,
)
from core.lent_operand import LENT_RECAST, words_up
from core.member_dtypes import MEMBER_F32
from core.member_dtypes import MEMBER_C128, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_INTEGRATION, MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import member_state_find
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray, result_shaped
from core.session_context import sequence_ctx
from optimize.bvp import BVP_CONVERGED, BVP_ENDS, BVP_LEAST_TOL, BVP_NODES, BVP_SINGULAR, BvpProblem, bvp_run
from optimize.device import _opt_ctx
from optimize.device_quad import QuadDevice
from autograd.program_literals import ProgramLiterals
from optimize.fn_shared import opt_int, opt_objective_plan_wide, opt_options, opt_ran_on_cpu
from optimize.host.host_quad import QuadHost
from optimize.lebedev_table import lebedev_points
from optimize.points_asked_cells import PA_LEAST_TOL, PA_UNIT
from optimize.points_asked_plan import points_asks, points_plan
from optimize.quad_asked import QuadAskedDevice, QuadAskedHost
from optimize.quad_adaptive import (
    LIMIT_ALL, LIMIT_LATER, LIMIT_NUMBER, NORM_2, NORM_MAX, QUAD_VEC_CONVERGED, QUAD_VEC_LIMIT, QUAD_VEC_ROUNDING,
    QuadLimit, QuadNest, QuadOwn, QuadProgram, WeightedRounds, cubature_run, fixed_quad_run, legendre_rule, qmc_estimates,
    fixed_quad_there, qmc_there, qmc_there_fits,  # lane w1318
    quad_fourier, quad_program_at, quad_vec_run, quad_waves, quad_weighted,
)
from optimize.quad_answer_cells import QA_ROUNDED, QA_ROUNDED_LOG  # lane w1318
from optimize.quad_column import QUAD_RAN_DEVICE, QUAD_RAN_HOST, QuadColumn
from optimize.quad_elementwise import (
    ElementAnswer, ElementsThere, QUAD_COUNTING, QUAD_EPS_LOG, QuadSource, nsum_run, quad_default_rtol, tanhsinh_run,
)
from optimize.quad_rules import QUAD_MOST_NODES, newton_cotes_weights
from optimize.quad_words import QC_AXIS, QC_PPOLY, QC_RISING, QUAD_RUN, QuadArgs
from optimize.quad_weights import (
    CC_NODES, WEIGHT_CAUCHY, WEIGHT_COS, WEIGHT_NONE, WEIGHT_SIN, QuadWeight, quad_weight_checks,
)
from optimize.quadpack import QagState, QuadList, qp_mul
from randstreams.qmc import QMC_HALTON, QmcTable
from randstreams.stream_member import QMC_W_BITS, qmc_engine_tables
from usermodel.arith import word_int
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS, uh_in_size

comptime INTEGRATE_FN_ABI = "mojolearn.integrate.functions.v1"
comptime INTEGRATE_FN_ADDRESSES = 10
comptime INTEGRATE_FN_INTS = 88
comptime INTEGRATE_FN_FLOATS = 8
comptime INTEGRATE_FN_QUAD = 0
comptime INTEGRATE_FN_DBLQUAD = 1
comptime INTEGRATE_FN_TPLQUAD = 2
comptime INTEGRATE_FN_NQUAD = 3
comptime INTEGRATE_FN_QUAD_VEC = 4
comptime INTEGRATE_FN_CUBATURE = 5
comptime INTEGRATE_FN_FIXED_QUAD = 6
comptime INTEGRATE_FN_TANHSINH = 7
comptime INTEGRATE_FN_NSUM = 8
comptime INTEGRATE_FN_QMC_QUAD = 9
comptime INTEGRATE_FN_ROOTS_LEGENDRE = 10
comptime INTEGRATE_FN_NEWTON_COTES = 11
comptime INTEGRATE_FN_LEBEDEV = 12
comptime INTEGRATE_FN_SOLVE_BVP = 13
comptime INTEGRATE_FN_PPOLY = 14
comptime INTEGRATE_FN_TAYLOR = 15
comptime INTEGRATE_FN_OPERATION_COUNT = 16
comptime INTEGRATE_FN_OPERATIONS = "0 quad -;1 dblquad -;2 tplquad -;3 nquad -;4 quad_vec -;5 cubature -;6 fixed_quad -;7 tanhsinh -;8 nsum -;9 qmc_quad -;10 roots_legendre -;11 newton_cotes -;12 lebedev_rule -;13 solve_bvp -;14 ppoly -;15 approximate_taylor_polynomial -"

comptime _A_ARGS = 0
comptime _A_POINTS = 1
comptime _A_LOW = 2
comptime _A_HIGH = 3
comptime _A_STEP = 4
comptime _A_WVAR = 5
comptime _A_POSITIONS = 6
comptime _I_FUN = 72
comptime _I_FULL = 73
comptime _I_LOG = 73  # qmc_quad
comptime _I_LIMIT = 74
comptime _I_WORD = 75
comptime _I_RULE = 76
comptime _I_LIMIT_GIVEN = 77
comptime _I_ENDS = 78
comptime _I_BREAKS = 79  # ppoly's x
comptime _I_EXTRA = 84
comptime _I_ATOL_GIVEN = 85
comptime _I_RTOL_GIVEN = 86
comptime _I_COUNT = 85  # nquad's ranges and newton_cotes' positions as an array: its numbers and its columns
comptime _I_COLS = 86
comptime _I_MAXP1 = 84  # quad's own three
comptime _I_LIMLST = 85
comptime _I_COMPLEX = 86
comptime _I_MOMCOM = 87  # quad's wopts (lane w795): momcom, and chebmo's array
comptime _A_CHEBMO = 2
comptime _A_WEIGHTS = 6  # nquad's own (lane w1062): wvar's rows; weight's words, their bytes and count; limlst
comptime _A_WORDS = 7
comptime _I_WORD_BYTES = 74
comptime _I_WORDS = 75
comptime _I_CYCLES = 76
#: lane w1318: tanhsinh, nsum, fixed_quad and qmc_quad: 1 from a session on a device that keeps the answers of a call which is lent
#: no array there (the schema's "device_answers"); and the dtype words of a, b, step and args, 78 to 81 (81: fixed_quad's args too)
comptime _I_ANSWERS = 76
comptime _I_THERE = 78

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _INF = Float64(1.7976931348623157e308)  # above it: infinite
#: scipy's smallest relative tolerance without an absolute one: 50 eps of float64
comptime _REL_MIN = Float64(1.1102230246251565e-14)
#: the most intervals, terms or points a call may ask for
comptime _MOST = 1073741824


def _shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, 8 + 8 * k)


def _numbers(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[Float64]:
    """Array k's numbers, in order; none when it is absent."""
    if a[unsafe_offset=k] == 0:
        return List[Float64]()
    return _lent(a[unsafe_offset=k], f5_count(_shape(q, k)))


def _lent(address: Int, count: Int) -> List[Float64]:
    """`count` numbers the call lends at `address`."""
    var src = _F64P(unsafe_from_address=address)
    var values = List[Float64](capacity=count)
    for i in range(count):  # admission: args, points, limits (one copy a call)
        values.append(src[unsafe_offset=i])
    return values^


def _words(values: List[Float64]) -> List[UInt64]:
    var words = List[UInt64](capacity=len(values))
    for i in range(len(values)):  # admission: args
        words.append(dw(values[i]))
    return words^


def _where(name: String) -> String:
    return "mojolearn.integrate." + name


def _program[ASKS: Bool = False](handle: Int, name: String, where: String, first: Int, rest: Int, one: Bool, what: String,
                                 mut plans: List[UInt64], derived: Bool = False) raises -> QuadProgram:
    """The program of `handle` behind the others in `plans`, in 64-bit words: its inputs are the variables (`first` words
    in the first input when > 0) and `rest` more numbers in all. ASKS: the caller's column replays a program that calls functions of
    the library (optimize/quad_asked.mojo); for any other caller the lowering refuses one in its words. `derived`: that column is
    asked the derivative of its values too."""
    if handle == 0:
        raise Error("TypeError: " + where + ": no function: give " + name + ", a mojolearn.optimize.UserObjective over a "
                    + "saved mojolearn.ops program")
    var wide = ProgramLiterals()
    var wrong = name + " must be a mojolearn.optimize.UserObjective"
    var plan: List[Float32]
    comptime if ASKS:
        plan = points_plan(handle, where, wrong, wide, 2, derived)
    else:
        plan = opt_objective_plan_wide(handle, where, wrong, wide)
    var d = um_plan_header(plan, UH_D)
    if first > 0 and um_plan_header(plan, uh_in_size(0)) != first:
        raise Error("ValueError: " + where + ": the first input of the program of " + name + " holds "
                    + String(um_plan_header(plan, uh_in_size(0))) + " values; it is x, which holds " + String(first))
    var wanted = max(first, 0) + rest
    if d != wanted:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + String(d) + " numbers; " + what
                    + " are " + String(wanted))
    var outputs = um_plan_header(plan, UH_OUTN)
    if one and outputs != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(outputs)
                    + " values; it must answer one")
    return quad_program_kept(plan, wide, plans)


def quad_program_kept(plan: List[Float32], wide: ProgramLiterals, mut plans: List[UInt64]) -> QuadProgram:
    """A lowered plan behind the others in `plans`, in 64-bit words."""
    var program = QuadProgram(len(plans), um_plan_header(plan, UH_SLOTS), um_plan_header(plan, UH_D),
                              um_plan_header(plan, UH_OUTN))
    plans.extend(um_widen_plan(plan, wide))
    return program


def _value_shape(plans: List[UInt64], program: QuadProgram) -> List[Int]:
    """The answer's shape: a number for one value, else the program's rows and columns, a vector for one of them."""
    var shape = List[Int]()
    if program.outputs == 1:
        return shape^
    var rows = word_int(plans[program.at + UH_OUT_ROWS])
    var cols = word_int(plans[program.at + UH_OUT_COLS])
    if rows > 1 and cols > 1:
        shape.append(rows)
        shape.append(cols)
    else:
        shape.append(program.outputs)
    return shape^


def _array(name: String, values: List[Float64], var shape: List[Int]) -> ResultArray:
    var field = f5_field(name, MEMBER_F64, shape, False)
    var dst = _F64P(unsafe_from_address=f5_addr(field))
    for k in range(len(values)):  # PACK: one answer
        dst[unsafe_offset=k] = dv(dcanon(dw(values[k])))
    return field^


def _number(name: String, value: Float64) -> ResultArray:
    return _array(name, List[Float64](length=1, fill=value), List[Int]())


def _ints(name: String, dtype: Int, values: List[Int], var shape: List[Int]) -> ResultArray:
    var field = f5_field(name, dtype, shape, False)
    var at = f5_addr(field)
    for k in range(len(values)):  # PACK: one answer
        if dtype == MEMBER_I64:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = Int64(values[k])
        elif dtype == MEMBER_U8:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = UInt8(values[k])
        else:
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = Int32(values[k])
    return field^


def _integer(name: String, value: Int) -> ResultArray:
    return _ints(name, MEMBER_I64, List[Int](length=1, fill=value), List[Int]())


def _text(name: String, value: String) -> ResultArray:
    var texts = List[String]()
    texts.append(value)
    return f5_text_field(name, texts, 0)


def _mint(var fields: List[ResultArray], notices: List[String], result: Int, category: Int = MEMBER_NOTICE_CATEGORY_USER) raises:
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=category))
    f5_mint(fields^, result)


def _complex(name: String, values: List[Float64]) -> ResultArray:
    """A complex128 number: its real and its imaginary part."""
    var field = result_shaped(name, MEMBER_C128, List[Int](), List[UInt8](length=16, fill=UInt8(0)))
    var dst = _F64P(unsafe_from_address=f5_addr(field))
    for k in range(2):  # PACK: one answer
        dst[unsafe_offset=k] = dv(dcanon(dw(values[k])))
    return field^


def _turned(name: String, real: List[Float64], angle: List[Float64], shape: List[Int]) raises -> ResultArray:
    """complex128 numbers of `shape` from their real and their imaginary parts."""
    var field = f5_field(name, MEMBER_C128, shape, False)
    var pairs = List[Float64](capacity=2 * len(real))
    for k in range(len(real)):  # PACK: one answer
        pairs.append(dv(dcanon(dw(real[k]))))
        pairs.append(angle[k])
    f5_fill(field, pairs)
    return field^


def _message(ier: Int, limit: Int, cycles: Bool = False) -> String:
    """scipy's words of quad's error codes; `cycles`: of an oscillating integrand up to infinity, whose codes 1, 4 and 7
    are about its cycles."""
    if cycles and ier == 1:
        return ("The maximum number of cycles allowed has been achieved., e.e.\n  of subintervals (a+(k-1)c, a+kc) where "
                + "c = (2*int(abs(omega)+1))\n  *pi/abs(omega), for k = 1, 2, ..., lst.  One can allow more cycles by "
                + "increasing the value of limlst.  Look at info['ierlst'] with full_output=1.")
    if cycles and ier == 4:
        return ("The extrapolation table constructed for convergence acceleration\n  of the series formed by the "
                + "integral contributions over the cycles, \n  does not converge to within the requested accuracy.  "
                + "Look at \n  info['ierlst'] with full_output=1.")
    if cycles and ier == 7:
        return ("Bad integrand behavior occurs within one or more of the cycles.\n  Location and type of the difficulty "
                + "involved can be determined from \n  the vector info['ierlist'] obtained with full_output=1.")
    if ier == 1:
        return ("The maximum number of subdivisions (" + String(limit) + ") has been achieved.\n  If increasing the limit "
                + "yields no improvement it is advised to analyze \n  the integrand in order to determine the "
                + "difficulties.  If the position of a \n  local difficulty can be determined (singularity, "
                + "discontinuity) one will \n  probably gain from splitting up the interval and calling the integrator "
                + "\n  on the subranges.  Perhaps a special-purpose integrator should be used.")
    if ier == 2:
        return ("The occurrence of roundoff error is detected, which prevents \n  the requested tolerance from being "
                + "achieved.  The error may be \n  underestimated.")
    if ier == 3:
        return "Extremely bad integrand behavior occurs at some points of the\n  integration interval."
    if ier == 4:
        return ("The algorithm does not converge.  Roundoff error is detected\n  in the extrapolation table.  It is "
                + "assumed that the requested tolerance\n  cannot be achieved, and that the returned result (if "
                + "full_output = 1) is \n  the best which can be obtained.")
    return "The integral is probably divergent, or slowly convergent."


def _tolerances(eps_abs: Float64, eps_rel: Float64, limit: Int) raises:
    """scipy's refusals of quad's tolerances and limit (QUADPACK's ier 6)."""
    if eps_abs != eps_abs or eps_rel != eps_rel:
        raise Error("ValueError: mojolearn.integrate: epsabs and epsrel must be numbers, got NaN")
    if eps_abs <= 0.0 and eps_rel < _REL_MIN:
        raise Error("ValueError: If 'epsabs'<=0, 'epsrel' must be greater than both 5e-29 and 50*(machine epsilon).")
    if limit < 1:
        raise Error("ValueError: Invalid 'limit' argument. There must be at least one subinterval")
    if limit > 10000000:
        raise Error("ValueError: mojolearn.integrate: limit must be at most 10000000, got " + String(limit))


def _shown[ASKS: Bool](mut tolerance: Float64, name: String, mut notices: List[String], least: Float64 = PA_LEAST_TOL):
    """A tolerance raised to what the values of a program that calls functions of the library show (ASKS: C.ASKS): they are float32
    numbers, whatever the arithmetic over them. Said to the caller. Of any other call: no statement."""
    comptime if ASKS:
        if tolerance < least:
            tolerance = least
            notices.append("the program calls functions of the library, whose answers are float32 numbers: `" + name + "` is raised to "
                           + String(least) + ", the least they can show")


def _stated[ASKS: Bool](mut errors: List[Float64], values: List[Float64], log: Bool = False):
    """The errors no smaller than the rounding of such a program's values, float32's unit times the answer (log: of logarithms)."""
    comptime if ASKS:
        for e in range(min(len(errors), len(values))):  # PACK: the answer's numbers
            var least = values[e] - 15.942385152878742 if log else PA_UNIT * abs(values[e])  # (log 2^-23)
            if errors[e] < least:
                errors[e] = least


def _limit(value: Float64, name: String, where: String) raises -> Float64:
    if value != value:
        raise Error("ValueError: " + where + ": " + name + " must be a number, got NaN")
    return value


# ---------------------------------------------------------------- quad, dblquad, tplquad, nquad


def _padded(values: List[Float64], limit: Int, rest: Float64) -> List[Float64]:
    var all = values.copy()
    all.resize(limit, rest)
    return all^


def _places(name: String, dtype: Int, values: List[Int], limit: Int) -> ResultArray:
    """`limit` integers, the first of them `values`, the others 0."""
    var all = values.copy()
    all.resize(limit, 0)
    return _ints(name, dtype, all, List[Int](length=1, fill=limit))


def _information(infodict: String, own: QuadList, levels: List[Int], raised: List[Int], points: List[Float64], a: Float64,
                 b: Float64, neval: Int, mut fields: List[ResultArray]) raises:
    """scipy's infodict under the name `infodict`: its lists hold `limit` places, the first `last` of them used (the ends
    are NaN beyond them where nothing was integrated, as scipy's are)."""
    var last = len(own.e)
    var size = List[Int](length=1, fill=own.limit)
    var rest = dv(D64_NAN) if last == 0 else 0.0
    fields.append(_integer(infodict + ".neval", neval))
    fields.append(_integer(infodict + ".last", last))
    fields.append(_array(infodict + ".alist", _padded(own.a, own.limit, rest), size.copy()))
    fields.append(_array(infodict + ".blist", _padded(own.b, own.limit, rest), size.copy()))
    fields.append(_array(infodict + ".rlist", _padded(own.r, own.limit, 0.0), size.copy()))
    fields.append(_array(infodict + ".elist", _padded(own.e, own.limit, 0.0), size.copy()))
    fields.append(_places(infodict + ".iord", MEMBER_I32, own.order, own.limit))
    if len(points) > 0:
        var pts: List[Float64] = [a]
        for k in range(len(points)):  # PACK: the points
            pts.append(points[k])
        pts.append(b)
        fields.append(_places(infodict + ".level", MEMBER_I32, levels, own.limit))
        fields.append(_places(infodict + ".ndin", MEMBER_I32, raised, len(pts)))
        fields.append(_array(infodict + ".pts", pts, List[Int](length=1, fill=len(pts))))


def _wave_information(infodict: String, state: QagState, rounds: WeightedRounds, width: Float64, most: Int,
                      mut fields: List[ResultArray]):
    """What qawo adds: each interval's halvings, and the moments made, a column a halving: T_k's with the cosine for an
    even k, with the sine for an odd one."""
    fields.append(_places(infodict + ".nnlog", MEMBER_I32, state.levels, state.list.limit))
    var made = 0
    var moments = List[Float64](length=CC_NODES * most, fill=0.0)
    var turn = qp_mul(rounds.weight.p, qp_mul(0.5, width))
    for l in range(most):  # small-loop(the halvings asked for)
        for k in range(len(rounds.waves.turns)):  # small-loop(the widths met)
            if abs(rounds.waves.turns[k] - turn) <= qp_mul(1e-9, turn):
                made += 1
                for e in range(CC_NODES):  # PACK: the 25 moments
                    moments[e * most + l] = rounds.waves.rows[CC_NODES * k + e]
                break
        turn = qp_mul(0.5, turn)
    var shape: List[Int] = [CC_NODES, most]
    fields.append(_integer(infodict + ".momcom", made))
    fields.append(_array(infodict + ".chebmo", moments, shape^))


def _cycle_information(infodict: String, neval: Int, values: List[Float64], errors: List[Float64], codes: List[Int],
                       limlst: Int, mut fields: List[ResultArray]):
    """scipy's infodict of an oscillating integrand up to infinity: the cycles, limlst places."""
    var size = List[Int](length=1, fill=limlst)
    fields.append(_integer(infodict + ".neval", neval))
    fields.append(_integer(infodict + ".lst", len(values)))
    fields.append(_array(infodict + ".rslst", _padded(values, limlst, 0.0), size.copy()))
    fields.append(_array(infodict + ".erlst", _padded(errors, limlst, 0.0), size.copy()))
    fields.append(_places(infodict + ".ierlst", MEMBER_I32, codes, limlst))


def _quad_points(given: List[Float64], a: Float64, b: Float64) -> List[Float64]:
    """scipy's `np.unique(points)` strictly inside (a, b)."""
    var points = List[Float64]()
    for k in range(len(given)):  # small-loop(the points: an insertion sort)
        var p = given[k]
        if not (p > a and p < b):
            continue
        var at = len(points)
        points.append(p)
        while at > 0 and points[at - 1] >= p:
            points[at] = points[at - 1]
            at -= 1
        points[at] = p
        if at + 1 < len(points) and points[at + 1] == p:  # a repeated point
            for j in range(at, len(points) - 1):
                points[j] = points[j + 1]
            _ = points.pop()
    return points^


def _quad[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """scipy's `quad`."""
    var where = _where("quad")
    var plans = List[UInt64]()
    var args = _numbers(a, q, _A_ARGS)
    var parts = 2 if q[unsafe_offset=_I_COMPLEX] != 0 else 1
    var program = _program[True](q[unsafe_offset=_I_FUN], "func", where, 1, len(args), parts == 1, "x and args' numbers", plans)
    if program.outputs != parts:
        raise Error("ValueError: " + where + ": the program of func answers " + String(program.outputs)
                    + " values; with complex_func=True it must answer two, the real and the imaginary part")
    var lo = _limit(f[unsafe_offset=0], "a", where)
    var hi = _limit(f[unsafe_offset=1], "b", where)
    var full = q[unsafe_offset=_I_FULL] != 0
    var limit = q[unsafe_offset=_I_LIMIT]
    var weight = q[unsafe_offset=_I_WORD]
    var given = _numbers(a, q, _A_POINTS)
    var notices = List[String]()
    _tolerances(f[unsafe_offset=2], f[unsafe_offset=3], limit)
    var eps_abs = f[unsafe_offset=2]
    var eps_rel = f[unsafe_offset=3]
    _shown[C.ASKS](eps_rel, "epsrel", notices)
    if (weight == WEIGHT_COS or weight == WEIGHT_SIN) and (abs(lo) > _INF or abs(hi) > _INF):
        _shown[C.ASKS](eps_abs, "epsabs", notices)  # (a sum of cycles knows no other tolerance)
    if a[unsafe_offset=_A_CHEBMO] != 0 and (not (weight == WEIGHT_COS or weight == WEIGHT_SIN) or abs(lo) > _INF or abs(hi) > _INF):
        raise Error("ValueError: " + where + ": wopts are the moments of weight 'cos' or 'sin' over a finite range")
    if a[unsafe_offset=_A_CHEBMO] == 0 and q[unsafe_offset=_I_MOMCOM] != 0:
        raise Error("ValueError: " + where + ": wopts is (momcom, chebmo): chebmo is missing")
    var low = min(lo, hi)
    var high = max(lo, hi)
    var endless = low < -_INF or high > _INF
    var points = List[Float64]()
    var wvar = List[Float64]()
    if weight == WEIGHT_NONE:
        if a[unsafe_offset=_A_POINTS] != 0 and lo != hi:
            if endless:
                raise Error("ValueError: Infinity inputs cannot be used with break points.")
            points = _quad_points(given, low, high)
            if len(points) >= limit:
                raise Error("ValueError: Number of break points (" + String(len(points)) + ") must be less than "
                            + "subinterval limit (" + String(limit) + ")")
    else:
        if a[unsafe_offset=_A_POINTS] != 0:
            notices.append("Break points cannot be specified when using weighted integrand.\nContinuing, ignoring "
                           + "specified points.")
        wvar = _numbers(a, q, _A_WVAR)
        quad_weight_checks(where, weight, wvar, lo, hi, f[unsafe_offset=2], limit, q[unsafe_offset=_I_MAXP1], q[unsafe_offset=_I_LIMLST])
    # one integral, or a complex integrand's real and imaginary one
    var m = program.outputs
    var values = List[Float64](length=m, fill=0.0)
    var errors = List[Float64](length=m, fill=0.0)
    var codes = List[Int](length=m, fill=0)
    var info = List[ResultArray]()
    var names = List[String]()
    if m == 1:
        names.append("infodict")
    else:
        names.append("infodict.real")
        names.append("infodict.imag")
    var wave = weight == WEIGHT_COS or weight == WEIGHT_SIN
    var cycles = wave and endless
    var c = C(plans^)
    if lo == hi:  # scipy's answer without an evaluation
        for e in range(m):  # small-loop(the program's one or two answers)
            if full:
                _information(names[e], QuadList(limit), List[Int](), List[Int](), List[Float64](), low, high, 0, info)
    elif weight == WEIGHT_NONE:
        var ends: List[QuadLimit] = [QuadLimit(LIMIT_NUMBER, lo, program, 0), QuadLimit(LIMIT_NUMBER, hi, program, 0)]
        var nest = QuadNest(program, ends^, _words(args), eps_abs, eps_rel, limit)
        nest.points = points.copy()
        values = nest.integrate(c)
        for e in range(m):  # small-loop(the program's one or two answers)
            ref last = nest.last[e]
            errors[e] = last.abserr
            codes[e] = last.ier
            if full:
                _information(names[e], last.list, last.levels, last.raised, points, low, high, nest.neval[e], info)
    elif not wave:
        var rounds = WeightedRounds(program, _words(args), QuadWeight(
            weight, low, high, wvar[0], 0.0 if weight == WEIGHT_CAUCHY else wvar[1]), False)
        rounds.open(c)
        var states = quad_weighted(c, rounds, eps_abs, eps_rel, limit)
        for e in range(m):  # small-loop(the program's one or two answers)
            values[e] = -states[e].result if hi < lo else states[e].result
            errors[e] = states[e].abserr
            codes[e] = states[e].ier
            if full:
                _information(names[e], states[e].list, List[Int](), List[Int](), List[Float64](), low, high,
                             rounds.neval[e], info)
    else:
        var omega = abs(wvar[0])
        var mirrored = low < -_INF  # from -inf to b is from -b to inf of f(-x), the sine turned
        var sign = -1.0 if weight == WEIGHT_SIN and (wvar[0] < 0.0) != mirrored else 1.0
        var flip = -sign if hi < lo else sign
        if endless and omega == 0.0:
            # cos(0) = 1: the plain integral; sin(0) = 0: nothing
            var state = List[QagState]()
            var neval = List[Int](length=m, fill=0)
            if weight == WEIGHT_COS:
                var ends: List[QuadLimit] = [QuadLimit(LIMIT_NUMBER, low, program, 0),
                                             QuadLimit(LIMIT_NUMBER, high, program, 0)]
                var nest = QuadNest(program, ends^, _words(args), eps_abs, 0.0, limit)
                values = nest.integrate(c)
                swap(state, nest.last)
                neval = nest.neval.copy()
            for e in range(m):  # small-loop(the program's one or two answers)
                var own = 0
                if len(state) > 0:
                    errors[e] = state[e].abserr
                    own = state[e].ier
                codes[e] = own
                if full:
                    _cycle_information(names[e], neval[e], List[Float64](length=1, fill=values[e]),
                                       List[Float64](length=1, fill=errors[e]), List[Int](length=1, fill=own),
                                       q[unsafe_offset=_I_LIMLST], info)
                values[e] = -values[e] if hi < lo else values[e]
        elif endless:
            var start = -high if mirrored else low
            var rounds = WeightedRounds(program, _words(args), QuadWeight(weight, start, start, omega, 0.0), mirrored)
            rounds.open(c)
            var sums = quad_fourier(c, rounds, eps_abs, limit, q[unsafe_offset=_I_LIMLST])
            for e in range(m):  # small-loop(the program's one or two answers)
                values[e] = qp_mul(flip, sums[e].result)
                errors[e] = sums[e].abserr
                codes[e] = sums[e].ier
                if full:
                    for k in range(len(sums[e].values)):  # PACK: the cycles
                        sums[e].values[k] = qp_mul(sign, sums[e].values[k])
                    _cycle_information(names[e], rounds.neval[e], sums[e].values, sums[e].errors, sums[e].codes,
                                       q[unsafe_offset=_I_LIMLST], info)
        else:
            var rounds = WeightedRounds(program, _words(args), QuadWeight(weight, low, high, omega, 0.0), False)
            rounds.open(c)
            if a[unsafe_offset=_A_CHEBMO] != 0:
                _reuse_moments(a, q, rounds, high - low, where)
            var states = List[QagState]()
            var output = List[Int]()
            for e in range(m):  # small-loop(the program's one or two answers)
                var asked: List[Float64] = [low, high]
                states.append(QagState(asked^, False, eps_abs, eps_rel, limit, True, omega))
                output.append(e)
            quad_waves(c, rounds, states, output)
            for e in range(m):  # small-loop(the program's one or two answers)
                values[e] = qp_mul(flip, states[e].result)
                errors[e] = states[e].abserr
                codes[e] = states[e].ier
                if full:
                    _information(names[e], states[e].list, List[Int](), List[Int](), List[Float64](), low, high,
                                 rounds.neval[e], info)
                    _wave_information(names[e], states[e], rounds, high - low, q[unsafe_offset=_I_MAXP1], info)
    _stated[C.ASKS](errors, values)
    var fields = List[ResultArray]()
    if m == 1:
        fields.append(_number("y", values[0]))
        fields.append(_number("abserr", errors[0]))
    else:
        fields.append(_complex("y", values))
        fields.append(_complex("abserr", errors))
    fields.extend(info^)
    for e in range(m):  # small-loop(the program's one or two answers)
        if codes[e] == 0:
            continue
        var text = _message(codes[e], limit, cycles)
        if full:
            fields.append(_text(String("message") if m == 1 else names[e] + ".message", text))
        elif e == 0 or codes[0] != codes[e]:  # the same words once
            notices.append(text)
    _mint(fields^, notices, result, MEMBER_NOTICE_CATEGORY_INTEGRATION)
    return c.ran()


def _reuse_moments(a: F5IntPtr, q: F5IntPtr, mut rounds: WeightedRounds, width: Float64, where: String) raises:
    """scipy's wopts = (momcom, chebmo) of an earlier call over the same range with the same omega (lane w795)."""
    var shape = _shape(q, _A_CHEBMO)
    var count = q[unsafe_offset=_I_MOMCOM]
    if len(shape) != 2 or shape[0] != CC_NODES or shape[1] < 1:
        raise Error("ValueError: " + where + ": wopts is (momcom, chebmo), chebmo of shape (25, maxp1), got shape "
                    + f5_shape_text(shape))
    if count < 0 or count > shape[1]:
        raise Error("ValueError: " + where + ": wopts: momcom must be in [0, " + String(shape[1]) + "], the columns of "
                    + "chebmo, got " + String(count))
    var moments = _numbers(a, q, _A_CHEBMO)
    for k in range(len(moments)):  # admission: the moments
        if not (abs(moments[k]) <= _INF):
            raise Error("ValueError: " + where + ": wopts: chebmo must hold finite numbers")
    rounds.reuse(width, count, moments, shape[1])


def _nested[C: QuadColumn](mut nest: QuadNest, var plans: List[UInt64], name: String, full: Bool,
                           result: Int) raises -> Int:
    """The answers of dblquad, tplquad and nquad: the integral, the largest error of any of its integrations, and
    scipy's warnings, each once."""
    var notices = List[String]()
    comptime if C.ASKS:
        if len(nest.own) == 0:
            _shown[True](nest.eps_rel, "epsrel", notices)
        for k in range(len(nest.own)):  # admission: the variables that have their own
            _shown[True](nest.own[k].eps_rel, "epsrel", notices)
    var c = C(plans^)
    var values = nest.integrate(c)
    var errors = List[Float64](length=1, fill=nest.abserr)
    _stated[C.ASKS](errors, values)
    var fields = List[ResultArray]()
    fields.append(_number(name, values[0]))
    fields.append(_number("abserr", errors[0]))
    if full:
        fields.append(_integer("out_dict.neval", nest.neval[0]))
    for code in range(1, 6):  # small-loop(the error codes)
        if ((nest.codes >> code) & 1) != 0 and not full:
            notices.append(_message(code, nest.limit))
    for code in range(1, 8):  # small-loop(the codes of a sum of cycles)
        if ((nest.cycle_codes >> code) & 1) != 0 and not full:
            notices.append(_message(code, nest.limit, True))
    if nest.points_ignored:
        notices.append("Break points cannot be specified when using weighted integrand.\nContinuing, ignoring specified points.")
    _mint(fields^, notices, result, MEMBER_NOTICE_CATEGORY_INTEGRATION)
    return c.ran()


def _multiple[C: QuadColumn](d: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """scipy's `dblquad` (d = 2) and `tplquad` (d = 3): func(y, x) with y from gfun(x) to hfun(x); func(z, y, x) with z
    from qfun(x, y) to rfun(x, y)."""
    var where = _where("dblquad" if d == 2 else "tplquad")
    var plans = List[UInt64]()
    var args = _numbers(a, q, _A_ARGS)
    var program = _program[True](q[unsafe_offset=_I_FUN], "func", where, 0, d + len(args), True, "the variables and args' numbers", plans)
    _tolerances(f[unsafe_offset=2], f[unsafe_offset=3], 50)
    var names: List[String] = ["gfun", "hfun", "qfun", "rfun"]
    var ends = List[QuadLimit]()
    for level in range(d):  # small-loop(the variables, the innermost first)
        for side in range(2):  # small-loop(the two ends)
            if level == d - 1:
                ends.append(QuadLimit(LIMIT_NUMBER, _limit(f[unsafe_offset=side], "a" if side == 0 else "b", where), program, 0))
                continue
            var k = 2 * (d - 2 - level) + side
            if q[unsafe_offset=_I_ENDS + k] == 0:
                ends.append(QuadLimit(LIMIT_NUMBER, _limit(f[unsafe_offset=4 + k], names[k], where), program, 0))
            else:
                ends.append(QuadLimit(LIMIT_LATER, 0.0, _program[True](q[unsafe_offset=_I_ENDS + k], names[k], where, 0, d - 1 - level, True,
                                                                 "the variables outside it", plans), 0))
    var nest = QuadNest(program, ends^, _words(args), f[unsafe_offset=2], f[unsafe_offset=3], 50)
    return _nested[C](nest, plans^, "y", False, result)


def _nquad[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """scipy's `nquad`: ranges an array (d, 2), or a program of every variable and args that answers the 2 d ends."""
    var where = _where("nquad")
    var plans = List[UInt64]()
    var args = _numbers(a, q, _A_ARGS)
    var eps_abs = Float64(1.49e-8)
    var eps_rel = Float64(1.49e-8)
    var limit = 50
    var options = opt_options(a, q)
    if options.given:
        var seen = 0
        var k = options.find("epsabs", seen)
        if k >= 0:
            eps_abs = options.values[k]
        k = options.find("epsrel", seen)
        if k >= 0:
            eps_rel = options.values[k]
        k = options.find("limit", seen)
        if k >= 0:
            limit = opt_int(options.values[k], "opts['limit']", where)
        if seen != len(options.keys):
            raise Error("NotImplementedError: " + where + ": opts takes epsabs, epsrel and limit, for every variable, got "
                        + options.keys_text() + ": each variable's points, weight, wvar and limlst are arguments of their own")
    _tolerances(eps_abs, eps_rel, limit)
    var ends = List[QuadLimit]()
    var program: QuadProgram
    if q[unsafe_offset=_I_ENDS] != 0:
        # the ranges' program says how many variables there are: two answers each
        var literals = ProgramLiterals()
        var plan = points_plan(q[unsafe_offset=_I_ENDS], where, "ranges must be a mojolearn.optimize.UserObjective", literals)
        var outputs = um_plan_header(plan, UH_OUTN)
        if outputs % 2 != 0:
            raise Error("ValueError: " + where + ": the program of ranges answers " + String(outputs) + " values; it must "
                        + "answer two ends a variable")
        var d = outputs // 2
        var range_program = _program[True](q[unsafe_offset=_I_ENDS], "ranges", where, 0, d + len(args), False,
                                     "the variables and args' numbers", plans)
        program = _program[True](q[unsafe_offset=_I_FUN], "func", where, 0, d + len(args), True, "the variables and args' numbers", plans)
        for k in range(outputs):  # small-loop(the ends)
            ends.append(QuadLimit(LIMIT_ALL, 0.0, range_program, k))
    else:
        if a[unsafe_offset=_A_POINTS] == 0:
            raise Error("TypeError: " + where + ": ranges is required")
        var count = q[unsafe_offset=_I_COUNT]
        if q[unsafe_offset=_I_COLS] != 2 or count < 2:
            var shape = List[Int](length=1, fill=count)
            if q[unsafe_offset=_I_COLS] > 0:
                shape = [count // q[unsafe_offset=_I_COLS], q[unsafe_offset=_I_COLS]]
            raise Error("ValueError: " + where + ": ranges must hold two numbers for each variable, (d, 2), got shape "
                        + f5_shape_text(shape))
        program = _program[True](q[unsafe_offset=_I_FUN], "func", where, 0, count // 2 + len(args), True, "the variables and args' numbers",
                           plans)
        var numbers = _lent(a[unsafe_offset=_A_POINTS], count)
        for k in range(count):  # small-loop(the ends)
            ends.append(QuadLimit(LIMIT_NUMBER, _limit(numbers[k], "ranges", where), program, 0))
    var nest = QuadNest(program, ends^, _words(args), eps_abs, eps_rel, limit)
    _own_settings(a, q, nest, options.given, where)
    return _nested[C](nest, plans^, "result", q[unsafe_offset=_I_FULL] != 0, result)


def _own_settings(a: F5IntPtr, q: F5IntPtr, mut nest: QuadNest, for_all: Bool, where: String) raises:
    """scipy's opts as one dict a variable (lane w795), as arrays: epsabs, epsrel and limit (one number, or one for each
    variable, x0's first) and points, rows of (the variable's number, a break point); weight, a word for each variable or
    one for all, with wvar, rows of (the variable's number, a number of its wvar), and limlst (lane w1062)."""
    var words = _weight_words(a, q)
    if (a[unsafe_offset=_A_LOW] == 0 and a[unsafe_offset=_A_HIGH] == 0 and a[unsafe_offset=_A_STEP] == 0
            and a[unsafe_offset=_A_WVAR] == 0 and a[unsafe_offset=_A_WEIGHTS] == 0 and len(words) == 0):
        return
    if for_all:
        raise Error("ValueError: " + where + ": give opts, one dict for every variable, or epsabs, epsrel, limit, points and "
                    + "weight, each variable's own, not both")
    var d = nest.dims()
    var names: List[String] = ["epsabs", "epsrel", "limit"]
    var places: List[Int] = [_A_LOW, _A_HIGH, _A_STEP]
    for k in range(d):  # small-loop(the variables)
        nest.own.append(QuadOwn(nest.eps_abs, nest.eps_rel, nest.limit))
    for e in range(3):  # small-loop(the three settings)
        var v = _numbers(a, q, places[e])
        if len(v) == 0 and a[unsafe_offset=places[e]] == 0:
            continue
        if len(v) != 1 and len(v) != d:
            raise Error("ValueError: " + where + ": " + names[e] + " must hold one number, or one for each of the "
                        + String(d) + " variables, got " + String(len(v)))
        for k in range(d):  # admission: the variables
            var x = v[k if len(v) == d else 0]
            if e == 0:
                nest.own[k].eps_abs = x
            elif e == 1:
                nest.own[k].eps_rel = x
            else:
                nest.own[k].limit = opt_int(x, "limit", where)
    for k in range(d):  # admission: the variables
        _tolerances(nest.own[k].eps_abs, nest.own[k].eps_rel, nest.own[k].limit)
    if len(words) > 1 and len(words) != d:
        raise Error("ValueError: " + where + ": weight must be one word, or one for each of the " + String(d)
                    + " variables ('' for none), got " + String(len(words)))
    for k in range(d if len(words) > 0 else 0):  # admission: the variables
        nest.own[k].weight = _weight_of(words[k if len(words) == d else 0])
        nest.own[k].limlst = q[unsafe_offset=_I_CYCLES]
    if a[unsafe_offset=_A_WEIGHTS] != 0:
        var rows = _shape(q, _A_WEIGHTS)
        if len(rows) != 2 or rows[1] != 2:
            raise Error("ValueError: " + where + ": wvar must be rows of (variable, number), got shape " + f5_shape_text(rows))
        var numbers = _numbers(a, q, _A_WEIGHTS)
        for r in range(rows[0]):  # admission: the weights' numbers
            var k = opt_int(numbers[2 * r], "the variable of wvar", where)
            if k < 0 or k >= d:
                raise Error("ValueError: " + where + ": wvar names variable " + String(k) + "; there are " + String(d))
            if nest.own[k].weight == WEIGHT_NONE:
                raise Error("ValueError: " + where + ": wvar has a number for variable " + String(k) + ", which has no weight")
            nest.own[k].wvar.append(numbers[2 * r + 1])
    if a[unsafe_offset=_A_WVAR] == 0:
        return
    var shape = _shape(q, _A_WVAR)
    if len(shape) != 2 or shape[1] != 2:
        raise Error("ValueError: " + where + ": points must be rows of (variable, point), got shape " + f5_shape_text(shape))
    var v = _numbers(a, q, _A_WVAR)
    for r in range(shape[0]):  # admission: the points
        var k = opt_int(v[2 * r], "the variable of points", where)
        if k < 0 or k >= d:
            raise Error("ValueError: " + where + ": points names variable " + String(k) + "; there are " + String(d))
        nest.own[k].points.append(_limit(v[2 * r + 1], "points", where))
    for k in range(d):  # admission: each variable's, ascending and each once
        nest.own[k].points = _quad_points(nest.own[k].points, -Float64.MAX, Float64.MAX)
        if nest.own[k].weight != WEIGHT_NONE and len(nest.own[k].points) > 0:  # quad leaves them out, and says so
            nest.own[k].points.clear()
            nest.points_ignored = True


def _weight_words(a: F5IntPtr, q: F5IntPtr) raises -> List[String]:
    """nquad's weight: one word, or the words of a list, joined by chr(31); none where it is not given."""
    var words = List[String]()
    var count = q[unsafe_offset=_I_WORDS]
    if a[unsafe_offset=_A_WORDS] == 0 and count == 0:
        return words^
    var text = f5_lent_text(a[unsafe_offset=_A_WORDS], q[unsafe_offset=_I_WORD_BYTES])
    var bytes = text.as_bytes()
    var start = 0
    for k in range(len(bytes)):  # small-loop(the caller's words, a few bytes)
        if Int(bytes[k]) == 31 and count > 0:
            words.append(String(text[byte=start:k]))
            start = k + 1
    words.append(String(text[byte=start:len(bytes)]))
    return words^


def _weight_of(word: String) raises -> Int:
    """The code of quad's weight; '' none."""
    var names: List[String] = ["", "alg", "alg-loga", "alg-logb", "alg-log", "cauchy", "cos", "sin"]
    for k in range(len(names)):  # small-loop(the eight words, in the order of WEIGHT_*)
        if names[k] == word:
            return k
    raise Error("ValueError: '" + word + "' not a recognized weighting function.")


# ---------------------------------------------------------------- quad_vec, cubature, fixed_quad


def _quad_vec[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    var where = _where("quad_vec")
    var plans = List[UInt64]()
    var args = _numbers(a, q, _A_ARGS)
    var program = _program[True](q[unsafe_offset=_I_FUN], "f", where, 1, len(args), False, "x and args' numbers", plans)
    if f[unsafe_offset=0] != f[unsafe_offset=0] or f[unsafe_offset=1] != f[unsafe_offset=1]:
        raise Error("ValueError: invalid integration bounds a=" + String(f[unsafe_offset=0]) + ", b=" + String(f[unsafe_offset=1]))
    var limit = q[unsafe_offset=_I_LIMIT]
    if limit < 1 or limit > _MOST:
        raise Error("ValueError: " + where + ": limit must be at least 1, got " + String(limit))
    if f[unsafe_offset=2] != f[unsafe_offset=2] or f[unsafe_offset=3] != f[unsafe_offset=3]:
        raise Error("ValueError: " + where + ": epsabs and epsrel must be numbers, got NaN")
    var rule = q[unsafe_offset=_I_RULE]  # 0 None, 1 gk21, 2 gk15, 3 trapezoid
    if rule == 0:
        rule = 2 if abs(f[unsafe_offset=0]) > _INF or abs(f[unsafe_offset=1]) > _INF else 1
    var shape = _value_shape(plans, program)
    var notices = List[String]()
    var eps_rel = f[unsafe_offset=3]
    _shown[C.ASKS](eps_rel, "epsrel", notices)
    var c = C(plans^)
    var r = quad_vec_run(c, program, _words(args), f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], eps_rel, NORM_MAX if q[unsafe_offset=_I_WORD] != 0 else NORM_2, limit,
                         _numbers(a, q, _A_POINTS), rule == 3, 21 if rule == 1 else 15)
    comptime if C.ASKS:  # (one error for every value: no smaller than the rounding of the largest)
        for e in range(len(r.value)):  # PACK: the answer's numbers
            r.error = max(r.error, PA_UNIT * abs(r.value[e]))
    var fields = List[ResultArray]()
    fields.append(_array("res", r.value, shape.copy()))
    fields.append(_number("err", r.error))
    if q[unsafe_offset=_I_FULL] != 0:
        var count = len(r.errors)
        var ends: List[Int] = [count, 2]
        var all = List[Int](length=1, fill=count)
        all.extend(shape^)
        var text = String("Non-finite values encountered.")
        if r.status == QUAD_VEC_CONVERGED:
            text = "Target precision reached."
        elif r.status == QUAD_VEC_LIMIT:
            text = "Target precision not reached."
        elif r.status == QUAD_VEC_ROUNDING:
            text = "Target precision could not be reached due to rounding error."
        fields.append(_integer("info.neval", r.neval))
        fields.append(_ints("info.success", MEMBER_U8, List[Int](length=1, fill=1 if r.status == QUAD_VEC_CONVERGED else 0),
                            List[Int]()))
        fields.append(_integer("info.status", r.status))
        fields.append(_text("info.message", text))
        fields.append(_array("info.intervals", r.intervals, ends^))
        fields.append(_array("info.integrals", r.integrals, all^))
        fields.append(_array("info.errors", r.errors, List[Int](length=1, fill=count)))
    _mint(fields^, notices, result)
    return c.ran()


def _box(a: F5IntPtr, q: F5IntPtr, mut low: List[Float64], mut high: List[Float64], where: String) raises:
    """a and b of cubature and qmc_quad: vectors that broadcast (a number is every variable's)."""
    low = _numbers(a, q, _A_LOW)
    high = _numbers(a, q, _A_HIGH)
    if a[unsafe_offset=_A_LOW] == 0 or a[unsafe_offset=_A_HIGH] == 0:
        raise Error("TypeError: " + where + ": a and b are required")
    if len(low) == 0 or len(high) == 0:
        raise Error("ValueError: `a` and `b` must be nonempty")
    if len(_shape(q, _A_LOW)) > 1 or len(_shape(q, _A_HIGH)) > 1:
        raise Error("ValueError: `a` and `b` must be 1D arrays")
    if len(low) != len(high):
        if len(low) != 1 and len(high) != 1:
            raise Error("ValueError: " + where + ": a holds " + String(len(low)) + " limits and b " + String(len(high)))
        while len(low) < len(high):  # admission: one limit for every variable
            low.append(low[0])
        while len(high) < len(low):  # admission: one limit for every variable
            high.append(high[0])
    for k in range(len(low)):  # admission: the limits
        _ = _limit(low[k], "a", where)
        _ = _limit(high[k], "b", where)


def _cubature[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    var where = _where("cubature")
    var low = List[Float64]()
    var high = List[Float64]()
    _box(a, q, low, high, where)
    var d = len(low)
    if d > 20:
        raise Error("ValueError: " + where + ": at most 20 variables, got " + String(d))
    var args = _numbers(a, q, _A_ARGS)
    var plans = List[UInt64]()
    var program = _program[True](q[unsafe_offset=_I_FUN], "f", where, d, len(args), False, "x and args' numbers", plans)
    if not (f[unsafe_offset=2] >= 0.0) or not (f[unsafe_offset=3] >= 0.0):
        raise Error("ValueError: " + where + ": atol and rtol must be at least 0")
    var points = _numbers(a, q, _A_POINTS)
    if len(points) > 0:
        var shape = _shape(q, _A_POINTS)
        if shape[len(shape) - 1] != d or len(points) % d != 0:
            raise Error("ValueError: " + where + ": each of points must hold " + String(d) + " numbers, got shape "
                        + f5_shape_text(shape))
    var shape = _value_shape(plans, program)
    var notices = List[String]()
    var rtol = f[unsafe_offset=3]
    _shown[C.ASKS](rtol, "rtol", notices)
    var c = C(plans^)
    var r = cubature_run(c, program, _words(args), low, high, q[unsafe_offset=_I_WORD], f[unsafe_offset=2], rtol,
                         max(q[unsafe_offset=_I_LIMIT], 0) if q[unsafe_offset=_I_LIMIT_GIVEN] != 0 else -1, points)
    var count = len(r.low) // d
    var corners: List[Int] = [count, d]
    var each = List[Int](length=1, fill=count)
    each.extend(shape.copy())
    _stated[C.ASKS](r.error, r.value)
    var fields = List[ResultArray]()
    fields.append(_array("estimate", r.value, shape.copy()))
    fields.append(_array("error", r.error, shape.copy()))
    fields.append(_text("status", "converged" if r.converged else "not_converged"))
    fields.append(_array("regions.a", r.low, corners.copy()))
    fields.append(_array("regions.b", r.high, corners.copy()))
    fields.append(_array("regions.estimate", r.estimates, each.copy()))
    fields.append(_array("regions.error", r.errors, each.copy()))
    fields.append(_integer("subdivisions", r.subdivisions))
    fields.append(_number("atol", f[unsafe_offset=2]))
    fields.append(_number("rtol", rtol))
    _mint(fields^, notices, result)
    return c.ran()


def _nodes(n: Int, name: String, where: String) raises:
    if n < 1 or n > QUAD_MOST_NODES:
        raise Error("ValueError: " + where + ": " + name + " must be a positive integer, at most "
                    + String(QUAD_MOST_NODES) + ", got " + String(n))


def _word_there[C: QuadColumn](mut c: C, mut kept: LentAnswers, name: String, dtype: Int, shape: List[Int], from_at: Int,
                               words: Int, before: Int) raises:
    """A field of `shape` that stays on the device (lane w1318): `words` float64 words of the column from `from_at` on, copied into
    the RESULT's own and published; waits. `before`: the host fields before it."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
    else:
        var at = kept.make(name.copy(), dtype, shape, 8 * words, before)
        var ctx = sequence_ctx()
        var view = device_view[DType.uint64](ctx, at, words)
        c.take_device(from_at, words, view)
        device_answer_end(ctx, at, words, MEMBER_F64)
        _ = view^  # a view: the words are the answer's own


def _fixed_quad[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    var where = _where("fixed_quad")
    # lane w1318: args on the device are read there, and the integral stays there, as it does for a session on a device that keeps
    # the answers of a call lent no array (int _I_ANSWERS): two bit tests a call
    var args_there = on_device(_there_word(q, _A_ARGS)) and f5_count(_shape(q, _A_ARGS)) > 0
    var args = List[Float64]()
    if args_there:
        args = List[Float64](length=f5_count(_shape(q, _A_ARGS)), fill=0.0)  # (their places: the run copies the words there)
    else:
        args = _numbers(a, q, _A_ARGS)
    var plans = List[UInt64]()
    var program = _program[True](q[unsafe_offset=_I_FUN], "func", where, 1, len(args), False, "x and args' numbers", plans)
    _nodes(q[unsafe_offset=_I_LIMIT], "n", where)
    if not (abs(f[unsafe_offset=0]) <= _INF) or not (abs(f[unsafe_offset=1]) <= _INF):
        raise Error("ValueError: Gaussian quadrature is only available for finite limits.")
    var shape = _value_shape(plans, program)
    var c = C(plans^)
    if args_there or q[unsafe_offset=_I_ANSWERS] != 0:
        var wide = List[DeviceBuffer[DType.uint64]]()
        if args_there:
            wide.append(_wide_there(a[unsafe_offset=_A_ARGS], len(args), _there_word(q, _A_ARGS)))
        var from_at = fixed_quad_there(c, program, _words(args), wide, f[unsafe_offset=0], f[unsafe_offset=1], q[unsafe_offset=_I_LIMIT])
        var kept = LentAnswers(True)
        var made = List[ResultArray]()
        _word_there(c, kept, "val", MEMBER_F64, shape, from_at, program.outputs, 0)
        _ = len(wide)  # (read by the run's copies, which are done)
        kept.give_into(made)
        _mint(made^, List[String](), result)
        return c.ran()
    var values = fixed_quad_run(c, program, _words(args), f[unsafe_offset=0], f[unsafe_offset=1], q[unsafe_offset=_I_LIMIT])
    var fields = List[ResultArray]()
    fields.append(_array("val", values, shape^))
    _mint(fields^, List[String](), result)
    return c.ran()


# ---------------------------------------------------------------- tanhsinh, nsum


def _broadcast(arrays: List[Int], a: F5IntPtr, q: F5IntPtr, where: String, mut shape: List[Int],
               mut sources: List[QuadSource]) raises:
    """The arrays `arrays` (their request places; args, a stack of one array a program input, last) broadcast together:
    the answer's shape, and each source's strides."""
    var shapes = List[List[Int]]()
    for k in range(len(arrays)):  # small-loop(the arrays)
        var own = _shape(q, arrays[k])
        if arrays[k] == _A_ARGS:
            if len(own) == 0:  # one number
                own.append(1)
            var rest = List[Int]()
            for i in range(1, len(own)):  # small-loop(the axes)
                rest.append(own[i])
            own = rest^
        while len(shape) < len(own):  # small-loop(the axes)
            shape.insert(0, 1)
        for i in range(len(own)):  # small-loop(the axes, the last first)
            var here = len(shape) - 1 - i
            var ext = own[len(own) - 1 - i]
            if ext != 1 and shape[here] != 1 and ext != shape[here]:
                raise Error("ValueError: " + where + ": the shapes of the limits and of args do not broadcast together")
            if shape[here] == 1:
                shape[here] = ext
        shapes.append(own^)
    for k in range(len(arrays)):  # small-loop(the arrays)
        ref own = shapes[k]
        var strides = List[Int](length=8, fill=0)
        var step = 1
        for i in range(len(own)):  # small-loop(the axes, the last first)
            var ext = own[len(own) - 1 - i]
            if ext != 1:
                strides[len(shape) - 1 - i] = step
            step *= ext
        var stack = 1
        if arrays[k] == _A_ARGS:
            var whole = _shape(q, _A_ARGS)
            stack = whole[0] if len(whole) > 0 else 1
        for s in range(stack):  # small-loop(the program's other inputs)
            sources.append(QuadSource(a[unsafe_offset=arrays[k]] + 8 * s * step, step, strides.copy()))


def _wide_there(address: Int, count: Int, word: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` numbers that lie at device `address` as float64 words there (lane w1318): the lent words themselves, or a float32
    array's (a session's tensor) widened, exactly, by one launch on the column's queue. `word`: the array's dtype word."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        if (word & ~DEVICE_ARRAY_BIT) == MEMBER_F32:
            return words_up[DType.uint64](_opt_ctx(), address, count, 1 | (1 << LENT_RECAST), 0)
        return device_view[DType.uint64](sequence_ctx(), address, count)


def _there_word(q: F5IntPtr, k: Int) -> Int:
    """The dtype word of array k of tanhsinh, nsum and fixed_quad (`_I_THERE`)."""
    return q[unsafe_offset=_I_THERE + (3 if k == _A_ARGS else k - _A_LOW)]


def _sources_there[WORDS: Int = -1](arrays: List[Int], a: F5IntPtr, q: F5IntPtr, mut sources: List[QuadSource], mut there: ElementsThere,
                                    mut wide: List[DeviceBuffer[DType.uint64]]) raises:
    """The sources `_broadcast` made of arrays that lie on the device, read there (lane w1318): each array's float64 words once, in
    `wide`, which outlives the run, and a source's part of them in `there.lent`. One bit test an array of a host call. `WORDS`:
    the int of array 0's dtype word, array k's k further (optimize/density_fn_entry.mojo); -1: `_there_word`'s places."""
    var s = 0
    for k in range(len(arrays)):  # small-loop(the arrays)
        var own = _shape(q, arrays[k])
        var stack = own[0] if arrays[k] == _A_ARGS and len(own) > 0 else 1
        var word: Int
        comptime if WORDS >= 0:
            word = q[unsafe_offset=WORDS + arrays[k]]
        else:
            word = _there_word(q, arrays[k])
        if on_device(word) and f5_count(own) > 0:
            var whole = _wide_there(a[unsafe_offset=arrays[k]], f5_count(own), word)
            for i in range(stack):  # small-loop(the program's other inputs)
                var count = sources[s + i].count
                sources[s + i].address = -2 - len(there.lent)
                there.lent.append(whole.create_sub_buffer[DType.uint64](i * count, count))
            wide.append(whole^)
        s += stack


def _success(status: List[Int], shape: List[Int]) -> ResultArray:
    var good = List[Int](capacity=len(status))
    for k in range(len(status)):  # PACK: one answer an element
        good.append(1 if status[k] == 0 else 0)
    return _ints("success", MEMBER_U8, good, shape.copy())


def _own_axes(own: List[Int], mut shape: List[Int], where: String) raises -> List[Int]:
    """The shape of a program's values broadcast with `shape`, the values' axes the last (preserve_shape): `shape` becomes the
    answer's, and the strides of the values' numbers along it."""
    while len(shape) < len(own):  # small-loop(the axes)
        shape.insert(0, 1)
    var strides = List[Int](length=8, fill=0)
    var step = 1
    for i in range(len(own)):  # small-loop(the axes, the last first)
        var here = len(shape) - 1 - i
        var ext = own[len(own) - 1 - i]
        if ext != 1 and shape[here] != 1 and ext != shape[here]:
            raise Error("ValueError: " + where + ": the shapes of the limits, of args and of the program's values do not "
                        + "broadcast together")
        if ext != 1:
            shape[here] = ext
            strides[here] = step
        step *= ext
    return strides^


def _answers_there(mut kept: LentAnswers, mut there: ElementsThere, series: Bool, shape: List[Int], count: Int) raises -> List[Int]:
    """The RESULT's own device words of tanhsinh's or nsum's answers, each at its place among the fields (`success` is the one
    host field), and `there.answers`, the runs' view of them; the addresses of the value and of its error."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
    else:
        var names: List[String] = ["integral", "error", "status", "nfev", "maxlevel"]
        # the order the fields are made in (their places among names), and the host fields before each
        var order: List[Int] = [2, 0, 1, 4, 3]
        if series:
            names[0] = String("sum")
            order = [0, 1, 2, 3]
        var at = List[Int](length=5, fill=0)
        for k in range(len(order)):  # small-loop(the answers)
            var e = order[k]
            var before = (1 if e == 3 else 0) if series else 1
            at[e] = kept.make(names[e].copy(), MEMBER_F64 if e < 2 else MEMBER_I32, shape, (8 if e < 2 else 4) * count, before)
        var ctx = sequence_ctx()
        for e in range(4 if series else 5):  # small-loop(the answers)
            there.answers.append(device_view[DType.uint64](ctx, at[e], count if e < 2 else (count + 1) // 2))
        return at^


def _elementwise[C: QuadColumn](series: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """scipy's `tanhsinh` and `nsum`. 73 log; tanhsinh: 75 preserve_shape."""
    var where = _where("nsum" if series else "tanhsinh")
    var log = q[unsafe_offset=_I_LOG] != 0
    var picks = not series and q[unsafe_offset=_I_WORD] != 0
    if a[unsafe_offset=_A_LOW] == 0 or a[unsafe_offset=_A_HIGH] == 0:
        raise Error("TypeError: " + where + ": a and b are required")
    var arrays: List[Int] = [_A_LOW, _A_HIGH]
    if series and a[unsafe_offset=_A_STEP] != 0:
        arrays.append(_A_STEP)
    if a[unsafe_offset=_A_ARGS] != 0:
        arrays.append(_A_ARGS)
    var shape = List[Int]()
    var sources = List[QuadSource]()
    _broadcast(arrays, a, q, where, shape, sources)
    var there = ElementsThere()  # lane w1318: what of the call lies on the device
    var wide = List[DeviceBuffer[DType.uint64]]()
    _sources_there(arrays, a, q, sources, there, wide)
    if series and a[unsafe_offset=_A_STEP] == 0:  # scipy's step, 1
        sources.insert(2, QuadSource(0, 1, List[Int](length=8, fill=0)))
    var fields_count = 3 if series else 2
    var plans = List[UInt64]()
    var program = _program[True](q[unsafe_offset=_I_FUN], "f", where, 1, len(sources) - fields_count, not picks, "x and args' numbers", plans)
    if picks:  # an element of the answer is one of the program's values between its own limits
        var before = len(shape)
        var strides = _own_axes(_value_shape(plans, program), shape, where)
        var moved = len(shape) - before
        for s in range(len(sources)):  # small-loop(the arrays): their strides, counted from the first axis
            for k in range(7, -1, -1):  # small-loop(the axes)
                sources[s].strides[k] = sources[s].strides[k - moved] if k >= moved else 0
        sources.append(QuadSource(QUAD_COUNTING, program.outputs, strides^))
    var count = f5_count(shape)
    if count < 1:
        raise Error("ValueError: " + where + ": the limits are empty")
    var atol = -_INF * 2.0 if log else Float64(0.0)
    var rtol = (0.5 if series else 0.75) * QUAD_EPS_LOG if log else quad_default_rtol(0.5 if series else 0.75)
    var limit = q[unsafe_offset=_I_LIMIT]
    if series:
        var options = opt_options(a, q)
        var seen = 0
        var k = options.find("atol", seen)
        if k >= 0:
            atol = options.values[k]
        k = options.find("rtol", seen)
        if k >= 0:
            rtol = options.values[k]
        if seen != len(options.keys):
            raise Error("ValueError: " + where + ": tolerances takes atol and rtol, got " + options.keys_text())
        if log and not (atol <= _INF and rtol <= _INF):
            raise Error("ValueError: `atol`, and `rtol` may not be positive infinity.")
        if not log and not (atol >= 0.0 and atol <= _INF and rtol >= 0.0 and rtol <= _INF):
            raise Error("ValueError: `atol`, and `rtol` must be non-negative and finite.")
        if limit < 0 or limit > _MOST:
            raise Error("ValueError: `maxterms` must be a non-negative integer.")
    else:
        if q[unsafe_offset=_I_ATOL_GIVEN] != 0:
            atol = f[unsafe_offset=2]
        if q[unsafe_offset=_I_RTOL_GIVEN] != 0:
            rtol = f[unsafe_offset=3]
        if log and not (atol <= _INF and rtol <= _INF):
            raise Error("ValueError: `atol` and `rtol` may not be positive infinity.")
        if not log and not (atol >= 0.0 and atol <= _INF and rtol >= 0.0 and rtol <= _INF):
            raise Error("ValueError: `atol` and `rtol` must be non-negative and finite.")
        if q[unsafe_offset=_I_LIMIT_GIVEN] == 0:
            limit = 10
        if limit < 0 or q[unsafe_offset=_I_EXTRA] < 0:
            raise Error("ValueError: `maxfun`, `maxlevel`, and `minlevel` must be non-negative.")
        if limit > 22:  # 2^26 abscissas an integral
            raise Error("ValueError: " + where + ": maxlevel must be at most 22, got " + String(limit))
    var notices = List[String]()
    _shown[C.ASKS](rtol, "rtol", notices, -13.862943611198906 if log else PA_LEAST_TOL)  # (log 2^-20)
    var c = C(plans^)
    var fields = List[ResultArray]()
    # lane w1318: of a call that was lent an array on the device, or whose caller keeps the answers there (int _I_ANSWERS), every
    # number an element answers stays there; `success`, which says what the host read of each element to end the rounds, is a
    # host field. Not tanhsinh with log=True: whether its integrals are complex is the elements' to say (limits that fall)
    var kept = LentAnswers((len(wide) > 0 or q[unsafe_offset=_I_ANSWERS] != 0) and (series or not log))
    if kept.there:
        comptime if C.ASKS:
            there.raised = QA_ROUNDED_LOG if log else QA_ROUNDED
        var at = _answers_there(kept, there, series, shape, count)
        var ends: ElementAnswer
        if series and log:
            ends = nsum_run[C, True](c, program, shape, sources, count, limit, atol, rtol, there)
        elif series:
            ends = nsum_run[C, False](c, program, shape, sources, count, limit, atol, rtol, there)
        elif picks:
            ends = tanhsinh_run[C, False, True](c, program, shape, sources, count, q[unsafe_offset=_I_EXTRA], limit, atol, rtol, there)
        else:
            ends = tanhsinh_run[C, False, False](c, program, shape, sources, count, q[unsafe_offset=_I_EXTRA], limit, atol, rtol, there)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = sequence_ctx()
            device_answer_end(ctx, at[0], count, MEMBER_F64, False)
            device_answer_end(ctx, at[1], count, MEMBER_F64)
        _ = len(there.answers)  # (views of the answers' words, and the widened arrays: the runs' last wait is above)
        _ = len(wide)
        fields.append(_success(ends.status, shape))
        kept.give_into(fields)
        _mint(fields^, notices, result)
        return c.ran()
    var r: ElementAnswer
    if series:
        if log:
            r = nsum_run[C, True](c, program, shape, sources, count, limit, atol, rtol, there)
        else:
            r = nsum_run[C, False](c, program, shape, sources, count, limit, atol, rtol, there)
        _stated[C.ASKS](r.error, r.value, log)
        fields.append(_array("sum", r.value, shape.copy()))
        fields.append(_array("error", r.error, shape.copy()))
        fields.append(_ints("status", MEMBER_I32, r.status, shape.copy()))
        fields.append(_success(r.status, shape))
        fields.append(_ints("nfev", MEMBER_I32, r.nfev, shape.copy()))
    else:
        var least = q[unsafe_offset=_I_EXTRA]
        if log and picks:
            r = tanhsinh_run[C, True, True](c, program, shape, sources, count, least, limit, atol, rtol, there)
        elif log:
            r = tanhsinh_run[C, True, False](c, program, shape, sources, count, least, limit, atol, rtol, there)
        elif picks:
            r = tanhsinh_run[C, False, True](c, program, shape, sources, count, least, limit, atol, rtol, there)
        else:
            r = tanhsinh_run[C, False, False](c, program, shape, sources, count, least, limit, atol, rtol, there)
        _stated[C.ASKS](r.error, r.value, log)
        fields.append(_success(r.status, shape))
        fields.append(_ints("status", MEMBER_I32, r.status, shape.copy()))
        if log and r.turned:  # the logarithm of a negative integral: pi i more, as scipy's
            fields.append(_turned("integral", r.value, r.angle, shape.copy()))
        else:
            fields.append(_array("integral", r.value, shape.copy()))
        fields.append(_array("error", r.error, shape.copy()))
        fields.append(_ints("maxlevel", MEMBER_I32, r.levels, shape.copy()))
        fields.append(_ints("nfev", MEMBER_I32, r.nfev, shape.copy()))
    _ = len(wide)  # (tanhsinh with log=True: arrays on the device, read by the run's copies until its last wait)
    _mint(fields^, notices, result)
    return c.ran()


# ---------------------------------------------------------------- qmc_quad


def _qmc_quad[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """scipy's `qmc_quad`: the mean of n_estimates integrals by n_points points each of independently scrambled
    sequences, and its standard error."""
    var where = _where("qmc_quad")
    var log = q[unsafe_offset=_I_LOG] != 0  # lane w787: the program answers the integrand's logarithm
    var low = List[Float64]()
    var high = List[Float64]()
    _box(a, q, low, high, where)
    var d = len(low)
    var plans = List[UInt64]()
    var program = _program[True](q[unsafe_offset=_I_FUN], "func", where, d, 0, True, "x's numbers", plans)
    var n = q[unsafe_offset=_I_LIMIT]
    var estimates = q[unsafe_offset=_I_EXTRA]
    if n < 1 or n > _MOST or estimates < 1 or estimates > 1048576 or n * d > _MOST:
        raise Error("ValueError: " + where + ": n_points and n_estimates must be positive integers (n_points times the "
                    + "variables at most " + String(_MOST) + ", n_estimates at most 1048576), got " + String(n) + " and "
                    + String(estimates))
    var notices = List[String]()
    var fields = List[ResultArray]()
    var sign = Float64(1.0)
    var volume = Float64(1.0)
    var empty = False
    for i in range(d):  # small-loop(the variables)
        if abs(low[i]) > _INF or abs(high[i]) > _INF:
            raise Error("ValueError: " + where + ": a and b must be finite")
        empty = empty or low[i] == high[i]
        if high[i] < low[i]:
            sign = -sign
            var held = low[i]
            low[i] = high[i]
            high[i] = held
        volume = qp_mul(volume, high[i] - low[i])
    var state = 0
    var bits = 30
    if q[unsafe_offset=_I_ENDS] != 0:
        var entry = member_state_find(q[unsafe_offset=_I_ENDS])
        ref record = entry[].record
        if (record.name != "Halton" and record.name != "Sobol" and record.name != "LatinHypercube"
                and record.name != "PoissonDisk"):
            raise Error("TypeError: `qrng` must be an instance of scipy.stats.qmc.QMCEngine.")
        if Int(record.words[1]) != d:
            raise Error("ValueError: `qrng` must be initialized with dimensionality equal to the number of variables in "
                        + "`a`, i.e., `qrng.random().shape[-1]` must equal `a.shape[0]`.")
        state = entry[].state
        if record.name == "Sobol":
            bits = Int(record.words[QMC_W_BITS])
    var c = C(plans^)
    if empty:
        notices.append("A lower limit was equal to an upper limit, so the value of the integral is zero by definition.")
        fields.append(_number("integral", -dv(D64_INF) if log else 0.0))
        fields.append(_number("standard_error", 0.0))  # (scipy's, with log too)
        _mint(fields^, notices, result)
        return c.ran()
    var tables = List[QmcTable](capacity=estimates)
    var first = qmc_engine_tables(state, QMC_HALTON, d, bits, n, estimates, tables)
    if q[unsafe_offset=_I_ANSWERS] != 0 and qmc_there_fits(estimates, n, d):
        # lane w1318: for a session on a device that keeps the answers, their mean and its error are made there, by the operations
        # below in their order (optimize/quad_answer_cells.mojo `answer_qmc_unit`), of at most QUAD_RUN estimates held at once
        var from_at = qmc_there(c, program, low, high, tables, first, n, log, volume, sign < 0.0)
        var turned = log and sign < 0.0
        var kept = LentAnswers(True)
        _word_there(c, kept, "integral", MEMBER_C128 if turned else MEMBER_F64, List[Int](), from_at, 2 if turned else 1, 0)
        _word_there(c, kept, "standard_error", MEMBER_F64, List[Int](), from_at + 2, 1, 0)
        kept.give_into(fields)
        _mint(fields^, notices, result)
        return c.ran()
    var values = qmc_estimates(c, program, low, high, tables, first, n, log)
    var peak = Float64(0.0)
    if log:  # the largest estimate's logarithm is taken out, and put back into the two answers
        peak = values[0]
        for k in range(1, estimates):  # driver-loop: over the estimates
            peak = max(peak, values[k])
        if not (abs(peak) <= _INF):
            peak = 0.0
        for k in range(estimates):  # driver-loop: over the estimates
            values[k] = dv(dexp(dw(values[k] - peak)))
    var mean = Float64(0.0)
    for k in range(estimates):  # driver-loop: over the estimates
        values[k] = qp_mul(values[k], volume)
        mean += values[k]
    mean = mean / Float64(estimates)
    var spread = Float64(0.0)
    for k in range(estimates):  # driver-loop: over the estimates
        spread += qp_mul(values[k] - mean, values[k] - mean)
    # (one estimate has no spread: scipy's NaN)
    var error = dv(D64_NAN)
    if estimates > 1:
        error = dsqrt64(spread / Float64(estimates - 1) / Float64(estimates))
    if log:
        error = dv(dlog(dw(error))) + peak
        var whole: List[Float64] = [dv(dlog(dw(mean))) + peak, 3.141592653589793]
        # scipy: the logarithm of a negative integral (an odd number of limits given the other way) is complex
        fields.append(_complex("integral", whole) if sign < 0.0 else _number("integral", whole[0]))
        fields.append(_number("standard_error", error))
        _mint(fields^, notices, result)
        return c.ran()
    fields.append(_number("integral", mean * sign))
    fields.append(_number("standard_error", error))
    _mint(fields^, notices, result)
    return c.ran()


# ---------------------------------------------------------------- the rules themselves


def _roots_legendre[C: QuadColumn](q: F5IntPtr, result: Int) raises -> Int:
    """scipy.special's `roots_legendre`: the nodes and weights on the column, a node a unit."""
    var n = q[unsafe_offset=_I_LIMIT]
    if n < 1:
        raise Error("ValueError: n must be a positive integer.")
    _nodes(n, "n", "mojolearn.special.roots_legendre")
    var size = List[Int](length=1, fill=n)
    var c = C(List[UInt64]())
    legendre_rule(c, n)
    if q[unsafe_offset=_I_ANSWERS] != 0:  # a session on a device that keeps the answers: the rule stays there
        var kept = LentAnswers(True)
        var made = List[ResultArray]()
        _word_there(c, kept, "x", MEMBER_F64, size, 0, n, 0)
        _word_there(c, kept, "w", MEMBER_F64, size, n, n, 0)
        if q[unsafe_offset=_I_EXTRA] != 0:
            made.append(_number("mu", 2.0))
        kept.give_into(made)
        _mint(made^, List[String](), result)
        return c.ran()
    var x = f5_field("x", MEMBER_F64, size, False)
    var w = f5_field("w", MEMBER_F64, size, False)
    c.take_array(0, n, f5_addr(x))
    c.take_array(n, n, f5_addr(w))
    var fields = List[ResultArray]()
    fields.append(x^)
    fields.append(w^)
    if q[unsafe_offset=_I_EXTRA] != 0:
        fields.append(_number("mu", 2.0))
    _mint(fields^, List[String](), result)
    return c.ran()


def _newton_cotes(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """scipy's `newton_cotes`: an order, or N + 1 positions from 0 to N. A table of a few numbers, made on the host."""
    var where = _where("newton_cotes")
    var rn = List[Float64]()
    var equal = q[unsafe_offset=_I_EXTRA] != 0
    if q[unsafe_offset=_I_LIMIT_GIVEN] != 0:
        var n = q[unsafe_offset=_I_LIMIT]
        if n < 1 or n > 1000:
            raise Error("ValueError: " + where + ": the order must be in [1, 1000], got " + String(n))
        for k in range(n + 1):  # small-loop(the positions)
            rn.append(Float64(k))
        equal = True
    else:
        if a[unsafe_offset=_A_POSITIONS] == 0:
            raise Error("TypeError: " + where + ": rn is required")
        rn = _lent(a[unsafe_offset=_A_POSITIONS], q[unsafe_offset=_I_COUNT])
        if len(rn) < 2 or len(rn) > 1001:
            raise Error("ValueError: " + where + ": rn must hold 2 to 1001 sample positions, got " + String(len(rn)))
    var size = List[Int](length=1, fill=len(rn))
    var weights = List[Float64]()
    var error = newton_cotes_weights(rn^, equal, weights)
    var fields = List[ResultArray]()
    fields.append(_array("an", weights, size^))
    fields.append(_number("B", error))
    opt_ran_on_cpu(fields, "a rule's weights, a few numbers, are made one after the other")
    _mint(fields^, List[String](), result)


def _lebedev(q: F5IntPtr, result: Int) raises:
    """scipy's `lebedev_rule`: x (3, m) and w (m,), a table written out by its symmetries on the host."""
    var points = lebedev_points(q[unsafe_offset=_I_LIMIT])
    var m = len(points) // 4
    var x = List[Float64](capacity=3 * m)
    for axis in range(3):  # small-loop(the axes)
        for k in range(m):  # PACK: the rule's points
            x.append(points[4 * k + axis])
    var w = List[Float64](capacity=m)
    for k in range(m):  # PACK: the rule's weights
        w.append(points[4 * k + 3])
    var fields = List[ResultArray]()
    var shape: List[Int] = [3, m]
    fields.append(_array("x", x, shape^))
    fields.append(_array("w", w, List[Int](length=1, fill=m)))
    opt_ran_on_cpu(fields, "a rule's table is written out by its symmetries")
    _mint(fields^, List[String](), result)


# ---------------------------------------------------------------- solve_bvp


def _answers(program: QuadProgram, count: Int, name: String, what: String) raises:
    if program.outputs != count:
        raise Error("ValueError: " + _where("solve_bvp") + ": the program of " + name + " answers "
                    + String(program.outputs) + " values; it must answer " + String(count) + ", " + what)


def _solve_bvp[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """scipy's `solve_bvp` (optimize/bvp.mojo). The request: arrays 0 p, 1 S, 2 x, 3 y; handles 72 fun, 78 bc,
    79 fun_jac, 80 bc_jac; 74 max_nodes; floats 2 tol, 3 bc_tol (int 86: given)."""
    var where = _where("solve_bvp")
    if a[unsafe_offset=_A_LOW] == 0 or a[unsafe_offset=_A_HIGH] == 0:
        raise Error("TypeError: " + where + ": x and y are required")
    if len(_shape(q, _A_LOW)) != 1:
        raise Error("ValueError: `x` must be 1 dimensional.")
    var x = _numbers(a, q, _A_LOW)
    for i in range(len(x)):  # admission: the mesh
        if not (abs(x[i]) <= _INF):
            raise Error("ValueError: " + where + ": x must be finite")
        if i > 0 and not (x[i] > x[i - 1]):
            raise Error("ValueError: `x` must be strictly increasing.")
    var shape = _shape(q, _A_HIGH)
    if len(shape) != 2:
        raise Error("ValueError: `y` must be 2 dimensional.")
    if shape[1] != len(x):
        raise Error("ValueError: `y` is expected to have " + String(len(x)) + " columns, but actually has "
                    + String(shape[1]) + ".")
    if len(x) < 2 or shape[0] < 1:
        raise Error("ValueError: " + where + ": the mesh must hold two nodes or more, and y a row or more")
    var n = shape[0]
    var p = _numbers(a, q, _A_ARGS)
    if a[unsafe_offset=_A_ARGS] != 0 and len(_shape(q, _A_ARGS)) != 1:
        raise Error("ValueError: `p` must be 1 dimensional.")
    var k = len(p)
    var notices = List[String]()
    var tol = f[unsafe_offset=2]
    if not (tol >= BVP_LEAST_TOL):
        if tol != tol:
            raise Error("ValueError: " + where + ": tol must be a number, got NaN")
        tol = BVP_LEAST_TOL
        notices.append("`tol` is too low, setting to 2.22e-14")
    # (Newton's test holds a residual to a thirtieth of tol: optimize/bvp_cells.mojo BV_UNMET)
    _shown[C.ASKS](tol, "tol", notices, 32.0 * PA_LEAST_TOL)
    if q[unsafe_offset=_I_LIMIT] < 1 or q[unsafe_offset=_I_LIMIT] > _MOST:
        raise Error("ValueError: " + where + ": max_nodes must be at least 1, got " + String(q[unsafe_offset=_I_LIMIT]))
    var plans = List[UInt64]()
    var inputs = String("x, y's values and p's")
    var fun = _program[True](q[unsafe_offset=_I_FUN], "fun", where, 1, n + k, False, inputs, plans, q[unsafe_offset=_I_ENDS + 1] == 0)
    _answers(fun, n, "fun", "dy/dx")
    var both = String("y(a)'s, y(b)'s and p's values")
    var bc = _program[True](q[unsafe_offset=_I_ENDS], "bc", where, 0, 2 * n + k, False, both, plans, q[unsafe_offset=_I_ENDS + 2] == 0)
    _answers(bc, n + k, "bc", "one residual a value of y and of p")
    var problem = BvpProblem(fun, bc, n, k)
    if q[unsafe_offset=_I_ENDS + 1] != 0:
        problem.jac = _program[True](q[unsafe_offset=_I_ENDS + 1], "fun_jac", where, 1, n + k, False, inputs, plans)
        problem.has_jac = True
        _answers(problem.jac, n * (n + k), "fun_jac", "a row (df / dy, df / dp) a value of f")
    if q[unsafe_offset=_I_ENDS + 2] != 0:
        problem.bc_jac = _program[True](q[unsafe_offset=_I_ENDS + 2], "bc_jac", where, 0, 2 * n + k, False, both, plans)
        problem.has_bc_jac = True
        _answers(problem.bc_jac, (n + k) * (2 * n + k), "bc_jac", "a row (d / dy(a), d / dy(b), d / dp) a residual")
    if a[unsafe_offset=_A_POINTS] != 0:
        var own = _shape(q, _A_POINTS)
        if len(own) != 2 or own[0] != n or own[1] != n:
            raise Error("ValueError: `S` is expected to have shape (" + String(n) + ", " + String(n)
                        + "), but actually has " + f5_shape_text(own))
        problem.s = _numbers(a, q, _A_POINTS)
        for i in range(len(problem.s)):  # admission: S
            if not (abs(problem.s[i]) <= _INF):
                raise Error("ValueError: " + where + ": S must be finite")
    problem.tol = tol
    problem.bc_tol = f[unsafe_offset=3] if q[unsafe_offset=_I_RTOL_GIVEN] != 0 else tol
    _shown[C.ASKS](problem.bc_tol, "bc_tol", notices, 32.0 * PA_LEAST_TOL)
    problem.max_nodes = q[unsafe_offset=_I_LIMIT]
    var c = C(plans^)
    var r = bvp_run(c, problem^, x^, a[unsafe_offset=_A_HIGH], p)
    var m = len(r.x)
    var size: List[Int] = [n, m]
    var powers: List[Int] = [4, m - 1, n]
    var y = f5_field("y", MEMBER_F64, size, False)
    var slopes = f5_field("yp", MEMBER_F64, size, False)
    var spline = f5_field("sol.c", MEMBER_F64, powers, False)
    c.take_array(r.y, n * m, f5_addr(y))
    c.take_array(r.slopes, n * m, f5_addr(slopes))
    c.take_array(r.spline, 4 * (m - 1) * n, f5_addr(spline))
    var text = String("The algorithm converged to the desired accuracy.")
    if r.status == BVP_NODES:
        text = "The maximum number of mesh nodes is exceeded."
    elif r.status == BVP_SINGULAR:
        text = "A singular Jacobian encountered when solving the collocation system."
    elif r.status == BVP_ENDS:
        text = "The solver was unable to satisfy boundary conditions tolerance on iteration 10."
    var fields = List[ResultArray]()
    fields.append(spline^)
    fields.append(_array("sol.x", r.x, List[Int](length=1, fill=m)))
    if k > 0:
        fields.append(_array("p", r.p, List[Int](length=1, fill=k)))
    fields.append(_array("x", r.x, List[Int](length=1, fill=m)))
    fields.append(y^)
    fields.append(slopes^)
    fields.append(_array("rms_residuals", r.rms, List[Int](length=1, fill=m - 1)))
    fields.append(_integer("niter", r.niter))
    fields.append(_integer("status", r.status))
    fields.append(_text("message", text))
    fields.append(_ints("success", MEMBER_U8, List[Int](length=1, fill=1 if r.status == BVP_CONVERGED else 0),
                        List[Int]()))
    _mint(fields^, notices, result)
    return c.ran()


# ---------------------------------------------------------------- a piecewise polynomial


def _laid[C: QuadColumn](mut c: C, at: Int, address: Int, count: Int, word: Int, mut wide: List[DeviceBuffer[DType.uint64]]) raises:
    """The caller's `count` float64 numbers into the work words from `at`: a host array, or one on the device, copied there; a
    float32 one (lane w1281: a session's tensor) by way of its float64 words, which `wide` keeps to the call's wait. `word`: the
    array's dtype word."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if on_device(word):
            if count > 0 and (word & ~DEVICE_ARRAY_BIT) == MEMBER_F32:
                # (on the queue of the column's own copies: `QuadDevice` made without an asker)
                wide.append(words_up[DType.uint64](_opt_ctx(), address, count, 1 | (1 << LENT_RECAST), 0))
                c.put_device(at, wide[len(wide) - 1], count)
            elif count > 0:
                c.put_device(at, device_view[DType.uint64](sequence_ctx(), address, count), count)
            return
    c.put_array(at, address, count)


def _ppoly[C: QuadColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises -> Int:
    """scipy.interpolate's `PPoly(c, x)(xnew, nu, extrapolate)`, one value a unit. The request: arrays 1 xnew, 2 c, 3 x;
    74 nu; 75 extrapolate (0 False, 1 True or None, 2 'periodic'); 76 how many of the values' axes come before the
    points' in the answer; 77, 78 and 79 the dtype words of xnew, c and x (core/device_write.mojo `on_device`: lent on the device
    by a session, and the values stay there). A polynomial is linear in its coefficients, so complex128 ones are twice as many
    real curves: one axis more, the last, that holds the two parts. The breakpoints are checked where they lie."""
    var new_there = on_device(q[unsafe_offset=_I_LIMIT_GIVEN])
    var c_there = on_device(q[unsafe_offset=_I_ENDS])
    var where = String("mojolearn.interpolate.ppoly")
    if a[unsafe_offset=_A_POINTS] == 0 or a[unsafe_offset=_A_LOW] == 0 or a[unsafe_offset=_A_HIGH] == 0:
        raise Error("TypeError: " + where + ": c, x and xnew are required")
    var shape = _shape(q, _A_LOW)
    if len(shape) < 2:
        raise Error("ValueError: Coefficients array must be at least 2-dimensional.")
    var rank = len(shape)
    var pairs = (q[unsafe_offset=_I_ENDS] & ~DEVICE_ARRAY_BIT) == MEMBER_C128
    if pairs:
        shape.append(2)
    var breaks = _shape(q, _A_HIGH)
    if len(breaks) != 1:
        raise Error("ValueError: x must be 1-dimensional")
    if breaks[0] < 2:
        raise Error("ValueError: at least 2 breakpoints are needed")
    if shape[0] == 0:
        raise Error("ValueError: polynomial must be at least of order 0")
    if shape[1] != breaks[0] - 1:
        raise Error("ValueError: number of coefficients != len(x)-1")
    var x_there = on_device(q[unsafe_offset=_I_BREAKS])
    if not x_there:
        var x = _numbers(a, q, _A_HIGH)
        for k in range(breaks[0]):  # admission: the breakpoints
            if not (abs(x[k]) <= _INF) or (k > 0 and not (x[k] > x[k - 1])):
                raise Error("ValueError: " + where + ": x must be finite and strictly increasing")
    var nu = q[unsafe_offset=_I_LIMIT]
    if nu < 0:
        raise Error("ValueError: Order of derivative cannot be negative")
    var values = 1
    for k in range(2, len(shape)):  # small-loop(the axes)
        values *= shape[k]
    var asked = _shape(q, _A_POINTS)
    var count = f5_count(asked)
    var size = count * values
    var axis = q[unsafe_offset=_I_RULE]  # (a negative one counts from the end of the data's axes: c's less the powers')
    if axis < 0:
        axis += rank - 1
    if axis < 0 or axis > rank - 2:
        raise Error("ValueError: axis=" + String(q[unsafe_offset=_I_RULE]) + " must be between 0 and " + String(rank - 2))
    var before = 1
    var turned = List[Int]()
    for k in range(2, 2 + axis):  # small-loop(the axes)
        before *= shape[k]
        turned.append(shape[k])
    turned.extend(asked^)
    asked = turned^
    for k in range(2 + axis, rank):  # small-loop(the axes)
        asked.append(shape[k])
    var dtype = MEMBER_C128 if pairs else MEMBER_F64
    if len(asked) > 8:
        raise Error("ValueError: " + where + ": the answer would have " + String(len(asked)) + " axes, at most 8")
    var held = shape[0] * shape[1] * values
    var x_at = held
    var new_at = held + breaks[0]
    var out_at = new_at + count
    var kept = LentAnswers((new_there or c_there or x_there) and size > 0)
    var fields = List[ResultArray]()
    var dst = 0
    if kept.there:
        dst = kept.make(String("y"), dtype, asked, 8 * size, 0)
    else:
        var y = f5_field("y", dtype, asked, False)
        dst = f5_addr(y)
        fields.append(y^)  # (the field's words do not move with it)
    var c = C(List[UInt64]())
    var end = out_at + (2 * size if before > 1 else size)
    var wide = List[DeviceBuffer[DType.uint64]]()  # float32 arrays on the device, as float64 words
    var runs = (breaks[0] + QUAD_RUN - 1) // QUAD_RUN if x_there else 0
    if size > 0 or x_there:
        c.room(0, end + runs)
        _laid(c, x_at, a[unsafe_offset=_A_HIGH], breaks[0], q[unsafe_offset=_I_BREAKS], wide)
    if x_there:  # (lane w1281) the same check where the breakpoints lie: one word a run comes home
        c.run[QC_RISING](runs, 0, 4 * QUAD_RUN, QuadArgs(x_at, breaks[0], end))
        var rises = c.take(end, runs)
        for r in range(runs):  # admission: the runs of breakpoints
            if rises[r] == 0:
                raise Error("ValueError: " + where + ": x must be finite and strictly increasing")
    if size > 0:
        _laid(c, 0, a[unsafe_offset=_A_LOW], held, q[unsafe_offset=_I_ENDS], wide)
        _laid(c, new_at, a[unsafe_offset=_A_POINTS], count, q[unsafe_offset=_I_LIMIT_GIVEN], wide)
        c.run[QC_PPOLY](size, 0, 8 * shape[0] + 60, QuadArgs(0, x_at, new_at, out_at, shape[0], shape[1], values,
                                                             min(nu, shape[0]), q[unsafe_offset=_I_WORD]))
        if before > 1:
            c.run[QC_AXIS](size, 0, 4, QuadArgs(out_at, out_at + size, 0, 0, count, before, values // before))
        var from_at = out_at + size if before > 1 else out_at
        if not kept.there:
            c.take_array(from_at, size, dst)
        else:
            comptime if not MEMBER_ROUTE_COLUMN_HOST:  # (`kept.make` has refused the call in a CPU library)
                var ctx = sequence_ctx()
                c.take_device(from_at, size, device_view[DType.uint64](ctx, dst, size))
                device_answer_end(ctx, dst, size, MEMBER_F64)
                kept.give_into(fields)
    _ = len(wide)  # (its words are read by the copies above, which are done)
    _mint(fields^, List[String](), result)
    return c.ran()


def _taylor[C: QuadColumn](q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    """scipy.interpolate's `approximate_taylor_polynomial(f, x, degree, scale, order)`: 72 f's handle, 74 degree, 75 order, 77
    whether it is given; floats x, scale. The program at the order + 1 Chebyshev points runs on the column; the polynomial
    through those few values, in powers of the distance from x, is a small table, on the host for every device."""
    var where = String("mojolearn.interpolate.approximate_taylor_polynomial")
    var degree = q[unsafe_offset=_I_LIMIT]
    var order = q[unsafe_offset=_I_WORD] if q[unsafe_offset=_I_LIMIT_GIVEN] != 0 else degree
    if degree < 0:
        raise Error("ValueError: " + where + ": degree must not be negative, got " + String(degree))
    if order < 0 or order > 512 or degree > 512:
        raise Error("ValueError: " + where + ": degree and order are at most 512, and order is not negative")
    if not (abs(f[unsafe_offset=0]) <= _INF) or not (abs(f[unsafe_offset=1]) <= _INF) or f[unsafe_offset=1] == 0.0:
        raise Error("ValueError: " + where + ": x and scale must be finite, scale not 0")
    var plans = List[UInt64]()
    var program = _program[True](q[unsafe_offset=_I_FUN], "f", where, 1, 0, True, "x", plans)
    var n = order + 1
    # n points that cluster at the ends, one of them x itself: cos(pi i / n) for an even n, both ends for an odd one
    var x = dw(f[unsafe_offset=0])
    var steps = List[UInt64](capacity=n)  # from x
    var inputs = List[UInt64](capacity=n)
    for i in range(n):  # small-loop(the points)
        var wave = dw(0.0)
        if n > 1:
            wave = dcospi(ddiv(dw(Float64(i)), dw(Float64(n if n % 2 == 0 else n - 1))))
        inputs.append(dadd(x, dmul(dw(f[unsafe_offset=1]), wave)))
        steps.append(dsub(inputs[i], x))
        if i > 0 and deq(steps[i], steps[i - 1]):
            raise Error("ValueError: " + where + ": scale is too small for x: two points of evaluation are one")
    var c = C(plans^)
    var d = quad_program_at(c, 0, program, inputs^)
    for j in range(1, n):  # small-loop(the divided differences)
        for back in range(n - j):
            var i = n - 1 - back
            d[i] = ddiv(dsub(d[i], d[i - 1]), dsub(steps[i], steps[i - j]))
    var powers = List[UInt64](length=max(n, degree + 1), fill=dw(0.0))  # the constant first
    powers[0] = d[n - 1]
    for made in range(1, n):  # small-loop(the points): times (t - its step), and the next difference
        var step = steps[n - 1 - made]
        for back in range(made):
            var p = made - back
            powers[p] = dsub(powers[p - 1], dmul(step, powers[p]))
        powers[0] = dsub(d[n - 1 - made], dmul(step, powers[0]))
    var coef = List[Float64](capacity=degree + 1)
    for p in range(degree + 1):  # PACK: the highest power first
        coef.append(dv(dcanon(powers[degree - p])))
    var fields = List[ResultArray]()
    fields.append(_array("coef", coef, List[Int](length=1, fill=degree + 1)))
    _mint(fields^, List[String](), result)
    return c.ran()


# ---------------------------------------------------------------- the entry


def _run[C: QuadColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises -> Int:
    if operation == INTEGRATE_FN_QUAD:
        return _quad[C](a, q, f, result)
    if operation == INTEGRATE_FN_DBLQUAD or operation == INTEGRATE_FN_TPLQUAD:
        return _multiple[C](2 if operation == INTEGRATE_FN_DBLQUAD else 3, a, q, f, result)
    if operation == INTEGRATE_FN_NQUAD:
        return _nquad[C](a, q, f, result)
    if operation == INTEGRATE_FN_QUAD_VEC:
        return _quad_vec[C](a, q, f, result)
    if operation == INTEGRATE_FN_CUBATURE:
        return _cubature[C](a, q, f, result)
    if operation == INTEGRATE_FN_FIXED_QUAD:
        return _fixed_quad[C](a, q, f, result)
    if operation == INTEGRATE_FN_TANHSINH or operation == INTEGRATE_FN_NSUM:
        return _elementwise[C](operation == INTEGRATE_FN_NSUM, a, q, f, result)
    if operation == INTEGRATE_FN_QMC_QUAD:
        return _qmc_quad[C](a, q, f, result)
    if operation == INTEGRATE_FN_SOLVE_BVP:
        return _solve_bvp[C](a, q, f, result)
    if operation == INTEGRATE_FN_PPOLY:
        return _ppoly[C](a, q, result)
    if operation == INTEGRATE_FN_TAYLOR:
        return _taylor[C](q, f, result)
    return _roots_legendre[C](q, result)


def _served[DEVICE: Bool](ran: Int) raises:
    """A call whose launches ran elsewhere than on the column asked for is refused (AGENTS.md part 2 "a GPU request is
    never silently served on the CPU"). One compare a call."""
    if ran != (QUAD_RAN_DEVICE if DEVICE else QUAD_RAN_HOST):
        raise Error(String("RuntimeError: a mojolearn.integrate function was asked to run on the ")
                    + ("GPU and ran on the CPU" if DEVICE else "CPU and ran on the GPU") + ": refused")


def integrate_fn_run[DEVICE: Bool](operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """One public function over the request's words; its RESULT handle into `result`."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation == INTEGRATE_FN_NEWTON_COTES:  # a rule's numbers: a small table on the host, no array of data involved
        _newton_cotes(a, q, result)
        return
    if operation == INTEGRATE_FN_LEBEDEV:
        _lebedev(q, result)
        return
    var asked = _calls_library(operation, q)
    comptime if DEVICE:
        if asked:
            _served[DEVICE](_run[QuadAskedDevice](operation, a, q, f, result))
        else:
            _served[DEVICE](_run[QuadDevice](operation, a, q, f, result))
    else:
        if asked:
            _served[DEVICE](_run[QuadAskedHost](operation, a, q, f, result))
        else:
            _served[DEVICE](_run[QuadHost](operation, a, q, f, result))


def _calls_library(operation: Int, q: F5IntPtr) raises -> Bool:
    """Whether a program of the call calls functions of the library: it then runs on the columns that replay it (optimize/quad_asked.mojo).
    Once a call; of a program that does not, one length word is read (optimize/points_asked_plan.mojo)."""
    if operation == INTEGRATE_FN_ROOTS_LEGENDRE or operation == INTEGRATE_FN_PPOLY:
        return False
    if points_asks(q[unsafe_offset=_I_FUN]):
        return True
    if (operation != INTEGRATE_FN_DBLQUAD and operation != INTEGRATE_FN_TPLQUAD and operation != INTEGRATE_FN_NQUAD
            and operation != INTEGRATE_FN_SOLVE_BVP):
        return False
    # (int 81 is a program of tplquad's alone; nquad has one there, the ranges)
    var last = 4 if operation == INTEGRATE_FN_TPLQUAD else (1 if operation == INTEGRATE_FN_NQUAD else (2 if operation == INTEGRATE_FN_DBLQUAD else 3))
    for k in range(last):  # small-loop(the limits' programs, or solve_bvp's bc and derivatives)
        if points_asks(q[unsafe_offset=_I_ENDS + k]):
            return True
    return False


def integrate_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.integrate.functions.v1" on the column DEVICE names (module note)."""
    try:
        if (na != INTEGRATE_FN_ADDRESSES or np != INTEGRATE_FN_INTS or nf != INTEGRATE_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: mojolearn integrate entry: the request layout differs")
        if operation < 0 or operation >= INTEGRATE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn integrate entry: unknown operation " + String(operation))
        integrate_fn_run[DEVICE](operation, aa, pp, ff, result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
