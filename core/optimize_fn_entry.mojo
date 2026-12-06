# SPDX-License-Identifier: Apache-2.0
"""THE OPTIMIZE FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences", 5.3 user callables): the work bindings/optimize_door.mojo does between its UNPACK and the
table "mojolearn.optimize.v1" for solve_qp, linprog and minimize, and its PACK into the result objects (QPResult with
its QPInfo, OptimizeResult), as typed Mojo the generic C function call reaches through core/function_rows_f5.mojo.
Python-free. The door's core bodies are CALLED (optimize/opt_run.mojo: the info rows, statuses and messages;
optimize/usermodel_objective.mojo and usermodel/lower.mojo `um_lower_file`: a user objective's plan; the batch rule
core/opt_batch_run.mojo, moved out of the door with its words); the rest of the door's sequence (bindings/
optimize_door.mojo:301-1202: the settings' refusals, the bounds, the options dicts, SLSQP's constraint block, the
dual PACK) is here with its words, and THE PYTHON PASS switches the door to this file's `optimize_fn_run` and
deletes its copy.

OPERATIONS: the door's OPT_DOOR_* codes: 1 solve_qp, 2 linprog, 3 minimize.

THE C FORM (core/schema/functions/optimize.json): every array carries its leading batch axis (extent 1: the
argument the door shares by the batch); a user objective (Python's UserObjective) is `fun` given as the TEXT path of
a saved mojolearn.ops program (spec 5.3: a program value; any text other than the four built-in names); minimize's
`args` is one block per problem: A's words then b's (logistic: then alpha), (B, words); `constraints` is (k, n + 2):
each row its type (0 'eq', 1 'ineq'), A's row, b; a bound pair's NaN is Python's None; `options` is a dict value
(numbers) whose keys the call lends as one TEXT joined by chr(31) (SHARED NEED S10). Result objects are RESULT
handles: QPResult's x, y and its info's fields; OptimizeResult's x, fun, status, success (int32), nit, nfev, jac,
slack, con, ineqlin / eqlin marginals (their residuals are slack and con). Text fields (status words, message) are
the int codes' fixed tables (optimize/opt_run.mojo), owed as TEXT outputs (SHARED NEED S8). linprog's values are
float64 for both methods (PDLP's float32 words widened exactly).

THE REQUEST (descriptor; all words borrowed for the call): see the slot constants below.

CARE: once per call: the door's checks; the l <= u admission and the dual PACK split over the problems (the door's
two loops, run across the host's workers); one table call. Nothing per element beyond the door's work, except two
C-form copies paid only by the callers that ask for them: a batched minimize `args` block split into A and b, and
linprog's float64 words narrowed to float32 for PDLP (member_convert, parallel). State: none."""
from std.memory import unsafe_memcpy, bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.host_parallel import host_parallelize
from core.member_abi import MEMBER_F32, MEMBER_F64
from core.member_convert import member_convert
from core.member_schema_text import schema_float_repr
from core.fn_f5_shared import f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr
from core.opt_batch_run import (
    OptCallBatch, opt_batched, opt_tail, opt_check_dim, opt_positive, opt_nonneg, opt_lead_shape,
)
from optimize.words import (
    OPT_OP_QP, OPT_OP_PDLP, OPT_OP_SIMPLEX, OPT_OP_MINIMIZE, QI_LEN, LI_LEN, MI_LEN, MIN_LBFGS, MIN_NELDER_MEAD,
    MIN_SLSQP, OBJ_ROSENBROCK, OBJ_QUADRATIC, OBJ_LEAST_SQUARES, OBJ_LOGISTIC,
)
from optimize.usermodel_objective import OBJ_USER, user_variables, user_scratch
from optimize.opt_run import opt_qp_info_row, opt_lp_info_row, opt_lp_success, opt_min_info_row
from usermodel.lower import um_lower_file

comptime OPTIMIZE_FN_ABI = "mojolearn.optimize.functions.v1"
comptime OPTIMIZE_FN_OPERATION_COUNT = 4
comptime OPTIMIZE_FN_ADDRESSES = 19
comptime OPTIMIZE_FN_INTS = 30
comptime OPTIMIZE_FN_FLOATS = 8
comptime OPTIMIZE_FN_OPERATIONS = "1 solve_qp -;2 linprog -;3 minimize -"

comptime _A_OPT_VALUES = 6
comptime _A_OPT_KEYS = 7
comptime _A_FUN = 8
comptime _A_TABLE = 9
comptime _A_OUT = 10
comptime _I_MAX_ITER = 18
comptime _I_SCALING = 19
comptime _I_ADAPTIVE = 20
comptime _I_INTERVAL = 21
comptime _I_CHECK = 22
comptime _I_POLISH = 23
comptime _I_VERBOSE = 24
comptime _I_METHOD = 25
comptime _I_INTEGRALITY = 26
comptime _I_OPT_COUNT = 27
comptime _I_OPT_KEYS = 28
comptime _I_FUN = 29
#: The bodies index with 32-bit plan words (the door's OPT_MAX_WORD).
comptime _MAX_WORD = 2147483647
comptime _UNIT_SEPARATOR = 31
#: An absent integrality (None packs this; any given int is >= 0 or refused)
comptime _NONE = -9223372036854775808


def _where(name: String) -> String:
    return "mojolearn.optimize." + name


@always_inline
def _inf32() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def _inf64() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


def _axes(q: F5IntPtr, slot: Int, rank: Int) -> List[Int]:
    """Array `slot`'s C shape (its leading batch axis first) as the door's shape: opt_lead_shape."""
    var rest = List[Int]()
    for k in range(1, rank):  # small-loop(at most two axes past the batch)
        rest.append(q[3 * slot + k])
    return opt_lead_shape(q[3 * slot], rest^)


def _empty(q: F5IntPtr, slot: Int, rank: Int, what: String, where: String) raises:
    """The door's `_opt_admit` emptiness refusal."""
    var count = 1
    for k in range(rank):  # small-loop(at most three axes)
        count *= q[3 * slot + k]
    if count == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty")


# ---------------------------------------------------------------- the options dicts (lent: keys + numbers)


struct _Options(Movable):
    var keys: List[String]
    var values: List[Float64]
    var given: Bool

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[Float64]()
        self.given = False

    def find(self, key: String, mut seen: Int) -> Int:
        """The index of `key` (counted in `seen`), or -1: the door's `_opt_key`."""
        for k in range(len(self.keys)):  # small-loop(the caller's option keys)
            if self.keys[k] == key:
                seen += 1
                return k
        return -1

    def repr(self) -> String:
        """The dict as Python prints it (its values as floats: the C value holds numbers). Refusals only."""
        var text = String("{")
        for k in range(len(self.keys)):  # small-loop(the caller's option keys, refusal only)
            text += (", " if k > 0 else "") + "'" + self.keys[k] + "': " + schema_float_repr(self.values[k])
        return text + "}"


def _options(a: F5IntPtr, q: F5IntPtr) raises -> _Options:
    var o = _Options()
    var count = q[_I_OPT_COUNT]
    if a[_A_OPT_VALUES] == 0 and q[_I_OPT_KEYS] == 0:
        return o^
    o.given = True
    var text = f5_lent_text(a[_A_OPT_KEYS], q[_I_OPT_KEYS])
    var bytes = text.as_bytes()
    var start = 0
    if len(bytes) > 0:
        for k in range(len(bytes)):  # small-loop(the caller's option keys, a few bytes)
            if Int(bytes[k]) == _UNIT_SEPARATOR:
                o.keys.append(String(text[byte=start:k]))
                start = k + 1
        o.keys.append(String(text[byte=start:len(bytes)]))
    if len(o.keys) != count:
        raise Error("RuntimeError: mojolearn core: an options dict lent " + String(len(o.keys)) + " keys and "
                    + String(count) + " values")
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[_A_OPT_VALUES])
    for k in range(count):  # small-loop(the caller's option values)
        o.values.append(src[k])
    return o^


def _opt_int(v: Float64, what: String, where: String) raises -> Int:
    """The door's `_opt_int` over a C number: a fraction is not an int."""
    if not (v == v) or Float64(Int(v)) != v:
        raise Error("TypeError: " + where + ": " + what + " must be an int, got float")
    return Int(v)


# ---------------------------------------------------------------- solve_qp


def _qp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall) raises:
    """The door's `_opt_qp`, in its order: the settings, then P, q, A, l, u."""
    var where = _where("solve_qp")
    var rho = f[0]
    var sigma = f[1]
    var alpha = f[2]
    var eps_abs = f[3]
    var eps_rel = f[4]
    var eps_pinf = f[5]
    var eps_dinf = f[6]
    var tol = f[7]
    var max_iter = q[_I_MAX_ITER]
    var scaling = q[_I_SCALING]
    var adaptive = q[_I_ADAPTIVE] != 0
    var interval = q[_I_INTERVAL]
    var check = q[_I_CHECK]
    opt_positive(rho, "rho", where)
    opt_positive(sigma, "sigma", where)
    if not (alpha > Float64(0) and alpha < Float64(2)):
        raise Error("ValueError: " + where + ": alpha must be in (0, 2), got " + String(alpha))
    opt_nonneg(eps_abs, "eps_abs", where)
    opt_nonneg(eps_rel, "eps_rel", where)
    if eps_abs == Float64(0) and eps_rel == Float64(0):
        raise Error("ValueError: " + where + ": eps_abs and eps_rel cannot both be zero")
    opt_nonneg(eps_pinf, "eps_prim_inf", where)
    opt_nonneg(eps_dinf, "eps_dual_inf", where)
    if max_iter < 1 or max_iter > 16777216:
        raise Error("ValueError: " + where + ": max_iter must be in [1, 16777216], got " + String(max_iter))
    if scaling < 0 or scaling > 100:
        raise Error("ValueError: " + where + ": scaling must be in [0, 100], got " + String(scaling))
    if interval < 1:
        raise Error("ValueError: " + where + ": adaptive_rho_interval must be a positive count of iterations, got "
                    + String(interval) + " (OSQP's 0 chooses it from the setup time; here the schedule never reads"
                    + " a clock: give a count, default 25)")
    if not (tol >= Float64(1)):
        raise Error("ValueError: " + where + ": adaptive_rho_tolerance must be at least 1, got " + String(tol))
    if check < 0:
        raise Error("ValueError: " + where + ": check_termination must be nonnegative, got " + String(check))
    if q[_I_POLISH] != 0:
        raise Error("NotImplementedError: " + where + ": polish=True is not available; the ADMM solution is "
                    + "returned unpolished (osqp's default polish=False)")
    if q[_I_VERBOSE] != 0:
        raise Error("NotImplementedError: " + where + ": verbose=True is not available; the result's info "
                    + "attribute holds what osqp prints")
    var batch = OptCallBatch()
    _empty(q, 0, 3, "P", where)
    _empty(q, 1, 2, "q", where)
    var P = _axes(q, 0, 3)
    var qs = _axes(q, 1, 2)
    var bP = opt_batched(P, 2, batch, "P", where)
    var bq = opt_batched(qs, 1, batch, "q", where)
    var n = opt_tail(qs, 0, bq)
    opt_check_dim(opt_tail(P, 0, bP), n, "P's rows", where)
    opt_check_dim(opt_tail(P, 1, bP), n, "P's columns", where)
    var has_a = a[2] != 0
    if not has_a and (a[3] != 0 or a[4] != 0):
        raise Error("ValueError: " + where + ": l and u need A")
    var stub = List[Float32](length=1, fill=Float32(0))
    var m = 0
    var bA = False
    var bl = False
    var bu = False
    var A_addr = a[2] if has_a else Int(stub.unsafe_ptr())
    var l_addr = a[3] if a[3] != 0 else Int(stub.unsafe_ptr())
    var u_addr = a[4] if a[4] != 0 else Int(stub.unsafe_ptr())
    var fill_lo = List[Float32]()
    var fill_hi = List[Float32]()
    if has_a:
        _empty(q, 2, 3, "A", where)
        var A = _axes(q, 2, 3)
        bA = opt_batched(A, 2, batch, "A", where)
        m = opt_tail(A, 0, bA)
        opt_check_dim(opt_tail(A, 1, bA), n, "A's columns", where)
        if a[3] == 0:
            fill_lo = List[Float32](length=max(m, 1), fill=-_inf32())
            l_addr = Int(fill_lo.unsafe_ptr())
        else:
            _empty(q, 3, 2, "l", where)
            var l = _axes(q, 3, 2)
            bl = opt_batched(l, 1, batch, "l", where)
            opt_check_dim(opt_tail(l, 0, bl), m, "l", where)
        if a[4] == 0:
            fill_hi = List[Float32](length=max(m, 1), fill=_inf32())
            u_addr = Int(fill_hi.unsafe_ptr())
        else:
            _empty(q, 4, 2, "u", where)
            var u = _axes(q, 4, 2)
            bu = opt_batched(u, 1, batch, "u", where)
            opt_check_dim(opt_tail(u, 0, bu), m, "u", where)
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    if m > 0:
        _check_bounds(l_addr, u_addr, m if bl else 0, m if bu else 0, B, m, where)
    var ints: List[Int] = [n, m, B, max_iter, check, scaling, 1 if adaptive else 0, interval, n * n if bP else 0,
                           n if bq else 0, m * n if bA else 0, m if bl else 0, m if bu else 0]
    if B * max(n * n, m * n) > _MAX_WORD and (bP or bA):
        raise Error("ValueError: " + where + ": the batch's matrices hold more than " + String(_MAX_WORD)
                    + " words; split the batch")
    var floats: List[Float64] = [rho, sigma, alpha, eps_abs, eps_rel, eps_pinf, eps_dinf, tol]
    var info = List[Float32](length=B * QI_LEN, fill=Float32(0))
    var x_addr = a[_A_OUT]
    var y_addr = a[_A_OUT + 1] if m > 0 else x_addr
    _ = native_descriptor_call(table, OPT_OP_QP, [a[0], a[1], A_addr, l_addr, u_addr, x_addr, y_addr,
                                                  Int(info.unsafe_ptr())], ints, floats)
    # PACK: QPInfo's fields, one row per problem (the door's rows: opt_qp_info_row)
    var at = Int(info.unsafe_ptr())
    for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
        _ = opt_qp_info_row(at, t, a[_A_OUT + 2], a[_A_OUT + 3], a[_A_OUT + 4], a[_A_OUT + 5], a[_A_OUT + 6],
                            a[_A_OUT + 7])
    _ = len(info)
    _ = len(stub)
    _ = len(fill_lo)
    _ = len(fill_hi)


def _check_bounds(l_addr: Int, u_addr: Int, sl: Int, su: Int, B: Int, m: Int, where: String) raises:
    """osqp's data check, l <= u row by row (a NaN bound is refused with it), in the door's words for the FIRST
    failing (problem, row); the problems are scanned across the host's workers (the door's driver loop, split)."""
    var first = List[Int](length=B, fill=-1)
    var fa = Int(first.unsafe_ptr())

    def _scan(t: Int) {imm l_addr, imm u_addr, imm sl, imm su, imm m, imm fa}:
        var lp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=l_addr)
        var up = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=u_addr)
        var out = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=fa)
        for i in range(m):  # admission: the rows of one problem
            if not (lp[t * sl + i] <= up[t * su + i]):
                out[t] = i
                return

    host_parallelize(_scan, B)
    for t in range(B):  # small-loop(one word per problem: the first failing one)
        if first[t] >= 0:
            raise Error("ValueError: " + where + ": lower bound must be lower than or equal to upper bound (row "
                        + String(first[t]) + " of problem " + String(t) + ")")
    _ = len(first)


# ---------------------------------------------------------------- linprog


struct _LpOptions(Movable):
    var maxiter: Int
    var tol: Float64
    var eps_abs: Float64
    var eps_rel: Float64
    var scaling: Int
    var check: Int
    var step: Float64
    var suff: Float64
    var nec: Float64
    var art: Float64
    var smooth: Float64

    def __init__(out self, simplex: Bool):
        """The door's `LpOptions` defaults."""
        self.maxiter = 5000 if simplex else 20000
        self.tol = Float64(1e-9)
        self.eps_abs = Float64(1e-4)
        self.eps_rel = Float64(1e-4)
        self.scaling = 10
        self.check = 64
        self.step = Float64(0.9)
        self.suff = Float64(0.2)
        self.nec = Float64(0.8)
        self.art = Float64(0.36)
        self.smooth = Float64(0.5)


def _lp_options(v: _Options, simplex: Bool, where: String) raises -> _LpOptions:
    """The door's `_lp_options` over the lent dict, its keys, refusals and ranges."""
    var o = _LpOptions(simplex)
    if not v.given:
        return o^
    var seen = 0
    var k = v.find("maxiter", seen)
    if k >= 0:
        o.maxiter = _opt_int(v.values[k], "options['maxiter']", where)
    k = v.find("disp", seen)
    if k >= 0 and v.values[k] != 0.0:
        raise Error("NotImplementedError: " + where + ": options['disp']=True is not available")
    if simplex:
        k = v.find("tol", seen)
        if k >= 0:
            o.tol = v.values[k]
        k = v.find("presolve", seen)
        if k >= 0 and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['presolve']=True is not available; the "
                        + "simplex method solves the problem as given")
        k = v.find("bland", seen)
        if k >= 0 and v.values[k] == 0.0:
            raise Error("NotImplementedError: " + where + ": options['bland']=False is not available; the pivot "
                        + "rule is Bland's (the rule that makes the vertex the same on every machine)")
    else:
        k = v.find("eps_optimal_absolute", seen)
        if k >= 0:
            o.eps_abs = v.values[k]
        k = v.find("eps_optimal_relative", seen)
        if k >= 0:
            o.eps_rel = v.values[k]
        k = v.find("l_inf_ruiz_iterations", seen)
        if k >= 0:
            o.scaling = _opt_int(v.values[k], "options['l_inf_ruiz_iterations']", where)
        k = v.find("major_iteration_frequency", seen)
        if k >= 0:
            o.check = _opt_int(v.values[k], "options['major_iteration_frequency']", where)
        k = v.find("step_size_factor", seen)
        if k >= 0:
            o.step = v.values[k]
        k = v.find("sufficient_reduction_for_restart", seen)
        if k >= 0:
            o.suff = v.values[k]
        k = v.find("necessary_reduction_for_restart", seen)
        if k >= 0:
            o.nec = v.values[k]
        k = v.find("artificial_restart_threshold", seen)
        if k >= 0:
            o.art = v.values[k]
        k = v.find("primal_weight_update_smoothing", seen)
        if k >= 0:
            o.smooth = v.values[k]
    if seen != len(v.keys):
        raise Error("ValueError: " + where + ": unknown key in options " + v.repr() + " for method '"
                    + (String("simplex") if simplex else String("pdlp")) + "'")
    if o.maxiter < 0 or o.maxiter > 16777216:
        raise Error("ValueError: " + where + ": options['maxiter'] must be in [0, 16777216], got " + String(o.maxiter))
    opt_positive(o.tol, "options['tol']", where)
    opt_nonneg(o.eps_abs, "options['eps_optimal_absolute']", where)
    opt_nonneg(o.eps_rel, "options['eps_optimal_relative']", where)
    if o.scaling < 0 or o.scaling > 100:
        raise Error("ValueError: " + where + ": options['l_inf_ruiz_iterations'] must be in [0, 100]")
    if o.check < 1:
        raise Error("ValueError: " + where + ": options['major_iteration_frequency'] must be at least 1")
    if not (o.step > Float64(0) and o.step < Float64(1)):
        raise Error("ValueError: " + where + ": options['step_size_factor'] must be in (0, 1), got " + String(o.step))
    if not (o.suff > Float64(0) and o.suff <= o.nec and o.nec < Float64(1)):
        raise Error("ValueError: " + where + ": the restart reductions need 0 < sufficient <= necessary < 1")
    if not (o.art > Float64(0) and o.art <= Float64(1)):
        raise Error("ValueError: " + where + ": options['artificial_restart_threshold'] must be in (0, 1]")
    if not (o.smooth >= Float64(0) and o.smooth <= Float64(1)):
        raise Error("ValueError: " + where + ": options['primal_weight_update_smoothing'] must be in [0, 1]")
    return o^


def _lp_bounds(a: F5IntPtr, q: F5IntPtr, n: Int, mut lo: List[Float64], mut hi: List[Float64],
               where: String) raises:
    """The door's `_lp_bounds` over the C form (absent: scipy's (0, None) for every variable; a vector of two: one
    pair for every variable; an (n, 2) array: a pair per variable; NaN is a pair's None)."""
    lo = List[Float64](length=n, fill=Float64(0))
    hi = List[Float64](length=n, fill=_inf64())
    if a[5] == 0:
        return
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[5])
    var rows = q[15]
    var cols = q[16]
    if cols == 1:
        if rows != 2:
            raise Error("TypeError: " + where + ": bounds must be a (min, max) pair or a sequence of pairs, got a "
                        + "vector of " + String(rows))
        var x = src[0]
        var y = src[1]
        var a0 = -_inf64() if x != x else x
        var b0 = _inf64() if y != y else y
        for j in range(n):  # small-loop(the variables: one pair for each, the door's loop)
            lo[j] = a0
            hi[j] = b0
    else:
        if rows != n:
            raise Error("ValueError: " + where + ": bounds has " + String(rows) + " pairs for " + String(n)
                        + " variables")
        if cols != 2:
            raise Error("ValueError: " + where + ": bounds[0] must be a (min, max) pair")
        for j in range(n):  # small-loop(the variables' pairs, the door's admission)
            var x = src[2 * j]
            var y = src[2 * j + 1]
            lo[j] = -_inf64() if x != x else x
            hi[j] = _inf64() if y != y else y
    for j in range(n):  # small-loop(the variables, the door's admission)
        if not (lo[j] <= hi[j]) or lo[j] == _inf64() or hi[j] == -_inf64():
            raise Error("ValueError: " + where + ": invalid bounds for variable " + String(j) + ": ("
                        + String(lo[j]) + ", " + String(hi[j]) + ")")


def _narrow(src: Int, count: Int) raises -> List[Float32]:
    """PDLP reads float32 words: the C form's float64 array narrowed once (member_convert, parallel)."""
    var dst = List[Float32](length=max(count, 1), fill=Float32(0))
    if count > 0:
        member_convert(src, MEMBER_F64, count, Int(dst.unsafe_ptr()), MEMBER_F32, 1, count, False)
    return dst^


def _linprog(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall) raises:
    """The door's `_opt_linprog`, in its order (method, callback / x0 / integrality, options, then the arrays)."""
    var where = _where("linprog")
    var simplex = q[_I_METHOD] == 0
    var integrality = q[_I_INTEGRALITY]
    if integrality != _NONE and integrality != 0:
        raise Error("NotImplementedError: " + where + ": integrality must be None or 0: integer programming"
                    + " is not available")
    var opts = _lp_options(_options(a, q), simplex, where)
    var batch = OptCallBatch()
    _empty(q, 0, 2, "c", where)
    var cs = _axes(q, 0, 2)
    var bc = opt_batched(cs, 1, batch, "c", where)
    var n = opt_tail(cs, 0, bc)
    var mub = 0
    var meq = 0
    var b_aub = False
    var b_bub = False
    var b_aeq = False
    var b_beq = False
    if (a[1] == 0) != (a[2] == 0):
        raise Error("ValueError: " + where + ": A_ub and b_ub must be given together")
    if (a[3] == 0) != (a[4] == 0):
        raise Error("ValueError: " + where + ": A_eq and b_eq must be given together")
    if a[1] != 0:
        _empty(q, 1, 3, "A_ub", where)
        _empty(q, 2, 2, "b_ub", where)
        var aub = _axes(q, 1, 3)
        var bub = _axes(q, 2, 2)
        b_aub = opt_batched(aub, 2, batch, "A_ub", where)
        b_bub = opt_batched(bub, 1, batch, "b_ub", where)
        mub = opt_tail(aub, 0, b_aub)
        opt_check_dim(opt_tail(aub, 1, b_aub), n, "A_ub's columns", where)
        opt_check_dim(opt_tail(bub, 0, b_bub), mub, "b_ub", where)
    if a[3] != 0:
        _empty(q, 3, 3, "A_eq", where)
        _empty(q, 4, 2, "b_eq", where)
        var aeq = _axes(q, 3, 3)
        var beq = _axes(q, 4, 2)
        b_aeq = opt_batched(aeq, 2, batch, "A_eq", where)
        b_beq = opt_batched(beq, 1, batch, "b_eq", where)
        meq = opt_tail(aeq, 0, b_aeq)
        opt_check_dim(opt_tail(aeq, 1, b_aeq), n, "A_eq's columns", where)
        opt_check_dim(opt_tail(beq, 0, b_beq), meq, "b_eq", where)
    var lo = List[Float64]()
    var hi = List[Float64]()
    _lp_bounds(a, q, n, lo, hi, where)
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    var m = mub + meq
    var ints = List[Int]()
    ints.append(n)
    ints.append(mub)
    ints.append(meq)
    ints.append(B)
    ints.append(opts.maxiter)
    if not simplex:
        ints.append(opts.check)
        ints.append(opts.scaling)
    ints.append(n if bc else 0)
    ints.append(mub * n if b_aub else 0)
    ints.append(mub if b_bub else 0)
    ints.append(meq * n if b_aeq else 0)
    ints.append(meq if b_beq else 0)
    ints.append(0)
    ints.append(0)
    var floats = List[Float64]()
    if simplex:
        floats.append(opts.tol)
    else:
        floats.append(opts.eps_abs)
        floats.append(opts.eps_rel)
        floats.append(opts.step)
        floats.append(opts.suff)
        floats.append(opts.nec)
        floats.append(opts.art)
        floats.append(opts.smooth)
    var width = 2 * max(m, 1)
    var stub = List[Float64](length=1, fill=0.0)
    var stub_at = Int(stub.unsafe_ptr())
    if simplex:
        var dual = List[Float64](length=B * width, fill=0.0)
        var info = List[Float64](length=B * LI_LEN, fill=0.0)
        _ = native_descriptor_call(table, OPT_OP_SIMPLEX,
            [a[0], a[1] if a[1] != 0 else stub_at, a[2] if a[2] != 0 else stub_at, a[3] if a[3] != 0 else stub_at,
             a[4] if a[4] != 0 else stub_at, Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()), a[_A_OUT],
             Int(dual.unsafe_ptr()), Int(info.unsafe_ptr())], ints, floats)
        _lp_pack(a, Int(dual.unsafe_ptr()), Int(info.unsafe_ptr()), True, B, m, mub, meq)
        _ = len(dual)
        _ = len(info)
    else:
        # PDLP reads float32 words: the float64 C arrays narrowed once, its float32 answers widened exactly
        var c32 = _narrow(a[0], (B if bc else 1) * n)
        var aub32 = _narrow(a[1], (B if b_aub else 1) * mub * n)
        var bub32 = _narrow(a[2], (B if b_bub else 1) * mub)
        var aeq32 = _narrow(a[3], (B if b_aeq else 1) * meq * n)
        var beq32 = _narrow(a[4], (B if b_beq else 1) * meq)
        var lo32 = List[Float32](capacity=n)
        var hi32 = List[Float32](capacity=n)
        for j in range(n):  # small-loop(the variables: the bounds' words, the door's loop)
            lo32.append(Float32(lo[j]))
            hi32.append(Float32(hi[j]))
        var x32 = List[Float32](length=max(B * n, 1), fill=Float32(0))
        var dual = List[Float32](length=B * width, fill=Float32(0))
        var info = List[Float32](length=B * LI_LEN, fill=Float32(0))
        _ = native_descriptor_call(table, OPT_OP_PDLP,
            [Int(c32.unsafe_ptr()), Int(aub32.unsafe_ptr()), Int(bub32.unsafe_ptr()), Int(aeq32.unsafe_ptr()),
             Int(beq32.unsafe_ptr()), Int(lo32.unsafe_ptr()), Int(hi32.unsafe_ptr()), Int(x32.unsafe_ptr()),
             Int(dual.unsafe_ptr()), Int(info.unsafe_ptr())], ints, floats)
        if B * n > 0:
            member_convert(Int(x32.unsafe_ptr()), MEMBER_F32, B * n, a[_A_OUT], MEMBER_F64, 1, B * n, False)
        _lp_pack(a, Int(dual.unsafe_ptr()), Int(info.unsafe_ptr()), False, B, m, mub, meq)
        _ = len(c32)
        _ = len(aub32)
        _ = len(bub32)
        _ = len(aeq32)
        _ = len(beq32)
        _ = len(lo32)
        _ = len(hi32)
        _ = len(x32)
        _ = len(dual)
        _ = len(info)
    _ = len(lo)
    _ = len(hi)
    _ = len(stub)


def _lp_pack(a: F5IntPtr, dual: Int, info: Int, simplex: Bool, B: Int, m: Int, mub: Int, meq: Int) raises:
    """The door's PACK of OptimizeResult: the dual rows into slack, con and the two marginals (float64 fields),
    across the host's workers over the problems; then fun, status, success, nit per problem."""
    var width = 2 * max(m, 1)
    var slack = a[_A_OUT + 5]
    var con = a[_A_OUT + 6]
    var m_ub = a[_A_OUT + 7]
    var m_eq = a[_A_OUT + 8]

    def _rows(t: Int) {imm dual, imm simplex, imm m, imm mub, imm meq, imm width, imm slack, imm con, imm m_ub, imm m_eq}:
        var src = t * width
        var d64 = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dual)
        var d32 = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dual)
        for i in range(m):  # PACK: the rows of one problem
            var mk = d64[src + i] if simplex else Float64(d32[src + i])
            var rs = d64[src + m + i] if simplex else Float64(d32[src + m + i])
            if i < mub:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=m_ub)[t * mub + i] = mk
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=slack)[t * mub + i] = rs
            else:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=m_eq)[t * meq + i - mub] = mk
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=con)[t * meq + i - mub] = rs

    if m > 0:
        host_parallelize(_rows, B)
    # fun is a float64 field; PDLP's float32 values go through one float32 column first (opt_lp_info_row's form)
    var funs32 = List[Float32](length=max(B, 1), fill=Float32(0))
    var fun_at = a[_A_OUT + 1] if simplex else Int(funs32.unsafe_ptr())
    var success = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 3])
    for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
        var code = opt_lp_info_row(info, t, simplex, fun_at, a[_A_OUT + 2], a[_A_OUT + 4])
        success[t] = Int32(1) if opt_lp_success(code) else Int32(0)
    if not simplex:
        member_convert(Int(funs32.unsafe_ptr()), MEMBER_F32, B, a[_A_OUT + 1], MEMBER_F64, 1, B, False)
    _ = len(funs32)


# ---------------------------------------------------------------- minimize


struct _MinOptions(Movable):
    var maxiter: Int
    var maxfev: Int
    var maxcor: Int
    var maxls: Int
    var gtol: Float64
    var ftol: Float64
    var xatol: Float64
    var fatol: Float64

    def __init__(out self, lbfgs: Bool, n: Int):
        """The door's `MinOptions` defaults."""
        self.maxiter = 15000 if lbfgs else 200 * n
        self.maxfev = 15000 if lbfgs else 200 * n
        self.maxcor = 10
        self.maxls = 20
        self.gtol = Float64(1e-5)
        self.ftol = Float64(2.220446049250313e-09)
        self.xatol = Float64(1e-4)
        self.fatol = Float64(1e-4)


def _min_options(v: _Options, lbfgs: Bool, n: Int, tol_given: Bool, tol: Float64,
                 where: String) raises -> _MinOptions:
    """The door's `_min_options` over the lent dict and `tol`."""
    var o = _MinOptions(lbfgs, n)
    if tol_given:
        opt_nonneg(tol, "tol", where)
        if lbfgs:
            o.ftol = tol
            o.gtol = tol
        else:
            o.xatol = tol
            o.fatol = tol
    if not v.given:
        return o^
    var seen = 0
    var k = v.find("maxiter", seen)
    if k >= 0:
        o.maxiter = _opt_int(v.values[k], "options['maxiter']", where)
    k = v.find("disp", seen)
    if k >= 0 and v.values[k] != 0.0:
        raise Error("NotImplementedError: " + where + ": options['disp']=True is not available")
    if lbfgs:
        k = v.find("maxcor", seen)
        if k >= 0:
            o.maxcor = _opt_int(v.values[k], "options['maxcor']", where)
        k = v.find("maxls", seen)
        if k >= 0:
            o.maxls = _opt_int(v.values[k], "options['maxls']", where)
        k = v.find("ftol", seen)
        if k >= 0:
            o.ftol = v.values[k]
        k = v.find("gtol", seen)
        if k >= 0:
            o.gtol = v.values[k]
    else:
        k = v.find("maxfev", seen)
        if k >= 0:
            o.maxfev = _opt_int(v.values[k], "options['maxfev']", where)
        k = v.find("xatol", seen)
        if k >= 0:
            o.xatol = v.values[k]
        k = v.find("fatol", seen)
        if k >= 0:
            o.fatol = v.values[k]
        k = v.find("adaptive", seen)
        if k >= 0 and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['adaptive']=True is not available")
        k = v.find("initial_simplex", seen)
        if k >= 0:
            raise Error("NotImplementedError: " + where + ": options['initial_simplex'] is not available")
    if seen != len(v.keys):
        raise Error("ValueError: " + where + ": unknown key in options " + v.repr())
    if o.maxiter < 0 or o.maxiter > 16777216 or o.maxfev < 1 or o.maxfev > 16777216:
        raise Error("ValueError: " + where + ": maxiter and maxfev must be in [0, 16777216] (maxfev at least 1)")
    if o.maxcor < 1 or o.maxcor > 100:
        raise Error("ValueError: " + where + ": options['maxcor'] must be in [1, 100]")
    if o.maxls < 1 or o.maxls > 100:
        raise Error("ValueError: " + where + ": options['maxls'] must be in [1, 100]")
    opt_nonneg(o.gtol, "options['gtol']", where)
    opt_nonneg(o.ftol, "options['ftol']", where)
    opt_nonneg(o.xatol, "options['xatol']", where)
    opt_nonneg(o.fatol, "options['fatol']", where)
    return o^


def _sqp_block(a: F5IntPtr, q: F5IntPtr, n: Int, where: String, mut meq: Int, mut mineq: Int) raises -> List[Float32]:
    """The door's `_sqp_block` over the C form: constraints (k, n + 2) rows [type | A | b] (type 0 'eq', 1 'ineq'),
    bounds (n, 2) with NaN for None. Rows [a | b] of the equalities, then of the inequalities, then lb, then ub."""
    var eq = List[Float32]()
    var ineq = List[Float32]()
    meq = 0
    mineq = 0
    if a[2] != 0:
        var rows = q[6]
        var cols = q[7]
        if cols != n + 2:
            raise Error("ValueError: " + where + ": constraint A must have shape (k, " + String(n) + ") or ("
                        + String(n) + ",)")
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[2])
        for r in range(rows):  # admission: the caller's constraint rows
            var kind = src[r * cols]
            if kind != Float32(0) and kind != Float32(1):
                raise Error("ValueError: " + where + ": constraint type must be 'eq' or 'ineq' (0 or 1 in the C "
                            + "form's first column), got " + String(kind))
            for j in range(n + 1):  # admission: one row's coefficients and right-hand side
                if kind == Float32(0):
                    eq.append(src[r * cols + 1 + j])
                else:
                    ineq.append(src[r * cols + 1 + j])
            if kind == Float32(0):
                meq += 1
            else:
                mineq += 1
    var block = eq^
    block.extend(ineq^)
    var lb = List[Float32](length=n, fill=Float32(-1.0e30))
    var ub = List[Float32](length=n, fill=Float32(1.0e30))
    if a[3] != 0:
        if q[9] != n:
            raise Error("ValueError: " + where + ": bounds must hold " + String(n) + " (lo, hi) pairs")
        if q[10] != 2:
            raise Error("ValueError: " + where + ": each bound must be a (lo, hi) pair")
        var bsrc = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[3])
        for j in range(n):  # admission: over the variables' bounds
            var x = bsrc[2 * j]
            var y = bsrc[2 * j + 1]
            if x == x:
                lb[j] = x
            if y == y:
                ub[j] = y
            if lb[j] > ub[j]:
                raise Error("ValueError: " + where + ": a bound's lo is above its hi")
    block.extend(lb^)
    block.extend(ub^)
    return block^


def _minimize(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall) raises:
    """The door's `_opt_minimize`, in its order."""
    var where = _where("minimize")
    var kind = Int(f[4])
    var method = q[_I_METHOD]
    var slsqp = method == MIN_SLSQP
    var lbfgs = method == MIN_LBFGS or slsqp
    if f[3] != 0.0 and (f[2] == 0.0 or not lbfgs):
        raise Error("TypeError: " + where + ": jac must be None or True (L-BFGS-B, SLSQP): the objectives' "
                    + "analytic gradients are used; a Python function is never called during the solve")
    if not slsqp and a[3] != 0:
        raise Error("NotImplementedError: " + where + ": bounds are available with method='SLSQP'; without them "
                    + "L-BFGS-B is L-BFGS")
    if not slsqp and a[2] != 0 and q[6] > 0:
        raise Error("ValueError: " + where + ": constraints need method='SLSQP'")
    var batch = OptCallBatch()
    _empty(q, 0, 2, "x0", where)
    var xs = _axes(q, 0, 2)
    var bx = opt_batched(xs, 1, batch, "x0", where)
    var n = opt_tail(xs, 0, bx)
    var want = 0 if (kind == OBJ_ROSENBROCK or kind == OBJ_USER) else 2
    var have = 2 if a[1] != 0 else 0
    var words = q[4]
    var alpha = Float64(0)
    var rows = 0
    if want == 2 and have == 2:
        # the C block per problem: A's words then b's (logistic: then alpha)
        if kind == OBJ_QUADRATIC:
            if words != n * n + n:
                raise Error("ValueError: " + where + ": args is given to the C library as one block per problem, A "
                            + "(n, n) then b (n,): " + String(n * n + n) + " words, got " + String(words))
            rows = n
        else:
            var extra = words % (n + 1)
            if kind == OBJ_LOGISTIC and extra == 1:
                alpha = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[1])[words - 1])
                opt_nonneg(alpha, "args[2] (alpha)", where)
            elif extra != 0:
                raise Error("ValueError: " + where + ": args is given to the C library as one block per problem, A "
                            + "(m, n) then b (m,)" + (String(" then alpha") if kind == OBJ_LOGISTIC else String(""))
                            + ": a multiple of n + 1 = " + String(n + 1) + " words, got " + String(words))
            rows = words // (n + 1)
    elif want != have:
        raise Error("ValueError: " + where + ": the objective takes " + String(want) + " data arrays in args, got "
                    + String(have))
    if kind == OBJ_ROSENBROCK and n < 2:
        raise Error("ValueError: " + where + ": rosenbrock needs at least 2 variables")
    var stub = List[Float32](length=1, fill=Float32(0))
    var A_addr = Int(stub.unsafe_ptr())
    var b_addr = Int(stub.unsafe_ptr())
    var m = 0
    var bA = False
    var plan = List[Float32]()
    var split = List[Float32]()
    if kind == OBJ_USER:
        # a user objective: the saved program's plan (usermodel/lower.mojo, the door's `optimize_usermodel_buf`)
        plan = um_lower_file(f5_lent_text(a[_A_FUN], q[_I_FUN]))
        A_addr = Int(plan.unsafe_ptr())
        var d = user_variables(A_addr)
        if d != n:
            raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the objective's program "
                        + "takes " + String(d) + " (the words of its inputs)")
        m = user_scratch(A_addr)
    if want == 2:
        var block = List[Int](length=1, fill=q[3])
        block.append(words)
        bA = opt_batched(block, 1, batch, "args[0]", where)
        if kind != OBJ_QUADRATIC:
            m = rows
        var a_words = rows * n
        var b_words = rows
        if bA:
            # a batched block: A and b split into two contiguous buffers (the table reads each with one stride)
            var problems = q[3]
            split = List[Float32](length=max(problems * (a_words + b_words), 1), fill=Float32(0))
            var src = a[1]
            var dst = Int(split.unsafe_ptr())

            def _split(t: Int) {imm src, imm dst, imm a_words, imm b_words, imm words, imm problems}:
                var s = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src) + t * words
                var d = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
                unsafe_memcpy(dest=d + t * a_words, src=s, count=a_words)
                unsafe_memcpy(dest=d + problems * a_words + t * b_words, src=s + a_words, count=b_words)

            host_parallelize(_split, problems)
            A_addr = Int(split.unsafe_ptr())
            b_addr = A_addr + 4 * problems * a_words
        else:
            A_addr = a[1]
            b_addr = a[1] + 4 * a_words
    var opts = _min_options(_options(a, q), lbfgs, n, f[1] != 0.0, f[0], where)
    if slsqp:
        # scipy's SLSQP defaults where the caller set none: maxiter 100, ftol (its acc) 1e-6
        var o = _options(a, q)
        var seen = 0
        if o.find("maxiter", seen) < 0:
            opts.maxiter = 100
        if f[1] == 0.0 and o.find("ftol", seen) < 0:
            opts.ftol = 1.0e-6
    var sqp_meq = 0
    var sqp_mineq = 0
    var sqp_block = List[Float32](length=1, fill=Float32(0))
    if slsqp:
        sqp_block = _sqp_block(a, q, n, where, sqp_meq, sqp_mineq)
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    var a_stride = (n * n if kind == OBJ_QUADRATIC else m * n) if bA else 0
    var b_stride = (n if kind == OBJ_QUADRATIC else m) if bA else 0
    var ints: List[Int] = [n, m, B, MIN_SLSQP if slsqp else (MIN_LBFGS if lbfgs else MIN_NELDER_MEAD), kind,
                           opts.maxiter, opts.maxfev, opts.maxcor, opts.maxls, n if bx else 0, a_stride, b_stride,
                           sqp_meq, sqp_mineq]
    var floats: List[Float64] = [opts.gtol, opts.ftol, opts.xatol, opts.fatol, alpha]
    var info = List[Float32](length=B * MI_LEN, fill=Float32(0))
    var g = List[Float32]()
    var g_addr = a[_A_OUT + 1]
    if not lbfgs:
        g = List[Float32](length=max(B * n, 1), fill=Float32(0))  # Nelder-Mead writes no gradient output
        g_addr = Int(g.unsafe_ptr())
    _ = native_descriptor_call(table, OPT_OP_MINIMIZE, [a[0], A_addr, b_addr, a[_A_OUT], g_addr,
                                                        Int(info.unsafe_ptr()), Int(sqp_block.unsafe_ptr())],
                               ints, floats)
    var at = Int(info.unsafe_ptr())
    var success = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 4])
    for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
        var row = opt_min_info_row(at, t, lbfgs, slsqp, a[_A_OUT + 2], a[_A_OUT + 3], a[_A_OUT + 5], a[_A_OUT + 6])
        success[t] = Int32(1) if row.success else Int32(0)
    _ = len(info)
    _ = len(g)
    _ = len(stub)
    _ = len(plan)
    _ = len(split)
    _ = len(sqp_block)


def optimize_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises:
    """ONE public optimize function (an OPT_DOOR_* code) over the request's words (module note)."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    var table = f5_companion(a[_A_TABLE])
    if operation == 1:
        _qp(a, q, f, table)
    elif operation == 2:
        _linprog(a, q, f, table)
    elif operation == 3:
        _minimize(a, q, f, table)
    else:
        raise Error("RuntimeError: mojolearn.optimize: unknown operation " + String(operation))


def optimize_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != OPTIMIZE_FN_ADDRESSES or np != OPTIMIZE_FN_INTS or nf != OPTIMIZE_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: optimize function entry: the request layout differs")
        optimize_fn_run(operation, aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
