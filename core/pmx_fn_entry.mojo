# SPDX-License-Identifier: Apache-2.0
"""THE PHARMACOMETRICS FUNCTIONS' TYPED ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work of bindings/pkpd_native_door.mojo (simulate, expm, expm_multiply: the table
"mojolearn.pkpd" of pkpd/pkpd_host.mojo / pkpd/pkpd_device.mojo) and of bindings/linalg_ops_pmx_door.mojo (vpc, npde:
the table "mojolearn.pmx.v1" of pmx/native_host.mojo / pmx/native_device.mojo) between their UNPACK and their tables,
and their PACK, as typed Mojo the generic C function call reaches through core/function_rows_f5.mojo. Python-free.
The doors' core bodies are CALLED (pkpd/door_run.mojo: the time grid, the record pass, the subjects, the per-subject
rows, the catalogue models, the rate rows, the subject pack; pkpd/pkpd_api.mojo `PkpdDriver`); what the doors hold in
their own text (the model and option rules, the failure sentences) is here with their words, and THE PYTHON PASS
switches the doors to this file's `pmx_fn_run` and deletes their copies. read_nmtran is lane N-NLME's.

OPERATIONS: 1 simulate, 2 vpc, 3 npde, 4 expm, 5 expm_multiply (PMX_FN_OPERATIONS).

THE C FORM (core/schema/functions/pharmacometrics.json): columns are vectors of one value per record; a
per-subject row (params, bioavailability, lag, modeled_rate, modeled_duration, initial) is a vector (shared) or a
(subjects, width) matrix; rate_matrix is (subjects or 1, n, n); `terms` is a (k, 4 + values) array, each row its
kind (0 'michaelis_menten', 1 'indirect_response', 2 'tmdd', 3 'zero_order', 4 'transit'), three state indices and
the term's values (one row of w shared, or s * w: one row per subject; NaN pads a shorter row); vpc's bins is an int
or the edges (numbers), pi and ci numbers; expm's A is (b or 1, n, n); expm_multiply's B and u are (b or 1, n) and t a
number or numbers. simulate, vpc and expm_multiply answer RESULTs the entry makes itself (their shapes are known only
inside the call: the state count of the model, the strata, the time count; expm_multiply's `result` is always
(b, m, n)), SHARED NEED S11; npde's tests dicts are two arrays of eleven values
in the order n, mean, variance, skewness, kurtosis, t_statistic, p_mean, p_variance, w_statistic, p_normality,
p_global.

CARE: once per call: the doors' passes (parallel where the doors' are), one or two table calls, the RESULT's
buffers allocated once at their real size. Nothing per record here beyond the doors' work. State: none."""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.member_abi import MEMBER_F32, MEMBER_I32
from core.result_store import ResultArray, result_mint
from core.fn_f5_shared import f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr
from pkpd.pkpd_api import PkpdDriver, PkpdSimRequest
from pkpd.door_run import (
    pk_time_grid, pk_pack_records, pk_subject_changes, pk_rows_fill, pk_rows_copy, pk_catalogue_params,
    pk_catalogue_matrices, pk_reorder3, pk_rate_rows, pk_pack_subjects, PK_CAT_NONE, PK_CAT_ONE, PK_CAT_ONE_ORAL,
    PK_CAT_TWO, PK_CAT_TWO_ORAL,
)
from pkpd.codes import (
    PK_NMAX, PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS, PK_REC_F,
    PK_REC_I, PK_ERR_RECORD, PK_ERR_RATE, PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE,
    PK_ERR_SS, PK_ERR_QUEUE, PK_ERR_SINGULAR, PK_ERR_SS2_LAG, PK_ROUTE_IV, PK_ROUTE_ORAL, PK3_PARAMS,
    PK_EXPM_SINGULAR, PK_TERM_MM, PK_TERM_IDR, PK_TERM_TMDD, PK_TERM_ZERO, PK_TERM_TRANSIT, PK_TERM_WORDS,
    PK_TERMS_MAX, pk_term_params,
)
from pmx.native_words import PMX_OP_STRATA, PMX_OP_VPC, PMX_OP_NPDE
from pmx.words import (
    PMX_DECORR_CHOLESKY, PMX_DECORR_INVERSE, PMX_ERR_NONFINITE, PMX_ERR_NOT_PD, PMX_ERR_PRED_LB,
    PMX_ERR_SUBJECT_SIZE, PMX_MAX_SUBJECT_OBS, PMX_TEST_SLOTS,
)

comptime PMX_FN_ABI = "mojolearn.pharmacometrics.functions.v1"
comptime PMX_FN_OPERATION_COUNT = 6
comptime PMX_FN_ADDRESSES = 28
comptime PMX_FN_INTS = 50
comptime PMX_FN_FLOATS = 20
comptime PMX_FN_OPERATIONS = "1 simulate -;2 vpc -;3 npde -;4 expm -;5 expm_multiply -"

# addresses: 0 .. 16 the arrays (module note), 17 18 19 the lent texts, 20 .. 25 the outputs, 26 27 the tables
comptime _A_TEXT0 = 17
comptime _A_TEXT1 = 18
comptime _A_TEXT2 = 19
comptime _A_OUT = 20
comptime _A_PKPD = 26
comptime _A_PMX = 27
# ints: array slot k's rows at 2k, its columns at 2k + 1 (slots 0 .. 16); the third axes of rate_matrix (34) and of
# expm's A (35); then the counts and the options
comptime _I_THIRD_RATE = 34
comptime _I_THIRD_A = 35
comptime _I_BINS_COUNT = 36
comptime _I_PI_COUNT = 37
comptime _I_CI_COUNT = 38
comptime _I_BINS = 39
comptime _I_TEXT0 = 40
comptime _I_TEXT1 = 41
comptime _I_TEXT2 = 42
comptime _I_MAX_STEPS = 43
comptime _I_MAX_SS_ITER = 44
comptime _I_DENSE = 45
comptime _I_PRED_CORR = 46
comptime _I_TIES = 47
comptime _I_NUM = 48
comptime _I_T_COUNT = 49
# floats
comptime _F_RTOL = 0
comptime _F_ATOL = 1
comptime _F_MAX_STEP = 2
comptime _F_FIRST = 3
comptime _F_FIRST_GIVEN = 4
comptime _F_SS_RTOL = 5
comptime _F_SS_ATOL = 6
comptime _F_LOWER = 7
comptime _F_LLOQ = 8
comptime _F_LLOQ_GIVEN = 9
comptime _F_ULOQ = 10
comptime _F_ULOQ_GIVEN = 11
comptime _F_START = 12
comptime _F_START_GIVEN = 13
comptime _F_STOP = 14
comptime _F_STOP_GIVEN = 15
comptime _F_ENDPOINT = 16
comptime _F_ENDPOINT_GIVEN = 17
comptime _F_T = 18
comptime _F_T_GIVEN = 19
comptime _INT32_MAX = 2147483647


@always_inline
def _rows(q: F5IntPtr, slot: Int) -> Int:
    return q[2 * slot]


@always_inline
def _cols(q: F5IntPtr, slot: Int) -> Int:
    return q[2 * slot + 1]


def _field(var name: String, dtype: Int, shape: List[Int]) -> ResultArray:
    """One RESULT field of `shape`, zero-filled (the doors' `admitted_zeros`), rank = len(shape)."""
    var count = 1
    for k in range(len(shape)):  # small-loop(the field's axes)
        count *= shape[k]
    var rank = len(shape)
    var rows = shape[0] if rank > 0 else 1
    var cols = 0
    if rank == 2:
        cols = shape[1]
    elif rank > 2:
        cols = count // max(rows, 1)
    var field = ResultArray(name^, dtype, rank, rows, cols, List[UInt8](length=max(count * 4, 8), fill=UInt8(0)))
    if rank > 2:
        field.shape = shape.copy()
    return field^


@always_inline
def _addr(field: ResultArray) -> Int:
    return Int(field.data.unsafe_ptr())


# ---------------------------------------------------------------- expm, expm_multiply


def _expm(a: F5IntPtr, q: F5IntPtr, driver: PkpdDriver) raises:
    """The door's `_pk_expm`: A (b or 1, n, n) (the C form's leading axis: the door's (n, n) when 1)."""
    var batch = _rows(q, 0)
    var n = _cols(q, 0)
    if q[_I_THIRD_A] != n:
        raise Error("ValueError: expm: A must be a square matrix (n, n) or a stack of them (b, n, n)")
    if n > PK_MMAX:
        raise Error("ValueError: expm: matrices up to " + String(PK_MMAX) + " x " + String(PK_MMAX)
                    + " are supported, got " + String(n) + " x " + String(n))
    var status = List[Int32](length=max(batch, 1), fill=Int32(0))
    var failed = driver.expm(a[0], a[_A_OUT], Int(status.unsafe_ptr()), batch, n)
    if failed >= 0:
        var why = String("a singular Pade denominator") if Int(status[failed]) == PK_EXPM_SINGULAR else String(
            "a non-finite entry")
        raise Error("ValueError: expm: matrix " + String(failed) + " has " + why)
    _ = len(status)


def _expm_multiply(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PkpdDriver) raises -> Int:
    """The door's `_pk_expm_multiply`, in its order: A (b or 1, n, n), B and u (b or 1, n), the times."""
    var batch = _rows(q, 0)
    var n = _cols(q, 0)
    if q[_I_THIRD_A] != n:
        raise Error("ValueError: expm_multiply: A must be a square matrix (n, n) or a stack of them (b, n, n)")
    if n > PK_NMAX:
        raise Error("ValueError: expm_multiply: matrices up to " + String(PK_NMAX) + " x " + String(PK_NMAX)
                    + " are supported, got " + String(n) + " x " + String(n))
    if _rows(q, 1) != batch or _cols(q, 1) != n:
        raise Error("ValueError: expm_multiply: B must have shape (n,) for one matrix, or (b, n) for a stack")
    var zeros = List[Float32]()
    var u_addr = a[2]
    if a[2] == 0:
        zeros = List[Float32](length=max(batch * n, 1), fill=Float32(0))
        u_addr = Int(zeros.unsafe_ptr())
    elif _rows(q, 2) != batch or _cols(q, 2) != n:
        raise Error("ValueError: expm_multiply: u must have the shape of B")
    var times = List[Float32]()
    var grid = f[_F_START_GIVEN] != 0.0 or f[_F_STOP_GIVEN] != 0.0 or q[_I_NUM] >= 0 or f[_F_ENDPOINT_GIVEN] != 0.0
    var t_given = f[_F_T_GIVEN] != 0.0 or q[_I_T_COUNT] > 0
    if grid:
        if t_given:
            raise Error("ValueError: expm_multiply: pass either t or start, stop and num, not both")
        if f[_F_START_GIVEN] == 0.0 or f[_F_STOP_GIVEN] == 0.0 or q[_I_NUM] < 0:
            raise Error("ValueError: expm_multiply: start, stop and num are all required for a time grid")
        var m = q[_I_NUM]
        var ep = True if f[_F_ENDPOINT_GIVEN] == 0.0 else f[_F_ENDPOINT] != 0.0
        if m < 1:
            raise Error("ValueError: expm_multiply: num must be at least 1")
        times = pk_time_grid(f[_F_START], f[_F_STOP], m, ep)
    elif q[_I_T_COUNT] > 0:
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[3])
        for k in range(q[_I_T_COUNT]):  # small-loop(times: the caller's time points)
            times.append(Float32(src[k]))
    elif f[_F_T_GIVEN] != 0.0:
        times.append(Float32(f[_F_T]))
    else:
        times.append(Float32(1.0))
    var m = len(times)
    for k in range(m):  # small-loop(times: the time points, refused when not finite)
        var tk = times[k]
        if not (tk == tk) or tk - tk != Float32(0):
            raise Error("ValueError: expm_multiply: every time must be finite")
    # THE RESULT, made here: (b, m, n) (m is known only once the times are read; SHARED NEED S11)
    var fields = List[ResultArray]()
    fields.append(_field("result", MEMBER_F32, [batch, m, n]))
    var status = List[Int32](length=max(batch * m, 1), fill=Int32(0))
    var failed = driver.expm_affine(a[0], a[1], u_addr, Int(times.unsafe_ptr()), _addr(fields[0]),
                                    Int(status.unsafe_ptr()), batch, n, m)
    _ = len(times)
    _ = len(zeros)
    _ = len(status)
    if failed >= 0:
        raise Error("ValueError: expm_multiply: matrix " + String(failed // m) + " at time index " + String(failed % m)
                    + " has a non-finite entry")
    return result_mint(-1, fields^)


# ---------------------------------------------------------------- simulate


def _status_text(code: Int) -> String:
    """The door's `_status_text`, its words."""
    if code == PK_ERR_RECORD:
        return "a malformed record (times must not decrease within a subject; EVID 0-4; CMT 0..n; SS 0-2; ADDL >= 0; II > 0 with SS or ADDL)"
    if code == PK_ERR_RATE:
        return "an infusion whose RATE is not 0, positive, -1 or -2, or whose modelled rate or duration is not positive"
    if code == PK_ERR_DEGENERATE:
        return "rate constants too close to separate (for example KA equal to a disposition rate constant)"
    if code == PK_ERR_MAX_STEPS:
        return "more than max_steps integration steps"
    if code == PK_ERR_TOO_SMALL:
        return "a step size below the smallest representable step"
    if code == PK_ERR_NONFINITE:
        return "a non-finite state"
    if code == PK_ERR_SS:
        return "a steady state that did not converge in max_ss_iter dosing intervals"
    if code == PK_ERR_QUEUE:
        return "more than 32 running infusions or 32 pending dose series"
    if code == PK_ERR_SINGULAR:
        return "a singular linear system"
    if code == PK_ERR_SS2_LAG:
        return "SS=2 on a compartment with a lag time, which is not supported"
    return "an invalid parameter (non-positive clearance or volume, negative bioavailability or lag, or a non-finite value)"


def _column(a: F5IntPtr, q: F5IntPtr, slot: Int, rows: Int, name: String) raises:
    """The door's `_rows` / `_irows` length rule (the C form makes every column a vector)."""
    if a[slot] != 0 and _rows(q, slot) != rows:
        raise Error("ValueError: simulate: " + name + " must have one value per record (" + String(rows) + ")")


def _per_subject(a: F5IntPtr, q: F5IntPtr, slot: Int, s: Int, width: Int, name: String, fill: Float32,
                 mut dst: List[Float32], dst_stride: Int, dst_off: Int) raises:
    """The door's `_per_subject` over the (rows, cols) array `slot`: None (every word `fill`), (1, width) for every
    subject (the door's (width,)), or (subjects, width) (the door's (subjects,) for width 1 is (subjects, 1))."""
    var dst_address = Int(dst.unsafe_ptr())
    if a[slot] == 0:
        pk_rows_fill(dst_address, s, width, dst_stride, dst_off, fill)
        _ = len(dst)
        return
    var r = _rows(q, slot)
    var c = _cols(q, slot)
    var shared = r == 1 and c == width
    var each = r == s and c == width
    if not shared and not each:
        raise Error("ValueError: simulate: " + name + " must have shape (" + String(width) + ",) or ("
                    + String(s) + ", " + String(width) + ")")
    pk_rows_copy(dst_address, a[slot], s, width, dst_stride, dst_off, shared)
    _ = len(dst)


def _term_code(code: Int, rows_kind: Float32) raises -> Int:
    """The door's `_term_code` over the C form's kind code."""
    if code == 0:
        return PK_TERM_MM
    if code == 1:
        return PK_TERM_IDR
    if code == 2:
        return PK_TERM_TMDD
    if code == 3:
        return PK_TERM_ZERO
    if code == 4:
        return PK_TERM_TRANSIT
    raise Error("ValueError: simulate: unknown term " + String(rows_kind) + "; the terms are 'michaelis_menten', "
                + "'indirect_response', 'tmdd', 'zero_order' and 'transit'")


def _term_name(code: Int) -> String:
    if code == PK_TERM_MM:
        return String("michaelis_menten")
    if code == PK_TERM_IDR:
        return String("indirect_response")
    if code == PK_TERM_TMDD:
        return String("tmdd")
    if code == PK_TERM_ZERO:
        return String("zero_order")
    return String("transit")


def _method(text: String, model: String) raises -> Int:
    """A linear or catalogue model's method word (the door's two `mname` blocks)."""
    if text == "expm":
        return PK_METHOD_EXPM
    if text == "RK45":
        return PK_METHOD_RK45
    if text == "BDF":
        return PK_METHOD_BDF
    raise Error("ValueError: simulate: method must be 'expm', 'RK45' or 'BDF' for model='" + model + "'")


def _simulate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PkpdDriver) raises -> Int:
    """The door's `_pk_simulate`, in its order. Arrays: 0 time, 1 amt, 2 id, 3 evid, 4 cmt, 5 rate, 6 ii, 7 ss,
    8 addl, 9 params, 10 rate_matrix, 11 terms, 12 bioavailability, 13 lag, 14 modeled_rate, 15 modeled_duration,
    16 initial. Answers the RESULT it makes (amounts, subject_starts, nfev, njev, nlu, nsteps)."""
    var rows = _rows(q, 0)
    var model = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
    var route_name = f5_lent_text(a[_A_TEXT1], q[_I_TEXT1])
    var has_method = a[_A_TEXT2] != 0
    var method_text = f5_lent_text(a[_A_TEXT2], q[_I_TEXT2])
    var nterms = _rows(q, 11) if a[11] != 0 else 0
    var method: Int
    var route = PK_ROUTE_IV
    var n: Int
    var catalogue = PK_CAT_NONE
    var ka_first = False
    if model == "three_compartment":
        if route_name == "oral":
            route = PK_ROUTE_ORAL
        elif route_name != "iv":
            raise Error("ValueError: simulate: route must be 'iv' or 'oral'")
        if has_method and method_text != "analytic":
            raise Error("ValueError: simulate: the three-compartment model is solved in closed form (method='analytic')")
        if a[10] != 0 or nterms != 0:
            raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'")
        method = PK_METHOD_ANALYTIC3
        n = 4 if route == PK_ROUTE_ORAL else 3
    elif model == "linear":
        if route_name != "iv":
            raise Error("ValueError: simulate: route applies to model='three_compartment'; dose into any "
                        + "compartment of a linear model with cmt")
        if a[9] != 0:
            raise Error("ValueError: simulate: params belongs to model='three_compartment'; a linear model takes "
                        + "rate_matrix and terms")
        if a[10] == 0:
            raise Error("ValueError: simulate: model='linear' requires rate_matrix")
        if not has_method:
            method = PK_METHOD_EXPM if nterms == 0 else PK_METHOD_RK45
        else:
            method = _method(method_text, "linear")
        if method == PK_METHOD_EXPM and nterms != 0:
            raise Error("ValueError: simulate: nonlinear terms need method='RK45' or method='BDF'")
        n = 0
    else:
        if model == "one_compartment":
            catalogue = PK_CAT_ONE
        elif model == "one_compartment_oral":
            catalogue = PK_CAT_ONE_ORAL
        elif model == "two_compartment":
            catalogue = PK_CAT_TWO
        elif model == "two_compartment_oral":
            catalogue = PK_CAT_TWO_ORAL
        if model == "three_compartment_oral":
            if route_name != "iv" and route_name != "oral":
                raise Error("ValueError: simulate: route must be 'iv' or 'oral'")
            if has_method and method_text != "analytic":
                raise Error("ValueError: simulate: the three-compartment model is solved in closed form "
                            + "(method='analytic')")
            if a[10] != 0 or nterms != 0:
                raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'")
            route = PK_ROUTE_ORAL
            method = PK_METHOD_ANALYTIC3
            n = 4
            ka_first = True
        elif catalogue != PK_CAT_NONE:
            if a[10] != 0 or nterms != 0:
                raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'; model='" + model
                            + "' takes params")
            if route_name != "iv":
                raise Error("ValueError: simulate: model='" + model + "' fixes its dosing compartments (use the "
                            + "oral model for a depot)")
            method = PK_METHOD_EXPM if not has_method else _method(method_text, model)
            n = 1 if catalogue == PK_CAT_ONE else (2 if catalogue == PK_CAT_ONE_ORAL or catalogue == PK_CAT_TWO else 3)
        else:
            raise Error("ValueError: simulate: model must be 'three_compartment', 'linear', 'one_compartment', "
                        + "'one_compartment_oral', 'two_compartment', 'two_compartment_oral' or "
                        + "'three_compartment_oral'")
    # the records (the door's order of the columns' refusals), then ONE pass over them (pk_pack_records)
    _column(a, q, 1, rows, "amt")
    _column(a, q, 5, rows, "rate")
    _column(a, q, 6, rows, "ii")
    _column(a, q, 3, rows, "evid")
    _column(a, q, 4, rows, "cmt")
    _column(a, q, 7, rows, "ss")
    _column(a, q, 8, rows, "addl")
    var rf = List[Float32](length=max(rows * PK_REC_F, 1), fill=Float32(0))
    var ri = List[Int32](length=max(rows * PK_REC_I, 1), fill=Int32(0))
    pk_pack_records(Int(rf.unsafe_ptr()), Int(ri.unsafe_ptr()), a[0], a[1], a[5], a[6], a[3], a[4], a[7], a[8], rows)
    _ = len(rf)
    _ = len(ri)
    # the subjects (NONMEM: a new one wherever ID changes)
    var offsets = List[Int32]()
    offsets.append(Int32(0))
    var id_values = List[Int64]()
    if a[2] != 0:
        if _rows(q, 2) != rows:
            raise Error("ValueError: simulate: id must have one value per record (" + String(rows) + ")")
        id_values.append(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[2])[0])
        pk_subject_changes(a[2], rows, offsets, id_values)
    else:
        id_values.append(Int64(1))
    offsets.append(Int32(rows))
    var s = len(offsets) - 1
    # the per-subject parameter rows
    var nparams: Int
    var prm = List[Float32]()
    var spec = List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))
    if method == PK_METHOD_ANALYTIC3 and not ka_first:
        if a[9] == 0:
            raise Error("ValueError: simulate: model='three_compartment' requires params (CL, V1, Q2, V2, Q3, V3, KA)")
        nparams = PK3_PARAMS
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        var width = PK3_PARAMS
        if route == PK_ROUTE_IV:
            if _cols(q, 9) == PK3_PARAMS - 1:
                width = PK3_PARAMS - 1
        _per_subject(a, q, 9, s, width, "params", Float32(0), prm, nparams, 0)
    elif method == PK_METHOD_ANALYTIC3:
        if a[9] == 0:
            raise Error("ValueError: simulate: model='three_compartment_oral' requires params (KA, CL, V1, Q2, V2, "
                        + "Q3, V3)")
        nparams = PK3_PARAMS
        var given = List[Float32](length=s * PK3_PARAMS, fill=Float32(0))
        _per_subject(a, q, 9, s, PK3_PARAMS, "params", Float32(0), given, PK3_PARAMS, 0)
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        pk_reorder3(Int(given.unsafe_ptr()), Int(prm.unsafe_ptr()), s, nparams)
        _ = len(given)
        _ = len(prm)
    elif catalogue != PK_CAT_NONE:
        if a[9] == 0:
            raise Error("ValueError: simulate: model='" + model + "' requires params (the estimator's theta order)")
        var w = pk_catalogue_params(catalogue)
        var given = List[Float32](length=s * w, fill=Float32(0))
        _per_subject(a, q, 9, s, w, "params", Float32(0), given, w, 0)
        nparams = n * n
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        var failed = pk_catalogue_matrices(catalogue, Int(given.unsafe_ptr()), w, s, n, Int(prm.unsafe_ptr()),
                                           nparams)
        _ = len(given)
        _ = len(prm)
        if failed >= 0:
            raise Error("ValueError: simulate: subject " + String(failed) + ": every parameter of model "
                        + "one_compartment / two_compartment (oral) must be finite and positive")
    else:
        # rate_matrix (s or 1, n, n): the C form's leading 1 is the door's shared (n, n)
        var lead = _rows(q, 10)
        n = _cols(q, 10)
        if q[_I_THIRD_RATE] != n or (lead != 1 and lead != s):
            raise Error("ValueError: simulate: rate_matrix must have shape (n, n) or (subjects, n, n)")
        if n < 1 or n > PK_NMAX:
            raise Error("ValueError: simulate: up to " + String(PK_NMAX) + " states are supported, got " + String(n))
        if nterms > PK_TERMS_MAX:
            raise Error("ValueError: simulate: at most " + String(PK_TERMS_MAX) + " terms are supported")
        spec[0] = Int32(nterms)
        var tcols = _cols(q, 11)
        var tsrc = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[11])
        var poff = 0
        for t in range(nterms):  # small-loop(terms: the model's term list)
            var kind = tsrc[t * tcols]
            var code = _term_code(Int(kind) if kind == kind else -1, kind)
            var want = 1 if code == PK_TERM_MM or code == PK_TERM_ZERO else 3
            var at = 1 + t * PK_TERM_WORDS
            spec[at] = Int32(code)
            for k in range(want):  # small-loop(terms: the term's state indices)
                spec[at + 1 + k] = Int32(Int(tsrc[t * tcols + 1 + k]))
            spec[at + 4] = Int32(poff)
            poff += pk_term_params(code)
        nparams = n * n + poff
        prm = List[Float32](length=s * nparams, fill=Float32(0))
        pk_rate_rows(Int(prm.unsafe_ptr()), a[10], lead == 1, n, nparams, s)
        _ = len(prm)
        for t in range(nterms):  # small-loop(terms: their parameter rows)
            var at = 1 + t * PK_TERM_WORDS
            var code = Int(spec[at])
            var w = pk_term_params(code)
            var values = tcols - 4
            var row = Int(a[11]) + 4 * (t * tcols + 4)
            # one row of w shared, or s * w (one row per subject; the C form pads a shorter row with NaN)
            var each = s > 1 and values >= s * w and tsrc[t * tcols + 4 + s * w - 1] == tsrc[t * tcols + 4 + s * w - 1]
            if not each and values < w:
                raise Error("ValueError: simulate: a " + _term_name(code) + " term's values must have shape ("
                            + String(w) + ",) or (" + String(s) + ", " + String(w) + ")")
            pk_rows_copy(Int(prm.unsafe_ptr()), row, s, w, nparams, n * n + Int(spec[at + 4]), not each)
            _ = len(prm)
    var dmod = List[Float32](length=max(s * 4 * n, 1), fill=Float32(0))
    _per_subject(a, q, 12, s, n, "bioavailability", Float32(1.0), dmod, 4 * n, 0)
    _per_subject(a, q, 13, s, n, "lag", Float32(0), dmod, 4 * n, n)
    _per_subject(a, q, 14, s, n, "modeled_rate", Float32(0), dmod, 4 * n, 2 * n)
    _per_subject(a, q, 15, s, n, "modeled_duration", Float32(0), dmod, 4 * n, 3 * n)
    var x0 = List[Float32](length=max(s * n, 1), fill=Float32(0))
    _per_subject(a, q, 16, s, n, "initial", Float32(0), x0, n, 0)
    # the solver options (the door's checks)
    var rtol = f[_F_RTOL]
    var atol = f[_F_ATOL]
    var max_step = f[_F_MAX_STEP]
    var first_given = f[_F_FIRST_GIVEN] != 0.0
    var first_step = f[_F_FIRST] if first_given else 0.0
    var dense = q[_I_DENSE] != 0
    var max_steps = q[_I_MAX_STEPS]
    var ss_rtol = f[_F_SS_RTOL]
    var ss_atol = f[_F_SS_ATOL]
    var max_ss_iter = q[_I_MAX_SS_ITER]
    if not (rtol > 0.0) or not (atol >= 0.0):
        raise Error("ValueError: simulate: rtol must be positive and atol non-negative")
    if not (max_step > 0.0):
        raise Error("ValueError: simulate: max_step must be positive")
    if first_given and not (first_step > 0.0):
        raise Error("ValueError: simulate: first_step must be positive")
    if max_steps < 1 or max_ss_iter < 1:
        raise Error("ValueError: simulate: max_steps and max_ss_iter must be positive")
    if not (ss_rtol >= 0.0) or not (ss_atol >= 0.0) or not (ss_rtol > 0.0 or ss_atol > 0.0):
        raise Error("ValueError: simulate: ss_rtol and ss_atol must be non-negative, one of them positive")
    # THE RESULT, made here at its real size (SHARED NEED S11): amounts (records, states), the subjects' fields
    var fields = List[ResultArray]()
    fields.append(_field("amounts", MEMBER_F32, [rows, n]))
    var stats = List[Int32](length=max(s * PK_STAT_WORDS, 1), fill=Int32(0))
    var request = PkpdSimRequest(Int(rf.unsafe_ptr()), Int(ri.unsafe_ptr()), Int(offsets.unsafe_ptr()),
                                 Int(prm.unsafe_ptr()), Int(dmod.unsafe_ptr()), Int(x0.unsafe_ptr()),
                                 Int(spec.unsafe_ptr()), _addr(fields[0]), Int(stats.unsafe_ptr()), method, route, n,
                                 s, rows, nparams, 1 if dense else 0, max_steps, max_ss_iter, rtol, atol, max_step,
                                 first_step, ss_rtol, ss_atol)
    var failed = driver.sim(request)
    _ = len(rf)
    _ = len(ri)
    _ = len(prm)
    _ = len(dmod)
    _ = len(x0)
    _ = len(spec)
    if failed >= 0:
        var code = Int(stats[failed * PK_STAT_WORDS])
        var row = Int(stats[failed * PK_STAT_WORDS + 1])
        raise Error("ValueError: simulate: subject " + String(failed) + " (ID " + String(id_values[failed])
                    + "), record " + String(row) + ": " + _status_text(code))
    fields.append(_field("subject_starts", MEMBER_I32, [s]))
    fields.append(_field("nfev", MEMBER_I32, [s]))
    fields.append(_field("njev", MEMBER_I32, [s]))
    fields.append(_field("nlu", MEMBER_I32, [s]))
    fields.append(_field("nsteps", MEMBER_I32, [s]))
    var count_addr: List[Int] = [_addr(fields[2]), _addr(fields[3]), _addr(fields[4]), _addr(fields[5])]
    pk_pack_subjects(Int(stats.unsafe_ptr()), Int(offsets.unsafe_ptr()), Int(count_addr.unsafe_ptr()),
                     _addr(fields[1]), s)
    _ = len(count_addr)
    _ = len(stats)
    _ = len(offsets)
    return result_mint(-1, fields^)


# ---------------------------------------------------------------- vpc, npde (the table "mojolearn.pmx.v1")


def _pm_raise(code: Int, where: String) raises:
    """The door's `_pm_raise`, its words."""
    if code == 0:
        return
    if code == PMX_ERR_NONFINITE:
        raise Error("ValueError: mojolearn " + where + ": the input contains NaN or infinity")
    if code == PMX_ERR_NOT_PD:
        if where == "npde":
            raise Error("ValueError: mojolearn npde: the covariance of a subject's simulated observations is not "
                        + "positive definite; simulate more replicates than the subject has observations")
        raise Error("ValueError: mojolearn " + where + ": omega and sigma must be symmetric positive definite")
    if code == PMX_ERR_PRED_LB:
        raise Error("ValueError: mojolearn vpc: every pred must be greater than pred_corr_lower_bnd")
    if code == PMX_ERR_SUBJECT_SIZE:
        raise Error("ValueError: mojolearn npde: a subject has more than " + String(PMX_MAX_SUBJECT_OBS)
                    + " observations")
    raise Error("RuntimeError: mojolearn " + where + ": native status " + String(code))


def _probs(address: Int, count: Int, name: String, where: String) raises -> List[Float32]:
    """The door's `_pm_probs` over lent numbers: every level in [0, 1], as float32 words."""
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
    var dst = List[Float32](capacity=max(count, 1))
    for i in range(count):  # small-loop(the requested levels: a parameter, not the data)
        var v = Float32(src[i])
        if not (v >= Float32(0)) or not (v <= Float32(1)):
            raise Error("ValueError: mojolearn " + where + ": every value of " + name + " must be in [0, 1]")
        dst.append(v)
    return dst^


def _limit(f: F5FloatPtr, value: Int, given: Int, name: String, where: String, below: Bool) raises -> Float64:
    """The door's `_pm_limit`: None is -inf (below) or +inf (above) once narrowed, else a finite real."""
    if f[given] == 0.0:
        return Float64(-1e308) if below else Float64(1e308)
    var v = f[value]
    if v != v or v > Float64(3.4e38) or v < Float64(-3.4e38):
        raise Error("ValueError: mojolearn " + where + ": " + name + " must be finite")
    return v


def _vpc(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall) raises -> Int:
    """The door's `_pm_vpc`, in its order. Arrays: 0 time, 1 observed, 2 simulated, 3 stratify, 4 pred; lent: 5
    bins' edges, 6 pi, 7 ci. Answers the RESULT it makes (its shapes follow the strata the table counts)."""
    var where = String("vpc")
    var n = _rows(q, 0)
    if _rows(q, 1) != n:
        raise Error("ValueError: mojolearn vpc: observed has " + String(_rows(q, 1)) + " values, time has " + String(n))
    if _cols(q, 2) != n:
        raise Error("ValueError: mojolearn vpc: simulated must have shape (n_replicates, " + String(n)
                    + "), got second dimension " + String(_cols(q, 2)))
    var n_rep = _rows(q, 2)
    var explicit = q[_I_BINS_COUNT] > 0
    var n_bins = 0
    var edges_in = List[Float32](length=1, fill=Float32(0))
    if not explicit:
        n_bins = q[_I_BINS]
        if n_bins < 1:
            raise Error("ValueError: mojolearn vpc: bins must be at least 1")
    else:
        n_bins = q[_I_BINS_COUNT] - 1
        if n_bins < 1:
            raise Error("ValueError: mojolearn vpc: bins as edges needs at least two values")
        edges_in = List[Float32](capacity=n_bins + 1)
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[5])
        for i in range(n_bins + 1):  # small-loop(the bin edges: a parameter, not the data)
            var e = Float32(src[i])
            if e != e or e > Float32(3.4e38) or e < Float32(-3.4e38):
                raise Error("ValueError: mojolearn vpc: the bin edges must be finite")
            if i > 0 and not (e > edges_in[i - 1]):
                raise Error("ValueError: mojolearn vpc: the bin edges must be strictly increasing")
            edges_in.append(e)
    var pi = _probs(a[6], q[_I_PI_COUNT], "pi", where)
    var ci = _probs(a[7], q[_I_CI_COUNT], "ci", where)
    var correct = q[_I_PRED_CORR] != 0
    var pred_stub = List[Float32](length=1, fill=Float32(0))
    var pred_at = Int(pred_stub.unsafe_ptr())
    if correct:
        if a[4] == 0:
            raise Error("ValueError: mojolearn vpc: pred_corr=True needs pred, the population predictions")
        if _rows(q, 4) != n:
            raise Error("ValueError: mojolearn vpc: pred has " + String(_rows(q, 4)) + " values, time has " + String(n))
        pred_at = a[4]
    var lower = f[_F_LOWER]
    var lloq = _limit(f, _F_LLOQ, _F_LLOQ_GIVEN, "lloq", where, True)
    var uloq = _limit(f, _F_ULOQ, _F_ULOQ_GIVEN, "uloq", where, False)
    var mid_text = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
    var mid_mode = 0
    if mid_text == "middle":
        mid_mode = 1
    elif mid_text != "mean":
        raise Error("ValueError: mojolearn vpc: bin_mid must be one of 'mean', 'middle', got '" + mid_text + "'")
    var n_strata = 1
    var strata_stub = List[Int32](length=1, fill=Int32(0))
    var strata_at = Int(strata_stub.unsafe_ptr())
    if a[3] != 0:
        if _rows(q, 3) != n:
            raise Error("ValueError: mojolearn vpc: stratify has " + String(_rows(q, 3)) + " values, time has "
                        + String(n))
        strata_at = a[3]
        n_strata = native_descriptor_call(table, PMX_OP_STRATA, [strata_at], [n], List[Float64]())
        if n_strata < 1:
            raise Error("ValueError: mojolearn vpc: stratify must hold non-negative integer codes")
    var G = n_strata * n_bins
    var P = len(pi)
    var C = len(ci)
    if n_rep * n >= _INT32_MAX or n_rep * G * P >= _INT32_MAX:
        raise Error("ValueError: mojolearn vpc: n_replicates times the observations or the bins exceeds 2^31")
    var fields = List[ResultArray]()
    fields.append(_field("bin_edges", MEMBER_F32, [n_bins + 1]))
    fields.append(_field("bin_count", MEMBER_I32, [n_strata, n_bins]))
    fields.append(_field("bin_mid", MEMBER_F32, [n_strata, n_bins]))
    fields.append(_field("obs_quantiles", MEMBER_F32, [n_strata, n_bins, P]))
    fields.append(_field("sim_quantiles", MEMBER_F32, [n_rep, n_strata, n_bins, P]))
    fields.append(_field("sim_quantiles_ci", MEMBER_F32, [n_strata, n_bins, P, C]))
    fields.append(_field("obs_blq_fraction", MEMBER_F32, [n_strata, n_bins]))
    fields.append(_field("sim_blq_fraction_ci", MEMBER_F32, [n_strata, n_bins, C]))
    fields.append(_field("pred_bin_median", MEMBER_F32, [n_strata, n_bins]))
    fields.append(_field("pi", MEMBER_F32, [P]))
    fields.append(_field("ci", MEMBER_F32, [C]))
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=_addr(fields[9])),
                  src=pi.unsafe_ptr(), count=P)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=_addr(fields[10])),
                  src=ci.unsafe_ptr(), count=C)
    var code = native_descriptor_call(table, PMX_OP_VPC,
        [a[0], a[1], a[2], pred_at, strata_at, Int(edges_in.unsafe_ptr()), Int(pi.unsafe_ptr()),
         Int(ci.unsafe_ptr()), _addr(fields[0]), _addr(fields[1]), _addr(fields[2]), _addr(fields[3]),
         _addr(fields[4]), _addr(fields[5]), _addr(fields[6]), _addr(fields[7]), _addr(fields[8])],
        [n, n_rep, n_strata, n_bins, P, C, 1 if explicit else 0, 1 if correct else 0, mid_mode], [lower, lloq, uloq])
    _ = len(edges_in)
    _ = len(pi)
    _ = len(ci)
    _ = len(pred_stub)
    _ = len(strata_stub)
    _pm_raise(code, where)
    return result_mint(-1, fields^)


def _npde(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall) raises:
    """The door's `_pm_npde`, in its order. Arrays: 0 observed, 1 simulated, 2 ids; outputs npde, npd, pde, pd,
    npde_tests, npd_tests (the two dicts' eleven values each, in the door's key order)."""
    var where = String("npde")
    var n = _rows(q, 0)
    if _cols(q, 1) != n:
        raise Error("ValueError: mojolearn npde: simulated must have shape (n_replicates, " + String(n)
                    + "), got second dimension " + String(_cols(q, 1)))
    var k = _rows(q, 1)
    if k < 2:
        raise Error("ValueError: mojolearn npde: simulated needs at least two replicates")
    if _rows(q, 2) != n:
        raise Error("ValueError: mojolearn npde: ids has " + String(_rows(q, 2)) + " values, observed has " + String(n))
    var decorr = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
    var method = 0
    if decorr == "inverse":
        method = 1
    elif decorr == "polar":
        raise Error("ValueError: mojolearn npde: decorr_method='polar' is not supported; use 'cholesky' or 'inverse'")
    elif decorr != "cholesky":
        raise Error("ValueError: mojolearn npde: decorr_method must be one of 'cholesky', 'inverse', 'polar', got '"
                    + decorr + "'")
    var lloq = _limit(f, _F_LLOQ, _F_LLOQ_GIVEN, "lloq", where, True)
    var cens = f5_lent_text(a[_A_TEXT1], q[_I_TEXT1])
    if cens != "omit":
        if cens == "cdf" or cens == "ipred" or cens == "ppred" or cens == "fix":
            raise Error("ValueError: mojolearn npde: cens_method='" + cens + "' is not supported; censored "
                        + "observations are omitted (cens_method='omit')")
        raise Error("ValueError: mojolearn npde: cens_method must be one of 'omit', 'cdf', 'ipred', 'ppred', 'fix', "
                    + "got '" + cens + "'")
    if q[_I_TIES] == 0:
        raise Error("ValueError: mojolearn npde: ties=False (smoothing of tied prediction discrepancies) is not supported")
    if k * n >= _INT32_MAX:
        raise Error("ValueError: mojolearn npde: n_replicates times the observations exceeds 2^31")
    var tests = List[Float32](length=2 * PMX_TEST_SLOTS, fill=Float32(0))
    var code = native_descriptor_call(table, PMX_OP_NPDE,
        [a[0], a[1], a[2], a[_A_OUT + 3], a[_A_OUT + 2], a[_A_OUT + 1], a[_A_OUT], Int(tests.unsafe_ptr())],
        [n, k, PMX_DECORR_CHOLESKY if method == 0 else PMX_DECORR_INVERSE], [lloq])
    _pm_raise(code, where)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 4]),
                  src=tests.unsafe_ptr(), count=PMX_TEST_SLOTS)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 5]),
                  src=tests.unsafe_ptr() + PMX_TEST_SLOTS, count=PMX_TEST_SLOTS)
    _ = len(tests)


def pmx_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises -> Int:
    """ONE public pharmacometrics function (module note) over the request's words; answers the RESULT handle the
    entry made (simulate, vpc), else 0."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation == 2 or operation == 3:
        var table = f5_companion(a[_A_PMX])
        if operation == 2:
            return _vpc(a, q, f, table)
        _npde(a, q, f, table)
        return 0
    var driver = PkpdDriver(f5_companion(a[_A_PKPD]))
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("pkpd native provider: unsupported compiled numeric mode")
    if operation == 1:
        return _simulate(a, q, f, driver)
    if operation == 4:
        _expm(a, q, driver)
        return 0
    if operation == 5:
        return _expm_multiply(a, q, f, driver)
    raise Error("RuntimeError: mojolearn.pharmacometrics: unknown operation " + String(operation))


def pmx_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PMX_FN_ADDRESSES or np != PMX_FN_INTS or nf != PMX_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: pharmacometrics function entry: the request layout differs")
        var word = pmx_fn_run(operation, aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
