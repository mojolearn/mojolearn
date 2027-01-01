# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PHARMACOMETRICS FUNCTIONS' TYPED ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work of bindings/pkpd_native_door.mojo (simulate: the table "mojolearn.pkpd" of
pkpd/pkpd_host.mojo / pkpd/pkpd_device.mojo) and of bindings/linalg_ops_pmx_door.mojo (vpc, npde: the table
"mojolearn.pmx.v1" of pmx/native_host.mojo / pmx/native_device.mojo) between their UNPACK and their tables, and
their PACK, as typed Mojo the generic C function call reaches through core/function_rows_f5.mojo. Python-free.
The doors' core bodies are CALLED (pkpd/door_run.mojo: the record pass, the subjects, the per-subject rows, the
catalogue models, the rate rows, the subject pack; pkpd/pkpd_api.mojo `PkpdDriver`); what the doors hold in their own
text (the model and option rules, the failure sentences) is here with their words, and THE PYTHON PASS switches the
doors to this file's `pmx_fn_run` and deletes their copies. read_nmtran is lane N-NLME's.

expm and expm_multiply ARE NOT HERE (audit-p3-f5, ONE BODY): the one public name is linalg.expm / expm_multiply (the
pharmacometrics twins were deleted by lane w520-d1, plan NO_DUPLICATES T4); their schema rows
name lane F3a's linalg function table, operations 17 / 18 (gemm/linalg_fn_entry.mojo `_expm`, `_expm_multiply`: the
one C copy of the door's sequence, over the same pkpd table), so there is one C sequence and one kernel.

OPERATIONS: 1 simulate, 2 vpc, 3 npde (PMX_FN_OPERATIONS).

THE C FORM (core/schema/functions/pharmacometrics.json; audit-p3-f5: decided by the caller's SHAPES and value kinds,
never by probing a value): the record columns are vectors of one value per record. A per-subject row (params,
bioavailability, lag, modeled_rate, modeled_duration, initial) and rate_matrix are any-rank arrays ("rank_pack" /
"extents_pack"): the door's `_per_subject` rule on their rank ((width,) shared, (subjects, width), for width 1 also
(subjects,)) and rate_matrix (n, n) shared or (subjects, n, n). `terms` (Python's list of (kind, indices, values)) is
the kinds as a TEXT list (MOJOLEARN_VALUE_TEXTS, its item count lent: audit-p3-f2b SN5) and three arrays: term_shapes
(k, 4) int64, each term's [index count, values' rank, values' extent 0, extent 1 (0 for rank 1)]; term_indices, every
term's indices one after another; term_values, every term's values one after another (row-major), each term's
values read by its stated shape with the door's `_per_subject` rule. vpc's bins is an int or the edges (a union whose
form writes its own word: never a count of 0 read as 'an int'); pi / ci the levels, absent = Python's default
(0.05, 0.5, 0.95) by their given words. simulate and vpc answer RESULTs the entry mints (audit-p3-f3b SN2
"entry_result"; the lane's S11 is this mechanism) with the doors' keys; npde's two test dicts are two arrays of eleven
values in the door's key order (n, mean, variance, skewness, kurtosis, t_statistic, p_mean, p_variance, w_statistic,
p_normality, p_global).

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (PMX_FN_ADDRESSES 32): 0 .. 19 the arrays (simulate: 0 time .. 16 initial, 17 term_shapes, 18
    term_indices, 19 term_values; vpc: 0 time, 1 observed, 2 simulated, 3 stratify, 4 pred, 5 6 7 the lent bins
    edges / pi / ci; npde: 0 observed, 1 simulated, 2 ids), 20 .. 23 the lent texts, 24 .. 29 npde's outputs, 30 the
    pkpd table, 31 the pmx table (the route row's two companions)
  ints (PMX_FN_INTS 120): array k's rows at 2k, its columns at 2k + 1 (k 0 .. 19; simulate's arrays but term_shapes
    have no second axis: their dtype words, core/device_write.mojo `on_device`: every pass and answer then stays there);
    40 .. 43 the texts' byte counts,
    44 the terms' item count, 45 max_steps, 46 max_ss_iter, 47 dense_output, 48 pred_corr, 49 ties, 50 bins (an
    int), 51 bins' form (0 an int, 1 the edges), 52 53 54 the lent edges' / pi's / ci's counts, 55 56 pi / ci given,
    57 .. 63 the ranks of params, rate_matrix, bioavailability, lag, modeled_rate, modeled_duration, initial, 64 ..
    119 their extents (8 each, in that order)
  floats (PMX_FN_FLOATS 12): 0 rtol, 1 atol, 2 max_step, 3 first_step, 4 its given word, 5 ss_rtol, 6 ss_atol,
    7 pred_corr_lower_bnd, 8 lloq, 9 its given word, 10 uloq, 11 its given word (float j is word 120 + j)

CARE: once per call: the doors' passes (parallel where the doors' are: the record pass, the subjects, the rows),
one table call, the RESULT's buffers allocated once at their real size. Nothing per record here beyond the doors'
work; the per-term loop is over the model's terms (at most PK_TERMS_MAX). State: none."""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.result_store import ResultArray
from core.device_lent import device_answer_end
from core.device_write import on_device
from core.lent_call import LentCall  # lane w923
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from pkpd.door_device import PkLent, ROWS_EACH, ROWS_SHARED, ROWS_VALUE, pk_tangent_units_device
from core.fn_f5_shared import (
    f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr, f5_rank_shape, f5_field, f5_addr, f5_mint,
)
from pkpd.pkpd_api import PkpdDriver, PkpdSimRequest
from pkpd.door_run import (
    pk_subject_changes, pk_rows_fill, pk_rows_copy, pk_catalogue_params, pk_catalogue_matrices,
    pk_reorder3, pk_rate_rows, pk_pack_subjects, PK_CAT_NONE, PK_CAT_ONE, PK_CAT_ONE_ORAL, PK_CAT_TWO, PK_CAT_TWO_ORAL,
)
from pkpd.door_run import (  # lane w1116: the tangent units of simulate(sensitivity=...)
    pk_tangent_units, pk_tangent_columns, pk_tangent_offsets, pk_tangent_pack, PK_DIR_INITIAL, PK_DIR_RATE,
    PK_DIR_BIO, PK_DIR_LAG, PK_DIR_MRATE, PK_DIR_MDUR,
    PK_DIR_TERM, PK_DIR_CATALOGUE, PK_DIR_THREE,
)
from pkpd.codes import PK_METHOD_RK45_TANGENT, PK_METHOD_BDF_TANGENT, PK_METHOD_EXPM_TANGENT
from pkpd.codes import (
    PK_NMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS,
    PK_ERR_RECORD, PK_ERR_RATE, PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS,
    PK_ERR_QUEUE, PK_ERR_SINGULAR, PK_ROUTE_IV, PK_ROUTE_ORAL, PK3_PARAMS, PK_TERM_MM, PK_TERM_IDR,
    PK_TERM_TMDD, PK_TERM_ZERO, PK_TERM_TRANSIT, PK_TERM_WORDS, PK_TERMS_MAX, pk_term_params,
)
from pmx.native_words import PMX_OP_STRATA, PMX_OP_VPC, PMX_OP_NPDE
from pmx.words import (
    PMX_DECORR_CHOLESKY, PMX_DECORR_INVERSE, PMX_ERR_NONFINITE, PMX_ERR_NOT_PD, PMX_ERR_PRED_LB,
    PMX_ERR_SUBJECT_SIZE, PMX_MAX_SUBJECT_OBS, PMX_TEST_SLOTS,
    PMX_CENS_OMIT, PMX_CENS_CDF, PMX_CENS_IPRED, PMX_CENS_PPRED, PMX_CENS_LIMIT,
)

comptime PMX_FN_ABI = "mojolearn.pharmacometrics.functions.v1"
comptime PMX_FN_OPERATION_COUNT = 4
comptime PMX_FN_ADDRESSES = 32
comptime PMX_FN_INTS = 120
comptime PMX_FN_FLOATS = 12
comptime PMX_FN_OPERATIONS = "1 simulate -;2 vpc -;3 npde -"

comptime _A_TERM_SHAPES = 17
comptime _A_TERM_INDICES = 18
comptime _A_TERM_VALUES = 19
comptime _A_TEXT0 = 20
comptime _A_TEXT1 = 21
comptime _A_TEXT2 = 22
comptime _A_TEXT3 = 23
comptime _A_OUT = 24
#: simulate (lane w1116): the lent text of `sensitivity` (None: 0), in a slot of npde's outputs, which simulate has
#: none of; its byte count at int 48, a word of vpc's
comptime _A_SENS = 24
comptime _I_SENS = 48
comptime _A_PKPD = 30
comptime _A_PMX = 31
#: vpc and npde: the dtype word of array k (0 .. 4) at 10 + k, slots of the axes of arrays these two do not have (lane
#: w923; core/device_write.mojo DEVICE_ARRAY_BIT where the array is lent on the device)
comptime _I_DTYPE = 10
comptime _I_TEXT0 = 40
comptime _I_TEXT1 = 41
comptime _I_TEXT2 = 42
comptime _I_TEXT3 = 43
comptime _I_TERMS = 44
comptime _I_MAX_STEPS = 45
comptime _I_MAX_SS_ITER = 46
comptime _I_DENSE = 47
comptime _I_PRED_CORR = 48
comptime _I_TIES = 49
comptime _I_BINS = 50
comptime _I_BINS_FORM = 51
comptime _I_BINS_COUNT = 52
comptime _I_PI_COUNT = 53
comptime _I_CI_COUNT = 54
comptime _I_PI_GIVEN = 55
comptime _I_CI_GIVEN = 56
comptime _I_RANK = 57      # the any-rank arrays' ranks (params, rate_matrix, bioavailability .. initial)
#: npde: the draws' seed (random_state, None 0), in the slot of a rank it does not have
comptime _I_SEED = 57
comptime _I_EXTENTS = 64  # their extents, 8 each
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
comptime _INT32_MAX = 2147483647
#: the any-rank arrays' order in the rank / extents slots
comptime _R_PARAMS = 0
comptime _R_RATE = 1
comptime _R_BIO = 2


@always_inline
def _rows(q: F5IntPtr, slot: Int) -> Int:
    return q[unsafe_offset=2 * slot]


@always_inline
def _cols(q: F5IntPtr, slot: Int) -> Int:
    return q[unsafe_offset=2 * slot + 1]


def _ranked(q: F5IntPtr, r: Int) raises -> List[Int]:
    """Any-rank array r's shape as the caller gave it (rank and extents)."""
    return f5_rank_shape(q, _I_RANK + r, _I_EXTENTS + 8 * r)


# ---------------------------------------------------------------- simulate


def _status_text(code: Int) -> String:
    """The door's `_status_text`, its words."""
    if code == PK_ERR_RECORD:
        # lane w802: the steady-state infusion record's II (pkpd/engine.mojo, the module note)
        return ("a malformed record (times must not decrease within a subject; EVID 0-4; CMT 0..n; SS 0-2; ADDL >= 0; "
                + "II > 0 with SS or ADDL; a steady-state infusion, SS with AMT 0 and a RATE, takes II 0 and no ADDL)")
    if code == PK_ERR_RATE:
        return ("an infusion whose RATE is not 0, positive, -1 or -2, or whose modelled rate or duration is not "
                + "positive (a steady-state infusion, SS with AMT 0, takes RATE > 0 or the modelled rate, RATE -1)")
    if code == PK_ERR_DEGENERATE:
        return "rate constants too close to separate (for example KA equal to a disposition rate constant)"
    if code == PK_ERR_MAX_STEPS:
        return "more than max_steps integration steps"
    if code == PK_ERR_TOO_SMALL:
        return "a step size below the smallest representable step"
    if code == PK_ERR_NONFINITE:
        return "a non-finite state"
    if code == PK_ERR_SS:
        return ("a steady state that did not converge in max_ss_iter dosing intervals, or a steady-state infusion "
                + "into a system that does not settle")
    if code == PK_ERR_QUEUE:
        return "more than 32 running infusions or 32 pending dose series"
    if code == PK_ERR_SINGULAR:
        return ("a singular linear system (a steady-state infusion into a system that nothing leaves has no steady "
                + "state)")
    return "an invalid parameter (non-positive clearance or volume, negative bioavailability or lag, or a non-finite value)"


def _column(a: F5IntPtr, q: F5IntPtr, slot: Int, rows: Int, name: String) raises:
    """The door's `_rows` / `_irows` length rule (the C form makes every column a vector)."""
    if a[unsafe_offset=slot] != 0 and _rows(q, slot) != rows:
        raise Error("ValueError: simulate: " + name + " must have one value per record (" + String(rows) + ")")


def _rows_rule(shape: List[Int], s: Int, width: Int, name: String, mut shared: Bool) raises:
    """The door's `_per_subject` shape rule (bindings/pkpd_native_door.mojo:328-336) on the caller's shape:
    (width,) for every subject, (subjects, width), and for width 1 also (subjects,) (shared then only when s == 1)."""
    var nd = len(shape)
    shared = nd == 1 and shape[0] == width
    var each = nd == 2 and shape[0] == s and shape[1] == width
    if width == 1 and nd == 1 and shape[0] == s:
        each = True
        shared = shared and s == 1
    if not shared and not each:
        raise Error("ValueError: simulate: " + name + " must have shape (" + String(width) + ",) or ("
                    + String(s) + ", " + String(width) + ")")


def _per_subject(a: F5IntPtr, q: F5IntPtr, slot: Int, r: Int, s: Int, width: Int, name: String, fill: Float32,
                 dst_address: Int, dst_stride: Int, dst_off: Int, mut lent: PkLent) raises:
    """The door's `_per_subject` over the any-rank array `slot` (its shape r) into the block at `dst_address` (`_block`):
    None (every word `fill`) or the caller's (width,) / (subjects, width) / (subjects,) row by its RANK."""
    if a[unsafe_offset=slot] == 0:
        if lent.there:
            lent.fill_rows(dst_address, 0, ROWS_VALUE, fill, s, width, dst_stride, dst_off)
        else:
            pk_rows_fill(dst_address, s, width, dst_stride, dst_off, fill)
        return
    var shared = False
    _rows_rule(_ranked(q, r), s, width, name, shared)
    if lent.there:
        var src = lent.source(a[unsafe_offset=slot], width if shared else s * width, _dtype(q, slot))
        lent.fill_rows(dst_address, src, ROWS_SHARED if shared else ROWS_EACH, fill, s, width, dst_stride, dst_off)
    else:
        pk_rows_copy(dst_address, a[unsafe_offset=slot], s, width, dst_stride, dst_off, shared)


@always_inline
def _dtype(q: F5IntPtr, slot: Int) -> Int:
    """simulate: array `slot`'s dtype word (core/device_write.mojo), in the slot of the second axis these arrays do not
    have (term_shapes, the one that has it, is a host array)."""
    return q[unsafe_offset=2 * slot + 1]


def _block(mut host: List[Float32], words: Int, mut lent: PkLent) raises -> Int:
    """A block of `words` float32 the passes below fill for the engine: `host` made that long, or in a lent call a room on the
    device, both cleared; its address."""
    if lent.there:
        return lent.room(max(words, 1), True)
    host = List[Float32](length=max(words, 1), fill=Float32(0))
    return Int(host.unsafe_ptr())


def _term_code(kind: String) raises -> Int:
    """The door's `_term_code`, its words."""
    if kind == "michaelis_menten":
        return PK_TERM_MM
    if kind == "indirect_response":
        return PK_TERM_IDR
    if kind == "tmdd":
        return PK_TERM_TMDD
    if kind == "zero_order":
        return PK_TERM_ZERO
    if kind == "transit":
        return PK_TERM_TRANSIT
    raise Error("ValueError: simulate: unknown term " + kind + "; the terms are 'michaelis_menten', "
                + "'indirect_response', 'tmdd', 'zero_order' and 'transit'")


def _method(text: String, model: String) raises -> Int:
    """A linear or catalogue model's method word (the door's two `mname` blocks)."""
    if text == "expm":
        return PK_METHOD_EXPM
    if text == "RK45":
        return PK_METHOD_RK45
    if text == "BDF":
        return PK_METHOD_BDF
    raise Error("ValueError: simulate: method must be 'expm', 'RK45' or 'BDF' for model='" + model + "'")


def _term_kinds(a: F5IntPtr, q: F5IntPtr, mut str_given: Int) raises -> List[String]:
    """The terms' kinds: the TEXT list's items (MOJOLEARN_VALUE_TEXTS: joined by chr(31), the item count lent at int
    44, audit-p3-f2b SN5). A plain TEXT (count 0, not empty) is a str given for the list: `str_given` gets its
    length (Python's len() of it), which the model checks see as that many terms, and the term loop refuses it as
    the door refuses a term that is not a tuple. Absent or an empty list: no terms (Python's default ())."""
    var text = f5_lent_text(a[unsafe_offset=_A_TEXT3], q[unsafe_offset=_I_TEXT3])
    var count = q[unsafe_offset=_I_TERMS]
    var kinds = List[String]()
    str_given = 0
    if count == 0:
        var bytes0 = text.as_bytes()
        for k in range(len(bytes0)):  # small-loop(a str given for the list: its characters, UTF-8 lead bytes)
            if (Int(bytes0[k]) & 0xC0) != 0x80:
                str_given += 1
        return kinds^
    var bytes = text.as_bytes()
    var start = 0
    for k in range(len(bytes)):  # small-loop(the terms' kinds: a few short words)
        if Int(bytes[k]) == 31:
            kinds.append(String(text[byte=start:k]))
            start = k + 1
    kinds.append(String(text[byte=start:len(bytes)]))
    if len(kinds) != count:
        raise Error("RuntimeError: mojolearn core: the terms' TEXT list lent " + String(len(kinds)) + " items, its "
                    + "count says " + String(count))
    return kinds^


def _simulate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PkpdDriver) raises -> List[ResultArray]:
    """The door's `_pk_simulate`, in its order. Arrays: 0 time, 1 amt, 2 id, 3 evid, 4 cmt, 5 rate, 6 ii, 7 ss,
    8 addl, 9 params, 10 rate_matrix, 12 bioavailability, 13 lag, 14 modeled_rate, 15 modeled_duration, 16 initial,
    17 term_shapes, 18 term_indices, 19 term_values. Answers the RESULT's fields (amounts, subject_starts, nfev,
    njev, nlu, nsteps), and with `sensitivity` given (lane w1116: its lent text at address 24, its byte count at int
    48; None: address 0, and nothing below the statistics runs) the field `sensitivities`, (records, states,
    parameters): one tangent unit per (parameter, subject) through the engine once more (pkpd/codes.mojo THE TANGENT
    RUNS; pkpd/door_run.mojo `pk_tangent_units`)."""
    var rows = _rows(q, 0)
    var model = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var route_name = f5_lent_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_I_TEXT1])
    var has_method = a[unsafe_offset=_A_TEXT2] != 0
    var method_text = f5_lent_text(a[unsafe_offset=_A_TEXT2], q[unsafe_offset=_I_TEXT2])
    var str_given = 0
    var kinds = _term_kinds(a, q, str_given)
    var nterms = len(kinds) if str_given == 0 else str_given
    var method: Int
    var route = PK_ROUTE_IV
    var n: Int
    var catalogue = PK_CAT_NONE
    var ka_first = False
    # lane w1116 (sensitivity='params'): the width params was given with, and a catalogue model's parameters as given
    # (its rows below are the rate matrices built from them). Both are words this function already had.
    var params_width = PK3_PARAMS
    var catalogue_given = List[Float32]()
    var catalogue_at = 0  # its address (`_block`)
    if model == "three_compartment":
        if route_name == "oral":
            route = PK_ROUTE_ORAL
        elif route_name != "iv":
            raise Error("ValueError: simulate: route must be 'iv' or 'oral'")
        if has_method and method_text != "analytic":
            raise Error("ValueError: simulate: the three-compartment model is solved in closed form (method='analytic')")
        if a[unsafe_offset=10] != 0 or nterms != 0:
            raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'")
        method = PK_METHOD_ANALYTIC3
        n = 4 if route == PK_ROUTE_ORAL else 3
    elif model == "linear":
        if route_name != "iv":
            raise Error("ValueError: simulate: route applies to model='three_compartment'; dose into any "
                        + "compartment of a linear model with cmt")
        if a[unsafe_offset=9] != 0:
            raise Error("ValueError: simulate: params belongs to model='three_compartment'; a linear model takes "
                        + "rate_matrix and terms")
        if a[unsafe_offset=10] == 0:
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
            if a[unsafe_offset=10] != 0 or nterms != 0:
                raise Error("ValueError: simulate: rate_matrix and terms belong to model='linear'")
            route = PK_ROUTE_ORAL
            method = PK_METHOD_ANALYTIC3
            n = 4
            ka_first = True
        elif catalogue != PK_CAT_NONE:
            if a[unsafe_offset=10] != 0 or nterms != 0:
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
    # the records (the door's order of the columns' refusals): the request names the columns, and the library's own
    # column lays the records out (pkpd/records.mojo)
    _column(a, q, 1, rows, "amt")
    _column(a, q, 5, rows, "rate")
    _column(a, q, 6, rows, "ii")
    _column(a, q, 3, rows, "evid")
    _column(a, q, 4, rows, "cmt")
    _column(a, q, 7, rows, "ss")
    _column(a, q, 8, rows, "addl")
    var columns_f: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=5], a[unsafe_offset=6]]
    var columns_i: List[Int] = [a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=7], a[unsafe_offset=8]]
    if a[unsafe_offset=2] != 0 and _rows(q, 2) != rows:
        raise Error("ValueError: simulate: id must have one value per record (" + String(rows) + ")")
    # an array lent on the device: every pass below runs there (pkpd/door_device.mojo) and the answers stay
    var there = False
    for k in range(_A_TERM_VALUES + 1):  # small-loop(the call's twenty arrays)
        if k != _A_TERM_SHAPES and a[unsafe_offset=k] != 0 and on_device(_dtype(q, k)):
            there = True
    if there and rows < 1:  # (the engine refuses no records; the host passes before it would read the lent arrays)
        raise Error("ValueError: simulate: at least one record is needed")
    var lent = PkLent(there)
    var record_columns = List[Int]()  # a lent call's eight columns on the device: time, amt, rate, ii, evid, cmt, ss, addl
    # the subjects (NONMEM: a new one wherever ID changes)
    var offsets = List[Int32]()
    var id_values = List[Int64]()
    var offsets_at = 0
    var names_at = 0
    var s: Int
    if lent.there:
        var order: List[Int] = [0, 1, 5, 6, 3, 4, 7, 8]
        for k in range(8):  # small-loop(the eight columns)
            var at = lent.source(a[unsafe_offset=order[k]], rows, _dtype(q, order[k]))
            record_columns.append(at)
            if k < 4:
                columns_f[k] = lent.word(at, rows) if at != 0 else 0
            else:
                columns_i[k - 4] = lent.word(at, rows) if at != 0 else 0
        s = lent.subjects(a[unsafe_offset=2], _dtype(q, 2), rows, names_at, offsets_at)
    else:
        offsets.append(Int32(0))
        if a[unsafe_offset=2] != 0:
            id_values.append(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2])[unsafe_offset=0])
            pk_subject_changes(a[unsafe_offset=2], rows, offsets, id_values)
        else:
            id_values.append(Int64(1))
        offsets.append(Int32(rows))
        s = len(offsets) - 1
        offsets_at = Int(offsets.unsafe_ptr())
    # the per-subject parameter rows
    var nparams: Int
    var prm = List[Float32]()
    var prm_at: Int
    var spec = List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))
    if method == PK_METHOD_ANALYTIC3 and not ka_first:
        if a[unsafe_offset=9] == 0:
            raise Error("ValueError: simulate: model='three_compartment' requires params (CL, V1, Q2, V2, Q3, V3, KA)")
        nparams = PK3_PARAMS
        prm_at = _block(prm, s * nparams, lent)
        # the door's peek: the IV route takes the estimator's six values when the LAST axis is six
        var width = PK3_PARAMS
        if route == PK_ROUTE_IV:
            var peek = _ranked(q, _R_PARAMS)
            if len(peek) >= 1 and peek[len(peek) - 1] == PK3_PARAMS - 1:
                width = PK3_PARAMS - 1
        params_width = width
        _per_subject(a, q, 9, _R_PARAMS, s, width, "params", Float32(0), prm_at, nparams, 0, lent)
    elif method == PK_METHOD_ANALYTIC3:
        if a[unsafe_offset=9] == 0:
            raise Error("ValueError: simulate: model='three_compartment_oral' requires params (KA, CL, V1, Q2, V2, "
                        + "Q3, V3)")
        nparams = PK3_PARAMS
        var given = List[Float32]()
        var given_at = _block(given, s * PK3_PARAMS, lent)
        _per_subject(a, q, 9, _R_PARAMS, s, PK3_PARAMS, "params", Float32(0), given_at, PK3_PARAMS, 0, lent)
        prm_at = _block(prm, s * nparams, lent)
        if lent.there:
            lent.reorder3(given_at, prm_at, s)
        else:
            pk_reorder3(given_at, prm_at, s, nparams)
        _ = len(given)
    elif catalogue != PK_CAT_NONE:
        if a[unsafe_offset=9] == 0:
            raise Error("ValueError: simulate: model='" + model + "' requires params (the estimator's theta order)")
        var w = pk_catalogue_params(catalogue)
        # (kept: read again only by a call that asks for sensitivities)
        catalogue_at = _block(catalogue_given, s * w, lent)
        _per_subject(a, q, 9, _R_PARAMS, s, w, "params", Float32(0), catalogue_at, w, 0, lent)
        nparams = n * n
        prm_at = _block(prm, s * nparams, lent)
        var failed: Int
        if lent.there:
            failed = lent.catalogue(catalogue, catalogue_at, w, s, n, prm_at, nparams)
        else:
            failed = pk_catalogue_matrices(catalogue, catalogue_at, w, s, n, prm_at, nparams)
        if failed >= 0:
            raise Error("ValueError: simulate: subject " + String(failed) + ": every parameter of model "
                        + "one_compartment / two_compartment (oral) must be finite and positive")
        params_width = w
    else:
        # rate_matrix by its RANK: (n, n) shared or (subjects, n, n)
        var k = _ranked(q, _R_RATE)
        var kshared = len(k) == 2 and k[0] == k[1]
        var keach = len(k) == 3 and k[0] == s and k[1] == k[2]
        if not kshared and not keach:
            raise Error("ValueError: simulate: rate_matrix must have shape (n, n) or (subjects, n, n)")
        n = k[len(k) - 1]
        if n < 1 or n > PK_NMAX:
            raise Error("ValueError: simulate: up to " + String(PK_NMAX) + " states are supported, got " + String(n))
        if nterms > PK_TERMS_MAX:
            raise Error("ValueError: simulate: at most " + String(PK_TERMS_MAX) + " terms are supported")
        if str_given > 0:
            # a str for the list: its first item is a character, not a tuple (the door's loop, :606-608)
            raise Error("TypeError: simulate: each term is a tuple (kind, indices, values)")
        spec[0] = Int32(nterms)
        # the terms' stated shapes (term_shapes (k, 4) int64: index count, values' rank, extent 0, extent 1)
        if nterms > 0:
            if a[unsafe_offset=_A_TERM_SHAPES] == 0 or _rows(q, _A_TERM_SHAPES) != nterms or _cols(q, _A_TERM_SHAPES) != 4:
                raise Error("ValueError: mojolearn core C API: simulate: term_shapes must be a (" + String(nterms)
                            + ", 4) array, one row per term: index count, the values' rank and two extents")
        var ts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_TERM_SHAPES])
        var ti = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_TERM_INDICES])
        var index_count = _rows(q, _A_TERM_INDICES) if a[unsafe_offset=_A_TERM_INDICES] != 0 else 0
        var value_count = _rows(q, _A_TERM_VALUES) if a[unsafe_offset=_A_TERM_VALUES] != 0 else 0
        var poff = 0
        var iat = 0
        for t in range(nterms):  # small-loop(terms: the model's term list)
            var code = _term_code(kinds[t])
            var want = 1 if code == PK_TERM_MM or code == PK_TERM_ZERO else 3
            var given_count = Int(ts[unsafe_offset=4 * t])
            if given_count != want:
                raise Error("ValueError: simulate: a " + kinds[t] + " term takes " + String(want) + " indices")
            if iat + want > index_count:
                raise Error("ValueError: mojolearn core C API: simulate: term_indices holds " + String(index_count)
                            + " indices, the terms' shapes need more")
            var at = 1 + t * PK_TERM_WORDS
            spec[at] = Int32(code)
            for j in range(want):  # small-loop(terms: the term's state indices)
                spec[at + 1 + j] = ti[unsafe_offset=iat + j]
            iat += want
            spec[at + 4] = Int32(poff)
            poff += pk_term_params(code)
        if iat != index_count:
            raise Error("ValueError: mojolearn core C API: simulate: term_indices holds " + String(index_count)
                        + " indices, the terms take " + String(iat))
        nparams = n * n + poff
        prm_at = _block(prm, s * nparams, lent)
        if lent.there:
            var k_at = lent.source(a[unsafe_offset=10], n * n if kshared else s * n * n, _dtype(q, 10))
            lent.rate_rows(prm_at, k_at, kshared, n, nparams, s)
        else:
            pk_rate_rows(prm_at, a[unsafe_offset=10], kshared, n, nparams, s)
        var values_at = a[unsafe_offset=_A_TERM_VALUES]
        if lent.there:
            values_at = lent.source(values_at, value_count, _dtype(q, _A_TERM_VALUES))
        var vat = 0
        for t in range(nterms):  # small-loop(terms: their parameter rows)
            var at = 1 + t * PK_TERM_WORDS
            var code = Int(spec[at])
            var w = pk_term_params(code)
            var shape = List[Int]()
            var rank = Int(ts[unsafe_offset=4 * t + 1])
            if rank >= 1:
                shape.append(Int(ts[unsafe_offset=4 * t + 2]))
            if rank >= 2:
                shape.append(Int(ts[unsafe_offset=4 * t + 3]))
            if rank < 1 or rank > 2:
                shape.append(0)  # any other rank fails the door's rule below, in its words
            var shared = False
            _rows_rule(shape, s, w, "a " + kinds[t] + " term's values", shared)
            var words = w if shared else s * w
            if vat + words > value_count:
                raise Error("ValueError: mojolearn core C API: simulate: term_values holds " + String(value_count)
                            + " values, the terms' shapes need more")
            var word_at = n * n + Int(spec[at + 4])
            if lent.there:
                lent.fill_rows(prm_at, values_at + 4 * vat, ROWS_SHARED if shared else ROWS_EACH, Float32(0), s, w, nparams, word_at)
            else:
                pk_rows_copy(prm_at, values_at + 4 * vat, s, w, nparams, word_at, shared)
            vat += words
        if vat != value_count:
            raise Error("ValueError: mojolearn core C API: simulate: term_values holds " + String(value_count)
                        + " values, the terms' shapes take " + String(vat))
    var dmod = List[Float32]()
    var dmod_at = _block(dmod, s * 4 * n, lent)
    _per_subject(a, q, 12, _R_BIO, s, n, "bioavailability", Float32(1.0), dmod_at, 4 * n, 0, lent)
    _per_subject(a, q, 13, _R_BIO + 1, s, n, "lag", Float32(0), dmod_at, 4 * n, n, lent)
    _per_subject(a, q, 14, _R_BIO + 2, s, n, "modeled_rate", Float32(0), dmod_at, 4 * n, 2 * n, lent)
    _per_subject(a, q, 15, _R_BIO + 3, s, n, "modeled_duration", Float32(0), dmod_at, 4 * n, 3 * n, lent)
    var x0 = List[Float32]()
    var x0_at = _block(x0, s * n, lent)
    _per_subject(a, q, 16, _R_BIO + 4, s, n, "initial", Float32(0), x0_at, n, 0, lent)
    # the solver options (the door's checks)
    var rtol = f[unsafe_offset=_F_RTOL]
    var atol = f[unsafe_offset=_F_ATOL]
    var max_step = f[unsafe_offset=_F_MAX_STEP]
    var first_given = f[unsafe_offset=_F_FIRST_GIVEN] != 0.0   # the union's none form writes 0 (first_step=None)
    var first_step = f[unsafe_offset=_F_FIRST] if first_given else 0.0
    var dense = q[unsafe_offset=_I_DENSE] != 0
    var max_steps = q[unsafe_offset=_I_MAX_STEPS]
    var ss_rtol = f[unsafe_offset=_F_SS_RTOL]
    var ss_atol = f[unsafe_offset=_F_SS_ATOL]
    var max_ss_iter = q[unsafe_offset=_I_MAX_SS_ITER]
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
    # THE RESULT, minted here at its real size: amounts (records, states), the subjects' fields
    var fields = List[ResultArray]()
    var amounts_at: Int
    var stats = List[Int32]()
    var stats_at: Int
    if lent.there:
        amounts_at = lent.rooms.make(String("amounts"), MEMBER_F32, [rows, n], 4 * rows * n, 0)
        stats_at = lent.room(s * PK_STAT_WORDS)
    else:
        fields.append(f5_field("amounts", MEMBER_F32, [rows, n], True))
        amounts_at = f5_addr(fields[0])
        stats = List[Int32](length=max(s * PK_STAT_WORDS, 1), fill=Int32(0))
        stats_at = Int(stats.unsafe_ptr())
    var request = PkpdSimRequest(Int(columns_f.unsafe_ptr()), Int(columns_i.unsafe_ptr()), lent.word(offsets_at, s + 1),
                                 lent.word(prm_at, s * nparams), lent.word(dmod_at, s * 4 * n), lent.word(x0_at, s * n),
                                 Int(spec.unsafe_ptr()), lent.word(amounts_at, rows * n),
                                 lent.word(stats_at, s * PK_STAT_WORDS), method, route, n,
                                 s, rows, nparams, 1 if dense else 0, max_steps, max_ss_iter, rtol, atol, max_step,
                                 first_step, ss_rtol, ss_atol)
    var failed = driver.sim(request)
    _ = len(columns_f)
    _ = len(columns_i)
    _ = len(prm)
    _ = len(dmod)
    _ = len(x0)
    _ = len(spec)
    var code = 0
    var row = 0
    if lent.there:
        failed = lent.failure(stats_at, s, code, row)
    elif failed >= 0:
        code = Int(stats[failed * PK_STAT_WORDS])
        row = Int(stats[failed * PK_STAT_WORDS + 1])
    if failed >= 0:
        var who = lent.name(names_at, failed) if lent.there else String(id_values[failed])
        raise Error("ValueError: simulate: subject " + String(failed) + " (ID " + who
                    + "), record " + String(row) + ": " + _status_text(code))
    var count_names: List[String] = [String("subject_starts"), String("nfev"), String("njev"), String("nlu"), String("nsteps")]
    var count_addr = List[Int]()
    for k in range(5):  # small-loop(the subjects' five columns)
        if lent.there:
            count_addr.append(lent.rooms.make(count_names[k].copy(), MEMBER_I32, [s], 4 * s, 0))
        else:
            fields.append(f5_field(count_names[k].copy(), MEMBER_I32, [s], True))
            count_addr.append(f5_addr(fields[k + 1]))
    if lent.there:
        lent.copy(count_addr[0], offsets_at, s)
        lent.pack_stats(stats_at, count_addr[1], count_addr[2], count_addr[3], count_addr[4], s)
    else:
        pk_pack_subjects(stats_at, offsets_at, Int(count_addr.unsafe_ptr()) + 8, count_addr[0], s)
    _ = len(count_addr)
    _ = len(stats)
    _ = len(offsets)
    # lane w1116: THE SENSITIVITIES, an output of a call that asks (sensitivity=...); every other call ends here as it did
    if a[unsafe_offset=_A_SENS] != 0:
        var group_text = f5_lent_text(a[unsafe_offset=_A_SENS], q[unsafe_offset=_I_SENS])
        var three = method == PK_METHOD_ANALYTIC3
        var group = PK_DIR_INITIAL
        var dirs = n
        if group_text == "initial":
            pass
        elif group_text == "params":
            if three:
                group = PK_DIR_THREE
                dirs = params_width
            elif catalogue != PK_CAT_NONE:
                group = PK_DIR_CATALOGUE
                dirs = params_width
            else:
                raise Error("ValueError: simulate: sensitivity='params' is for a model that takes params; a linear "
                            + "model's parameters are 'rate_matrix' and 'terms'")
        elif group_text == "rate_matrix":
            if three or catalogue != PK_CAT_NONE:
                raise Error("ValueError: simulate: sensitivity='rate_matrix' is for model='linear'; model='" + model
                            + "' takes params")
            group = PK_DIR_RATE
            dirs = n * n
        elif group_text == "terms":
            if three or catalogue != PK_CAT_NONE or nparams <= n * n:
                raise Error("ValueError: simulate: sensitivity='terms' is for a linear model with terms")
            group = PK_DIR_TERM
            dirs = nparams - n * n
        elif group_text == "bioavailability":
            # lane w1116c: one direction a compartment; the engine's tangent units give the derivative's
            # compartments each dose's own derivative (pkpd/engine.mojo THE DOSE DIRECTIONS)
            group = PK_DIR_BIO
        elif group_text == "lag":
            group = PK_DIR_LAG
        elif group_text == "modeled_rate":
            # audit w1116a: the modelled rate and the modelled duration, two more of the engine's dose directions
            group = PK_DIR_MRATE
        elif group_text == "modeled_duration":
            group = PK_DIR_MDUR
        else:
            raise Error("ValueError: simulate: sensitivity must be None, 'params', 'rate_matrix', 'terms', "
                        + "'initial', 'bioavailability', 'lag', 'modeled_rate' or 'modeled_duration'")
        var linear = three or method == PK_METHOD_EXPM
        var tangent_method = PK_METHOD_EXPM_TANGENT
        if method == PK_METHOD_RK45:
            tangent_method = PK_METHOD_RK45_TANGENT
        elif method == PK_METHOD_BDF:
            tangent_method = PK_METHOD_BDF_TANGENT
        var n2 = 2 * n
        var units = dirs * s
        var unit_rows = dirs * rows
        var unit_params = n2 * n2 if linear else 2 * nparams
        if lent.there:
            _lent_sensitivities(lent, driver, request, group, group_text, three, catalogue, ka_first, linear, dirs, s, nparams,
                                prm_at, catalogue_at, params_width, dmod_at, x0_at, unit_params, record_columns, offsets_at,
                                names_at, tangent_method)
            _ = len(spec)
            _ = len(stats)  # (`request` holds its address)
            _ = len(record_columns)
            _lent_end(lent, amounts_at, rows * n, fields)
            return fields^
        var unit_prm = List[Float32](length=units * unit_params, fill=Float32(0))
        var unit_dmod = List[Float32](length=units * 4 * n2, fill=Float32(0))
        var unit_x0 = List[Float32](length=units * n2, fill=Float32(0))
        pk_tangent_units(group, three, catalogue, ka_first, linear, n, s, dirs, prm_at, nparams,
                         catalogue_at, params_width, dmod_at, x0_at, Int(unit_prm.unsafe_ptr()), unit_params,
                         Int(unit_dmod.unsafe_ptr()), Int(unit_x0.unsafe_ptr()), nparams)
        _ = len(prm)
        _ = len(catalogue_given)
        _ = len(dmod)
        _ = len(x0)
        # the records once per direction: each given column repeated (a column not given stays not given)
        var f_time = List[Float32](length=unit_rows, fill=Float32(0))
        var f_amt = List[Float32](length=unit_rows if columns_f[1] != 0 else 1, fill=Float32(0))
        var f_rate = List[Float32](length=unit_rows if columns_f[2] != 0 else 1, fill=Float32(0))
        var f_ii = List[Float32](length=unit_rows if columns_f[3] != 0 else 1, fill=Float32(0))
        var i_evid = List[Int32](length=unit_rows if columns_i[0] != 0 else 1, fill=Int32(0))
        var i_cmt = List[Int32](length=unit_rows if columns_i[1] != 0 else 1, fill=Int32(0))
        var i_ss = List[Int32](length=unit_rows if columns_i[2] != 0 else 1, fill=Int32(0))
        var i_addl = List[Int32](length=unit_rows if columns_i[3] != 0 else 1, fill=Int32(0))
        var unit_columns_f: List[Int] = [
            Int(f_time.unsafe_ptr()), Int(f_amt.unsafe_ptr()) if columns_f[1] != 0 else 0,
            Int(f_rate.unsafe_ptr()) if columns_f[2] != 0 else 0, Int(f_ii.unsafe_ptr()) if columns_f[3] != 0 else 0,
        ]
        var unit_columns_i: List[Int] = [
            Int(i_evid.unsafe_ptr()) if columns_i[0] != 0 else 0, Int(i_cmt.unsafe_ptr()) if columns_i[1] != 0 else 0,
            Int(i_ss.unsafe_ptr()) if columns_i[2] != 0 else 0, Int(i_addl.unsafe_ptr()) if columns_i[3] != 0 else 0,
        ]
        pk_tangent_columns(Int(columns_f.unsafe_ptr()), Int(columns_i.unsafe_ptr()), rows, dirs,
                           Int(unit_columns_f.unsafe_ptr()), Int(unit_columns_i.unsafe_ptr()))
        _ = len(columns_f)
        _ = len(columns_i)
        var unit_offsets = List[Int32](length=units + 1, fill=Int32(0))
        pk_tangent_offsets(offsets_at, s, rows, dirs, Int(unit_offsets.unsafe_ptr()))
        _ = len(offsets)
        var unit_out = List[Float32](length=unit_rows * n2, fill=Float32(0))
        var unit_stats = List[Int32](length=units * PK_STAT_WORDS, fill=Int32(0))
        var tangent = PkpdSimRequest(Int(unit_columns_f.unsafe_ptr()), Int(unit_columns_i.unsafe_ptr()),
                                     Int(unit_offsets.unsafe_ptr()), Int(unit_prm.unsafe_ptr()),
                                     Int(unit_dmod.unsafe_ptr()), Int(unit_x0.unsafe_ptr()), Int(spec.unsafe_ptr()),
                                     Int(unit_out.unsafe_ptr()), Int(unit_stats.unsafe_ptr()), tangent_method, route,
                                     n2, units, unit_rows, unit_params, 1 if dense else 0, max_steps, max_ss_iter,
                                     rtol, atol, max_step, first_step, ss_rtol, ss_atol)
        var unit_failed = driver.sim(tangent)
        _ = len(f_time)
        _ = len(f_amt)
        _ = len(f_rate)
        _ = len(f_ii)
        _ = len(i_evid)
        _ = len(i_cmt)
        _ = len(i_ss)
        _ = len(i_addl)
        _ = len(unit_columns_f)
        _ = len(unit_columns_i)
        _ = len(unit_offsets)
        _ = len(unit_prm)
        _ = len(unit_dmod)
        _ = len(unit_x0)
        _ = len(spec)
        if unit_failed >= 0:
            var unit_code = Int(unit_stats[unit_failed * PK_STAT_WORDS])
            raise Error("ValueError: simulate: the sensitivities of subject " + String(unit_failed % s) + " (ID "
                        + String(id_values[unit_failed % s]) + ") with respect to parameter "
                        + String(unit_failed // s) + " of '" + group_text + "': " + _status_text(unit_code))
        _ = len(unit_stats)
        fields.append(f5_field("sensitivities", MEMBER_F32, [rows, n, dirs], False))
        pk_tangent_pack(Int(unit_out.unsafe_ptr()), rows, n, dirs, f5_addr(fields[len(fields) - 1]))
        _ = len(unit_out)
    if lent.there:
        _lent_end(lent, amounts_at, rows * n, fields)
    lent.keep()  # (its rooms were read by the runs above)
    return fields^


def _lent_end(mut lent: PkLent, amounts: Int, words: Int, mut fields: List[ResultArray]) raises:
    """The end of a lent simulation: the amounts published, the one wait, the answers handed over (the counts are whole
    numbers; the sensitivities were published where they were made)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_answer_end(sequence_ctx(), amounts, words, MEMBER_F32)
    lent.rooms.give_into(fields)
    lent.keep()


def _lent_sensitivities(mut lent: PkLent, driver: PkpdDriver, r: PkpdSimRequest, group: Int, group_text: String, three: Bool,
                        code: Int, ka_first: Bool, linear: Bool, dirs: Int, s: Int, nparams: Int, prm: Int, given: Int,
                        given_w: Int, dmod: Int, x0: Int, unit_params: Int, columns: List[Int], offsets: Int, names: Int,
                        tangent_method: Int) raises:
    """`_simulate`'s sensitivities in a lent call: the same tangent units laid out, run and packed on the device
    (pkpd/door_device.mojo); `r` is the call's own request (its terms and options)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var n = r.n
        var rows = r.rows
        var n2 = 2 * n
        var units = dirs * s
        var unit_rows = dirs * rows
        var unit_prm = lent.room(units * unit_params)
        var unit_dmod = lent.room(units * 4 * n2)
        var unit_x0 = lent.room(units * n2)
        pk_tangent_units_device(lent, group, three, code, ka_first, linear, n, s, dirs, prm, nparams, given, given_w, dmod, x0,
                                unit_prm, unit_params, unit_dmod, unit_x0, nparams)
        var tiled = List[Int]()
        lent.tangent_columns(columns, rows, dirs, tiled)
        var columns_f = List[Int]()
        var columns_i = List[Int]()
        for k in range(8):  # small-loop(the record columns)
            var word = lent.word(tiled[k], unit_rows) if tiled[k] != 0 else 0
            if k < 4:
                columns_f.append(word)
            else:
                columns_i.append(word)
        var unit_offsets = lent.tangent_offsets(offsets, s, rows, dirs)
        var unit_out = lent.room(unit_rows * n2)
        var unit_stats = lent.room(units * PK_STAT_WORDS)
        _ = driver.sim(PkpdSimRequest(
            Int(columns_f.unsafe_ptr()), Int(columns_i.unsafe_ptr()), lent.word(unit_offsets, units + 1),
            lent.word(unit_prm, units * unit_params), lent.word(unit_dmod, units * 4 * n2), lent.word(unit_x0, units * n2),
            r.terms, lent.word(unit_out, unit_rows * n2), lent.word(unit_stats, units * PK_STAT_WORDS), tangent_method,
            r.route, n2, units, unit_rows, unit_params, r.dense, r.max_steps, r.max_ss_iter, r.rtol, r.atol, r.max_step,
            r.first_step, r.ss_rtol, r.ss_atol))
        _ = len(columns_f)
        _ = len(columns_i)
        var status = 0
        var row = 0
        var failed = lent.failure(unit_stats, units, status, row)
        if failed >= 0:
            raise Error("ValueError: simulate: the sensitivities of subject " + String(failed % s) + " (ID "
                        + lent.name(names, failed % s) + ") with respect to parameter " + String(failed // s) + " of '"
                        + group_text + "': " + _status_text(status))
        var answer = lent.rooms.make(String("sensitivities"), MEMBER_F32, [rows, n, dirs], 4 * rows * n * dirs, 0)
        lent.tangent_pack(unit_out, rows, n, dirs, answer)
        device_answer_end(sequence_ctx(), answer, rows * n * dirs, MEMBER_F32, False)  # (`_lent_end` waits)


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


def _probs(address: Int, count: Int, given: Bool, name: String, where: String) raises -> List[Float32]:
    """The door's `_pm_probs` over the lent levels: every level in [0, 1], as float32 words. Not given (its word 0):
    Python's default (0.05, 0.5, 0.95) (bindings/mojolearn/_pmx_diagnostics.py:21); an empty list given is empty."""
    var dst = List[Float32](capacity=3)
    if not given:
        dst.append(Float32(0.05))
        dst.append(Float32(0.5))
        dst.append(Float32(0.95))
        return dst^
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(count):  # small-loop(the requested levels: a parameter, not the data)
        var v = Float32(src[unsafe_offset=i])
        if not (v >= Float32(0)) or not (v <= Float32(1)):
            raise Error("ValueError: mojolearn " + where + ": every value of " + name + " must be in [0, 1]")
        dst.append(v)
    return dst^


def _limit(f: F5FloatPtr, value: Int, given: Int, name: String, where: String, below: Bool) raises -> Float64:
    """The door's `_pm_limit`: None (its given word 0) is -inf (below) or +inf (above) once narrowed, else a finite
    real."""
    if f[unsafe_offset=given] == 0.0:
        return Float64(-1e308) if below else Float64(1e308)
    var v = f[unsafe_offset=value]
    if v != v or v > Float64(3.4e38) or v < Float64(-3.4e38):
        raise Error("ValueError: mojolearn " + where + ": " + name + " must be finite")
    return v


def _vpc(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall) raises -> List[ResultArray]:
    """The door's `_pm_vpc`, in its order. Arrays: 0 time, 1 observed, 2 simulated, 3 stratify, 4 pred; lent: 5
    bins' edges, 6 pi, 7 ci. Answers the RESULT's fields (their shapes follow the strata the table counts)."""
    var where = String("vpc")
    var n = _rows(q, 0)
    if _rows(q, 1) != n:
        raise Error("ValueError: mojolearn vpc: observed has " + String(_rows(q, 1)) + " values, time has " + String(n))
    if _cols(q, 2) != n:
        raise Error("ValueError: mojolearn vpc: simulated must have shape (n_replicates, " + String(n)
                    + "), got second dimension " + String(_cols(q, 2)))
    var n_rep = _rows(q, 2)
    # bins: the union's form word says which (an int, or the edges), never a count
    var explicit = q[unsafe_offset=_I_BINS_FORM] != 0
    var n_bins = 0
    var edges_in = List[Float32](length=1, fill=Float32(0))
    if not explicit:
        n_bins = q[unsafe_offset=_I_BINS]
        if n_bins < 1:
            raise Error("ValueError: mojolearn vpc: bins must be at least 1")
    else:
        n_bins = q[unsafe_offset=_I_BINS_COUNT] - 1
        if n_bins < 1:
            raise Error("ValueError: mojolearn vpc: bins as edges needs at least two values")
        edges_in = List[Float32](capacity=n_bins + 1)
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])
        for i in range(n_bins + 1):  # small-loop(the bin edges: a parameter, not the data)
            var e = Float32(src[unsafe_offset=i])
            if e != e or e > Float32(3.4e38) or e < Float32(-3.4e38):
                raise Error("ValueError: mojolearn vpc: the bin edges must be finite")
            if i > 0 and not (e > edges_in[i - 1]):
                raise Error("ValueError: mojolearn vpc: the bin edges must be strictly increasing")
            edges_in.append(e)
    var pi = _probs(a[unsafe_offset=6], q[unsafe_offset=_I_PI_COUNT], q[unsafe_offset=_I_PI_GIVEN] != 0, "pi", where)
    var ci = _probs(a[unsafe_offset=7], q[unsafe_offset=_I_CI_COUNT], q[unsafe_offset=_I_CI_GIVEN] != 0, "ci", where)
    var correct = q[unsafe_offset=_I_PRED_CORR] != 0
    var pred_stub = List[Float32](length=1, fill=Float32(0))
    var pred_at = Int(pred_stub.unsafe_ptr())
    if correct:
        if a[unsafe_offset=4] == 0:
            raise Error("ValueError: mojolearn vpc: pred_corr=True needs pred, the population predictions")
        if _rows(q, 4) != n:
            raise Error("ValueError: mojolearn vpc: pred has " + String(_rows(q, 4)) + " values, time has " + String(n))
    var lower = f[unsafe_offset=_F_LOWER]
    var lloq = _limit(f, _F_LLOQ, _F_LLOQ_GIVEN, "lloq", where, True)
    var uloq = _limit(f, _F_ULOQ, _F_ULOQ_GIVEN, "uloq", where, False)
    var mid_text = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var mid_mode = 0
    if mid_text == "middle":
        mid_mode = 1
    elif mid_text != "mean":
        raise Error("ValueError: mojolearn vpc: bin_mid must be one of 'mean', 'middle', got '" + mid_text + "'")
    var n_strata = 1
    var strata_stub = List[Int32](length=1, fill=Int32(0))
    var strata_at = Int(strata_stub.unsafe_ptr())
    # (lane w923) the arrays lent on the device are read there, and the answers of such a call stay there
    var lent = LentCall()
    var time_at = lent.lend(a[unsafe_offset=0], n, q[unsafe_offset=_I_DTYPE])
    var observed_at = lent.lend(a[unsafe_offset=1], n, q[unsafe_offset=_I_DTYPE + 1])
    var simulated_at = lent.lend(a[unsafe_offset=2], n_rep * n, q[unsafe_offset=_I_DTYPE + 2])
    if correct:
        pred_at = lent.lend(a[unsafe_offset=4], n, q[unsafe_offset=_I_DTYPE + 4])
    if a[unsafe_offset=3] != 0:
        if _rows(q, 3) != n:
            raise Error("ValueError: mojolearn vpc: stratify has " + String(_rows(q, 3)) + " values, time has "
                        + String(n))
        strata_at = lent.lend(a[unsafe_offset=3], n, q[unsafe_offset=_I_DTYPE + 3])
        n_strata = native_descriptor_call(table, PMX_OP_STRATA, [strata_at], [n], List[Float64]())
        if n_strata < 1:
            raise Error("ValueError: mojolearn vpc: stratify must hold non-negative integer codes")
    var G = n_strata * n_bins
    var P = len(pi)
    var C = len(ci)
    if n_rep * n >= _INT32_MAX or n_rep * G * P >= _INT32_MAX:
        raise Error("ValueError: mojolearn vpc: n_replicates times the observations or the bins exceeds 2^31")
    var fields = List[ResultArray]()
    var o0 = lent.field(fields, "bin_edges", MEMBER_F32, [n_bins + 1], True)
    var o1 = lent.field(fields, "bin_count", MEMBER_I32, [n_strata, n_bins], True)
    var o2 = lent.field(fields, "bin_mid", MEMBER_F32, [n_strata, n_bins], True)
    var o3 = lent.field(fields, "obs_quantiles", MEMBER_F32, [n_strata, n_bins, P], True)
    var o4 = lent.field(fields, "sim_quantiles", MEMBER_F32, [n_rep, n_strata, n_bins, P], True)
    var o5 = lent.field(fields, "sim_quantiles_ci", MEMBER_F32, [n_strata, n_bins, P, C], True)
    var o6 = lent.field(fields, "obs_blq_fraction", MEMBER_F32, [n_strata, n_bins], True)
    var o7 = lent.field(fields, "sim_blq_fraction_ci", MEMBER_F32, [n_strata, n_bins, C], True)
    var o8 = lent.field(fields, "pred_bin_median", MEMBER_F32, [n_strata, n_bins], True)
    var h = len(fields)  # the host fields so far: 9, or 0 where they stay on the device
    fields.append(f5_field("pi", MEMBER_F32, [P], True))
    fields.append(f5_field("ci", MEMBER_F32, [C], True))
    if P > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[h])),
                      src=pi.unsafe_ptr(), count=P)
    if C > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[h + 1])),
                      src=ci.unsafe_ptr(), count=C)
    var code = native_descriptor_call(table, PMX_OP_VPC,
        [time_at, observed_at, simulated_at, pred_at, strata_at, Int(edges_in.unsafe_ptr()), Int(pi.unsafe_ptr()),
         Int(ci.unsafe_ptr()), o0, o1, o2, o3, o4, o5, o6, o7, o8],
        [n, n_rep, n_strata, n_bins, P, C, 1 if explicit else 0, 1 if correct else 0, mid_mode], [lower, lloq, uloq])
    _ = len(edges_in)
    _ = len(pi)
    _ = len(ci)
    _ = len(pred_stub)
    _ = len(strata_stub)
    _pm_raise(code, where)
    lent.end(fields)
    lent.keep()
    return fields^


def _npde(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall) raises -> List[ResultArray]:
    """The door's `_pm_npde`, in its order. Arrays: 0 observed, 1 simulated, 2 ids, 3 ipred; outputs npde, npd, pde, pd,
    npde_tests, npd_tests (the two dicts' eleven values each, in the door's key order). An output whose address is 0 (a
    call that was lent an array on the device; lane w923) is a field of the RESULT, answered here: npde, npd, pde and pd
    on the device, the two test blocks on the host. None for a call of host arrays."""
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
    var decorr = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var method = 0
    # 'polar' (lane w1091): V = C'C by Cholesky and C = U H, U orthogonal and H symmetric positive definite, so H H = C'C = V:
    # H is V's one symmetric square root, the matrix 'inverse' takes by its eigenvalues. Two words, one body
    if decorr == "inverse" or decorr == "polar":
        method = 1
    elif decorr != "cholesky":
        raise Error("ValueError: mojolearn npde: decorr_method must be one of 'cholesky', 'inverse', 'polar', got '"
                    + decorr + "'")
    var lloq = _limit(f, _F_LLOQ, _F_LLOQ_GIVEN, "lloq", where, True)
    var cens = f5_lent_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_I_TEXT1])
    var censored = PMX_CENS_OMIT
    if cens == "cdf":
        censored = PMX_CENS_CDF
    elif cens == "ipred":
        censored = PMX_CENS_IPRED
        if a[unsafe_offset=3] == 0:
            raise Error("ValueError: mojolearn npde: cens_method='ipred' needs ipred, the individual predictions")
        if _rows(q, 3) != n:
            raise Error("ValueError: mojolearn npde: ipred has " + String(_rows(q, 3)) + " values, observed has " + String(n))
    elif cens == "ppred":
        censored = PMX_CENS_PPRED
    elif cens == "fix":
        censored = PMX_CENS_LIMIT
    elif cens != "omit":
        raise Error("ValueError: mojolearn npde: cens_method must be one of 'omit', 'cdf', 'ipred', 'ppred', 'fix', "
                    + "got '" + cens + "'")
    if censored != PMX_CENS_IPRED and a[unsafe_offset=3] != 0:
        raise Error("ValueError: mojolearn npde: ipred is read by cens_method='ipred' only")
    if f[unsafe_offset=_F_LLOQ_GIVEN] == 0.0:
        censored = PMX_CENS_OMIT  # no limit: no observation is under it
    if k * n >= _INT32_MAX:
        raise Error("ValueError: mojolearn npde: n_replicates times the observations exceeds 2^31")
    var tests = List[Float32](length=2 * PMX_TEST_SLOTS, fill=Float32(0))
    var lent = LentCall()
    var fields = List[ResultArray]()
    var observed_at = lent.lend(a[unsafe_offset=0], n, q[unsafe_offset=_I_DTYPE])
    var simulated_at = lent.lend(a[unsafe_offset=1], k * n, q[unsafe_offset=_I_DTYPE + 1])
    var ids_at = lent.lend(a[unsafe_offset=2], n, q[unsafe_offset=_I_DTYPE + 2])
    var ipred_at = lent.lend(a[unsafe_offset=3], n, q[unsafe_offset=_I_DTYPE + 3]) if censored == PMX_CENS_IPRED else 0
    var npde_at = a[unsafe_offset=_A_OUT] if a[unsafe_offset=_A_OUT] != 0 else lent.field(fields, "npde", MEMBER_F32, [n], False)
    var npd_at = a[unsafe_offset=_A_OUT + 1] if a[unsafe_offset=_A_OUT + 1] != 0 else lent.field(fields, "npd", MEMBER_F32, [n], False)
    var pde_at = a[unsafe_offset=_A_OUT + 2] if a[unsafe_offset=_A_OUT + 2] != 0 else lent.field(fields, "pde", MEMBER_F32, [n], False)
    var pd_at = a[unsafe_offset=_A_OUT + 3] if a[unsafe_offset=_A_OUT + 3] != 0 else lent.field(fields, "pd", MEMBER_F32, [n], False)
    var code = native_descriptor_call(table, PMX_OP_NPDE,
        [observed_at, simulated_at, ids_at, pd_at, pde_at, npd_at, npde_at, Int(tests.unsafe_ptr()), ipred_at],
        [n, k, PMX_DECORR_CHOLESKY if method == 0 else PMX_DECORR_INVERSE, censored, q[unsafe_offset=_I_TIES],
         q[unsafe_offset=_I_SEED]], [lloq])
    _pm_raise(code, where)
    var npde_tests_at = a[unsafe_offset=_A_OUT + 4]
    if npde_tests_at == 0:
        fields.append(f5_field("npde_tests", MEMBER_F32, [PMX_TEST_SLOTS], False))
        npde_tests_at = f5_addr(fields[len(fields) - 1])
    var npd_tests_at = a[unsafe_offset=_A_OUT + 5]
    if npd_tests_at == 0:
        fields.append(f5_field("npd_tests", MEMBER_F32, [PMX_TEST_SLOTS], False))
        npd_tests_at = f5_addr(fields[len(fields) - 1])
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=npde_tests_at),
                  src=tests.unsafe_ptr(), count=PMX_TEST_SLOTS)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=npd_tests_at),
                  src=tests.unsafe_ptr().unsafe_offset(PMX_TEST_SLOTS), count=PMX_TEST_SLOTS)
    _ = len(tests)
    lent.end(fields)
    lent.keep()
    return fields^


def pmx_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PMX_FN_ADDRESSES or np != PMX_FN_INTS or nf != PMX_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: pharmacometrics function entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == 2 or operation == 3:
            var table = f5_companion(a[unsafe_offset=_A_PMX])
            if operation == 2:
                f5_mint(_vpc(a, q, f, table), result)   # audit-p3-f3b SN2 "entry_result"
                return 0
            var fields = _npde(a, q, f, table)
            if len(fields) > 0:
                f5_mint(fields^, result)
            else:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
            return 0
        if operation != 1:
            raise Error("RuntimeError: mojolearn.pharmacometrics: unknown operation " + String(operation))
        var driver = PkpdDriver(f5_companion(a[unsafe_offset=_A_PKPD]))
        var mode = driver.mode()
        if mode != 0 and mode != 1:
            raise Error("pkpd native provider: unsupported compiled numeric mode")
        f5_mint(_simulate(a, q, f, driver), result)   # audit-p3-f3b SN2 "entry_result"
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
