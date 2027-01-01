# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PHARMADEV FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work bindings/pharmadev_native_door.mojo does between its UNPACK and the table
"mojolearn.pharmadev.native.v1" (its subject grouping, per-subject values, requests, failure words and the PACK of
the result columns), as typed Mojo the generic C function call reaches through core/function_rows_f5.mojo.
Python-free. The door's core bodies are CALLED (pkpd/door_run.mojo `pk_subject_changes`;
pharmadev/door_run.mojo `pd_fill_rows`, `pd_broadcast_rows`, `pd_unit_bioavailability`, `pd_pack_points`,
`pd_pack_curves`, `pd_pack_stats`; pharmadev/pharmadev_api.mojo `PdDriver` and its requests); what the door holds
in its own text (the argument rules, the result-column names, the failure sentences: lines 120-801) is here with
its words, and THE PYTHON PASS switches the door to this file's `pharmadev_fn_run` and deletes its copy.

OPERATIONS: 1 nca, 2 bioequivalence, 3 drm, 4 pbpk_simulate (PHARMADEV_FN_OPERATIONS).

THE C FORM (core/schema/functions/pharmadev.json; audit-p3-f5): every record column is a vector of one value per
record (subject IDs int64). A per-subject value (nca's dose and duration; pbpk_simulate's physiology,
bioavailability, lag, initial) is an OPTIONAL ARRAY ARGUMENT OF ANY RANK (the ABI 9 ranked form: "rank_pack" /
"extents_pack"): absent is Python's None, rank 0 a number, rank 1 / rank 2 Python's (width,) / (subjects,) /
(subjects, width), decided by the caller's RANK exactly as the door's `pd_per_unit` / `_pd_fill_rows` decide it
(audit-p3-f5: the lane's lent numbers lost the rank and decided (width,) against (subjects, width) from a COUNT).
bioequivalence's test / reference and drm's start are "[n] or [n,k]" with their rank packed (Python's 1-D / 2-D
rules; a (n, 1) matrix is not a vector). Every function answers a RESULT the ENTRY MINTS (audit-p3-f3b SN2
"entry_result"; the lane's S11 is this one mechanism) with the door's dict keys, dtypes and shapes: the per-subject
and per-curve columns at their real length, the uint8 flags (bioequivalent, converged) as uint8.

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (PHARMADEV_FN_ADDRESSES 25): 0 .. 8 the record arrays (conc / test / dose of the operation, ...),
    9 .. 21 the per-subject arrays (nca: 9 dose, 10 duration; pbpk_simulate: 9 volumes .. 21 initial), 22 the
    column's pharmadev table (the route row's companion), 23 24 the lent texts
  ints (PHARMADEV_FN_INTS 154): 0 .. 17 the record arrays' axes (array k at 2k, 2k + 1; nca,
    bioequivalence and drm: 10 .. 13 the dtype words of arrays 0 .. 3), 18 .. 30 the per-subject
    arrays' ranks (bioequivalence: 18 test's, 19 reference's; drm: 18 start's), 31 min_hl_points / max_it /
    max_steps, 32 allow_tmax_in_half_life / max_ss_iter, 33 first_tmax / dense_output, 34 35 the texts' byte
    counts, 36 unused, 37 .. 140 the per-subject arrays' extents (array 9 + j at 37 + 8 j); pbpk_simulate's dtype words
    (core/device_write.mojo `on_device`: every pass and answer then stays there): record array k's at 2k + 1, the second
    axis it does not have, per-subject array 9 + j's at 141 + j
  floats (PHARMADEV_FN_FLOATS 7): 0 .. 6 the operation's floats (_F_X0 ..)

CARE: once per call: the door's grouping pass (parallel), the door's fills (parallel; an array given in the entry's
dtype is read in place: no copy), one table call, the RESULT's fields allocated once at their real size and filled by
the body or the door's parallel packs. Nothing per record here beyond the door's work. State: none."""
from std.memory import unsafe_memcpy
from core.nan_canon import nan_f32 as _nan32  # an absent per-subject value
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.result_store import ResultArray
from core.device_lent import device_answer_end
from core.device_write import on_device
from core.lent_call import LentCall  # lane w923
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from pharmadev.pbpk_defaults import pb_default_flow, pb_default_volume
from pkpd.door_device import PkLent, ROWS_EACH, ROWS_ONE, ROWS_SHARED, ROWS_VALUE
from core.fn_f5_shared import (
    f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr, f5_rank_shape, f5_field, f5_addr, f5_mint,
)
from pharmadev.door_run import (
    pd_broadcast_rows, pd_fill_rows, pd_unit_bioavailability, pd_pack_points, pd_pack_curves, pd_pack_stats, PD_FILL,
    PD_VOLUMES, PD_FLOWS,
)
from pkpd.door_run import pk_subject_changes
from pharmadev.pharmadev_api import PdDriver, PdNcaRequest, PdDrcRequest, PdPbpkRequest, PdBeRequest
# lane w1116: the tangent units of pbpk_simulate(sensitivity=...)
from pharmadev.pharmadev_api import PdTangentRequest
# lane w1121: the concentration sensitivities run on the caller's column (pharmadev/pharmadev_api.mojo PD_CONC)
from pharmadev.pharmadev_api import PdConcRequest
from pkpd.door_run import pk_tangent_columns, pk_tangent_offsets, pk_tangent_pack
from pkpd.codes import PK_METHOD_RK45_TANGENT, PK_METHOD_BDF_TANGENT, PK_METHOD_EXPM_TANGENT
from pharmadev.codes import (
    PD_AUC_LINEAR, PD_AUC_LINUP_LOGDOWN, PD_AUC_LINLOG, PD_ROUTE_EXTRAVASCULAR, PD_ROUTE_INTRAVASCULAR, PD_NCA_WORDS,
    PD_NCA_INTS, PD_ERR_TIME, PD_DRC_LL4, PD_DRC_LL5, PD_DRC_EMAX, PD_DRC_SIGEMAX, PD_DRC_STATS, PD_DRC_INTS, PB_N,
    PB_CONC, PB_PHYS, PB_V0, PB_NV, PB_Q0, PB_NQ, PB_KP0, PB_NKP, PB_BP, PB_FU, PB_CLINT, PB_CLR, PB_KA, PB_VMAX,
    PB_KM, PB_LUMEN, PB_LIVER,
)
from pkpd.codes import (
    PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS, PK_TERM_MM, PK_TERM_WORDS,
    PK_TERMS_MAX, PK_ERR_RECORD, PK_ERR_RATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS,
    PK_ERR_QUEUE, PK_ERR_SINGULAR, PK_ERR_PARAMS,
)
from pharmadev.be_bodies import (
    PD_BE_2X2, PD_BE_PAIRED, PD_BE_PARALLEL, PD_BE_WORDS, PD_BE_EQUIV, PD_BE_ERR_VALUE, PD_BE_ERR_SEQUENCE,
)

comptime PHARMADEV_FN_ABI = "mojolearn.pharmadev.functions.v1"
comptime PHARMADEV_FN_OPERATION_COUNT = 5
comptime PHARMADEV_FN_ADDRESSES = 25
comptime PHARMADEV_FN_INTS = 154
comptime PHARMADEV_FN_FLOATS = 7
comptime PHARMADEV_FN_OPERATIONS = "1 nca -;2 bioequivalence -;3 drm -;4 pbpk_simulate -"

comptime _A_UNIT = 9       # the per-subject arrays: 9 .. 21
comptime _A_TABLE = 22
comptime _A_TEXT0 = 23
comptime _A_TEXT1 = 24
comptime _I_RANK = 18      # the per-subject arrays' ranks: 18 .. 30 (bioequivalence 18 / 19, drm 18)
comptime _I_K0 = 31        # min_hl_points / max_it / max_steps
comptime _I_K1 = 32        # allow_tmax_in_half_life / max_ss_iter
comptime _I_K2 = 33        # first_tmax / dense_output
comptime _I_TEXT0 = 34
comptime _I_TEXT1 = 35
comptime _I_EXTENTS = 37   # the per-subject arrays' extents: array 9 + j at 37 + 8 j
comptime _UNIT_ARRAYS = 13
comptime _I_UNIT_DTYPE = 141  # pbpk_simulate: the per-subject arrays' dtype words, array 9 + j at 141 + j
#: nca, bioequivalence and drm: the dtype word of array k (0 .. 3) at 10 + k, slots of the record axes these three have no
#: array for (lane w923; core/device_write.mojo DEVICE_ARRAY_BIT where the array is lent on the device)
comptime _I_DTYPE = 10
comptime _F_X0 = 0
comptime _F_X1 = 1
comptime _F_X2 = 2
comptime _F_X3 = 3
comptime _F_X4 = 4
comptime _F_X5 = 5
comptime _F_X6 = 6


@fieldwise_init
struct _Groups(Movable):
    """The units of a call (the door's `PdGroups`): offsets (count + 1, ascending) and the ID of each unit."""
    var offsets: List[Int32]
    var ids: List[Int64]


def _groups(address: Int, length: Int, rows: Int, name: String, where: String) raises -> _Groups:
    """The door's `pd_groups`: a new unit wherever the ID changes (NONMEM's rule; one unit with ID 1 when there are
    no IDs), found by the same parallel pass (`pk_subject_changes`)."""
    var offsets = List[Int32]()
    offsets.append(Int32(0))
    var ids = List[Int64]()
    if address == 0:
        ids.append(Int64(1))
        offsets.append(Int32(rows))
        return _Groups(offsets^, ids^)
    if length != rows:
        raise Error("ValueError: " + where + ": " + name + " must have one value per row (" + String(rows) + ")")
    ids.append(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=0])
    pk_subject_changes(address, rows, offsets, ids)
    offsets.append(Int32(rows))
    return _Groups(offsets^, ids^)


def _column(address: Int, length: Int, rows: Int, name: String, where: String) raises:
    """The door's `_column` length rule (the C form makes every column a vector)."""
    if address != 0 and length != rows:
        raise Error("ValueError: " + where + ": " + name + " must be a 1-D array with one value per row ("
                    + String(rows) + ")")


def _unit_shape(q: F5IntPtr, j: Int) raises -> List[Int]:
    """Per-subject array 9 + j's shape as the caller gave it (its rank and extents, never a count)."""
    return f5_rank_shape(q, _I_RANK + j, _I_EXTENTS + 8 * j)


@always_inline
def _word(address: Int) -> Float32:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=0]


def _per_unit(a: F5IntPtr, q: F5IntPtr, j: Int, units: Int, name: String, where: String,
              fill: Float32) raises -> List[Float32]:
    """The door's `pd_per_unit` over per-subject array j: absent (None: every unit `fill`), rank 0 (a number: every
    unit), or a 1-D array of one value per unit (any other shape refused in the door's words)."""
    var address = a[unsafe_offset=_A_UNIT + j]
    if address == 0:
        return List[Float32](length=units, fill=fill)
    var shape = _unit_shape(q, j)
    if len(shape) == 0:
        return List[Float32](length=units, fill=_word(address))
    if len(shape) != 1 or shape[0] != units:
        raise Error("ValueError: " + where + ": " + name + " must be a number or a 1-D array with one value per "
                    + "subject (" + String(units) + ")")
    var dst = List[Float32](unsafe_uninit_length=units)  # every word is copied below (care-functions: no zero pass)
    unsafe_memcpy(dest=dst.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address),
                  count=units)
    return dst^


def _f32_columns(names: List[String], units: Int, mut fields: List[ResultArray]):
    """One float32 (units,) field per name (the door's `_pack_rows` arrays), written by the copy below."""
    for w in range(len(names)):  # small-loop(the result's columns: their buffers, once per call)
        fields.append(f5_field(names[w].copy(), MEMBER_F32, [units], False))


def _copy_rows(table: List[Float32], words: Int, units: Int, fields: List[ResultArray], first: Int):
    """The door's `_pack_rows`: row w of the (words x units) table into field `first + w`."""
    var base = Int(table.unsafe_ptr())
    for w in range(words):  # driver-loop: over the result columns (one copy each)
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[first + w])),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=base + 4 * w * units),
                      count=units)
    _ = len(table)


def _ids_field(var name: String, ids: List[Int64]) -> ResultArray:
    """The door's `_ids_array`: the units' IDs, int64."""
    var field = f5_field(name^, MEMBER_I64, [len(ids)], False)
    unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(field)),
                  src=ids.unsafe_ptr(), count=len(ids))
    return field^


def _nca_names() -> List[String]:
    """The door's `_nca_names` (pharmadev/codes.mojo PD_NCA_* order)."""
    var n: List[String] = [
        "cmax", "tmax", "tlast", "clast_obs", "auclast", "aumclast", "lambda_z", "r_squared", "adj_r_squared",
        "lambda_z_intercept", "lambda_z_time_first", "span_ratio", "half_life", "clast_pred", "aucinf_obs",
        "aucinf_pred", "aucpext_obs", "aucpext_pred", "aumcinf_obs", "aumcinf_pred", "mrt_obs", "cl_obs", "vz_obs",
        "vss_obs",
    ]
    return n^


def _be_names() -> List[String]:
    """The door's `_be_names` (pharmadev/be_bodies.mojo PD_BE_* order; the last, bioequivalent, is uint8)."""
    var n: List[String] = [
        "point_estimate", "ci_lower", "ci_upper", "p_lower", "p_upper", "p_value", "log_difference", "se", "df",
        "mse", "cv",
    ]
    return n^


# ---------------------------------------------------------------- nca


def _nca(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises -> List[ResultArray]:
    """The door's `_pd_nca`, in its order."""
    var where = String("nca")
    var rows = q[unsafe_offset=0]
    _column(a[unsafe_offset=1], q[unsafe_offset=2], rows, "time", where)
    var groups = _groups(a[unsafe_offset=2], q[unsafe_offset=4], rows, "subject", where)
    var s = len(groups.ids)
    var dose = _per_unit(a, q, 0, s, "dose", where, _nan32())
    var route_name = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var route: Int
    if route_name == "extravascular":
        route = PD_ROUTE_EXTRAVASCULAR
    elif route_name == "intravascular":
        route = PD_ROUTE_INTRAVASCULAR
    else:
        raise Error("ValueError: nca: route must be 'extravascular' or 'intravascular'")
    var duration = _per_unit(a, q, 1, s, "duration", where, Float32(0))
    var method_name = f5_lent_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_I_TEXT1])
    var method: Int
    if method_name == "lin up/log down":
        method = PD_AUC_LINUP_LOGDOWN
    elif method_name == "linear":
        method = PD_AUC_LINEAR
    elif method_name == "lin-log":
        method = PD_AUC_LINLOG
    else:
        raise Error("ValueError: nca: auc_method must be 'lin up/log down', 'linear' or 'lin-log'")
    var min_points = q[unsafe_offset=_I_K0]
    if min_points < 3:
        raise Error("ValueError: nca: min_hl_points must be at least 3")
    var factor = f[unsafe_offset=_F_X0]
    if not (factor >= 0.0) or factor - factor != 0.0:
        raise Error("ValueError: nca: adj_r_squared_factor must be a finite non-negative number")
    var table = List[Float32](length=PD_NCA_WORDS * s, fill=Float32(0))
    var ints = List[Int32](length=PD_NCA_INTS * s, fill=Int32(0))
    var lent = LentCall()  # conc and time lent on the device are read there; the per-subject table is cut here
    var request = PdNcaRequest(lent.lend(a[unsafe_offset=1], rows, q[unsafe_offset=_I_DTYPE + 1]), lent.lend(a[unsafe_offset=0], rows, q[unsafe_offset=_I_DTYPE]),
Int(groups.offsets.unsafe_ptr()), Int(dose.unsafe_ptr()),
                               Int(duration.unsafe_ptr()), Int(table.unsafe_ptr()), Int(ints.unsafe_ptr()), s, rows,
                               method, route, min_points, 1 if q[unsafe_offset=_I_K1] != 0 else 0, 1 if q[unsafe_offset=_I_K2] != 0 else 0, factor)
    var failed = driver.nca(request)
    lent.keep()
    _ = len(dose)
    _ = len(duration)
    if failed >= 0:
        var code = Int(ints[failed * PD_NCA_INTS])
        var row = Int(ints[failed * PD_NCA_INTS + 1])
        var why = String("a negative or infinite concentration")
        if code == PD_ERR_TIME:
            why = "a time that is not finite or does not increase strictly within the subject"
        raise Error("ValueError: nca: subject " + String(failed) + " (ID " + String(groups.ids[failed]) + "), row "
                    + String(row) + ": " + why)
    var fields = List[ResultArray]()
    _f32_columns(_nca_names(), s, fields)
    _copy_rows(table, PD_NCA_WORDS, s, fields, 0)
    fields.append(f5_field("lambda_z_n_points", MEMBER_I32, [s], False))
    pd_pack_points(f5_addr(fields[PD_NCA_WORDS]), Int(ints.unsafe_ptr()), s)
    fields.append(_ids_field("subject", groups.ids))
    _ = len(ints)
    _ = len(groups.offsets)
    return fields^


# ---------------------------------------------------------------- bioequivalence


def _bioequivalence(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises -> List[ResultArray]:
    """The door's `_pd_bioequivalence`, in its order. test and reference: "[n] or [n,k]" with their ranks (ints 18,
    19): Python's rule, both 1-D (one metric) or both 2-D."""
    var design_name = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var design: Int
    if design_name == "2x2":
        design = PD_BE_2X2
    elif design_name == "paired":
        design = PD_BE_PAIRED
    elif design_name == "parallel":
        design = PD_BE_PARALLEL
    else:
        raise Error("ValueError: bioequivalence: design must be '2x2', 'paired' or 'parallel'")
    var nd = q[unsafe_offset=_I_RANK]
    if nd != q[unsafe_offset=_I_RANK + 1] or nd < 1 or nd > 2:
        raise Error("ValueError: bioequivalence: test and reference must both be 1-D (one metric) or both 2-D "
                    + "(subjects, metrics)")
    var n_t = q[unsafe_offset=0]
    var n_r = q[unsafe_offset=2]
    var metrics = 1 if nd == 1 else q[unsafe_offset=1]
    if nd == 2 and q[unsafe_offset=3] != metrics:
        raise Error("ValueError: bioequivalence: test and reference must have the same number of metrics")
    if design != PD_BE_PARALLEL and n_t != n_r:
        raise Error("ValueError: bioequivalence: design '" + design_name + "' pairs every test value with the same "
                    + "subject's reference value; test and reference must have the same number of rows")
    var seq_addr = 0
    if design == PD_BE_2X2:
        if a[unsafe_offset=2] == 0:
            raise Error("ValueError: bioequivalence: design '2x2' requires sequence (0 = TR, test first; 1 = RT)")
        if q[unsafe_offset=4] != n_t:
            raise Error("ValueError: bioequivalence: sequence must have one value per subject (" + String(n_t) + ")")
        seq_addr = a[unsafe_offset=2]
    elif a[unsafe_offset=2] != 0:
        raise Error("ValueError: bioequivalence: sequence belongs to design '2x2'")
    var alpha = f[unsafe_offset=_F_X0]
    if not (alpha > 0.0 and alpha < 0.5):
        raise Error("ValueError: bioequivalence: alpha must be in (0, 0.5)")
    var theta1 = f[unsafe_offset=_F_X1]
    if not (theta1 > 0.0 and theta1 < 1.0):
        raise Error("ValueError: bioequivalence: theta1 must be in (0, 1)")
    # theta2: None (float 3 = 0, the union's none form) is 1 / theta1
    var theta2 = 1.0 / theta1 if f[unsafe_offset=_F_X3] == 0.0 else f[unsafe_offset=_F_X2]
    if not (theta2 > 1.0) or theta2 - theta2 != 0.0:
        raise Error("ValueError: bioequivalence: theta2 must be a finite number above 1")
    var table = List[Float64](length=PD_BE_WORDS * metrics, fill=0.0)
    var err = List[Int32](length=2 * metrics, fill=Int32(0))
    var lent = LentCall()  # test and reference lent on the device: read there, float32 ones widened there
    var request = PdBeRequest(lent.lend_f64(a[unsafe_offset=0], n_t * metrics, q[unsafe_offset=_I_DTYPE]),
                              lent.lend_f64(a[unsafe_offset=1], n_r * metrics, q[unsafe_offset=_I_DTYPE + 1]), seq_addr,
                              Int(table.unsafe_ptr()), Int(err.unsafe_ptr()), design, n_t, n_r, metrics, alpha, theta1, theta2)
    _ = driver.be(request)
    lent.keep()
    for j in range(metrics):  # small-loop(metrics: the first refused metric is raised)
        var code = Int(err[2 * j])
        if code != 0:
            var row = Int(err[2 * j + 1])
            if code == PD_BE_ERR_VALUE:
                var which = String("test") if row < n_t else String("reference")
                var at = row if row < n_t else row - n_t
                raise Error("ValueError: bioequivalence: " + which + " row " + String(at) + ", metric " + String(j)
                            + ": every value must be positive and finite (it is analysed on the log scale)")
            if code == PD_BE_ERR_SEQUENCE:
                raise Error("ValueError: bioequivalence: sequence row " + String(row) + " must be 0 (TR) or 1 (RT)")
            raise Error("ValueError: bioequivalence: too few subjects for design '" + design_name
                        + "' (a 2x2 crossover needs both sequences and at least 3 subjects)")
    var fields = List[ResultArray]()
    var names = _be_names()
    var base = Int(table.unsafe_ptr())
    for w in range(PD_BE_EQUIV):  # driver-loop: over the float64 result columns (one copy each)
        fields.append(f5_field(names[w].copy(), MEMBER_F64, [metrics], False))
        unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[w])),
                      src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=base + 8 * w * metrics),
                      count=metrics)
    fields.append(f5_field("bioequivalent", MEMBER_U8, [metrics], False))
    var eq = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(fields[PD_BE_EQUIV]))
    for j in range(metrics):  # small-loop(metrics: one flag each, the door's loop)
        eq[unsafe_offset=j] = UInt8(1) if table[PD_BE_EQUIV * metrics + j] == 1.0 else UInt8(0)
    _ = len(table)
    _ = len(err)
    return fields^


# ---------------------------------------------------------------- drm


def _drm(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises -> List[ResultArray]:
    """The door's `_pd_drm`, in its order (fct read after the columns, as the door reads it)."""
    var where = String("drm")
    var rows = q[unsafe_offset=0]
    _column(a[unsafe_offset=1], q[unsafe_offset=2], rows, "response", where)
    var groups = _groups(a[unsafe_offset=2], q[unsafe_offset=4], rows, "curveid", where)
    var curves = len(groups.ids)
    var fct = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var model: Int
    var p: Int
    if fct == "LL.4":
        model = PD_DRC_LL4
        p = 4
    elif fct == "LL.5":
        model = PD_DRC_LL5
        p = 5
    elif fct == "emax":
        model = PD_DRC_EMAX
        p = 3
    elif fct == "sigEmax":
        model = PD_DRC_SIGEMAX
        p = 4
    else:
        raise Error("ValueError: drm: fct must be 'LL.4', 'LL.5', 'emax' or 'sigEmax'")
    var has_w = a[unsafe_offset=3] != 0
    if has_w:
        _column(a[unsafe_offset=3], q[unsafe_offset=6], rows, "weights", where)
    var has_start = a[unsafe_offset=4] != 0
    var start = List[Float32]()
    if has_start:
        # the door's `pd_unit_rows`, by start's RANK (int 18): (p,) for every curve or (curves, p)
        var rank = q[unsafe_offset=_I_RANK]
        var shared = rank == 1 and q[unsafe_offset=8] == p
        var each = rank == 2 and q[unsafe_offset=8] == curves and q[unsafe_offset=9] == p
        if not shared and not each:
            raise Error("ValueError: " + where + ": start must have shape (" + String(p) + ",) or ("
                        + String(curves) + ", " + String(p) + ")")
        start = List[Float32](length=curves * p, fill=Float32(0))
        if each:
            unsafe_memcpy(dest=start.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4]),
                          count=curves * p)
        else:
            pd_broadcast_rows(Int(start.unsafe_ptr()), a[unsafe_offset=4], curves, p)
            _ = len(start)  # written by every task above
    var max_it = q[unsafe_offset=_I_K0]
    if max_it < 1:
        raise Error("ValueError: drm: max_it must be at least 1")
    var rel_tol = f[unsafe_offset=_F_X0]
    if not (rel_tol > 0.0) or rel_tol - rel_tol != 0.0:
        raise Error("ValueError: drm: rel_tol must be a finite positive number")
    var stats = List[Float32](length=PD_DRC_STATS * curves, fill=Float32(0))
    var ints = List[Int32](length=PD_DRC_INTS * curves, fill=Int32(0))
    var fields = List[ResultArray]()
    # (lane w923) dose, response and weights lent on the device are read there; coefficients and standard errors are
    # written by the body straight into the RESULT's fields, on the device for a call that was lent one of the three
    var lent = LentCall()
    var dose = lent.lend(a[unsafe_offset=0], rows, q[unsafe_offset=_I_DTYPE])
    var response = lent.lend(a[unsafe_offset=1], rows, q[unsafe_offset=_I_DTYPE + 1])
    var weights = lent.lend(a[unsafe_offset=3], rows, q[unsafe_offset=_I_DTYPE + 3]) if has_w else 0
    var coefficients = lent.field(fields, "coefficients", MEMBER_F32, [curves, p], True)
    var errors = lent.field(fields, "standard_errors", MEMBER_F32, [curves, p], True)
    var request = PdDrcRequest(dose, response, weights, Int(groups.offsets.unsafe_ptr()),
                               Int(start.unsafe_ptr()) if has_start else 0, coefficients, errors,
                               Int(stats.unsafe_ptr()), Int(ints.unsafe_ptr()), model, curves, rows, p, max_it,
                               1 if has_w else 0, 1 if has_start else 0, rel_tol)
    var failed = driver.drc(request)
    _ = len(start)
    if failed >= 0:
        var row = Int(ints[failed * PD_DRC_INTS + 1])
        raise Error("ValueError: drm: curve " + String(failed) + " (ID " + String(groups.ids[failed]) + "), row "
                    + String(row) + ": every dose must be finite and non-negative, every response finite and every "
                    + "weight positive")
    var h = len(fields)  # the host fields so far: 2, or 0 where the two above stay on the device
    fields.append(f5_field("rss", MEMBER_F32, [curves], False))
    fields.append(f5_field("sigma", MEMBER_F32, [curves], False))
    fields.append(f5_field("status", MEMBER_I32, [curves], False))
    fields.append(f5_field("n_iter", MEMBER_I32, [curves], False))
    fields.append(f5_field("df", MEMBER_I32, [curves], False))
    fields.append(f5_field("converged", MEMBER_U8, [curves], False))
    pd_pack_curves(f5_addr(fields[h]), f5_addr(fields[h + 1]), f5_addr(fields[h + 2]), f5_addr(fields[h + 3]),
                   f5_addr(fields[h + 4]), f5_addr(fields[h + 5]), Int(stats.unsafe_ptr()), Int(ints.unsafe_ptr()), curves)
    _ = len(stats)  # read by every task above
    _ = len(ints)
    fields.append(_ids_field("curveid", groups.ids))
    _ = len(groups.offsets)
    lent.end(fields)
    lent.keep()
    return fields^


# ---------------------------------------------------------------- pbpk_simulate


def _pbpk_status_text(code: Int) -> String:
    """The door's `_pbpk_status_text`, its words."""
    if code == PK_ERR_RECORD:
        # lane w802: the steady-state infusion record's II (pkpd/engine.mojo, the module note)
        return ("a malformed record (times must not decrease within a subject; EVID 0-4; CMT 0..15; SS 0-2; "
                + "ADDL >= 0; II > 0 with SS or ADDL; a steady-state infusion, SS with AMT 0 and a RATE, takes II 0 "
                + "and no ADDL)")
    if code == PK_ERR_RATE:
        return "an infusion whose RATE is not 0 or positive"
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
    if code == PK_ERR_PARAMS:
        return ("an invalid parameter (volumes, partition coefficients and the blood-to-plasma ratio must be positive, "
                + "flows, clearances, ka and Vmax non-negative, fraction_unbound in (0, 1], km positive; "
                + "bioavailability, lag and initial amounts finite and non-negative)")
    return "an integration failure"


def _fill(a: F5IntPtr, q: F5IntPtr, j: Int, s: Int, width: Int, name: String, where: String,
          dst: Int, stride: Int, at: Int, fill: Float32, kind: Int, mut lent: PkLent) raises:
    """The door's `_pd_fill_rows` over per-subject array j into the block at `dst` (`_block`), by the caller's RANK: absent
    (None: the default of `kind`), rank 0 (a number: every word), (width,) for every subject (width != 1 or one subject),
    (subjects, width), or for width 1 also (subjects,). The array is read in place (the entry's float32)."""
    var mode = 0
    var value = fill
    var src = a[unsafe_offset=_A_UNIT + j]
    if src != 0:
        var shape = _unit_shape(q, j)
        var nd = len(shape)
        if nd == 0:
            mode = 1
            if not lent.there:
                value = _word(src)
        elif nd == 1 and shape[0] == width and (width != 1 or s == 1):
            mode = 2
        elif (nd == 2 and shape[0] == s and shape[1] == width) or (width == 1 and nd == 1 and shape[0] == s):
            mode = 3
        else:
            raise Error("ValueError: " + where + ": " + name + " must be a number, or have shape (" + String(width)
                        + ",) or (" + String(s) + ", " + String(width) + ")")
    if not lent.there:
        pd_fill_rows(dst, src, mode, value, kind, s, width, stride, at)
        return
    # a lent call: the same rows made on the device (pkpd/door_device.mojo)
    if mode == 0 and kind != PD_FILL:  # the reference adult's words, sent there once
        var words = List[Float32](capacity=width)
        for k in range(width):  # small-loop(the model's 14 volumes or 11 flows)
            words.append(pb_default_volume(k) if kind == PD_VOLUMES else pb_default_flow(k))
        var row = lent.source(Int(words.unsafe_ptr()), width, 0)
        _ = len(words)  # read by the copy, which has waited
        lent.fill_rows(dst, row, ROWS_SHARED, value, s, width, stride, at)
        return
    if mode == 0:
        lent.fill_rows(dst, 0, ROWS_VALUE, value, s, width, stride, at)
        return
    var count = 1 if mode == 1 else (width if mode == 2 else s * width)
    src = lent.source(src, count, q[unsafe_offset=_I_UNIT_DTYPE + j])
    lent.fill_rows(dst, src, ROWS_ONE if mode == 1 else (ROWS_SHARED if mode == 2 else ROWS_EACH), value, s, width, stride, at)


def _block(mut host: List[Float32], words: Int, mut lent: PkLent) raises -> Int:
    """A block of `words` float32 the fills write for the engine: `host` made that long, or in a lent call a room on the
    device, both cleared; its address."""
    if lent.there:
        return lent.room(words, True)
    host = List[Float32](length=words, fill=Float32(0))
    return Int(host.unsafe_ptr())


def _pbpk(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises -> List[ResultArray]:
    """The door's `_pd_pbpk`, in its order. Per-subject arrays: 0 volumes, 1 flows, 2 partition_coefficients,
    3 blood_to_plasma, 4 fraction_unbound, 5 hepatic_clint, 6 renal_clearance, 7 ka, 8 vmax, 9 km,
    10 bioavailability, 11 lag, 12 initial."""
    var where = String("pbpk_simulate")
    var rows = q[unsafe_offset=0]
    var mname = f5_lent_text(a[unsafe_offset=_A_TEXT0], q[unsafe_offset=_I_TEXT0])
    var method = PK_METHOD_BDF
    if mname == "BDF":
        method = PK_METHOD_BDF
    elif mname == "RK45":
        method = PK_METHOD_RK45
    elif mname == "expm":
        method = PK_METHOD_EXPM
    else:
        raise Error("ValueError: pbpk_simulate: method must be 'BDF', 'RK45' or 'expm'")
    # vmax / km given = their arrays present (None is absent), never a value
    var saturable = a[unsafe_offset=_A_UNIT + 8] != 0
    if saturable != (a[unsafe_offset=_A_UNIT + 9] != 0):
        raise Error("ValueError: pbpk_simulate: vmax and km go together (the saturable hepatic term)")
    if saturable and method == PK_METHOD_EXPM:
        raise Error("ValueError: pbpk_simulate: the saturable hepatic term (vmax, km) needs method='BDF' or 'RK45'")
    # the records: amt, rate, ii (float32), evid, cmt, ss, addl (int32), each absent or one value per row
    _column(a[unsafe_offset=1], q[unsafe_offset=2], rows, "amt", where)
    _column(a[unsafe_offset=5], q[unsafe_offset=10], rows, "rate", where)
    _column(a[unsafe_offset=6], q[unsafe_offset=12], rows, "ii", where)
    _column(a[unsafe_offset=3], q[unsafe_offset=6], rows, "evid", where)
    _column(a[unsafe_offset=4], q[unsafe_offset=8], rows, "cmt", where)
    _column(a[unsafe_offset=7], q[unsafe_offset=14], rows, "ss", where)
    _column(a[unsafe_offset=8], q[unsafe_offset=16], rows, "addl", where)
    # the request names the columns; the library's own column lays the records out (pkpd/records.mojo)
    var columns_f: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=5], a[unsafe_offset=6]]
    var columns_i: List[Int] = [a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=7], a[unsafe_offset=8]]
    # an array lent on the device: every pass below runs there (pkpd/door_device.mojo) and the answers stay
    var there = False
    for k in range(_A_UNIT + _UNIT_ARRAYS):  # small-loop(the call's 22 arrays)
        if a[unsafe_offset=k] != 0 and on_device(
                q[unsafe_offset=2 * k + 1] if k < _A_UNIT else q[unsafe_offset=_I_UNIT_DTYPE + k - _A_UNIT]):
            there = True
    if there and rows < 1:  # (the engine refuses no records; the host passes before it would read the lent arrays)
        raise Error("ValueError: " + where + ": at least one record is needed")
    var lent = PkLent(there)
    var record_columns = List[Int]()  # a lent call's eight columns on the device: time, amt, rate, ii, evid, cmt, ss, addl
    var offsets_at = 0
    var names_at = 0
    var groups = _Groups(List[Int32](), List[Int64]())
    var s: Int
    if lent.there:
        if a[unsafe_offset=2] != 0 and q[unsafe_offset=4] != rows:
            raise Error("ValueError: " + where + ": id must have one value per row (" + String(rows) + ")")
        var order: List[Int] = [0, 1, 5, 6, 3, 4, 7, 8]
        for k in range(8):  # small-loop(the eight columns)
            var at = lent.source(a[unsafe_offset=order[k]], rows, q[unsafe_offset=2 * order[k] + 1])
            record_columns.append(at)
            if k < 4:
                columns_f[k] = lent.word(at, rows) if at != 0 else 0
            else:
                columns_i[k - 4] = lent.word(at, rows) if at != 0 else 0
        s = lent.subjects(a[unsafe_offset=2], q[unsafe_offset=5], rows, names_at, offsets_at)
    else:
        groups = _groups(a[unsafe_offset=2], q[unsafe_offset=4], rows, "id", where)
        s = len(groups.ids)
        offsets_at = Int(groups.offsets.unsafe_ptr())
    var phys = List[Float32]()
    var phys_at = _block(phys, s * PB_PHYS, lent)
    _fill(a, q, 0, s, PB_NV, "volumes", where, phys_at, PB_PHYS, PB_V0, Float32(0), PD_VOLUMES, lent)
    _fill(a, q, 1, s, PB_NQ, "flows", where, phys_at, PB_PHYS, PB_Q0, Float32(0), PD_FLOWS, lent)
    _fill(a, q, 2, s, PB_NKP, "partition_coefficients", where, phys_at, PB_PHYS, PB_KP0, Float32(1.0), PD_FILL, lent)
    _fill(a, q, 3, s, 1, "blood_to_plasma", where, phys_at, PB_PHYS, PB_BP, Float32(1.0), PD_FILL, lent)
    _fill(a, q, 4, s, 1, "fraction_unbound", where, phys_at, PB_PHYS, PB_FU, Float32(1.0), PD_FILL, lent)
    _fill(a, q, 5, s, 1, "hepatic_clint", where, phys_at, PB_PHYS, PB_CLINT, Float32(0), PD_FILL, lent)
    _fill(a, q, 6, s, 1, "renal_clearance", where, phys_at, PB_PHYS, PB_CLR, Float32(0), PD_FILL, lent)
    _fill(a, q, 7, s, 1, "ka", where, phys_at, PB_PHYS, PB_KA, Float32(1.0), PD_FILL, lent)
    _fill(a, q, 8, s, 1, "vmax", where, phys_at, PB_PHYS, PB_VMAX, Float32(0), PD_FILL, lent)
    _fill(a, q, 9, s, 1, "km", where, phys_at, PB_PHYS, PB_KM, Float32(1.0), PD_FILL, lent)
    var dmod = List[Float32]()
    var dmod_at = _block(dmod, s * 4 * PB_N, lent)
    if lent.there:
        lent.fill_rows(dmod_at, 0, ROWS_VALUE, Float32(1.0), s, PB_N, 4 * PB_N, 0)
    else:
        pd_unit_bioavailability(dmod_at, s)
    _fill(a, q, 10, s, 1, "bioavailability", where, dmod_at, 4 * PB_N, PB_LUMEN, Float32(1.0), PD_FILL, lent)
    _fill(a, q, 11, s, 1, "lag", where, dmod_at, 4 * PB_N, PB_N + PB_LUMEN, Float32(0), PD_FILL, lent)
    var x0 = List[Float32]()
    var x0_at = _block(x0, s * PB_N, lent)
    _fill(a, q, 12, s, PB_N, "initial", where, x0_at, PB_N, 0, Float32(0), PD_FILL, lent)
    var spec = List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))
    if saturable:
        spec[0] = Int32(1)
        spec[1] = Int32(PK_TERM_MM)
        spec[2] = Int32(PB_LIVER)
        spec[5] = Int32(0)
    var rtol = f[unsafe_offset=_F_X0]
    var atol = f[unsafe_offset=_F_X1]
    var max_step = f[unsafe_offset=_F_X2]
    var first_given = f[unsafe_offset=_F_X4] != 0.0   # the union's none form writes 0 (first_step=None), a number 1
    var first_step = f[unsafe_offset=_F_X3] if first_given else 0.0
    var dense = q[unsafe_offset=_I_K2] != 0
    var max_steps = q[unsafe_offset=_I_K0]
    var ss_rtol = f[unsafe_offset=_F_X5]
    var ss_atol = f[unsafe_offset=_F_X6]
    var max_ss_iter = q[unsafe_offset=_I_K1]
    if not (rtol > 0.0) or not (atol >= 0.0):
        raise Error("ValueError: pbpk_simulate: rtol must be positive and atol non-negative")
    if not (max_step > 0.0):
        raise Error("ValueError: pbpk_simulate: max_step must be positive")
    if first_given and not (first_step > 0.0):
        raise Error("ValueError: pbpk_simulate: first_step must be positive")
    if max_steps < 1 or max_ss_iter < 1:
        raise Error("ValueError: pbpk_simulate: max_steps and max_ss_iter must be positive")
    if not (ss_rtol >= 0.0) or not (ss_atol >= 0.0) or not (ss_rtol > 0.0 or ss_atol > 0.0):
        raise Error("ValueError: pbpk_simulate: ss_rtol and ss_atol must be non-negative, one of them positive")
    # amounts and concentrations zero-filled as the door's `admitted_zeros`
    var fields = List[ResultArray]()
    var amounts_at: Int
    var conc_at: Int
    var stats = List[Int32]()
    var stats_at: Int
    if lent.there:
        amounts_at = lent.rooms.make(String("amounts"), MEMBER_F32, [rows, PB_N], 4 * rows * PB_N, 0)
        conc_at = lent.rooms.make(String("concentrations"), MEMBER_F32, [rows, PB_CONC], 4 * rows * PB_CONC, 0)
        stats_at = lent.room(s * PK_STAT_WORDS)
    else:
        fields.append(f5_field("amounts", MEMBER_F32, [rows, PB_N], True))
        fields.append(f5_field("concentrations", MEMBER_F32, [rows, PB_CONC], True))
        amounts_at = f5_addr(fields[0])
        conc_at = f5_addr(fields[1])
        stats = List[Int32](length=s * PK_STAT_WORDS, fill=Int32(0))
        stats_at = Int(stats.unsafe_ptr())
    var offsets_word = lent.word(offsets_at, s + 1)
    var phys_word = lent.word(phys_at, s * PB_PHYS)
    var dmod_word = lent.word(dmod_at, s * 4 * PB_N)
    var x0_word = lent.word(x0_at, s * PB_N)
    var amounts_word = lent.word(amounts_at, rows * PB_N)
    var request = PdPbpkRequest(Int(columns_f.unsafe_ptr()), Int(columns_i.unsafe_ptr()), offsets_word,
                                phys_word, dmod_word, x0_word,
                                Int(spec.unsafe_ptr()), amounts_word, lent.word(conc_at, rows * PB_CONC),
                                lent.word(stats_at, s * PK_STAT_WORDS),
                                method, s, rows, 1 if saturable else 0, 1 if dense else 0, max_steps, max_ss_iter, rtol,
                                atol, max_step, first_step, ss_rtol, ss_atol)
    var failed = driver.pbpk(request)
    _ = len(columns_f)
    _ = len(columns_i)
    _ = len(phys)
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
        var who = lent.name(names_at, failed) if lent.there else String(groups.ids[failed])
        raise Error("ValueError: pbpk_simulate: subject " + String(failed) + " (ID " + who
                    + "), record " + String(row) + ": " + _pbpk_status_text(code))
    var count_names: List[String] = [String("nfev"), String("njev"), String("nlu"), String("nsteps")]
    var counts = List[Int]()
    for k in range(4):  # small-loop(the subjects' four counters)
        if lent.there:
            counts.append(lent.rooms.make(count_names[k].copy(), MEMBER_I32, [s], 4 * s, 0))
        else:
            fields.append(f5_field(count_names[k].copy(), MEMBER_I32, [s], True))
            counts.append(f5_addr(fields[k + 2]))
    if lent.there:
        lent.pack_stats(stats_at, counts[0], counts[1], counts[2], counts[3], s)
        var subject_at = lent.rooms.make(String("subject"), MEMBER_I64, [s], 8 * s, 0)
        lent.copy(subject_at, names_at, 2 * s)
    else:
        pd_pack_stats(Int(counts.unsafe_ptr()), stats_at, s)
        fields.append(_ids_field("subject", groups.ids))
    _ = len(counts)  # read by every task above
    _ = len(stats)
    _ = len(groups.offsets)
    # lane w1116: THE SENSITIVITIES, two outputs of a call that asks (sensitivity=...); every other call ends here as it
    # did. One tangent unit per (parameter, subject) beside the amounts (pharmadev/tangent_run.mojo)
    if a[unsafe_offset=_A_TEXT1] != 0:
        var group_text = f5_lent_text(a[unsafe_offset=_A_TEXT1], q[unsafe_offset=_I_TEXT1])
        var first_word = -1
        var dirs = 1
        if group_text == "initial":
            dirs = PB_N
        elif group_text == "volumes":
            first_word = PB_V0
            dirs = PB_NV
        elif group_text == "flows":
            first_word = PB_Q0
            dirs = PB_NQ
        elif group_text == "partition_coefficients":
            first_word = PB_KP0
            dirs = PB_NKP
        elif group_text == "blood_to_plasma":
            first_word = PB_BP
        elif group_text == "fraction_unbound":
            first_word = PB_FU
        elif group_text == "hepatic_clint":
            first_word = PB_CLINT
        elif group_text == "renal_clearance":
            first_word = PB_CLR
        elif group_text == "ka":
            first_word = PB_KA
        elif group_text == "vmax" or group_text == "km":
            if not saturable:
                raise Error("ValueError: pbpk_simulate: sensitivity='" + group_text + "' needs the saturable hepatic "
                            + "term (vmax and km given)")
            first_word = PB_VMAX if group_text == "vmax" else PB_KM
        elif group_text == "bioavailability":
            # audit w1116a: the oral dose's bioavailability and lag time (one value a subject, the gut lumen's:
            # compartment PB_LUMEN = 0, direction 0), the engine's dose directions (pkpd/engine.mojo)
            first_word = -2
        elif group_text == "lag":
            first_word = -3
        else:
            raise Error("ValueError: pbpk_simulate: sensitivity must be None, 'volumes', 'flows', "
                        + "'partition_coefficients', 'blood_to_plasma', 'fraction_unbound', 'hepatic_clint', "
                        + "'renal_clearance', 'ka', 'vmax', 'km', 'bioavailability', 'lag' or 'initial'")
        var tangent_method = PK_METHOD_EXPM_TANGENT
        if method == PK_METHOD_RK45:
            tangent_method = PK_METHOD_RK45_TANGENT
        elif method == PK_METHOD_BDF:
            tangent_method = PK_METHOD_BDF_TANGENT
        var units = dirs * s
        var unit_rows = dirs * rows
        var n2 = 2 * PB_N
        if lent.there:
            _lent_sensitivities(lent, driver, request, group_text, tangent_method, dirs, first_word, record_columns, offsets_at,
                                names_at)
            _ = len(spec)
            _ = len(stats)  # (`request` holds its address)
            _lent_end(lent, amounts_at, conc_at, rows, fields)
            return fields^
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
        pk_tangent_offsets(Int(groups.offsets.unsafe_ptr()), s, rows, dirs, Int(unit_offsets.unsafe_ptr()))
        var unit_out = List[Float32](length=unit_rows * n2, fill=Float32(0))
        var unit_stats = List[Int32](length=units * PK_STAT_WORDS, fill=Int32(0))
        var tangent = PdTangentRequest(Int(unit_columns_f.unsafe_ptr()), Int(unit_columns_i.unsafe_ptr()),
                                       Int(unit_offsets.unsafe_ptr()), Int(phys.unsafe_ptr()), Int(dmod.unsafe_ptr()),
                                       Int(x0.unsafe_ptr()), Int(spec.unsafe_ptr()), Int(unit_out.unsafe_ptr()),
                                       Int(unit_stats.unsafe_ptr()), tangent_method, s, unit_rows,
                                       1 if saturable else 0, 1 if dense else 0, max_steps, max_ss_iter, dirs,
                                       first_word, rtol, atol, max_step, first_step, ss_rtol, ss_atol)
        var unit_failed = driver.tangent(tangent)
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
        _ = len(dmod)
        _ = len(x0)
        _ = len(spec)
        if unit_failed >= 0:
            var unit_code = Int(unit_stats[unit_failed * PK_STAT_WORDS])
            raise Error("ValueError: pbpk_simulate: the sensitivities of subject " + String(unit_failed % s) + " (ID "
                        + String(groups.ids[unit_failed % s]) + ") with respect to parameter "
                        + String(unit_failed // s) + " of '" + group_text + "': " + _pbpk_status_text(unit_code))
        _ = len(unit_stats)
        fields.append(f5_field("sensitivities", MEMBER_F32, [rows, PB_N, dirs], False))
        var sens_at = f5_addr(fields[len(fields) - 1])
        pk_tangent_pack(Int(unit_out.unsafe_ptr()), rows, PB_N, dirs, sens_at)
        _ = len(unit_out)
        fields.append(f5_field("concentration_sensitivities", MEMBER_F32, [rows, PB_CONC, dirs], False))
        # (the first two fields are the amounts and the concentrations of this call)
        # lane w1121: on the caller's own column, through the same table as every other unit of this family (PD_CONC);
        # lane w1116 made these words with a host pass for a GPU request too (audit w1116a open item 1)
        _ = driver.conc(PdConcRequest(f5_addr(fields[len(fields) - 2]), f5_addr(fields[0]), Int(phys.unsafe_ptr()),
                                      Int(groups.offsets.unsafe_ptr()), f5_addr(fields[len(fields) - 1]), s, rows,
                                      dirs, first_word))
        _ = len(phys)
        _ = len(groups.offsets)
    if lent.there:
        _lent_end(lent, amounts_at, conc_at, rows, fields)
    lent.keep()  # (its rooms were read by the runs above)
    return fields^


def _lent_end(mut lent: PkLent, amounts: Int, conc: Int, rows: Int, mut fields: List[ResultArray]) raises:
    """The end of a lent simulation: the amounts and the concentrations published, the one wait, the answers handed over."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_answer_end(sequence_ctx(), amounts, rows * PB_N, MEMBER_F32, False)
        device_answer_end(sequence_ctx(), conc, rows * PB_CONC, MEMBER_F32)
    lent.rooms.give_into(fields)
    lent.keep()


def _lent_sensitivities(mut lent: PkLent, driver: PdDriver, r: PdPbpkRequest, group_text: String, tangent_method: Int,
                        dirs: Int, first_word: Int, columns: List[Int], offsets: Int, names: Int) raises:
    """`_pbpk`'s two sensitivities in a lent call: the same requests with every block on the device (pkpd/door_device.mojo;
    the family's table lays the tangent units out there); `r` is the call's own request."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var s = r.subjects
        var rows = r.rows
        var n2 = 2 * PB_N
        var units = dirs * s
        var unit_rows = dirs * rows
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
        _ = driver.tangent(PdTangentRequest(
            Int(columns_f.unsafe_ptr()), Int(columns_i.unsafe_ptr()), lent.word(unit_offsets, units + 1), r.phys, r.dmod, r.x0,
            r.terms, lent.word(unit_out, unit_rows * n2), lent.word(unit_stats, units * PK_STAT_WORDS), tangent_method, s,
            unit_rows, r.saturable, r.dense, r.max_steps, r.max_ss_iter, dirs, first_word, r.rtol, r.atol, r.max_step,
            r.first_step, r.ss_rtol, r.ss_atol))
        _ = len(columns_f)
        _ = len(columns_i)
        var status = 0
        var row = 0
        var failed = lent.failure(unit_stats, units, status, row)
        if failed >= 0:
            raise Error("ValueError: pbpk_simulate: the sensitivities of subject " + String(failed % s) + " (ID "
                        + lent.name(names, failed % s) + ") with respect to parameter " + String(failed // s) + " of '"
                        + group_text + "': " + _pbpk_status_text(status))
        var sens = lent.rooms.make(String("sensitivities"), MEMBER_F32, [rows, PB_N, dirs], 4 * rows * PB_N * dirs, 0)
        lent.tangent_pack(unit_out, rows, PB_N, dirs, sens)
        var conc = lent.rooms.make(String("concentration_sensitivities"), MEMBER_F32, [rows, PB_CONC, dirs],
                                   4 * rows * PB_CONC * dirs, 0)
        _ = driver.conc(PdConcRequest(lent.word(sens, rows * PB_N * dirs), r.amounts, r.phys, r.offsets,
                                      lent.word(conc, rows * PB_CONC * dirs), s, rows, dirs, first_word))
        device_answer_end(sequence_ctx(), sens, rows * PB_N * dirs, MEMBER_F32, False)  # (`_lent_end` waits)
        device_answer_end(sequence_ctx(), conc, rows * PB_CONC * dirs, MEMBER_F32, False)


def pharmadev_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises -> List[ResultArray]:
    """ONE public pharmadev function (module note) over the request's words; answers the RESULT's fields (the door's
    dict, in its key order)."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    var driver = PdDriver(f5_companion(a[unsafe_offset=_A_TABLE]))
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("pharmadev native provider: unsupported compiled numeric mode")
    if operation == 1:
        return _nca(a, q, f, driver)
    if operation == 2:
        return _bioequivalence(a, q, f, driver)
    if operation == 3:
        return _drm(a, q, f, driver)
    if operation == 4:
        return _pbpk(a, q, f, driver)
    raise Error("RuntimeError: mojolearn.pharmadev: unknown operation " + String(operation))


def pharmadev_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PHARMADEV_FN_ADDRESSES or np != PHARMADEV_FN_INTS or nf != PHARMADEV_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: pharmadev function entry: the request layout differs")
        # the RESULT the entry mints (audit-p3-f3b SN2 "entry_result"): its handle is the result word
        f5_mint(pharmadev_fn_run(operation, aa, pp, ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
