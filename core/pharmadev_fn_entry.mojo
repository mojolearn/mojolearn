# SPDX-License-Identifier: Apache-2.0
"""THE PHARMADEV FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work bindings/pharmadev_native_door.mojo does between its UNPACK and the table
"mojolearn.pharmadev.native.v1" (its subject grouping, per-subject values, requests, failure words and the PACK of
the result columns), as typed Mojo the generic C function call reaches through core/function_rows_f5.mojo.
Python-free. The door's core bodies are CALLED (pkpd/door_run.mojo `pk_subject_changes`, `pk_pack_records`;
pharmadev/door_run.mojo `pd_fill_rows`, `pd_broadcast_rows`, `pd_unit_bioavailability`, `pd_pack_points`,
`pd_pack_curves`, `pd_pack_stats`; pharmadev/pharmadev_api.mojo `PdDriver` and its requests); what the door holds
in its own text (the argument rules, the result-column names, the failure sentences: lines 120-801) is here with
its words, and THE PYTHON PASS switches the door to this file's `pharmadev_fn_run` and deletes its copy.

OPERATIONS: 1 nca, 2 bioequivalence, 3 drm, 4 pbpk_simulate (PHARMADEV_FN_OPERATIONS).

THE C FORM (core/schema/functions/pharmadev.json): every column is a vector of one value per record (subject IDs
int64); a per-subject value (dose, duration, the physiology of pbpk_simulate) is a named value: None, a number, or
numbers (one per subject, or one row of `width` shared, or one row per subject: the door's rules) lent by address
with its count; bioequivalence's test and reference are (subjects,) or (subjects, metrics). Results are RESULT
handles named as the door's dict keys; a column whose length is the subject or curve count is data-sized (its count
is the entry's result word); the door's uint8 flags (bioequivalent, converged) are int32 0 / 1.

THE REQUEST (descriptor; all words borrowed for the call): see the slot constants below (_A_*, _I_*, _F_*); the
row arrays sit at addresses 0..8 with their axes at ints 2k, 2k + 1, the thirteen lent values at addresses 9..21
with their counts at ints 18..30 and their numbers / given-flags at floats 0..12 / 13..25.

CARE: once per call: the door's grouping pass (parallel), the door's fills (parallel), one table call, the door's
PACK (one copy per result column, the door's parallel packs; the uint8 flags widened over the units, as the door's
own small loop over metrics). Nothing per record here beyond the door's work. State: none."""
from std.memory import unsafe_memcpy, unsafe_memset_zero, bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_f5_shared import f5_lent_text, f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr
from pharmadev.door_run import (
    pd_broadcast_rows, pd_fill_rows, pd_unit_bioavailability, pd_pack_points, pd_pack_curves, pd_pack_stats, PD_FILL,
    PD_VOLUMES, PD_FLOWS,
)
from pkpd.door_run import pk_subject_changes, pk_pack_records
from pharmadev.pharmadev_api import PdDriver, PdNcaRequest, PdDrcRequest, PdPbpkRequest, PdBeRequest
from pharmadev.codes import (
    PD_AUC_LINEAR, PD_AUC_LINUP_LOGDOWN, PD_AUC_LINLOG, PD_ROUTE_EXTRAVASCULAR, PD_ROUTE_INTRAVASCULAR, PD_NCA_WORDS,
    PD_NCA_INTS, PD_ERR_TIME, PD_DRC_LL4, PD_DRC_LL5, PD_DRC_EMAX, PD_DRC_SIGEMAX, PD_DRC_STATS, PD_DRC_INTS, PB_N,
    PB_CONC, PB_PHYS, PB_V0, PB_NV, PB_Q0, PB_NQ, PB_KP0, PB_NKP, PB_BP, PB_FU, PB_CLINT, PB_CLR, PB_KA, PB_VMAX,
    PB_KM, PB_LUMEN, PB_LIVER,
)
from pkpd.codes import (
    PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS, PK_REC_F, PK_REC_I, PK_TERM_MM, PK_TERM_WORDS,
    PK_TERMS_MAX, PK_ERR_RECORD, PK_ERR_RATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS,
    PK_ERR_QUEUE, PK_ERR_SINGULAR, PK_ERR_SS2_LAG, PK_ERR_PARAMS,
)
from pharmadev.be_bodies import (
    PD_BE_2X2, PD_BE_PAIRED, PD_BE_PARALLEL, PD_BE_WORDS, PD_BE_EQUIV, PD_BE_ERR_VALUE, PD_BE_ERR_SEQUENCE,
)

comptime PHARMADEV_FN_ABI = "mojolearn.pharmadev.functions.v1"
comptime PHARMADEV_FN_OPERATION_COUNT = 5
comptime PHARMADEV_FN_ADDRESSES = 51
comptime PHARMADEV_FN_INTS = 37
comptime PHARMADEV_FN_FLOATS = 33
comptime PHARMADEV_FN_OPERATIONS = "1 nca -;2 bioequivalence -;3 drm -;4 pbpk_simulate -"

comptime _A_LENT = 9       # the thirteen lent values: 9 .. 21
comptime _A_TABLE = 22
comptime _A_TEXT0 = 23
comptime _A_TEXT1 = 24
comptime _A_OUT = 25       # the outputs: 25 ..
comptime _I_COUNT = 18     # the lent values' counts: 18 .. 30
comptime _I_K0 = 31        # min_hl_points / max_it / max_steps
comptime _I_K1 = 32        # allow_tmax_in_half_life / max_ss_iter
comptime _I_K2 = 33        # first_tmax / dense_output
comptime _I_TEXT0 = 34
comptime _I_TEXT1 = 35
comptime _I_P = 36         # drm: the parameter count of fct
comptime _F_GIVEN = 13     # the lent values' "a number was given" flags: 13 .. 25
comptime _F_X0 = 26
comptime _F_X1 = 27
comptime _F_X2 = 28
comptime _F_X3 = 29
comptime _F_X4 = 30
comptime _F_X5 = 31
comptime _F_X6 = 32


@always_inline
def _nan32() -> Float32:
    """The quiet NaN word of an absent per-subject value (the door's `_nan32`)."""
    return bitcast[DType.float32](UInt32(0x7FC00000))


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
    ids.append(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[0])
    pk_subject_changes(address, rows, offsets, ids)
    offsets.append(Int32(rows))
    return _Groups(offsets^, ids^)


def _column(address: Int, length: Int, rows: Int, name: String, where: String) raises:
    """The door's `_column` length rule (the C form makes every column a vector)."""
    if address != 0 and length != rows:
        raise Error("ValueError: " + where + ": " + name + " must be a 1-D array with one value per row ("
                    + String(rows) + ")")


def _per_unit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, j: Int, units: Int, name: String, where: String,
              fill: Float32) raises -> List[Float32]:
    """The door's `pd_per_unit` over lent value j: None (every unit `fill`), a number (every unit), or numbers of
    one value per unit."""
    var count = q[_I_COUNT + j]
    if count == 0:
        if f[_F_GIVEN + j] == 0.0:
            return List[Float32](length=units, fill=fill)
        return List[Float32](length=units, fill=Float32(f[j]))
    if count != units:
        raise Error("ValueError: " + where + ": " + name + " must be a number or a 1-D array with one value per "
                    + "subject (" + String(units) + ")")
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[_A_LENT + j])
    var dst = List[Float32](length=units, fill=Float32(0))
    for u in range(units):  # small-loop(one word per subject, the door's own copy into float32)
        dst[u] = Float32(src[u])
    return dst^


def _copy_rows(table: List[Float32], words: Int, units: Int, a: F5IntPtr, first: Int):
    """The door's `_pack_rows`: row w of the (words x units) table into output `first + w`."""
    var base = Int(table.unsafe_ptr())
    for w in range(words):  # driver-loop: over the result columns (one copy each)
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + first + w]),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=base + 4 * w * units),
                      count=units)
    _ = len(table)


def _copy_ids(ids: List[Int64], address: Int):
    unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address), src=ids.unsafe_ptr(),
                  count=len(ids))


def _widen_flags(src: List[UInt8], address: Int, count: Int):
    """The door's uint8 flags as the C form's int32 0 / 1 (one word per unit, as the door's small loop)."""
    var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
    for k in range(count):  # small-loop(one flag per unit)
        dst[k] = Int32(src[k])


# ---------------------------------------------------------------- nca


def _nca(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises -> Int:
    """The door's `_pd_nca`, in its order."""
    var where = String("nca")
    var rows = q[0]
    _column(a[1], q[2], rows, "time", where)
    var groups = _groups(a[2], q[4], rows, "subject", where)
    var s = len(groups.ids)
    var dose = _per_unit(a, q, f, 0, s, "dose", where, _nan32())
    var route_name = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
    var route: Int
    if route_name == "extravascular":
        route = PD_ROUTE_EXTRAVASCULAR
    elif route_name == "intravascular":
        route = PD_ROUTE_INTRAVASCULAR
    else:
        raise Error("ValueError: nca: route must be 'extravascular' or 'intravascular'")
    var duration = _per_unit(a, q, f, 1, s, "duration", where, Float32(0))
    var method_name = f5_lent_text(a[_A_TEXT1], q[_I_TEXT1])
    var method: Int
    if method_name == "lin up/log down":
        method = PD_AUC_LINUP_LOGDOWN
    elif method_name == "linear":
        method = PD_AUC_LINEAR
    elif method_name == "lin-log":
        method = PD_AUC_LINLOG
    else:
        raise Error("ValueError: nca: auc_method must be 'lin up/log down', 'linear' or 'lin-log'")
    var min_points = q[_I_K0]
    if min_points < 3:
        raise Error("ValueError: nca: min_hl_points must be at least 3")
    var factor = f[_F_X0]
    if not (factor >= 0.0) or factor - factor != 0.0:
        raise Error("ValueError: nca: adj_r_squared_factor must be a finite non-negative number")
    var table = List[Float32](length=PD_NCA_WORDS * s, fill=Float32(0))
    var ints = List[Int32](length=PD_NCA_INTS * s, fill=Int32(0))
    var request = PdNcaRequest(a[1], a[0], Int(groups.offsets.unsafe_ptr()), Int(dose.unsafe_ptr()),
                               Int(duration.unsafe_ptr()), Int(table.unsafe_ptr()), Int(ints.unsafe_ptr()), s, rows,
                               method, route, min_points, 1 if q[_I_K1] != 0 else 0, 1 if q[_I_K2] != 0 else 0, factor)
    var failed = driver.nca(request)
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
    _copy_rows(table, PD_NCA_WORDS, s, a, 0)
    pd_pack_points(a[_A_OUT + PD_NCA_WORDS], Int(ints.unsafe_ptr()), s)
    _copy_ids(groups.ids, a[_A_OUT + PD_NCA_WORDS + 1])
    _ = len(ints)
    _ = len(groups.offsets)
    return s


# ---------------------------------------------------------------- bioequivalence


def _bioequivalence(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises:
    """The door's `_pd_bioequivalence`, in its order (test and reference: "[n] or [n,k]", a vector one metric)."""
    var design_name = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
    var design: Int
    if design_name == "2x2":
        design = PD_BE_2X2
    elif design_name == "paired":
        design = PD_BE_PAIRED
    elif design_name == "parallel":
        design = PD_BE_PARALLEL
    else:
        raise Error("ValueError: bioequivalence: design must be '2x2', 'paired' or 'parallel'")
    var n_t = q[0]
    var n_r = q[2]
    var metrics = q[1]
    if q[3] != metrics:
        raise Error("ValueError: bioequivalence: test and reference must have the same number of metrics")
    if design != PD_BE_PARALLEL and n_t != n_r:
        raise Error("ValueError: bioequivalence: design '" + design_name + "' pairs every test value with the same "
                    + "subject's reference value; test and reference must have the same number of rows")
    var seq_addr = 0
    if design == PD_BE_2X2:
        if a[2] == 0:
            raise Error("ValueError: bioequivalence: design '2x2' requires sequence (0 = TR, test first; 1 = RT)")
        if q[4] != n_t:
            raise Error("ValueError: bioequivalence: sequence must have one value per subject (" + String(n_t) + ")")
        seq_addr = a[2]
    elif a[2] != 0:
        raise Error("ValueError: bioequivalence: sequence belongs to design '2x2'")
    var alpha = f[_F_X0]
    if not (alpha > 0.0 and alpha < 0.5):
        raise Error("ValueError: bioequivalence: alpha must be in (0, 0.5)")
    var theta1 = f[_F_X1]
    if not (theta1 > 0.0 and theta1 < 1.0):
        raise Error("ValueError: bioequivalence: theta1 must be in (0, 1)")
    var theta2 = 1.0 / theta1 if f[_F_X3] == 0.0 else f[_F_X2]
    if not (theta2 > 1.0) or theta2 - theta2 != 0.0:
        raise Error("ValueError: bioequivalence: theta2 must be a finite number above 1")
    var table = List[Float64](length=PD_BE_WORDS * metrics, fill=0.0)
    var err = List[Int32](length=2 * metrics, fill=Int32(0))
    var request = PdBeRequest(a[0], a[1], seq_addr, Int(table.unsafe_ptr()), Int(err.unsafe_ptr()), design, n_t, n_r,
                              metrics, alpha, theta1, theta2)
    _ = driver.be(request)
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
    var base = Int(table.unsafe_ptr())
    for w in range(PD_BE_EQUIV):  # driver-loop: over the float64 result columns (one copy each)
        unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + w]),
                      src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=base + 8 * w * metrics),
                      count=metrics)
    var eq = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + PD_BE_EQUIV])
    for j in range(metrics):  # small-loop(metrics: one flag each, the door's loop)
        eq[j] = Int32(1) if table[PD_BE_EQUIV * metrics + j] == 1.0 else Int32(0)
    _ = len(table)
    _ = len(err)


# ---------------------------------------------------------------- drm


def _drm(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises -> Int:
    """The door's `_pd_drm`, in its order."""
    var where = String("drm")
    var rows = q[0]
    _column(a[1], q[2], rows, "response", where)
    var groups = _groups(a[2], q[4], rows, "curveid", where)
    var curves = len(groups.ids)
    var fct = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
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
    if q[_I_P] != p:
        raise Error("RuntimeError: drm: the schema's parameter count of fct differs from the entry's")
    var has_w = a[3] != 0
    if has_w:
        _column(a[3], q[6], rows, "weights", where)
    var has_start = a[4] != 0
    var start = List[Float32]()
    if has_start:
        # the door's `pd_unit_rows`: (p,) for every curve (a vector: "[n] or [n,k]" reads it with k = 1) or
        # (curves, p)
        var shared = q[9] == 1 and q[8] == p
        var each = q[8] == curves and q[9] == p
        if not shared and not each:
            raise Error("ValueError: " + where + ": start must have shape (" + String(p) + ",) or ("
                        + String(curves) + ", " + String(p) + ")")
        start = List[Float32](length=curves * p, fill=Float32(0))
        if each:
            unsafe_memcpy(dest=start.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[4]),
                          count=curves * p)
        else:
            pd_broadcast_rows(Int(start.unsafe_ptr()), a[4], curves, p)
            _ = len(start)  # written by every task above
    var max_it = q[_I_K0]
    if max_it < 1:
        raise Error("ValueError: drm: max_it must be at least 1")
    var rel_tol = f[_F_X0]
    if not (rel_tol > 0.0) or rel_tol - rel_tol != 0.0:
        raise Error("ValueError: drm: rel_tol must be a finite positive number")
    var stats = List[Float32](length=PD_DRC_STATS * curves, fill=Float32(0))
    var ints = List[Int32](length=PD_DRC_INTS * curves, fill=Int32(0))
    var converged = List[UInt8](length=max(curves, 1), fill=UInt8(0))
    # coefficients and standard errors are written by the body straight into the outputs (their (curves, p) words)
    var request = PdDrcRequest(a[0], a[1], a[3] if has_w else 0, Int(groups.offsets.unsafe_ptr()),
                               Int(start.unsafe_ptr()) if has_start else 0, a[_A_OUT], a[_A_OUT + 1],
                               Int(stats.unsafe_ptr()), Int(ints.unsafe_ptr()), model, curves, rows, p, max_it,
                               1 if has_w else 0, 1 if has_start else 0, rel_tol)
    var failed = driver.drc(request)
    _ = len(start)
    if failed >= 0:
        var row = Int(ints[failed * PD_DRC_INTS + 1])
        raise Error("ValueError: drm: curve " + String(failed) + " (ID " + String(groups.ids[failed]) + "), row "
                    + String(row) + ": every dose must be finite and non-negative, every response finite and every "
                    + "weight positive")
    pd_pack_curves(a[_A_OUT + 2], a[_A_OUT + 3], a[_A_OUT + 4], a[_A_OUT + 5], a[_A_OUT + 6],
                   Int(converged.unsafe_ptr()), Int(stats.unsafe_ptr()), Int(ints.unsafe_ptr()), curves)
    _ = len(stats)  # read by every task above
    _ = len(ints)
    _widen_flags(converged, a[_A_OUT + 7], curves)
    _copy_ids(groups.ids, a[_A_OUT + 8])
    _ = len(groups.offsets)
    return curves


# ---------------------------------------------------------------- pbpk_simulate


def _pbpk_status_text(code: Int) -> String:
    """The door's `_pbpk_status_text`, its words."""
    if code == PK_ERR_RECORD:
        return "a malformed record (times must not decrease within a subject; EVID 0-4; CMT 0..15; SS 0-2; ADDL >= 0; II > 0 with SS or ADDL)"
    if code == PK_ERR_RATE:
        return "an infusion whose RATE is not 0 or positive"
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
    if code == PK_ERR_PARAMS:
        return ("an invalid parameter (volumes, partition coefficients and the blood-to-plasma ratio must be positive, "
                + "flows, clearances, ka and Vmax non-negative, fraction_unbound in (0, 1], km positive; "
                + "bioavailability, lag and initial amounts finite and non-negative)")
    return "an integration failure"


def _fill(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, j: Int, s: Int, width: Int, name: String, where: String,
          mut dst: List[Float32], stride: Int, at: Int, fill: Float32, kind: Int) raises:
    """The door's `_pd_fill_rows` over lent value j: None (the default of `kind`), a number (every word), one row of
    `width` for every subject (count width, and width != 1 or one subject), a row per subject (count s * width)."""
    var mode = 0
    var value = fill
    var src = 0
    var count = q[_I_COUNT + j]
    var rows32 = List[Float32]()
    if count == 0:
        if f[_F_GIVEN + j] != 0.0:
            mode = 1
            value = Float32(f[j])
    else:
        if count == width and (width != 1 or s == 1):
            mode = 2
        elif count == s * width:
            mode = 3
        else:
            raise Error("ValueError: " + where + ": " + name + " must be a number, or have shape (" + String(width)
                        + ",) or (" + String(s) + ", " + String(width) + ")")
        # the lent numbers are float64; the door admitted the array as float32 words (one rounding each)
        rows32 = List[Float32](length=count, fill=Float32(0))
        var lent = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[_A_LENT + j])
        for k in range(count):  # small-loop(the lent row words, the door's admission into float32)
            rows32[k] = Float32(lent[k])
        src = Int(rows32.unsafe_ptr())
    pd_fill_rows(Int(dst.unsafe_ptr()), src, mode, value, kind, s, width, stride, at)
    _ = len(dst)  # written by every task above
    _ = len(rows32)  # read by every task above


def _given(q: F5IntPtr, f: F5FloatPtr, j: Int) -> Bool:
    """Lent value j was given (a number or numbers), not None."""
    return q[_I_COUNT + j] > 0 or f[_F_GIVEN + j] != 0.0


def _pbpk(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, driver: PdDriver) raises -> Int:
    """The door's `_pd_pbpk`, in its order. Lent values: 0 volumes, 1 flows, 2 partition_coefficients,
    3 blood_to_plasma, 4 fraction_unbound, 5 hepatic_clint, 6 renal_clearance, 7 ka, 8 vmax, 9 km,
    10 bioavailability, 11 lag, 12 initial."""
    var where = String("pbpk_simulate")
    var rows = q[0]
    var mname = f5_lent_text(a[_A_TEXT0], q[_I_TEXT0])
    var method = PK_METHOD_BDF
    if mname == "BDF":
        method = PK_METHOD_BDF
    elif mname == "RK45":
        method = PK_METHOD_RK45
    elif mname == "expm":
        method = PK_METHOD_EXPM
    else:
        raise Error("ValueError: pbpk_simulate: method must be 'BDF', 'RK45' or 'expm'")
    var saturable = _given(q, f, 8)
    if saturable != _given(q, f, 9):
        raise Error("ValueError: pbpk_simulate: vmax and km go together (the saturable hepatic term)")
    if saturable and method == PK_METHOD_EXPM:
        raise Error("ValueError: pbpk_simulate: the saturable hepatic term (vmax, km) needs method='BDF' or 'RK45'")
    # the records: amt, rate, ii (float32), evid, cmt, ss, addl (int32), each absent or one value per row
    _column(a[1], q[2], rows, "amt", where)
    _column(a[5], q[10], rows, "rate", where)
    _column(a[6], q[12], rows, "ii", where)
    _column(a[3], q[6], rows, "evid", where)
    _column(a[4], q[8], rows, "cmt", where)
    _column(a[7], q[14], rows, "ss", where)
    _column(a[8], q[16], rows, "addl", where)
    var rf = List[Float32](length=rows * PK_REC_F, fill=Float32(0))
    var ri = List[Int32](length=rows * PK_REC_I, fill=Int32(0))
    pk_pack_records(Int(rf.unsafe_ptr()), Int(ri.unsafe_ptr()), a[0], a[1], a[5], a[6], a[3], a[4], a[7], a[8], rows)
    _ = len(rf)  # written by every task above
    _ = len(ri)
    var groups = _groups(a[2], q[4], rows, "id", where)
    var s = len(groups.ids)
    var phys = List[Float32](length=s * PB_PHYS, fill=Float32(0))
    _fill(a, q, f, 0, s, PB_NV, "volumes", where, phys, PB_PHYS, PB_V0, Float32(0), PD_VOLUMES)
    _fill(a, q, f, 1, s, PB_NQ, "flows", where, phys, PB_PHYS, PB_Q0, Float32(0), PD_FLOWS)
    _fill(a, q, f, 2, s, PB_NKP, "partition_coefficients", where, phys, PB_PHYS, PB_KP0, Float32(1.0), PD_FILL)
    _fill(a, q, f, 3, s, 1, "blood_to_plasma", where, phys, PB_PHYS, PB_BP, Float32(1.0), PD_FILL)
    _fill(a, q, f, 4, s, 1, "fraction_unbound", where, phys, PB_PHYS, PB_FU, Float32(1.0), PD_FILL)
    _fill(a, q, f, 5, s, 1, "hepatic_clint", where, phys, PB_PHYS, PB_CLINT, Float32(0), PD_FILL)
    _fill(a, q, f, 6, s, 1, "renal_clearance", where, phys, PB_PHYS, PB_CLR, Float32(0), PD_FILL)
    _fill(a, q, f, 7, s, 1, "ka", where, phys, PB_PHYS, PB_KA, Float32(1.0), PD_FILL)
    _fill(a, q, f, 8, s, 1, "vmax", where, phys, PB_PHYS, PB_VMAX, Float32(0), PD_FILL)
    _fill(a, q, f, 9, s, 1, "km", where, phys, PB_PHYS, PB_KM, Float32(1.0), PD_FILL)
    var dmod = List[Float32](length=s * 4 * PB_N, fill=Float32(0))
    pd_unit_bioavailability(Int(dmod.unsafe_ptr()), s)
    _ = len(dmod)  # written by every task above
    _fill(a, q, f, 10, s, 1, "bioavailability", where, dmod, 4 * PB_N, PB_LUMEN, Float32(1.0), PD_FILL)
    _fill(a, q, f, 11, s, 1, "lag", where, dmod, 4 * PB_N, PB_N + PB_LUMEN, Float32(0), PD_FILL)
    var x0 = List[Float32](length=s * PB_N, fill=Float32(0))
    _fill(a, q, f, 12, s, PB_N, "initial", where, x0, PB_N, 0, Float32(0), PD_FILL)
    var spec = List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))
    if saturable:
        spec[0] = Int32(1)
        spec[1] = Int32(PK_TERM_MM)
        spec[2] = Int32(PB_LIVER)
        spec[5] = Int32(0)
    var rtol = f[_F_X0]
    var atol = f[_F_X1]
    var max_step = f[_F_X2]
    var first_given = f[_F_X4] != 0.0
    var first_step = f[_F_X3] if first_given else 0.0
    var dense = q[_I_K2] != 0
    var max_steps = q[_I_K0]
    var ss_rtol = f[_F_X5]
    var ss_atol = f[_F_X6]
    var max_ss_iter = q[_I_K1]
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
    # amounts and concentrations: the generic call's outputs, zero-filled as the door's `admitted_zeros`
    unsafe_memset_zero(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT]), rows * PB_N)
    unsafe_memset_zero(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_OUT + 1]), rows * PB_CONC)
    var stats = List[Int32](length=s * PK_STAT_WORDS, fill=Int32(0))
    var request = PdPbpkRequest(Int(rf.unsafe_ptr()), Int(ri.unsafe_ptr()), Int(groups.offsets.unsafe_ptr()),
                                Int(phys.unsafe_ptr()), Int(dmod.unsafe_ptr()), Int(x0.unsafe_ptr()),
                                Int(spec.unsafe_ptr()), a[_A_OUT], a[_A_OUT + 1], Int(stats.unsafe_ptr()), method, s,
                                rows, 1 if saturable else 0, 1 if dense else 0, max_steps, max_ss_iter, rtol, atol,
                                max_step, first_step, ss_rtol, ss_atol)
    var failed = driver.pbpk(request)
    _ = len(rf)
    _ = len(ri)
    _ = len(phys)
    _ = len(dmod)
    _ = len(x0)
    _ = len(spec)
    if failed >= 0:
        var code = Int(stats[failed * PK_STAT_WORDS])
        var row = Int(stats[failed * PK_STAT_WORDS + 1])
        raise Error("ValueError: pbpk_simulate: subject " + String(failed) + " (ID " + String(groups.ids[failed])
                    + "), record " + String(row) + ": " + _pbpk_status_text(code))
    var counts: List[Int] = [a[_A_OUT + 2], a[_A_OUT + 3], a[_A_OUT + 4], a[_A_OUT + 5]]
    pd_pack_stats(Int(counts.unsafe_ptr()), Int(stats.unsafe_ptr()), s)
    _ = len(counts)  # read by every task above
    _ = len(stats)
    _copy_ids(groups.ids, a[_A_OUT + 6])
    _ = len(groups.offsets)
    return s


def pharmadev_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises -> Int:
    """ONE public pharmadev function (module note) over the request's words; answers the unit count of its
    data-sized outputs (0 for bioequivalence)."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    var driver = PdDriver(f5_companion(a[_A_TABLE]))
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("pharmadev native provider: unsupported compiled numeric mode")
    if operation == 1:
        return _nca(a, q, f, driver)
    if operation == 2:
        _bioequivalence(a, q, f, driver)
        return 0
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
        var units = pharmadev_fn_run(operation, aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = units
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
