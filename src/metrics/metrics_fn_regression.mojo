# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""r2_score, mean_squared_error, mean_absolute_error, root_mean_squared_error ON THE ROUTE PYTHON TAKES (audit-p3-f1b,
2026-12-06; ops 46-49 of core/metrics_fn_entry.mojo; the audit brief's item 3, F1 DOUBT 1).

The Python door (bindings/mcls_cluster_door.mojo `_r2` :645-723, `_regression_error` :587-642) runs these four on TWO
kernels, chosen per call:
  THE DEFAULT CALL (r2_score: multioutput the str 'uniform_average', force_finite true, y_true a vector or an (n, 1)
  column; the errors: the same and no sample_weight): the regression default table (core/metrics_entry_table.mojo
  MR_R2 / MR_R2_WEIGHTED, MR_MSE / MR_MAE / MR_RMSE: metrics/host/r2_entry_host.mojo, metrics/r2_entry_device.mojo),
  over the 1-D loaders' float32 words (`mc_f32_1d` / `mc_regression_f32_1d`: the exact-vector path,
  bindings/metrics_vector_input_pyapi_unpack.mojo `metric_f32_vector`) and their words;
  EVERY OTHER CALL: the regression entry's x_metrics program (core/metrics_reg_entry.mojo `metrics_reg_entry_v1`,
  unadmitted: it runs the door's value refusals itself) after `_reg_new`'s target checks in its words.
The lane's C rows took the program for every call, so a C r2_score of a 1-D column differed from Python's in the
kernel (and could in the bits) and in its NaN words. These ops take Python's route: the same kernels, the same
words, the same bits as the Python door on the same column. The route rule is the door's, read once per call.

PRODUCT DEFECT (stated in ~/mojolearn-evidence/briefs-20261206/audit-p3-f1b-RESULT.md, ANDREW'S CALL): Python's two
routes give one mathematical input two kernels: r2_score(y, p) and r2_score(y, p, multioutput='raw_values')[0] (or
force_finite=False on a non-constant y, or a None multioutput), and mean_squared_error(y, p) and
mean_squared_error(y, p, sample_weight=ones), run different reductions and may differ in the last bits. One route
should serve every call shape; which one is a measurement (AGENTS.md "When a removal needs a measurement"), not this
audit's to decide.

OUTPUTS: one minted RESULT (core/metrics_fn_out.mojo): "score" / "loss" a float (rank 0), or with 'raw_values' the
[d] float64 array; fewer than two samples on the program route: r2's NaN float and its NOTICE (the door answers a
float NaN even for 'raw_values', bindings/metrics_reg_door.mojo:385-389).

CARE: once per call: the route compares, the 1-D loaders' finiteness scans (the door's), one table or entry call;
nothing per row in this file. No state.
"""
from std.memory import bitcast
from core.member_abi import MEMBER_F32, MEMBER_F64
from core.device_write import DEVICE_ARRAY_BIT
from core.entry_table import EntryRef, entry_ref_call
from metrics.metrics_entry_table import MR_R2, MR_R2_WEIGHTED, MR_MSE, MR_MAE, MR_RMSE
from metrics.metrics_reg_entry import (
    metrics_reg_entry_v1, METRICS_REG_ADDRESSES, METRICS_REG_INTS, METRICS_REG_FLOATS, METRICS_REG_FLAG_FORCE_FINITE,
)
from metrics.metrics_reg_run import reg_check_custom
# lane seams (2026-12-10): the codes moved unchanged to core
from core.metric_codes import REG_R2, REG_MSE, REG_MAE, REG_RMSE, REG_MO_UNIFORM, REG_MO_RAW, REG_MO_CUSTOM, REG_REPORT
from metrics.metrics_fn_request import (
    FnWords, FnFloats, fn_companion,
    FA_TRUE, FA_PRED, FA_WEIGHTS, FA_PROGRAM, FA_R2, FA_MULTI,
    FI_N, FI_TRUE_DTYPE, FI_PRED_DTYPE, FI_FORM, FI_FLAGS, FI_AVERAGE, FI_PRED_ROWS, FI_TRUE_COLS, FI_PRED_COLS,
    FI_TRUE_RANK, FI_PRED_RANK, FI_MULTI_COUNT,
    FF_ZD,
    FN_R2, FN_MSE, FN_MAE, FN_RMSE,
)
from metrics.metrics_fn_out import FnOut, FN_NOTICE_UNDEFINED_METRIC
from core.arena_prog_run import MetricRoute
from metrics.metric_lent import MetricLent, metric_check_weights
from metrics.metric_side_run import side_all_finite
from metrics.metrics_fn_kept import fn_kept_open, fn_kept_input  # THE KEPT INPUTS (the default table route)
from metrics.metrics_cluster_table import cluster_slots_run
from metrics.metrics_fn_request import fn_route, FA_CLUSTER, FI_REG_WEIGHTS_DTYPE
from metrics.slot_ops import MS_R2, MS_R2_W, MS_MSE, MS_MAE, MS_RMSE

comptime _NAN = bitcast[DType.float64](UInt64(0x7FF8000000000000))
comptime _NOT_FINITE = " contains NaN or infinity; remove or replace the non-finite values first"


def _caller(op: Int) -> String:
    if op == FN_R2:
        return String("r2_score")
    if op == FN_MSE:
        return String("mean_squared_error")
    if op == FN_MAE:
        return String("mean_absolute_error")
    return String("root_mean_squared_error")


def _vector_1d(q: FnWords, true: Bool) raises -> Int:
    """`_metric_vector_shape` (bindings/metrics_vector_input_pyapi_unpack.mojo:19-26): a vector or an (n, 1) column,
    not empty; its rows."""
    var name = String("y_true") if true else String("y_pred")
    var rows = q[unsafe_offset=FI_N] if true else q[unsafe_offset=FI_PRED_ROWS]
    var cols = q[unsafe_offset=FI_TRUE_COLS] if true else q[unsafe_offset=FI_PRED_COLS]
    var rank = q[unsafe_offset=FI_TRUE_RANK] if true else q[unsafe_offset=FI_PRED_RANK]
    if rank == 2 and cols != 1 or (rank == 0 and cols > 1):
        raise Error("ValueError: mojolearn metrics: " + name + " must be 1-D, got shape (" + String(rows) + ", " + String(cols)
                    + ")")
    if rows == 0:
        raise Error("ValueError: mojolearn metrics: " + name + " is empty")
    return rows


def _table_side(route: MetricRoute, at: Int, q: FnWords, true: Bool, regression: Bool) raises:
    """One side through the 1-D loader of the default call (`mc_f32_1d(x, name, True)` for r2_score, any numeric
    dtype; `mc_regression_f32_1d` for the errors, float32 / float64 only), in its order: shape, empty, dtype,
    finiteness (`at`: the side's host words, or the hand-off word of a side lent on the device, lane w891)."""
    var name = String("y_true") if true else String("y_pred")
    var rows = _vector_1d(q, true)
    var dtype = (q[unsafe_offset=FI_TRUE_DTYPE] if true else q[unsafe_offset=FI_PRED_DTYPE]) & ~DEVICE_ARRAY_BIT
    if regression and dtype != MEMBER_F32 and dtype != MEMBER_F64:
        raise Error("TypeError: mojolearn regression metrics: " + name + " must have dtype float32 or float64")
    if not side_all_finite(route, at, rows):
        raise Error("ValueError: mojolearn metrics: " + name + _NOT_FINITE)


def _options_side(q: FnWords, true: Bool, caller: String) raises:
    """`_reg_target` (bindings/metrics_reg_door.mojo:137-176, the exact path `metric_reg_target`): float32 /
    float64, a nonempty (n,) or (n, n_outputs) array; its finiteness is the regression entry's own check
    (`reg_check_target`, unadmitted)."""
    var name = String("y_true") if true else String("y_pred")
    var dtype = (q[unsafe_offset=FI_TRUE_DTYPE] if true else q[unsafe_offset=FI_PRED_DTYPE]) & ~DEVICE_ARRAY_BIT
    if dtype != MEMBER_F32 and dtype != MEMBER_F64:
        raise Error("TypeError: mojolearn " + caller + ": " + name + " must have dtype float32 or float64")
    var rows = q[unsafe_offset=FI_N] if true else q[unsafe_offset=FI_PRED_ROWS]
    var cols = q[unsafe_offset=FI_TRUE_COLS] if true else q[unsafe_offset=FI_PRED_COLS]
    if rows == 0 or cols == 0:
        raise Error("ValueError: mojolearn " + caller + ": " + name + " must be a nonempty (n,) or (n, n_outputs) array")


def metrics_fn_regression(op: Int, a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """One of r2_score, mean_squared_error, mean_absolute_error, root_mean_squared_error (module note): the RESULT's
    handle."""
    var caller = _caller(op)
    var n = q[unsafe_offset=FI_N]
    var mo = q[unsafe_offset=FI_AVERAGE]
    # the door's route rule (mcls_cluster_door.mojo :593-594 errors, :655-657 r2): multioutput the STR
    # 'uniform_average' (None, FF_ZD 1.0, takes the program), y_true a vector or an (n, 1) column, r2's
    # bool(force_finite), the errors' sample_weight None
    var mo_str_uniform = mo == REG_MO_UNIFORM and f[unsafe_offset=FF_ZD] == 0.0
    var column = (q[unsafe_offset=FI_TRUE_RANK] != 2 and q[unsafe_offset=FI_TRUE_COLS] <= 1) or (q[unsafe_offset=FI_TRUE_RANK] == 2 and q[unsafe_offset=FI_TRUE_COLS] == 1)
    var weighted = a[unsafe_offset=FA_WEIGHTS] != 0
    var table: Bool
    if op == FN_R2:
        table = mo_str_uniform and q[unsafe_offset=FI_FORM] != 0 and column
    else:
        table = not weighted and mo_str_uniform and column
    var res = FnOut()
    var name = String("score") if op == FN_R2 else String("loss")
    if table:
        var route = fn_route(a, q)
        var lent = MetricLent()  # lane w891: the sides lent on the device
        var truth = lent.side(a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], n)
        var prediction = lent.side(a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], q[unsafe_offset=FI_PRED_ROWS])
        var w = lent.side(a[unsafe_offset=FA_WEIGHTS], q[unsafe_offset=FI_REG_WEIGHTS_DTYPE], n)  # (lane w911: 0 where none are given)
        _table_side(route, truth, q, True, op != FN_R2)
        _table_side(route, prediction, q, False, op != FN_R2)
        if q[unsafe_offset=FI_PRED_ROWS] != n:
            # `mc_pair_check(y, yh, "y_true", "y_pred")` (bindings/mcls_common_unpack.mojo:747-753)
            raise Error("ValueError: mojolearn metrics: y_true has " + String(n) + " entries and y_pred has "
                        + String(q[unsafe_offset=FI_PRED_ROWS]) + "; they must be the same length")
        if op == FN_R2 and weighted:
            # `mc_weights(sample_weight, n, "r2_score")`: its shape and count words were the call surface's
            metric_check_weights(w, n, caller)
        # THE KEPT INPUTS (2026-12-17, metrics/metrics_fn_kept.mojo): inside the caller-held resident scope on a GPU
        # image the targets (the caller's float32, or the scope's kept conversion of float64 ones) and the weights stay
        # in the scope, read by the table's device-input form (the cluster table's CLUSTER_OP_SLOTS: MS_R2 / MS_R2_W /
        # MS_MSE / MS_MAE / MS_RMSE, the same kernels on the same words); else the table's host-input operations
        # A side lent on the device takes the same form: its slot is the lent words.
        var keeping = fn_kept_open(route)
        if keeping or lent.kept.active():
            ref kept = lent.kept
            if truth >= 0:
                kept.add(truth, fn_kept_input(route, truth, n) if keeping else -1, List[Int32]())
            if prediction >= 0:
                kept.add(prediction, fn_kept_input(route, prediction, n) if keeping else -1, List[Int32]())
            if op == FN_R2 and w > 0:
                kept.add(w, fn_kept_input(route, w, n) if keeping else -1, List[Int32]())
            if kept.active():
                var ms = MS_MSE if op == FN_MSE else (MS_MAE if op == FN_MAE else MS_RMSE)
                var addrs: List[Int] = [truth, prediction]
                if op == FN_R2:
                    ms = MS_R2
                    if weighted:
                        ms = MS_R2_W
                        addrs.append(w)
                var ints: List[Int] = [n]
                var values = List[Float64]()
                _ = cluster_slots_run(fn_companion(a, FA_CLUSTER, "cluster label-pair table"), ms, kept, addrs, ints,
                                      List[Float64](), List[Int](), values)
                _ = lent^  # its slots were the run's
                res.f64(name, values[0])
                return res.mint()
        var entry = fn_companion(a, FA_R2, "regression default table")
        var value: Array[Float64, 1] = [0.0]
        if op == FN_R2:
            var p: Array[Int, 1] = [n]
            var fl: Array[Float64, 0] = []
            if weighted:
                var a4: Array[Int, 4] = [a[unsafe_offset=FA_TRUE], a[unsafe_offset=FA_PRED], a[unsafe_offset=FA_WEIGHTS], Int(value.unsafe_ptr())]
                _ = entry_ref_call(entry, MR_R2_WEIGHTED, a4, p, fl)
            else:
                var a3: Array[Int, 3] = [a[unsafe_offset=FA_TRUE], a[unsafe_offset=FA_PRED], Int(value.unsafe_ptr())]
                _ = entry_ref_call(entry, MR_R2, a3, p, fl)
            res.f64(name, value[0])
        else:
            # care-classical (2026-12-08): the one-call MR_MSE / MR_MAE / MR_RMSE (the two-phase MR_LOAD /
            # MR_ON_LOADED / MR_FREE is the Python door's GIL window; a C call holds none: no heap handle, one entry
            # call instead of three, the same body and copies)
            var table_op = MR_MSE if op == FN_MSE else (MR_MAE if op == FN_MAE else MR_RMSE)
            var p: Array[Int, 1] = [n]
            var fl: Array[Float64, 0] = []
            var a3: Array[Int, 3] = [a[unsafe_offset=FA_TRUE], a[unsafe_offset=FA_PRED], Int(value.unsafe_ptr())]
            _ = entry_ref_call(entry, table_op, a3, p, fl)
            res.f64(name, value[0])
        _ = value
        return res.mint()
    # the program route: `_reg_new`'s checks in its words, then the regression entry (unadmitted: every value
    # refusal of the door runs there, in its words)
    _options_side(q, True, caller)
    _options_side(q, False, caller)
    var d = max(q[unsafe_offset=FI_TRUE_COLS], 1)
    var dp = max(q[unsafe_offset=FI_PRED_COLS], 1)
    if n != q[unsafe_offset=FI_PRED_ROWS] or d != dp:
        raise Error("ValueError: mojolearn " + caller + ": y_true and y_pred have different shapes (" + String(n) + ", " + String(d)
                    + ") and (" + String(q[unsafe_offset=FI_PRED_ROWS]) + ", " + String(dp) + ")")
    if f[unsafe_offset=FF_ZD] == 2.0:
        # F1 DOUBT 3: multioutput a number (or bool) is one custom weight to the door (metrics_reg_door.mojo:236-243
        # `float(v)` of the flattened value), refused by `reg_check_custom(1, d)` in its words
        reg_check_custom(1, d)
    var metric = REG_R2 if op == FN_R2 else (REG_MSE if op == FN_MSE else (REG_MAE if op == FN_MAE else REG_RMSE))
    var raw = mo == REG_MO_RAW
    var values = List[Float64](length=max(d, 1), fill=0.0)
    var flags = q[unsafe_offset=FI_FLAGS]
    if op == FN_R2 and q[unsafe_offset=FI_FORM] != 0:
        flags |= METRICS_REG_FLAG_FORCE_FINITE
    # multioutput as array-like output weights (lane parity-main G01, as origin/main's door `_reg_new`): the weights
    # lent at FA_MULTI with their count in FI_MULTI_COUNT (metrics.json `aux_counts`), handed to the regression
    # entry's address 3 / ints[4], whose run refuses a count other than d in the door's words
    var custom_at = a[unsafe_offset=FA_MULTI] if mo == REG_MO_CUSTOM else 0
    var custom_count = q[unsafe_offset=FI_MULTI_COUNT] if mo == REG_MO_CUSTOM else 0
    var ra: Array[Int, METRICS_REG_ADDRESSES] = [
        a[unsafe_offset=FA_TRUE], a[unsafe_offset=FA_PRED], a[unsafe_offset=FA_WEIGHTS], custom_at, Int(values.unsafe_ptr()), a[unsafe_offset=FA_PROGRAM], 0,
    ]
    var rq: Array[Int, METRICS_REG_INTS] = [n, d, mo, flags, custom_count, d if raw else 1, -1, -1, -1,
                                             q[unsafe_offset=FI_TRUE_DTYPE], q[unsafe_offset=FI_PRED_DTYPE], q[unsafe_offset=FI_REG_WEIGHTS_DTYPE]]
    var rf: Array[Float64, METRICS_REG_FLOATS] = [0.0]
    var warn = entry_ref_call(EntryRef(metrics_reg_entry_v1, 0), metric, Int(ra.unsafe_ptr()), METRICS_REG_ADDRESSES,
                              Int(rq.unsafe_ptr()), METRICS_REG_INTS, Int(rf.unsafe_ptr()), METRICS_REG_FLOATS)
    _ = ra  # the request words are addresses, not owners
    _ = rq
    _ = rf
    if warn != 0:
        # `_reg_metric_finite` / `_reg_metric`: fewer than two samples: the warning and a float NaN (even with
        # 'raw_values', bindings/metrics_reg_door.mojo:385-389)
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "R^2 score is not well-defined with less than two samples.")
        res.f64(name, _NAN)
    elif raw:
        res.copy_in(name, MEMBER_F64, Int(values.unsafe_ptr()), d)
    else:
        res.f64(name, values[0])
    _ = len(values)
    return res.mint()


def metrics_fn_regression_report(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """regression_report (op FN_REG_REPORT; lane old-python-core r2 F12, the old bindings/metrics_reg_door.mojo
    `_regression_report` :392-418): `_reg_new`'s target checks in its words (caller "regression_report"; multioutput
    'variance_weighted' is refused by the schema's spellings, as `variance_ok=False`), then ONE run of the regression
    entry's REG_REPORT (unadmitted: its value refusals run there), as the door ran it. The numeric_mode refusal is the
    schema row's (identical only). OUTPUTS: one minted RESULT, "mean_squared_error", "mean_absolute_error",
    "r2_score": each a float, or with 'raw_values' the [d] float64 array; fewer than two samples: r2_score a NaN float
    and its NOTICE. CARE: once per call; one entry call, the RESULT's few allocations."""
    var caller = String("regression_report")
    var n = q[unsafe_offset=FI_N]
    var mo = q[unsafe_offset=FI_AVERAGE]
    _options_side(q, True, caller)
    _options_side(q, False, caller)
    var d = max(q[unsafe_offset=FI_TRUE_COLS], 1)
    var dp = max(q[unsafe_offset=FI_PRED_COLS], 1)
    if n != q[unsafe_offset=FI_PRED_ROWS] or d != dp:
        raise Error("ValueError: mojolearn " + caller + ": y_true and y_pred have different shapes (" + String(n) + ", " + String(d)
                    + ") and (" + String(q[unsafe_offset=FI_PRED_ROWS]) + ", " + String(dp) + ")")
    if f[unsafe_offset=FF_ZD] == 2.0:
        reg_check_custom(1, d)  # a number given as multioutput: one custom weight (as metrics_fn_regression)
    var raw = mo == REG_MO_RAW
    var k = d if raw else 1
    var values = List[Float64](length=3 * k, fill=0.0)
    var flags = q[unsafe_offset=FI_FLAGS]
    if q[unsafe_offset=FI_FORM] != 0:
        flags |= METRICS_REG_FLAG_FORCE_FINITE
    var custom_at = a[unsafe_offset=FA_MULTI] if mo == REG_MO_CUSTOM else 0
    var custom_count = q[unsafe_offset=FI_MULTI_COUNT] if mo == REG_MO_CUSTOM else 0
    var ra: Array[Int, METRICS_REG_ADDRESSES] = [
        a[unsafe_offset=FA_TRUE], a[unsafe_offset=FA_PRED], a[unsafe_offset=FA_WEIGHTS], custom_at, Int(values.unsafe_ptr()), a[unsafe_offset=FA_PROGRAM], 0,
    ]
    var rq: Array[Int, METRICS_REG_INTS] = [n, d, mo, flags, custom_count, 3 * k, -1, -1, -1, q[unsafe_offset=FI_TRUE_DTYPE],
                                             q[unsafe_offset=FI_PRED_DTYPE], q[unsafe_offset=FI_REG_WEIGHTS_DTYPE]]
    var rf: Array[Float64, METRICS_REG_FLOATS] = [0.0]
    var warn = entry_ref_call(EntryRef(metrics_reg_entry_v1, 0), REG_REPORT, Int(ra.unsafe_ptr()),
                              METRICS_REG_ADDRESSES, Int(rq.unsafe_ptr()), METRICS_REG_INTS, Int(rf.unsafe_ptr()),
                              METRICS_REG_FLOATS)
    _ = ra  # the request words are addresses, not owners
    _ = rq
    _ = rf
    var res = FnOut()
    if raw:
        res.copy_in("mean_squared_error", MEMBER_F64, Int(values.unsafe_ptr()), k)
        res.copy_in("mean_absolute_error", MEMBER_F64, Int(values.unsafe_ptr()) + 8 * k, k)
    else:
        res.f64("mean_squared_error", values[0])
        res.f64("mean_absolute_error", values[1])
    if warn != 0:
        # the door's `_undefined` and a float NaN (even with 'raw_values', metrics_reg_door.mojo:412-414)
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "R^2 score is not well-defined with less than two samples.")
        res.f64("r2_score", _NAN)
    elif raw:
        res.copy_in("r2_score", MEMBER_F64, Int(values.unsafe_ptr()) + 16 * k, k)
    else:
        res.f64("r2_score", values[2])
    _ = len(values)
    return res.mint()
