# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-input form of the `_mojolearn_metrics` kernel entries (lane
vdf-xm-kernels, 2026-11-24): ONE typed body per entry over inputs that are
each a resident store slot (read in place) or a host address (uploaded
once), `metrics/slot_inputs.mojo`. (2026-12-17) The C function entries
reach it through the cluster label-pair table's CLUSTER_OP_SLOTS
(metrics/cluster_entry_device.mojo, metrics/metrics_cluster_table.mojo
`cluster_slots_run`) when at least one input of the call is kept in the
caller-held resident scope, and the table's host-input operations
otherwise; a label input may carry a class table, mapped on the device
(`_codes_in`).

Every body is the host-list entry's body of `metrics/estimator.mojo` with
the upload replaced by the view: the SAME hand-tuned metrics/impl kernels on
the SAME words, so the SAME bits as the host-input entries and, by the
contract, the CPU column. The host-list entries' value scans run on the
device (`MetricInputs.scan_*`) with their refusal words. Results come back
once: a scalar, or the entry's output array written to the caller's host
address as the host entry writes it.

Operations and their words (inputs are (address, slot) pairs, in order):

    op                  inputs                  ints                            floats  outs           values
    MS_ACCURACY         yt i32, yp i32          n                               -       -              1
    MS_ACCURACY_W       yt, yp, w f32           n                               -       -              1
    MS_RAND, MS_ARI     yt, yp                  n                               -       -              1
    MS_MI, MS_FM,
    MS_HOMOG, MS_COMPL  yt, yp                  n, lower, upper                 -       -              1
    MS_V_MEASURE        yt, yp                  n, lower, upper                 beta    -              1
    MS_HCV              yt, yp                  n, lower, upper                 beta    -              3
    MS_ENTROPY          labels                  n, lower, upper                 -       -              1
    MS_R2, MS_KL,
    MS_MSE/MAE/RMSE     a f32, b f32            n                               -       -              1
    MS_R2_W             y, yh, w f32            n                               -       -              1
    MS_ROC_AUC          y i32, scores f32       n                               -       -              1
    MS_PR_CURVE         y i32, scores f32       n                               -       prec, rec, thr returns m
                                                                                        (n+1, n+1, n;
                                                                                        slots' words:
                                                                                        stay there)
    MS_LOG_LOSS         y i32, proba f32        n, k, normalize                 -       -              1
    MS_CONFUSION        yt, yp                  n, k, normalization             -       out (k*k)      returns k*k
    MS_PRFS             yt, yp                  n, k, avg, pos, zero, selected  -       out            returns count
    MS_SILHOUETTE       X f32, labels i32       rows, cols, n_labels, chunk, sx -       scores (rows;  1 (mean)
                                                                                        a slot's word:
                                                                                        stay there)
    MS_TRUST            X f32, X_emb f32        n, m, d, n_neighbors, batch, sx, -      -              1
                                                1 when X is the n x n distances
    MS_ENCODE           labels (slot only)      n, kind, item, codes slot       -       classes (host) returns k
    MS_ENCODE_PAIR      yt, yp (item 4 / 8)     n, kind, item, codes_t, codes_p -       classes|0      returns k
    MS_GATHER           codes (slot only)       n, nt, dst slot                 -       table (host)   first miss|-1

MS_SILHOUETTE's words after `sx`: the metric's word and its aux word
(metrics/silhouette_cells.mojo).

`sx`: 0 when the door scanned X on the host; else the X finiteness refusal
runs here on the device (1 silhouette_score / trustworthiness, 2
silhouette_samples: the door's words), for an X the door never saw on the
host (a DeviceRows fold gathered on the device).

MS_TRUST: X is read in place; X_embedded too when it is a slot (lane
vdf-xm-wire: the embedded k-NN's index is the slot and its queries the same
rows copied on the device, neighbors/estimator.mojo
`_knn_search_on_device_index` `self_queries`), else the host address the
search uploads. MS_ENCODE is lane vdf-xm-labels' `metric_encode_resident`
writing the codes into a store slot the caller made (`metric_slot_create`),
so a resident label vector's codes reach the kernel entry without a host
round trip.

MS_ENCODE_PAIR (lane vdf-xm-wire) is the DEVICE UNION STEP of a label pair,
the device twin of core/metrics_cluster_table.mojo `cluster_union_codes`:
both vectors (each a slot or a host address, the host one uploaded once) are
concatenated on the device (two device-to-device copies), encoded ONCE by the
order rule over the 2n labels (`metric_encode_resident`), and the two halves
of the codes are copied into the caller's two code slots (`metric_slot_create`),
where the next entry call (MS_MI .. MS_HCV over [0, k-1], MS_CONFUSION,
MS_PRFS) reads them in place. The k union classes come back once at the
labels' width when `outs[0]` names a host buffer of at least 2n items (the
class-list PACK of confusion_matrix / precision_recall_fscore), else into a
scratch the entry owns. Same codes as the host union encoder (integers fixed
by the input alone), so the same bits. MS_GATHER is lane vdf-xm-labels'
`metric_gather_resident`: a door's O(k) class-order table (host) applied to a
codes slot on the device into another slot; it answers the first row mapped
to -1, or -1.
"""
from std.memory import unsafe_memcpy
from std.math import fma
from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.fold_x_word import fold_x_slot
from metrics.metric_labels_device import metric_encode_resident, metric_gather_resident
from metrics.slot_inputs import MetricInputs, MetricSlotF32, MetricSlotI32
from metrics.label_pair_admission import metrics_check_range
from metrics.impl.regression_errors import regression_error
from metrics.impl.log_loss import log_loss
from metrics.impl.binary_ranking import binary_ranking
from metrics.impl.classification import confusion_matrix, precision_recall_fscore, MAX_CONFUSION_CLASSES, MAX_PRF_CLASSES
from metrics.impl.accuracy_score import accuracy_score_py
from metrics.impl.adjusted_rand_index import adjusted_rand_index
from metrics.impl.completeness_score import completeness_score
from metrics.impl.entropy import entropy
from metrics.impl.fowlkes_mallows import fowlkes_mallows_score
from metrics.impl.weighted_scores import weighted_accuracy_score
from metrics.impl.homogeneity_score import homogeneity_score
from metrics.impl.kl_divergence import kl_divergence
from metrics.impl.mutual_info_score import mutual_info_score
from metrics.r2_slot_device import r2_slot_value
from metrics.impl.rand_index import rand_index
from metrics.impl.silhouette_score_batched_float import silhouette_score
from metrics.impl.v_measure import v_measure
from metrics.impl.stats.detail.v_measure_compose import v_measure_from
from metrics.impl.stats.detail.trustworthiness_score import trustworthiness_rank_sum_dx

from metrics.slot_ops import (
    MS_ACCURACY, MS_ACCURACY_W, MS_RAND, MS_ARI, MS_MI, MS_FM, MS_HOMOG, MS_COMPL, MS_V_MEASURE, MS_HCV,
    MS_ENTROPY, MS_R2, MS_R2_W, MS_MSE, MS_MAE, MS_RMSE, MS_KL, MS_ROC_AUC, MS_PR_CURVE, MS_LOG_LOSS,
    MS_CONFUSION, MS_PRFS, MS_SILHOUETTE, MS_TRUST, MS_ENCODE, MS_ENCODE_PAIR, MS_GATHER,
)

comptime _OutF32 = MutPointer[Float32, MutAnyOrigin]
comptime _OutI64 = MutPointer[Int64, MutAnyOrigin]


def metric_slot_schema(op: Int) raises -> Tuple[Int, Int, Int, Int]:
    """(inputs, ints, floats, outs) an operation takes, exactly."""
    if op == MS_ACCURACY or op == MS_RAND or op == MS_ARI or op == MS_R2 or op == MS_KL:
        return (2, 1, 0, 0)
    if op == MS_MSE or op == MS_MAE or op == MS_RMSE or op == MS_ROC_AUC:
        return (2, 1, 0, 0)
    if op == MS_ACCURACY_W or op == MS_R2_W:
        return (3, 1, 0, 0)
    if op == MS_MI or op == MS_FM or op == MS_HOMOG or op == MS_COMPL:
        return (2, 3, 0, 0)
    if op == MS_V_MEASURE or op == MS_HCV:
        return (2, 3, 1, 0)
    if op == MS_ENTROPY:
        return (1, 3, 0, 0)
    if op == MS_PR_CURVE:
        return (2, 1, 0, 3)
    if op == MS_LOG_LOSS:
        return (2, 3, 0, 0)
    if op == MS_CONFUSION:
        return (2, 3, 0, 1)
    if op == MS_PRFS:
        return (2, 6, 0, 1)
    if op == MS_SILHOUETTE:
        return (2, 7, 0, 1)
    if op == MS_TRUST:
        return (2, 7, 0, 0)
    if op == MS_ENCODE:
        return (1, 4, 0, 1)
    if op == MS_ENCODE_PAIR:
        return (2, 5, 0, 1)
    if op == MS_GATHER:
        return (1, 3, 0, 1)
    raise Error("ValueError: metric_slots: unknown operation " + String(op))


def _refuse(flags: List[Int32], word: Int, message: String) raises:
    if flags[word] != 0:
        raise Error(message)


def _labels_in(mut inputs: MetricInputs, a: Int, s: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    if n <= 0:
        raise Error("ValueError: metrics: n must be positive, got " + String(n))
    return inputs.i32(s, a, n)


def _floats_in(mut inputs: MetricInputs, a: Int, s: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    if n <= 0:
        raise Error("ValueError: metrics: n must be positive, got " + String(n))
    return inputs.f32(s, a, n)


def _codes_in(mut inputs: MetricInputs, tables: List[Int], counts: List[Int], i: Int, a: Int, s: Int,
              n: Int) raises -> DeviceBuffer[DType.int32]:
    """Label input `i` (`_labels_in`), MAPPED through its class table when the caller names one (`tables[i]`: the
    host address of `counts[i]` int32 per-class values, 0: none; 2026-12-17, the C function entries' kept label
    codes): the slot or host words are a side's codes over its own classes and the kernel reads `table[code]` per
    row, gathered on the device into a buffer of this call (`metric_gather_resident`: the table uploaded once, one
    wait). The same codes the host map hands: the same words, the same bits. No table: the input as before."""
    var src = _labels_in(inputs, a, s, n)
    if len(tables) == 0 or tables[i] == 0:
        return src
    var ctx = inputs.ctx.copy()
    var dst = ctx.enqueue_create_buffer[DType.int32](n)
    _ = metric_gather_resident(ctx, tables[i], counts[i], Int(src.unsafe_ptr()), n, Int(dst.unsafe_ptr()))
    _ = src^  # read by the gather above (it waits for its answer word)
    return dst^


def metric_slot_run(op: Int, addrs: List[Int], slots: List[Int], ints: List[Int], floats: List[Float64],
                    outs: List[Int], mut values: List[Float64]) raises -> Int:
    """`metric_slot_run` with no class table (every label input read as given)."""
    return metric_slot_run(op, addrs, slots, List[Int](), List[Int](), ints, floats, outs, values)


def metric_slot_run(op: Int, addrs: List[Int], slots: List[Int], tables: List[Int], counts: List[Int],
                    ints: List[Int], floats: List[Float64], outs: List[Int], mut values: List[Float64]) raises -> Int:
    """THE body of one device-input entry call (module table). Writes the
    scalar answers into `values` and returns the count the host entry
    returns (1 / 3 for scalars). Called with the GIL released. `tables` /
    `counts` (empty, or one word each per input): a label input's class
    table (`_codes_in`). The C function entries reach it through the cluster
    table's CLUSTER_OP_SLOTS (metrics/cluster_entry_device.mojo) inside a
    caller-held resident scope.

    THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): MetricInputs launches on the
    x_prep store's context (x_prep/store_slot.mojo `x_prep_ctx`, fixed at device 0), while the calling entry holds
    the caller's plan-root record only: the run holds the caller's record and device 0's (a nested pair)."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var count = _metric_slot_run_body(op, addrs, slots, tables, counts, ints, floats, outs, values)
    hold.give()
    return count


def _metric_slot_run_body(op: Int, addrs: List[Int], slots: List[Int], tables: List[Int], counts: List[Int],
                          ints: List[Int], floats: List[Float64], outs: List[Int],
                          mut values: List[Float64]) raises -> Int:
    var want = metric_slot_schema(op)
    if len(tables) != 0 and (len(tables) != want[0] or len(counts) != want[0]):
        raise Error("ValueError: metric_slots: operation " + String(op) + " takes no class table or one per input")
    if (len(addrs) != want[0] or len(slots) != want[0] or len(ints) != want[1] or len(floats) != want[2]
            or len(outs) != want[3]):
        raise Error("ValueError: metric_slots: operation " + String(op) + " takes " + String(want[0]) + " inputs, "
                    + String(want[1]) + " integers, " + String(want[2]) + " floats and " + String(want[3]) + " outputs")
    var inputs = MetricInputs()
    var ctx = inputs.ctx.copy()
    var n = ints[0]
    values.clear()
    var count = 1
    if op == MS_ACCURACY or op == MS_RAND or op == MS_ARI:
        var dt = _codes_in(inputs, tables, counts, 0, addrs[0], slots[0], n)
        var dp = _codes_in(inputs, tables, counts, 1, addrs[1], slots[1], n)
        if op == MS_ACCURACY:
            values.append(Float64(accuracy_score_py(ctx, dt, dp, n)))
        elif op == MS_RAND:
            values.append(rand_index(ctx, dt, dp, n))
        else:
            values.append(adjusted_rand_index(ctx, dt, dp, n))
        _ = dt^
        _ = dp^
    elif op == MS_ACCURACY_W:
        var dt = _codes_in(inputs, tables, counts, 0, addrs[0], slots[0], n)
        var dp = _codes_in(inputs, tables, counts, 1, addrs[1], slots[1], n)
        var dw = _floats_in(inputs, addrs[2], slots[2], n)
        values.append(Float64(weighted_accuracy_score(ctx, dt, dp, dw, n)))
        _ = dt^
        _ = dp^
        _ = dw^
    elif op >= MS_MI and op <= MS_HCV:
        var lower = Int32(ints[1])
        var upper = Int32(ints[2])
        metrics_check_range(lower, upper)
        var dt = _codes_in(inputs, tables, counts, 0, addrs[0], slots[0], n)
        var dp = _codes_in(inputs, tables, counts, 1, addrs[1], slots[1], n)
        if op == MS_MI:
            values.append(mutual_info_score(ctx, dt, dp, n, lower, upper))
        elif op == MS_FM:
            values.append(fowlkes_mallows_score(ctx, dt, dp, n, lower, upper))
        elif op == MS_HOMOG:
            values.append(homogeneity_score(ctx, dt, dp, n, lower, upper))
        elif op == MS_COMPL:
            values.append(completeness_score(ctx, dt, dp, n, lower, upper))
        elif op == MS_V_MEASURE:
            values.append(v_measure(ctx, dt, dp, n, lower, upper, floats[0]))
        else:
            # homogeneity_completeness_v_measure_host's one session: two folds, V composed
            var h = homogeneity_score(ctx, dt, dp, n, lower, upper)
            var c = completeness_score(ctx, dt, dp, n, lower, upper)
            values.append(h)
            values.append(c)
            values.append(v_measure_from(h, c, floats[0]))
            count = 3
        _ = dt^
        _ = dp^
    elif op == MS_ENTROPY:
        var lower = Int32(ints[1])
        var upper = Int32(ints[2])
        metrics_check_range(lower, upper)
        var dl = _codes_in(inputs, tables, counts, 0, addrs[0], slots[0], n)
        values.append(entropy(ctx, dl, n, lower, upper))
        _ = dl^
    elif op == MS_R2 or op == MS_R2_W:
        # one body with the score binding's `metric_slots` (metrics/r2_slot_device.mojo)
        values.append(r2_slot_value(inputs, op, addrs, slots, n))
    elif op == MS_KL or op == MS_MSE or op == MS_MAE or op == MS_RMSE:
        var da = _floats_in(inputs, addrs[0], slots[0], n)
        var db = _floats_in(inputs, addrs[1], slots[1], n)
        if op == MS_KL:
            values.append(Float64(kl_divergence(ctx, da, db, n)))
        else:
            # regression_error_host's refusal, on the device
            inputs.scan_f32(da, n, False, 0)
            inputs.scan_f32(db, n, False, 0)
            _refuse(inputs.flags(), 0, "ValueError: regression_error: inputs must be finite Float32")
            if op == MS_MSE:
                values.append(Float64(regression_error[False, False](ctx, da, db, n)))
            elif op == MS_MAE:
                values.append(Float64(regression_error[True, False](ctx, da, db, n)))
            else:
                values.append(Float64(regression_error[False, True](ctx, da, db, n)))
        _ = da^
        _ = db^
    elif op == MS_ROC_AUC or op == MS_PR_CURVE:
        # binary_ranking_host's refusals, on the device
        if n <= 0 or n > 2147483647:
            raise Error("ValueError: binary ranking: invalid input length")
        var dy = _codes_in(inputs, tables, counts, 0, addrs[0], slots[0], n)
        var ds = _floats_in(inputs, addrs[1], slots[1], n)
        inputs.scan_i32(dy, n, 0, 2, 0)
        inputs.scan_f32(ds, n, False, 3)
        var flags = inputs.flags()
        _refuse(flags, 0, "ValueError: binary ranking: labels must encode 0 or 1")
        _refuse(flags, 3, "ValueError: binary ranking: scores must be finite")
        if op == MS_ROC_AUC:
            if flags[1] == 0 or flags[2] == 0:
                raise Error("ValueError: roc_auc_score: both classes required")
            var result = binary_ranking[False](ctx, dy, ds, n)
            values.append(Float64(result[0][0]))
        elif outs[0] < 0:
            # lane w928: the three rows are hand-off words (module table): they stay there
            var result = binary_ranking[True](ctx, dy, ds, n, outs)
            count = result[1]
        else:
            var result = binary_ranking[True](ctx, dy, ds, n)
            var m = result[1]
            var curve = result[0].unsafe_ptr()
            unsafe_memcpy(dest=_OutF32(unsafe_from_address=outs[0]), src=curve, count=m + 1)
            unsafe_memcpy(dest=_OutF32(unsafe_from_address=outs[1]), src=curve.unsafe_offset(n + 1), count=m + 1)
            unsafe_memcpy(dest=_OutF32(unsafe_from_address=outs[2]), src=curve.unsafe_offset(2 * (n + 1)), count=m)
            _ = len(result[0])
            count = m
        _ = dy^
        _ = ds^
    elif op == MS_LOG_LOSS:
        var k = ints[1]
        var normalize = ints[2]
        if n <= 0 or n > 2147483647 or k < 2 or k > 2147483647 // n:
            raise Error("ValueError: log_loss: invalid input dimensions")
        if normalize < 0 or normalize > 1:
            raise Error("ValueError: log_loss: invalid input length or normalization")
        var dy = _codes_in(inputs, tables, counts, 0, addrs[0], slots[0], n)
        var dp = _floats_in(inputs, addrs[1], slots[1], n * k)
        inputs.scan_i32(dy, n, 0, k, 0)
        inputs.scan_f32(dp, n * k, True, 3)
        var flags = inputs.flags()
        _refuse(flags, 0, "ValueError: log_loss: encoded label out of range")
        _refuse(flags, 3, "ValueError: log_loss: probabilities must be finite and within [0,1]")
        values.append(Float64(log_loss(ctx, dy, dp, n, k, normalize)))
        _ = dy^
        _ = dp^
    elif op == MS_CONFUSION or op == MS_PRFS:
        # _check_classification, on the device
        var k = ints[1]
        var cap = MAX_CONFUSION_CLASSES if op == MS_CONFUSION else MAX_PRF_CLASSES
        if n <= 0 or n > 2147483647 or k <= 0 or k > cap:
            raise Error("ValueError: classification metrics: count or class allocation bound exceeded")
        if outs[0] == 0:
            raise Error("ValueError: confusion_matrix: null output")
        var minimum = -1 if op == MS_CONFUSION else 0
        var dy = _codes_in(inputs, tables, counts, 0, addrs[0], slots[0], n)
        var dp = _codes_in(inputs, tables, counts, 1, addrs[1], slots[1], n)
        inputs.scan_i32(dy, n, minimum, k, 0)
        inputs.scan_i32(dp, n, minimum, k, 0)
        _refuse(inputs.flags(), 0, "classification metrics: encoded label out of range")
        if op == MS_CONFUSION:
            var normalization = ints[2]
            if normalization == 0:
                var result = confusion_matrix[DType.int64](ctx, dy, dp, n, k, normalization)
                ctx.enqueue_copy(dst_ptr=_OutI64(unsafe_from_address=outs[0]),
                                 src_buf=result.create_sub_buffer[DType.int64](0, k * k))
                ctx.synchronize()
                _ = result^
            else:
                var result = confusion_matrix[DType.float32](ctx, dy, dp, n, k, normalization)
                ctx.enqueue_copy(dst_ptr=_OutF32(unsafe_from_address=outs[0]),
                                 src_buf=result.create_sub_buffer[DType.float32](0, k * k))
                ctx.synchronize()
                _ = result^
            count = k * k
        else:
            var average = ints[2]
            var selected = ints[5]
            var result = precision_recall_fscore(ctx, dy, dp, n, k, average, ints[3], ints[4], selected)
            var width = selected if average == 0 else 1
            count = 3 * width + 3
            ctx.enqueue_copy(dst_ptr=_OutF32(unsafe_from_address=outs[0]),
                             src_buf=result.create_sub_buffer[DType.float32](0, count))
            ctx.synchronize()
            _ = result^
        _ = dy^
        _ = dp^
    elif op == MS_SILHOUETTE:
        var rows = ints[0]
        var cols = ints[1]
        if rows <= 0:
            raise Error("ValueError: silhouette: n_rows must be positive, got " + String(rows))
        if cols <= 0:
            raise Error("ValueError: silhouette: n_cols must be positive, got " + String(cols))
        var dx = _floats_in(inputs, addrs[0], slots[0], rows * cols)
        if ints[4] != 0:
            # the door's X refusal (mcls_cluster_door.mojo `_silhouette`) for an X it never saw on the host
            inputs.scan_f32(dx, rows * cols, False, 0)
            var caller = "silhouette_score" if ints[4] == 1 else "silhouette_samples"
            _refuse(inputs.flags(), 0, "mojolearn " + caller + ": X contains NaN or infinity; remove or impute "
                    + "those values first (a NaN distance would otherwise count as zero instead of failing)")
        var dl = _codes_in(inputs, tables, counts, 1, addrs[1], slots[1], rows)
        # (lane w911: a hand-off word in `outs` names the slot the coefficients stay in: the kernel writes it in place)
        var stays = outs[0] < 0
        var ds = inputs.f32(fold_x_slot(outs[0]), 0, rows) if stays else ctx.enqueue_create_buffer[DType.float32](rows)
        ctx.synchronize()
        var mean = silhouette_score(ctx, dx, rows, cols, dl, ints[2], ds, ints[3], ints[5], ints[6])
        if not stays:
            ctx.enqueue_copy(dst_ptr=_OutF32(unsafe_from_address=outs[0]), src_buf=ds)
        ctx.synchronize()
        values.append(Float64(mean))
        _ = dx^
        _ = dl^
        _ = ds^
    elif op == MS_TRUST:
        var m = ints[1]
        var d = ints[2]
        var n_neighbors = ints[3]
        if n <= 0 or m <= 0 or d <= 0:
            raise Error("ValueError: trustworthiness: n, n_features and n_components must all be positive, got "
                        + String(n) + ", " + String(m) + ", " + String(d))
        if ints[4] < 1:
            raise Error("ValueError: trustworthiness: batchSize must be >= 1")
        var given = ints[6] != 0  # lane w1050: X is the distances of the rows by another metric
        if given and m != n:
            raise Error("ValueError: trustworthiness: the distances are not n x n")
        var dx = _floats_in(inputs, addrs[0], slots[0], n * m)
        if ints[5] != 0:
            # the door's X refusal (mcls_cluster_door.mojo `_trustworthiness`) for an X it never saw on the host
            inputs.scan_f32(dx, n * m, False, 0)
            _refuse(inputs.flags(), 0, "mojolearn trustworthiness: X contains NaN or infinity; remove or replace "
                    + "the non-finite values first")
        var trace = IdentityTrace()
        var emb = List[Float32]()
        var r: Tuple[Int64, List[UInt32]]
        if slots[1] >= 0:
            # a resident X_embedded (lane vdf-xm-wire): the embedded k-NN reads the slot in place
            # (`emb_dev_addr`), refused here when not finite, as the door refuses a host one
            var de = _floats_in(inputs, 0, slots[1], n * d)
            inputs.scan_f32(de, n * d, False, 1)
            _refuse(inputs.flags(), 1, "mojolearn trustworthiness: X_embedded contains NaN or infinity; remove or "
                    + "replace the non-finite values first")
            r = trustworthiness_rank_sum_dx(ctx, trace, dx, emb, n, m, d, n_neighbors, False, 0, False,
                                            Int(de.unsafe_ptr()), given)
            _ = de^
        else:
            # a host X_embedded: the search uploads the caller's words (one list of the n x d values)
            emb = List[Float32](unsafe_uninit_length=n * d)
            unsafe_memcpy(dest=emb.unsafe_ptr(),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addrs[1]), count=n * d)
            r = trustworthiness_rank_sum_dx(ctx, trace, dx, emb, n, m, d, n_neighbors, False, 0, False, 0, given)
        # trustworthiness_score_traced's closed form (:204), in double, one rounding
        var nn = Float64(n)
        var kk = Float64(n_neighbors)
        values.append(fma(-(2.0 / ((nn * kk) * (fma(-3.0, kk, 2.0 * nn) - 1.0))), Float64(r[0]), 1.0))
        _ = dx^
        _ = emb^
    elif op == MS_ENCODE_PAIR:
        # the device union step (module note): concatenate, encode once, split the codes
        var kind = ints[1]
        var item = ints[2]
        if item != 4 and item != 8:
            raise Error("ValueError: metric_slots: the label pair encode reads 4- or 8-byte labels, got " + String(item))
        if n <= 0 or n > 1073741823:
            raise Error("ValueError: metric_slots: the label pair encode needs 1 .. 2^30 - 1 rows, got " + String(n))
        if ints[3] < 0 or ints[4] < 0:
            raise Error("ValueError: metric_slots: the label pair encode writes two code slots")
        var w = n * item // 4
        var dt = inputs.i32(slots[0], addrs[0], w)
        var dp = inputs.i32(slots[1], addrs[1], w)
        var both = ctx.enqueue_create_buffer[DType.int32](2 * w)
        var both_t = both.create_sub_buffer[DType.int32](0, w)
        var both_p = both.create_sub_buffer[DType.int32](w, w)
        ctx.enqueue_copy(dst_buf=both_t, src_buf=dt)
        ctx.enqueue_copy(dst_buf=both_p, src_buf=dp)
        var codes = ctx.enqueue_create_buffer[DType.int32](2 * n)
        # the k union classes: the caller's host buffer (>= 2n items), else a scratch never touched past k
        var scratch = List[UInt8]()
        var classes_addr = outs[0]
        if classes_addr == 0:
            scratch = List[UInt8](unsafe_uninit_length=2 * n * item)
            classes_addr = Int(scratch.unsafe_ptr())
        count = metric_encode_resident(ctx, Int(both.unsafe_ptr()), 2 * n, kind, item, Int(codes.unsafe_ptr()),
                                       classes_addr)
        var ct = inputs.i32(ints[3], 0, n)
        var cp = inputs.i32(ints[4], 0, n)
        var codes_t = codes.create_sub_buffer[DType.int32](0, n)
        var codes_p = codes.create_sub_buffer[DType.int32](n, n)
        ctx.enqueue_copy(dst_buf=ct, src_buf=codes_t)
        ctx.enqueue_copy(dst_buf=cp, src_buf=codes_p)
        ctx.synchronize()
        _ = both_t^
        _ = both_p^
        _ = codes_t^
        _ = codes_p^
        _ = scratch^
        _ = dt^
        _ = dp^
        _ = both^
        _ = codes^
        _ = ct^
        _ = cp^
    elif op == MS_GATHER:
        # a door's class-order table over a codes slot, into another slot, on the device
        if slots[0] < 0 or ints[2] < 0:
            raise Error("ValueError: metric_slots: the class-order gather reads and writes store slots only")
        if n <= 0:
            raise Error("ValueError: metrics: n must be positive, got " + String(n))
        var src = inputs.i32(slots[0], 0, n)
        var dst = inputs.i32(ints[2], 0, n)
        count = metric_gather_resident(ctx, outs[0], ints[1], Int(src.unsafe_ptr()), n, Int(dst.unsafe_ptr()))
        _ = src^
        _ = dst^
    else:
        # MS_ENCODE: the resident labels' codes into the caller's slot; k classes to the host
        if slots[0] < 0 or ints[3] < 0:
            raise Error("ValueError: metric_slots: the label encode reads and writes store slots only")
        var src = inputs.i32(slots[0], 0, (n * ints[2] + 3) // 4)
        var codes = inputs.i32(ints[3], 0, n)
        count = metric_encode_resident(ctx, Int(src.unsafe_ptr()), n, ints[1], ints[2], Int(codes.unsafe_ptr()),
                                       outs[0])
        _ = src^
        _ = codes^
    _ = inputs^  # the slot references and uploads outlive every launch above
    return count
