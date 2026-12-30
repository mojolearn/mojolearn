# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operations and request layouts of the default regression metrics and of the unweighted accuracy
(lane calltable-xseq, 2026-11-11).

The GPU column (metrics/r2_entry_device.mojo) and the CPU column
(metrics/host/r2_entry_host.mojo) each have one entry; the metric functions,
the search scorers and the regressors' scores call the one their route names
with plain spans.

Request layouts (a: addresses, the answer's last; p: Int words; no float words):
  MR_R2           a [y_true f32 (n), y_pred f32 (n), out f64 (1)]            p [n]
  MR_R2_WEIGHTED  a [y_true f32 (n), y_pred f32 (n), w f32 (n), out f64 (1)] p [n]
  MR_MSE / MR_MAE / MR_RMSE (the public metrics' default options: unweighted,
  one output): MR_R2's layout.
  MR_ACCURACY     a [y_true i32 (n), y_pred i32 (n), out f64 (1)]            p [n]
  the public accuracy_score's unweighted fraction (with weights it is the COUNT
  program's: metrics/metrics_fn_cls.mojo `_weighted_share`).
Only the out address must be non-null here: each body refuses a null input
itself, in its own words (an empty list's address may be 0). The regression
metrics answer the quotient of two binary64 sums (core/regression_sums.mojo),
the accuracy that of two integers; the result word is 0.
"""
from core.entry_table import EntryRef, entry_ref_call

comptime MR_R2 = 0
comptime MR_R2_WEIGHTED = 1
comptime MR_MSE = 2
comptime MR_MAE = 3
comptime MR_RMSE = 4
comptime MR_ACCURACY = 5
comptime MR_OP_COUNT = 6


def metrics_r2_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int) raises -> Int:
    """Refuse a malformed request; returns n."""
    if operation < 0 or operation >= MR_OP_COUNT:
        raise Error("ValueError: metrics r2: unknown operation " + String(operation))
    var want = 4 if operation == MR_R2_WEIGHTED else 3
    if not result or na != want or np != 1 or nf != 0 or not aa or not pp:
        raise Error("ValueError: metrics r2: invalid request spans")
    if not MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[unsafe_offset=want - 1]:
        raise Error("ValueError: metrics r2: null buffer address")
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[unsafe_offset=0]


def metrics_accuracy_run(entry: EntryRef, truth: Int, pred: Int, n: Int) raises -> Float64:
    """THE TYPED RUN of MR_ACCURACY: the fraction of the n int32 labels of each side that are equal."""
    var value: Array[Float64, 1] = [0.0]
    var p: Array[Int, 1] = [n]
    var f: Array[Float64, 0] = []
    var a: Array[Int, 3] = [truth, pred, Int(value.unsafe_ptr())]
    _ = entry_ref_call(entry, MR_ACCURACY, a, p, f)
    var answer = value[0]
    _ = value
    return answer
