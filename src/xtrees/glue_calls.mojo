# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed native calls of the x_trees glue operations through the glue entry
(lane calltable-trees, 2026-11-11). No Python: a caller passes buffer
addresses and plain scalars and keeps the buffers alive until the call
returns. Each wrapper lays its arguments out in the positions the run
documents (`xtrees/glue_runs.mojo`, ABI in `xtrees/glue_abi.mojo`): an
integer parameter goes to the int view, a float parameter to the float view.

The caller holds the `EntryRef` its route names (`route.second` / `route.third`,
or model_selection/msel_route_entries.mojo `meta_route_glue`) and passes it to
every wrapper; `xt_glue` is one indirect call through it. The refusal text of a run is the text its
former Python entry raised.
"""
from std.memory import bitcast
from core.entry_table import EntryRef, entry_ref_call
from xtrees.glue_abi import (
    XT_ACCUMULATE_COLS_MANY, XT_OVR_ASSEMBLE, XT_CALIBRATED_PROBA,
    XT_STACK_W64, XT_ACCUMULATE, XT_ACCUMULATE_COLS, XT_ACCUMULATE_ONEHOT, XT_ACCUMULATE_ROWS, XT_APPLY,
    XT_ARGMAX_ROWS, XT_BAG_ROWS, XT_BINARY_PROBA, XT_CLASS_COUNTS, XT_CLASS_PRIORS, XT_COMPLEMENT_PAIRS,
    XT_COUNT_EQUAL, XT_COUNT_ROWS, XT_DART_THRESHOLDS, XT_DART_RESCALE, XT_DEVICE_FOLDS, XT_EXACT_SUM,
    XT_FILL_CLASS_MAJOR_F64, XT_GATHER_F32, XT_GATHER_I32, XT_INDICATOR_CODES, XT_IOTA_I32, XT_ISOTONIC_FIT,
    XT_ISOTONIC_PREDICT_STRIDED, XT_LEAF_NUMBERING, XT_LOG64, XT_MARGIN2, XT_NORMALIZE_ROWS, XT_ONEHOT_LEAVES,
    XT_OOB_R2, XT_PLATT_APPLY_STRIDED, XT_PLATT_FIT, XT_POSITIVE_CODES, XT_PUT_F32, XT_R2_STEP, XT_REMAP_COLS,
    XT_ROWS_ANY_UNSET, XT_SAMME_STEP, XT_SAMPLE_INDICES, XT_SCALE, XT_SCALE_TO_F32, XT_SCATTER, XT_SOFTMAX_ROWS,
    XT_TRANSPOSE_F32, XT_TRANSPOSE_F64, XT_UNIFORM, XT_UNSEEN_ROWS, XT_WEIGHTED_MEDIAN, XT_WEIGHTED_SAMPLE,
    XT_KSHAP_SCHEDULE, XT_KSHAP_SYNTH, XT_KSHAP_SOLVE, XT_KSHAP_MEANS, XT_KSHAP_SOLVE_EY, XT_PSHAP_SYNTH,
    XT_PSHAP_VALUES, XT_PSHAP_DSYNTH, XT_PSHAP_DVALUES, XT_PSHAP_VALUES_LINEAR, XT_AGN_MODEL_LOAD,
    XT_AGN_MODEL_RELEASE, XT_KSHAP_SOLVE_MODEL, XT_PSHAP_VALUES_MODEL, XT_AGN_POOL_RELEASE, XT_BLOCK_MEAN, XT_LOGIT,
    XT_KSHAP_SOLVE_LINEAR, XT_IMPORT_SHAP_PREPARE, XT_IMPORT_SHAP_CONTRIBS, XT_IMPORT_SHAP_RELEASE,
    XT_SPREAD_LEAVES, XT_TREE_SHAP_PREPARE, XT_TREE_SHAP_VALUES, XT_TREE_SHAP_INTERACTIONS, XT_IMPORT_LOAD,
    XT_ADA_VOTE, XT_IMPORT_FLAT, XT_IMPORT_SHAP_BACKGROUND, XT_IMPORT_SHAP_EXPLAIN,
    XT_IMPORT_TEXTS, XT_IMPORT_PREDICT, XT_FAST_SWITCHES, XT_FOREST_AUXILIARY, XT_FOREST_DECISION_PATH,
    XT_FOREST_LOG_PROBA, XT_FOREST_ET_OOB, XT_ONEHOT_LEAVES_CSR, XT_OVO_VOTE, XT_ECOC_NEAREST, XT_THRESHOLD_CODES,
    XT_FOREST_POISSON_SUMS,
)


def xt_forest_auxiliary(glue: EntryRef, offsets: Int, colid: Int, quesval: Int, left: Int, leaves: Int, x: Int,
                        leaf: Int, prefix: Int, prediction: Int, n: Int, d: Int, trees: Int, outputs: Int,
                        rf_input: Bool, missing: Bool = False) raises -> Int:
    """XT_FOREST_AUXILIARY (lane SCR, wave 6): leaf ids / staged prefixes / final raw scores of a flat forest (its
    five model addresses), over inline envelopes: one indirect call, no heap. An output address 0 is not
    requested. Answers the rows written. `missing` (lane w1101b; bit 1 of the flag word): the model is a MISSING
    model (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD) and X may hold a NaN."""
    var addrs: Array[Int, 9] = [offsets, colid, quesval, left, leaves, x, leaf, prefix, prediction]
    var flag = (1 if rf_input else 0) + (2 if missing else 0)
    var ints: Array[Int, 5] = [n, d, trees, outputs, flag]
    var floats: Array[Float64, 5] = [Float64(n), Float64(d), Float64(trees), Float64(outputs), Float64(flag)]
    return xt_glue(glue, XT_FOREST_AUXILIARY, addrs, ints, floats)


def xt_forest_decision_path(glue: EntryRef, offsets: Int, colid: Int, quesval: Int, left: Int, leaves: Int, x: Int,
                            parent: Int, starts: Int, columns: Int, n: Int, d: Int, trees: Int, outputs: Int,
                            rf_input: Bool, phase: Int, missing: Bool = False) raises -> Int:
    """XT_FOREST_DECISION_PATH (lane w520-s4a): one phase of decision_path (0 the int64 row starts into `starts`, 1
    the int64 node columns into `columns`, the starts read back), over inline envelopes. Answers the rows.
    `missing` (lane w1101b): `xt_forest_auxiliary`'s."""
    var addrs: Array[Int, 9] = [offsets, colid, quesval, left, leaves, x, parent, starts, columns]
    var flag = (1 if rf_input else 0) + (2 if missing else 0)
    var ints: Array[Int, 6] = [n, d, trees, outputs, flag, phase]
    var floats: Array[Float64, 6] = [Float64(n), Float64(d), Float64(trees), Float64(outputs), Float64(flag),
                                     Float64(phase)]
    return xt_glue(glue, XT_FOREST_DECISION_PATH, addrs, ints, floats)


def xt_forest_log_proba(glue: EntryRef, buf: Int, n: Int) raises -> Int:
    """XT_FOREST_LOG_PROBA (lane w520-s4a): the log of n float64 probabilities in place on the glue's device."""
    var addrs: Array[Int, 1] = [buf]
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    return xt_glue(glue, XT_FOREST_LOG_PROBA, addrs, ints, floats)


def xt_forest_et_oob(glue: EntryRef, forest: List[Int], x: Int, y: Int, dst: Int, score: Int, trees: Int,
                     outputs: Int, rows: Int, cols: Int, classifier: Bool, seed: Int, tree_start: Int,
                     max_samples: Int, row_major: Bool, rf: Bool, max_fraction: Float64, weights: Int,
                     n_outputs: Int, stride: Int, missing: Bool = False) raises -> Int:
    """XT_FOREST_ET_OOB (lane w520-s4a; the RF layout's draws and several outputs since lane w707a): a flat forest's
    out-of-bag outputs and score after its fit; answers the valid rows. `rf`: a RandomForest's in-bag draws, its
    `max_samples` fraction in `max_fraction` and its weighted bootstrap's row weights at `weights` (0: none); else
    ExtraTrees' with the count `max_samples` (0: every row). `missing` (lane w1101b; bit 1 of the row-order word):
    `forest` is a MISSING model (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD) and X may hold a NaN."""
    var addrs: Array[Int, 10] = [forest[0], forest[1], forest[2], forest[3], forest[4], x, y, dst, score, weights]
    var flag = 1 if classifier else 0
    var order = (1 if row_major else 0) + (2 if missing else 0)
    var layout = 1 if rf else 0
    var ints: Array[Int, 12] = [trees, outputs, rows, cols, flag, seed, tree_start, max_samples, order, layout,
                                n_outputs, stride]
    var floats: Array[Float64, 12] = [Float64(trees), Float64(outputs), Float64(rows), Float64(cols), Float64(flag),
                                      Float64(seed), Float64(tree_start), max_fraction if rf else Float64(max_samples),
                                      Float64(order), Float64(layout), Float64(n_outputs), Float64(stride)]
    return xt_glue(glue, XT_FOREST_ET_OOB, addrs, ints, floats)


def xt_forest_poisson_sums(glue: EntryRef, forest: List[Int], x: Int, y: Int, weights: Int, steer: Int, dst: Int,
                           trees: Int, targets: Int, rows: Int, cols: Int, seed: Int, tree_start: Int,
                           max_samples: Int, max_fraction: Float64, row_major: Bool, rf: Bool,
                           bootstrap: Bool, missing: Bool = False) raises -> Int:
    """XT_FOREST_POISSON_SUMS (lane w707a): each leaf's sums of w y and w y ln y into `dst`; answers the nodes.
    `missing` (lane w1101b): `xt_forest_et_oob`'s."""
    var addrs: Array[Int, 9] = [forest[0], forest[1], forest[2], forest[3], x, y, weights, steer, dst]
    var order = (1 if row_major else 0) + (2 if missing else 0)
    var layout = 1 if rf else 0
    var drawn = 1 if bootstrap else 0
    var ints: Array[Int, 10] = [trees, targets, rows, cols, seed, tree_start, max_samples, order, layout, drawn]
    var floats: Array[Float64, 10] = [Float64(trees), Float64(targets), Float64(rows), Float64(cols), Float64(seed),
                                      Float64(tree_start), max_fraction if rf else Float64(max_samples),
                                      Float64(order), Float64(layout), Float64(drawn)]
    return xt_glue(glue, XT_FOREST_POISSON_SUMS, addrs, ints, floats)


def xt_fast_switches(glue: EntryRef) raises -> Int:
    """The glue image's compile-time fast switch word (XT_FAST_SWITCHES; the word the by-name export
    `x_trees_fast_switches` returns): one indirect call over empty inline envelopes, no heap (audit lane ATB)."""
    var addrs: Array[Int, 0] = []
    var ints: Array[Int, 0] = []
    var floats: Array[Float64, 0] = []
    return xt_glue(glue, XT_FAST_SWITCHES, addrs, ints, floats)


def xt_glue(glue: EntryRef, op: Int, addrs: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """One glue operation through the resolved entry, over caller Lists (the
    variable-length layouts)."""
    return entry_ref_call(glue, op, addrs, ints, floats)


def xt_glue[NA: Int, NP: Int, NF: Int](glue: EntryRef, op: Int, addrs: Array[Int, NA], ints: Array[Int, NP],
                                       floats: Array[Float64, NF]) raises -> Int:
    """One glue operation through the resolved entry over inline request
    envelopes: one indirect call, no heap."""
    return entry_ref_call(glue, op, addrs, ints, floats)


def xt_accumulate(glue: EntryRef, acc: Int, x: Int, n: Int, weight: Float64) raises -> Int:
    var addrs: Array[Int, 2] = [acc, x]
    var ints: Array[Int, 2] = [n, 0]
    var floats: Array[Float64, 2] = [Float64(n), weight]
    return xt_glue(glue, XT_ACCUMULATE, addrs, ints, floats)


def xt_accumulate_cols(glue: EntryRef, acc: Int, x: Int, cols: Int, n: Int, k: Int, ks: Int, weight: Float64) raises -> Int:
    var addrs: Array[Int, 3] = [acc, x, cols]
    var ints: Array[Int, 4] = [n, k, ks, 0]
    var floats: Array[Float64, 4] = [Float64(n), Float64(k), Float64(ks), weight]
    return xt_glue(glue, XT_ACCUMULATE_COLS, addrs, ints, floats)


def xt_accumulate_onehot(glue: EntryRef, acc: Int, codes: Int, n: Int, k: Int, on: Float64, off: Float64) raises -> Int:
    var addrs: Array[Int, 2] = [acc, codes]
    var ints: Array[Int, 4] = [n, k, 0, 0]
    var floats: Array[Float64, 4] = [Float64(n), Float64(k), on, off]
    return xt_glue(glue, XT_ACCUMULATE_ONEHOT, addrs, ints, floats)


def xt_accumulate_rows(glue: EntryRef, acc: Int, x: Int, rows: Int, n: Int, k: Int, m: Int) raises -> Int:
    var addrs: Array[Int, 3] = [acc, x, rows]
    var ints: Array[Int, 3] = [n, k, m]
    var floats: Array[Float64, 3] = [Float64(n), Float64(k), Float64(m)]
    return xt_glue(glue, XT_ACCUMULATE_ROWS, addrs, ints, floats)


def xt_apply(glue: EntryRef, offsets: Int, colid: Int, quesval: Int, left: Int, x: Int, res: Int, n: Int, d: Int, t0: Int, t1: Int,
             untested: Bool = False) raises -> Int:
    """`untested`: nobody read x for a value that is not finite, so the call does (one read beside the walk) and refuses
    one, its words holding "valid finite trees and input" as the auxiliary walk's do."""
    var addrs: Array[Int, 6] = [offsets, colid, quesval, left, x, res]
    var ask = 1 if untested else 0
    var ints: Array[Int, 5] = [n, d, t0, t1, ask]
    var floats: Array[Float64, 5] = [Float64(n), Float64(d), Float64(t0), Float64(t1), Float64(ask)]
    return xt_glue(glue, XT_APPLY, addrs, ints, floats)


def xt_argmax_rows(glue: EntryRef, x: Int, res: Int, n: Int, k: Int) raises -> Int:
    var addrs: Array[Int, 2] = [x, res]
    var ints: Array[Int, 2] = [n, k]
    var floats: Array[Float64, 2] = [Float64(n), Float64(k)]
    return xt_glue(glue, XT_ARGMAX_ROWS, addrs, ints, floats)


def xt_bag_rows(glue: EntryRef, res: Int, n: Int, seed: Int, stream: Int, frac: Float64) raises -> Int:
    var addrs: Array[Int, 1] = [res]
    var ints: Array[Int, 4] = [n, seed, stream, 0]
    var floats: Array[Float64, 4] = [Float64(n), Float64(seed), Float64(stream), frac]
    return xt_glue(glue, XT_BAG_ROWS, addrs, ints, floats)


def xt_binary_proba(glue: EntryRef, p: Int, res: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 2] = [p, res]
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    return xt_glue(glue, XT_BINARY_PROBA, addrs, ints, floats)


def xt_class_counts(glue: EntryRef, y: Int, counts: Int, n: Int, k: Int) raises -> Int:
    var addrs: Array[Int, 2] = [y, counts]
    var ints: Array[Int, 2] = [n, k]
    var floats: Array[Float64, 2] = [Float64(n), Float64(k)]
    return xt_glue(glue, XT_CLASS_COUNTS, addrs, ints, floats)


def xt_class_priors(glue: EntryRef, counts: Int, priors: Int, n: Int, k: Int) raises -> Int:
    var addrs: Array[Int, 2] = [counts, priors]
    var ints: Array[Int, 2] = [n, k]
    var floats: Array[Float64, 2] = [Float64(n), Float64(k)]
    return xt_glue(glue, XT_CLASS_PRIORS, addrs, ints, floats)


def xt_complement_pairs(glue: EntryRef, x: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 1] = [x]
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    return xt_glue(glue, XT_COMPLEMENT_PAIRS, addrs, ints, floats)


def xt_count_equal(glue: EntryRef, a: Int, b: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 2] = [a, b]
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    return xt_glue(glue, XT_COUNT_EQUAL, addrs, ints, floats)


def xt_count_rows(glue: EntryRef, counts: Int, rows: Int, n: Int, m: Int) raises -> Int:
    var addrs: Array[Int, 2] = [counts, rows]
    var ints: Array[Int, 2] = [n, m]
    var floats: Array[Float64, 2] = [Float64(n), Float64(m)]
    return xt_glue(glue, XT_COUNT_ROWS, addrs, ints, floats)


def xt_dart_thresholds(glue: EntryRef, weights: Int, coefs: Int, coef32: Int, thr: Int, state: Int, t: Int, k: Int, uniform_drop: Int, max_drop: Int, rate: Float64) raises -> Int:
    var addrs: Array[Int, 5] = [weights, coefs, coef32, thr, state]
    var ints: Array[Int, 5] = [t, k, uniform_drop, max_drop, 0]
    var floats: Array[Float64, 5] = [Float64(t), Float64(k), Float64(uniform_drop), Float64(max_drop), rate]
    return xt_glue(glue, XT_DART_THRESHOLDS, addrs, ints, floats)


def xt_dart_rescale(glue: EntryRef, weights: Int, coefs: Int, flags: Int, state: Int, res3: Int, t: Int, k: Int, uniform_drop: Int, xgb: Int, lr: Float64) raises -> Int:
    var addrs: Array[Int, 5] = [weights, coefs, flags, state, res3]
    var ints: Array[Int, 5] = [t, k, uniform_drop, xgb, 0]
    var floats: Array[Float64, 5] = [Float64(t), Float64(k), Float64(uniform_drop), Float64(xgb), lr]
    return xt_glue(glue, XT_DART_RESCALE, addrs, ints, floats)


def xt_device_folds(glue: EntryRef, codes: Int, rows: Int, counts: Int, n: Int, n_splits: Int, n_classes: Int) raises -> Int:
    var addrs: Array[Int, 3] = [codes, rows, counts]
    var ints: Array[Int, 3] = [n, n_splits, n_classes]
    var floats: Array[Float64, 3] = [Float64(n), Float64(n_splits), Float64(n_classes)]
    return xt_glue(glue, XT_DEVICE_FOLDS, addrs, ints, floats)


def xt_exact_sum(glue: EntryRef, x: Int, res: Int, flags: Int, n: Int, want_div: Int) raises -> Int:
    var addrs: Array[Int, 3] = [x, res, flags]
    var ints: Array[Int, 2] = [n, want_div]
    var floats: Array[Float64, 2] = [Float64(n), Float64(want_div)]
    return xt_glue(glue, XT_EXACT_SUM, addrs, ints, floats)


def xt_fill_class_major_f64(glue: EntryRef, inits: Int, dst: Int, n: Int, k: Int) raises -> Int:
    var addrs: Array[Int, 2] = [inits, dst]
    var ints: Array[Int, 2] = [n, k]
    var floats: Array[Float64, 2] = [Float64(n), Float64(k)]
    return xt_glue(glue, XT_FILL_CLASS_MAJOR_F64, addrs, ints, floats)


def xt_gather_f32(glue: EntryRef, src: Int, rows: Int, cols: Int, dst: Int, n_src_rows: Int, n_src_cols: Int, n_rows: Int, n_cols: Int) raises -> Int:
    var addrs: Array[Int, 4] = [src, rows, cols, dst]
    var ints: Array[Int, 4] = [n_src_rows, n_src_cols, n_rows, n_cols]
    var floats: Array[Float64, 4] = [Float64(n_src_rows), Float64(n_src_cols), Float64(n_rows), Float64(n_cols)]
    return xt_glue(glue, XT_GATHER_F32, addrs, ints, floats)


# THE GATHER OVER VIEWS (lane w1001): `xt_gather_f32` takes four addresses, so every caller took its lists' addresses and
# had to name each list again after the call, or a list's last use before the gather freed it. In the forms below the
# row and column numbers are views and the destination is the list itself: the borrows hold them for the call, and the
# addresses are taken here alone. The source stays an address: X or y as a member call carries it, host words or a hand-off
# slot. CARE: inlined; the glue call is the one the callers made, with nothing before or after it.


@always_inline
def gather_view_f32(glue: EntryRef, src: Int, src_rows: Int, src_cols: Int, rows: Span[Int32, _], n_rows: Int,
                    cols: Span[Int32, _], n_cols: Int, mut dst: List[Float32]) raises:
    """dst[i, j] = src[rows[i], cols[j]] for the first `n_rows` of `rows` and `n_cols` of `cols`, of the row-major
    src_rows x src_cols float32 words at `src`; `dst` holds at least n_rows x n_cols words."""
    _ = xt_gather_f32(glue, src, Int(rows.unsafe_ptr()), Int(cols.unsafe_ptr()), Int(dst.unsafe_ptr()), src_rows, src_cols,
                      n_rows, n_cols)


@always_inline
def gather_view_f32(glue: EntryRef, src: Int, src_rows: Int, src_cols: Int, rows_at: Int, n_rows: Int,
                    cols: Span[Int32, _], n_cols: Int, mut dst: List[Float32]) raises:
    """`gather_view_f32` of the `n_rows` int32 row numbers at `rows_at`, for the ones a member call carries (a row index, a
    fold's rows)."""
    _ = xt_gather_f32(glue, src, rows_at, Int(cols.unsafe_ptr()), Int(dst.unsafe_ptr()), src_rows, src_cols, n_rows,
                      n_cols)


@always_inline
def gather_view_f32(glue: EntryRef, src: Int, src_rows: Int, src_cols: Int, rows_at: Int, n_rows: Int, cols_at: Int,
                    n_cols: Int, mut dst: List[Float32]) raises:
    """`gather_view_f32` of row and of column numbers a caller holds by address (a fold's train rows on both sides of a
    precomputed matrix)."""
    _ = xt_gather_f32(glue, src, rows_at, cols_at, Int(dst.unsafe_ptr()), src_rows, src_cols, n_rows, n_cols)


@always_inline
def gather_view_f32(glue: EntryRef, src: Int, src_rows: Int, src_cols: Int, rows: Span[Int32, _], cols: Span[Int32, _],
                    dst_at: Int) raises:
    """`gather_view_f32` of every row number of `rows` and every column number of `cols` into the float32 words at `dst_at`,
    for a destination the caller was handed by address (an answer's words, a task's part of them)."""
    _ = xt_gather_f32(glue, src, Int(rows.unsafe_ptr()), Int(cols.unsafe_ptr()), dst_at, src_rows, src_cols, len(rows),
                      len(cols))


def xt_gather_i32(glue: EntryRef, src: Int, rows: Int, dst: Int, n_src: Int, n_rows: Int) raises -> Int:
    var addrs: Array[Int, 3] = [src, rows, dst]
    var ints: Array[Int, 2] = [n_src, n_rows]
    var floats: Array[Float64, 2] = [Float64(n_src), Float64(n_rows)]
    return xt_glue(glue, XT_GATHER_I32, addrs, ints, floats)


def xt_indicator_codes(glue: EntryRef, codes: Int, out_i: Int, out_f: Int, n: Int, cls: Int) raises -> Int:
    var addrs: Array[Int, 3] = [codes, out_i, out_f]
    var ints: Array[Int, 2] = [n, cls]
    var floats: Array[Float64, 2] = [Float64(n), Float64(cls)]
    return xt_glue(glue, XT_INDICATOR_CODES, addrs, ints, floats)


def xt_iota_i32(glue: EntryRef, dst: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 1] = [dst]
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    return xt_glue(glue, XT_IOTA_I32, addrs, ints, floats)


def xt_isotonic_fit(glue: EntryRef, x: Int, y: Int, kx: Int, ky: Int, n: Int, weights: Int = 0) raises -> Int:
    """`weights`: n float64 row weights (0: none)."""
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    if weights != 0:
        var weighted: Array[Int, 5] = [x, y, kx, ky, weights]
        return xt_glue(glue, XT_ISOTONIC_FIT, weighted, ints, floats)
    var addrs: Array[Int, 4] = [x, y, kx, ky]
    return xt_glue(glue, XT_ISOTONIC_FIT, addrs, ints, floats)


def xt_isotonic_predict_strided(glue: EntryRef, kx: Int, ky: Int, t: Int, res: Int, m: Int, n: Int, t_len: Int, t_stride: Int, t_off: Int, res_len: Int, res_stride: Int, res_off: Int) raises -> Int:
    var addrs: Array[Int, 4] = [kx, ky, t, res]
    var ints: Array[Int, 8] = [m, n, t_len, t_stride, t_off, res_len, res_stride, res_off]
    var floats: Array[Float64, 8] = [Float64(m), Float64(n), Float64(t_len), Float64(t_stride), Float64(t_off), Float64(res_len), Float64(res_stride), Float64(res_off)]
    return xt_glue(glue, XT_ISOTONIC_PREDICT_STRIDED, addrs, ints, floats)


def xt_leaf_numbering(glue: EntryRef, left: Int, node_col: Int, n_nodes: Int) raises -> Int:
    var addrs: Array[Int, 2] = [left, node_col]
    var ints: Array[Int, 1] = [n_nodes]
    var floats: Array[Float64, 1] = [Float64(n_nodes)]
    return xt_glue(glue, XT_LEAF_NUMBERING, addrs, ints, floats)


def xt_log64(glue: EntryRef, res: Int, x: Float64) raises -> Int:
    var addrs: Array[Int, 1] = [res]
    var ints: Array[Int, 1] = [0]
    var floats: Array[Float64, 1] = [x]
    return xt_glue(glue, XT_LOG64, addrs, ints, floats)


def xt_margin2(glue: EntryRef, acc: Int, dst: Int, n: Int, mode: Int) raises -> Int:
    var addrs: Array[Int, 2] = [acc, dst]
    var ints: Array[Int, 2] = [n, mode]
    var floats: Array[Float64, 2] = [Float64(n), Float64(mode)]
    return xt_glue(glue, XT_MARGIN2, addrs, ints, floats)


def xt_normalize_rows(glue: EntryRef, x: Int, n: Int, k: Int) raises -> Int:
    var addrs: Array[Int, 1] = [x]
    var ints: Array[Int, 2] = [n, k]
    var floats: Array[Float64, 2] = [Float64(n), Float64(k)]
    return xt_glue(glue, XT_NORMALIZE_ROWS, addrs, ints, floats)


def xt_onehot_leaves(glue: EntryRef, nodes: Int, tree_base: Int, node_col: Int, res: Int, n: Int, n_trees: Int, n_cols: Int) raises -> Int:
    var addrs: Array[Int, 4] = [nodes, tree_base, node_col, res]
    var ints: Array[Int, 3] = [n, n_trees, n_cols]
    var floats: Array[Float64, 3] = [Float64(n), Float64(n_trees), Float64(n_cols)]
    return xt_glue(glue, XT_ONEHOT_LEAVES, addrs, ints, floats)


def xt_onehot_leaves_csr(glue: EntryRef, nodes: Int, tree_base: Int, node_col: Int, indices: Int, indptr: Int,
                         data: Int, n: Int, n_trees: Int, n_cols: Int) raises -> Int:
    """XT_ONEHOT_LEAVES_CSR (lane w520-s4a): the one-hot leaf embedding as CSR arrays."""
    var addrs: Array[Int, 6] = [nodes, tree_base, node_col, indices, indptr, data]
    var ints: Array[Int, 3] = [n, n_trees, n_cols]
    var floats: Array[Float64, 3] = [Float64(n), Float64(n_trees), Float64(n_cols)]
    return xt_glue(glue, XT_ONEHOT_LEAVES_CSR, addrs, ints, floats)


def xt_ovo_vote(glue: EntryRef, codes: Int, confs: Int, dst: Int, n: Int, k: Int, wide: Bool = False) raises -> Int:
    """XT_OVO_VOTE (audit w550-a7a): OneVsOneClassifier's `_ovr_decision_function` (codes int32 and confidences
    float32, or float64 when `wide`, pairs x n pair-major; dst float64 n x k)."""
    var addrs: Array[Int, 3] = [codes, confs, dst]
    var ints: Array[Int, 3] = [n, k, 1 if wide else 0]
    var floats: Array[Float64, 3] = [Float64(n), Float64(k), 1.0 if wide else 0.0]
    return xt_glue(glue, XT_OVO_VOTE, addrs, ints, floats)


def xt_ecoc_nearest(glue: EntryRef, scores: Int, book: Int, dst: Int, n: Int, m: Int, k: Int) raises -> Int:
    """XT_ECOC_NEAREST (audit w550-a7a): OutputCodeClassifier's nearest code row (scores float64 n x m, book float64
    k x m, dst int32 n)."""
    var addrs: Array[Int, 3] = [scores, book, dst]
    var ints: Array[Int, 3] = [n, m, k]
    var floats: Array[Float64, 3] = [Float64(n), Float64(m), Float64(k)]
    return xt_glue(glue, XT_ECOC_NEAREST, addrs, ints, floats)


def xt_threshold_codes(glue: EntryRef, scores: Int, width: Int, col: Int, thresholds: Int, count: Int, dst: Int,
                       n: Int, neg: Int, pos: Int, strict: Bool) raises -> Int:
    """XT_THRESHOLD_CODES (audit w550-a7a): a threshold classifier's labels (column `col` of the float64 n x width
    scores against each of the `count` float64 thresholds; dst int32 count x n, threshold-major: `pos` where the score
    is at or above the threshold, above it when `strict`, else `neg`). One call for every threshold."""
    var st = 1 if strict else 0
    var addrs: Array[Int, 3] = [scores, thresholds, dst]
    var ints: Array[Int, 7] = [n, count, neg, pos, st, width, col]
    var floats: Array[Float64, 7] = [Float64(n), Float64(count), Float64(neg), Float64(pos), Float64(st),
                                     Float64(width), Float64(col)]
    return xt_glue(glue, XT_THRESHOLD_CODES, addrs, ints, floats)


def xt_oob_r2(glue: EntryRef, acc: Int, counts: Int, y: Int, pred: Int, words: Int, flags: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 6] = [acc, counts, y, pred, words, flags]
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    return xt_glue(glue, XT_OOB_R2, addrs, ints, floats)


def xt_platt_apply_strided(glue: EntryRef, f: Int, res: Int, n: Int, a: Float64, b: Float64, f_len: Int, f_stride: Int, f_off: Int, res_len: Int, res_stride: Int, res_off: Int) raises -> Int:
    var addrs: Array[Int, 2] = [f, res]
    var ints: Array[Int, 9] = [n, 0, 0, f_len, f_stride, f_off, res_len, res_stride, res_off]
    var floats: Array[Float64, 9] = [Float64(n), a, b, Float64(f_len), Float64(f_stride), Float64(f_off), Float64(res_len), Float64(res_stride), Float64(res_off)]
    return xt_glue(glue, XT_PLATT_APPLY_STRIDED, addrs, ints, floats)


def xt_platt_fit(glue: EntryRef, f: Int, y: Int, ab: Int, n: Int, weights: Int = 0) raises -> Int:
    """`weights`: n float64 row weights (0: none)."""
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    if weights != 0:
        var weighted: Array[Int, 4] = [f, y, ab, weights]
        return xt_glue(glue, XT_PLATT_FIT, weighted, ints, floats)
    var addrs: Array[Int, 3] = [f, y, ab]
    return xt_glue(glue, XT_PLATT_FIT, addrs, ints, floats)


def xt_positive_codes(glue: EntryRef, x: Int, codes: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 2] = [x, codes]
    var ints: Array[Int, 1] = [n]
    var floats: Array[Float64, 1] = [Float64(n)]
    return xt_glue(glue, XT_POSITIVE_CODES, addrs, ints, floats)


def xt_put_f32(glue: EntryRef, dst: Int, src: Int, offset: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 2] = [dst, src]
    var ints: Array[Int, 2] = [offset, n]
    var floats: Array[Float64, 2] = [Float64(offset), Float64(n)]
    return xt_glue(glue, XT_PUT_F32, addrs, ints, floats)


def xt_r2_step(glue: EntryRef, w: Int, pred: Int, y: Int, stats: Int, n: Int, loss: Int, learning_rate: Float64, last: Int, tree_base: Int) raises -> Int:
    var addrs: Array[Int, 4] = [w, pred, y, stats]
    var ints: Array[Int, 5] = [n, loss, 0, last, tree_base]
    var floats: Array[Float64, 5] = [Float64(n), Float64(loss), learning_rate, Float64(last), Float64(tree_base)]
    return xt_glue(glue, XT_R2_STEP, addrs, ints, floats)


def xt_remap_cols(glue: EntryRef, colid: Int, cols: Int, n_nodes: Int, m: Int) raises -> Int:
    var addrs: Array[Int, 2] = [colid, cols]
    var ints: Array[Int, 2] = [n_nodes, m]
    var floats: Array[Float64, 2] = [Float64(n_nodes), Float64(m)]
    return xt_glue(glue, XT_REMAP_COLS, addrs, ints, floats)


def xt_rows_any_unset(glue: EntryRef, eq: Int, out_i: Int, n: Int, m: Int, col_major: Int) raises -> Int:
    var addrs: Array[Int, 2] = [eq, out_i]
    var ints: Array[Int, 3] = [n, m, col_major]
    var floats: Array[Float64, 3] = [Float64(n), Float64(m), Float64(col_major)]
    return xt_glue(glue, XT_ROWS_ANY_UNSET, addrs, ints, floats)


def xt_samme_step(glue: EntryRef, w: Int, pred: Int, y: Int, stats: Int, n: Int, n_classes: Int, learning_rate: Float64, last: Int, tree_base: Int) raises -> Int:
    var addrs: Array[Int, 4] = [w, pred, y, stats]
    var ints: Array[Int, 5] = [n, n_classes, 0, last, tree_base]
    var floats: Array[Float64, 5] = [Float64(n), Float64(n_classes), learning_rate, Float64(last), Float64(tree_base)]
    return xt_glue(glue, XT_SAMME_STEP, addrs, ints, floats)


def xt_sample_indices(glue: EntryRef, dst: Int, n_pool: Int, n_draw: Int, replace: Int, seed: Int, stream: Int) raises -> Int:
    var addrs: Array[Int, 1] = [dst]
    var ints: Array[Int, 5] = [n_pool, n_draw, replace, seed, stream]
    var floats: Array[Float64, 5] = [Float64(n_pool), Float64(n_draw), Float64(replace), Float64(seed), Float64(stream)]
    return xt_glue(glue, XT_SAMPLE_INDICES, addrs, ints, floats)


def xt_sample_units(glue: EntryRef, draws: List[Int], n: Int, n_draw: Int, seed: Int, stream: Int, replace: Bool) raises -> Int:
    """The draws of a bag's members without weights (glue_runs.mojo `sample_indices_run`): member u's `n_draw` of `n` row
    numbers, stream `stream` + 2 u, into the host words `draws[u]`."""
    var again = 1 if replace else 0
    var ints: List[Int] = [n, n_draw, again, seed, stream]
    var floats: List[Float64] = [Float64(n), Float64(n_draw), Float64(again), Float64(seed), Float64(stream)]
    return xt_glue(glue, XT_SAMPLE_INDICES, draws, ints, floats)


def xt_scale(glue: EntryRef, x: Int, n: Int, divisor: Float64, boosts: Bool = False) raises -> Int:
    """x /= divisor. `boosts`: x is an AdaBoost round's weights, of which one above 0 stays at least eps."""
    var addrs: Array[Int, 1] = [x]
    var ints: Array[Int, 2] = [n, 1 if boosts else 0]
    var floats: Array[Float64, 2] = [Float64(n), divisor]
    return xt_glue(glue, XT_SCALE, addrs, ints, floats)


def xt_scale_to_f32(glue: EntryRef, x: Int, res: Int, n: Int, factor: Float64) raises -> Int:
    var addrs: Array[Int, 2] = [x, res]
    var ints: Array[Int, 2] = [n, 0]
    var floats: Array[Float64, 2] = [Float64(n), factor]
    return xt_glue(glue, XT_SCALE_TO_F32, addrs, ints, floats)


def xt_scatter(glue: EntryRef, dst: Int, src: Int, rows: Int, n_dst_rows: Int, n_dst_cols: Int, m: Int, c: Int, col0: Int) raises -> Int:
    var addrs: Array[Int, 3] = [dst, src, rows]
    var ints: Array[Int, 5] = [n_dst_rows, n_dst_cols, m, c, col0]
    var floats: Array[Float64, 5] = [Float64(n_dst_rows), Float64(n_dst_cols), Float64(m), Float64(c), Float64(col0)]
    return xt_glue(glue, XT_SCATTER, addrs, ints, floats)


def xt_softmax_rows(glue: EntryRef, x: Int, n: Int, k: Int) raises -> Int:
    var addrs: Array[Int, 1] = [x]
    var ints: Array[Int, 2] = [n, k]
    var floats: Array[Float64, 2] = [Float64(n), Float64(k)]
    return xt_glue(glue, XT_SOFTMAX_ROWS, addrs, ints, floats)


def xt_transpose_f32(glue: EntryRef, src: Int, dst: Int, n: Int, d: Int) raises -> Int:
    var addrs: Array[Int, 2] = [src, dst]
    var ints: Array[Int, 2] = [n, d]
    var floats: Array[Float64, 2] = [Float64(n), Float64(d)]
    return xt_glue(glue, XT_TRANSPOSE_F32, addrs, ints, floats)


def xt_transpose_f64(glue: EntryRef, src: Int, dst: Int, n: Int, d: Int) raises -> Int:
    var addrs: Array[Int, 2] = [src, dst]
    var ints: Array[Int, 2] = [n, d]
    var floats: Array[Float64, 2] = [Float64(n), Float64(d)]
    return xt_glue(glue, XT_TRANSPOSE_F64, addrs, ints, floats)


def xt_uniform(glue: EntryRef, res: Int, n: Int, seed: Int, stream: Int) raises -> Int:
    var addrs: Array[Int, 1] = [res]
    var ints: Array[Int, 3] = [n, seed, stream]
    var floats: Array[Float64, 3] = [Float64(n), Float64(seed), Float64(stream)]
    return xt_glue(glue, XT_UNIFORM, addrs, ints, floats)


def xt_unseen_rows(glue: EntryRef, rows: Int, res: Int, m: Int, n: Int) raises -> Int:
    var addrs: Array[Int, 2] = [rows, res]
    var ints: Array[Int, 2] = [m, n]
    var floats: Array[Float64, 2] = [Float64(m), Float64(n)]
    return xt_glue(glue, XT_UNSEEN_ROWS, addrs, ints, floats)


def xt_weighted_median(glue: EntryRef, preds: List[Int], weights: Int, res: Int, n: Int) raises -> Int:
    """The weighted median of each row over the estimators whose n float32 predictions lie at `preds[j]` (host words, or a
    hand-off slot's on a GPU library, as `res`), by their float64 `weights`."""
    var addrs: List[Int] = [weights, res]
    addrs.extend(preds.copy())
    var ints: List[Int] = [n]
    var floats: List[Float64] = [Float64(n)]
    return xt_glue(glue, XT_WEIGHTED_MEDIAN, addrs, ints, floats)


def xt_ada_vote(glue: EntryRef, answer: Int, codes: List[Int], weights: List[Float64], total: Float64, n: Int, k: Int,
                finish: Int) raises -> Int:
    """XT_ADA_VOTE (xtrees/glue_abi.mojo): an AdaBoostClassifier's answer from its rounds' codes, in one call."""
    var addrs: List[Int] = [answer]
    addrs.extend(codes.copy())
    var ints: List[Int] = [n, k, finish, 0]
    var floats: List[Float64] = [Float64(n), Float64(k), Float64(finish), total]
    for i in range(len(weights)):  # small-loop(the rounds)
        ints.append(0)
        floats.append(weights[i])
    return xt_glue(glue, XT_ADA_VOTE, addrs, ints, floats)


def xt_weighted_sample(glue: EntryRef, w: Int, dst: Int, n: Int, n_draw: Int, seed: Int, stream: Int) raises -> Int:
    var addrs: Array[Int, 2] = [w, dst]
    var ints: Array[Int, 4] = [n, n_draw, seed, stream]
    var floats: Array[Float64, 4] = [Float64(n), Float64(n_draw), Float64(seed), Float64(stream)]
    return xt_glue(glue, XT_WEIGHTED_SAMPLE, addrs, ints, floats)


def xt_weighted_units(glue: EntryRef, w: Int, draws: List[Int], n: Int, n_draw: Int, seed: Int, stream: Int,
                      replace: Bool) raises -> Int:
    """The weighted draws of a bag's members by the n float64 weights at `w`, host words or a slot's (glue_runs.mojo
    `weighted_sample_run`): member u's `n_draw` row numbers, stream `stream` + 2 u, into the host words `draws[u]`."""
    var addrs: List[Int] = [w]
    addrs.extend(draws.copy())
    var again = 1 if replace else 0
    var ints: List[Int] = [n, n_draw, seed, stream, again]
    var floats: List[Float64] = [Float64(n), Float64(n_draw), Float64(seed), Float64(stream), Float64(again)]
    return xt_glue(glue, XT_WEIGHTED_SAMPLE, addrs, ints, floats)


def xt_weighted_units_there(glue: EntryRef, w: Int, slot_word: Int, members: Int, n: Int, n_draw: Int, seed: Int, stream: Int,
                            replace: Bool) raises -> Int:
    """`xt_weighted_units` of `members` members one after another into the int32 hand-off slot `slot_word` names: none of the
    rows comes home (lane w1433)."""
    var again = 1 if replace else 0
    var addrs: Array[Int, 2] = [w, slot_word]
    var ints: Array[Int, 6] = [n, n_draw, seed, stream, again, members]
    var floats: Array[Float64, 6] = [Float64(n), Float64(n_draw), Float64(seed), Float64(stream), Float64(again), Float64(members)]
    return xt_glue(glue, XT_WEIGHTED_SAMPLE, addrs, ints, floats)


def xt_stack_w64(glue: EntryRef, addrs: List[Int], n: Int) raises -> Int:
    """addrs = [dst, column 0, ..., column m-1] (see stack_w64_run)."""
    var ints: List[Int] = [n]
    var floats: List[Float64] = [Float64(n)]
    return xt_glue(glue, XT_STACK_W64, addrs, ints, floats)


def xt_accumulate_cols_many(glue: EntryRef, addrs: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """addrs = [acc, x_0, cols_0, ...]; params = [n, k, ks_0, weight_0, ...]
    as int/float views (see accumulate_cols_many_run)."""
    return xt_glue(glue, XT_ACCUMULATE_COLS_MANY, addrs, ints, floats)


def xt_ovr_assemble(glue: EntryRef, addrs: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """addrs = [out, blk_0, ...]; params = [n, k, finish, bc_0, at_0, ...]
    (see ovr_assemble_run)."""
    return xt_glue(glue, XT_OVR_ASSEMBLE, addrs, ints, floats)


def xt_calibrated_proba(glue: EntryRef, addrs: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    """The flattened pairs and calibrators of calibrated_proba_run."""
    return xt_glue(glue, XT_CALIBRATED_PROBA, addrs, ints, floats)


# ---- The model-agnostic explainers' stages (lane bm-rest-shap, 2026-11-23; xtrees/glue_runs.mojo, the former
# `x_trees_<name>` entries). Every parameter is an integer: the float view mirrors the int view.


def _xt_ints(glue: EntryRef, op: Int, addrs: List[Int], ints: List[Int]) raises -> Int:
    var floats = List[Float64](capacity=len(ints))
    for i in range(len(ints)):  # driver-loop: over fixed call structure, small-loop(params words)
        floats.append(Float64(ints[i]))
    return xt_glue(glue, op, addrs, ints, floats)


def xt_kshap_schedule(glue: EntryRef, size_off: Int, size_w: Int, cdf: Int, dst: Int, M: Int, nsamples: Int) raises -> Int:
    var addrs: List[Int] = [size_off, size_w, cdf, dst]
    var ints: List[Int] = [M, nsamples]
    return _xt_ints(glue, XT_KSHAP_SCHEDULE, addrs, ints)


def xt_kshap_synth(glue: EntryRef, x: Int, bg: Int, size_off: Int, size_w: Int, cdf: Int, syn: Int,
                   params: List[Int]) raises -> Int:
    """params = [R, nb, d, nfixed, m, nfull, L, npaired, row0, seed, wrand_bits]."""
    var addrs: List[Int] = [x, bg, size_off, size_w, cdf, syn]
    return _xt_ints(glue, XT_KSHAP_SYNTH, addrs, params)


def xt_kshap_solve(glue: EntryRef, yout: Int, fx: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int, phi: Int,
                   params: List[Int]) raises -> Int:
    """params = [R, nb, d, nfixed, m, nfull, L, npaired, row0, seed, wrand_bits, k, link, l1 mode, l1 limit, l1 word]
    (the last three: the feature selection, xtrees/agnostic_l1.mojo)."""
    var addrs: List[Int] = [yout, fx, fnull, size_off, size_w, cdf, phi]
    return _xt_ints(glue, XT_KSHAP_SOLVE, addrs, params)


def xt_kshap_means(glue: EntryRef, yout: Int, ey: Int, params: List[Int]) raises -> Int:
    """params = [R, nb, m, k, link]."""
    var addrs: List[Int] = [yout, ey]
    return _xt_ints(glue, XT_KSHAP_MEANS, addrs, params)


def xt_kshap_solve_ey(glue: EntryRef, ey: Int, fx: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int, phi: Int,
                      params: List[Int]) raises -> Int:
    var addrs: List[Int] = [ey, fx, fnull, size_off, size_w, cdf, phi]
    return _xt_ints(glue, XT_KSHAP_SOLVE_EY, addrs, params)


def xt_kshap_solve_model(glue: EntryRef, x: Int, fx: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int,
                         phi: Int, params: List[Int]) raises -> Int:
    var addrs: List[Int] = [x, fx, fnull, size_off, size_w, cdf, phi]
    return _xt_ints(glue, XT_KSHAP_SOLVE_MODEL, addrs, params)


def xt_pshap_synth(glue: EntryRef, x: Int, bg: Int, syn: Int, params: List[Int]) raises -> Int:
    """params = [R, nb, d, np, row0, seed]."""
    var addrs: List[Int] = [x, bg, syn]
    return _xt_ints(glue, XT_PSHAP_SYNTH, addrs, params)


def xt_pshap_values(glue: EntryRef, yout: Int, phi: Int, params: List[Int]) raises -> Int:
    """params = [R, nb, d, np, row0, seed, k]."""
    var addrs: List[Int] = [yout, phi]
    return _xt_ints(glue, XT_PSHAP_VALUES, addrs, params)


def xt_pshap_dsynth(glue: EntryRef, x: Int, bg: Int, syn: Int, tot: Int, params: List[Int]) raises -> Int:
    var addrs: List[Int] = [x, bg, syn, tot]
    return _xt_ints(glue, XT_PSHAP_DSYNTH, addrs, params)


def xt_pshap_dvalues(glue: EntryRef, x: Int, bg: Int, yout: Int, phi: Int, tot: Int, params: List[Int]) raises -> Int:
    var addrs: List[Int] = [x, bg, yout, phi, tot]
    return _xt_ints(glue, XT_PSHAP_DVALUES, addrs, params)


def xt_pshap_values_linear(glue: EntryRef, x: Int, bg: Int, wb: Int, phi: Int, labels: Int,
                           params: List[Int]) raises -> Int:
    """params = [R, nb, d, np, row0, seed, k, link, fits, head, label count]."""
    var addrs: List[Int] = [x, bg, wb, phi, labels]
    return _xt_ints(glue, XT_PSHAP_VALUES_LINEAR, addrs, params)


def xt_kshap_solve_linear(glue: EntryRef, x: Int, bg: Int, wb: Int, fnull: Int, size_off: Int, size_w: Int,
                          cdf: Int, phi: Int, labels: Int, params: List[Int]) raises -> Int:
    """params = x_trees_kshap_solve's 16 words, then the linear model's [link, fits, head, label count]."""
    var addrs: List[Int] = [x, bg, wb, fnull, size_off, size_w, cdf, phi, labels]
    return _xt_ints(glue, XT_KSHAP_SOLVE_LINEAR, addrs, params)


def xt_import_shap_prepare(glue: EntryRef, ev: Int, meta: Int, model: Int, bg: Int, nb: Int, d: Int, t0: Int = 0,
                           t1: Int = -1) raises -> Int:
    """ImportedTreeModel's exact TreeSHAP prepared (lane typed-core-L8 wave 5b): the explainer handle. t0, t1: the
    trees explained (t1 -1: every tree)."""
    var addrs: List[Int] = [ev, meta]
    var params: List[Int] = [model, bg, nb, d, t0, t1]
    return _xt_ints(glue, XT_IMPORT_SHAP_PREPARE, addrs, params)


def xt_import_shap_contribs(glue: EntryRef, handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int,
                            interactions: Bool, keys: Int = 0, info: Int = 0, keyed: Int = 0, approx: Bool = False,
                            missing_set: Bool = False, missing: Float32 = 0.0) raises -> Int:
    """The contributions of an imported model into `dst`, in the model's own layout: returns n. keyed > 0 (lane
    cxc-catboost): a CatBoost model's category keys and their table info, as xt_import_predict passes them. approx:
    Saabas' values; missing: the model's extra missing value."""
    var addrs: List[Int] = [x, dst]
    var params: List[Int] = [handle, n, slots, width, 1 if interactions else 0, 1 if approx else 0,
                             1 if missing_set else 0, Int(bitcast[DType.uint32](missing))]
    if keyed > 0:
        addrs.append(keys)
        addrs.append(info)
        params.append(keyed)
    return _xt_ints(glue, XT_IMPORT_SHAP_CONTRIBS, addrs, params)


def xt_import_shap_release(glue: EntryRef, handle: Int) raises:
    """The release of an imported model's explainer handle."""
    var params: List[Int] = [handle]
    _ = _xt_ints(glue, XT_IMPORT_SHAP_RELEASE, List[Int](), params)


def xt_import_load_utf8(glue: EntryRef, text: Int, nbytes: Int, is_path: Bool, format: Int, meta: Int) raises -> Int:
    """XT_IMPORT_LOAD over borrowed bytes (ImportedTreeModel's construction, lane typed-core-L9 wave 6): the model
    text (or its path) as `nbytes` UTF-8 bytes at `text` (a str's own buffer, no copy in the door), its meta words
    into `meta` (Int32 IMP_META_WORDS); returns the model's handle. The GradientBoosting TreeExplainer loads through it
    too (audit lane A3e: its String-taking twin `xt_import_load` copied the model text a second time; deleted)."""
    var addrs: List[Int] = [text, meta]
    var params: List[Int] = [nbytes, 1 if is_path else 0, format]
    return _xt_ints(glue, XT_IMPORT_LOAD, addrs, params)


def xt_import_texts(glue: EntryRef, handle: Int, sizes: Int, objective: Int, objective_cap: Int, names: Int,
                    lens: Int, names_cap: Int, count_cap: Int, labels: Int = 0, labels_cap: Int = -1,
                    label_bytes: Int = 0, label_lens: Int = 0, label_bytes_cap: Int = -1) raises:
    """An imported model's objective name and stored feature names: sizes (Int 3) always written (objective bytes,
    names count, names bytes); each text copied when its destination is given and holds it. labels_cap >= 0 (lane
    cxb-catboost): sizes is Int 4, sizes[3] the stored class label count (0: none stored, -1: not integers), and the
    labels go to `labels` (Int64, or 0) when it holds them (xtrees/glue_runs.mojo `import_texts_run`)."""
    var addrs: List[Int] = [sizes, objective, names, lens]
    var params: List[Int] = [handle, objective_cap, names_cap, count_cap]
    if labels_cap >= 0:
        addrs.append(labels)
        params.append(labels_cap)
        if label_bytes_cap >= 0:
            # lane cxc-catboost: the labels as text too (sizes Int 5, sizes[4] their bytes; glue_runs
            # `import_texts_run`)
            addrs.append(label_bytes)
            addrs.append(label_lens)
            params.append(label_bytes_cap)
    _ = _xt_ints(glue, XT_IMPORT_TEXTS, addrs, params)


def xt_import_predict(glue: EntryRef, handle: Int, x: Int, dst: Int, n: Int, d: Int, kind: Int, t0: Int, t1: Int,
                      missing_set: Bool, missing: Float64, keys: Int = 0, info: Int = 0, keyed: Int = 0) raises -> Int:
    """ImportedTreeModel.predict into `dst` (Float32 outputs, or Int32 leaf ids): returns n."""
    var addrs: List[Int] = [x, dst]
    var ints: List[Int] = [handle, n, d, kind, t0, t1, 1 if missing_set else 0, 0]
    var floats: List[Float64] = [Float64(handle), Float64(n), Float64(d), Float64(kind), Float64(t0), Float64(t1),
                                 Float64(1 if missing_set else 0), missing]
    if keyed:
        addrs.append(keys)
        addrs.append(info)
        ints.append(keyed)
        floats.append(Float64(keyed))
    return xt_glue(glue, XT_IMPORT_PREDICT, addrs, ints, floats)


# ---- TreeExplainer (wave 6 lane L3e; xtrees/glue_runs.mojo, the former by-name explainer exports).


def xt_spread_leaves(glue: EntryRef, vals: Int, offs: Int, dst: Int, nn: Int, trees: Int, k: Int) raises -> Int:
    var addrs: List[Int] = [vals, offs, dst]
    var params: List[Int] = [nn, trees, k]
    return _xt_ints(glue, XT_SPREAD_LEAVES, addrs, params)


def xt_tree_shap_prepare(glue: EntryRef, forest: List[Int], tscale: Int, bg: Int, cover: Int, ev: Int, meta: Int,
                         params: List[Int]) raises -> Int:
    """params = [nb, d, n_trees, k, n_nodes]; returns the retained cache handle (GPU column) or 0 (CPU column)."""
    var addrs: List[Int] = [forest[0], forest[1], forest[2], forest[3], forest[4], tscale, bg, cover, ev, meta]
    return _xt_ints(glue, XT_TREE_SHAP_PREPARE, addrs, params)


def xt_tree_shap_values(glue: EntryRef, forest: List[Int], tscale: Int, cover: Int, x: Int, dst: Int,
                        params: List[Int], interactions: Bool) raises -> Int:
    """params = [n, d, n_trees, k, n_nodes, slots, width]: phi (or, `interactions`, the interaction values)."""
    var addrs: List[Int] = [forest[0], forest[1], forest[2], forest[3], forest[4], tscale, cover, x, dst]
    return _xt_ints(glue, XT_TREE_SHAP_INTERACTIONS if interactions else XT_TREE_SHAP_VALUES, addrs, params)


def xt_shap_handle_values(glue: EntryRef, op: Int, handle: Int, x: Int, dst: Int, n: Int, slots: Int,
                          width: Int) raises -> Int:
    """One of XT_TREE_SHAP_CACHE_VALUES / _CACHE_INTERACTIONS / XT_IMPORT_SHAP_VALUES / _INTERACTIONS over a
    retained handle."""
    var addrs: List[Int] = [x, dst]
    var params: List[Int] = [handle, n, slots, width]
    return _xt_ints(glue, op, addrs, params)


def xt_import_flat(glue: EntryRef, forest: List[Int], scales: Int, cover: Int, base: Int, meta: Int, sides: Int,
                   trees: Int, nodes: Int, k: Int, d: Int) raises -> Int:
    """A flat forest (its five arrays' addresses; `sides` its missing sides', 0: none) kept as a loaded model is: its
    handle (xtrees/glue_abi.mojo XT_IMPORT_FLAT)."""
    var addrs = forest.copy()
    addrs.append(scales)
    addrs.append(cover)
    addrs.append(base)
    addrs.append(meta)
    addrs.append(sides)
    var params: List[Int] = [trees, nodes, k, d]
    return _xt_ints(glue, XT_IMPORT_FLAT, addrs, params)


def xt_import_shap_background(glue: EntryRef, handle: Int, bg: Int, nb: Int, out_code: Int, scale: Float32,
                              ev: Int) raises:
    """The background rows kept by an explainer for the interventional values; `ev` its expected value for the explained
    output (XT_IMPORT_SHAP_BACKGROUND)."""
    var addrs: List[Int] = [bg, ev]
    var params: List[Int] = [handle, nb, out_code, Int(bitcast[DType.uint32](scale))]
    _ = _xt_ints(glue, XT_IMPORT_SHAP_BACKGROUND, addrs, params)


def xt_import_shap_explain(glue: EntryRef, handle: Int, x: Int, dst: Int, y: Int, n: Int, slots: Int, width: Int,
                           algorithm: Int, out_code: Int, scale: Float32, trees: Int, twice: Bool) raises:
    """The values of a retained explainer by one of its algorithms (XT_IMPORT_SHAP_EXPLAIN)."""
    var addrs: List[Int] = [x, dst, y]
    var params: List[Int] = [handle, n, slots, width, algorithm, out_code, Int(bitcast[DType.uint32](scale)), trees,
                             1 if twice else 0]
    _ = _xt_ints(glue, XT_IMPORT_SHAP_EXPLAIN, addrs, params)


def xt_handle_release(glue: EntryRef, op: Int, handle: Int) raises:
    """One of XT_TREE_SHAP_CACHE_RELEASE / XT_IMPORT_SHAP_RELEASE / _RELEASE_MODEL / XT_IMPORT_RELEASE."""
    var params: List[Int] = [handle]
    _ = _xt_ints(glue, op, List[Int](), params)


def xt_pshap_values_model(glue: EntryRef, x: Int, phi: Int, params: List[Int]) raises -> Int:
    var addrs: List[Int] = [x, phi]
    return _xt_ints(glue, XT_PSHAP_VALUES_MODEL, addrs, params)


def xt_agn_model_load(glue: EntryRef, forest: List[Int], bg: Int, params: List[Int]) raises -> Int:
    """forest = [offsets, feature ids, thresholds, left children, leaves]; params = [trees, nodes, k, d, nb,
    rf_input]."""
    var addrs = forest.copy()
    addrs.append(bg)
    return _xt_ints(glue, XT_AGN_MODEL_LOAD, addrs, params)


def xt_agn_model_release(glue: EntryRef) raises -> Int:
    return _xt_ints(glue, XT_AGN_MODEL_RELEASE, List[Int](), List[Int]())


def xt_agn_pool_release(glue: EntryRef) raises -> Int:
    return _xt_ints(glue, XT_AGN_POOL_RELEASE, List[Int](), List[Int]())


def xt_block_mean(glue: EntryRef, y: Int, res: Int, m: Int, nb: Int, k: Int) raises -> Int:
    var addrs: List[Int] = [y, res]
    var ints: List[Int] = [m, nb, k]
    return _xt_ints(glue, XT_BLOCK_MEAN, addrs, ints)


def xt_logit(glue: EntryRef, x: Int, n: Int) raises -> Int:
    var addrs: List[Int] = [x]
    var ints: List[Int] = [n]
    return _xt_ints(glue, XT_LOGIT, addrs, ints)
