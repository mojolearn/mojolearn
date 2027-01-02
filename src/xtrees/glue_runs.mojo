# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The x_trees glue operations as typed native runs, and their one native
entry (lane calltable-trees, 2026-11-11).

Each `<name>_run` is the body the Python entry `x_trees_<name>` ran
(moved verbatim from `providers/python/xtrees_api_pyapi.mojo`, whose entries
now only unpack into `XtOwned` and call it). Native callers
reach the same runs through `x_trees_glue_v1`, the entry the route rows and
xtrees/seam_trees_glue.mojo name. No kernel, fold order
or route changed; the device/host choice is the build-time
`XTREES_DEVICE_OPS` it always was.

The runs are synchronous launches over caller-owned buffers; each kernel
parallelizes inside. The dispatch is a fixed comparison chain on the
operation code, no data work.
"""
from core.hostptr import f32_ptr, f64_ptr, i32_ptr
from checks.numerics import identical_log64, GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from std.memory import bitcast, unsafe_memcpy
from xtrees.host_tasks import tasks_over
from xtrees.glue_abi import (
    ADA_CODES, ADA_DECISION, ADA_PROBA, XT_ADA_VOTE,  # lane w1433
    XtCall, XT_OP_COUNT, XT_ACCUMULATE_COLS_MANY, XT_OVR_ASSEMBLE, XT_CALIBRATED_PROBA,
    XT_ACCUMULATE, XT_ACCUMULATE_COLS, XT_ACCUMULATE_ONEHOT, XT_ACCUMULATE_ROWS, XT_APPLY, XT_ARGMAX_ROWS,
    XT_BAG_ROWS, XT_BINARY_PROBA, XT_CLASS_COUNTS, XT_CLASS_PRIORS, XT_COMPLEMENT_PAIRS, XT_COUNT_EQUAL,
    XT_COUNT_ROWS, XT_DART_RESCALE, XT_DART_THRESHOLDS, XT_DEVICE_FOLDS, XT_EXACT_SUM, XT_FILL_CLASS_MAJOR_F64,
    XT_GATHER_F32, XT_GATHER_I32, XT_INDICATOR_CODES, XT_IOTA_I32, XT_ISOTONIC_FIT, XT_ISOTONIC_PREDICT_STRIDED,
    XT_LEAF_NUMBERING, XT_LOG64, XT_MARGIN2, XT_NORMALIZE_ROWS, XT_ONEHOT_LEAVES, XT_OOB_R2,
    XT_PLATT_APPLY_STRIDED, XT_PLATT_FIT, XT_POSITIVE_CODES, XT_PUT_F32, XT_R2_STEP, XT_REMAP_COLS,
    XT_ROWS_ANY_UNSET, XT_SAMME_STEP, XT_SAMPLE_INDICES, XT_SCALE, XT_SCALE_TO_F32, XT_SCATTER, XT_SOFTMAX_ROWS,
    XT_STACK_W64, XT_TRANSPOSE_F32, XT_TRANSPOSE_F64, XT_UNIFORM, XT_UNSEEN_ROWS, XT_WEIGHTED_MEDIAN,
    XT_WEIGHTED_SAMPLE, XT_KSHAP_SCHEDULE, XT_KSHAP_SYNTH, XT_KSHAP_SOLVE, XT_KSHAP_MEANS, XT_KSHAP_SOLVE_EY,
    XT_PSHAP_SYNTH, XT_PSHAP_VALUES, XT_PSHAP_DSYNTH, XT_PSHAP_DVALUES, XT_PSHAP_VALUES_LINEAR, XT_AGN_MODEL_LOAD,
    XT_AGN_MODEL_RELEASE, XT_KSHAP_SOLVE_MODEL, XT_PSHAP_VALUES_MODEL, XT_AGN_POOL_RELEASE, XT_BLOCK_MEAN, XT_LOGIT,
    XT_KSHAP_SOLVE_LINEAR, AGN_LINK_CONTRACT, AGN_HEAD_NONE, AGN_HEAD_CLASS, AGN_HEAD_SIDE,
    XT_IMPORT_SHAP_PREPARE, XT_IMPORT_SHAP_CONTRIBS, XT_IMPORT_SHAP_RELEASE,
    XT_SPREAD_LEAVES, XT_TREE_SHAP_PREPARE, XT_TREE_SHAP_VALUES, XT_TREE_SHAP_INTERACTIONS, XT_TREE_SHAP_CACHE_VALUES,
    XT_TREE_SHAP_CACHE_INTERACTIONS, XT_TREE_SHAP_CACHE_RELEASE, XT_IMPORT_SHAP_VALUES, XT_IMPORT_SHAP_INTERACTIONS,
    XT_IMPORT_SHAP_RELEASE_MODEL, XT_IMPORT_LOAD, XT_IMPORT_RELEASE, XT_IMPORT_TEXTS, XT_IMPORT_PREDICT,
    XT_IMPORT_FLAT, XT_IMPORT_SHAP_BACKGROUND, XT_IMPORT_SHAP_EXPLAIN, SHAP_ALGORITHM_PATH, SHAP_ALGORITHM_SAABAS,
    SHAP_ALGORITHM_INTERVENTIONAL, SHAP_ALGORITHM_PAIRS,
    XT_FAST_SWITCHES, XT_FOREST_AUXILIARY, XT_FOREST_DECISION_PATH, XT_FOREST_LOG_PROBA, XT_FOREST_ET_OOB,
    XT_ONEHOT_LEAVES_CSR, XT_OVO_VOTE, XT_ECOC_NEAREST, XT_THRESHOLD_CODES, XT_FOREST_POISSON_SUMS,
)
from ensemble.forest_auxiliary_device import (
    forest_auxiliary_device, forest_decision_path_device, forest_log_proba_device, forest_et_oob_device,
)
from ensemble.forest_auxiliary_units import (
    forest_auxiliary_host, forest_decision_path_host, forest_log_proba_host, forest_et_oob_host, ForestOobDraws,
)
from ensemble.forest_poisson_device import forest_poisson_sums_device
from ensemble.forest_poisson_units import forest_poisson_sums_host
from ensemble.host.rf_oracle import n_sampled_rows_host
from xtrees.shap import SHAP_MAX_PATH
from xtrees import agnostic_device as agn_dev
from xtrees import agnostic_host as agn_host
from xtrees.tree_import_shap_device import (
    import_shap_prepare as imp_shap_dev_prepare, import_shap_contribs as imp_shap_dev_contribs,
    import_shap_release as imp_shap_dev_release,
)
from xtrees.tree_import_shap_host import (
    import_shap_prepare as imp_shap_host_prepare, import_shap_contribs as imp_shap_host_contribs,
    import_shap_release as imp_shap_host_release,
)
from xtrees.xtrees_api_run import _count as _api_count
# TreeExplainer's runs (wave 6 lane L3e): the modules the two x_trees bindings' explainer exports called, each
# column's by XTREES_DEVICE_OPS (as tree_import_shap_device / _host above, both compile into both images).
from xtrees.shap_device import (
    shap_prepare_retain as shap_dev_prepare_retain, tree_shap_values as shap_dev_values,
    tree_shap_interactions as shap_dev_interactions, shap_cache_values as shap_dev_cache_values,
    shap_cache_interactions as shap_dev_cache_interactions, shap_cache_release as shap_dev_cache_release,
)
from xtrees.shap_host import (
    shap_prepare as shap_cpu_prepare, tree_shap_values as shap_cpu_values,
    tree_shap_interactions as shap_cpu_interactions,
)
from xtrees.tree_import_shap_device import (
    import_shap_values as imp_shap_dev_values, import_shap_interactions as imp_shap_dev_interactions,
    import_shap_release_model as imp_shap_dev_release_model, import_shap_background as imp_shap_dev_background,
    import_shap_interventional as imp_shap_dev_interventional,
)
from xtrees.tree_import_shap_host import (
    import_shap_values as imp_shap_host_values, import_shap_interactions as imp_shap_host_interactions,
    import_shap_release_model as imp_shap_host_release_model, import_shap_background as imp_shap_host_background,
    import_shap_interventional as imp_shap_host_interventional,
)
from xtrees.tree_import_device import (
    import_load as imp_dev_load, import_release as imp_dev_release, import_objective as imp_dev_objective,
    import_feature_names as imp_dev_feature_names, import_predict as imp_dev_predict,
    import_class_labels as imp_dev_class_labels, import_class_label_texts as imp_dev_class_label_texts,
    import_flat as imp_dev_flat,
)
from xtrees.tree_import_host import (
    import_load as imp_host_load, import_release as imp_host_release, import_objective as imp_host_objective,
    import_feature_names as imp_host_feature_names, import_predict as imp_host_predict,
    import_class_labels as imp_host_class_labels, import_class_label_texts as imp_host_class_label_texts,
    import_flat as imp_host_flat,
)
from xtrees.glue_device import spread_leaves_device
from xtrees.ops import spread_leaves
from gbdt.fit_request import gbdt_string_at
from xtrees.api_kernels import kshap_schedule
from xtrees.xtrees_api_run import _kshap_check
from xtrees.folds_device import device_folds, leaf_numbering
from xtrees.glue_device import (
    binary_proba_device, indicator_codes_device, stack_w64_device, class_counts_device, remap_cols_device,
    rows_any_unset_device, positive_codes_device,
)
from xtrees.exact_sum import ES_FLAGS, ES_MAX_ROWS, exact_sum_device, exact_sum_host
from xtrees.oob import (
    E64_MAX_ROWS, count_equal_device, count_equal_host, count_rows_device, count_rows_host, oob_r2_device, oob_r2_host,
)
from xtrees.ops_device import (
    apply_trees_device, bag_rows_device, gather_f32_device, transpose_f32_device, transpose_f64_device,
    unseen_rows_device, weighted_sample_device,
)
from xtrees.ops import APPLY_NOT_FINITE
from core.host_finite_scan import host_all_finite_f32
from xtrees import ops_device_elem as elem_dev
from xtrees import ops_device_boost as boost_dev
from xtrees.api_kernels import class_priors, dart_rescale, dart_thresholds, host_folds, scatter_rows_check
from xtrees.calibrated_apply import (
    CalPair, OvrColumn, calibrated_proba_device, calibrated_proba_host, ovr_assemble_device, ovr_assemble_host,
)
from xtrees.ops import (
    sample_indices, weighted_sample, gather_f32, gather_i32, accumulate,
    accumulate_onehot, accumulate_cols, accumulate_rows, argmax_rows, scale_f64, softmax_rows, scale_to_f32, put_f32,
    boost_scale, samme_step, r2_step, weighted_median, apply_trees, uniform,
    onehot_leaves, onehot_leaves_csr, transpose_f32, normalize_rows, scatter, platt_fit, isotonic_fit,
    platt_apply_strided, isotonic_predict_strided, complement_pairs, indicator_codes,
    bag_rows, unseen_rows, transpose_f64, stack_w64, binary_proba, class_counts, remap_cols, positive_codes,
    rows_any_unset, margin2, iota_i32, fill_class_major_f64, logit,
)

#: cpu-gpu-cleanup t-gbdt / w2-trees: a GPU build gathers, applies, transposes
#: and draws weighted samples on the device (`xtrees/ops_device.mojo`); the
#: host binding (the CPU column, `-D MOJOLEARN_COLUMN_CPU`) keeps
#: `xtrees/ops.mojo`'s serial loops. Fixed at build time, never a runtime route.
comptime XTREES_DEVICE_OPS = TARGET_COLUMN != COLUMN_CPU


# THE FAST SWITCH WORD (audit lane ATB, wave 6, 2026-12-05: moved unchanged, with its A/B record, from the Python
# adapter bindings/xtrees_api_pyapi_door.mojo, whose `fast_switches_binding` imports it back; the tombstones
# of the switches' deleted arms stay there). Answered to native callers by XT_FAST_SWITCHES (`fast_switches_run`).
#: lane/apple-fast-trees-ensembles (2026-10-02): the build-time FAST switches
#: of bindings/mojolearn/_expansion_trees.py as a bit set, filled only in the
#: FAST + Apple build; 0 in every other build, so IDENTICAL and the other
#: vendors never see a switch. Default ON in FAST + Apple since the M3 A/B
#: (lane/apple-fast-trees-ensembles 09a978f4c, n=1, quality identical in every
#: pair): native splits istella stacking-clf -5.1%, stacking-reg -2.9%,
#: calibrated -9.6%, ovr -2.2%, multioutput-clf -5.9%; ada session taxi
#: adaboost-clf -9.0%, adaboost-reg -42%; session share on top adaboost-clf
#: -22%. `-D MOJOLEARN_TE_<NAME>_OFF` turns one off; the old `-D
#: MOJOLEARN_TE_<NAME>` is harmless. The AdaBoost data session itself is no
#: longer a switch (lane m1-followups-misc: every build opens it; bits 2 and
#: 128 are always 0), only SHARE is.
comptime _XT_FAST_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
comptime _XT_NATIVE_SPLITS = _XT_FAST_APPLE
comptime _XT_ADA_SESSION_SHARE = _XT_FAST_APPLE
#: fam2-forests (2026-10-04), an IDENTICAL GPU build's switch (bit 64, every
#: vendor; never the host column; fast NVIDIA/AMD too since lane care-2-trees, 2026-12-02): Kernel and Permutation SHAP over one of
#: this library's flat forests evaluate the model on the device
#: (xtrees/agnostic_device.mojo MOJOLEARN_IDN_SHAP_DEVICE_MODEL). Moves no
#: bit. `-D MOJOLEARN_IDN_SHAP_DEVICE_MODEL_OFF` clears it.
comptime _XT_AGN_DEVICE_MODEL = XTREES_DEVICE_OPS and agn_dev.AGN_IDN_DEVICE_MODEL
#: The word: bit 1 native splits, 4 AdaBoost session share, 8 KSHAP_FAST_BATCH, 16 AGN_IDN_SYN_POOL, 32
#: PSHAP_DELTA, 64 IDN_SHAP_DEVICE_MODEL (the bits `fast_switches_binding`'s docstring lists; the others always 0).
comptime XTREES_FAST_SWITCHES = (
    (1 if _XT_NATIVE_SPLITS else 0)
    + (4 if _XT_ADA_SESSION_SHARE else 0)
    + (8 if agn_dev.KSHAP_FAST_BATCH else 0)
    + (16 if agn_dev.AGN_IDN_SYN_POOL else 0)
    + (32 if agn_dev.PSHAP_DELTA else 0)
    + (64 if _XT_AGN_DEVICE_MODEL else 0)
)


def fast_switches_run(c: XtCall) raises -> Int:
    """XT_FAST_SWITCHES: this image's `XTREES_FAST_SWITCHES` (the word the Python export `x_trees_fast_switches`
    returns); no addresses, no parameters."""
    _addrs(c, 0, "x_trees_fast_switches")
    _need(c, 0, "x_trees_fast_switches")
    return XTREES_FAST_SWITCHES


def forest_auxiliary_run(c: XtCall) raises -> Int:
    """XT_FOREST_AUXILIARY (lane SCR, wave 6): T39's leaf ids and/or mean prefixes and/or ordered final raw scores,
    the body of the Python export `x_trees_forest_auxiliary` moved unchanged from
    providers/python/xtrees_api_pyapi_door.mojo `forest_auxiliary_binding` (which now unpacks into this run).
    Addresses [offsets, colid, quesval, left_child, leaves, x, leaf_out, prefix_out, pred_out]: an output address
    0 means that output is not requested. Params [n, d, trees, outputs, rf_input]. Answers n. The device or host
    traversal is the build-time `XTREES_DEVICE_OPS` choice the export made."""
    _need(c, 5, "x_trees_forest_auxiliary")
    if c.n_addrs != 9:
        # the export's "five model addresses" refusal, over the five model words and the four row buffers
        raise Error("forest auxiliary requires five model addresses")
    var addresses = List[Int]()
    for i in range(5):  # driver-loop: over fixed call structure, small-loop(the five forest address words)
        addresses.append(_a(c, i))
    var n = _api_count(_i(c, 0), "x_trees_forest_auxiliary")
    var d = _i(c, 1)
    var trees = _i(c, 2)
    var outputs = _i(c, 3)
    if d < 1 or trees < 1 or outputs < 1:
        raise Error("forest auxiliary requires positive dimensions")
    # Kernel shape scalars are Int32; pointer offsets/element byte counts are
    # signed Int64. These are representation limits, not workload thresholds.
    if n > 2147483647 or d > 2147483647 or trees > 2147483647 or outputs > 2147483647:
        raise Error("forest auxiliary dimensions exceed Int32")
    if n > 0 and (d > 2305843009213693951 // n or
                  trees > 2305843009213693951 // n // outputs):
        raise Error("forest auxiliary requested buffers exceed addressable bytes")
    if n > 0:
        # (lane w1101b) the flag word: bit 0 the RF input convention (1, as before), bit 1 a MISSING model
        # (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD) whose rows may hold a NaN
        var flag = _i(c, 4)
        comptime if XTREES_DEVICE_OPS:
            forest_auxiliary_device(addresses, _a(c, 5), _a(c, 6), _a(c, 7),
                                    _a(c, 8), n, d, trees, outputs, (flag & 1) != 0, (flag & 2) != 0)
        else:
            forest_auxiliary_host(addresses, _a(c, 5), _a(c, 6), _a(c, 7),
                                  _a(c, 8), n, d, trees, outputs, (flag & 1) != 0, (flag & 2) != 0)
    return n


def forest_decision_path_run(c: XtCall) raises -> Int:
    """XT_FOREST_DECISION_PATH (lane w520-s4a): scikit-learn's decision_path of a flat forest, phase 0 the int64 row
    starts, phase 1 the int64 node columns (ensemble/forest_auxiliary_units.mojo DECISION PATH), on the glue's device
    or the host column by the build-time `XTREES_DEVICE_OPS` choice, as `forest_auxiliary_run`. Answers n."""
    _need(c, 6, "x_trees_forest_decision_path")
    if c.n_addrs != 9:
        raise Error("forest decision_path requires five model addresses, X, the parent table and two outputs")
    var addresses = List[Int]()
    for i in range(5):  # driver-loop: over fixed call structure, small-loop(the five forest address words)
        addresses.append(_a(c, i))
    var n = _api_count(_i(c, 0), "x_trees_forest_decision_path")
    var d = _i(c, 1)
    var trees = _i(c, 2)
    var outputs = _i(c, 3)
    var phase = _i(c, 5)
    if d < 1 or trees < 1 or outputs < 1 or (phase != 0 and phase != 1):
        raise Error("forest decision_path requires positive dimensions and a phase 0 or 1")
    if n > 2147483647 or d > 2147483647 or trees > 2147483647:
        raise Error("forest decision_path dimensions exceed Int32")
    if n > 0:
        var flag = _i(c, 4)  # (lane w1101b) bit 0 the RF input convention, bit 1 a MISSING model (`forest_auxiliary_run`)
        comptime if XTREES_DEVICE_OPS:
            forest_decision_path_device(addresses, _a(c, 6), _a(c, 5), n, d, trees, outputs, (flag & 1) != 0, phase,
                                        _a(c, 7), _a(c, 8), (flag & 2) != 0)
        else:
            forest_decision_path_host(addresses, _a(c, 6), _a(c, 5), n, d, trees, outputs, (flag & 1) != 0, phase,
                                      _a(c, 7), _a(c, 8), (flag & 2) != 0)
    return n


def forest_log_proba_run(c: XtCall) raises -> Int:
    """XT_FOREST_LOG_PROBA (lane w520-s4a): predict_log_proba's log of n float64 probabilities in place, on the glue's
    device or the host column (`XTREES_DEVICE_OPS`), one soft binary64 body. Answers n."""
    _need(c, 1, "x_trees_forest_log_proba")
    if c.n_addrs != 1:
        raise Error("forest log_proba requires one buffer address")
    var n = _api_count(_i(c, 0), "x_trees_forest_log_proba")
    comptime if XTREES_DEVICE_OPS:
        forest_log_proba_device(_a(c, 0), n)
    else:
        forest_log_proba_host(_a(c, 0), n)
    return n


def forest_et_oob_run(c: XtCall) raises -> Int:
    """XT_FOREST_ET_OOB (lane w520-s4a): ExtraTrees' out-of-bag outputs and score over its flat forest, the RF
    out-of-bag body on the glue's device or the host column (`XTREES_DEVICE_OPS`). Answers the valid rows. (Lane
    w707a) the RF layout's draws (int 9, the fraction as float 7, the bootstrap weights as address 9) and a multi-output
    forest (ints 10, 11: its outputs and the leaf planes of each)."""
    _need(c, 12, "x_trees_forest_et_oob")
    _addrs(c, 10, "x_trees_forest_et_oob")
    var trees = _api_count(_i(c, 0), "x_trees_forest_et_oob")
    var outputs = _api_count(_i(c, 1), "x_trees_forest_et_oob")
    var rows = _api_count(_i(c, 2), "x_trees_forest_et_oob")
    var cols = _api_count(_i(c, 3), "x_trees_forest_et_oob")
    if trees < 1 or outputs < 1 or rows < 1 or cols < 1:
        raise Error("x_trees_forest_et_oob: an empty forest or X has no out-of-bag outputs")
    var classifier = _i(c, 4) != 0
    var draws = ForestOobDraws(UInt64(_i(c, 5)), _i(c, 6), _i(c, 7))
    # (lane w1101b) the row-order word: bit 0 row-major rows (1, as before), bit 1 a MISSING model and rows that may
    # hold a NaN (`ForestOobDraws.missing`)
    var row_major = (_i(c, 8) & 1) != 0
    draws.missing = (_i(c, 8) & 2) != 0
    draws.rf = _i(c, 9) != 0
    if draws.rf:
        # the RF fit's row count of its max_samples fraction (ensemble/randomforest.mojo `n_sampled_rows_for`)
        draws.max_samples = n_sampled_rows_host(True, Float32(_f(c, 7)), rows)
        if draws.max_samples < 1:
            raise Error("max_samples " + String(_f(c, 7)) + " x n_rows " + String(rows)
                + " rounds to 0 sampled rows; a tree needs at least one")
        draws.weights = _a(c, 9)
    draws.n_outputs = _i(c, 10)
    draws.stride = _i(c, 11)
    if draws.n_outputs < 1 or draws.stride < 1 or (draws.n_outputs > 1 and draws.n_outputs * draws.stride != outputs):
        raise Error("x_trees_forest_et_oob: the forest's leaf width is not its outputs times the planes of each")
    var forest: List[Int] = [_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4)]
    comptime if XTREES_DEVICE_OPS:
        return forest_et_oob_device(forest, trees, outputs, _a(c, 5), rows, cols, classifier, _a(c, 6), draws,
                                    row_major, _a(c, 7), _a(c, 8))
    else:
        return forest_et_oob_host(forest, trees, outputs, _a(c, 5), rows, cols, classifier, _a(c, 6), draws,
                                  row_major, _a(c, 7), _a(c, 8))


def forest_poisson_sums_run(c: XtCall) raises -> Int:
    """XT_FOREST_POISSON_SUMS (lane w707a): each leaf's sums of w y and w y ln y over the rows its tree drew
    (ensemble/forest_poisson_units.mojo), on the glue's device or the host column. Answers the forest's nodes."""
    var who = String("x_trees_forest_poisson_sums")
    _need(c, 10, who)
    _addrs(c, 9, who)
    var trees = _api_count(_i(c, 0), who)
    var targets = _api_count(_i(c, 1), who)
    var rows = _api_count(_i(c, 2), who)
    var cols = _api_count(_i(c, 3), who)
    if trees < 1 or targets < 1 or rows < 1 or cols < 1:
        raise Error(who + ": an empty forest or X has no leaf sums")
    var draws = ForestOobDraws(UInt64(_i(c, 4)), _i(c, 5), _i(c, 6))
    var row_major = (_i(c, 7) & 1) != 0  # (lane w1101b) bit 1: a MISSING model (`forest_et_oob_run`)
    draws.missing = (_i(c, 7) & 2) != 0
    draws.rf = _i(c, 8) != 0
    var bootstrap = _i(c, 9) != 0
    if draws.rf and bootstrap:
        draws.max_samples = max(n_sampled_rows_host(True, Float32(_f(c, 6)), rows), 1)
        draws.weights = _a(c, 7)
    var forest: List[Int] = [_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3)]
    comptime if XTREES_DEVICE_OPS:
        forest_poisson_sums_device(forest, trees, targets, _a(c, 4), _a(c, 5), _a(c, 6), rows, cols, bootstrap, draws,
                                   row_major, _a(c, 8))
    else:
        if draws.missing:  # (lane w1101b) once per call: the walk's MISSING instantiation
            forest_poisson_sums_host[True](forest, trees, targets, _a(c, 4), _a(c, 5), _a(c, 6), rows, cols, bootstrap,
                                           draws, row_major, _a(c, 8))
        else:
            forest_poisson_sums_host(forest, trees, targets, _a(c, 4), _a(c, 5), _a(c, 6), rows, cols, bootstrap, draws,
                                     row_major, _a(c, 8))
    return Int(i32_ptr(forest[0])[unsafe_offset=trees])


def _addrs(c: XtCall, n: Int, who: String) raises:
    if c.n_addrs != n:
        raise Error(who + ": expects " + String(n) + " buffer addresses, got " + String(c.n_addrs))


def _a(c: XtCall, k: Int) -> Int:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=c.addrs)[unsafe_offset=k]


def _need(c: XtCall, n: Int, who: String) raises:
    if c.n_params != n:
        raise Error(who + ": params must hold " + String(n) + " values, got " + String(c.n_params))


def _flag(c: XtCall, k: Int) -> UInt8:
    if c.bad == 0:
        return 0
    return MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=c.bad)[unsafe_offset=k]


def _i(c: XtCall, k: Int) raises -> Int:
    if k < 0 or k >= c.n_params:
        raise Error("x_trees glue: parameter " + String(k) + " is missing")
    if (_flag(c, k) & 1) != 0:
        raise Error("TypeError: x_trees glue: parameter " + String(k) + " must be an integer")
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=c.ints)[unsafe_offset=k]


def _f(c: XtCall, k: Int) raises -> Float64:
    if k < 0 or k >= c.n_params:
        raise Error("x_trees glue: parameter " + String(k) + " is missing")
    if (_flag(c, k) & 2) != 0:
        raise Error("TypeError: x_trees glue: parameter " + String(k) + " must be a real number")
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=c.floats)[unsafe_offset=k]


def _count(v: Int, who: String) raises -> Int:
    if v < 0:
        raise Error(who + ": negative count")
    return v


def _strided(total: Int, stride: Int, off: Int, n: Int, who: String) raises:
    if stride < 1 or off < 0 or (n > 0 and off + (n - 1) * stride >= total):
        raise Error(who + ": stride or offset out of range")


from core.hostptr_wide import i64_ptr as _i64_ptr


def log64_run(c: XtCall) raises -> Int:
    """The pinned binary64 log (checks/numerics.mojo identical_log64) of one
    value: addresses = [res float64 1], params = [x]."""
    _addrs(c, 1, "x_trees_log64")
    _need(c, 1, "x_trees_log64")
    f64_ptr(_a(c, 0))[unsafe_offset=0] = identical_log64(_f(c, 0))
    return 1


def stack_w64_run(c: XtCall) raises -> Int:
    """addresses = [dst, column 0, ..., column m-1]: m addresses of n 8-byte
    words each (int64 or float64); dst (n x m, row-major, the same word type)
    gets column j from column j; params = [n]. Words are moved, not computed
    (lane apple-fast-py2mojo-trees)."""
    if c.n_addrs < 1:
        raise Error("x_trees_stack_w64: needs the destination address")
    _need(c, 1, "x_trees_stack_w64")
    var n = _count(_i(c, 0), "x_trees_stack_w64")
    var addrs = List[Int]()
    for j in range(1, c.n_addrs):  # small-loop(one address word per column)
        var a = _a(c, j)
        if a == 0:
            raise Error("x_trees_stack_w64: null column address")
        addrs.append(a)
    if n > 0 and len(addrs) > 0:
        var d = f64_ptr(_a(c, 0)).unsafe_bitcast[UInt64]()
        comptime if XTREES_DEVICE_OPS:
            stack_w64_device(addrs, n, d)
        else:
            stack_w64(addrs, n, d)
    return n * len(addrs)


def oob_r2_run(c: XtCall) raises -> Int:
    """addresses = [acc f64 n, counts i32 n, y f32 n, pred f64 n (out), words
    f64 4 (out), flags i32 4 (out)], params = [n]: pred = acc / max(counts, 1),
    words = [fsum(y), fsum((y - mean)^2), fsum((y - pred)^2), mean], flags
    [non-finite term, overflow] (BaggingRegressor's oob R^2; xtrees/oob.mojo)."""
    _need(c, 1, "x_trees_oob_r2")
    if c.n_addrs != 6:
        raise Error("x_trees_oob_r2: bufs must hold 6 addresses")
    var n = _count(_i(c, 0), "x_trees_oob_r2")
    if n < 1 or n > E64_MAX_ROWS:
        raise Error("x_trees_oob_r2: needs 1 <= n <= 2^30")
    comptime if XTREES_DEVICE_OPS:
        oob_r2_device(f64_ptr(_a(c, 0)), i32_ptr(_a(c, 1)), f32_ptr(_a(c, 2)), n,
                      f64_ptr(_a(c, 3)), f64_ptr(_a(c, 4)), i32_ptr(_a(c, 5)))
    else:
        oob_r2_host(f64_ptr(_a(c, 0)), i32_ptr(_a(c, 1)), f32_ptr(_a(c, 2)), n,
                    f64_ptr(_a(c, 3)), f64_ptr(_a(c, 4)), i32_ptr(_a(c, 5)))
    return n


def dart_thresholds_run(c: XtCall) raises -> Int:
    """One DART round's drop thresholds and float32 coefficients from the
    t tree weights (float64), the t * k coefficients (float64) and state[0] =
    the weight sum. addresses = [weights, coefs, coef32, thr, state]; params =
    [t, k, uniform_drop, max_drop, drop_rate]. thr (int64, t) = ceil(p_i *
    2^53), p_i = rate * w_i * (t / sum_w) (rate capped by max_drop * inv_avg /
    sum_w), or the capped uniform rate; coef32 (float32, t * k) = the
    coefficients rounded once. Returns t."""
    _addrs(c, 5, "x_trees_dart_thresholds")
    _need(c, 5, "x_trees_dart_thresholds")
    var t = _count(_i(c, 0), "x_trees_dart_thresholds")
    var k = _i(c, 1)
    var uniform_drop = _i(c, 2) != 0
    var max_drop = _i(c, 3)
    if t == 0:
        return 0
    var wp = f64_ptr(_a(c, 0))
    var cp = f64_ptr(_a(c, 1))
    var c32 = f32_ptr(_a(c, 2))
    var tp = _i64_ptr(_a(c, 3))
    var sum_w = f64_ptr(_a(c, 4))[unsafe_offset=0]
    var r = _f(c, 4)
    dart_thresholds(wp, cp, c32, tp, sum_w, t, k, uniform_drop, max_drop, r)
    return t


def dart_rescale_run(c: XtCall) raises -> Int:
    """The round's drop count k_d from the step's flags (int32, t), then the
    shrink, the dropped trees' coefficient and weight rescale (ascending
    tree order, the weight sum state[0] updated per dropped tree) and the
    new round's weight w[t] = shrink, coefficients t * k .. t * k + k - 1 =
    shrink and sum_w += shrink. addresses = [weights, coefs, flags, state,
    res float64 3]; params = [t, k, uniform_drop, xgboost_dart_mode,
    learning_rate]. res = [k_d, shrink, factor]; returns k_d."""
    _addrs(c, 5, "x_trees_dart_rescale")
    _need(c, 5, "x_trees_dart_rescale")
    var t = _count(_i(c, 0), "x_trees_dart_rescale")
    var k = _i(c, 1)
    if k < 1:
        raise Error("x_trees_dart_rescale: needs k >= 1")
    var uniform_drop = _i(c, 2) != 0
    var xgb = _i(c, 3) != 0
    var l = _f(c, 4)
    var wp = f64_ptr(_a(c, 0))
    var cp = f64_ptr(_a(c, 1))
    var sp = f64_ptr(_a(c, 3))
    var r3 = dart_rescale(wp, cp, sp, _a(c, 2) if t > 0 else 0, t, k, uniform_drop, xgb, l)
    var res = f64_ptr(_a(c, 4))
    res[unsafe_offset=0] = Float64(r3[0])
    res[unsafe_offset=1] = r3[1]
    res[unsafe_offset=2] = r3[2]
    return r3[0]


def sample_indices_run(c: XtCall) raises -> Int:
    """params = [n_pool, n_draw, replace, seed, stream]; of several addresses [draw 0, draw 1, ...] a bag's members, member
    u on the stream `stream` + 2 u."""
    _need(c, 5, "x_trees_sample_indices")
    var n_draw = _count(_i(c, 1), "x_trees_sample_indices")
    if c.n_addrs > 1:
        comptime if XTREES_DEVICE_OPS:
            var dsts = List[Int](capacity=c.n_addrs)
            for u in range(c.n_addrs):  # small-loop(the members: one address each)
                dsts.append(_a(c, u))
            elem_dev.sample_units_device(dsts, _i(c, 0), n_draw, _i(c, 2) != 0, _i(c, 3), _i(c, 4))
        else:
            raise Error("x_trees_sample_indices: a CPU library draws a bag's rows over its cores, not by this operation")
        return n_draw
    _addrs(c, 1, "x_trees_sample_indices")
    var out_addr = _a(c, 0)
    if n_draw > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.sample_indices_device(i32_ptr(out_addr), _i(c, 0), n_draw, _i(c, 2) != 0,
                                           _i(c, 3), _i(c, 4))
        else:
            sample_indices(i32_ptr(out_addr), _i(c, 0), n_draw, _i(c, 2) != 0,
                           _i(c, 3), _i(c, 4))
    return n_draw


def weighted_sample_run(c: XtCall) raises -> Int:
    """params = [n, n_draw, seed, stream]; or (lane w1177) [n, n_draw, seed, stream, replace] and addresses
    [w, draw 0, draw 1, ...]: a bag's members, member u on the stream `stream` + 2 u, of weights in a slot; or (lane w1433)
    [n, n_draw, seed, stream, replace, members] and addresses [w, the word of a slot]: the members' rows left there."""
    if c.n_params == 6:
        _addrs(c, 2, "x_trees_weighted_sample")
        if _i(c, 0) < 1 or _i(c, 1) < 1 or _i(c, 5) < 1 or _a(c, 1) >= 0:
            raise Error("x_trees_weighted_sample: a forest draws rows of at least one, by weights, into a slot")
        comptime if XTREES_DEVICE_OPS:
            elem_dev.weighted_units_device(f64_ptr(_a(c, 0)), _i(c, 0), List[Int](), _i(c, 1), _i(c, 2), _i(c, 3),
                                           _i(c, 4) != 0, _a(c, 1), _i(c, 5))
        else:
            raise Error("x_trees_weighted_sample: a CPU library draws a forest's rows over its cores, not by this operation")
        return _i(c, 1)
    if c.n_params == 5:
        if c.n_addrs < 1 or _i(c, 0) < 1 or _i(c, 1) < 1:
            raise Error("x_trees_weighted_sample: a bag draws rows of at least one, by weights")
        comptime if XTREES_DEVICE_OPS:
            var dsts = List[Int](capacity=c.n_addrs - 1)
            for u in range(1, c.n_addrs):  # small-loop(the members: one address each)
                dsts.append(_a(c, u))
            elem_dev.weighted_units_device(f64_ptr(_a(c, 0)), _i(c, 0), dsts, _i(c, 1), _i(c, 2), _i(c, 3), _i(c, 4) != 0)
        else:
            raise Error("x_trees_weighted_sample: a CPU library draws a bag's rows over its cores, not by this operation")
        return _i(c, 1)
    _addrs(c, 2, "x_trees_weighted_sample")
    var w_addr = _a(c, 0)
    var out_addr = _a(c, 1)
    _need(c, 4, "x_trees_weighted_sample")
    var n = _i(c, 0)
    if n <= 0:
        raise Error("x_trees_weighted_sample: n must be positive")
    var n_draw = _count(_i(c, 1), "x_trees_weighted_sample")
    comptime if XTREES_DEVICE_OPS:
        weighted_sample_device(f64_ptr(w_addr), n, i32_ptr(out_addr), n_draw, _i(c, 2), _i(c, 3))
    else:
        weighted_sample(f64_ptr(w_addr), n, i32_ptr(out_addr), n_draw, _i(c, 2), _i(c, 3))
    return n_draw


def gather_f32_run(c: XtCall) raises -> Int:
    """params = [n_src_rows, n_src_cols, n_rows, n_cols]."""
    _addrs(c, 4, "x_trees_gather_f32")
    var src = _a(c, 0)
    var rows = _a(c, 1)
    var cols = _a(c, 2)
    var dst = _a(c, 3)
    _need(c, 4, "x_trees_gather_f32")
    var n_rows = _count(_i(c, 2), "x_trees_gather_f32")
    var n_cols = _count(_i(c, 3), "x_trees_gather_f32")
    if n_rows * n_cols > 0:
        comptime if XTREES_DEVICE_OPS:
            gather_f32_device(f32_ptr(src), _i(c, 0), _i(c, 1), i32_ptr(rows), n_rows,
                              i32_ptr(cols), n_cols, f32_ptr(dst))
        else:
            gather_f32(f32_ptr(src), _i(c, 0), _i(c, 1), i32_ptr(rows), n_rows,
                       i32_ptr(cols), n_cols, f32_ptr(dst))
    return n_rows * n_cols


def gather_i32_run(c: XtCall) raises -> Int:
    """params = [n_src, n_rows]."""
    _addrs(c, 3, "x_trees_gather_i32")
    var src = _a(c, 0)
    var rows = _a(c, 1)
    var dst = _a(c, 2)
    _need(c, 2, "x_trees_gather_i32")
    var n_rows = _count(_i(c, 1), "x_trees_gather_i32")
    if n_rows > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.gather_i32_device(i32_ptr(src), _i(c, 0), i32_ptr(rows), n_rows, i32_ptr(dst))
        else:
            gather_i32(i32_ptr(src), _i(c, 0), i32_ptr(rows), n_rows, i32_ptr(dst))
    return n_rows


def accumulate_run(c: XtCall) raises -> Int:
    """acc (float64) += weight * x (float32); params = [n, weight]."""
    _addrs(c, 2, "x_trees_accumulate")
    var acc = _a(c, 0)
    var x = _a(c, 1)
    _need(c, 2, "x_trees_accumulate")
    var n = _count(_i(c, 0), "x_trees_accumulate")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.accumulate_device(f64_ptr(acc), f32_ptr(x), n, _f(c, 1))
        else:
            accumulate(f64_ptr(acc), f32_ptr(x), n, _f(c, 1))
    return n


def accumulate_cols_run(c: XtCall) raises -> Int:
    """acc (float64, n*k) += weight * x (float32, n*ks) into columns cols; params = [n, k, ks, weight]."""
    _addrs(c, 3, "x_trees_accumulate_cols")
    var acc = _a(c, 0)
    var x = _a(c, 1)
    var cols = _a(c, 2)
    _need(c, 4, "x_trees_accumulate_cols")
    var n = _count(_i(c, 0), "x_trees_accumulate_cols")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.accumulate_cols_device(f64_ptr(acc), f32_ptr(x), i32_ptr(cols), n,
                                            _i(c, 1), _i(c, 2), _f(c, 3))
        else:
            accumulate_cols(f64_ptr(acc), f32_ptr(x), i32_ptr(cols), n, _i(c, 1),
                            _i(c, 2), _f(c, 3))
    return n


def accumulate_rows_run(c: XtCall) raises -> Int:
    """acc (n x k float64) += x (m x k float64) at rows; params = [n, k, m]."""
    _addrs(c, 3, "x_trees_accumulate_rows")
    var acc = _a(c, 0)
    var x = _a(c, 1)
    var rows = _a(c, 2)
    _need(c, 3, "x_trees_accumulate_rows")
    var n = _count(_i(c, 0), "x_trees_accumulate_rows")
    var k = _count(_i(c, 1), "x_trees_accumulate_rows")
    var m = _count(_i(c, 2), "x_trees_accumulate_rows")
    if m * k > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.accumulate_rows_device(f64_ptr(acc), n, k, f64_ptr(x), i32_ptr(rows), m)
        else:
            accumulate_rows(f64_ptr(acc), n, k, f64_ptr(x), i32_ptr(rows), m)
    return m


def accumulate_onehot_run(c: XtCall) raises -> Int:
    """params = [n, k, on, off]."""
    _addrs(c, 2, "x_trees_accumulate_onehot")
    var acc = _a(c, 0)
    var codes = _a(c, 1)
    _need(c, 4, "x_trees_accumulate_onehot")
    var n = _count(_i(c, 0), "x_trees_accumulate_onehot")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.accumulate_onehot_device(f64_ptr(acc), i32_ptr(codes), n, _i(c, 1),
                                              _f(c, 2), _f(c, 3))
        else:
            accumulate_onehot(f64_ptr(acc), i32_ptr(codes), n, _i(c, 1), _f(c, 2), _f(c, 3))
    return n


def argmax_rows_run(c: XtCall) raises -> Int:
    """float64 x; params = [n, k]."""
    _addrs(c, 2, "x_trees_argmax_rows")
    var x = _a(c, 0)
    var res = _a(c, 1)
    _need(c, 2, "x_trees_argmax_rows")
    var n = _count(_i(c, 0), "x_trees_argmax_rows")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.argmax_rows_device(f64_ptr(x), n, _i(c, 1), i32_ptr(res))
        else:
            argmax_rows(f64_ptr(x), n, _i(c, 1), i32_ptr(res))
    return n


def scale_run(c: XtCall) raises -> Int:
    """x /= divisor; params = [n, divisor], the second's integer 1: an AdaBoost round's weights (`ops.boost_scale`)."""
    _addrs(c, 1, "x_trees_scale")
    var x = _a(c, 0)
    if c.n_params == 2 and _i(c, 1) == 1:
        var rows = _count(_i(c, 0), "x_trees_scale")
        if rows > 0:
            comptime if XTREES_DEVICE_OPS:
                elem_dev.boost_scale_device(f64_ptr(x), rows, _f(c, 1))
            else:
                boost_scale(f64_ptr(x), rows, _f(c, 1))
        return rows
    _need(c, 2, "x_trees_scale")
    var n = _count(_i(c, 0), "x_trees_scale")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.scale_f64_device(f64_ptr(x), n, _f(c, 1))
        else:
            scale_f64(f64_ptr(x), n, _f(c, 1))
    return n


def scale_to_f32_run(c: XtCall) raises -> Int:
    """res (float32) = x (float64) * factor; params = [n, factor]."""
    _addrs(c, 2, "x_trees_scale_to_f32")
    var x = _a(c, 0)
    var res = _a(c, 1)
    _need(c, 2, "x_trees_scale_to_f32")
    var n = _count(_i(c, 0), "x_trees_scale_to_f32")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.scale_to_f32_device(f64_ptr(x), n, _f(c, 1), f32_ptr(res))
        else:
            scale_to_f32(f64_ptr(x), n, _f(c, 1), f32_ptr(res))
    return n


def margin2_run(c: XtCall) raises -> Int:
    """Two-class vote rows (n x 2, float64) to the SAMME margin
    d = acc[2i+1] - acc[2i], one IEEE binary64 subtraction per row, the
    value the Python `v[2*i+1] - v[2*i]` computed. params = [n, mode]:
    mode 0 writes d (float64, n); mode 1 writes the int32 code
    `1 if d > 0 else 0` (a NaN gives 0, as `>` did); mode 2 writes the
    float64 pairs (-(d/2), d/2) (n x 2), the rows `predict_proba` softmaxes."""
    _addrs(c, 2, "x_trees_margin2")
    var acc = _a(c, 0)
    var dst = _a(c, 1)
    _need(c, 2, "x_trees_margin2")
    var n = _count(_i(c, 0), "x_trees_margin2")
    var mode = _i(c, 1)
    comptime if XTREES_DEVICE_OPS:
        elem_dev.margin2_device(f64_ptr(acc), n, mode, f64_ptr(dst), i32_ptr(dst))
    else:
        margin2(f64_ptr(acc), n, mode, f64_ptr(dst), i32_ptr(dst))
    return n


def put_f32_run(c: XtCall) raises -> Int:
    """dst[offset:offset+n] = src; params = [offset, n]."""
    _addrs(c, 2, "x_trees_put_f32")
    var dst = _a(c, 0)
    var src = _a(c, 1)
    _need(c, 2, "x_trees_put_f32")
    var n = _count(_i(c, 1), "x_trees_put_f32")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.put_f32_device(f32_ptr(dst), _count(_i(c, 0), "x_trees_put_f32"), f32_ptr(src), n)
        else:
            put_f32(f32_ptr(dst), _count(_i(c, 0), "x_trees_put_f32"), f32_ptr(src), n)
    return n


def softmax_rows_run(c: XtCall) raises -> Int:
    _addrs(c, 1, "x_trees_softmax_rows")
    var x = _a(c, 0)
    _need(c, 2, "x_trees_softmax_rows")
    var n = _count(_i(c, 0), "x_trees_softmax_rows")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.softmax_rows_device(f64_ptr(x), n, _i(c, 1))
        else:
            softmax_rows(f64_ptr(x), n, _i(c, 1))
    return n


def samme_step_run(c: XtCall) raises -> Int:
    """params = [n, n_classes, learning_rate, last]; stats = 4 float64."""
    _addrs(c, 4, "x_trees_samme_step")
    var w = _a(c, 0)
    var pred = _a(c, 1)
    var y = _a(c, 2)
    var stats = _a(c, 3)
    if c.n_params != 4 and c.n_params != 5:
        raise Error("x_trees_samme_step: expected 4 values plus optional tree-base metadata")
    var n = _i(c, 0)
    if n <= 0:
        raise Error("x_trees_samme_step: n must be positive")
    # T30 tree-base metadata (params[4]) is accepted and not read.
    # TOMBSTONE: MOJOLEARN_TREES_T30_ADABOOST (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at ec57bb3501.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_T30_ADABOOST.expdel2-46-trees.patch; record in docs/TOMBSTONES.md.
    comptime if XTREES_DEVICE_OPS:
        boost_dev.samme_step_device(f64_ptr(w), i32_ptr(pred), i32_ptr(y), n, _i(c, 1),
                                    _f(c, 2), _i(c, 3) != 0, f64_ptr(stats))
    else:
        samme_step(f64_ptr(w), i32_ptr(pred), i32_ptr(y), n, _i(c, 1),
                   _f(c, 2), _i(c, 3) != 0, f64_ptr(stats))
    return n


def r2_step_run(c: XtCall) raises -> Int:
    """params = [n, loss (0 linear, 1 square, 2 exponential), learning_rate, last]."""
    _addrs(c, 4, "x_trees_r2_step")
    var w = _a(c, 0)
    var pred = _a(c, 1)
    var y = _a(c, 2)
    var stats = _a(c, 3)
    if c.n_params != 4 and c.n_params != 5:
        raise Error("x_trees_r2_step: expected 4 values plus optional tree-base metadata")
    var n = _i(c, 0)
    if n <= 0:
        raise Error("x_trees_r2_step: n must be positive")
    # T30 tree-base metadata (params[4]) is accepted and not read.
    # TOMBSTONE: MOJOLEARN_TREES_T30_ADABOOST (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at ec57bb3501.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_T30_ADABOOST.expdel2-46-trees.patch; record in docs/TOMBSTONES.md.
    comptime if XTREES_DEVICE_OPS:
        boost_dev.r2_step_device(f64_ptr(w), f32_ptr(pred), f32_ptr(y), n, _i(c, 1),
                                 _f(c, 2), _i(c, 3) != 0, f64_ptr(stats))
    else:
        r2_step(f64_ptr(w), f32_ptr(pred), f32_ptr(y), n, _i(c, 1),
                _f(c, 2), _i(c, 3) != 0, f64_ptr(stats))
    return n


def weighted_median_run(c: XtCall) raises -> Int:
    """params = [n]; addresses [weights (float64, one an estimator), res, the n float32 predictions of estimator 0, of 1, ...]."""
    if c.n_addrs < 3:
        raise Error("x_trees_weighted_median: need at least one estimator")
    _need(c, 1, "x_trees_weighted_median")
    var weights = _a(c, 0)
    var res = _a(c, 1)
    var n = _count(_i(c, 0), "x_trees_weighted_median")
    var m = c.n_addrs - 2
    if n < 1:
        return n
    var preds = List[Int](capacity=m)
    for j in range(m):  # small-loop(the estimators: one address each)
        preds.append(_a(c, 2 + j))
    comptime if XTREES_DEVICE_OPS:
        boost_dev.weighted_median_device(preds, f64_ptr(weights), n, res)
    else:
        var block = List[Float32](unsafe_uninit_length=m * n)  # (every word copied below)
        var block_at = Int(block.unsafe_ptr())
        var preds_at = Int(preds.unsafe_ptr())
        for j in range(m):  # small-loop(the estimators: a null address is refused here, a task cannot raise)
            _ = f32_ptr(preds[j])

        def _row(j: Int) {imm block_at, imm preds_at, imm n}:
            var src_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=preds_at)[unsafe_offset=j]
            unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=block_at + 4 * j * n),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src_at),
                          count=n)

        tasks_over(_row, m, n)
        weighted_median(f32_ptr(block_at), f64_ptr(weights), n, m, f32_ptr(res))
        _ = len(block)  # read through its address above
        _ = len(preds)
    return n


def ada_vote_run(c: XtCall) raises -> Int:
    """XT_ADA_VOTE (xtrees/glue_abi.mojo): params = [n, k, finish, total, a_0, a_1, ...]; addresses [answer, codes_0, ...]."""
    var rounds = c.n_addrs - 1
    if rounds < 1 or c.n_params != 4 + rounds:
        raise Error("x_trees_ada_vote: a weight for each round's codes")
    var n = _count(_i(c, 0), "x_trees_ada_vote")
    var k = _i(c, 1)
    var finish = _i(c, 2)
    if k < 2 or finish < ADA_DECISION or finish > ADA_CODES:
        raise Error("x_trees_ada_vote: two classes or more, and a decision, probabilities or codes")
    var codes = List[Int](capacity=rounds)
    var weights = List[Float64](capacity=rounds)
    for i in range(rounds):  # small-loop(the rounds: an address and a weight each)
        codes.append(_a(c, 1 + i))
        weights.append(_f(c, 4 + i))
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.ada_vote_device(_a(c, 0), codes, weights, n, k, finish, _f(c, 3))
        else:
            ada_vote_host(_a(c, 0), codes, weights, n, k, finish, _f(c, 3))
    return n


def ada_vote_host(answer: Int, codes: List[Int], weights: List[Float64], n: Int, k: Int, finish: Int, total: Float64) raises:
    """`ada_vote_device` on the host column: the rows over the host's cores, each row's cells added in the rounds' order (the
    sums `accumulate_onehot` makes round after round), then the finishes of `xtrees/ops.mojo`."""
    var whole = k > 2 and finish != ADA_CODES  # (the block is the answer itself)
    var scratch = List[Float64](length=1 if whole else n * k, fill=0.0)
    var acc_at = answer if whole else Int(scratch.unsafe_ptr())
    var codes_at = Int(codes.unsafe_ptr())
    var weights_at = Int(weights.unsafe_ptr())
    var rounds = len(codes)
    var bad = List[Int32](length=n, fill=Int32(0))
    var bad_at = Int(bad.unsafe_ptr())
    var others = Float64(k - 1)
    var spread = whole and finish == ADA_PROBA
    _ = f64_ptr(acc_at)  # (null addresses are refused here: a task cannot raise)
    for r in range(rounds):  # small-loop(the rounds: one address each)
        _ = i32_ptr(codes[r])

    def _row(i: Int) {imm acc_at, imm codes_at, imm weights_at, imm rounds, imm bad_at, imm k, imm total, imm others, imm spread}:
        var acc = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=acc_at + 8 * i * k)
        for c in range(k):  # small-loop(one row's classes)
            acc[unsafe_offset=c] = 0.0
        for r in range(rounds):  # small-loop(one row's rounds)
            var a = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=weights_at)[unsafe_offset=r]
            var off = -a / others
            var round_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=codes_at)[unsafe_offset=r]
            var code = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=round_at)[unsafe_offset=i])
            if code < 0 or code >= k:
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=i] = Int32(1)
            for c in range(k):  # small-loop(one row's classes)
                acc[unsafe_offset=c] = acc[unsafe_offset=c] + (a if c == code else off)
        for c in range(k):  # small-loop(one row's classes)
            acc[unsafe_offset=c] = acc[unsafe_offset=c] / total
            if spread:
                acc[unsafe_offset=c] = acc[unsafe_offset=c] / others

    tasks_over(_row, n, 2 * rounds * k)
    for i in range(n):  # native data loop (one flag a row)
        if bad[i] != 0:
            raise Error("x_trees ada_vote: code out of range")
    if k == 2:
        margin2(f64_ptr(acc_at), n, 0 if finish == ADA_DECISION else (2 if finish == ADA_PROBA else 1), f64_ptr(answer), i32_ptr(answer))
    elif finish == ADA_CODES:
        argmax_rows(f64_ptr(acc_at), n, k, i32_ptr(answer))
    if finish == ADA_PROBA:
        softmax_rows(f64_ptr(answer), n, k)
    _ = len(scratch)  # read and written through their addresses above
    _ = len(codes)
    _ = len(weights)
    _ = len(bad)


def apply_run(c: XtCall) raises -> Int:
    """Leaf node per (row, tree) for trees [t0, t1); params = [n, d, t0, t1, untested]; x row-major float32. untested 1: x
    is read once for a value that is not finite and refused with one (APPLY_NOT_FINITE): a launch beside the walk's on a
    device, in the walk's own wait, a scan across the cores on the host column."""
    _addrs(c, 6, "x_trees_apply")
    var offsets = _a(c, 0)
    var colid = _a(c, 1)
    var quesval = _a(c, 2)
    var left = _a(c, 3)
    var x = _a(c, 4)
    var res = _a(c, 5)
    _need(c, 5, "x_trees_apply")
    var n = _count(_i(c, 0), "x_trees_apply")
    var t0 = _count(_i(c, 2), "x_trees_apply")
    var t1 = _i(c, 3)
    if t1 <= t0:
        raise Error("x_trees_apply: need t1 > t0")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            apply_trees_device(i32_ptr(offsets), i32_ptr(colid), f32_ptr(quesval),
                               i32_ptr(left), f32_ptr(x), n, _i(c, 1), t0, t1, i32_ptr(res), _i(c, 4) != 0)
        else:
            if _i(c, 4) != 0 and not host_all_finite_f32(f32_ptr(x), n * _i(c, 1)):
                raise Error(APPLY_NOT_FINITE)
            apply_trees(i32_ptr(offsets), i32_ptr(colid), f32_ptr(quesval),
                        i32_ptr(left), f32_ptr(x), n, _i(c, 1), t0, t1, i32_ptr(res))
    return n


def uniform_run(c: XtCall) raises -> Int:
    """params = [n, seed, stream]."""
    _addrs(c, 1, "x_trees_uniform")
    var res = _a(c, 0)
    _need(c, 3, "x_trees_uniform")
    var n = _count(_i(c, 0), "x_trees_uniform")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.uniform_device(f64_ptr(res), n, _i(c, 1), _i(c, 2))
        else:
            uniform(f64_ptr(res), n, _i(c, 1), _i(c, 2))
    return n


def ovo_vote_run(c: XtCall) raises -> Int:
    """XT_OVO_VOTE (audit w550-a7a): codes int32 and confidences (pairs x n, pair-major), res float64 n x k;
    params = [n, k, wide]: the confidences are float32, or float64 when `wide` is not 0. OneVsOneClassifier's vote, one
    body per row (xtrees/ops_device_elem.mojo `ovo_vote_row`)."""
    _addrs(c, 3, "x_trees_ovo_vote")
    _need(c, 3, "x_trees_ovo_vote")
    var n = _count(_i(c, 0), "x_trees_ovo_vote")
    var k = _count(_i(c, 1), "x_trees_ovo_vote")
    if n > 0 and k > 0 and _i(c, 2) != 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.ovo_vote_device(i32_ptr(_a(c, 0)), f64_ptr(_a(c, 1)), n, k, f64_ptr(_a(c, 2)))
        else:
            elem_dev.ovo_vote_host(i32_ptr(_a(c, 0)), f64_ptr(_a(c, 1)), n, k, f64_ptr(_a(c, 2)))
    elif n > 0 and k > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.ovo_vote_device(i32_ptr(_a(c, 0)), f32_ptr(_a(c, 1)), n, k, f64_ptr(_a(c, 2)))
        else:
            elem_dev.ovo_vote_host(i32_ptr(_a(c, 0)), f32_ptr(_a(c, 1)), n, k, f64_ptr(_a(c, 2)))
    return n


def ecoc_nearest_run(c: XtCall) raises -> Int:
    """XT_ECOC_NEAREST (audit w550-a7a): scores float64 n x m, book float64 k x m, res int32 n; params = [n, m, k].
    OutputCodeClassifier's nearest code row, one body per row (xtrees/ops_device_elem.mojo `ecoc_nearest_row`)."""
    _addrs(c, 3, "x_trees_ecoc_nearest")
    _need(c, 3, "x_trees_ecoc_nearest")
    var n = _count(_i(c, 0), "x_trees_ecoc_nearest")
    var m = _count(_i(c, 1), "x_trees_ecoc_nearest")
    var k = _count(_i(c, 2), "x_trees_ecoc_nearest")
    if n > 0 and k > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.ecoc_nearest_device(f64_ptr(_a(c, 0)), f64_ptr(_a(c, 1)), n, m, k, i32_ptr(_a(c, 2)))
        else:
            elem_dev.ecoc_nearest_host(f64_ptr(_a(c, 0)), f64_ptr(_a(c, 1)), n, m, k, i32_ptr(_a(c, 2)))
    return n


def threshold_codes_run(c: XtCall) raises -> Int:
    """XT_THRESHOLD_CODES (audit w550-a7a): addresses [scores (float64 n x width), thresholds (float64 count), res
    (int32 count x n, threshold-major)]; params = [n, count, neg, pos, strict, width, col] (strict 1: score >
    threshold, else >=; column `col` of each score row read in place). A threshold classifier's labels, every candidate
    threshold of a tuned threshold's fold in one call, and OneVsOneClassifier's two-class predict, one body per word
    (xtrees/ops_device_elem.mojo `threshold_row`)."""
    _addrs(c, 3, "x_trees_threshold_codes")
    _need(c, 7, "x_trees_threshold_codes")
    var n = _count(_i(c, 0), "x_trees_threshold_codes")
    var count = _count(_i(c, 1), "x_trees_threshold_codes")
    var width = _i(c, 5)
    var col = _i(c, 6)
    if width < 1 or col < 0 or col >= width:
        raise Error("x_trees_threshold_codes: column out of range")
    if n > 0 and count > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.threshold_codes_device(f64_ptr(_a(c, 0)), n, width, col, f64_ptr(_a(c, 1)), count, _i(c, 2),
                                            _i(c, 3), _i(c, 4), i32_ptr(_a(c, 2)))
        else:
            elem_dev.threshold_codes_host(f64_ptr(_a(c, 0)), n, width, col, f64_ptr(_a(c, 1)), count, _i(c, 2),
                                          _i(c, 3), _i(c, 4), i32_ptr(_a(c, 2)))
    return n


def onehot_leaves_csr_run(c: XtCall) raises -> Int:
    """XT_ONEHOT_LEAVES_CSR (lane w520-s4a): params = [n, n_trees, n_cols]; the one-hot leaf embedding as CSR
    (indices int32 n * n_trees, indptr int32 n + 1, data float32 n * n_trees) on the glue's device or the host
    column."""
    _addrs(c, 6, "x_trees_onehot_leaves_csr")
    _need(c, 3, "x_trees_onehot_leaves_csr")
    var n = _count(_i(c, 0), "x_trees_onehot_leaves_csr")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.onehot_leaves_csr_device(i32_ptr(_a(c, 0)), i32_ptr(_a(c, 1)), i32_ptr(_a(c, 2)), n, _i(c, 1),
                                              _i(c, 2), i32_ptr(_a(c, 3)), i32_ptr(_a(c, 4)), f32_ptr(_a(c, 5)))
        else:
            onehot_leaves_csr(i32_ptr(_a(c, 0)), i32_ptr(_a(c, 1)), i32_ptr(_a(c, 2)), n, _i(c, 1), _i(c, 2),
                              i32_ptr(_a(c, 3)), i32_ptr(_a(c, 4)), f32_ptr(_a(c, 5)))
    return n


def onehot_leaves_run(c: XtCall) raises -> Int:
    """params = [n, n_trees, n_cols]; res float64 n*n_cols, zeroed."""
    _addrs(c, 4, "x_trees_onehot_leaves")
    var nodes = _a(c, 0)
    var tree_base = _a(c, 1)
    var node_col = _a(c, 2)
    var res = _a(c, 3)
    _need(c, 3, "x_trees_onehot_leaves")
    var n = _count(_i(c, 0), "x_trees_onehot_leaves")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.onehot_leaves_device(i32_ptr(nodes), i32_ptr(tree_base), i32_ptr(node_col),
                                          n, _i(c, 1), _i(c, 2), f64_ptr(res))
        else:
            onehot_leaves(i32_ptr(nodes), i32_ptr(tree_base), i32_ptr(node_col), n,
                          _i(c, 1), _i(c, 2), f64_ptr(res))
    return n


def transpose_f32_run(c: XtCall) raises -> Int:
    """dst (d x n) = src (n x d) transposed; params = [n, d]."""
    _addrs(c, 2, "x_trees_transpose_f32")
    var src = _a(c, 0)
    var dst = _a(c, 1)
    _need(c, 2, "x_trees_transpose_f32")
    var n = _count(_i(c, 0), "x_trees_transpose_f32")
    var d = _count(_i(c, 1), "x_trees_transpose_f32")
    if n * d > 0:
        comptime if XTREES_DEVICE_OPS:
            transpose_f32_device(f32_ptr(src), n, d, f32_ptr(dst))
        else:
            transpose_f32(f32_ptr(src), n, d, f32_ptr(dst))
    return n * d


def transpose_f64_run(c: XtCall) raises -> Int:
    """dst (d x n) = src (n x d) transposed, float64 words; params = [n, d]."""
    _addrs(c, 2, "x_trees_transpose_f64")
    var src = _a(c, 0)
    var dst = _a(c, 1)
    _need(c, 2, "x_trees_transpose_f64")
    var n = _count(_i(c, 0), "x_trees_transpose_f64")
    var d = _count(_i(c, 1), "x_trees_transpose_f64")
    if n * d > 0:
        comptime if XTREES_DEVICE_OPS:
            transpose_f64_device(f64_ptr(src), n, d, f64_ptr(dst))
        else:
            transpose_f64(f64_ptr(src), n, d, f64_ptr(dst))
    return n * d


def bag_rows_run(c: XtCall) raises -> Int:
    """res (int32, n) <- the rows whose draw is below frac, ascending (none:
    the smallest draw's row); params = [n, seed, stream, frac]; returns the
    count."""
    _addrs(c, 1, "x_trees_bag_rows")
    var res = _a(c, 0)
    _need(c, 4, "x_trees_bag_rows")
    var n = _count(_i(c, 0), "x_trees_bag_rows")
    if n == 0:
        return 0
    comptime if XTREES_DEVICE_OPS:
        return bag_rows_device(i32_ptr(res), n, _i(c, 1), _i(c, 2), _f(c, 3))
    else:
        return bag_rows(i32_ptr(res), n, _i(c, 1), _i(c, 2), _f(c, 3))


def unseen_rows_run(c: XtCall) raises -> Int:
    """res (int32, n) <- the rows of [0, n) absent from rows (int32, m),
    ascending; params = [m, n]; returns the count."""
    _addrs(c, 2, "x_trees_unseen_rows")
    var rows = _a(c, 0)
    var res = _a(c, 1)
    _need(c, 2, "x_trees_unseen_rows")
    var m = _count(_i(c, 0), "x_trees_unseen_rows")
    var n = _count(_i(c, 1), "x_trees_unseen_rows")
    if n == 0:
        return 0
    var rp = i32_ptr(rows) if m > 0 else i32_ptr(res)
    comptime if XTREES_DEVICE_OPS:
        return unseen_rows_device(rp, m, n, i32_ptr(res))
    else:
        return unseen_rows(rp, m, n, i32_ptr(res))


def normalize_rows_run(c: XtCall) raises -> Int:
    """params = [n, k]."""
    _addrs(c, 1, "x_trees_normalize_rows")
    var x = _a(c, 0)
    _need(c, 2, "x_trees_normalize_rows")
    var n = _count(_i(c, 0), "x_trees_normalize_rows")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.normalize_rows_device(f64_ptr(x), n, _i(c, 1))
        else:
            normalize_rows(f64_ptr(x), n, _i(c, 1))
    return n


def scatter_run(c: XtCall) raises -> Int:
    """dst (float64, N x n_dst_cols)[rows[r], col0 + j] = src (float32, m x n_src_cols)[r, j];
    params = [n_dst_rows, n_dst_cols, m, c, col0]."""
    _addrs(c, 3, "x_trees_scatter")
    var dst = _a(c, 0)
    var src = _a(c, 1)
    var rows = _a(c, 2)
    _need(c, 5, "x_trees_scatter")
    var n_dst = _i(c, 0)
    var n_cols = _i(c, 1)
    var m = _count(_i(c, 2), "x_trees_scatter")
    var n_src_cols = _count(_i(c, 3), "x_trees_scatter")
    var col0 = _count(_i(c, 4), "x_trees_scatter")
    if col0 + n_src_cols > n_cols:
        raise Error("x_trees_scatter: columns out of range")
    var rp = i32_ptr(rows) if m > 0 else i32_ptr(1)
    comptime if XTREES_DEVICE_OPS:
        # the row refusal is the device's check kernel (lane cpu2-l5-trees)
        elem_dev.scatter_device(f64_ptr(dst), n_dst, n_cols, f32_ptr(src), m, n_src_cols, rp, col0)
    else:
        scatter_rows_check(rp, m, n_dst)
        if m * n_src_cols > 0:
            scatter(f64_ptr(dst), n_cols, f32_ptr(src), m, n_src_cols, rp, col0)
    return m * n_src_cols


def platt_fit_run(c: XtCall) raises -> Int:
    """params = [n]; y int32 0/1; ab float64[2]; an optional fourth address, n float64 row weights."""
    if c.n_addrs != 4:
        _addrs(c, 3, "x_trees_platt_fit")
    var f = _a(c, 0)
    var y = _a(c, 1)
    var ab = _a(c, 2)
    _need(c, 1, "x_trees_platt_fit")
    var n = _i(c, 0)
    if n < 1:
        raise Error("x_trees_platt_fit: no rows")
    var weighted = c.n_addrs == 4
    var w = f64_ptr(_a(c, 3) if weighted else f)  # (not read when there are none)
    comptime if XTREES_DEVICE_OPS:
        if weighted:
            boost_dev.platt_fit_device[True](f64_ptr(f), i32_ptr(y), w, n, f64_ptr(ab))
        else:
            boost_dev.platt_fit_device[False](f64_ptr(f), i32_ptr(y), w, n, f64_ptr(ab))
    else:
        if weighted:
            platt_fit[True](f64_ptr(f), i32_ptr(y), w, n, f64_ptr(ab))
        else:
            platt_fit[False](f64_ptr(f), i32_ptr(y), w, n, f64_ptr(ab))
    return n


def isotonic_fit_run(c: XtCall) raises -> Int:
    """params = [n]; kx, ky float64[n] receive the knots; returns their count; an optional fifth address, n float64 row
    weights."""
    if c.n_addrs != 5:
        _addrs(c, 4, "x_trees_isotonic_fit")
    var x = _a(c, 0)
    var y = _a(c, 1)
    var kx = _a(c, 2)
    var ky = _a(c, 3)
    _need(c, 1, "x_trees_isotonic_fit")
    var n = _i(c, 0)
    var weighted = c.n_addrs == 5
    var w = f64_ptr(_a(c, 4) if weighted else x)  # (not read when there are none)
    var m: Int
    comptime if XTREES_DEVICE_OPS:
        if weighted:
            m = boost_dev.isotonic_fit_device[True](f64_ptr(x), f64_ptr(y), w, n, f64_ptr(kx), f64_ptr(ky))
        else:
            m = boost_dev.isotonic_fit_device[False](f64_ptr(x), f64_ptr(y), w, n, f64_ptr(kx), f64_ptr(ky))
    else:
        if weighted:
            m = isotonic_fit[True](f64_ptr(x), f64_ptr(y), w, n, f64_ptr(kx), f64_ptr(ky))
        else:
            m = isotonic_fit[False](f64_ptr(x), f64_ptr(y), w, n, f64_ptr(kx), f64_ptr(ky))
    return m


def platt_apply_strided_run(c: XtCall) raises -> Int:
    """params = [n, A, B, f_len, f_stride, f_off, res_len, res_stride, res_off]."""
    _addrs(c, 2, "x_trees_platt_apply_strided")
    var f = _a(c, 0)
    var res = _a(c, 1)
    _need(c, 9, "x_trees_platt_apply_strided")
    var n = _count(_i(c, 0), "x_trees_platt_apply_strided")
    var fs = _i(c, 4)
    var fo = _i(c, 5)
    var rs = _i(c, 7)
    var ro = _i(c, 8)
    _strided(_i(c, 3), fs, fo, n, "x_trees_platt_apply_strided")
    _strided(_i(c, 6), rs, ro, n, "x_trees_platt_apply_strided")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            boost_dev.platt_apply_strided_device(f64_ptr(f).unsafe_offset(fo), fs, n, _f(c, 1), _f(c, 2),
                                                 f64_ptr(res).unsafe_offset(ro), rs)
        else:
            platt_apply_strided(f64_ptr(f).unsafe_offset(fo), fs, n, _f(c, 1), _f(c, 2), f64_ptr(res).unsafe_offset(ro), rs)
    return n


def isotonic_predict_strided_run(c: XtCall) raises -> Int:
    """params = [m, n, t_len, t_stride, t_off, res_len, res_stride, res_off]."""
    _addrs(c, 4, "x_trees_isotonic_predict_strided")
    var kx = _a(c, 0)
    var ky = _a(c, 1)
    var t = _a(c, 2)
    var res = _a(c, 3)
    _need(c, 8, "x_trees_isotonic_predict_strided")
    var m = _i(c, 0)
    if m < 1:
        raise Error("x_trees_isotonic_predict_strided: no knots")
    var n = _count(_i(c, 1), "x_trees_isotonic_predict_strided")
    var ts = _i(c, 3)
    var to = _i(c, 4)
    var rs = _i(c, 6)
    var ro = _i(c, 7)
    _strided(_i(c, 2), ts, to, n, "x_trees_isotonic_predict_strided")
    _strided(_i(c, 5), rs, ro, n, "x_trees_isotonic_predict_strided")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            boost_dev.isotonic_predict_strided_device(f64_ptr(kx), f64_ptr(ky), m,
                                                      f64_ptr(t).unsafe_offset(to), ts, n, f64_ptr(res).unsafe_offset(ro), rs)
        else:
            isotonic_predict_strided(f64_ptr(kx), f64_ptr(ky), m, f64_ptr(t).unsafe_offset(to), ts, n,
                                     f64_ptr(res).unsafe_offset(ro), rs)
    return n


def complement_pairs_run(c: XtCall) raises -> Int:
    """params = [n]: x (float64, n x 2)[i, 0] = 1 - x[i, 1]."""
    _addrs(c, 1, "x_trees_complement_pairs")
    var x = _a(c, 0)
    _need(c, 1, "x_trees_complement_pairs")
    var n = _count(_i(c, 0), "x_trees_complement_pairs")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.complement_pairs_device(f64_ptr(x), n)
        else:
            complement_pairs(f64_ptr(x), n)
    return n


def indicator_codes_run(c: XtCall) raises -> Int:
    """params = [n, cls]: out_i int32 0/1 per row (codes == cls); out_f (0: none) float64 1.0 / 0.0."""
    _addrs(c, 3, "x_trees_indicator_codes")
    var codes = _a(c, 0)
    var out_i = _a(c, 1)
    var out_f = _a(c, 2)
    _need(c, 2, "x_trees_indicator_codes")
    var n = _count(_i(c, 0), "x_trees_indicator_codes")
    var fa = out_f
    if n > 0:
        var pf = f64_ptr(fa) if fa != 0 else f64_ptr(out_i)
        comptime if XTREES_DEVICE_OPS:
            indicator_codes_device(i32_ptr(codes), n, _i(c, 1), i32_ptr(out_i), pf, fa != 0)
        else:
            indicator_codes(i32_ptr(codes), n, _i(c, 1), i32_ptr(out_i), pf, fa != 0)
    return n


def rows_any_unset_run(c: XtCall) raises -> Int:
    """eq: n * m uint8 equality flags (row-major, or column-major when
    params[2] != 0); out_i int32 (n): 1 when any flag of the row is 0, else
    0; params = [n, m, col_major] (lane ne2-b-members, N081:
    MultiOutputClassifier.score). Compares only."""
    _addrs(c, 2, "x_trees_rows_any_unset")
    var eq = _a(c, 0)
    var out_i = _a(c, 1)
    _need(c, 3, "x_trees_rows_any_unset")
    var n = _count(_i(c, 0), "x_trees_rows_any_unset")
    var m = _count(_i(c, 1), "x_trees_rows_any_unset")
    var col_major = _i(c, 2) != 0
    if n > 0:
        var e = eq
        if m > 0 and e == 0:
            raise Error("x_trees_rows_any_unset: null flag address")
        var flags = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=e)
        comptime if XTREES_DEVICE_OPS:
            rows_any_unset_device(flags, n, m, col_major, i32_ptr(out_i))
        else:
            rows_any_unset(flags, n, m, col_major, i32_ptr(out_i))
    return n


def binary_proba_run(c: XtCall) raises -> Int:
    """p float32 (n); res float64 (n x 2) = rows (1 - p, p), p widened
    exactly; params = [n] (lane apple-fast-py2mojo-trees)."""
    _addrs(c, 2, "x_trees_binary_proba")
    var p = _a(c, 0)
    var res = _a(c, 1)
    _need(c, 1, "x_trees_binary_proba")
    var n = _count(_i(c, 0), "x_trees_binary_proba")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            binary_proba_device(f32_ptr(p), n, f64_ptr(res))
        else:
            binary_proba(f32_ptr(p), n, f64_ptr(res))
    return n


def exact_sum_run(c: XtCall) raises -> Int:
    """params = [n, want_div]: res[0] = the exactly rounded sum of the float32
    x (`_portable_math.fsum`'s word), flags (int32, 8) = [NaN, +inf, -inf,
    negative finite, positive, 0, 0, 0]; want_div != 0: res holds n + 1
    float64 and res[1:] = x / sum when no entry is NaN, infinite or negative
    and one is positive (AdaBoost's normalized sample weights). The device on
    every GPU build, the host loop on the CPU column (xtrees/exact_sum.mojo;
    lane apple-fast-py2mojo-trees)."""
    _addrs(c, 3, "x_trees_exact_sum")
    var x = _a(c, 0)
    var res = _a(c, 1)
    var flags = _a(c, 2)
    _need(c, 2, "x_trees_exact_sum")
    var n = _count(_i(c, 0), "x_trees_exact_sum")
    if n > ES_MAX_ROWS:
        raise Error("x_trees_exact_sum: more than 2^30 entries")
    var want = _i(c, 1) != 0
    var xa = x
    var xp = f32_ptr(xa) if xa != 0 else f32_ptr(res)
    comptime if XTREES_DEVICE_OPS:
        exact_sum_device(xp, n, f64_ptr(res), i32_ptr(flags), want)
    else:
        exact_sum_host(xp, n, f64_ptr(res), i32_ptr(flags), want)
    return ES_FLAGS


def count_rows_run(c: XtCall) raises -> Int:
    """params = [n, m]: counts (int32, n) += 1 at each of the m rows (int32)
    (Bagging's out-of-bag member counts; xtrees/oob.mojo)."""
    _addrs(c, 2, "x_trees_count_rows")
    var counts = _a(c, 0)
    var rows = _a(c, 1)
    _need(c, 2, "x_trees_count_rows")
    var n = _count(_i(c, 0), "x_trees_count_rows")
    var m = _count(_i(c, 1), "x_trees_count_rows")
    if n > 0 and m > 0:
        comptime if XTREES_DEVICE_OPS:
            count_rows_device(i32_ptr(counts), n, i32_ptr(rows), m)
        else:
            count_rows_host(i32_ptr(counts), n, i32_ptr(rows), m)
    return m


def count_equal_run(c: XtCall) raises -> Int:
    """params = [n]: #{r : a[r] == b[r]} of two int32 vectors (xtrees/oob.mojo)."""
    _addrs(c, 2, "x_trees_count_equal")
    var a = _a(c, 0)
    var b = _a(c, 1)
    _need(c, 1, "x_trees_count_equal")
    var n = _count(_i(c, 0), "x_trees_count_equal")
    if n == 0:
        return 0
    comptime if XTREES_DEVICE_OPS:
        return count_equal_device(i32_ptr(a), i32_ptr(b), n)
    else:
        return count_equal_host(i32_ptr(a), i32_ptr(b), n)


def class_counts_run(c: XtCall) raises -> Int:
    """params = [n, k]: counts (int32, k) = the rows of each float32 class
    code (DART's multiclass init; lane apple-fast-py2mojo-trees)."""
    _addrs(c, 2, "x_trees_class_counts")
    var y = _a(c, 0)
    var counts = _a(c, 1)
    _need(c, 2, "x_trees_class_counts")
    var n = _count(_i(c, 0), "x_trees_class_counts")
    var k = _i(c, 1)
    if k < 1:
        raise Error("x_trees_class_counts: needs k >= 1")
    var ya = y
    var yp = f32_ptr(ya) if ya != 0 else f32_ptr(counts)
    comptime if XTREES_DEVICE_OPS:
        class_counts_device(yp, n, k, i32_ptr(counts))
    else:
        class_counts(yp, n, k, i32_ptr(counts))
    return k


def remap_cols_run(c: XtCall) raises -> Int:
    """params = [n_nodes, m]: in place colid[g] = cols[colid[g]] for a split
    node (a column-sampled DART tree back to X's columns)."""
    _addrs(c, 2, "x_trees_remap_cols")
    var colid = _a(c, 0)
    var cols = _a(c, 1)
    _need(c, 2, "x_trees_remap_cols")
    var nn = _count(_i(c, 0), "x_trees_remap_cols")
    var m = _count(_i(c, 1), "x_trees_remap_cols")
    if nn > 0:
        var ca = cols
        var cp = i32_ptr(ca) if ca != 0 else i32_ptr(colid)
        comptime if XTREES_DEVICE_OPS:
            remap_cols_device(i32_ptr(colid), nn, cp, m)
        else:
            remap_cols(i32_ptr(colid), nn, cp, m)
    return nn


def positive_codes_run(c: XtCall) raises -> Int:
    """params = [n]: codes (int32) = 1 where the float64 x > 0, else 0."""
    _addrs(c, 2, "x_trees_positive_codes")
    var x = _a(c, 0)
    var codes = _a(c, 1)
    _need(c, 1, "x_trees_positive_codes")
    var n = _count(_i(c, 0), "x_trees_positive_codes")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            positive_codes_device(f64_ptr(x), n, i32_ptr(codes))
        else:
            positive_codes(f64_ptr(x), n, i32_ptr(codes))
    return n


def leaf_numbering_run(c: XtCall) raises -> Int:
    """params = [n_nodes]: node_col (int32) = each leaf's output column in node
    order, -1 for a split node; returns the leaf count (RandomTreesEmbedding)."""
    _addrs(c, 2, "x_trees_leaf_numbering")
    var left = _a(c, 0)
    var node_col = _a(c, 1)
    _need(c, 1, "x_trees_leaf_numbering")
    var nn = _count(_i(c, 0), "x_trees_leaf_numbering")
    if nn == 0:
        return 0
    return leaf_numbering(i32_ptr(left), nn, i32_ptr(node_col))


def device_folds_run(c: XtCall) raises -> Int:
    """params = [n, n_splits, n_classes]: the cv folds on the device
    (xtrees/folds_device.mojo: the device on every GPU build, `ops.folds_serial`
    on the host column). n_classes > 0: StratifiedKFold over `codes` (int32, n, in
    [0, n_classes); on a GPU build a host address or THE FOLD X WORD of a hand-off
    slot, lane w1090e); 0: KFold, codes unread. counts (int32, n_splits + 1) =
    the fold sizes then the status word; rows (int32, n_splits * n): per fold
    i the rows outside it, ascending, then the rows inside it, ascending.
    Returns the status: 0, 1 (the Python refusal: n_splits above every class
    count) or 2 (a code outside [0, n_classes))."""
    _addrs(c, 3, "x_trees_device_folds")
    var codes = _a(c, 0)
    var rows = _a(c, 1)
    var counts = _a(c, 2)
    _need(c, 3, "x_trees_device_folds")
    var n = _count(_i(c, 0), "x_trees_device_folds")
    var n_splits = _i(c, 1)
    var k = _count(_i(c, 2), "x_trees_device_folds")
    if n_splits < 2:
        raise Error("x_trees_device_folds: n_splits must be >= 2")
    var status = 0
    # (audit w1090g: every reader of `codes` tests its kind before it reads: the rows and the counts are host words on
    # every column, and a slot's word for the codes is read on a GPU build alone. Three compares a fit's folds)
    if n > 0:
        if rows <= 0 or counts <= 0:
            raise Error("x_trees_device_folds: the fold rows and the fold sizes are written to host memory")
        comptime if XTREES_DEVICE_OPS:
            # (lane w1090e: `codes` as the caller gave it, a host address or the word of a hand-off slot)
            status = device_folds(codes, n, k, n_splits, i32_ptr(rows), i32_ptr(counts))
        else:
            if k > 0 and codes < 0:
                raise Error("x_trees_device_folds: class codes in a device slot were handed to a library with no device")
            status = host_folds(i32_ptr(codes), n, k, n_splits, i32_ptr(rows),
                                i32_ptr(counts))
    return status


def iota_i32_run(c: XtCall) raises -> Int:
    """out (int32, n)[i] = i; params = [n]; returns n (lane cpu2-l5-trees)."""
    _addrs(c, 1, "x_trees_iota_i32")
    var out_addr = _a(c, 0)
    _need(c, 1, "x_trees_iota_i32")
    var n = _count(_i(c, 0), "x_trees_iota_i32")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.iota_i32_device(i32_ptr(out_addr), n)
        else:
            iota_i32(i32_ptr(out_addr), n)
    return n


def fill_class_major_f64_run(c: XtCall) raises -> Int:
    """out (float64, K x n)[c * n + i] = inits (float64, K)[c], a word copy;
    params = [n, K]; returns K * n (lane cpu2-l5-trees)."""
    _addrs(c, 2, "x_trees_fill_class_major_f64")
    var inits_addr = _a(c, 0)
    var out_addr = _a(c, 1)
    _need(c, 2, "x_trees_fill_class_major_f64")
    var n = _count(_i(c, 0), "x_trees_fill_class_major_f64")
    var k = _count(_i(c, 1), "x_trees_fill_class_major_f64")
    if n * k > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.fill_class_major_f64_device(f64_ptr(inits_addr), n, k, f64_ptr(out_addr))
        else:
            fill_class_major_f64(f64_ptr(inits_addr), n, k, f64_ptr(out_addr))
    return n * k


def class_priors_run(c: XtCall) raises -> Int:
    """params = [n, k]: priors (float64, k) = log(max(1e-15, counts[c] / n)),
    the pinned binary64 log (`identical_log64`) of each class's share (DART's
    multiclass start; it was a Python list over the k counts)."""
    _addrs(c, 2, "x_trees_class_priors")
    var counts = _a(c, 0)
    var priors = _a(c, 1)
    _need(c, 2, "x_trees_class_priors")
    var n = _count(_i(c, 0), "x_trees_class_priors")
    var k = _i(c, 1)
    if k < 1 or n < 1:
        raise Error("x_trees_class_priors: needs n >= 1 and k >= 1")
    var cp = i32_ptr(counts)
    var op = f64_ptr(priors)
    class_priors(cp, op, n, k)
    return k


def accumulate_cols_many_run(c: XtCall) raises -> Int:
    """acc (float64, n*k) += weight_j * x_j (float32, n*ks_j) into columns
    cols_j for every member j in order (lane ne2-b-members, N083: a soft
    vote's members in one call). addresses = [acc, x_0, cols_0, x_1, cols_1,
    ...]; params = [n, k, ks_0, weight_0, ks_1, weight_1, ...]. The same
    per-member adds in the same order: the same bits."""
    if c.n_params < 2 or (c.n_params - 2) % 2 != 0:
        raise Error("x_trees_accumulate_cols_many: params must hold n, k, then (ks, weight) per member")
    var members = (c.n_params - 2) // 2
    _addrs(c, 1 + 2 * members, "x_trees_accumulate_cols_many")
    var n = _count(_i(c, 0), "x_trees_accumulate_cols_many")
    var k = _count(_i(c, 1), "x_trees_accumulate_cols_many")
    var xs = List[Int]()
    var cols = List[Int]()
    var widths = List[Int]()
    var weights = List[Float64]()
    for j in range(members):  # small-loop(one descriptor per ensemble member)
        xs.append(_a(c, 1 + 2 * j))
        cols.append(_a(c, 2 + 2 * j))
        widths.append(_count(_i(c, 2 + 2 * j), "x_trees_accumulate_cols_many"))
        weights.append(_f(c, 3 + 2 * j))
    if n <= 0:
        return n
    var acc = _a(c, 0)
    comptime if XTREES_DEVICE_OPS:
        elem_dev.accumulate_cols_many_device(f64_ptr(acc), xs, cols, widths, weights, n, k)
    else:
        for j in range(len(xs)):  # small-loop(one host accumulate per ensemble member)
            accumulate_cols(f64_ptr(acc), f32_ptr(xs[j]), i32_ptr(cols[j]), n, k, widths[j], weights[j])
    return n


def ovr_assemble_run(c: XtCall) raises -> Int:
    """OneVsRest's k > 2 prediction epilogue in one program
    (`xtrees/calibrated_apply.mojo`). addresses = [out, blk_0, blk_1, ...];
    params = [n, k, finish, bc_0, at_0, bc_1, at_1, ...]: finish 0 the
    float64 n x k scores into out, 1 those scores row-normalized, 2 their
    int32 row argmax into out; blk_j the member's float32 n x bc_j block and
    at_j its positive column (-1: zeros)."""
    if c.n_params < 3 or (c.n_params - 3) % 2 != 0:
        raise Error("x_trees_ovr_assemble: params must hold n, k, finish, then (bc, at) per member")
    var members = (c.n_params - 3) // 2
    _addrs(c, 1 + members, "x_trees_ovr_assemble")
    var n = _count(_i(c, 0), "x_trees_ovr_assemble")
    var k = _i(c, 1)
    var finish = _i(c, 2)
    if finish < 0 or finish > 2:
        raise Error("x_trees_ovr_assemble: unknown finish")
    var parsed = List[OvrColumn]()
    for j in range(members):  # driver-loop: over the members (one column each)
        var bc = _i(c, 3 + 2 * j)
        var at = _i(c, 4 + 2 * j)
        if at >= bc:
            raise Error("x_trees_ovr_assemble: column out of range")
        parsed.append(OvrColumn(_a(c, 1 + j), bc, at))
    var address = _a(c, 0)
    comptime if XTREES_DEVICE_OPS:
        ovr_assemble_device(parsed, n, k, finish, f64_ptr(address), i32_ptr(address))
    else:
        ovr_assemble_host(parsed, n, k, finish, f64_ptr(address), i32_ptr(address))
    return n


def calibrated_proba_run(c: XtCall) raises -> Int:
    """CalibratedClassifierCV's whole prediction epilogue in one program
    (`xtrees/calibrated_apply.mojo`): acc (float64, n x k) = the mean of the
    pairs' calibrated probabilities. addresses = [acc, then per pair: blk,
    cols, then per calibrator: kx, ky]; params = [n, k, pairs, then per pair:
    bc, at, ks, calibrators, then per calibrator: kind, a, b, m]. blk is the
    member's float32 n x bc scores, cols its int32[ks] class codes (k > 2),
    at its code-1 column (k == 2, bc > 1); kind 0 is sigmoid (a, b), 1
    isotonic (float64 knots kx, ky, m of them)."""
    if c.n_params < 3 or c.n_addrs < 1:
        raise Error("x_trees_calibrated_proba: params must hold n, k and the pair count")
    var n = _count(_i(c, 0), "x_trees_calibrated_proba")
    var k = _i(c, 1)
    if k < 2:
        raise Error("x_trees_calibrated_proba: k must be at least 2")
    var pairs = _count(_i(c, 2), "x_trees_calibrated_proba")
    var pi = 3
    var ai = 1
    var parsed = List[CalPair]()
    for p in range(pairs):  # driver-loop: over the (member, calibrators) pairs
        if pi + 4 > c.n_params or ai + 2 > c.n_addrs:
            raise Error("x_trees_calibrated_proba: truncated pair " + String(p))
        var blk = _a(c, ai)
        var cols = _a(c, ai + 1)
        ai += 2
        var bc = _i(c, pi)
        var at = _i(c, pi + 1)
        var ks = _i(c, pi + 2)
        var count = _count(_i(c, pi + 3), "x_trees_calibrated_proba")
        pi += 4
        var kinds = List[Int]()
        var a = List[Float64]()
        var b = List[Float64]()
        var kx = List[Int]()
        var ky = List[Int]()
        var m = List[Int]()
        for j in range(count):  # driver-loop: over the class columns (one calibrator each)
            if pi + 4 > c.n_params or ai + 2 > c.n_addrs:
                raise Error("x_trees_calibrated_proba: truncated calibrator " + String(j))
            kinds.append(_i(c, pi))
            a.append(_f(c, pi + 1))
            b.append(_f(c, pi + 2))
            m.append(_i(c, pi + 3))
            kx.append(_a(c, ai))
            ky.append(_a(c, ai + 1))
            pi += 4
            ai += 2
        # One calibrator for two classes; else one per calibrated column of the member's placed columns (k for
        # a member holding every class; fewer for one that lacks a class, lane mf-cal3b).
        if (k == 2 and len(kinds) != 1) or (k > 2 and (len(kinds) < 1 or len(kinds) > ks)):
            raise Error("x_trees_calibrated_proba: one calibrator per calibrated class column")
        parsed.append(CalPair(blk, bc, at, cols, ks, kinds^, a^, b^, kx^, ky^, m^))
    if pi != c.n_params or ai != c.n_addrs:
        raise Error("x_trees_calibrated_proba: trailing request words")
    var acc = _a(c, 0)
    comptime if XTREES_DEVICE_OPS:
        calibrated_proba_device(parsed, n, k, f64_ptr(acc))
    else:
        calibrated_proba_host(parsed, n, k, f64_ptr(acc))
    return n


# ---- The model-agnostic explainers' stages (lane bm-rest-shap, 2026-11-23). Moved verbatim from the Python
# entries `x_trees_<name>` of bindings/xtrees_api_pyapi_door.mojo (deleted there: their one caller, the
# KernelExplainer / PermutationExplainer door, now runs xtrees/agnostic_values_run.mojo, which reaches these
# through the glue entry). Same checks, same words, same host / device choice; the address order is the former
# entry's arguments with its `tables` tuple spread in place.


def _agn_ints(c: XtCall, n: Int, who: String) raises -> List[Int]:
    _need(c, n, who)
    var out = List[Int]()
    for i in range(n):  # driver-loop: over fixed call structure, small-loop(params words)
        out.append(_i(c, i))
    return out^


def kshap_schedule_run(c: XtCall) raises -> Int:
    """KernelExplainer's coalition schedule (shap `KernelExplainer.explain` over subset SIZES):
    addresses = [size_off Int64 M // 2 + 1, size_w float64 max(1, M // 2), cdf float64 max(1, M // 2),
    dst Int64 6]; params = [M, nsamples] with M > 1; dst = [m, nfixed, nfull, npaired, L, wrand_bits]. The sums
    run in index order (one fixed fold, the same on every column). Returns nfull."""
    _addrs(c, 4, "x_trees_kshap_schedule")
    _need(c, 2, "x_trees_kshap_schedule")
    var M = _i(c, 0)
    var nsamples = _count(_i(c, 1), "x_trees_kshap_schedule")
    if M < 2:
        raise Error("x_trees_kshap_schedule: needs M > 1")
    var off = _i64_ptr(_a(c, 0))
    var sw = f64_ptr(_a(c, 1))
    var cdf = f64_ptr(_a(c, 2))
    var res = _i64_ptr(_a(c, 3))
    return kshap_schedule(M, nsamples, off, sw, cdf, res)


def kshap_synth_run(c: XtCall) raises -> Int:
    """KernelExplainer's synthetic rows of a chunk: addresses = [x Float32 R x d, bg Float32 nb x d, size_off,
    size_w, cdf, syn Float32 (R m nb) x d]; params = [R, nb, d, nfixed, m, nfull, L, npaired, row0, seed,
    wrand_bits]."""
    _addrs(c, 6, "x_trees_kshap_synth")
    var p = _agn_ints(c, 11, "x_trees_kshap_synth")
    _kshap_check(p, "x_trees_kshap_synth")
    comptime if XTREES_DEVICE_OPS:
        agn_dev.kshap_synth(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), p[0], p[1], p[2], p[4],
                            p[3], p[5], p[7], p[6], p[9], p[8], UInt64(p[10]))
    else:
        agn_host.kshap_synth(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), p[0], p[1], p[2], p[4],
                             p[3], p[5], p[7], p[6], p[9], p[8], UInt64(p[10]))
    return p[0]


def kshap_solve_run(c: XtCall) raises -> Int:
    """KernelExplainer's values of a chunk: addresses = [out Float32 (R m nb) x k (the model on the synthetic
    rows), fx Float32 R x k (the model on the rows), fnull float64 k (linked), size_off, size_w, cdf, phi float64
    R x d x k]; params = [R, nb, d, nfixed, m, nfull, L, npaired, row0, seed, wrand_bits, k, link, l1 mode, l1 limit,
    l1 word] (the last three: xtrees/agnostic_l1.mojo, 0 for no feature selection)."""
    _addrs(c, 7, "x_trees_kshap_solve")
    var p = _agn_ints(c, 16, "x_trees_kshap_solve")
    _kshap_check(p, "x_trees_kshap_solve")
    if p[11] < 1:
        raise Error("x_trees_kshap_solve: needs outputs")
    comptime if XTREES_DEVICE_OPS:
        agn_dev.kshap_solve(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), _a(c, 6), p[0], p[1], p[2],
                            p[11], p[4], p[3], p[5], p[7], p[6], p[9], p[8], UInt64(p[10]), p[12] != 0,
                            p[13], p[14], p[15])
    else:
        agn_host.kshap_solve(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), _a(c, 6), p[0], p[1],
                             p[2], p[11], p[4], p[3], p[5], p[7], p[6], p[9], p[8], UInt64(p[10]), p[12] != 0,
                            p[13], p[14], p[15])
    return p[0]


def kshap_means_run(c: XtCall) raises -> Int:
    """MOJOLEARN_KSHAP_FAST_BATCH: a chunk's linked background means: addresses = [out, ey float64 R x m x k];
    params = [R, nb, m, k, link]. Refused in a build without the define (x_trees_fast_switches bit 8 is 0)."""
    _addrs(c, 2, "x_trees_kshap_means")
    var p = _agn_ints(c, 5, "x_trees_kshap_means")
    if p[0] < 0 or p[1] < 1 or p[2] < 0 or p[3] < 1:
        raise Error("x_trees_kshap_means: bad counts")
    comptime if agn_dev.KSHAP_FAST_BATCH:
        agn_dev.kshap_means(_a(c, 0), _a(c, 1), p[0], p[1], p[3], p[2], p[4] != 0)
    else:
        raise Error("x_trees_kshap_means: built without MOJOLEARN_KSHAP_FAST_BATCH")
    return p[0]


def kshap_solve_ey_run(c: XtCall) raises -> Int:
    """MOJOLEARN_KSHAP_FAST_BATCH: `x_trees_kshap_solve` from the rows' means (`x_trees_kshap_means`):
    addresses = [ey, fx, fnull, size_off, size_w, cdf, phi]; params as x_trees_kshap_solve's (nb is unused)."""
    _addrs(c, 7, "x_trees_kshap_solve_ey")
    var p = _agn_ints(c, 16, "x_trees_kshap_solve_ey")
    _kshap_check(p, "x_trees_kshap_solve_ey")
    if p[11] < 1:
        raise Error("x_trees_kshap_solve_ey: needs outputs")
    comptime if agn_dev.KSHAP_FAST_BATCH:
        agn_dev.kshap_solve_ey(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), _a(c, 6), p[0], p[2],
                               p[11], p[4], p[3], p[5], p[7], p[6], p[9], p[8], UInt64(p[10]), p[12] != 0,
                            p[13], p[14], p[15])
    else:
        raise Error("x_trees_kshap_solve_ey: built without MOJOLEARN_KSHAP_FAST_BATCH")
    return p[0]


def pshap_synth_run(c: XtCall) raises -> Int:
    """PermutationExplainer's synthetic rows of a chunk: addresses = [x, bg, syn Float32 (R np (2d + 1) nb) x d];
    params = [R, nb, d, np, row0, seed]."""
    _addrs(c, 3, "x_trees_pshap_synth")
    var p = _agn_ints(c, 6, "x_trees_pshap_synth")
    if p[0] < 0 or p[1] < 1 or p[2] < 1 or p[3] < 0 or p[4] < 0:
        raise Error("x_trees_pshap_synth: bad counts")
    comptime if XTREES_DEVICE_OPS:
        agn_dev.pshap_synth(_a(c, 0), _a(c, 1), _a(c, 2), p[0], p[1], p[2], p[3], p[5], p[4])
    else:
        agn_host.pshap_synth(_a(c, 0), _a(c, 1), _a(c, 2), p[0], p[1], p[2], p[3], p[5], p[4])
    return p[0]


def pshap_values_run(c: XtCall) raises -> Int:
    """PermutationExplainer's values of a chunk: addresses = [out Float32 (R np (2d + 1) nb) x k, phi float64
    R x d x k]; params = [R, nb, d, np, row0, seed, k]."""
    _addrs(c, 2, "x_trees_pshap_values")
    var p = _agn_ints(c, 7, "x_trees_pshap_values")
    if p[0] < 0 or p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 0 or p[6] < 1:
        raise Error("x_trees_pshap_values: bad counts")
    comptime if XTREES_DEVICE_OPS:
        agn_dev.pshap_values(_a(c, 0), _a(c, 1), p[0], p[1], p[2], p[6], p[3], p[5], p[4])
    else:
        agn_host.pshap_values(_a(c, 0), _a(c, 1), p[0], p[1], p[2], p[6], p[3], p[5], p[4])
    return p[0]


def pshap_dsynth_run(c: XtCall) raises -> Int:
    """MOJOLEARN_PSHAP_DELTA: the chunk's varying synthetic rows only (in full order) into syn (Float32, room for
    (R np (2d + 1) nb) x d), their count into tot (Int64 1): addresses = [x, bg, syn, tot]; params as
    x_trees_pshap_synth's. Refused when the FAST Apple default is inactive or _OFF is set."""
    _addrs(c, 4, "x_trees_pshap_dsynth")
    var p = _agn_ints(c, 6, "x_trees_pshap_dsynth")
    if p[0] < 0 or p[1] < 1 or p[2] < 1 or p[3] < 0 or p[4] < 0:
        raise Error("x_trees_pshap_dsynth: bad counts")
    comptime if agn_dev.PSHAP_DELTA:
        agn_dev.pshap_dsynth(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), p[0], p[1], p[2], p[3], p[5], p[4])
    else:
        raise Error("x_trees_pshap_dsynth: FAST Apple delta disabled (MOJOLEARN_PSHAP_DELTA_OFF)")
    return p[0]


def pshap_dvalues_run(c: XtCall) raises -> Int:
    """MOJOLEARN_PSHAP_DELTA: phi float64 R x d x k from out Float32 (rows x k, the model on x_trees_pshap_dsynth's
    rows): addresses = [x, bg, out, phi, tot]; params = [R, nb, d, np, row0, seed, k]."""
    _addrs(c, 5, "x_trees_pshap_dvalues")
    var p = _agn_ints(c, 7, "x_trees_pshap_dvalues")
    if p[0] < 0 or p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 0 or p[6] < 1:
        raise Error("x_trees_pshap_dvalues: bad counts")
    comptime if agn_dev.PSHAP_DELTA:
        agn_dev.pshap_dvalues(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), p[0], p[1], p[2], p[6], p[3], p[5],
                              p[4])
    else:
        raise Error("x_trees_pshap_dvalues: FAST Apple delta disabled (MOJOLEARN_PSHAP_DELTA_OFF)")
    return p[0]


def _linear_check(k: Int, link: Int, fits: Int, head: Int, labels: Int, who: String) raises:
    """The linear model's words (xtrees/glue_abi.mojo AGN_LINK_*, AGN_HEAD_*): `fits` scores a row, `head` making the k
    outputs of them, `labels` the label table's length. Once a chunk."""
    var held = k >= 1 and fits >= 1 and link >= 0 and link <= AGN_LINK_CONTRACT and labels >= 0
    if head == AGN_HEAD_NONE:
        held = held and k == fits
    elif head == AGN_HEAD_CLASS or head == AGN_HEAD_SIDE:
        held = held and k == 1 and labels >= max(fits, 2)
    else:
        held = held and head > 0 and head < AGN_HEAD_CLASS and k == (2 if fits == 1 else fits)
    if not held:
        raise Error(who + ": bad counts")


def pshap_values_linear_run(c: XtCall) raises -> Int:
    """MOJOLEARN_IDN_PSHAP_RESIDENT: a chunk of PermutationExplainer values over one of this library's linear
    models, the synthetic rows and the model on the device: addresses = [x Float32 R x d, bg Float32 nb x d,
    wb Float32 fits x (d + 1), phi float64 R x d x k, labels Float32]; params = [R, nb, d, np, row0, seed, k, link,
    fits, head, label count]. bg and wb: host words, or a slot of the hand-off store (core/fold_x_device.mojo)."""
    _addrs(c, 5, "x_trees_pshap_values_linear")
    var p = _agn_ints(c, 11, "x_trees_pshap_values_linear")
    if p[0] < 0 or p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 0:
        raise Error("x_trees_pshap_values_linear: bad counts")
    _linear_check(p[6], p[7], p[8], p[9], p[10], "x_trees_pshap_values_linear")
    comptime if XTREES_DEVICE_OPS and agn_dev.PSHAP_IDN_RESIDENT:
        agn_dev.pshap_values_linear(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), p[0], p[1], p[2], p[6], p[3], p[5],
                                    p[4], p[7], p[8], p[9], _a(c, 4), p[10])
    else:
        raise Error("x_trees_pshap_values_linear: built without MOJOLEARN_IDN_PSHAP_RESIDENT")
    return p[0]


def kshap_solve_linear_run(c: XtCall) raises -> Int:
    """MOJOLEARN_IDN_PSHAP_RESIDENT (lane vdf-explain): a chunk of KernelExplainer values over one of this library's
    linear models, masks, synthetic rows, the model, the means and the solve on the device: addresses = [x Float32
    R x d, bg Float32 nb x d, wb Float32 fits x (d + 1), fnull, size_off, size_w, cdf, phi, labels Float32]; params =
    x_trees_kshap_solve's 16 words, then the linear model's [link, fits, head, label count]. bg and wb as
    `pshap_values_linear_run`'s."""
    _addrs(c, 9, "x_trees_kshap_solve_linear")
    var p = _agn_ints(c, 20, "x_trees_kshap_solve_linear")
    _kshap_check(p, "x_trees_kshap_solve_linear")
    _linear_check(p[11], p[16], p[17], p[18], p[19], "x_trees_kshap_solve_linear")
    comptime if XTREES_DEVICE_OPS and agn_dev.PSHAP_IDN_RESIDENT:
        agn_dev.kshap_solve_linear(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), _a(c, 6), _a(c, 7),
                                   p[0], p[1], p[2], p[11], p[4], p[3], p[5], p[7], p[6], p[9], p[8], UInt64(p[10]),
                                   p[12] != 0, p[16], p[17], p[18], _a(c, 8), p[19], p[13], p[14], p[15])
    else:
        raise Error("x_trees_kshap_solve_linear: built without MOJOLEARN_IDN_PSHAP_RESIDENT")
    return p[0]


def import_shap_prepare_run(c: XtCall) raises -> Int:
    """ImportedTreeModel's exact TreeSHAP, prepared (lane typed-core-L8 wave 5b: the body of the former by-name
    export x_trees_import_shap_prepare, with its checks and words): addresses = [ev Float32 n_outputs (out), meta
    Int32 3 (out)]; params = [model handle, background address (0: the model file's node covers), nb, d, t0, t1 (the
    trees explained; t1 -1: every tree)]. Returns the explainer handle."""
    _addrs(c, 2, "x_trees_import_shap_prepare")
    var p = _agn_ints(c, 6, "x_trees_import_shap_prepare")
    if p[2] < 0 or p[3] < 0:
        raise Error("x_trees_import_shap_prepare: negative count")
    if p[2] >= (1 << 24) or p[3] < 1:
        raise Error("x_trees_import_shap_prepare: needs 0 <= background rows < 2^24 and features")
    var handle = 0
    comptime if XTREES_DEVICE_OPS:
        handle = imp_shap_dev_prepare(p[0], p[1], p[2], p[3], _a(c, 0), _a(c, 1), p[4], p[5])
    else:
        handle = imp_shap_host_prepare(p[0], p[1], p[2], p[3], _a(c, 0), _a(c, 1), p[4], p[5])
    return handle


def import_shap_contribs_run(c: XtCall) raises -> Int:
    """The contributions of an imported model (the body of the former x_trees_import_shap_contribs):
    addresses = [x Float32 n x d, dst Float32 in the model's own layout]; params = [explainer handle, n, slots,
    width, interactions 0 or 1, 1 for Saabas' approximation, 1 for an extra missing value, its float32 bits] (the
    export's checks of n, slots and the path width, in its words). Returns n.
    Lane cxc-catboost: two more addresses (a CatBoost model's category keys and their table info, as
    x_trees_import_predict takes them) and a ninth param (the keyed column count) when the rows carry keys."""
    var has_keys = c.n_addrs == 4
    _addrs(c, 4 if has_keys else 2, "x_trees_import_shap_contribs")
    var p = _agn_ints(c, 9 if has_keys else 8, "x_trees_import_shap_contribs")
    var missing = bitcast[DType.float32](UInt32(p[7]))
    var keys = _a(c, 2) if has_keys else 0
    var info = _a(c, 3) if has_keys else 0
    var keyed = p[8] if has_keys else 0
    if has_keys and (keys == 0 or info == 0 or keyed <= 0):
        raise Error("x_trees_import_shap_contribs: invalid category key buffers")
    var n = _api_count(p[1], "x_trees_tree_shap_cache_values")
    var slots = _api_count(p[2], "x_trees_tree_shap_cache_values")
    var width = p[3]
    if width < 8 or width > SHAP_MAX_PATH or (width & (width - 1)) != 0:
        raise Error("TreeSHAP cache path width must be 8, 16, ..., " + String(SHAP_MAX_PATH))
    comptime if XTREES_DEVICE_OPS:
        imp_shap_dev_contribs(p[0], _a(c, 0), _a(c, 1), n, slots, width, p[4] != 0, keys, info, keyed, p[5] != 0,
                              p[6] != 0, missing)
    else:
        imp_shap_host_contribs(p[0], _a(c, 0), _a(c, 1), n, slots, width, p[4] != 0, keys, info, keyed, p[5] != 0,
                               p[6] != 0, missing)
    return n


def import_shap_release_run(c: XtCall) raises -> Int:
    """The explainer's release (the body of the former x_trees_import_shap_release): params = [explainer handle]."""
    _addrs(c, 0, "x_trees_import_shap_release")
    var p = _agn_ints(c, 1, "x_trees_import_shap_release")
    comptime if XTREES_DEVICE_OPS:
        imp_shap_dev_release(p[0])
    else:
        imp_shap_host_release(p[0])
    return 0


# ImportedTreeModel's own stored texts and predict (lane typed-core-L9 wave 6). Its load and release are
# `import_load_run` / `import_release_run` below (XT_IMPORT_LOAD / XT_IMPORT_RELEASE, shared with TreeExplainer).


def import_texts_run(c: XtCall) raises -> Int:
    """ImportedTreeModel's stored texts (the bodies of the former x_trees_import_objective and
    x_trees_import_feature_names): addresses = [sizes Int 3 (out: objective bytes, names count, names bytes),
    objective UTF-8 (out, or 0), names UTF-8 back to back (out, or 0), names' byte lengths Int (out, or 0)];
    params = [handle, objective capacity, names byte capacity, names count capacity]. The sizes are always written;
    each text is copied only when its destination is given and holds it (a caller sizes from a first call).
    Lane cxb-catboost: a fifth address, when given, is the stored class labels' Int64 buffer (out, or 0) and a fifth
    param its capacity; then sizes is Int 4 and sizes[3] = the stored label count (0: the labels 0 .. n_classes - 1;
    -1: strings; -2: numbers of which one is not an integer, their float64 bits in the buffer), the labels copied when
    the buffer is given and holds them."""
    # lane cxc-catboost: seven addresses (and six params) add the labels as text: [5] their UTF-8 bytes back to back
    # (out, or 0), [6] their byte lengths Int (out, or 0), params[5] the bytes' capacity; then sizes is Int 5 and
    # sizes[4] the text bytes (0 unless sizes[3] is -1), the texts copied when both buffers are given and hold them
    var with_texts = c.n_addrs == 7
    var with_labels = c.n_addrs == 5 or with_texts
    var n_addrs = 7 if with_texts else (5 if with_labels else 4)
    _addrs(c, n_addrs, "x_trees_import_texts")
    var p = _agn_ints(c, 6 if with_texts else (5 if with_labels else 4), "x_trees_import_texts")
    var objective = String("")
    var names = List[String]()
    var labels = List[Int64]()
    var label_texts = List[String]()
    var labels_text = False
    comptime if XTREES_DEVICE_OPS:
        objective = imp_dev_objective(p[0])
        names = imp_dev_feature_names(p[0])
        if with_labels:
            labels = imp_dev_class_labels(p[0], labels_text)
        if with_texts:
            label_texts = imp_dev_class_label_texts(p[0])
    else:
        objective = imp_host_objective(p[0])
        names = imp_host_feature_names(p[0])
        if with_labels:
            labels = imp_host_class_labels(p[0], labels_text)
        if with_texts:
            label_texts = imp_host_class_label_texts(p[0])
    var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=_a(c, 0))
    sizes[unsafe_offset=0] = objective.byte_length()
    sizes[unsafe_offset=1] = len(names)
    sizes[unsafe_offset=2] = _copy_texts(names, _a(c, 2), _a(c, 3), p[2], p[3])
    if _a(c, 1) != 0 and objective.byte_length() <= p[1]:
        var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_a(c, 1))
        var src = objective.as_bytes()
        for j in range(len(src)):  # small-loop(the objective's bytes: once per load)
            dst[unsafe_offset=j] = src[j]
    if with_labels:
        # (labels that are text and still have words: numbers, the words their float64 bits)
        sizes[unsafe_offset=3] = (-2 if len(labels) > 0 else -1) if labels_text else len(labels)
        if _a(c, 4) != 0 and len(labels) <= p[4]:
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_a(c, 4))
            for i in range(len(labels)):  # small-loop(the stored class labels: once per load)
                dst[unsafe_offset=i] = labels[i]
    if with_texts:
        sizes[unsafe_offset=4] = _copy_texts(label_texts, _a(c, 5), _a(c, 6), p[5], p[4])
    return 0


def _copy_texts(texts: List[String], bytes_addr: Int, lens_addr: Int, bytes_cap: Int, count_cap: Int) -> Int:
    """The total UTF-8 bytes of `texts`; the texts copied back to back into bytes_addr with their byte lengths into
    lens_addr (Int) when both are given and hold them (lane cxd-catboost: the one body of the feature names' and the
    text class labels' copies, which were two)."""
    var total = 0
    for i in range(len(texts)):  # small-loop(a model's names or labels: once per load)
        total += texts[i].byte_length()
    if bytes_addr == 0 or lens_addr == 0 or total > bytes_cap or len(texts) > count_cap:
        return total
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bytes_addr)
    var lens = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=lens_addr)
    var at = 0
    for i in range(len(texts)):  # small-loop(a model's names or labels: once per load)
        var src = texts[i].as_bytes()
        lens[unsafe_offset=i] = len(src)
        for j in range(len(src)):  # small-loop(one text's bytes)
            dst[unsafe_offset=at + j] = src[j]
        at += len(src)
    return total


def import_predict_run(c: XtCall) raises -> Int:
    """ImportedTreeModel.predict (the body of the former x_trees_import_predict, with its checks and words):
    addresses = [x Float32 n x d, dst (Float32, or Int32 leaf ids)]; params = [handle, n, d, kind, t0, t1,
    missing_set 0 or 1, missing (read as a float)]. Returns n."""
    var has_keys = c.n_addrs == 4
    _addrs(c, 4 if has_keys else 2, "x_trees_import_predict")
    _need(c, 9 if has_keys else 8, "x_trees_import_predict")
    var keys = _a(c, 2) if has_keys else 0
    var info = _a(c, 3) if has_keys else 0
    var keyed = _i(c, 8) if has_keys else 0
    if has_keys and (keys == 0 or info == 0 or keyed <= 0 or keyed > _i(c, 2)):
        raise Error("x_trees_import_predict: invalid category key buffers")
    var n = _i(c, 1)
    var d = _i(c, 2)
    var missing = Float32(_f(c, 7))
    if n < 0 or d < 1:
        raise Error("x_trees_import_predict: needs n >= 0 rows and d >= 1 columns")
    comptime if XTREES_DEVICE_OPS:
        imp_dev_predict(_i(c, 0), _a(c, 0), _a(c, 1), n, d, _i(c, 3), _i(c, 4), _i(c, 5), missing, _i(c, 6) != 0,
                        keys, info, keyed)
    else:
        imp_host_predict(_i(c, 0), _a(c, 0), _a(c, 1), n, d, _i(c, 3), _i(c, 4), _i(c, 5), missing, _i(c, 6) != 0,
                        keys, info, keyed)
    return n


# ---- TreeExplainer (wave 6 lane L3e): the bodies of the former by-name exports of both x_trees bindings
# (bindings/_mojolearn_x_trees.mojo for the GPU column, bindings/_mojolearn_x_trees_host.mojo for the CPU column,
# bindings/xtrees_api_pyapi_door.mojo `spread_leaves_binding`), moved with their checks and words; the
# column choice is the build-time XTREES_DEVICE_OPS each binding's own body had. Addresses are the explainer
# door's buffers (alive across the call); every parameter is an integer.


def _shap_words(c: XtCall, n: Int, who: String) raises -> List[Int]:
    """The former bindings' `_shap_ints`: exactly n integer words, none negative, in their words."""
    if c.n_params != n:
        raise Error(who + ": params must hold " + String(n) + " values")
    var out = List[Int](capacity=n)
    for i in range(n):  # small-loop(params words)
        var v = _i(c, i)
        if v < 0:
            raise Error(who + ": negative count")
        out.append(v)
    return out^


def _shap_width_check(w: Int, who: String) raises:
    if w < 8 or w > SHAP_MAX_PATH or (w & (w - 1)) != 0:
        raise Error(who + ": path width must be 8, 16, ..., " + String(SHAP_MAX_PATH))


def _cache_words(c: XtCall, who: String) raises -> List[Int]:
    """The former `tree_shap_cache_values_args` over params [handle, n, slots, width] (the handle word first):
    n and slots non-negative, the path width a power of two in 8..SHAP_MAX_PATH, in its words. Returns [n, slots, width]."""
    _need(c, 4, who)
    var n = _api_count(_i(c, 1), who)
    var slots = _api_count(_i(c, 2), who)
    var width = _i(c, 3)
    if width < 8 or width > SHAP_MAX_PATH or (width & (width - 1)) != 0:
        raise Error("TreeSHAP cache path width must be 8, 16, ..., " + String(SHAP_MAX_PATH))
    var out: List[Int] = [n, slots, width]
    return out^


def _forest_of(c: XtCall) -> List[Int]:
    var forest: List[Int] = [_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4)]
    return forest^


def spread_leaves_run(c: XtCall) raises -> Int:
    """`x_trees_spread_leaves`: addresses = [vals float32 n_nodes, offs int32 n_trees + 1, dst float32 n_nodes x k];
    params = [n_nodes, n_trees, k]: dst row g = vals[g] in column (tree of g) mod k, zeros elsewhere."""
    _addrs(c, 3, "x_trees_spread_leaves")
    _need(c, 3, "x_trees_spread_leaves")
    var nn = _api_count(_i(c, 0), "x_trees_spread_leaves")
    var t = _api_count(_i(c, 1), "x_trees_spread_leaves")
    var k = _i(c, 2)
    if k < 1 or t < 1:
        raise Error("x_trees_spread_leaves: needs trees and k >= 1")
    if nn > 0:
        comptime if XTREES_DEVICE_OPS:
            spread_leaves_device(f32_ptr(_a(c, 0)), i32_ptr(_a(c, 1)), t, nn, k, f32_ptr(_a(c, 2)))
        else:
            spread_leaves(f32_ptr(_a(c, 0)), i32_ptr(_a(c, 1)), t, nn, k, f32_ptr(_a(c, 2)))
    return nn


def tree_shap_prepare_run(c: XtCall) raises -> Int:
    """`x_trees_tree_shap_prepare_retain` (GPU column) / `x_trees_tree_shap_prepare` (CPU column): addresses =
    [offsets, colid, quesval, left, leaves, tscale float32 per tree, bg float32 nb x d, cover int32 per node (out),
    ev float32 k (init in, expected value out), meta int32 3 (out)]; params = [nb, d, n_trees, k, n_nodes].
    Returns the retained cache handle (GPU column: the forest, cover and leaf table kept for
    XT_TREE_SHAP_CACHE_VALUES) or 0 (CPU column: XT_TREE_SHAP_VALUES reads the explainer's buffers), as the door
    found `x_trees_tree_shap_prepare_retain` registered on the GPU binding only. nb 0 (TreeExplainer made without
    background data): `cover` is IN, each node's training row count (shap's path-dependent covers), and is not
    counted; bg is not read."""
    _addrs(c, 10, "x_trees_tree_shap_prepare")
    var handle = 0
    comptime if XTREES_DEVICE_OPS:
        var p = _shap_words(c, 5, "x_trees_tree_shap_prepare_retain")
        if p[0] < 0 or p[0] >= (1 << 24) or p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 1:
            raise Error("x_trees_tree_shap_prepare_retain: needs 0 <= background rows < 2^24, features, trees, outputs, nodes")
        if p[0] == 0 and _a(c, 7) == 0:
            raise Error("x_trees_tree_shap_prepare_retain: no background rows and no given node covers")
        handle = shap_dev_prepare_retain(_forest_of(c), _a(c, 5), _a(c, 6), _a(c, 7), _a(c, 8), _a(c, 9), p[0],
                                              p[1], p[2], p[3], p[4])
    else:
        var p = _shap_words(c, 5, "x_trees_tree_shap_prepare")
        if p[0] < 0 or p[0] >= (1 << 24) or p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 1:
            raise Error("x_trees_tree_shap_prepare: needs 0 <= background rows < 2^24, features, trees, outputs, nodes")
        if p[0] == 0 and _a(c, 7) == 0:
            raise Error("x_trees_tree_shap_prepare: no background rows and no given node covers")
        shap_cpu_prepare(_forest_of(c), _a(c, 5), _a(c, 6), _a(c, 7), _a(c, 8), _a(c, 9), p[0], p[1], p[2],
                              p[3], p[4])
    return handle


def tree_shap_values_run(c: XtCall) raises -> Int:
    """`x_trees_tree_shap`: addresses = [offsets, colid, quesval, left, leaves, tscale, cover, x float32 n x d,
    phi float32 n x d x k (out)]; params = [n, d, n_trees, k, n_nodes, slots, width]. Returns n."""
    _addrs(c, 9, "x_trees_tree_shap")
    var p = _shap_words(c, 7, "x_trees_tree_shap")
    _shap_width_check(p[6], "x_trees_tree_shap")
    if p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 1:
        raise Error("x_trees_tree_shap: needs features, trees, outputs, nodes")
    if p[0] > 0:
        comptime if XTREES_DEVICE_OPS:
            shap_dev_values(_forest_of(c), _a(c, 5), _a(c, 6), _a(c, 7), _a(c, 8), p[0], p[1], p[2], p[3],
                                      p[4], p[5], p[6])
        else:
            shap_cpu_values(_forest_of(c), _a(c, 5), _a(c, 6), _a(c, 7), _a(c, 8), p[0], p[1], p[2], p[3],
                                      p[4], p[5], p[6])
    return p[0]


def tree_shap_interactions_run(c: XtCall) raises -> Int:
    """`x_trees_tree_shap_interactions`: XT_TREE_SHAP_VALUES' operands, dst float32 n x d x d x k (out)."""
    _addrs(c, 9, "x_trees_tree_shap_interactions")
    var p = _shap_words(c, 7, "x_trees_tree_shap_interactions")
    _shap_width_check(p[6], "x_trees_tree_shap_interactions")
    if p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 1:
        raise Error("x_trees_tree_shap_interactions: needs features, trees, outputs, nodes")
    if p[0] > 0:
        comptime if XTREES_DEVICE_OPS:
            shap_dev_interactions(_forest_of(c), _a(c, 5), _a(c, 6), _a(c, 7), _a(c, 8), p[0], p[1], p[2],
                                            p[3], p[4], p[5], p[6])
        else:
            shap_cpu_interactions(_forest_of(c), _a(c, 5), _a(c, 6), _a(c, 7), _a(c, 8), p[0], p[1], p[2],
                                            p[3], p[4], p[5], p[6])
    return p[0]


# The CPU column retains no TreeSHAP cache: its prepare returns handle 0 and the explainer door sends the cache
# operations only for a handle > 0 (bindings/trees_explainer_native_door.mojo). The host cache that answered a handle
# here (xtrees/shap_host.mojo `_HostShapCache`) had no `shap_cache_create` caller, so it was always empty and refused
# every handle with this text; deleted (lane TOOL3, wave 7b), the refusal kept word for word.
comptime _HOST_NO_SHAP_CACHE = "unknown or released TreeSHAP cache handle"


def tree_shap_cache_values_run(c: XtCall) raises -> Int:
    """`x_trees_tree_shap_cache_values`: addresses = [x, phi (out)]; params = [handle, n, slots, width]."""
    _addrs(c, 2, "x_trees_tree_shap_cache_values")
    var a = _cache_words(c, "x_trees_tree_shap_cache_values")
    if a[0] > 0:
        comptime if XTREES_DEVICE_OPS:
            shap_dev_cache_values(_i(c, 0), _a(c, 0), _a(c, 1), a[0], a[1], a[2])
        else:
            raise Error(_HOST_NO_SHAP_CACHE)
    return a[0]


def tree_shap_cache_interactions_run(c: XtCall) raises -> Int:
    """`x_trees_tree_shap_cache_interactions`: addresses = [x, dst (out)]; params = [handle, n, slots, width]."""
    _addrs(c, 2, "x_trees_tree_shap_cache_values")
    var a = _cache_words(c, "x_trees_tree_shap_cache_values")
    if a[0] > 0:
        comptime if XTREES_DEVICE_OPS:
            shap_dev_cache_interactions(_i(c, 0), _a(c, 0), _a(c, 1), a[0], a[1], a[2])
        else:
            raise Error(_HOST_NO_SHAP_CACHE)
    return a[0]


def tree_shap_cache_release_run(c: XtCall) raises -> Int:
    """`x_trees_tree_shap_cache_release`: params = [handle]."""
    _addrs(c, 0, "x_trees_tree_shap_cache_release")
    _need(c, 1, "x_trees_tree_shap_cache_release")
    comptime if XTREES_DEVICE_OPS:
        shap_dev_cache_release(_i(c, 0))
    else:
        raise Error(_HOST_NO_SHAP_CACHE)
    return 0


def import_shap_values_run(c: XtCall) raises -> Int:
    """`x_trees_import_shap_values`: addresses = [x, phi (out)]; params = [handle, n, slots, width]."""
    _addrs(c, 2, "x_trees_tree_shap_cache_values")
    var a = _cache_words(c, "x_trees_tree_shap_cache_values")
    comptime if XTREES_DEVICE_OPS:
        imp_shap_dev_values(_i(c, 0), _a(c, 0), _a(c, 1), a[0], a[1], a[2])
    else:
        imp_shap_host_values(_i(c, 0), _a(c, 0), _a(c, 1), a[0], a[1], a[2])
    return a[0]


def import_shap_interactions_run(c: XtCall) raises -> Int:
    """`x_trees_import_shap_interactions`: addresses = [x, dst (out)]; params = [handle, n, slots, width]."""
    _addrs(c, 2, "x_trees_tree_shap_cache_values")
    var a = _cache_words(c, "x_trees_tree_shap_cache_values")
    comptime if XTREES_DEVICE_OPS:
        imp_shap_dev_interactions(_i(c, 0), _a(c, 0), _a(c, 1), a[0], a[1], a[2])
    else:
        imp_shap_host_interactions(_i(c, 0), _a(c, 0), _a(c, 1), a[0], a[1], a[2])
    return a[0]


def import_flat_run(c: XtCall) raises -> Int:
    """XT_IMPORT_FLAT (xtrees/glue_abi.mojo): one of this library's flat forests kept as a loaded model is."""
    _addrs(c, 10, "x_trees_import_flat")
    var p = _agn_ints(c, 4, "x_trees_import_flat")
    if p[0] < 1 or p[1] < 1 or p[2] < 1 or p[3] < 1:
        raise Error("x_trees_import_flat: needs trees, nodes, outputs and features")
    var forest: List[Int] = [_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 9)]
    comptime if XTREES_DEVICE_OPS:
        return imp_dev_flat(forest, _a(c, 5), _a(c, 6), _a(c, 7), p[0], p[1], p[2], p[3], _a(c, 8))
    else:
        return imp_host_flat(forest, _a(c, 5), _a(c, 6), _a(c, 7), p[0], p[1], p[2], p[3], _a(c, 8))


def import_shap_background_run(c: XtCall) raises -> Int:
    """XT_IMPORT_SHAP_BACKGROUND (xtrees/glue_abi.mojo). Returns the rows kept."""
    _addrs(c, 2, "x_trees_import_shap_background")
    var p = _agn_ints(c, 4, "x_trees_import_shap_background")
    var scale = bitcast[DType.float32](UInt32(p[3]))
    comptime if XTREES_DEVICE_OPS:
        imp_shap_dev_background(p[0], _a(c, 0), p[1], p[2], scale, _a(c, 1))
    else:
        imp_shap_host_background(p[0], _a(c, 0), p[1], p[2], scale, _a(c, 1))
    return p[1]


def import_shap_explain_run(c: XtCall) raises -> Int:
    """XT_IMPORT_SHAP_EXPLAIN (xtrees/glue_abi.mojo). Returns n."""
    _addrs(c, 3, "x_trees_import_shap_explain")
    var p = _agn_ints(c, 9, "x_trees_import_shap_explain")
    _shap_width_check(p[3], "x_trees_import_shap_explain")
    if p[1] < 0 or p[2] < 0 or p[7] < 0:
        raise Error("x_trees_import_shap_explain: negative count")
    var x = _a(c, 0)
    var dst = _a(c, 1)
    if p[4] == SHAP_ALGORITHM_INTERVENTIONAL:
        var scale = bitcast[DType.float32](UInt32(p[6]))
        comptime if XTREES_DEVICE_OPS:
            imp_shap_dev_interventional(p[0], x, dst, p[1], p[2], p[3], p[5], scale, _a(c, 2), p[7], p[8] != 0)
        else:
            imp_shap_host_interventional(p[0], x, dst, p[1], p[2], p[3], p[5], scale, _a(c, 2), p[7], p[8] != 0)
    elif p[4] == SHAP_ALGORITHM_PAIRS:
        comptime if XTREES_DEVICE_OPS:
            imp_shap_dev_interactions(p[0], x, dst, p[1], p[2], p[3], p[7])
        else:
            imp_shap_host_interactions(p[0], x, dst, p[1], p[2], p[3], p[7])
    elif p[4] == SHAP_ALGORITHM_PATH or p[4] == SHAP_ALGORITHM_SAABAS:
        comptime if XTREES_DEVICE_OPS:
            imp_shap_dev_values(p[0], x, dst, p[1], p[2], p[3], p[4] == SHAP_ALGORITHM_SAABAS, p[7])
        else:
            imp_shap_host_values(p[0], x, dst, p[1], p[2], p[3], p[4] == SHAP_ALGORITHM_SAABAS, p[7])
    else:
        raise Error("x_trees_import_shap_explain: unknown algorithm")
    return p[1]


def import_shap_release_model_run(c: XtCall) raises -> Int:
    """`x_trees_import_shap_release_model`: params = [handle] (a GradientBoosting explainer, which owns its
    converted forest)."""
    _addrs(c, 0, "x_trees_import_shap_release_model")
    _need(c, 1, "x_trees_import_shap_release_model")
    comptime if XTREES_DEVICE_OPS:
        imp_shap_dev_release_model(_i(c, 0))
    else:
        imp_shap_host_release_model(_i(c, 0))
    return 0


def import_load_run(c: XtCall) raises -> Int:
    """`x_trees_import_load`: addresses = [source UTF-8 bytes, meta int32 IMP_META_WORDS (out)]; params =
    [source byte count, is_path 0 / 1, format code]. Returns the model handle."""
    _addrs(c, 2, "x_trees_import_load")
    _need(c, 3, "x_trees_import_load")
    var source = gbdt_string_at(_a(c, 0), _i(c, 0))
    var handle = 0
    comptime if XTREES_DEVICE_OPS:
        handle = imp_dev_load(source, _i(c, 1) != 0, _i(c, 2), _a(c, 1))
    else:
        handle = imp_host_load(source, _i(c, 1) != 0, _i(c, 2), _a(c, 1))
    return handle


def import_release_run(c: XtCall) raises -> Int:
    """`x_trees_import_release`: params = [handle]."""
    _addrs(c, 0, "x_trees_import_release")
    _need(c, 1, "x_trees_import_release")
    comptime if XTREES_DEVICE_OPS:
        imp_dev_release(_i(c, 0))
    else:
        imp_host_release(_i(c, 0))
    return 0


#: MOJOLEARN_IDN_SHAP_DEVICE_MODEL on an IDENTICAL GPU build (the provider's `_XT_AGN_DEVICE_MODEL`).
comptime XT_AGN_DEVICE_MODEL = XTREES_DEVICE_OPS and agn_dev.AGN_IDN_DEVICE_MODEL


def agn_model_load_run(c: XtCall) raises -> Int:
    """MOJOLEARN_IDN_SHAP_DEVICE_MODEL: uploads the explained flat forest and the background for one
    `shap_values` call: addresses = [offsets Int32 trees + 1, feature ids Int32 nodes, thresholds Float32 nodes,
    left children Int32 nodes, leaves Float32 nodes x k, bg Float32 nb x d]; params = [trees, nodes, k, d, nb,
    rf_input]. Refused in a build without the define."""
    _addrs(c, 6, "x_trees_agn_model_load")
    var p = _agn_ints(c, 6, "x_trees_agn_model_load")
    comptime if XT_AGN_DEVICE_MODEL:
        agn_dev.model_load(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), p[0], p[1], p[2], p[3], p[4],
                           p[5] != 0)
    else:
        raise Error("x_trees_agn_model_load: built without MOJOLEARN_IDN_SHAP_DEVICE_MODEL")
    return p[0]


def agn_model_release_run(c: XtCall) raises -> Int:
    """MOJOLEARN_IDN_SHAP_DEVICE_MODEL: frees the device forest and background (`x_trees_agn_model_load`).
    Nothing to free in a build without the define."""
    comptime if XT_AGN_DEVICE_MODEL:
        agn_dev.model_release()
    return 0


def kshap_solve_model_run(c: XtCall) raises -> Int:
    """MOJOLEARN_IDN_SHAP_DEVICE_MODEL: KernelExplainer's values of a chunk over the loaded forest without leaving
    the device: addresses = [x Float32 R x d, fx, fnull, size_off, size_w, cdf, phi]; params as
    x_trees_kshap_solve's (nb must be the loaded background's)."""
    _addrs(c, 7, "x_trees_kshap_solve_model")
    var p = _agn_ints(c, 16, "x_trees_kshap_solve_model")
    _kshap_check(p, "x_trees_kshap_solve_model")
    if p[11] < 1:
        raise Error("x_trees_kshap_solve_model: needs outputs")
    comptime if XT_AGN_DEVICE_MODEL:
        agn_dev.kshap_solve_model(_a(c, 0), _a(c, 1), _a(c, 2), _a(c, 3), _a(c, 4), _a(c, 5), _a(c, 6), p[0], p[1],
                                  p[2], p[11], p[4], p[3], p[5], p[7], p[6], p[9], p[8], UInt64(p[10]), p[12] != 0,
                            p[13], p[14], p[15])
    else:
        raise Error("x_trees_kshap_solve_model: built without MOJOLEARN_IDN_SHAP_DEVICE_MODEL")
    return p[0]


def pshap_values_model_run(c: XtCall) raises -> Int:
    """MOJOLEARN_IDN_SHAP_DEVICE_MODEL: PermutationExplainer's values of a chunk over the loaded forest without
    leaving the device: addresses = [x Float32 R x d, phi float64 R x d x k]; params as x_trees_pshap_values'."""
    _addrs(c, 2, "x_trees_pshap_values_model")
    var p = _agn_ints(c, 7, "x_trees_pshap_values_model")
    if p[0] < 0 or p[1] < 1 or p[2] < 1 or p[3] < 1 or p[4] < 0 or p[6] < 1:
        raise Error("x_trees_pshap_values_model: bad counts")
    comptime if XT_AGN_DEVICE_MODEL:
        agn_dev.pshap_values_model(_a(c, 0), _a(c, 1), p[0], p[1], p[2], p[6], p[3], p[5], p[4])
    else:
        raise Error("x_trees_pshap_values_model: built without MOJOLEARN_IDN_SHAP_DEVICE_MODEL")
    return p[0]


def agn_pool_release_run(c: XtCall) raises -> Int:
    """Frees the IDENTICAL explainers' pooled synthetic device buffer (xtrees/agnostic_device.mojo
    `pool_release`). Nothing to free on the host column."""
    comptime if XTREES_DEVICE_OPS:
        agn_dev.pool_release()
    return 0


def block_mean_run(c: XtCall) raises -> Int:
    """addresses = [y Float32 (m nb) x k, res float64 m x k]; params = [m, nb, k] (on the device in a GPU build,
    xtrees/agnostic_device.mojo; the same words)."""
    _addrs(c, 2, "x_trees_block_mean")
    _need(c, 3, "x_trees_block_mean")
    var m = _count(_i(c, 0), "x_trees_block_mean")
    var nb = _i(c, 1)
    if nb < 1:
        raise Error("x_trees_block_mean: nb must be >= 1")
    if m > 0:
        comptime if XTREES_DEVICE_OPS:
            agn_dev.bg_mean(_a(c, 0), _a(c, 1), m, nb, _count(_i(c, 2), "x_trees_block_mean"))
        else:
            agn_host.bg_mean(_a(c, 0), _a(c, 1), m, nb, _count(_i(c, 2), "x_trees_block_mean"))
    return m


def logit_run(c: XtCall) raises -> Int:
    """In place x = log(x / (1 - x)): addresses = [x float64 n]; params = [n]."""
    _addrs(c, 1, "x_trees_logit")
    _need(c, 1, "x_trees_logit")
    var n = _count(_i(c, 0), "x_trees_logit")
    if n > 0:
        comptime if XTREES_DEVICE_OPS:
            elem_dev.logit_device(f64_ptr(_a(c, 0)), n)
        else:
            logit(f64_ptr(_a(c, 0)), n)
    return n


def x_trees_glue_dispatch(op: Int, c: XtCall) raises -> Int:
    """One glue operation by its `XT_*` code (xtrees/glue_abi.mojo)."""
    if op == XT_ACCUMULATE:
        return accumulate_run(c)
    if op == XT_ACCUMULATE_COLS:
        return accumulate_cols_run(c)
    if op == XT_ACCUMULATE_ONEHOT:
        return accumulate_onehot_run(c)
    if op == XT_ACCUMULATE_ROWS:
        return accumulate_rows_run(c)
    if op == XT_APPLY:
        return apply_run(c)
    if op == XT_ARGMAX_ROWS:
        return argmax_rows_run(c)
    if op == XT_BAG_ROWS:
        return bag_rows_run(c)
    if op == XT_BINARY_PROBA:
        return binary_proba_run(c)
    if op == XT_CLASS_COUNTS:
        return class_counts_run(c)
    if op == XT_CLASS_PRIORS:
        return class_priors_run(c)
    if op == XT_COMPLEMENT_PAIRS:
        return complement_pairs_run(c)
    if op == XT_COUNT_EQUAL:
        return count_equal_run(c)
    if op == XT_COUNT_ROWS:
        return count_rows_run(c)
    if op == XT_DART_RESCALE:
        return dart_rescale_run(c)
    if op == XT_DART_THRESHOLDS:
        return dart_thresholds_run(c)
    if op == XT_DEVICE_FOLDS:
        return device_folds_run(c)
    if op == XT_EXACT_SUM:
        return exact_sum_run(c)
    if op == XT_FILL_CLASS_MAJOR_F64:
        return fill_class_major_f64_run(c)
    if op == XT_GATHER_F32:
        return gather_f32_run(c)
    if op == XT_GATHER_I32:
        return gather_i32_run(c)
    if op == XT_INDICATOR_CODES:
        return indicator_codes_run(c)
    if op == XT_IOTA_I32:
        return iota_i32_run(c)
    if op == XT_ISOTONIC_FIT:
        return isotonic_fit_run(c)
    if op == XT_ISOTONIC_PREDICT_STRIDED:
        return isotonic_predict_strided_run(c)
    if op == XT_LEAF_NUMBERING:
        return leaf_numbering_run(c)
    if op == XT_LOG64:
        return log64_run(c)
    if op == XT_MARGIN2:
        return margin2_run(c)
    if op == XT_NORMALIZE_ROWS:
        return normalize_rows_run(c)
    if op == XT_ONEHOT_LEAVES:
        return onehot_leaves_run(c)
    if op == XT_OOB_R2:
        return oob_r2_run(c)
    if op == XT_PLATT_APPLY_STRIDED:
        return platt_apply_strided_run(c)
    if op == XT_PLATT_FIT:
        return platt_fit_run(c)
    if op == XT_POSITIVE_CODES:
        return positive_codes_run(c)
    if op == XT_PUT_F32:
        return put_f32_run(c)
    if op == XT_R2_STEP:
        return r2_step_run(c)
    if op == XT_REMAP_COLS:
        return remap_cols_run(c)
    if op == XT_ROWS_ANY_UNSET:
        return rows_any_unset_run(c)
    if op == XT_SAMME_STEP:
        return samme_step_run(c)
    if op == XT_SAMPLE_INDICES:
        return sample_indices_run(c)
    if op == XT_SCALE:
        return scale_run(c)
    if op == XT_SCALE_TO_F32:
        return scale_to_f32_run(c)
    if op == XT_SCATTER:
        return scatter_run(c)
    if op == XT_SOFTMAX_ROWS:
        return softmax_rows_run(c)
    if op == XT_STACK_W64:
        return stack_w64_run(c)
    if op == XT_TRANSPOSE_F32:
        return transpose_f32_run(c)
    if op == XT_TRANSPOSE_F64:
        return transpose_f64_run(c)
    if op == XT_UNIFORM:
        return uniform_run(c)
    if op == XT_UNSEEN_ROWS:
        return unseen_rows_run(c)
    if op == XT_WEIGHTED_MEDIAN:
        return weighted_median_run(c)
    if op == XT_WEIGHTED_SAMPLE:
        return weighted_sample_run(c)
    if op == XT_ACCUMULATE_COLS_MANY:
        return accumulate_cols_many_run(c)
    if op == XT_OVR_ASSEMBLE:
        return ovr_assemble_run(c)
    if op == XT_CALIBRATED_PROBA:
        return calibrated_proba_run(c)
    if op == XT_KSHAP_SCHEDULE:
        return kshap_schedule_run(c)
    if op == XT_KSHAP_SYNTH:
        return kshap_synth_run(c)
    if op == XT_KSHAP_SOLVE:
        return kshap_solve_run(c)
    if op == XT_KSHAP_MEANS:
        return kshap_means_run(c)
    if op == XT_KSHAP_SOLVE_EY:
        return kshap_solve_ey_run(c)
    if op == XT_PSHAP_SYNTH:
        return pshap_synth_run(c)
    if op == XT_PSHAP_VALUES:
        return pshap_values_run(c)
    if op == XT_PSHAP_DSYNTH:
        return pshap_dsynth_run(c)
    if op == XT_PSHAP_DVALUES:
        return pshap_dvalues_run(c)
    if op == XT_PSHAP_VALUES_LINEAR:
        return pshap_values_linear_run(c)
    if op == XT_AGN_MODEL_LOAD:
        return agn_model_load_run(c)
    if op == XT_AGN_MODEL_RELEASE:
        return agn_model_release_run(c)
    if op == XT_KSHAP_SOLVE_MODEL:
        return kshap_solve_model_run(c)
    if op == XT_PSHAP_VALUES_MODEL:
        return pshap_values_model_run(c)
    if op == XT_AGN_POOL_RELEASE:
        return agn_pool_release_run(c)
    if op == XT_BLOCK_MEAN:
        return block_mean_run(c)
    if op == XT_LOGIT:
        return logit_run(c)
    if op == XT_KSHAP_SOLVE_LINEAR:
        return kshap_solve_linear_run(c)
    if op == XT_IMPORT_SHAP_PREPARE:
        return import_shap_prepare_run(c)
    if op == XT_IMPORT_SHAP_CONTRIBS:
        return import_shap_contribs_run(c)
    if op == XT_IMPORT_SHAP_RELEASE:
        return import_shap_release_run(c)
    if op == XT_SPREAD_LEAVES:
        return spread_leaves_run(c)
    if op == XT_TREE_SHAP_PREPARE:
        return tree_shap_prepare_run(c)
    if op == XT_TREE_SHAP_VALUES:
        return tree_shap_values_run(c)
    if op == XT_TREE_SHAP_INTERACTIONS:
        return tree_shap_interactions_run(c)
    if op == XT_TREE_SHAP_CACHE_VALUES:
        return tree_shap_cache_values_run(c)
    if op == XT_TREE_SHAP_CACHE_INTERACTIONS:
        return tree_shap_cache_interactions_run(c)
    if op == XT_TREE_SHAP_CACHE_RELEASE:
        return tree_shap_cache_release_run(c)
    if op == XT_IMPORT_SHAP_VALUES:
        return import_shap_values_run(c)
    if op == XT_IMPORT_SHAP_INTERACTIONS:
        return import_shap_interactions_run(c)
    if op == XT_IMPORT_SHAP_RELEASE_MODEL:
        return import_shap_release_model_run(c)
    if op == XT_IMPORT_LOAD:
        return import_load_run(c)
    if op == XT_IMPORT_RELEASE:
        return import_release_run(c)
    if op == XT_IMPORT_TEXTS:
        return import_texts_run(c)
    if op == XT_IMPORT_PREDICT:
        return import_predict_run(c)
    if op == XT_IMPORT_FLAT:
        return import_flat_run(c)
    if op == XT_IMPORT_SHAP_BACKGROUND:
        return import_shap_background_run(c)
    if op == XT_IMPORT_SHAP_EXPLAIN:
        return import_shap_explain_run(c)
    if op == XT_FAST_SWITCHES:
        return fast_switches_run(c)
    if op == XT_FOREST_AUXILIARY:
        return forest_auxiliary_run(c)
    if op == XT_FOREST_DECISION_PATH:
        return forest_decision_path_run(c)
    if op == XT_FOREST_LOG_PROBA:
        return forest_log_proba_run(c)
    if op == XT_ONEHOT_LEAVES_CSR:
        return onehot_leaves_csr_run(c)
    if op == XT_FOREST_ET_OOB:
        return forest_et_oob_run(c)
    if op == XT_OVO_VOTE:
        return ovo_vote_run(c)
    if op == XT_ECOC_NEAREST:
        return ecoc_nearest_run(c)
    if op == XT_THRESHOLD_CODES:
        return threshold_codes_run(c)
    if op == XT_FOREST_POISSON_SUMS:
        return forest_poisson_sums_run(c)
    if op == XT_ADA_VOTE:
        return ada_vote_run(c)
    raise Error("x_trees glue: unknown operation " + String(op))


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def x_trees_glue_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The x_trees glue entry (xtrees/glue_abi.mojo): addresses
    span aa[0:na], the parameter views pp[0:np] (int) and ff[0:nf] (float,
    nf == np). Writes the run's count to result; a refusal goes to sink.

    THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): the glue runs on contexts
    fixed at device 0 (xtrees/ops_device.mojo `_ctx`, shap_device.mojo and tree_import_device.mojo `_ctx`), so it
    holds the caller's record and device 0's around the body (it took none before: a tree member's plain hold, the
    caller's plan root, was all; TreeExplainer's unkeyed call held nothing). 0, nothing, in a host binary."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _x_trees_glue_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _x_trees_glue_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if operation < 0 or operation >= XT_OP_COUNT:
            raise Error("x_trees glue: unknown operation " + String(operation))
        if na < 0 or np < 0 or np != nf or not result:
            raise Error("x_trees glue: invalid request spans")
        if (na > 0 and not aa) or (np > 0 and (not pp or not ff)):
            raise Error("x_trees glue: null request span")
        var value = x_trees_glue_dispatch(operation, XtCall(aa, na, pp, ff, np, 0))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
