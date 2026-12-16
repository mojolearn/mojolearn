# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device forest must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The multi-output tree classifier on the device column equals the host column, bit for bit (lane
trees-multioutput, 2026-12-09; the host checks are trees_multi_output.mojo).

The device fit is the GPU image's `rf_multi_classifier_fit_forest` (ensemble/mojolearn_rf_multi_run.mojo: the codes
kept on the device and read by row index, `fit_forest` over the multi-output objective), on the same request the member builds; the host
fit is `trees_multi_fits.rf_fit_multi` (the host image's `_rf_multi_fit_forest`). The two forests' five arrays
(offsets, colid, quesval, left child, leaves) must be the same words: the cross-column contract for a new path.
Cases: the designed two-output stump (decision tree, depth 1), a two-output bootstrap forest on three and two
classes (sqrt features, depth 6), and its weighted decision tree. Also the identical-copies property on the device:
the two-output fit of one column twice equals the device's single-output fit of that column, tree for tree.

Lane trees-multi2: the multi-output REGRESSOR (ensemble/mojolearn_rf_multi_run.mojo `rf_multi_regressor_fit_forest`)
equals the host column's (`trees_multi_fits.rf_fit_multi_reg`) on the designed two-target stump and on a weighted tree
of two targets of different scales; and the device's per-output argmax (XF_RESIDENT_LABELS with the output groups)
equals each output's first maximum of the host vote; and the multi-output ExtraTrees classifier (the ExtraTrees
builder's MULTI kernels) equals its host column on the binary stump and on a weighted two-output forest; and
(audit trees-multi2 B) on 17 binary outputs, a cell of 34 accumulators that takes the WIDE passes, unweighted and
weighted, each leaf's every output a distribution; and (audit trees-multi2 part 2) the multi-output ExtraTrees
regressor equals its host column on two targets of very different scales: squared error with bootstrap, with sample
weights, and Poisson.

The cases share the one device and its queue, so they run in order (`check_cases_serial`).

    pixi run mojo run -I . checks/native_tests/trees_multi_output_device.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_config, column_major, Forest, predict
from checks.native_tests.trees_multi_fits import (
    rf_fit_multi, rf_fit_multi_reg, stump_x, stump_y, stump_targets, STUMP_N, STUMP_D,
)
from ensemble.mojolearn_rf_multi_run import rf_multi_regressor_fit_forest
from ensemble.forest_inference_run import forest_prepare_gpu_native, forest_predict_resident_labels_gpu_native
from ensemble.forest_inference_model import resident_release
from core.entry_table import entry_ref_unresolved
from ensemble.forest_config_run import forest_request
from xtrees.trees_forest_run import ForestFit
from ensemble.instruments import StageTimes
from ensemble.mojolearn_rf_run import _rf_classifier_fit_forest
from ensemble.mojolearn_rf_multi_run import rf_multi_classifier_fit_forest
from ensemble.mojolearn_rf_impl import rf_flatten_trees
from checks.native_tests.trees_multi_et_fits import (
    et_stump_x, et_stump_y, et_config, same_et_forest, ET_STUMP_N, ET_STUMP_D,
)
from extratrees.estimator import (
    fit_extra_trees_classifier_device, fit_extra_trees_regressor_device_multi, ExtraTreesConfig,
)
from extratrees.host_estimator import fit_extra_trees_classifier_host_multi, fit_extra_trees_regressor_host_multi
from extratrees.impl.decisiontree.decisiontree import CRITERION_POISSON
from extratrees.mojolearn_trees_run import et_store_ctx

comptime N = 64
comptime D = 4
comptime DEVICE_CASES = 14


struct _Flat(Movable):
    var offsets: List[Int64]
    var colid: List[Int64]
    var quesval: List[Float64]
    var left: List[Int64]
    var leaves: List[Float64]

    def __init__(out self):
        self.offsets = List[Int64]()
        self.colid = List[Int64]()
        self.quesval = List[Float64]()
        self.left = List[Int64]()
        self.leaves = List[Float64]()


def _x() -> List[Float32]:
    var x = List[Float32](length=N * D, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging)
        for j in range(D):  # small-loop(the features of one row)
            x[i * D + j] = Float32((i * 37 + j * 11 + i * j) % 61) / Float32(61)
    return x^


def _two_outputs(x: List[Float32]) -> List[Int32]:
    """Rows x 2: output 0 three classes, output 1 two classes."""
    var y = List[Int32](length=N * 2, fill=Int32(0))
    for i in range(N):  # small-loop(fixture labels)
        var s = x[i * D] + Float32(0.5) * x[i * D + 1]
        y[i * 2] = Int32(0) if s < Float32(0.5) else (Int32(1) if s < Float32(0.9) else Int32(2))
        y[i * 2 + 1] = Int32(1) if x[i * D + 2] > x[i * D + 3] else Int32(0)
    return y^


def _device(s: RfSpec, x: List[Float32], n: Int, d: Int, codes: List[Int32], n_outputs: Int, stride: Int,
            weights: List[Float32]) raises -> _Flat:
    """The device fit (multi-output when `n_outputs` >= 2, else the single-output body), flattened."""
    var weighted = len(weights) > 0
    var staged = column_major(x, n, d) if weighted else x.copy()
    var fit = ForestFit(True, rowmajor_ok=not weighted, weights=Int(weights.unsafe_ptr()) if weighted else 0)
    var request = forest_request(rf_config(s), entry_ref_unresolved(), n, d, stride, Int(staged.unsafe_ptr()),
                                 Int(codes.unsafe_ptr()), fit, False)
    request.gil_free = True
    request.outputs = n_outputs if n_outputs > 1 else 0
    var bt = StageTimes.disabled()
    var flat = _Flat()
    if n_outputs > 1:
        if weighted:
            var forest = rf_multi_classifier_fit_forest[False](request, bt)
            rf_flatten_trees(forest.trees, flat.offsets, flat.colid, flat.quesval, flat.left, flat.leaves)
        else:
            var forest = rf_multi_classifier_fit_forest[True](request, bt)
            rf_flatten_trees(forest.trees, flat.offsets, flat.colid, flat.quesval, flat.left, flat.leaves)
    else:
        if weighted:
            var forest = _rf_classifier_fit_forest[False](request, bt)
            rf_flatten_trees(forest.trees, flat.offsets, flat.colid, flat.quesval, flat.left, flat.leaves)
        else:
            var forest = _rf_classifier_fit_forest[True](request, bt)
            rf_flatten_trees(forest.trees, flat.offsets, flat.colid, flat.quesval, flat.left, flat.leaves)
    _ = staged^
    _ = request^
    _ = codes
    _ = weights
    return flat^


def _same_as_host(label: String, dev: _Flat, host: Forest) raises:
    require(len(dev.offsets) == len(host.offsets) and len(dev.colid) == len(host.colid)
            and len(dev.leaves) == len(host.leaves), label + ": the device forest's shape differs from the host's")
    for t in range(len(host.offsets)):  # small-loop(the trees)
        require(Int(dev.offsets[t]) == Int(host.offsets[t]), label + ": tree " + String(t) + " offset differs")
    for j in range(len(host.colid)):  # small-loop(the nodes)
        require(Int(dev.colid[j]) == Int(host.colid[j]) and Int(dev.left[j]) == Int(host.left[j])
                and bitcast[DType.uint32](Float32(dev.quesval[j])) == bitcast[DType.uint32](host.quesval[j]),
                label + ": node " + String(j) + " splits differently on the device")
    for v in range(len(host.leaves)):  # small-loop(the leaf values)
        require(bitcast[DType.uint32](Float32(dev.leaves[v])) == bitcast[DType.uint32](host.leaves[v]),
                label + ": leaf value " + String(v) + " differs on the device")


def _stump_case() raises:
    var spec = RfSpec.decision_tree(True, 1)
    var x = stump_x()
    var y = stump_y()
    var dev = _device(spec, x, STUMP_N, STUMP_D, y, 2, 2, List[Float32]())
    var host = rf_fit_multi(spec, x, STUMP_N, STUMP_D, y, 2, 2, List[Float32]())
    _same_as_host(String("two-output stump"), dev, host)
    _ = x^
    _ = y^


def _forest_case(weighted: Bool) raises:
    var x = _x()
    var y = _two_outputs(x)
    var weights = List[Float32]()
    var spec: RfSpec
    if weighted:
        spec = RfSpec.decision_tree(True, 6)
        weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights)
            weights[i] = Float32(1 + (i * 7) % 3)
    else:
        spec = RfSpec(True, 5, 7)
        spec.max_depth = 6
    var dev = _device(spec, x, N, D, y, 2, 3, weights)
    var host = rf_fit_multi(spec, x, N, D, y, 2, 3, weights)
    _same_as_host(String("two-output weighted tree") if weighted else String("two-output forest"), dev, host)
    _ = x^
    _ = y^
    _ = weights^


def _copies_case() raises:
    var x = _x()
    var y = _two_outputs(x)
    var codes = List[Int32](length=N, fill=Int32(0))
    var copies = List[Int32](length=N * 2, fill=Int32(0))
    for i in range(N):  # small-loop(fixture staging: output 0 twice)
        codes[i] = y[i * 2]
        copies[i * 2] = y[i * 2]
        copies[i * 2 + 1] = y[i * 2]
    var spec = RfSpec(True, 5, 7)
    spec.max_depth = 6
    var single = _device(spec, x, N, D, codes, 1, 3, List[Float32]())
    var multi = _device(spec, x, N, D, copies, 2, 3, List[Float32]())
    require(len(multi.colid) == len(single.colid) and len(multi.leaves) == 2 * len(single.leaves),
            "device identical copies: the forests' shapes differ")
    for j in range(len(single.colid)):  # small-loop(the nodes)
        require(multi.colid[j] == single.colid[j] and multi.left[j] == single.left[j]
                and multi.quesval[j] == single.quesval[j], "device identical copies: node " + String(j)
                + " splits differently")
        for o in range(2):  # small-loop(the two copies)
            for c in range(3):  # small-loop(the classes)
                require(multi.leaves[j * 6 + o * 3 + c] == single.leaves[j * 3 + c], "device identical copies: node "
                        + String(j) + " leaf differs from the single-output leaf")
    _ = x^
    _ = y^
    _ = codes^
    _ = copies^


def _device_reg(s: RfSpec, x: List[Float32], n: Int, d: Int, targets: List[Float32], n_outputs: Int,
                weights: List[Float32]) raises -> _Flat:
    """The device multi-output REGRESSOR fit (lane trees-multi2: the GPU image's `rf_multi_regressor_fit_forest`,
    the multi-output regression objective with each output's scale beside the targets), flattened."""
    var weighted = len(weights) > 0
    var staged = column_major(x, n, d) if weighted else x.copy()
    var w_max = 0.0
    if weighted:
        for w in weights:  # small-loop(the largest weight, as the member's `_largest`)
            w_max = max(w_max, Float64(w))
    var fit = ForestFit(False, rowmajor_ok=not weighted, weights=Int(weights.unsafe_ptr()) if weighted else 0,
                        weight_max=w_max)
    var request = forest_request(rf_config(s), entry_ref_unresolved(), n, d, 0, Int(staged.unsafe_ptr()),
                                 Int(targets.unsafe_ptr()), fit, False)
    request.gil_free = True
    request.outputs = n_outputs
    var bt = StageTimes.disabled()
    var flat = _Flat()
    if weighted:
        var forest = rf_multi_regressor_fit_forest[False](request, bt)
        rf_flatten_trees(forest.trees, flat.offsets, flat.colid, flat.quesval, flat.left, flat.leaves)
    else:
        var forest = rf_multi_regressor_fit_forest[True](request, bt)
        rf_flatten_trees(forest.trees, flat.offsets, flat.colid, flat.quesval, flat.left, flat.leaves)
    _ = staged^
    _ = request^
    _ = targets
    _ = weights
    return flat^


def _reg_case(stump: Bool) raises:
    """Lane trees-multi2: the multi-output regressor on the device equals the host column bit for bit: the designed
    two-target stump (trees_multi_output_reg.mojo), and a weighted tree on two targets of different scales (each
    output's own fixed-point scale)."""
    if stump:
        var spec = RfSpec.decision_tree(False, 1)
        var x = stump_x()
        var y = stump_targets()
        var dev = _device_reg(spec, x, STUMP_N, STUMP_D, y, 2, List[Float32]())
        var host = rf_fit_multi_reg(spec, x, STUMP_N, STUMP_D, y, 2, List[Float32]())
        _same_as_host(String("two-target stump"), dev, host)
        _ = x^
        _ = y^
        return
    var x = _x()
    var y = List[Float32](length=N * 2, fill=Float32(0))
    var weights = List[Float32](length=N, fill=Float32(1))
    for i in range(N):  # small-loop(fixture targets and weights)
        y[i * 2] = x[i * D] + Float32(0.25) * x[i * D + 1]
        y[i * 2 + 1] = Float32(500) * x[i * D + 2] + Float32(40) * x[i * D + 3]
        weights[i] = Float32(1 + (i * 5) % 4)
    var spec = RfSpec.decision_tree(False, 6)
    var dev = _device_reg(spec, x, N, D, y, 2, weights)
    var host = rf_fit_multi_reg(spec, x, N, D, y, 2, weights)
    _same_as_host(String("two-target weighted tree"), dev, host)
    _ = x^
    _ = y^
    _ = weights^


def _argmax_groups_case() raises:
    """Lane trees-multi2 (audit trees-multioutput C): the device's per-output argmax of a multi-output classifier
    (XF_RESIDENT_LABELS with the output groups: `forest_predict_resident_labels_gpu_native` over the ordered resident
    snapshot) equals each output's first-max class of the host column's vote (`predict`, then the first maximum over
    each output's block)."""
    var x = _x()
    var y = _two_outputs(x)
    var spec = RfSpec(True, 5, 7)
    spec.max_depth = 6
    var f = rf_fit_multi(spec, x, N, D, y, 2, 3, List[Float32]())
    var votes = predict(f, x, N)
    var codes = List[Int32](length=N * 2, fill=Int32(-1))
    var handle = forest_prepare_gpu_native[True](f.model(), f.features, f.trees, f.outputs, 1)
    try:
        var wrote = forest_predict_resident_labels_gpu_native[True](handle, Int(x.unsafe_ptr()),
                                                                    Int(codes.unsafe_ptr()), N, D, f.outputs, 2)
        require(wrote == N, "device argmax by output: wrote " + String(wrote) + " rows")
    finally:
        resident_release[True](handle)
    for r in range(N):  # small-loop(the rows)
        for o in range(2):  # small-loop(the outputs)
            var best = 0
            for c in range(1, 3):  # small-loop(one output's classes)
                if votes[r * 6 + o * 3 + c] > votes[r * 6 + o * 3 + best]:
                    best = c
            require(Int(codes[r * 2 + o]) == best, "device argmax by output: row " + String(r) + " output "
                    + String(o) + " is " + String(Int(codes[r * 2 + o])) + ", the host vote's first maximum "
                    + String(best))
    _ = x^
    _ = y^
    _ = votes^
    _ = codes^


def _et_case(weighted: Bool) raises:
    """Lane trees-multi2: the multi-output ExtraTrees classifier on the device column (`fit_extra_trees_classifier_
    device` with the rows x outputs codes: the builder's MULTI score, finalize, candidate and leaf kernels) equals
    the host column's (`fit_extra_trees_classifier_host_multi`), word for word: the binary stump (one tree, depth 1)
    unweighted; a two-output Gini forest of three and two classes, bootstrapped, weighted (each output's weight
    units, the totals from output 0)."""
    var ctx = et_store_ctx()
    if weighted:
        var xr = _x()
        var x = column_major(xr, N, D)
        var y = _two_outputs(xr)
        var weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights, not all one, none zero)
            weights[i] = Float32(1 + (i * 7) % 3)
        var config = et_config(4, 6, False, True)
        var dev = fit_extra_trees_classifier_device(ctx, List[Float32](), List[Float32](), Int32(N), Int32(D),
                                                    Int32(6), config, x_addr=Int(x.unsafe_ptr()),
                                                    weights_addr=Int(weights.unsafe_ptr()),
                                                    codes_addr=Int(y.unsafe_ptr()), n_outputs=Int32(2),
                                                    stride=Int32(3))
        var host = fit_extra_trees_classifier_host_multi(x, y, Int32(N), Int32(D), Int32(2), Int32(3), config, 0,
                                                         weights.copy())
        same_et_forest(String("two-output ET forest (weighted)"), dev.forest, host.forest)
        _ = xr^
        _ = x^
        _ = y^
        _ = weights^
    else:
        var x = et_stump_x()
        var y = et_stump_y()
        var config = et_config(1, 1, False, False)
        var dev = fit_extra_trees_classifier_device(ctx, List[Float32](), List[Float32](), Int32(ET_STUMP_N),
                                                    Int32(ET_STUMP_D), Int32(4), config, x_addr=Int(x.unsafe_ptr()),
                                                    codes_addr=Int(y.unsafe_ptr()), n_outputs=Int32(2),
                                                    stride=Int32(2))
        var host = fit_extra_trees_classifier_host_multi(x, y, Int32(ET_STUMP_N), Int32(ET_STUMP_D), Int32(2),
                                                         Int32(2), config)
        same_et_forest(String("two-output ET stump"), dev.forest, host.forest)
        _ = x^
        _ = y^


comptime WIDE_OUTPUTS = 17


def _et_wide_case(weighted: Bool) raises:
    """Audit trees-multi2 B: a multi-output ExtraTrees cell WIDER than the score kernel's per-thread arrays (17 binary
    outputs: 34 accumulators, above DEVICE_MAX_ACC's 32), so the device takes the WIDE score pass (global atomic
    accumulators) and the WIDE leaf; it must equal the host column (whose cells are runtime lists) word for word,
    and every leaf's every output block must be a distribution (its values sum to one within float32 rounding)."""
    var ctx = et_store_ctx()
    var xr = _x()
    var x = column_major(xr, N, D)
    var y = List[Int32](length=N * WIDE_OUTPUTS, fill=Int32(0))
    for i in range(N):  # small-loop(fixture labels: each output a different threshold of a feature mix)
        for o in range(WIDE_OUTPUTS):  # small-loop(the outputs of one row)
            var s = xr[i * D + (o % D)] + Float32(0.25) * xr[i * D + ((o + 1) % D)]
            y[i * WIDE_OUTPUTS + o] = Int32(1) if s > Float32(0.3) + Float32(o) / Float32(40) else Int32(0)
    var weights = List[Float32]()
    if weighted:
        weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights, not all one, none zero)
            weights[i] = Float32(1 + (i * 5) % 4)
    var config = et_config(2, 6, False, not weighted)
    var k = WIDE_OUTPUTS * 2
    var dev = fit_extra_trees_classifier_device(ctx, List[Float32](), List[Float32](), Int32(N), Int32(D), Int32(k),
                                                config, x_addr=Int(x.unsafe_ptr()),
                                                weights_addr=Int(weights.unsafe_ptr()) if weighted else 0,
                                                codes_addr=Int(y.unsafe_ptr()), n_outputs=Int32(WIDE_OUTPUTS),
                                                stride=Int32(2))
    var host = fit_extra_trees_classifier_host_multi(x, y, Int32(N), Int32(D), Int32(WIDE_OUTPUTS), Int32(2), config,
                                                     0, weights.copy())
    same_et_forest(String("17-output ET forest (wide cells") + (", weighted)" if weighted else ")"), dev.forest,
                   host.forest)
    for t in range(len(host.forest.trees)):  # small-loop(the trees)
        ref tree = host.forest.trees[t]
        var nodes = len(tree.vector_leaf) // k
        for j in range(nodes):  # small-loop(the nodes)
            var filled = False
            for v in range(k):  # small-loop(one node's values)
                if tree.vector_leaf[j * k + v] != Float32(0):
                    filled = True
            if not filled:
                continue  # an internal node's values are zero
            for o in range(WIDE_OUTPUTS):  # small-loop(the outputs of one leaf)
                var total = tree.vector_leaf[j * k + o * 2] + tree.vector_leaf[j * k + o * 2 + 1]
                require(abs(total - Float32(1)) <= Float32(1.0e-6), "17-output ET forest: tree " + String(t)
                        + " leaf " + String(j) + " output " + String(o) + " sums to " + String(total))
    _ = xr^
    _ = x^
    _ = y^
    _ = weights^


def _etr_case(which: Int) raises:
    """Audit trees-multi2 part 2: the multi-output ExtraTrees REGRESSOR on the device column
    (`fit_extra_trees_regressor_device_multi`: the targets quantized at their own scales on the device, the MULTI
    regression score / finalize / candidate passes and the per-target leaf) equals the host column's
    (`fit_extra_trees_regressor_host_multi`) word for word, on two positive targets of very different scales:
    `which` 0 squared error with bootstrap, 1 squared error with sample weights (no bootstrap), 2 Poisson."""
    var ctx = et_store_ctx()
    var xr = _x()
    var x = column_major(xr, N, D)
    var y = List[Float32](length=N * 2, fill=Float32(0))
    for i in range(N):  # small-loop(fixture targets: tenths and hundreds)
        y[i * 2] = Float32(0.25) + Float32((i * 37) % 101) / Float32(97)
        y[i * 2 + 1] = Float32(100) + Float32((i * 13) % 29) * Float32(7.5)
    var weights = List[Float32]()
    if which == 1:
        weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights, not all one, none zero)
            weights[i] = Float32(1 + (i * 7) % 3)
    var config = ExtraTreesConfig().for_regression()
    config.n_estimators = Int32(3)
    config.max_depth = Int32(5)
    config.bootstrap = which == 0
    config.random_state = UInt64(7)
    if which == 2:
        config.criterion = CRITERION_POISSON
    var dev = fit_extra_trees_regressor_device_multi(ctx, List[Float32](), Int(y.unsafe_ptr()), Int32(N), Int32(D),
                                                     Int32(2), config, x_addr=Int(x.unsafe_ptr()),
                                                     weights_addr=Int(weights.unsafe_ptr()) if which == 1 else 0)
    var host = fit_extra_trees_regressor_host_multi(x, y, Int32(N), Int32(D), Int32(2), config, 0, weights.copy())
    same_et_forest(String("two-target ET regressor (case ") + String(which) + ")", dev.forest, host.forest)
    _ = xr^
    _ = x^
    _ = y^
    _ = weights^


def device_case(unit: Int) raises:
    if unit == 0:
        _stump_case()
    elif unit == 1:
        _forest_case(False)
    elif unit == 2:
        _forest_case(True)
    elif unit == 3:
        _copies_case()
    elif unit == 4:
        _reg_case(True)
    elif unit == 5:
        _reg_case(False)
    elif unit == 6:
        _argmax_groups_case()
    elif unit == 7:
        _et_case(False)
    elif unit == 8:
        _et_case(True)
    elif unit == 9:
        _et_wide_case(False)
    elif unit == 10:
        _et_wide_case(True)
    else:
        _etr_case(unit - 11)


def test_trees_multi_output_device() raises:
    check_cases_serial("trees multi-output device", DEVICE_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
