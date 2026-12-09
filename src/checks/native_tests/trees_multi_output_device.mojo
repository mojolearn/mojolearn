# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""The multi-output tree classifier on the device column equals the host column, bit for bit (lane
trees-multioutput, 2026-12-09; the host checks are trees_multi_output.mojo).

The device fit is the GPU image's `rf_multi_classifier_fit_forest` (ensemble/mojolearn_rf_multi_run.mojo: the codes
kept on the device and read by row index, `fit_forest` over the multi-output objective), on the same request the member builds; the host
fit is `trees_multi_fits.rf_fit_multi` (the host image's `_rf_multi_fit_forest`). The two forests' five arrays
(offsets, colid, quesval, left child, leaves) must be the same words: the cross-column contract for a new path.
Cases: the designed two-output stump (decision tree, depth 1), a two-output bootstrap forest on three and two
classes (sqrt features, depth 6), and its weighted decision tree. Also the identical-copies property on the device:
the two-output fit of one column twice equals the device's single-output fit of that column, tree for tree.

The cases share the one device and its queue, so they run in order (`check_cases_serial`).

    pixi run mojo run -I . checks/native_tests/trees_multi_output_device.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_config, column_major, Forest
from checks.native_tests.trees_multi_fits import rf_fit_multi, stump_x, stump_y, STUMP_N, STUMP_D
from core.entry_table import entry_ref_unresolved
from ensemble.forest_config_run import forest_request
from xtrees.trees_forest_run import ForestFit
from ensemble.instruments import StageTimes
from ensemble.mojolearn_rf_run import _rf_classifier_fit_forest
from ensemble.mojolearn_rf_multi_run import rf_multi_classifier_fit_forest
from ensemble.mojolearn_rf_impl import rf_flatten_trees

comptime N = 64
comptime D = 4
comptime DEVICE_CASES = 4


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


def device_case(unit: Int) raises:
    if unit == 0:
        _stump_case()
    elif unit == 1:
        _forest_case(False)
    elif unit == 2:
        _forest_case(True)
    else:
        _copies_case()


def test_trees_multi_output_device() raises:
    check_cases_serial("trees multi-output device", DEVICE_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
