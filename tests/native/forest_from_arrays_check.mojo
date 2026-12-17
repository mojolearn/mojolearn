# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""<Class>.from_arrays: a forest made from its model arrays on the library's own device, through the C functions. It
replaces the deleted HostForest (one name per feature; `device=` picks where it runs, and HostForest ran on the CPU
whatever its `device` said).

One stump in the flat forest layout (xtrees/ops.mojo `apply_trees`: a node is a leaf iff left == -1, its children
left and left + 1, x[colid] <= quesval goes left), worked out by hand:
  - RandomForestRegressor.from_arrays and ExtraTreesRegressor.from_arrays, leaves [1.5, 1.0, 2.0]: x0 <= 0.5 predicts
    1.0, else 2.0 (rows x0 = 0.0, 0.5, 0.75, 3.0 give 1.0, 1.0, 2.0, 2.0);
  - RandomForestClassifier.from_arrays and ExtraTreesClassifier.from_arrays, two outputs a node (classes 0 and 1), leaves
    [0.5, 0.5 | 1.0, 0.0 | 0.0, 1.0]: predict_proba (1, 0) for x0 <= 0.5, else (0, 1);
  - n_trees is 1 and model_sha256 is 64 hex digits, the same for the same arrays made twice, another for other leaves;
  - DEVICE IS OBEYED: on the CPU column, from_arrays(device='gpu') is refused in the route's words.

Planted faults this catches: a loader that drops the classes' labels (the probabilities' columns), one that writes the
leaves of one output only (the classifier rows), one that records `device` and routes on the CPU anyway (the
device='gpu' construction on the CPU column is not refused), and a model_sha256 that ignores the leaves (two models with
other leaves share it).

Light fixture: 4 rows x 3 features; nothing to split across cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.member_schema_types import SchemaValue
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from mojo_api.member import named_array, named_int, named_text
from mojo_api.estimators_generated import (
    RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, ExtraTreesClassifier,
)

comptime _ROWS = 4
comptime _COLS = 3


def _x() -> List[Float32]:
    var x: List[Float32] = [0.0, 9.0, 9.0, 0.5, 9.0, 9.0, 0.75, 9.0, 9.0, 3.0, 9.0, 9.0]
    return x^


def _keys_values(leaves: List[Float64], outputs: Int, classifier: Bool, device: String,
                 mut keys: List[String], mut values: List[SchemaValue]):
    var offsets: List[Float64] = [0.0, 3.0]
    var colid: List[Float64] = [0.0, 0.0, 0.0]
    var quesval: List[Float64] = [0.5, 0.0, 0.0]
    var left: List[Float64] = [1.0, -1.0, -1.0]
    keys = [String("offsets"), String("colid"), String("quesval"), String("left_child"), String("leaves"),
            String("n_features"), String("n_trees"), String("num_outputs")]
    values = List[SchemaValue]()
    values.append(named_array(offsets, 0))
    values.append(named_array(colid, 0))
    values.append(named_array(quesval, 0))
    values.append(named_array(left, 0))
    values.append(named_array(leaves, 0))
    values.append(named_int(_COLS))
    values.append(named_int(1))
    values.append(named_int(outputs))
    if classifier:
        var classes: List[Float64] = [0.0, 1.0]
        keys.append(String("classes"))
        values.append(named_array(classes, 0))
    if device.byte_length() > 0:
        keys.append(String("device"))
        values.append(named_text(device))


def _regressor_leaves() -> List[Float64]:
    var leaves: List[Float64] = [1.5, 1.0, 2.0]
    return leaves^


def _classifier_leaves() -> List[Float64]:
    var leaves: List[Float64] = [0.5, 0.5, 1.0, 0.0, 0.0, 1.0]
    return leaves^


def _rfr(leaves: List[Float64], device: String) raises -> RandomForestRegressor:
    var keys = List[String]()
    var values = List[SchemaValue]()
    _keys_values(leaves, 1, False, device, keys, values)
    return RandomForestRegressor.from_arrays(keys^, values^)


def _check_regression(got: List[Float32], label: String) raises:
    var want: List[Float32] = [1.0, 1.0, 2.0, 2.0]
    require(len(got) == _ROWS, label + ": predict answered " + String(len(got)) + " rows")
    for i in range(_ROWS):
        require(got[i] == want[i], label + ": row " + String(i) + " predicts " + String(got[i]) + ", the stump gives "
                + String(want[i]))


def _check_proba(got: List[Float64], label: String) raises:
    var want: List[Float64] = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
    require(len(got) == 2 * _ROWS, label + ": predict_proba answered " + String(len(got)) + " values")
    for i in range(2 * _ROWS):
        require(got[i] == want[i], label + ": probability " + String(i) + " is " + String(got[i]) + ", the stump gives "
                + String(want[i]))


def test_regressors_from_arrays() raises:
    var rf = _rfr(_regressor_leaves(), String(""))
    _check_regression(rf.predict(_x(), _ROWS, _COLS), "RandomForestRegressor.from_arrays")
    require(rf.n_trees() == 1, "n_trees is not 1")
    var keys = List[String]()
    var values = List[SchemaValue]()
    _keys_values(_regressor_leaves(), 1, False, String(""), keys, values)
    var et = ExtraTreesRegressor.from_arrays(keys^, values^)
    _check_regression(et.predict(_x(), _ROWS, _COLS), "ExtraTreesRegressor.from_arrays")


def test_classifiers_from_arrays() raises:
    var keys = List[String]()
    var values = List[SchemaValue]()
    _keys_values(_classifier_leaves(), 2, True, String(""), keys, values)
    var rf = RandomForestClassifier.from_arrays(keys.copy(), values.copy())
    _check_proba(rf.predict_proba(_x(), _ROWS, _COLS), "RandomForestClassifier.from_arrays")
    var et = ExtraTreesClassifier.from_arrays(keys^, values^)
    _check_proba(et.predict_proba(_x(), _ROWS, _COLS), "ExtraTreesClassifier.from_arrays")


def test_model_sha256_reads_the_arrays() raises:
    var a = _rfr(_regressor_leaves(), String(""))
    var b = _rfr(_regressor_leaves(), String(""))
    var other_leaves: List[Float64] = [1.5, 1.0, 2.5]
    var c = _rfr(other_leaves, String(""))
    var sa = a.model_sha256()
    require(sa.byte_length() == 64, "model_sha256 is not 64 hex digits: '" + sa + "'")
    require(sa == b.model_sha256(), "the same arrays made twice have two model_sha256")
    require(sa != c.model_sha256(), "other leaves share the model_sha256")


def test_from_arrays_device_obeyed() raises:
    """device='gpu' on the CPU column is refused (HostForest kept its device as a recorded word and ran on the CPU)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var refused = String("")
        try:
            _ = _rfr(_regressor_leaves(), String("gpu"))
        except problem:
            refused = String(problem)
        require(refused.byte_length() > 0, "from_arrays(device='gpu') on the CPU column was not refused: the device was "
                + "recorded and not obeyed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
