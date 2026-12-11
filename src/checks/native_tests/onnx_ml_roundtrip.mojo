# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""CLASSICAL ONNX, BOTH DIRECTIONS (lane onnx-port, 2026-12-10): core/onnx_ml_export.mojo writes a fitted estimator as
ONNX-ML, core/onnx_ml_import.mojo reads an ONNX-ML file as a model file of mojolearn_model_load (every language's
`load` / `load_model`). Everything goes through the public path: estimators made by name (mojo_api), their model files
(mojolearn_model_save), the load of ONNX bytes (mojolearn_model_load_as through the generated class's `load`).

  0 RandomForestRegressor (4 trees, depth 3): write, then load: the loaded forest predicts the same float32 bits, its
    format is "onnx", and the load of any class answers a RandomForestRegressor
  1 RandomForestClassifier (3 classes, class codes): write (TreeEnsembleClassifier + Div by the tree count), then
    load: the same predict codes and predict_proba bits
  2 LinearRegression: the same predictions; the float64 intercept travels in the metadata
  3 LogisticRegression, two classes ((-w, w), LOGISTIC) and three (SOFTMAX): the same predict_proba bits
  4 a hand-written TreeEnsembleRegressor of two trees: aggregate SUM, base_values 0.5, a BRANCH_LT node and a
    BRANCH_GTE node with missing_value_tracks_true 1 (the forms skl2onnx / onnxmltools write): the forest predicts
    w0 + w1 + 0.5 exactly (9.5 and 6.5, worked by hand below)
  5 refusals in words naming the node: BRANCH_EQ, an unmapped operator (SVMClassifier), a classifier with
    post_transform SOFTMAX, a second model node
  6 a SUM ensemble whose folded leaf (2 * 0.1f plus base 1e-8f) is not a float32: refused in `identical` naming
    `fast`, loaded in `fast`
  7 StandardScaler written as Scaler and loaded back transforms to the same bits (its scale_ words travel in the
    metadata); an ONNX Normalizer (norm L1) loads as Normalizer(norm='l1') and transforms as one made directly

The bits a round trip keeps are the file arrays' own (the same kernels read the same words on every column). The
expected values of cases 4 and 6 are written here from the trees' definitions. One call at a time (the Mojo API's
THREADS rule): the cases run in order.
"""
from std.testing import TestSuite
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.parity_a_public import blobs_x, blobs_codes, blobs_codes3, same_f32, same_i32, same_f64, expect_words
from mojo_api.member import Member
from mojo_api.estimators_generated import (
    RandomForestRegressor, RandomForestClassifier, LinearRegression, LogisticRegression, StandardScaler, Normalizer,
)
from core.onnx_ml_export import onnx_ml_from_model_file
from core.onnx_proto_writer import (
    OnnxAttr, onnx_node, onnx_value_info, onnx_graph, onnx_model, ONNX_DT_FLOAT, ONNX_DT_INT64,
)

comptime CASES = 8


def _y_line(x: List[Float32]) -> List[Float32]:
    """A regression target over blobs_x: x0 - 2 x1 (12 rows)."""
    var y = List[Float32](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = x[2 * i] - Float32(2.0) * x[2 * i + 1]
    return y^


def _forest_regressor() raises:
    var x = blobs_x()
    var rf = RandomForestRegressor(4, max_depth=3, random_state=0)
    rf.fit(x, _y_line(x), 12, 2)
    var want = rf.predict(x, 12, 2)
    var onnx = onnx_ml_from_model_file(rf.save())
    require(Member.format(onnx) == "onnx", "the format of the written bytes is " + Member.format(onnx))
    var back = RandomForestRegressor.load(onnx)
    require(same_f32(back.predict(x, 12, 2), want), "the loaded forest predicts other bits")
    var made = Member.load(onnx)
    require(made.estimator() == "RandomForestRegressor", "load of any class answered " + made.estimator())


def _forest_classifier() raises:
    var x = blobs_x()
    var rf = RandomForestClassifier(4, max_depth=3, random_state=0)
    rf.fit(x, blobs_codes3(), 12, 2, 3)
    var codes = rf.predict(x, 12, 2)
    var proba = rf.predict_proba(x, 12, 2)
    var back = RandomForestClassifier.load(onnx_ml_from_model_file(rf.save()))
    require(same_i32(back.predict(x, 12, 2), codes), "the loaded forest classifier predicts other codes")
    require(same_f32(back.predict_proba(x, 12, 2), proba), "the loaded forest classifier's probabilities differ")


def _linear() raises:
    var x = blobs_x()
    var lr = LinearRegression()
    lr.fit(x, _y_line(x), 12, 2)
    var want = lr.predict(x, 12, 2)
    var back = LinearRegression.load(onnx_ml_from_model_file(lr.save()))
    require(same_f32(back.predict(x, 12, 2), want), "the loaded linear regression predicts other bits")


def _logistic() raises:
    var x = blobs_x()
    var two = LogisticRegression()
    two.fit(x, blobs_codes(), 12, 2, 2)
    var want2 = two.predict_proba(x, 12, 2)
    var back2 = LogisticRegression.load(onnx_ml_from_model_file(two.save()))
    require(same_f64(back2.predict_proba(x, 12, 2), want2), "binary: the loaded model's probabilities differ")
    var three = LogisticRegression()
    three.fit(x, blobs_codes3(), 12, 2, 3)
    var want3 = three.predict_proba(x, 12, 2)
    var back3 = LogisticRegression.load(onnx_ml_from_model_file(three.save()))
    require(same_f64(back3.predict_proba(x, 12, 2), want3), "multinomial: the loaded model's probabilities differ")


def _model(op: String, var attrs: List[OnnxAttr], outputs: List[String], second: Bool) raises -> List[UInt8]:
    """A one-node ONNX-ML model over X float [N, 2] (and, `second`, a second copy of the node)."""
    var nodes = List[List[UInt8]]()
    var ins: List[String] = ["X"]
    nodes.append(onnx_node(op, String("ai.onnx.ml"), String("m"), ins, outputs, attrs))
    if second:
        var outs2: List[String] = ["second"]
        nodes.append(onnx_node(op, String("ai.onnx.ml"), String("m2"), ins, outs2, attrs))
    var inputs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("X"), ONNX_DT_FLOAT, [-1, 2]))
    var outs = List[List[UInt8]]()
    outs.append(onnx_value_info(outputs[len(outputs) - 1], ONNX_DT_FLOAT, [-1, 1]))
    var graph = onnx_graph(String("check"), nodes, List[List[UInt8]](), inputs, outs)
    var domains: List[String] = ["", "ai.onnx.ml"]
    var versions: List[Int] = [13, 3]
    return onnx_model(8, domains, versions, String("check"), String("1"), graph, List[String](), List[String]())


def _two_trees(mode0: String, mode1: String, leaf: Float32, base: Float32) -> List[OnnxAttr]:
    """Two stumps: tree 0 tests x0 against 0.5 (mode0), leaves 1 (true) and 2; tree 1 tests x1 against 0.25 (mode1,
    missing_value_tracks_true 1), leaves 4 (true) and 8; every leaf weight times `leaf`; SUM, base_values `base`."""
    var a = List[OnnxAttr]()
    var t: List[Int] = [0, 0, 0, 1, 1, 1]
    var n: List[Int] = [0, 1, 2, 0, 1, 2]
    var f: List[Int] = [0, 0, 0, 1, 0, 0]
    var v: List[Float32] = [0.5, 0.0, 0.0, 0.25, 0.0, 0.0]
    var m: List[String] = [mode0, "LEAF", "LEAF", mode1, "LEAF", "LEAF"]
    var yes: List[Int] = [1, 0, 0, 1, 0, 0]
    var no: List[Int] = [2, 0, 0, 2, 0, 0]
    var miss: List[Int] = [0, 0, 0, 1, 0, 0]
    a.append(OnnxAttr.of_ints(String("nodes_treeids"), t^))
    a.append(OnnxAttr.of_ints(String("nodes_nodeids"), n^))
    a.append(OnnxAttr.of_ints(String("nodes_featureids"), f^))
    a.append(OnnxAttr.of_floats(String("nodes_values"), v^))
    a.append(OnnxAttr.of_texts(String("nodes_modes"), m^))
    a.append(OnnxAttr.of_ints(String("nodes_truenodeids"), yes^))
    a.append(OnnxAttr.of_ints(String("nodes_falsenodeids"), no^))
    a.append(OnnxAttr.of_ints(String("nodes_missing_value_tracks_true"), miss^))
    var wt: List[Int] = [0, 0, 1, 1]
    var wn: List[Int] = [1, 2, 1, 2]
    var wi: List[Int] = [0, 0, 0, 0]
    var wv: List[Float32] = [leaf, Float32(2.0) * leaf, Float32(4.0) * leaf, Float32(8.0) * leaf]
    a.append(OnnxAttr.of_ints(String("target_treeids"), wt^))
    a.append(OnnxAttr.of_ints(String("target_nodeids"), wn^))
    a.append(OnnxAttr.of_ints(String("target_ids"), wi^))
    a.append(OnnxAttr.of_floats(String("target_weights"), wv^))
    a.append(OnnxAttr.of_int(String("n_targets"), 1))
    a.append(OnnxAttr.of_text(String("aggregate_function"), String("SUM")))
    var b: List[Float32] = [base]
    a.append(OnnxAttr.of_floats(String("base_values"), b^))
    return a^


def _hand_written() raises:
    var outputs: List[String] = ["variable"]
    var onnx = _model(String("TreeEnsembleRegressor"), _two_trees(String("BRANCH_LT"), String("BRANCH_GTE"),
                      Float32(1.0), Float32(0.5)), outputs, False)
    var rf = RandomForestRegressor.load(onnx)
    # rows: (0, 0): 0 < 0.5 -> 1, 0 >= 0.25 false -> 8: 9.5; (1, 1): 2 + 4 + 0.5 = 6.5; (0.5, 0.25): 0.5 < 0.5 false
    # -> 2, 0.25 >= 0.25 -> 4: 6.5; (0.49999997, 0.24999999): 1 + 8 + 0.5 = 9.5
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0, 0.5, 0.25, 0.49999997, 0.24999999]
    var want: List[Float32] = [9.5, 6.5, 6.5, 9.5]
    var got = rf.predict(x, 4, 2)
    require(same_f32(got, want), "the hand-written SUM ensemble predicts " + String(got[0]) + ", " + String(got[1])
        + ", " + String(got[2]) + ", " + String(got[3]) + " (want 9.5, 6.5, 6.5, 9.5)")


def _refused(onnx: List[UInt8]) -> String:
    try:
        var made = Member.load(onnx)
        _ = made.family()
    except problem:
        return String(problem)
    return String("")


def _refusals() raises:
    var outputs: List[String] = ["variable"]
    expect_words(_refused(_model(String("TreeEnsembleRegressor"), _two_trees(String("BRANCH_EQ"), String("BRANCH_LEQ"),
        Float32(1.0), Float32(0.0)), outputs, False)), "BRANCH_EQ", "a BRANCH_EQ node")
    expect_words(_refused(_model(String("SVMClassifier"), List[OnnxAttr](), outputs, False)),
                 "has no Mojolearn import", "an SVMClassifier node")
    var two: List[String] = ["label", "scores"]
    var attrs = _two_trees(String("BRANCH_LEQ"), String("BRANCH_LEQ"), Float32(1.0), Float32(0.0))
    attrs.append(OnnxAttr.of_text(String("post_transform"), String("SOFTMAX")))
    expect_words(_refused(_model(String("TreeEnsembleRegressor"), attrs^, two, False)), "post_transform SOFTMAX",
                 "a SOFTMAX post_transform")
    expect_words(_refused(_model(String("TreeEnsembleRegressor"), _two_trees(String("BRANCH_LEQ"),
        String("BRANCH_LEQ"), Float32(1.0), Float32(0.0)), outputs, True)), "second model node", "two model nodes")


def _inexact_sum() raises:
    # the two stumps with leaves 0.1f * k and base_values 1e-8f: each folded leaf 2 * 0.1f * k + 1e-8f needs more than
    # float32's 24 significant bits (the forest's leaf is that sum, the ONNX model's leaf the exact real)
    var outputs: List[String] = ["variable"]
    var attrs = _two_trees(String("BRANCH_LEQ"), String("BRANCH_GTE"), Float32(0.1), Float32(1.0e-8))
    var problem = _refused(_model(String("TreeEnsembleRegressor"), attrs^, outputs, False))
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        expect_words(problem, "numeric_mode 'fast'", "an inexact SUM ensemble in identical")
    else:
        require(problem.byte_length() == 0, "fast refused the inexact SUM ensemble: " + problem)


def _scaler_and_normalizer() raises:
    var x = blobs_x()
    var sc = StandardScaler()
    sc.fit(x, 12, 2)
    var want = sc.transform(x, 12, 2)
    var back = StandardScaler.load(onnx_ml_from_model_file(sc.save()))
    require(same_f32(back.transform(x, 12, 2), want), "the loaded StandardScaler transforms to other bits")
    # an ONNX Normalizer (norm L1) loads as Normalizer(norm='l1'): the same transform as one made directly
    var attrs = List[OnnxAttr]()
    attrs.append(OnnxAttr.of_text(String("norm"), String("L1")))
    var outputs: List[String] = ["variable"]
    var loaded = Normalizer(wrapped=Member.load(_model(String("Normalizer"), attrs^, outputs, False)))
    var direct = Normalizer(String("l1"))
    direct.fit(x, 12, 2)
    require(same_f32(loaded.transform(x, 12, 2), direct.transform(x, 12, 2)),
            "the ONNX Normalizer transforms to other bits than Normalizer(norm='l1')")


def test_onnx_ml_roundtrip() raises:
    def run_case(which: Int) raises:
        if which == 0:
            _forest_regressor()
        elif which == 1:
            _forest_classifier()
        elif which == 2:
            _linear()
        elif which == 3:
            _logistic()
        elif which == 4:
            _hand_written()
        elif which == 5:
            _refusals()
        elif which == 6:
            _inexact_sum()
        else:
            _scaler_and_normalizer()
    check_cases_serial("onnx_ml", CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
