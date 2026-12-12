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
  (audit onnx-port) 8 export -> load -> export of a forest regressor and classifier writes the same bytes
  9 a hand-written TreeEnsembleClassifier (BRANCH_LEQ and BRANCH_LT, per-class leaf weights summed over two trees):
    predict_proba and predict as worked by hand
  10 a hand-written three-class SOFTMAX LinearClassifier: each row's most likely class as worked by hand
  11 a hand-written Scaler: (x - offset) * scale as worked by hand
  12 a hand-written Imputer, OneHotEncoder (int64 input) and LabelEncoder (lane onnx-ext: an unseen label answers the
    file's default_int64, -1 when absent); Normalizer MAX refused; a threshold 0.0 of a foreign file refused in
    `identical` (the subnormal band), loaded in `fast`
  (audit onnx-ext) 13 a hand-written Scaler in front of a TreeEnsembleClassifier (a scikit-learn Pipeline of a
    StandardScaler and a forest as skl2onnx writes it): the Scaler folded exactly into the tree's tests (a positive
    and a negative scale, rows on and one float32 past each folded test), predict and predict_proba as worked by hand

The bits a round trip keeps are the file arrays' own (the same kernels read the same words on every column). The
expected values of cases 4 and 6 are written here from the trees' definitions. One call at a time (the Mojo API's
THREADS rule): the cases run in order.

LINKED (lane parity-link, 2026-12-11): this program links the built C library through the Mojo API and compiles no
core module. The ONNX-ML writer is the public function exporters.onnx.write (was core/onnx_ml_export.mojo
`onnx_ml_from_model_file` run in this process: the same body, now reached through the C interface as every language
reaches it), the hand-written files are written by checks/native_tests/parity_a_graphs.mojo's protobuf writer (was
core/onnx_proto_writer.mojo), the LabelEncoder calls go through the Mojo API's Member (was parity_b_common.mojo, which
runs the core's member code in place), and the mode is the linked library's (was checks/numerics.mojo's compile-time
GLOBAL_NUMERIC_MODE).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from checks.native_tests.parity_a_public import (
    blobs_x, blobs_codes, blobs_codes3, same_f32, same_i32, same_f64, same_bytes, expect_words, call, linked_identical,
)
from checks.native_tests.parity_a_files import scratch_dir, drop_dir, read_bytes
from checks.native_tests.parity_a_graphs import (
    ml_node, ml_model, value_info, a_int, a_float, a_str, a_ints, a_floats, a_strs, ONNX_F32, ONNX_I64,
)
from mojo_api.member import Member, named_text
from mojo_api.functions import FunctionArray
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, MEMBER_OP_TRANSFORM
from mojo_api.estimators_generated import (
    RandomForestRegressor, RandomForestClassifier, LinearRegression, LogisticRegression, StandardScaler, Normalizer,
    SimpleImputer, OneHotEncoder, LabelEncoder,
)

comptime CASES = 14


def _onnx_of(m: Member) raises -> List[UInt8]:
    """The fitted estimator `m` written as ONNX-ML by the public function exporters.onnx.write (into a scratch file of
    this check, read back, removed)."""
    var directory = scratch_dir(String("onnx-ml"))
    var path = directory + "/model.onnx"
    var keys: List[String] = ["estimator", "path"]
    var values = List[SchemaValue]()
    values.append(m.estimator_value())
    values.append(named_text(path))
    var out = List[UInt8]()
    try:
        _ = call(String("exporters.onnx.write"), keys, values, List[String](), List[FunctionArray]())
        out = read_bytes(path)
    finally:
        drop_dir(directory)
    return out^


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
    var onnx = _onnx_of(rf.member)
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
    var back = RandomForestClassifier.load(_onnx_of(rf.member))
    require(same_i32(back.predict(x, 12, 2), codes), "the loaded forest classifier predicts other codes")
    require(same_f32(back.predict_proba(x, 12, 2), proba), "the loaded forest classifier's probabilities differ")


def _linear() raises:
    var x = blobs_x()
    var lr = LinearRegression()
    lr.fit(x, _y_line(x), 12, 2)
    var want = lr.predict(x, 12, 2)
    var back = LinearRegression.load(_onnx_of(lr.member))
    require(same_f32(back.predict(x, 12, 2), want), "the loaded linear regression predicts other bits")


def _logistic() raises:
    var x = blobs_x()
    var two = LogisticRegression()
    two.fit(x, blobs_codes(), 12, 2, 2)
    var want2 = two.predict_proba(x, 12, 2)
    var back2 = LogisticRegression.load(_onnx_of(two.member))
    require(same_f64(back2.predict_proba(x, 12, 2), want2), "binary: the loaded model's probabilities differ")
    var three = LogisticRegression()
    three.fit(x, blobs_codes3(), 12, 2, 3)
    var want3 = three.predict_proba(x, 12, 2)
    var back3 = LogisticRegression.load(_onnx_of(three.member))
    require(same_f64(back3.predict_proba(x, 12, 2), want3), "multinomial: the loaded model's probabilities differ")


def _model(op: String, var attrs: List[List[UInt8]], outputs: List[String], second: Bool) raises -> List[UInt8]:
    """A one-node ONNX-ML model over X float [N, 2] (and, `second`, a second copy of the node)."""
    var nodes = List[List[UInt8]]()
    var ins: List[String] = ["X"]
    nodes.append(ml_node(op, ins, outputs, String("m"), attrs))
    if second:
        var outs2: List[String] = ["second"]
        nodes.append(ml_node(op, ins, outs2, String("m2"), attrs))
    var inputs = List[List[UInt8]]()
    inputs.append(value_info(String("X"), ONNX_F32, [-1, 2]))
    var outs = List[List[UInt8]]()
    outs.append(value_info(outputs[len(outputs) - 1], ONNX_F32, [-1, 1]))
    return ml_model(nodes, inputs, outs)


def _two_trees(mode0: String, mode1: String, leaf: Float32, base: Float32, thr0: Float32 = 0.5) -> List[List[UInt8]]:
    """Two stumps: tree 0 tests x0 against `thr0` (0.5; mode0), leaves 1 (true) and 2; tree 1 tests x1 against 0.25
    (mode1, missing_value_tracks_true 1), leaves 4 (true) and 8; every leaf weight times `leaf`; SUM, base_values
    `base`."""
    var a = List[List[UInt8]]()
    var t: List[Int] = [0, 0, 0, 1, 1, 1]
    var n: List[Int] = [0, 1, 2, 0, 1, 2]
    var f: List[Int] = [0, 0, 0, 1, 0, 0]
    var v: List[Float32] = [thr0, 0.0, 0.0, 0.25, 0.0, 0.0]
    var m: List[String] = [mode0, "LEAF", "LEAF", mode1, "LEAF", "LEAF"]
    var yes: List[Int] = [1, 0, 0, 1, 0, 0]
    var no: List[Int] = [2, 0, 0, 2, 0, 0]
    var miss: List[Int] = [0, 0, 0, 1, 0, 0]
    a.append(a_ints(String("nodes_treeids"), t))
    a.append(a_ints(String("nodes_nodeids"), n))
    a.append(a_ints(String("nodes_featureids"), f))
    a.append(a_floats(String("nodes_values"), v))
    a.append(a_strs(String("nodes_modes"), m))
    a.append(a_ints(String("nodes_truenodeids"), yes))
    a.append(a_ints(String("nodes_falsenodeids"), no))
    a.append(a_ints(String("nodes_missing_value_tracks_true"), miss))
    var wt: List[Int] = [0, 0, 1, 1]
    var wn: List[Int] = [1, 2, 1, 2]
    var wi: List[Int] = [0, 0, 0, 0]
    var wv: List[Float32] = [leaf, Float32(2.0) * leaf, Float32(4.0) * leaf, Float32(8.0) * leaf]
    a.append(a_ints(String("target_treeids"), wt))
    a.append(a_ints(String("target_nodeids"), wn))
    a.append(a_ints(String("target_ids"), wi))
    a.append(a_floats(String("target_weights"), wv))
    a.append(a_int(String("n_targets"), 1))
    a.append(a_str(String("aggregate_function"), String("SUM")))
    var b: List[Float32] = [base]
    a.append(a_floats(String("base_values"), b))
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
    expect_words(_refused(_model(String("SVMClassifier"), List[List[UInt8]](), outputs, False)),
                 "has no Mojolearn import", "an SVMClassifier node")
    var two: List[String] = ["label", "scores"]
    var attrs = _two_trees(String("BRANCH_LEQ"), String("BRANCH_LEQ"), Float32(1.0), Float32(0.0))
    attrs.append(a_str(String("post_transform"), String("SOFTMAX")))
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
    if linked_identical():
        expect_words(problem, "numeric_mode 'fast'", "an inexact SUM ensemble in identical")
    else:
        require(problem.byte_length() == 0, "fast refused the inexact SUM ensemble: " + problem)


def _scaler_and_normalizer() raises:
    var x = blobs_x()
    var sc = StandardScaler()
    sc.fit(x, 12, 2)
    var want = sc.transform(x, 12, 2)
    var back = StandardScaler.load(_onnx_of(sc.member))
    require(same_f32(back.transform(x, 12, 2), want), "the loaded StandardScaler transforms to other bits")
    # an ONNX Normalizer (norm L1) loads as Normalizer(norm='l1'): the same transform as one made directly
    var attrs = List[List[UInt8]]()
    attrs.append(a_str(String("norm"), String("L1")))
    var outputs: List[String] = ["variable"]
    var loaded = Normalizer(wrapped=Member.load(_model(String("Normalizer"), attrs^, outputs, False)))
    var direct = Normalizer(String("l1"))
    direct.fit(x, 12, 2)
    require(same_f32(loaded.transform(x, 12, 2), direct.transform(x, 12, 2)),
            "the ONNX Normalizer transforms to other bits than Normalizer(norm='l1')")


# ---- audit onnx-port (2026-12-10): cases 8-12. The hand-written files below are an independent check the round trip
# is not: each expected answer is worked from the ONNX-ML operator's definition in the comments, never from a run.


def _stable_export() raises:
    # export -> load -> export writes the same bytes: the import lays the trees out in the builder's breadth-first
    # order (core/onnx_ml_import.mojo `_layout`), so a written forest reads back into the arrays it was written from
    var x = blobs_x()
    var rf = RandomForestRegressor(4, max_depth=3, random_state=0)
    rf.fit(x, _y_line(x), 12, 2)
    var first = _onnx_of(rf.member)
    var back = RandomForestRegressor.load(first)
    require(same_bytes(_onnx_of(back.member), first), "a forest regressor written, loaded and "
        + "written again gives other bytes")
    var rc = RandomForestClassifier(4, max_depth=3, random_state=0)
    rc.fit(x, blobs_codes3(), 12, 2, 3)
    var firstc = _onnx_of(rc.member)
    var backc = RandomForestClassifier.load(firstc)
    require(same_bytes(_onnx_of(backc.member), firstc), "a forest classifier written, loaded and "
        + "written again gives other bytes")


def _model_in(op: String, var attrs: List[List[UInt8]], outputs: List[String], elem: Int) raises -> List[UInt8]:
    """A one-node ONNX-ML model over X of ONNX type `elem`, [N, 2]."""
    var nodes = List[List[UInt8]]()
    var ins: List[String] = ["X"]
    nodes.append(ml_node(op, ins, outputs, String("m"), attrs))
    var inputs = List[List[UInt8]]()
    inputs.append(value_info(String("X"), elem, [-1, 2]))
    var outs = List[List[UInt8]]()
    outs.append(value_info(outputs[len(outputs) - 1], ONNX_F32, [-1, 1]))
    return ml_model(nodes, inputs, outs)


def _hand_classifier() raises:
    # TreeEnsembleClassifier, labels 0 1 2, two trees, SUM (the classifier's aggregate), post_transform NONE:
    #   tree 0: x0 <= 0.5 (BRANCH_LEQ) -> leaf 1 {c0 0.5}, else leaf 2 {c1 0.375, c2 0.125}
    #   tree 1: x1 < 0.25 (BRANCH_LT)  -> leaf 1 {c1 0.25, c2 0.25}, else leaf 2 {c0 0.125, c2 0.375}
    # scores = the sum over the trees (each row sums to 1):
    #   (0, 0)                     t0 leaf 1, t1 leaf 1: [0.5, 0.25, 0.25]    -> 0
    #   (1, 1)                     t0 leaf 2, t1 leaf 2: [0.125, 0.375, 0.5]  -> 2
    #   (0.5, 0.25)                0.5 <= 0.5, 0.25 < 0.25 false: [0.625, 0, 0.375] -> 0
    #   (0.50000006, 0.24999999)   t0 leaf 2, t1 leaf 1: [0, 0.625, 0.375]    -> 1
    # every value a multiple of 1/8, so the forest's average of the leaves times the tree count is exact
    var a = List[List[UInt8]]()
    var t: List[Int] = [0, 0, 0, 1, 1, 1]
    var nd: List[Int] = [0, 1, 2, 0, 1, 2]
    var f: List[Int] = [0, 0, 0, 1, 0, 0]
    var v: List[Float32] = [0.5, 0.0, 0.0, 0.25, 0.0, 0.0]
    var m: List[String] = ["BRANCH_LEQ", "LEAF", "LEAF", "BRANCH_LT", "LEAF", "LEAF"]
    var yes: List[Int] = [1, 0, 0, 1, 0, 0]
    var no: List[Int] = [2, 0, 0, 2, 0, 0]
    a.append(a_ints(String("nodes_treeids"), t))
    a.append(a_ints(String("nodes_nodeids"), nd))
    a.append(a_ints(String("nodes_featureids"), f))
    a.append(a_floats(String("nodes_values"), v))
    a.append(a_strs(String("nodes_modes"), m))
    a.append(a_ints(String("nodes_truenodeids"), yes))
    a.append(a_ints(String("nodes_falsenodeids"), no))
    var ct: List[Int] = [0, 0, 0, 1, 1, 1, 1]
    var cn: List[Int] = [1, 2, 2, 1, 1, 2, 2]
    var ci: List[Int] = [0, 1, 2, 1, 2, 0, 2]
    var cw: List[Float32] = [0.5, 0.375, 0.125, 0.25, 0.25, 0.125, 0.375]
    a.append(a_ints(String("class_treeids"), ct))
    a.append(a_ints(String("class_nodeids"), cn))
    a.append(a_ints(String("class_ids"), ci))
    a.append(a_floats(String("class_weights"), cw))
    var labels: List[Int] = [0, 1, 2]
    a.append(a_ints(String("classlabels_int64s"), labels))
    a.append(a_str(String("post_transform"), String("NONE")))
    var outputs: List[String] = ["label", "scores"]
    var rf = RandomForestClassifier.load(_model(String("TreeEnsembleClassifier"), a^, outputs, False))
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0, 0.5, 0.25, 0.50000006, 0.24999999]
    var want_p: List[Float32] = [0.5, 0.25, 0.25, 0.125, 0.375, 0.5, 0.625, 0.0, 0.375, 0.0, 0.625, 0.375]
    var want_c: List[Int32] = [0, 2, 0, 1]
    require(same_f32(rf.predict_proba(x, 4, 2), want_p), "the hand-written tree classifier's probabilities differ "
        + "from the sums worked by hand")
    require(same_i32(rf.predict(x, 4, 2), want_c), "the hand-written tree classifier predicts other classes "
        + "(want 0, 2, 0, 1)")


def _hand_linear_classifier() raises:
    # LinearClassifier, labels 0 1 2, SOFTMAX, rows w0 = (1, 0), w1 = (0, 1), w2 = (-1, -1), intercepts (0, 0, 0.5):
    #   (2, 0) -> scores (2, 0, -1.5) -> 0;  (0, 2) -> (0, 2, -1.5) -> 1;  (-1, -1) -> (-1, -1, 2.5) -> 2;
    #   (0.25, 0.5) -> (0.25, 0.5, -0.25) -> 1   (softmax keeps the order, so the largest probability is the class)
    var a = List[List[UInt8]]()
    var w: List[Float32] = [1.0, 0.0, 0.0, 1.0, -1.0, -1.0]
    var b: List[Float32] = [0.0, 0.0, 0.5]
    var labels: List[Int] = [0, 1, 2]
    a.append(a_floats(String("coefficients"), w))
    a.append(a_floats(String("intercepts"), b))
    a.append(a_ints(String("classlabels_ints"), labels))
    a.append(a_str(String("post_transform"), String("SOFTMAX")))
    var outputs: List[String] = ["label", "probabilities"]
    var lr = LogisticRegression.load(_model(String("LinearClassifier"), a^, outputs, False))
    var x: List[Float32] = [2.0, 0.0, 0.0, 2.0, -1.0, -1.0, 0.25, 0.5]
    var p = lr.predict_proba(x, 4, 2)
    var want: List[Int] = [0, 1, 2, 1]
    require(len(p) == 12, "the hand-written linear classifier answers " + String(len(p)) + " probabilities, not 12")
    for r in range(4):  # small-loop(four rows)
        var best = 0
        for c in range(1, 3):  # small-loop(three classes)
            if p[3 * r + c] > p[3 * r + best]:
                best = c
        require(best == want[r], "the hand-written linear classifier's row " + String(r) + " is most likely class "
            + String(best) + ", not " + String(want[r]))


def _hand_scaler() raises:
    # Scaler, offset (1, -2), scale (0.5, 4): y = (x - offset) * scale; StandardScaler with mean_ (1, -2) and scale_
    # (2, 0.25) divides by the exact reciprocals:
    #   (3, 0) -> (1, 8);  (1, -2) -> (0, 0);  (-1, 2.5) -> (-1, 18)
    var a = List[List[UInt8]]()
    var o: List[Float32] = [1.0, -2.0]
    var s: List[Float32] = [0.5, 4.0]
    a.append(a_floats(String("offset"), o))
    a.append(a_floats(String("scale"), s))
    var outputs: List[String] = ["variable"]
    var sc = StandardScaler(wrapped=Member.load(_model(String("Scaler"), a^, outputs, False)))
    var x: List[Float32] = [3.0, 0.0, 1.0, -2.0, -1.0, 2.5]
    var want: List[Float32] = [1.0, 8.0, 0.0, 0.0, -1.0, 18.0]
    require(same_f32(sc.transform(x, 3, 2), want), "the hand-written Scaler transforms to other values than "
        + "(x - offset) * scale")


def _label_encoder_file(default_code: Int, given: Bool) raises -> List[UInt8]:
    """lane onnx-ext: an ONNX LabelEncoder keys (10, 20, 30) -> values (0, 1, 2) over an int64 input, with
    default_int64 `default_code` when `given` (else the attribute is absent: ONNX's -1)."""
    var la = List[List[UInt8]]()
    var keys: List[Int] = [10, 20, 30]
    var codes: List[Int] = [0, 1, 2]
    la.append(a_ints(String("keys_int64s"), keys))
    la.append(a_ints(String("values_int64s"), codes))
    if given:
        la.append(a_int(String("default_int64"), default_code))
    var outputs: List[String] = ["variable"]
    return _model_in(String("LabelEncoder"), la^, outputs, ONNX_I64)


def _label_codes(onnx: List[UInt8], y: List[Float32], want: List[Float64], what: String) raises:
    """The imported LabelEncoder's transform of `y` (through the C library's load and call) equals `want`, and so does
    the same encoder's after a round trip through Mojolearn's own save and load (audit onnx-ext: the imported default
    code is a scalars word of the saved state, so a saved imported encoder keeps answering it). The calls are the
    Mojo API's (Member.load, call_result of the transform op with y as a float32 column, Member.save)."""
    var h = Member.load(onnx)
    var got = _transform_y(h, y)
    require(same_f64(got, want), "the imported LabelEncoder (" + what + ") transforms to " + _shown(got))
    var again = Member.load(h.save())
    var got2 = _transform_y(again, y)
    require(same_f64(got2, want), "the imported LabelEncoder (" + what + ") saved and loaded transforms to "
        + _shown(got2))


def _transform_y(mut m: Member, y: List[Float32]) raises -> List[Float64]:
    """LabelEncoder.transform(y) (schema input y:labels[n], no query): its first output widened to float64."""
    var r = m.call_result(MEMBER_OP_TRANSFORM, -1, MemberMatrix(), MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32),
                          MemberMatrix(), List[String](), List[SchemaValue]())
    _ = len(y)  # (read by the call above: AGENTS.md part 6)
    return r.f64(r.name_at(0))


def _shown(values: List[Float64]) -> String:
    var text = String("[")
    for i in range(len(values)):  # small-loop(a message's few values)
        if i > 0:
            text += ", "
        text += String(values[i])
    return text + "]"


def _hand_preprocessors() raises:
    # Imputer: replaced_value_float NaN, imputed (7, -1): [[NaN, 2], [3, NaN]] -> [[7, 2], [3, -1]]
    var nan = Float32(0.0) / Float32(0.0)
    var ia = List[List[UInt8]]()
    var fill: List[Float32] = [7.0, -1.0]
    ia.append(a_floats(String("imputed_value_floats"), fill))
    ia.append(a_float(String("replaced_value_float"), nan))
    var outputs: List[String] = ["variable"]
    var imp = SimpleImputer(wrapped=Member.load(_model(String("Imputer"), ia^, outputs, False)))
    var xi: List[Float32] = [nan, 2.0, 3.0, nan]
    var wi: List[Float32] = [7.0, 2.0, 3.0, -1.0]
    require(same_f32(imp.transform(xi, 2, 2), wi), "the hand-written Imputer fills other values")
    # OneHotEncoder over an int64 input [N, 2], cats (1, 3, 5), zeros 1: (1, 5) -> [1 0 0 | 0 0 1];
    # (3, 4) -> [0 1 0 | 0 0 0] (4 is no category: zeros)
    var oa = List[List[UInt8]]()
    var cats: List[Int] = [1, 3, 5]
    oa.append(a_ints(String("cats_int64s"), cats))
    oa.append(a_int(String("zeros"), 1))
    var ohe = OneHotEncoder(wrapped=Member.load(_model_in(String("OneHotEncoder"), oa^, outputs, ONNX_I64)))
    var xo: List[Float32] = [1.0, 5.0, 3.0, 4.0]
    var wo: List[Float32] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    require(same_f32(ohe.transform(xo, 2, 2), wo), "the hand-written OneHotEncoder encodes other columns")
    # LabelEncoder keys (10, 20, 30) -> values (0, 1, 2): classes_ (10, 20, 30)
    var la = List[List[UInt8]]()
    var keys: List[Int] = [10, 20, 30]
    var codes: List[Int] = [0, 1, 2]
    la.append(a_ints(String("keys_int64s"), keys))
    la.append(a_ints(String("values_int64s"), codes))
    var le = LabelEncoder(wrapped=Member.load(_model_in(String("LabelEncoder"), la^, outputs, ONNX_I64)))
    var want_classes: List[Float64] = [10.0, 20.0, 30.0]
    require(same_f64(le.classes_(), want_classes), "the hand-written LabelEncoder's classes_ are not 10, 20, 30")
    # lane onnx-ext: an imported LabelEncoder answers what the file says for a label outside its keys: ONNX's
    # default_int64, -1 when the file gives none (above) and the given value when it does (7 below); a LabelEncoder
    # fitted here still refuses an unseen label (checks/native_tests/parity_b_prep2_suite.mojo `check_label_encoder`)
    var seen_and_unseen: List[Float32] = [20.0, 99.0, 10.0]
    var want_none: List[Float64] = [1.0, -1.0, 0.0]
    var want_seven: List[Float64] = [1.0, 7.0, 0.0]
    _label_codes(_label_encoder_file(-1, False), seen_and_unseen, want_none, "no default_int64")
    _label_codes(_label_encoder_file(7, True), seen_and_unseen, want_seven, "default_int64 7")
    # refusals: ONNX Normalizer MAX (max(X), not Normalizer's max(|X|)); a threshold 0.0 (the subnormal band) in a
    # file Mojolearn did not write is refused in `identical` (the identical forest flushes a subnormal x to 0)
    var na = List[List[UInt8]]()
    na.append(a_str(String("norm"), String("MAX")))
    expect_words(_refused(_model(String("Normalizer"), na^, outputs, False)), "norm MAX", "an ONNX Normalizer MAX")
    var band = _refused(_model(String("TreeEnsembleRegressor"), _two_trees(String("BRANCH_LEQ"), String("BRANCH_LEQ"),
        Float32(1.0), Float32(0.0), Float32(0.0)), outputs, False))
    if linked_identical():
        expect_words(band, "subnormal band", "a threshold 0.0 in identical")
    else:
        require(band.byte_length() == 0, "fast refused a threshold 0.0: " + band)


def _hand_scaler_forest() raises:
    # audit onnx-ext: a Scaler in front of a tree ensemble (skl2onnx's Pipeline(StandardScaler, forest)), folded EXACTLY
    # into the tree's float32 tests (core/onnx_ml_import.mojo, section "a Scaler in front of a tree ensemble").
    # Scaler offset (0.5, 0), scale (2, -1): y0 = (x0 - 0.5) * 2, y1 = -x1. One tree, labels 0 1 2:
    #   node 0: y0 <= 0.25 (BRANCH_LEQ) -> leaf 1 {c0 1}, else node 2
    #   node 2: y1 <= -0.5 (BRANCH_LEQ) -> leaf 3 {c1 1}, else leaf 4 {c2 1}
    # y0 <= 0.25 is x0 <= 0.625 (each step exact); y1 <= -0.5 is x1 >= 0.5 (scale < 0: an up-set, the children swapped):
    #   (0.625, 0)                y0 0.25 <= 0.25:                          class 0
    #   (0.62500006, 0.5)         y0 0.25000012 > 0.25; y1 -0.5 <= -0.5:    class 1
    #   (0.62500006, 0.49999997)  y1 -0.49999997 > -0.5:                    class 2
    #   (1, 1)                    y0 1; y1 -1:                              class 1
    var sa = List[List[UInt8]]()
    var off: List[Float32] = [0.5, 0.0]
    var sc: List[Float32] = [2.0, -1.0]
    sa.append(a_floats(String("offset"), off))
    sa.append(a_floats(String("scale"), sc))
    var a = List[List[UInt8]]()
    var t: List[Int] = [0, 0, 0, 0, 0]
    var nd: List[Int] = [0, 1, 2, 3, 4]
    var f: List[Int] = [0, 0, 1, 0, 0]
    var v: List[Float32] = [0.25, 0.0, -0.5, 0.0, 0.0]
    var m: List[String] = ["BRANCH_LEQ", "LEAF", "BRANCH_LEQ", "LEAF", "LEAF"]
    var yes: List[Int] = [1, 0, 3, 0, 0]
    var no: List[Int] = [2, 0, 4, 0, 0]
    a.append(a_ints(String("nodes_treeids"), t))
    a.append(a_ints(String("nodes_nodeids"), nd))
    a.append(a_ints(String("nodes_featureids"), f))
    a.append(a_floats(String("nodes_values"), v))
    a.append(a_strs(String("nodes_modes"), m))
    a.append(a_ints(String("nodes_truenodeids"), yes))
    a.append(a_ints(String("nodes_falsenodeids"), no))
    var ct: List[Int] = [0, 0, 0]
    var cn: List[Int] = [1, 3, 4]
    var ci: List[Int] = [0, 1, 2]
    var cw: List[Float32] = [1.0, 1.0, 1.0]
    a.append(a_ints(String("class_treeids"), ct))
    a.append(a_ints(String("class_nodeids"), cn))
    a.append(a_ints(String("class_ids"), ci))
    a.append(a_floats(String("class_weights"), cw))
    var labels: List[Int] = [0, 1, 2]
    a.append(a_ints(String("classlabels_int64s"), labels))
    a.append(a_str(String("post_transform"), String("NONE")))
    var nodes = List[List[UInt8]]()
    var x_in: List[String] = ["X"]
    var scaled: List[String] = ["scaled"]
    var outputs: List[String] = ["label", "scores"]
    nodes.append(ml_node(String("Scaler"), x_in, scaled, String("s"), sa))
    nodes.append(ml_node(String("TreeEnsembleClassifier"), scaled, outputs, String("m"), a))
    var inputs = List[List[UInt8]]()
    inputs.append(value_info(String("X"), ONNX_F32, [-1, 2]))
    var outs = List[List[UInt8]]()
    outs.append(value_info(String("scores"), ONNX_F32, [-1, 3]))
    var onnx = ml_model(nodes, inputs, outs)
    var rf = RandomForestClassifier.load(onnx)
    var x: List[Float32] = [0.625, 0.0, 0.62500006, 0.5, 0.62500006, 0.49999997, 1.0, 1.0]
    var want_c: List[Int32] = [0, 1, 2, 1]
    var want_p: List[Float32] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    require(same_i32(rf.predict(x, 4, 2), want_c), "the Scaler folded into the tree predicts other classes (want 0, 1, "
        + "2, 1)")
    require(same_f32(rf.predict_proba(x, 4, 2), want_p), "the Scaler folded into the tree gives other probabilities")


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
        elif which == 7:
            _scaler_and_normalizer()
        elif which == 8:
            _stable_export()
        elif which == 9:
            _hand_classifier()
        elif which == 10:
            _hand_linear_classifier()
        elif which == 11:
            _hand_scaler()
        elif which == 12:
            _hand_preprocessors()
        else:
            _hand_scaler_forest()
    check_cases_serial("onnx_ml", CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
