# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CLASSICAL ONNX EXPORT (ONNX-ML; lane onnx-port, 2026-12-10): a fitted estimator as an `.onnx` model, the other
direction of core/onnx_ml_import.mojo. The function `exporters.onnx.write(estimator, path)` (table
mojolearn.nn.import.v1, operation 2: autograd/import_entry_nn2b2.mojo) calls `onnx_ml_export_state`.

HOW: the estimator's own model file (core/archive_member_entry.mojo `archive_model_save`, the ONE writer of its
fitted state; for a state the other column's library made, that library's mojolearn_model_save) is read back by the
ONE reader (`archive_members_of`) and its arrays are written as ONNX-ML nodes by THE ONE ONNX WRITER
(core/onnx_proto_writer.mojo). Nothing is recomputed: every threshold, leaf, coefficient and intercept is the fitted
state's own float32 word.

  estimator                           ONNX (ir_version 8; opsets "" 13 and ai.onnx.ml 3)
  RandomForestRegressor,              TreeEnsembleRegressor, aggregate_function AVERAGE, one target; X float [N, d] ->
  ExtraTreesRegressor,                variable float [N, 1]
  DecisionTreeRegressor
  RandomForestClassifier,             TreeEnsembleClassifier (a score per class at every leaf: the leaf's class
  ExtraTreesClassifier,               fractions), then Div by the tree count: label [N] (int64 or str), probabilities
  DecisionTreeClassifier              float [N, k] (the forest's average)
  LinearRegression, Ridge             LinearRegressor (coefficients, intercepts rounded to float32 as the single-target
                                      prediction reads them), variable float [N, targets]
  LogisticRegression                  LinearClassifier: two classes as rows (-w, w) with LOGISTIC, more classes one row
                                      per class with SOFTMAX; label [N], probabilities float [N, k]

Every node is BRANCH_LEQ with missing_value_tracks_true 0 (the forest's test; a NaN takes the false branch, as the
forest sends a positive NaN right). Class labels are int64 or str; a real label table whose values are all integers
is written as int64 with the metadata key `mojolearn.classes_dtype` = float64 (any other real label table is refused
in words: ONNX holds no real labels). The model's `metadata_props` carry what ONNX cannot hold, read back by the
import: the class (`mojolearn.estimator`), its construct values (`mojolearn.params`), the float64 intercepts
(`mojolearn.intercepts`, 16 hex digits each), fit_intercept, Ridge's alpha, the numeric mode and ExtraTrees' fitted
words. THE ROUND TRIP: write, then load (mojolearn_model_load), gives the same model file arrays, so the same bits on
every column; an exported file run by another runtime is that runtime's arithmetic.

A Sequential's model file (MLCKPT01) is written by autograd/onnx_sequential_export.mojo instead (the function's entry
chooses by the file's magic; `onnx_state_model_file` serves both). Not written in this version (refused in words naming
the class): every other estimator, a multi-output forest classifier. A model of 2 GB or more is refused in words
(core/onnx_proto_writer.mojo).

Cost: once per export (the model file built once, read once, written once); nothing per row or per call of any other
operation.
"""
from std.memory import bitcast
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import archive_i32, archive_i64, archive_f32, archive_f64
from core.native_archive_fields import native_archive_field_index
from core.native_archive_unicode import archive_text_string
from core.archive_member_common import archive_members_of, archive_saved_text
from core.archive_member_entry import archive_model_save
from core.member_state_entry import member_state_find
from core.column_forward import column_forward_owned, column_forward_bytes, COLUMN_FORWARD_MODEL_SAVE_ENTRY
from core.onnx_proto_writer import (
    OnnxAttr, onnx_tensor_f32, onnx_node, onnx_value_info, onnx_graph, onnx_model, ONNX_DT_FLOAT, ONNX_DT_INT64,
    ONNX_DT_STRING,
)
from core.onnx_ml_import import (
    ONNX_ML_DOMAIN, ONNX_META_ESTIMATOR, ONNX_META_PARAMS, ONNX_META_MODE, ONNX_META_CLASSES_DTYPE,
    ONNX_META_INTERCEPTS, ONNX_META_FIT_INTERCEPT, ONNX_META_ALPHA, ONNX_META_FOREST, ONNX_META_CLASS_CODES,
    ONNX_META_SCALE, ONNX_META_WITH_MEAN, ONNX_META_WITH_STD,
)
from core.archive_member_common import ARCHIVE_CLASS_CODES

comptime ONNX_EXPORT_IR_VERSION = 8
comptime ONNX_EXPORT_OPSET = 13
comptime ONNX_EXPORT_ML_OPSET = 3
comptime _PRODUCER = "mojolearn"
comptime _WRITTEN = "RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor, DecisionTreeClassifier, DecisionTreeRegressor, LinearRegression, Ridge, LogisticRegression, StandardScaler, Sequential"


def _refuse(est: String, what: String) -> Error:
    return Error("ValueError: mojolearn: exporters.onnx.write: a " + est + " " + what)


def onnx_state_model_file(handle: Int) raises -> List[UInt8]:
    """The model file of C state `handle` (a fitted estimator made by name, loaded or cloned) as the library that made
    it writes it (this one's writer, or the other column's mojolearn_model_save for a state that library made:
    device='cpu' on a GPU library). A class with no ONNX form is refused first, naming it; then the save's own
    refusals (an unfitted state) in its words. The caller translates it: `onnx_ml_from_model_file`, or for a
    Sequential's MLCKPT01 file autograd/onnx_sequential_export.mojo (the function's entry chooses by the file's magic)."""
    var entry = member_state_find(handle)
    if column_forward_owned(entry[].library):
        return column_forward_bytes(entry[].library, COLUMN_FORWARD_MODEL_SAVE_ENTRY, entry[].family, handle)
    var name = entry[].record.name.copy()
    if not _written(name):
        raise _refuse(name, "has no ONNX form in this version (written: " + String(_WRITTEN) + ")")
    return archive_model_save(entry[].plan, entry[].record, entry[].state)


def onnx_ml_export_state(handle: Int) raises -> List[UInt8]:
    """The ONNX-ML model bytes of a classical C state `handle` (`onnx_state_model_file`, `onnx_ml_from_model_file`)."""
    return onnx_ml_from_model_file(onnx_state_model_file(handle))


def _written(name: String) -> Bool:
    return (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "ExtraTreesClassifier"
            or name == "ExtraTreesRegressor" or name == "DecisionTreeClassifier" or name == "DecisionTreeRegressor"
            or name == "LinearRegression" or name == "Ridge" or name == "LogisticRegression" or name == "Sequential"
            or name == "StandardScaler")


def onnx_ml_from_model_file(file: List[UInt8]) raises -> List[UInt8]:
    """The ONNX model of a Mojolearn model file's bytes (module note); refused in words for a class this version does
    not write. Pure: bytes in, bytes out (the round-trip check calls it directly)."""
    var members = archive_members_of(Int(file.unsafe_ptr()), len(file))
    var tag = archive_saved_text(members, String("format"))
    var est = archive_saved_text(members, String("estimator"))
    var out = List[UInt8]()
    if tag.startswith("mojolearn-randomforest-1") or tag.startswith("mojolearn-extratrees-1"):
        out = _forest(members, est, tag)
    elif tag == "mojolearn-linear-2":
        out = _linear(members, est)
    elif tag == "mojolearn-logistic-1":
        out = _logistic(members, est)
    elif tag == "mojolearn-scaler-1" and est == "StandardScaler":
        out = _standard_scaler(members, est)
    else:
        raise _refuse(est, "(model file " + tag + ") has no ONNX-ML form in this version (written: "
            + String(_WRITTEN) + ")")
    _ = len(file)  # the decoded members' payloads are views of these bytes: alive past the reads above
    return out^


# ---- reading the model file


def _at(members: List[NativeArchiveDecoded], name: String, est: String) raises -> Int:
    var i = native_archive_field_index(members, name)
    if i < 0:
        raise _refuse(est, "model file holds no '" + name + "' member")
    return i


def _text_or(members: List[NativeArchiveDecoded], name: String, default: String) raises -> String:
    if native_archive_field_index(members, name) < 0:
        return default.copy()
    return archive_saved_text(members, name)


def _mode(members: List[NativeArchiveDecoded]) raises -> String:
    """The file's numeric mode, else this library's own."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        return _text_or(members, String("numeric_mode"), String("identical"))
    else:
        return _text_or(members, String("numeric_mode"), String("fast"))


struct _Labels(Movable):
    """A class table as ONNX holds it: int64 (`real` True when the fit's labels were float64 integers) or str."""
    var ints: List[Int]
    var texts: List[String]
    var real: Bool

    def __init__(out self):
        self.ints = List[Int]()
        self.texts = List[String]()
        self.real = False

    def count(self) -> Int:
        return len(self.ints) if len(self.ints) > 0 else len(self.texts)


def _labels(members: List[NativeArchiveDecoded], est: String) raises -> _Labels:
    var out = _Labels()
    ref m = members[_at(members, String("classes"), est)]
    var n = m.layout.count
    if m.layout.kind == 1:
        for c in range(min(n, len(m.texts))):  # small-loop(the classes)
            out.texts.append(archive_text_string(m.texts[c].points))
        return out^
    if m.layout.dtype == "<i8":
        for c in range(n):  # small-loop(the classes)
            out.ints.append(archive_i64(m, c))
        return out^
    if m.layout.dtype == "<i4":
        for c in range(n):  # small-loop(the classes)
            out.ints.append(archive_i32(m, c))
        return out^
    if m.layout.dtype == "<f8":
        out.real = True
        for c in range(n):  # small-loop(the classes)
            var v = archive_f64(m, c)
            if v != v or v > 9007199254740992.0 or v < -9007199254740992.0 or Float64(Int(v)) != v:
                raise _refuse(est, "was fitted on the real class label " + String(v) + "; ONNX holds int64 or str "
                    + "class labels only")
            out.ints.append(Int(v))
        return out^
    raise _refuse(est, "class table has dtype " + m.layout.dtype + ", which ONNX holds no label of")


def _codes_meta(members: List[NativeArchiveDecoded], mut keys: List[String], mut vals: List[String]):
    """A classifier fitted on class codes (its file's `class_codes` mark): the metadata key the import re-marks."""
    if native_archive_field_index(members, String(ARCHIVE_CLASS_CODES)) >= 0:
        keys.append(String(ONNX_META_CLASS_CODES))
        vals.append(String("1"))


def _label_attr(labels: _Labels, int_name: String) -> OnnxAttr:
    if len(labels.ints) > 0:
        return OnnxAttr.of_ints(int_name, labels.ints.copy())
    return OnnxAttr.of_texts(String("classlabels_strings"), labels.texts.copy())


def _label_type(labels: _Labels) -> Int:
    if len(labels.ints) > 0:
        return ONNX_DT_INT64
    return ONNX_DT_STRING


def _hex(word: UInt64) -> String:
    """16 lower-case hexadecimal digits of a 64-bit word (core/onnx_ml_import.mojo `_hex64` reads them)."""
    var digits = String("0123456789abcdef")
    var b = digits.as_bytes()
    var out = String("")
    for i in range(15, -1, -1):  # small-loop(16 digits)
        var d = Int((word >> UInt64(4 * i)) & UInt64(15))
        out += chr(Int(b[d]))
    return out^


def _model_bytes(nodes: List[List[UInt8]], inits: List[List[UInt8]], inputs: List[List[UInt8]],
                 outputs: List[List[UInt8]], keys: List[String], values: List[String], name: String) raises -> List[UInt8]:
    var graph = onnx_graph(name, nodes, inits, inputs, outputs)
    var domains: List[String] = ["", String(ONNX_ML_DOMAIN)]
    var versions: List[Int] = [ONNX_EXPORT_OPSET, ONNX_EXPORT_ML_OPSET]
    return onnx_model(ONNX_EXPORT_IR_VERSION, domains, versions, String(_PRODUCER), String("1"), graph, keys,
                      values)


# ---- forests


def _forest(members: List[NativeArchiveDecoded], est: String, tag: String) raises -> List[UInt8]:
    if native_archive_field_index(members, String("class_counts")) >= 0:
        raise _refuse(est, "of several outputs has no ONNX-ML form (TreeEnsembleClassifier predicts one output)")
    ref offsets = members[_at(members, String("offsets"), est)]
    ref colid = members[_at(members, String("colid"), est)]
    ref quesval = members[_at(members, String("quesval"), est)]
    ref left = members[_at(members, String("left_child"), est)]
    ref leaves = members[_at(members, String("leaves"), est)]
    ref meta = members[_at(members, String("meta"), est)]
    var features = archive_i64(meta, 0)
    var trees = archive_i64(meta, 1)
    var outputs = archive_i64(meta, 2)
    var nodes = colid.layout.count
    var classifier = est.endswith("Classifier")
    if features < 1 or trees < 1 or outputs < 1 or offsets.layout.count != trees + 1 or leaves.layout.count != nodes * outputs:
        raise _refuse(est, "model file's forest arrays do not agree")
    var t_ids = List[Int](capacity=nodes)
    var n_ids = List[Int](capacity=nodes)
    var f_ids = List[Int](capacity=nodes)
    var values = List[Float32](capacity=nodes)
    var modes = List[String](capacity=nodes)
    var yes = List[Int](capacity=nodes)
    var no = List[Int](capacity=nodes)
    var tracks = List[Int](capacity=nodes)
    var w_tree = List[Int]()
    var w_node = List[Int]()
    var w_id = List[Int]()
    var w_val = List[Float32]()
    for t in range(trees):  # driver-loop: over the trees, once per export
        var base = archive_i32(offsets, t)
        var end = archive_i32(offsets, t + 1)
        for i in range(base, end):  # cpu-route: model file writing (one tree's nodes, once per export)
            var child = archive_i32(left, i)
            t_ids.append(t)
            n_ids.append(i - base)
            tracks.append(0)
            if child == -1:
                f_ids.append(0)
                values.append(Float32(0))
                modes.append(String("LEAF"))
                yes.append(0)
                no.append(0)
                for c in range(outputs):  # small-loop(a leaf's values)
                    w_tree.append(t)
                    w_node.append(i - base)
                    w_id.append(c)
                    w_val.append(Float32(archive_f32(leaves, i * outputs + c)))
            else:
                f_ids.append(archive_i32(colid, i))
                values.append(Float32(archive_f32(quesval, i)))
                modes.append(String("BRANCH_LEQ"))
                yes.append(child)
                no.append(child + 1)
    var attrs = List[OnnxAttr]()
    attrs.append(OnnxAttr.of_ints(String("nodes_treeids"), t_ids^))
    attrs.append(OnnxAttr.of_ints(String("nodes_nodeids"), n_ids^))
    attrs.append(OnnxAttr.of_ints(String("nodes_featureids"), f_ids^))
    attrs.append(OnnxAttr.of_floats(String("nodes_values"), values^))
    attrs.append(OnnxAttr.of_texts(String("nodes_modes"), modes^))
    attrs.append(OnnxAttr.of_ints(String("nodes_truenodeids"), yes^))
    attrs.append(OnnxAttr.of_ints(String("nodes_falsenodeids"), no^))
    attrs.append(OnnxAttr.of_ints(String("nodes_missing_value_tracks_true"), tracks^))
    attrs.append(OnnxAttr.of_text(String("post_transform"), String("NONE")))
    var keys: List[String] = [String(ONNX_META_ESTIMATOR), String(ONNX_META_PARAMS)]
    var vals: List[String] = [est.copy(), _text_or(members, String("params"), String(""))]
    if est.startswith("ExtraTrees"):
        var words = String("")
        for w in range(min(6, meta.layout.count)):  # small-loop(the forest's meta words)
            words += (String(",") if w > 0 else String("")) + String(archive_i64(meta, w))
        keys.append(String(ONNX_META_FOREST))
        vals.append(words^)
    var nodes_out = List[List[UInt8]]()
    var inits = List[List[UInt8]]()
    var inputs = List[List[UInt8]]()
    var outs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("X"), ONNX_DT_FLOAT, [-1, features]))
    if not classifier:
        attrs.append(OnnxAttr.of_ints(String("target_treeids"), w_tree^))
        attrs.append(OnnxAttr.of_ints(String("target_nodeids"), w_node^))
        attrs.append(OnnxAttr.of_ints(String("target_ids"), w_id^))
        attrs.append(OnnxAttr.of_floats(String("target_weights"), w_val^))
        attrs.append(OnnxAttr.of_int(String("n_targets"), 1))
        attrs.append(OnnxAttr.of_text(String("aggregate_function"), String("AVERAGE")))
        var ins: List[String] = ["X"]
        var outn: List[String] = ["variable"]
        nodes_out.append(onnx_node(String("TreeEnsembleRegressor"), String(ONNX_ML_DOMAIN), String("forest"), ins,
                                   outn, attrs))
        outs.append(onnx_value_info(String("variable"), ONNX_DT_FLOAT, [-1, 1]))
        return _model_bytes(nodes_out, inits, inputs, outs, keys, vals, est)
    var labels = _labels(members, est)
    if labels.count() != outputs:
        raise _refuse(est, "model file holds " + String(labels.count()) + " classes for " + String(outputs)
            + " leaf values a node")
    if labels.real:
        keys.append(String(ONNX_META_CLASSES_DTYPE))
        vals.append(String("float64"))
    _codes_meta(members, keys, vals)
    attrs.append(OnnxAttr.of_ints(String("class_treeids"), w_tree^))
    attrs.append(OnnxAttr.of_ints(String("class_nodeids"), w_node^))
    attrs.append(OnnxAttr.of_ints(String("class_ids"), w_id^))
    attrs.append(OnnxAttr.of_floats(String("class_weights"), w_val^))
    attrs.append(_label_attr(labels, String("classlabels_int64s")))
    var ins: List[String] = ["X"]
    var outn: List[String] = ["label", "scores"]
    nodes_out.append(onnx_node(String("TreeEnsembleClassifier"), String(ONNX_ML_DOMAIN), String("forest"), ins, outn,
                               attrs))
    # the forest's average: the summed scores divided by the tree count (the import reads this Div back)
    var count: List[Float32] = [Float32(trees)]
    inits.append(onnx_tensor_f32(String("tree_count"), List[Int](), count))
    var div_in: List[String] = ["scores", "tree_count"]
    var div_out: List[String] = ["probabilities"]
    nodes_out.append(onnx_node(String("Div"), String(""), String("average"), div_in, div_out, List[OnnxAttr]()))
    outs.append(onnx_value_info(String("label"), _label_type(labels), [-1]))
    outs.append(onnx_value_info(String("probabilities"), ONNX_DT_FLOAT, [-1, outputs]))
    return _model_bytes(nodes_out, inits, inputs, outs, keys, vals, est)


# ---- linear models


def _linear(members: List[NativeArchiveDecoded], est: String) raises -> List[UInt8]:
    ref coef = members[_at(members, String("coef"), est)]
    ref intercept = members[_at(members, String("intercept"), est)]
    ref meta = members[_at(members, String("meta"), est)]
    var features = archive_i64(meta, 0)
    var fit_intercept = archive_i64(meta, 1) != 0
    var targets = coef.layout.shape[0] if len(coef.layout.shape) == 2 else 1
    if features < 1 or coef.layout.count != targets * features or intercept.layout.count != targets:
        raise _refuse(est, "model file's coefficients do not agree with its features and targets")
    var c32 = List[Float32](capacity=targets * features)
    for i in range(targets * features):  # cpu-route: model file writing (the coefficients, once per export)
        c32.append(Float32(archive_f32(coef, i)))
    var b32 = List[Float32]()
    var hex = String("")
    for t in range(targets):  # small-loop(the targets)
        var b = archive_f64(intercept, t)
        b32.append(Float32(b))
        hex += (String(",") if t > 0 else String("")) + _hex(bitcast[DType.uint64](b))
    var attrs = List[OnnxAttr]()
    attrs.append(OnnxAttr.of_floats(String("coefficients"), c32^))
    attrs.append(OnnxAttr.of_floats(String("intercepts"), b32^))
    attrs.append(OnnxAttr.of_int(String("targets"), targets))
    attrs.append(OnnxAttr.of_text(String("post_transform"), String("NONE")))
    var keys: List[String] = [String(ONNX_META_ESTIMATOR), String(ONNX_META_INTERCEPTS), String(ONNX_META_FIT_INTERCEPT),
                              String(ONNX_META_MODE)]
    var vals: List[String] = [est.copy(), hex^, String("1") if fit_intercept else String("0"), _mode(members)]
    if est == "Ridge" and native_archive_field_index(members, String("alpha")) >= 0:
        keys.append(String(ONNX_META_ALPHA))
        vals.append(_hex(bitcast[DType.uint64](archive_f64(members[_at(members, String("alpha"), est)], 0))))
    var nodes = List[List[UInt8]]()
    var ins: List[String] = ["X"]
    var outn: List[String] = ["variable"]
    nodes.append(onnx_node(String("LinearRegressor"), String(ONNX_ML_DOMAIN), String("linear"), ins, outn, attrs))
    var inputs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("X"), ONNX_DT_FLOAT, [-1, features]))
    var outs = List[List[UInt8]]()
    outs.append(onnx_value_info(String("variable"), ONNX_DT_FLOAT, [-1, targets]))
    return _model_bytes(nodes, List[List[UInt8]](), inputs, outs, keys, vals, est)


def _logistic(members: List[NativeArchiveDecoded], est: String) raises -> List[UInt8]:
    ref w = members[_at(members, String("w"), est)]
    ref meta = members[_at(members, String("meta"), est)]
    var features = archive_i64(meta, 0)
    var fit_intercept = archive_i64(meta, 1) != 0
    var labels = _labels(members, est)
    var k = labels.count()
    var targets = 1 if k == 2 else k
    var params = features + (1 if fit_intercept else 0)
    if features < 1 or k < 2 or w.layout.count != params * targets:
        raise _refuse(est, "model file's weights do not agree with its features and classes")
    # the solver's weight block `_w` (glm/logistic_model_state.mojo): w[t + targets * j], then the intercepts
    var rows = List[Float32]()
    var bias = List[Float32]()
    var post = String("SOFTMAX")
    if k == 2:
        # (-w, w) with LOGISTIC: [sigmoid(-z), sigmoid(z)] = LogisticRegression's [1 - sigmoid(z), sigmoid(z)]
        post = String("LOGISTIC")
        var b = Float32(archive_f32(w, features)) if fit_intercept else Float32(0)
        for j in range(features):  # cpu-route: model file writing (one row, once per export)
            rows.append(-Float32(archive_f32(w, j)))
        for j in range(features):  # cpu-route: model file writing (one row, once per export)
            rows.append(Float32(archive_f32(w, j)))
        bias.append(-b)
        bias.append(b)
    else:
        for t in range(targets):  # small-loop(the classes)
            for j in range(features):  # cpu-route: model file writing (one class's row, once per export)
                rows.append(Float32(archive_f32(w, t + targets * j)))
            bias.append(Float32(archive_f32(w, features * targets + t)) if fit_intercept else Float32(0))
    var attrs = List[OnnxAttr]()
    attrs.append(OnnxAttr.of_floats(String("coefficients"), rows^))
    attrs.append(OnnxAttr.of_floats(String("intercepts"), bias^))
    attrs.append(OnnxAttr.of_int(String("multi_class"), 0))
    attrs.append(OnnxAttr.of_text(String("post_transform"), post))
    attrs.append(_label_attr(labels, String("classlabels_ints")))
    var keys: List[String] = [String(ONNX_META_ESTIMATOR), String(ONNX_META_FIT_INTERCEPT), String(ONNX_META_MODE)]
    var vals: List[String] = [est.copy(), String("1") if fit_intercept else String("0"), _mode(members)]
    if labels.real:
        keys.append(String(ONNX_META_CLASSES_DTYPE))
        vals.append(String("float64"))
    _codes_meta(members, keys, vals)
    var nodes = List[List[UInt8]]()
    var ins: List[String] = ["X"]
    var outn: List[String] = ["label", "probabilities"]
    nodes.append(onnx_node(String("LinearClassifier"), String(ONNX_ML_DOMAIN), String("logistic"), ins, outn, attrs))
    var inputs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("X"), ONNX_DT_FLOAT, [-1, features]))
    var outs = List[List[UInt8]]()
    outs.append(onnx_value_info(String("label"), _label_type(labels), [-1]))
    outs.append(onnx_value_info(String("probabilities"), ONNX_DT_FLOAT, [-1, k]))
    return _model_bytes(nodes, List[List[UInt8]](), inputs, outs, keys, vals, est)


# ---- StandardScaler


def _standard_scaler(members: List[NativeArchiveDecoded], est: String) raises -> List[UInt8]:
    """StandardScaler as ONNX Scaler: offset = mean_ (0 without centering), scale = 1 / scale_ rounded to float32 (1
    without scaling); the exact scale_ words, with_mean and with_std go in the metadata, so the import restores the
    same scaler (core/onnx_ml_import.mojo `_scaler_load`)."""
    ref meta = members[_at(members, String("meta"), est)]
    var d = archive_i64(meta, 0)
    var with_mean = archive_i64(meta, 2) != 0
    var with_std = archive_i64(meta, 3) != 0
    if d < 1:
        raise _refuse(est, "model file holds no feature")
    var mean_at = native_archive_field_index(members, String("mean"))
    var scale_at = native_archive_field_index(members, String("scale"))
    var offset = List[Float32](capacity=d)
    var scale = List[Float32](capacity=d)
    var words = String("")
    for j in range(d):  # cpu-route: model file writing (one value per feature, once per export)
        var m = Float32(archive_f32(members[mean_at], j)) if with_mean and mean_at >= 0 else Float32(0)
        var s = Float32(archive_f32(members[scale_at], j)) if with_std and scale_at >= 0 else Float32(1)
        offset.append(m)
        scale.append(Float32(1.0 / Float64(s)))
        words += (String(",") if j > 0 else String("")) + _hex(UInt64(bitcast[DType.uint32](s)))
    var attrs = List[OnnxAttr]()
    attrs.append(OnnxAttr.of_floats(String("offset"), offset^))
    attrs.append(OnnxAttr.of_floats(String("scale"), scale^))
    var keys: List[String] = [String(ONNX_META_ESTIMATOR), String(ONNX_META_SCALE), String(ONNX_META_WITH_MEAN),
                              String(ONNX_META_WITH_STD), String(ONNX_META_MODE)]
    var vals: List[String] = [est.copy(), words^, String("1") if with_mean else String("0"),
                              String("1") if with_std else String("0"), _mode(members)]
    var nodes = List[List[UInt8]]()
    var ins: List[String] = ["X"]
    var outn: List[String] = ["variable"]
    nodes.append(onnx_node(String("Scaler"), String(ONNX_ML_DOMAIN), String("scaler"), ins, outn, attrs))
    var inputs = List[List[UInt8]]()
    inputs.append(onnx_value_info(String("X"), ONNX_DT_FLOAT, [-1, d]))
    var outs = List[List[UInt8]]()
    outs.append(onnx_value_info(String("variable"), ONNX_DT_FLOAT, [-1, d]))
    return _model_bytes(nodes, List[List[UInt8]](), inputs, outs, keys, vals, est)
