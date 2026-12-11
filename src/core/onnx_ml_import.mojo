# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CLASSICAL ONNX IMPORT (ONNX-ML, domain `ai.onnx.ml`; lane onnx-port, 2026-12-10): an `.onnx` file whose graph is one
ONNX-ML model node is a MODEL FILE FORMAT of the C library. `mojolearn_model_load` / `_load_as` (every language's
`load` and `load_model`) read it: this module translates the ONNX model into the Mojolearn model file of the matching
estimator (the same members the estimator's own `save` writes, built by the ONE writer core/native_archive_writer.mojo
/ native_archive_write.mojo), and core/archive_member_entry.mojo loads those bytes through the ONE reader and the
estimator's own load body and IMPORT (the member's import path, as a model file load does). So the imported model is
the estimator's own fitted state and runs its own tuned kernels (the forest traversal, the linear and logistic
predictions): there is no graph interpreter beside them.

ONE READER: the file is parsed by core/onnx_model_proto.mojo (`onnx_raw_model`), the parse the neural graph reader
uses; nothing here reads protobuf.

WHAT MAPS (exactly: the imported model computes the ONNX operator's function in real arithmetic; its float32 words
are Mojolearn's own arithmetic, the same bits on every device in `identical`):

  ONNX node (ai.onnx.ml)            estimator (the class the load names, else the metadata's, else the default)
  TreeEnsembleRegressor (v1, v3)    RandomForestRegressor (DecisionTreeRegressor for one tree; ExtraTreesRegressor
                                    when asked by name): one target, aggregate AVERAGE or SUM, post_transform NONE
  TreeEnsembleClassifier (v1, v3)   RandomForestClassifier (DecisionTreeClassifier for one tree; ExtraTreesClassifier
                                    when asked): a score per class at every leaf, post_transform NONE; class labels
                                    int64 or str, strictly increasing; a following Div of the scores by the tree count
                                    (the form Mojolearn's export writes) reads as the forest's average
  TreeEnsemble (v5)                 RandomForestRegressor / DecisionTreeRegressor: n_targets 1, aggregate AVERAGE (0)
                                    or SUM (1), post_transform NONE (0), no BRANCH_MEMBER
  LinearRegressor                   LinearRegression (Ridge when asked by name), any number of targets,
                                    post_transform NONE
  LinearClassifier                  LogisticRegression: two classes as one row with post_transform LOGISTIC, or two
                                    rows (-w, w) with LOGISTIC (skl2onnx's form, optionally followed by Normalizer L1),
                                    or two rows with SOFTMAX (w = row1 - row0); more classes as k rows with SOFTMAX
  Scaler                            StandardScaler (mean_ = offset, scale_ = 1 / scale: exact when 1 / scale is a
                                    float32, or from the export's own scale_ words; built by the one load tail, the
                                    class having no model file format of its own)
  Normalizer                        Normalizer (norm L1 / L2; n_features_in_ the input's static width). norm MAX is
                                    refused: ONNX divides by max(X), Normalizer(norm='max') by max(|X|)
  Imputer                           SimpleImputer (missing_values = replaced_value_float, None for NaN; the fill and
                                    statistics_ = imputed_value_floats; every column kept); the int64 form refused
  OneHotEncoder                     OneHotEncoder over an int64 / int32 input [N] or [N, C]: cats_int64s (increasing,
                                    below 2**24 in magnitude) for every column, zeros 1 'ignore' / 0 'error'; output
                                    [N, C * K] (ONNX's [N, C, K] row-major); cats_strings and a float input refused
  LabelEncoder                      LabelEncoder: keys_int64s / keys_floats / keys_strings (increasing) to
                                    values_int64s 0 .. K-1; an unseen label answers the file's default_int64 (-1 when
                                    absent), as ONNX does (the imported state's default code); other value maps and
                                    the tensor forms refused
  around them: Cast, Identity, ZipMap (the probabilities stay a tensor), Normalizer L1 after a LOGISTIC binary
  LinearClassifier (the identity on its two probabilities), Div of a tree classifier's scores by the tree count

PER ATTRIBUTE (honoured; refused in words naming the node and the attribute):
  nodes_modes        BRANCH_LEQ and BRANCH_LT as the forest's `x <= t` with t the largest float32 not above (LEQ) or
                     below (LT) the ONNX value: exact for every float32 input; BRANCH_GTE / BRANCH_GT as the
                     complementary test with the two children swapped; BRANCH_EQ, BRANCH_NEQ, BRANCH_MEMBER refused
  nodes_values       float or double (`*_as_tensor`): every value up to +inf maps exactly for a finite float32 input
                     (above; a value above the float32 range is the test x <= F32_MAX); a value below -F32_MAX (no
                     float32 test is false for every finite x) is refused in `identical` (in `fast`: -F32_MAX). A
                     test in the subnormal band [-2**-126, 2**-126) other than the largest subnormal is refused in
                     `identical` for a file Mojolearn did not write: `identical` flushes a subnormal X to zero before
                     the compare (`fast` does not), so a subnormal x and 0 would take one branch where ONNX splits them
  missing tracks     nodes_missing_value_tracks_true (either value, every mode) never decides a prediction: the forest
                     refuses a NaN or infinite X in words before any compare (its admission), so no NaN reaches a node
  aggregate_function AVERAGE as the forest's average; SUM as the average of leaves scaled by the tree count (exact
                     when every scaled leaf is a float32; else refused in `identical`, rounded in `fast`); MIN / MAX
                     refused
  base_values        folded into every leaf (exact when every folded leaf is a float32; else as SUM's scaled leaves)
  post_transform     NONE for the trees and LinearRegressor; LOGISTIC / SOFTMAX for LinearClassifier as listed;
                     SOFTMAX_ZERO and PROBIT refused
  class labels       classlabels_ints (linear), classlabels_int64s (trees) / classlabels_strings (strictly increasing: Mojolearn keeps classes_ sorted);
                     the binary single-score tree form (one class id for two labels: ONNX Runtime's binary rule) refused
  weights            target / class weights: float or double; a value that is not a float32 refused in `identical`
  the input          float32 X: exact. A double input (or no float32 Cast in front) is refused in `identical`: the
                     estimators read float32 X, so rounding a double row could move a comparison; in `fast` it loads
  metadata_props     `mojolearn.*` keys the export writes (the estimator, its params text, the float64 intercepts,
                     the class dtype, ExtraTrees' fitted words) restore what ONNX cannot hold; any other key is ignored

THE CONTRACT (core/onnx_ml_export.mojo writes the other direction): a model imported here predicts the same bits on
Apple, NVIDIA and AMD GPUs in `identical` (it IS the estimator's fitted state); an ONNX model whose arithmetic
`identical` cannot honour (above) is refused in `identical` with the words naming `fast` as the alternative, never
silently approximated. Not mapped in this version (refused in words naming the operator): SVMClassifier,
SVMRegressor (design in onnx-port-RESULT.md), Binarizer, and every other ONNX-ML operator; a graph of several
model nodes (a pipeline), except a Scaler whose output is a tree ensemble's input (skl2onnx's Pipeline(StandardScaler,
forest)), which is folded EXACTLY into the ensemble's float32 tests and loads as the forest (audit onnx-ext; section
"a Scaler in front of a tree ensemble").

VERSIONS READ: ai.onnx.ml TreeEnsembleRegressor / TreeEnsembleClassifier v1 and v3 (the `*_as_tensor` doubles),
TreeEnsemble v5, LinearRegressor / LinearClassifier / Scaler / Normalizer / Imputer / OneHotEncoder v1, LabelEncoder
v1 / v2 (opset 4's tensor forms refused); the opset_import version itself is not checked (the attributes decide).
LinearClassifier's multi_class is not read: post_transform decides (LOGISTIC / SOFTMAX), as ONNX Runtime computes.

Cost: once per load (the file parsed once, the model file built once, then the one load); nothing per row or per call.
"""
from std.memory import bitcast, unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.onnx_model_proto import (
    RawModel, RawGraph, RawNode, RawAttr, RawTensor, onnx_raw_model, onnx_text, onnx_tensor_reals,
    onnx_tensor_ints, onnx_model_metadata, ONNX_FLOAT,
)
from core.native_archive_write import (
    NativeArchiveMember, archive_string, archive_owned, archive_unicode, archive_uint, archive_linear_members,
)
from core.native_archive_writer import (
    native_archive_forest_members, native_archive_logistic_members, archive_add_named, archive_i64_words,
    archive_f64_words, archive_i32_words,
)
from core.archive_member_common import archive_zip_bytes, archive_i64_vector, ARCHIVE_CLASS_CODES
from core.archive_member_common import (
    ArchiveLoad, archive_block_f64, archive_block_f32, archive_value_text, archive_value_bool, archive_value_none,
    archive_value_float,
)
from core.member_abi import MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY

#: the format tag mojolearn_model_format answers for an ONNX file
comptime ONNX_ML_FORMAT = "onnx"
comptime ONNX_ML_DOMAIN = "ai.onnx.ml"

#: metadata_props keys the export writes (core/onnx_ml_export.mojo) and this import reads
comptime ONNX_META_ESTIMATOR = "mojolearn.estimator"
comptime ONNX_META_PARAMS = "mojolearn.params"
comptime ONNX_META_MODE = "mojolearn.numeric_mode"
comptime ONNX_META_CLASSES_DTYPE = "mojolearn.classes_dtype"
comptime ONNX_META_INTERCEPTS = "mojolearn.intercepts"
comptime ONNX_META_FIT_INTERCEPT = "mojolearn.fit_intercept"
comptime ONNX_META_ALPHA = "mojolearn.alpha"
comptime ONNX_META_FOREST = "mojolearn.forest_meta"
#: "1": the classifier was fitted on class codes 0 .. k-1 (its model file's `class_codes` mark,
#: core/archive_member_common.mojo ARCHIVE_CLASS_CODES): the import marks the file the same, so it stays on codes
comptime ONNX_META_CLASS_CODES = "mojolearn.class_codes"


def _mark_codes(mut file: List[NativeArchiveMember], meta: _Meta):
    """The `class_codes` mark (at its name's place) when the export says the fit was on class codes."""
    if meta.get(String(ONNX_META_CLASS_CODES)) == "1":
        archive_add_named(file, archive_i64_vector(String(ARCHIVE_CLASS_CODES), List[Int](length=1, fill=1)))

comptime _IDENTICAL = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime _IMPORTED = "TreeEnsembleRegressor, TreeEnsembleClassifier, TreeEnsemble, LinearRegressor, LinearClassifier, Scaler, Normalizer, Imputer, OneHotEncoder, LabelEncoder"

comptime _MODE_LEQ = 0
comptime _MODE_LT = 1
comptime _MODE_GTE = 2
comptime _MODE_GT = 3

comptime _F32_MAX: Float64 = 3.4028234663852886e38


# ---- the sniff and the entry


def onnx_ml_sniff(bytes: Int, length: Int) -> Bool:
    """The first byte is a ModelProto field key (ir_version 0x08, producer_name 0x12, producer_version 0x1A, domain
    0x22, model_version 0x28, doc_string 0x32, graph 0x3A, opset_import 0x42, metadata_props 0x72): no Mojolearn
    model file begins so (a ZIP 'P', MLCKPT01 'M', a JSON checkpoint '{'). One compare chain, once per load."""
    if length < 2 or bytes == 0:
        return False
    var b = Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bytes)[0])
    return (b == 0x08 or b == 0x12 or b == 0x1A or b == 0x22 or b == 0x28 or b == 0x32 or b == 0x3A or b == 0x42
            or b == 0x72)


def _bytes_of(bytes: Int, length: Int) -> List[UInt8]:
    """A copy of `bytes[0 .. length)` (the reader parses a List; once per load)."""
    var buf = List[UInt8](length=length, fill=UInt8(0))
    if length > 0:
        unsafe_memcpy(dest=buf.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bytes),
                      count=length)
    return buf^


def onnx_ml_is_model(bytes: Int, length: Int) -> Bool:
    """The bytes parse as an ONNX ModelProto with a graph (mojolearn_model_format's "onnx"). Once per ask."""
    var buf = _bytes_of(bytes, length)
    var ok = False
    try:
        var m = onnx_raw_model(buf)
        ok = m.has_graph and len(m.graph) > 0
    except:
        ok = False
    return ok


#: what `onnx_ml_translate` answers
comptime ONNX_ML_NOT = 0   # not an ONNX model: the caller reads the bytes as before
comptime ONNX_ML_FILE = 1  # `file` is the Mojolearn model file of the estimator (the one reader loads it)
comptime ONNX_ML_LOAD = 2  # `load` is the estimator's load (no model file format: archive_load_state makes it)


def onnx_ml_translate(bytes: Int, length: Int, expected: String, mut file: List[UInt8],
                      mut load: ArchiveLoad) raises -> Int:
    """The ONNX-ML model in `bytes[0 .. length)` (borrowed for the call) for class `expected` when given (a class's
    own `load`; "" any): ONNX_ML_FILE with `file` the Mojolearn model file of its estimator, ONNX_ML_LOAD with `load`
    the load of an estimator that has no model file format, ONNX_ML_NOT when the bytes are not an ONNX model (the
    caller reads them as before, with its own refusals). An ONNX model that does not map is refused in words."""
    if not onnx_ml_sniff(bytes, length):
        return ONNX_ML_NOT
    var buf = _bytes_of(bytes, length)
    var m: RawModel
    try:
        m = onnx_raw_model(buf)
    except:
        return ONNX_ML_NOT  # not a protobuf message: the model file readers refuse it in their words
    if not m.has_graph or len(m.graph) == 0:
        return ONNX_ML_NOT
    var keys = List[String]()
    var values = List[String]()
    onnx_model_metadata(buf, keys, values)
    var meta = _Meta(keys^, values^)
    return _translate(buf, m.graph[0], meta, expected, file, load)


# ---- refusals


def _where(n: RawNode) -> String:
    var name = n.name.copy() if n.name.byte_length() > 0 else String("(unnamed)")
    return "the ONNX model's node '" + name + "' (" + n.op + ")"


def _refuse(n: RawNode, what: String) -> Error:
    return Error("ValueError: mojolearn: " + _where(n) + ": " + what)


def _inexact(n: RawNode, what: String) raises:
    """`what` has no exact form in Mojolearn's model: refused in `identical`, taken (rounded as stated) in `fast`."""
    comptime if _IDENTICAL:
        raise Error("ValueError: mojolearn: " + _where(n) + ": " + what + "; numeric_mode 'identical' refuses a model "
            + "it cannot compute exactly: load it with numeric_mode 'fast' (the fast library), which rounds it to "
            + "float32")


# ---- metadata


struct _Meta(Movable):
    var keys: List[String]
    var values: List[String]

    def __init__(out self, var keys: List[String], var values: List[String]):
        self.keys = keys^
        self.values = values^

    def get(self, key: String) -> String:
        """The value of `key` ("" when absent; the last one wins, as protobuf maps)."""
        var found = String("")
        for i in range(len(self.keys)):  # small-loop(the metadata entries: a few)
            if self.keys[i] == key:
                found = self.values[i].copy()
        return found^


# ---- attributes


def _attr_at(n: RawNode, name: String) -> Int:
    var at = -1
    for i in range(len(n.attrs)):  # small-loop(a node's attributes)
        if n.attrs[i].name == name:
            at = i
    return at


def _a_int(n: RawNode, name: String, default: Int) -> Int:
    var at = _attr_at(n, name)
    if at < 0 or not n.attrs[at].has_i:
        return default
    return n.attrs[at].i


def _a_text(buf: List[UInt8], n: RawNode, name: String, default: String) raises -> String:
    var at = _attr_at(n, name)
    if at < 0 or not n.attrs[at].has_s:
        return default.copy()
    return onnx_text(buf, n.attrs[at].s_off, n.attrs[at].s_n)


def _a_ints(buf: List[UInt8], n: RawNode, name: String, mut dst: List[Int]) raises -> Bool:
    """An INTS attribute (or an integer TENSOR attribute of that name) into `dst`; False when absent."""
    var at = _attr_at(n, name)
    if at < 0:
        return False
    if len(n.attrs[at].t) > 0:
        onnx_tensor_ints(buf, n.attrs[at].t[0], name, dst)
        return True
    for k in range(len(n.attrs[at].ints)):  # cpu-route: model file parsing (one attribute's values, once per import)
        dst.append(n.attrs[at].ints[k])
    return True


def _a_reals(buf: List[UInt8], n: RawNode, name: String, mut dst: List[Float64]) raises -> Bool:
    """A FLOATS attribute `name`, or its `<name>_as_tensor` TENSOR (float or double), into `dst` as float64 (exact);
    False when neither is given. Both given is refused (ONNX allows one)."""
    var at = _attr_at(n, name)
    var tat = _attr_at(n, name + "_as_tensor")
    if at >= 0 and tat >= 0:
        raise _refuse(n, "both " + name + " and " + name + "_as_tensor are given")
    if tat >= 0:
        if len(n.attrs[tat].t) == 0:
            raise _refuse(n, name + "_as_tensor holds no tensor")
        onnx_tensor_reals(buf, n.attrs[tat].t[0], name + "_as_tensor", dst)
        return True
    if at < 0:
        return False
    if len(n.attrs[at].t) > 0:
        onnx_tensor_reals(buf, n.attrs[at].t[0], name, dst)
        return True
    for k in range(len(n.attrs[at].floats)):  # cpu-route: model file parsing (one attribute's values, once per import)
        dst.append(Float64(n.attrs[at].floats[k]))
    return True


def _a_texts(buf: List[UInt8], n: RawNode, name: String, mut dst: List[String]) raises -> Bool:
    var at = _attr_at(n, name)
    if at < 0:
        return False
    for k in range(len(n.attrs[at].str_off)):  # cpu-route: model file parsing (one attribute's strings)
        dst.append(onnx_text(buf, n.attrs[at].str_off[k], n.attrs[at].str_n[k]))
    return True


def _a_tensor_reals(buf: List[UInt8], n: RawNode, name: String, mut dst: List[Float64]) raises -> Bool:
    """A TENSOR attribute `name` (TreeEnsemble v5's nodes_splits, leaf_weights) as float64 values."""
    var at = _attr_at(n, name)
    if at < 0:
        return False
    if len(n.attrs[at].t) == 0:
        raise _refuse(n, name + " holds no tensor")
    onnx_tensor_reals(buf, n.attrs[at].t[0], name, dst)
    return True


# ---- float32 words


def _is_f32(v: Float64) -> Bool:
    """`v` is a finite float32 value."""
    if v != v:
        return False
    if v > _F32_MAX or v < -_F32_MAX:
        return False
    return Float64(Float32(v)) == v


def _next_down(f: Float32) -> Float32:
    """The float32 just below `f` (finite `f`)."""
    if f == Float32(0):
        return bitcast[DType.float32](UInt32(0x80000001))  # the negative smallest subnormal
    var bits = bitcast[DType.uint32](f)
    if f > Float32(0):
        return bitcast[DType.float32](bits - UInt32(1))
    return bitcast[DType.float32](bits + UInt32(1))


def _down32(v: Float64) -> Float32:
    """The largest float32 not above `v` (`v` finite)."""
    var f = Float32(v)
    if Float64(f) > v:
        f = _next_down(f)
    return f


def _below32(v: Float64) -> Float32:
    """The largest float32 strictly below `v` (`v` finite)."""
    var f = _down32(v)
    if Float64(f) == v:
        f = _next_down(f)
    return f


def _pow2(e: Int) -> Float64:
    """2**e as a float64 for -1022 <= e <= 1023 (0 below, inf above)."""
    if e < -1022:
        return 0.0
    if e > 1023:
        return Float64(1.0) / Float64(0.0)
    return bitcast[DType.float64](UInt64(e + 1023) << UInt64(52))


def _scaled(w: Float64, scale: Int, mut exact: Bool) -> Float64:
    """scale * w for a float32 value `w` and a count `scale` >= 1, as float64: exact when the product has at most 53
    significant bits (an integer product of the 24-bit significand), else the rounded product with `exact` False."""
    if scale == 1 or w == 0.0:
        return w
    if not _is_f32(w):
        exact = False
        return w * Float64(scale)
    var bits = bitcast[DType.uint32](Float32(w))
    var e = Int((bits >> UInt32(23)) & UInt32(0xFF))
    var m = Int(bits & UInt32(0x7FFFFF))
    if e == 0:
        e = 1  # a subnormal: no implicit bit
    else:
        m += 1 << 23
    var p = m * scale  # < 2**24 * 2**31: fits an Int
    var shift = e - 150  # w = m * 2**(e - 127 - 23)
    while p > 0 and p % 2 == 0:  # small-loop(at most 55 bits)
        p //= 2
        shift += 1
    if p >= (1 << 53):
        exact = False
        return w * Float64(scale)
    var value = Float64(p) * _pow2(shift)
    return -value if (bits & UInt32(0x80000000)) != 0 else value


def _sum2(a: Float64, b: Float64, mut exact: Bool) -> Float64:
    """a + b as float64, `exact` False when the sum rounded (Knuth's two-sum error term is not 0)."""
    var s = a + b
    var bb = s - a
    var err = (a - (s - bb)) + (b - bb)
    if err != 0.0:
        exact = False
    return s


# ---- a Scaler in front of a tree ensemble (audit onnx-ext, 2026-12-11)
#
# skl2onnx writes a scikit-learn Pipeline(StandardScaler, a forest) as one graph: an ai.onnx.ml Scaler (y = (x -
# offset) * scale, float32 arithmetic) whose output is the tree ensemble's input. Mojolearn has no Pipeline estimator
# (no schema class composes a transformer before an estimator), but a tree tests one feature against a threshold, and
# y_f(x) = fl32(fl32(x - offset_f) * scale_f) is monotone in x (each rounded step is monotone; non-decreasing for
# scale_f > 0, non-increasing for scale_f < 0; never NaN for finite x: an overflow is an infinity, times a finite
# nonzero scale an infinity). So the set of finite float32 x with y_f(x) <= t is a down-set (scale_f > 0) or an
# up-set (scale_f < 0) of the float32 line, and ONE float32 test on x itself decides it EXACTLY: x <= X* with X* the
# largest x in the set, or, for an up-set starting at X_min, NOT (x <= the float32 just below X_min) (the children
# swapped). The fold finds X* by a bisection over the float32 line (32 steps of two float32 operations per node,
# once per import). The imported forest is then the pipeline's whole function, the same answer as the file for every
# finite float32 x, on every column (the forest's own `identical` subnormal-band rule applies to the folded test).
# A Scaler before any other model (a linear model: its folded weights are not exact) stays refused in words.


struct _Fold(Movable):
    """The Scaler folded into a tree ensemble's tests: per-feature float32 offset and scale (empty: no Scaler)."""
    var offset: List[Float32]
    var scale: List[Float32]

    def __init__(out self):
        self.offset = List[Float32]()
        self.scale = List[Float32]()

    def given(self) -> Bool:
        return len(self.scale) > 0


def _fold_key(f: Float32) -> Int:
    """A finite float32's place on the ordered float32 line (-0 and +0 one place)."""
    var bits = Int(bitcast[DType.uint32](f))
    if bits >= 0x80000000:
        return -(bits - 0x80000000)
    return bits


def _fold_value(key: Int) -> Float32:
    """The float32 at place `key` of the ordered float32 line (`_fold_key`'s inverse; place 0 is +0)."""
    if key < 0:
        return bitcast[DType.float32](UInt32(0x80000000 + (-key)))
    return bitcast[DType.float32](UInt32(key))


def _fold_y(x: Float32, o: Float32, s: Float32) -> Float32:
    """ONNX Scaler's float32 output for one feature: (x - offset) * scale, each step rounded to float32."""
    var d = x - o
    return d * s


def _fold_scaler(buf: List[UInt8], n: RawNode, width: Int) raises -> _Fold:
    """The Scaler node `n`'s offset and scale (one value, or one per feature of `width`), each a finite float32, every
    scale nonzero (a zero scale makes the feature a constant, which a forest test has no form for): else refused."""
    var offset = List[Float64]()
    var scale = List[Float64]()
    _ = _a_reals(buf, n, String("offset"), offset)
    _ = _a_reals(buf, n, String("scale"), scale)
    var d = width
    if d < 1:
        d = max(len(offset), len(scale))
    if d < 1:
        raise _refuse(n, "has no offset, no scale and no static input width")
    if (len(offset) != 1 and len(offset) != d and len(offset) != 0) or (len(scale) != 1 and len(scale) != d
            and len(scale) != 0):
        raise _refuse(n, "offset and scale hold one value or one value per feature (" + String(d) + ")")
    var out = _Fold()
    for j in range(d):  # cpu-route: model file parsing (one value per feature, once per import)
        var o = Float64(0.0)
        if len(offset) == 1:
            o = offset[0]
        elif len(offset) > 0:
            o = offset[j]
        var s = Float64(1.0)
        if len(scale) == 1:
            s = scale[0]
        elif len(scale) > 0:
            s = scale[j]
        if not _is_f32(o) or not _is_f32(s) or s == 0.0:
            raise _refuse(n, "offset " + String(o) + " and scale " + String(s) + " of feature " + String(j)
                + " before a tree ensemble: a forest folds a Scaler of finite float32 values and a nonzero scale")
        out.offset.append(Float32(o))
        out.scale.append(Float32(s))
    return out^


def _fold_test(n: RawNode, fold: _Fold, f: Int, t: Float32, mut swap: Bool) raises -> Float32:
    """The float32 test on x itself equal to the Scaler's `y_f(x) <= t` for every finite float32 x (the section note):
    `x <= X*`, or `NOT (x <= X)` with `swap` flipped (the children exchanged). A set holding every finite x is
    `x <= F32_MAX`; an empty one is `NOT (x <= F32_MAX)`. Once per node, once per import."""
    if f >= len(fold.scale):
        raise _refuse(n, "a node reads feature " + String(f) + " of the Scaler's " + String(len(fold.scale)))
    var o = fold.offset[f]
    var s = fold.scale[f]
    var top = Float32(_F32_MAX)
    var lo = _fold_key(-top)
    var hi = _fold_key(top)
    var at_lo: Bool = Bool(_fold_y(-top, o, s) <= t)
    var at_hi: Bool = Bool(_fold_y(top, o, s) <= t)
    if at_lo and at_hi:
        return top  # every finite x (the set is the whole line: y is monotone)
    if not at_lo and not at_hi:
        swap = not swap
        return top  # no finite x: every row takes the other child
    if at_lo:
        # scale > 0: a down-set [-F32_MAX .. X*]; invariant y(lo) <= t < y(hi)
        while hi - lo > 1:  # small-loop(a bisection of the float32 line: at most 32 steps)
            var mid = lo + (hi - lo) // 2
            if _fold_y(_fold_value(mid), o, s) <= t:
                lo = mid
            else:
                hi = mid
        return _fold_value(lo)
    # scale < 0: an up-set [X_min .. F32_MAX]; invariant y(lo) > t >= y(hi); the test is NOT (x <= below X_min)
    while hi - lo > 1:  # small-loop(a bisection of the float32 line: at most 32 steps)
        var mid = lo + (hi - lo) // 2
        if _fold_y(_fold_value(mid), o, s) <= t:
            hi = mid
        else:
            lo = mid
    swap = not swap
    return _fold_value(lo)


def _fold_source(g: RawGraph, ens: Int) -> Int:
    """The Scaler node whose output feeds tree ensemble node `ens` (directly, or through Identity and Casts to float
    or double, which keep the Scaler's float32 values exactly): its index, -1 when none."""
    var name = g.nodes[ens].inputs[0].copy() if len(g.nodes[ens].inputs) > 0 else String("")
    for _ in range(4):  # small-loop(a short chain of Identity / Cast nodes)
        var producer = -1
        for i in range(len(g.nodes)):  # small-loop(the graph's nodes: a few)
            if len(g.nodes[i].outputs) > 0 and g.nodes[i].outputs[0] == name:
                producer = i
                break
        if producer < 0:
            return -1
        ref p = g.nodes[producer]
        if p.domain == ONNX_ML_DOMAIN and p.op == "Scaler":
            return producer
        if not _default_domain(p) or len(p.inputs) < 1:
            return -1
        if p.op == "Cast":
            var to = _a_int(p, String("to"), 0)
            if to != ONNX_FLOAT and to != 11:
                return -1
        elif p.op != "Identity":
            return -1
        name = p.inputs[0].copy()
    return -1


# ---- the graph around the model node


def _model_op(n: RawNode) -> Bool:
    if n.domain != ONNX_ML_DOMAIN:
        return False
    return (n.op == "TreeEnsembleRegressor" or n.op == "TreeEnsembleClassifier" or n.op == "TreeEnsemble"
            or n.op == "LinearRegressor" or n.op == "LinearClassifier" or n.op == "Scaler" or n.op == "Normalizer"
            or n.op == "Imputer" or n.op == "OneHotEncoder" or n.op == "LabelEncoder")


def _default_domain(n: RawNode) -> Bool:
    return n.domain.byte_length() == 0 or n.domain == "ai.onnx"


def _input_is_f32(g: RawGraph, name: String) -> Bool:
    """The model node's X is float32: a graph input of elem_type FLOAT, or a Cast to FLOAT."""
    for i in range(len(g.inputs)):  # small-loop(the graph's inputs)
        if g.inputs[i].name == name:
            return g.inputs[i].has_type and g.inputs[i].elem_type == ONNX_FLOAT
    for i in range(len(g.nodes)):  # small-loop(the graph's nodes: a few)
        ref n = g.nodes[i]
        if _default_domain(n) and n.op == "Cast" and len(n.outputs) > 0 and n.outputs[0] == name:
            return _a_int(n, String("to"), 0) == ONNX_FLOAT
    return False


def _input_width(g: RawGraph, name: String) -> Int:
    """The static last extent of the graph input `name` (-1 when not static or not a graph input)."""
    for i in range(len(g.inputs)):  # small-loop(the graph's inputs)
        if g.inputs[i].name == name:
            ref vi = g.inputs[i]
            var r = len(vi.dim_kind)
            if r >= 1 and vi.dim_kind[r - 1] == 1:
                return vi.dim_val[r - 1]
    return -1


def _const_scalar(g: RawGraph, buf: List[UInt8], name: String, mut value: Float64) raises -> Bool:
    """`name` is an initializer (or a Constant node's output) of one float or double value: True with it."""
    for i in range(len(g.inits)):  # small-loop(the graph's initializers: a few)
        if g.inits[i].name == name:
            var vals = List[Float64]()
            onnx_tensor_reals(buf, g.inits[i], name, vals)
            if len(vals) != 1:
                return False
            value = vals[0]
            return True
    for i in range(len(g.nodes)):  # small-loop(the graph's nodes: a few)
        ref n = g.nodes[i]
        if _default_domain(n) and n.op == "Constant" and len(n.outputs) > 0 and n.outputs[0] == name:
            var at = _attr_at(n, String("value"))
            if at >= 0 and len(n.attrs[at].t) > 0:
                var vals = List[Float64]()
                onnx_tensor_reals(buf, n.attrs[at].t[0], name, vals)
                if len(vals) != 1:
                    return False
                value = vals[0]
                return True
            var fat = _attr_at(n, String("value_float"))
            if fat >= 0 and n.attrs[fat].has_f:
                value = Float64(n.attrs[fat].f)
                return True
    return False


struct _Around(Movable):
    """What the nodes around the model node say: the tree classifier's Div by the tree count (its divisor, 0: none),
    a Normalizer L1 after a LinearClassifier."""
    var divisor: Float64
    var l1: Bool

    def __init__(out self):
        self.divisor = 0.0
        self.l1 = False


def _around(buf: List[UInt8], g: RawGraph, model: Int, folded: Int = -1) raises -> _Around:
    """Every node but the model node must be a node that maps (module note), else refused naming it. `folded` (audit
    onnx-ext): the Scaler folded into the tree ensemble's tests (-1: none), which is part of the model."""
    var out = _Around()
    ref m = g.nodes[model]
    for i in range(len(g.nodes)):  # small-loop(the graph's nodes: a few)
        if i == model or i == folded:
            continue
        ref n = g.nodes[i]
        if _default_domain(n):
            if n.op == "Cast" and len(n.outputs) > 0 and (
                    (len(m.inputs) > 0 and n.outputs[0] == m.inputs[0])
                    or (folded >= 0 and len(g.nodes[folded].inputs) > 0 and n.outputs[0] == g.nodes[folded].inputs[0])):
                # audit onnx-port: a Cast feeding the model is part of what the model computes: to float or double
                # maps (a double row is the input rule's case), a Cast to an integer type truncates X: refused
                var to = _a_int(n, String("to"), 0)
                if to != ONNX_FLOAT and to != 11:
                    raise _refuse(n, "casts the model's input to ONNX type " + String(to) + ", not float or double")
                continue
            if n.op == "Cast" or n.op == "Identity" or n.op == "Constant":
                continue
            if n.op == "Div" and m.op == "TreeEnsembleClassifier" and len(m.outputs) > 1 and len(n.inputs) == 2 and (
                    n.inputs[0] == m.outputs[1]):
                var d = 0.0
                if not _const_scalar(g, buf, n.inputs[1], d):
                    raise _refuse(n, "divides the scores by a value that is not one constant")
                out.divisor = d
                continue
            raise _refuse(n, "is not a node Mojolearn maps around a classical model (Cast, Identity, ZipMap, and a "
                + "Normalizer L1 or a Div by the tree count as the export writes them); a neural network imports "
                + "with import_model")
        if n.domain == ONNX_ML_DOMAIN:
            if n.op == "ZipMap":
                continue
            if n.op == "Normalizer" and m.op == "LinearClassifier":
                # audit onnx-port: only the classifier's own probabilities (an L1 over X before the classifier is a
                # pipeline step, which would otherwise be dropped silently)
                if len(n.inputs) < 1 or len(m.outputs) < 2 or n.inputs[0] != m.outputs[1]:
                    raise _refuse(n, "is not applied to the classifier's probabilities; a Normalizer before a model "
                        + "is a pipeline of several ONNX-ML models, which is not imported as one estimator")
                if _a_text(buf, n, String("norm"), String("MAX")) != "L1":
                    raise _refuse(n, "a Normalizer after the classifier maps only as norm 'L1'")
                out.l1 = True
                continue
            if _model_op(n):
                raise _refuse(n, "is a second model node: a pipeline of several ONNX-ML models is not imported as "
                    + "one estimator; import each model on its own")
            raise _refuse(n, "this ai.onnx.ml operator has no Mojolearn import in this version (the models imported: "
                + String(_IMPORTED) + ")")
        raise _refuse(n, "is in the domain '" + n.domain + "', which a classical model import does not read")
    return out^


def _translate(buf: List[UInt8], g: RawGraph, meta: _Meta, expected: String, mut file: List[UInt8],
              mut load: ArchiveLoad) raises -> Int:
    """The graph's one model node as the Mojolearn model file of its estimator (`file`, ONNX_ML_FILE), or, for an
    estimator with no model file format (Normalizer, Scaler as StandardScaler), as the load the one tail makes
    (`load`, ONNX_ML_LOAD; core/archive_member_common.mojo `archive_load_state`). A Normalizer is the model node only
    when no other model node is there (after a LinearClassifier it is that classifier's post-processing)."""
    var model = -1
    var normalizer = -1
    # audit onnx-ext: a Scaler whose output is a tree ensemble's input (skl2onnx's Pipeline(StandardScaler, forest)) is
    # folded into the ensemble's tests (section note "a Scaler in front of a tree ensemble"), so it is not a second
    # model node; any other pair of model nodes is still refused below
    var folded = -1
    for i in range(len(g.nodes)):  # small-loop(the graph's nodes: a few)
        ref e = g.nodes[i]
        if e.domain == ONNX_ML_DOMAIN and (e.op == "TreeEnsembleRegressor" or e.op == "TreeEnsembleClassifier"
                                           or e.op == "TreeEnsemble"):
            folded = _fold_source(g, i)
            break
    for i in range(len(g.nodes)):  # small-loop(the graph's nodes: a few)
        if i == folded:
            continue
        if _model_op(g.nodes[i]):
            if g.nodes[i].op == "Normalizer":
                if normalizer >= 0:
                    raise _refuse(g.nodes[i], "is a second Normalizer")
                normalizer = i
                continue
            if model >= 0:
                raise _refuse(g.nodes[i], "is a second model node: a pipeline of several ONNX-ML models is not "
                    + "imported as one estimator; import each model on its own")
            model = i
    if model < 0:
        model = normalizer
    elif normalizer >= 0 and g.nodes[model].op != "LinearClassifier":
        raise _refuse(g.nodes[normalizer], "is a second model node: a pipeline of several ONNX-ML models is not "
            + "imported as one estimator; import each model on its own")
    if model < 0:
        for i in range(len(g.nodes)):  # small-loop(the graph's nodes: a few)
            if g.nodes[i].domain == ONNX_ML_DOMAIN and g.nodes[i].op != "ZipMap":
                raise _refuse(g.nodes[i], "this ai.onnx.ml operator has no Mojolearn import in this version (the "
                    + "models imported: " + String(_IMPORTED) + ")")
        raise Error("ValueError: mojolearn: the ONNX model holds no ai.onnx.ml model node Mojolearn imports ("
            + String(_IMPORTED) + "); a neural network graph imports with import_model")
    var around = _around(buf, g, model, folded)
    ref n = g.nodes[model]
    if len(n.inputs) < 1:
        raise _refuse(n, "has no input")
    var fold = _Fold()
    if folded >= 0:
        # audit onnx-ext: the model's X is the Scaler's input (its float32 rule and its width), the Scaler folded
        ref sc = g.nodes[folded]
        if len(sc.inputs) < 1:
            raise _refuse(sc, "has no input")
        if not _input_is_f32(g, sc.inputs[0]):
            _inexact(sc, "its input X is not float32 (Mojolearn's estimators read float32 X, so a double row is "
                + "rounded before the model reads it)")
        var sc_width = _input_width(g, sc.inputs[0])
        fold = _fold_scaler(buf, sc, sc_width)
        var members = _forest_file(buf, n, meta, expected, max(sc_width, len(fold.scale)), around, fold)
        file = archive_zip_bytes(members)
        return ONNX_ML_FILE
    # audit onnx-port: the two encoders read labels / integer categories, not float32 X (their own input rules)
    if n.op == "LabelEncoder":
        load = _label_encoder_load(buf, n, expected)
        return ONNX_ML_LOAD
    if n.op == "OneHotEncoder":
        load = _onehot_load(buf, g, n, expected)
        return ONNX_ML_LOAD
    if not _input_is_f32(g, n.inputs[0]):
        _inexact(n, "its input X is not float32 (Mojolearn's estimators read float32 X, so a double row is rounded "
            + "before the model reads it)")
    var width = _input_width(g, n.inputs[0])
    if n.op == "Normalizer":
        load = _normalizer_load(buf, n, expected, width)
        return ONNX_ML_LOAD
    if n.op == "Scaler":
        load = _scaler_load(buf, n, meta, expected, width)
        return ONNX_ML_LOAD
    if n.op == "Imputer":
        load = _imputer_load(buf, n, expected, width)
        return ONNX_ML_LOAD
    var members: List[NativeArchiveMember]
    if n.op == "TreeEnsembleRegressor" or n.op == "TreeEnsembleClassifier" or n.op == "TreeEnsemble":
        members = _forest_file(buf, n, meta, expected, width, around, fold)
    elif n.op == "LinearRegressor":
        members = _linear_file(buf, n, meta, expected, width)
    else:
        members = _logistic_file(buf, n, meta, expected, width, around)
    file = archive_zip_bytes(members)
    return ONNX_ML_FILE


def _mode_text(meta: _Meta) -> String:
    """The saved numeric mode: the export's, else this library's own."""
    var saved = meta.get(String(ONNX_META_MODE))
    if saved == "fast" or saved == "identical":
        return saved^
    comptime if _IDENTICAL:
        return String("identical")
    else:
        return String("fast")


# ---- trees


struct _Trees(Movable):
    """The trees as references: an internal node i (feature, threshold, mode, missing track, true / false child) or a
    leaf j (k values); a child or a root is `2 * index + 1` for a leaf, `2 * index` for an internal node."""
    var feat: List[Int]
    var thr: List[Float64]
    var mode: List[Int]
    var track: List[Int]
    var yes: List[Int]
    var no: List[Int]
    var leaves: List[Float64]
    var leaf_count: Int
    var roots: List[Int]
    var k: Int

    def __init__(out self, k: Int):
        self.feat = List[Int]()
        self.thr = List[Float64]()
        self.mode = List[Int]()
        self.track = List[Int]()
        self.yes = List[Int]()
        self.no = List[Int]()
        self.leaves = List[Float64]()
        self.leaf_count = 0
        self.roots = List[Int]()
        self.k = k

    def leaf(mut self) -> Int:
        """A new leaf of k zero values; its reference."""
        for _ in range(self.k):  # small-loop(a leaf's values)
            self.leaves.append(0.0)
        self.leaf_count += 1
        return 2 * (self.leaf_count - 1) + 1


def _mode_word(n: RawNode, text: String) raises -> Int:
    if text == "BRANCH_LEQ":
        return _MODE_LEQ
    if text == "BRANCH_LT":
        return _MODE_LT
    if text == "BRANCH_GTE":
        return _MODE_GTE
    if text == "BRANCH_GT":
        return _MODE_GT
    raise _refuse(n, "nodes_modes " + text + " has no Mojolearn form (the forest tests x <= t: BRANCH_LEQ, "
        + "BRANCH_LT, BRANCH_GTE and BRANCH_GT map)")


def _key(n: RawNode, tree: Int, node: Int) raises -> Int:
    if tree < 0 or node < 0 or tree > 2147483647 or node > 2147483647:
        raise _refuse(n, "a tree or node id outside 0 .. 2**31 - 1")
    return (tree << 32) | node


def _legacy_trees(buf: List[UInt8], n: RawNode, classifier: Bool, k: Int) raises -> _Trees:
    """TreeEnsembleRegressor / TreeEnsembleClassifier (ai.onnx.ml v1 / v3) as references, trees in ascending tree id
    (the export writes tree t with id t, so a round trip keeps the order of the forest's sum)."""
    var tree_ids = List[Int]()
    var node_ids = List[Int]()
    var feats = List[Int]()
    var values = List[Float64]()
    var modes = List[String]()
    var yes_ids = List[Int]()
    var no_ids = List[Int]()
    var tracks = List[Int]()
    if not _a_ints(buf, n, String("nodes_treeids"), tree_ids) or not _a_ints(buf, n, String("nodes_nodeids"), node_ids):
        raise _refuse(n, "has no nodes_treeids / nodes_nodeids")
    var count = len(tree_ids)
    _ = _a_ints(buf, n, String("nodes_featureids"), feats)
    _ = _a_reals(buf, n, String("nodes_values"), values)
    _ = _a_texts(buf, n, String("nodes_modes"), modes)
    _ = _a_ints(buf, n, String("nodes_truenodeids"), yes_ids)
    _ = _a_ints(buf, n, String("nodes_falsenodeids"), no_ids)
    _ = _a_ints(buf, n, String("nodes_missing_value_tracks_true"), tracks)
    if (len(node_ids) != count or len(feats) != count or len(values) != count or len(modes) != count
            or len(yes_ids) != count or len(no_ids) != count or (len(tracks) != 0 and len(tracks) != count)):
        raise _refuse(n, "its nodes_* attributes are not all of one length")
    var trees = _Trees(k)
    var slot = Dict[Int, Int]()  # (tree, node) -> reference
    var ordered = List[Int]()    # the distinct tree ids (sorted ascending below)
    var seen_tree = Dict[Int, Bool]()
    for i in range(count):  # cpu-route: model file parsing (the nodes, once per import)
        var key = _key(n, tree_ids[i], node_ids[i])
        if slot.get(key):
            raise _refuse(n, "names node " + String(node_ids[i]) + " of tree " + String(tree_ids[i]) + " twice")
        if modes[i] == "LEAF":
            slot[key] = trees.leaf()
        else:
            var mode = _mode_word(n, modes[i])
            trees.feat.append(feats[i])
            trees.thr.append(values[i])
            trees.mode.append(mode)
            trees.track.append(tracks[i] if len(tracks) > 0 else 0)
            trees.yes.append(-1)
            trees.no.append(-1)
            slot[key] = 2 * (len(trees.feat) - 1)
        if not seen_tree.get(tree_ids[i]):
            seen_tree[tree_ids[i]] = True
            ordered.append(tree_ids[i])
    # the children, and which nodes are children (a tree's root is its one node no node names as a child)
    var child = Dict[Int, Bool]()
    for i in range(count):  # cpu-route: model file parsing (the nodes, once per import)
        if modes[i] == "LEAF":
            continue
        var own = slot.get(_key(n, tree_ids[i], node_ids[i]))
        var at = own.value() // 2
        var y = slot.get(_key(n, tree_ids[i], yes_ids[i]))
        var f = slot.get(_key(n, tree_ids[i], no_ids[i]))
        if not y or not f:
            raise _refuse(n, "node " + String(node_ids[i]) + " of tree " + String(tree_ids[i]) + " names a child "
                + "that is not a node of its tree")
        trees.yes[at] = y.value()
        trees.no[at] = f.value()
        child[_key(n, tree_ids[i], yes_ids[i])] = True
        child[_key(n, tree_ids[i], no_ids[i])] = True
    # each tree's root, in one pass over the nodes
    var root_of = Dict[Int, Int]()  # tree id -> its root's reference
    for i in range(count):  # cpu-route: model file parsing (the nodes, once per import)
        var key = _key(n, tree_ids[i], node_ids[i])
        if child.get(key):
            continue
        if root_of.get(tree_ids[i]):
            raise _refuse(n, "tree " + String(tree_ids[i]) + " has more than one root")
        var found = slot.get(key)
        root_of[tree_ids[i]] = found.value()
    sort_ints(ordered)
    for t in range(len(ordered)):  # small-loop(the trees)
        var root = root_of.get(ordered[t])
        if not root:
            raise _refuse(n, "tree " + String(ordered[t]) + " has no root (its children form a cycle)")
        trees.roots.append(root.value())
    # the leaf weights: (tree, node, target or class, weight), summed per leaf as ONNX sums them
    var w_tree = List[Int]()
    var w_node = List[Int]()
    var w_id = List[Int]()
    var w_val = List[Float64]()
    var stem = String("class_") if classifier else String("target_")
    _ = _a_ints(buf, n, stem + "treeids", w_tree)
    _ = _a_ints(buf, n, stem + "nodeids", w_node)
    _ = _a_ints(buf, n, stem + "ids", w_id)
    _ = _a_reals(buf, n, stem + "weights", w_val)
    if len(w_node) != len(w_tree) or len(w_id) != len(w_tree) or len(w_val) != len(w_tree):
        raise _refuse(n, "its " + stem + "* attributes are not all of one length")
    for i in range(len(w_tree)):  # cpu-route: model file parsing (the leaf weights, once per import)
        var ref_ = slot.get(_key(n, w_tree[i], w_node[i]))
        if not ref_:
            raise _refuse(n, "a weight names node " + String(w_node[i]) + " of tree " + String(w_tree[i])
                + ", which is not a node")
        var r = ref_.value()
        if r % 2 == 0:
            raise _refuse(n, "a weight names node " + String(w_node[i]) + " of tree " + String(w_tree[i])
                + ", which is not a leaf")
        if w_id[i] < 0 or w_id[i] >= k:
            raise _refuse(n, "a weight names " + (String("class ") if classifier else String("target ")) + String(w_id[i])
                + " of " + String(k))
        var at = (r // 2) * k + w_id[i]
        var exact = True
        trees.leaves[at] = _sum2(trees.leaves[at], w_val[i], exact)
        if not exact:
            _inexact(n, "two weights of one leaf sum to a value float64 rounds")
    return trees^


def _v5_trees(buf: List[UInt8], n: RawNode) raises -> _Trees:
    """TreeEnsemble (ai.onnx.ml v5): internal nodes and leaves by index, trees from tree_roots; one target."""
    var feats = List[Int]()
    var splits = List[Float64]()
    var modes = List[Int]()
    var yes_ids = List[Int]()
    var yes_leaf = List[Int]()
    var no_ids = List[Int]()
    var no_leaf = List[Int]()
    var tracks = List[Int]()
    var targets = List[Int]()
    var weights = List[Float64]()
    var roots = List[Int]()
    _ = _a_ints(buf, n, String("nodes_featureids"), feats)
    _ = _a_tensor_reals(buf, n, String("nodes_splits"), splits)
    _ = _a_ints(buf, n, String("nodes_modes"), modes)
    _ = _a_ints(buf, n, String("nodes_truenodeids"), yes_ids)
    _ = _a_ints(buf, n, String("nodes_trueleafs"), yes_leaf)
    _ = _a_ints(buf, n, String("nodes_falsenodeids"), no_ids)
    _ = _a_ints(buf, n, String("nodes_falseleafs"), no_leaf)
    _ = _a_ints(buf, n, String("nodes_missing_value_tracks_true"), tracks)
    _ = _a_ints(buf, n, String("leaf_targetids"), targets)
    _ = _a_tensor_reals(buf, n, String("leaf_weights"), weights)
    _ = _a_ints(buf, n, String("tree_roots"), roots)
    var count = len(feats)
    if (len(splits) != count or len(yes_ids) != count or len(no_ids) != count or len(yes_leaf) != count
            or len(no_leaf) != count or (len(modes) != 0 and len(modes) != count)
            or (len(tracks) != 0 and len(tracks) != count)):
        raise _refuse(n, "its nodes_* attributes are not all of one length")
    if len(targets) != len(weights):
        raise _refuse(n, "leaf_targetids and leaf_weights are not of one length")
    var trees = _Trees(1)
    for j in range(len(weights)):  # cpu-route: model file parsing (the leaves, once per import)
        if targets[j] != 0:
            raise _refuse(n, "a leaf of target " + String(targets[j]) + ": Mojolearn's forest regressors predict "
                + "one target")
        _ = trees.leaf()
        trees.leaves[j] = weights[j]
    for i in range(count):  # cpu-route: model file parsing (the nodes, once per import)
        var mode = modes[i] if len(modes) > 0 else 0
        if mode > _MODE_GT or mode < 0:
            raise _refuse(n, "nodes_modes " + String(mode) + " (BRANCH_EQ, BRANCH_NEQ or BRANCH_MEMBER) has no "
                + "Mojolearn form (the forest tests x <= t)")
        trees.feat.append(feats[i])
        trees.thr.append(splits[i])
        trees.mode.append(mode)
        trees.track.append(tracks[i] if len(tracks) > 0 else 0)
        var y = yes_ids[i]
        var f = no_ids[i]
        var y_leaf = yes_leaf[i] != 0
        var f_leaf = no_leaf[i] != 0
        if y < 0 or f < 0 or (y_leaf and y >= len(weights)) or (not y_leaf and y >= count) or (
                f_leaf and f >= len(weights)) or (not f_leaf and f >= count):
            raise _refuse(n, "node " + String(i) + " names a child out of range")
        trees.yes.append(2 * y + 1 if y_leaf else 2 * y)
        trees.no.append(2 * f + 1 if f_leaf else 2 * f)
    for t in range(len(roots)):  # small-loop(the trees)
        if roots[t] < 0 or roots[t] >= count:
            raise _refuse(n, "tree_roots names node " + String(roots[t]) + " of " + String(count))
        trees.roots.append(2 * roots[t])
    return trees^


struct _Layout(Movable):
    """The forest file's arrays (xtrees/archive_member_trees.mojo: offsets, colid, quesval, left_child, leaves)."""
    var offsets: List[Int]
    var colid: List[Int]
    var quesval: List[Float64]
    var left: List[Int]
    var leaves: List[Float64]
    var depth: Int

    def __init__(out self):
        self.offsets = List[Int]()
        self.colid = List[Int]()
        self.quesval = List[Float64]()
        self.left = List[Int]()
        self.leaves = List[Float64]()
        self.depth = 0


def _layout(n: RawNode, trees: _Trees, scale: Int, base: List[Float64], features: Int, own: Bool,
            fold: _Fold) raises -> _Layout:
    """Each tree laid out breadth-first as the forest holds it (a node's children side by side, the left one the
    `x <= t` branch), every threshold as its float32 test (module note), every leaf value `scale * w + base`
    (float32). A child named twice is laid out twice (a shared subtree), a loop refused by the node bound.
    THE LAYOUT IS THE BUILDER'S (audit onnx-port): the forest builder grows a tree from a FIFO work queue and appends
    a split node's two children at the end (ensemble/decisiontree/batched_levelalgo/builder.mojo:287-292, :476), so
    its arrays are this breadth-first order; a Mojolearn forest written by core/onnx_ml_export.mojo (node id = array
    index) is laid out back into the same order, and export -> load -> export writes the same bytes (native check
    onnx_ml_roundtrip case 8). An imported model's state digest is of this canonical layout, a function of the file
    alone (an internal node's unused leaf values are 0). `own`: the file is a Mojolearn export (its metadata names
    the estimator)."""
    var out = _Layout()
    var bound = 1 << 26
    out.offsets.append(0)
    var k = trees.k
    for t in range(len(trees.roots)):  # driver-loop: over the trees, once per import
        var slots: List[Int] = [trees.roots[t]]
        var level: List[Int] = [0]
        var i = 0
        while i < len(slots):  # cpu-route: model file parsing (one tree's nodes, once per import)
            if len(out.colid) + len(slots) > bound:
                raise _refuse(n, "its trees hold more than " + String(bound) + " nodes laid out (shared children or "
                    + "a loop)")
            var r = slots[i]
            var d = level[i]
            out.depth = max(out.depth, d)
            if r % 2 == 1:
                out.colid.append(0)
                out.quesval.append(0.0)
                out.left.append(-1)
                var leaf = r // 2
                for c in range(k):  # small-loop(a leaf's values)
                    var exact = True
                    var v = _scaled(trees.leaves[leaf * k + c], scale, exact)
                    if len(base) > 0 and base[c] != 0.0:
                        v = _sum2(v, base[c], exact)
                    if not _is_f32(v):
                        exact = False
                    elif not own and v != 0.0 and abs(v) < 1.1754943508222875e-38:
                        # audit onnx-port: the forest's fold flushes a subnormal leaf to zero in `identical`
                        # (ensemble/forest_inference.mojo `forest_add`), so the leaf the file gives is not the one added
                        exact = False
                    if not exact:
                        _inexact(n, "a leaf value (" + String(trees.leaves[leaf * k + c]) + " scaled by "
                            + String(scale) + (String(" plus its base value") if len(base) > 0 else String(""))
                            + ") is not a float32")
                    out.leaves.append(Float64(Float32(v)))
            else:
                var node = r // 2
                var f = trees.feat[node]
                if f < 0 or f >= features:
                    raise _refuse(n, "a node reads feature " + String(f) + " of " + String(features))
                var v = trees.thr[node]
                var mode = trees.mode[node]
                if v != v:
                    raise _refuse(n, "a threshold is NaN")
                var swap = mode == _MODE_GTE or mode == _MODE_GT
                var t32: Float32
                if v > _F32_MAX:
                    # audit onnx-port: above every finite float32 (or +inf): every finite x passes x <= v and x < v
                    # and fails x >= v and x > v, and the forest's X is finite (its admission refuses NaN and
                    # infinity, core/member_host_surface.mojo `member_host_admit`), so F32_MAX is the exact test
                    t32 = Float32(_F32_MAX)
                elif v < -_F32_MAX:
                    _inexact(n, "a threshold (" + String(v) + ") is below the float32 range (no float32 test "
                        + "x <= t is false for every finite x)")
                    t32 = Float32(-_F32_MAX)
                else:
                    t32 = _down32(v) if (mode == _MODE_LEQ or mode == _MODE_GT) else _below32(v)
                    if Float64(t32) < -_F32_MAX:
                        _inexact(n, "a threshold (" + String(trees.thr[node]) + ") has no float32 test")
                        t32 = Float32(-_F32_MAX)
                if fold.given():
                    # audit onnx-ext: the Scaler in front (section note "a Scaler in front of a tree ensemble"): the
                    # test on the scaled y as one exact float32 test on x itself, its children swapped when the set is
                    # an up-set. A threshold outside the float32 range is not folded (a scaled x may overflow to an
                    # infinity, which such a threshold decides differently from F32_MAX)
                    if v > _F32_MAX or v < -_F32_MAX:
                        _inexact(n, "a threshold (" + String(v) + ") outside the float32 range behind a Scaler")
                    t32 = _fold_test(n, fold, f, t32, swap)
                # audit onnx-port: `identical` flushes a subnormal X to its signed zero before the compare
                # (ensemble/forest_inference.mojo `reached_leaf`, RF_INPUT: `ftz(x) <= t`). For a test t in the band
                # [-2**-126 .. 2**-126) other than the largest subnormal, some subnormal x and zero fall on opposite
                # sides of `x <= t`, which the flushed compare cannot tell apart: refused in `identical` (`fast`
                # does not flush), unless the file is a Mojolearn export (`own`: the forest the file restores was
                # grown and is read with the flush, so its own test is restored).
                var tb = bitcast[DType.uint32](t32) & UInt32(0x7FFFFFFF)
                if not own and tb < UInt32(0x00800000) and bitcast[DType.uint32](t32) != UInt32(0x007FFFFF):
                    _inexact(n, "a threshold (" + String(trees.thr[node]) + ") lies in the subnormal band, where "
                        + "numeric_mode 'identical' flushes a subnormal input to zero before the compare")
                # missing_value_tracks_true is honoured by construction, not mapped: the forest's admission refuses a
                # NaN (and an infinite) X before any compare, so no NaN reaches a node; the track never decides a
                # prediction the forest makes (audit onnx-port: the forest's own NaN order, a sign-bit NaN left, is
                # never reached either)
                out.colid.append(f)
                out.quesval.append(Float64(t32))
                out.left.append(len(slots))  # the tree-local index of the pair appended next
                for _ in range(k):  # small-loop(an internal node's unused leaf values)
                    out.leaves.append(0.0)
                if swap:
                    slots.append(trees.no[node])
                    slots.append(trees.yes[node])
                else:
                    slots.append(trees.yes[node])
                    slots.append(trees.no[node])
                level.append(d + 1)
                level.append(d + 1)
            i += 1
        out.offsets.append(out.offsets[len(out.offsets) - 1] + len(slots))
    return out^


def sort_ints(mut v: List[Int]):
    """Ascending insertion sort of a forest's tree ids, once per import: linear on ids already ascending (every writer
    we know, ours included, writes tree t as id t), quadratic only for a file that lists its trees out of order."""
    for i in range(1, len(v)):  # small-loop(the tree ids)
        var x = v[i]
        var j = i - 1
        while j >= 0 and v[j] > x:  # small-loop(the tree ids)
            v[j + 1] = v[j]
            j -= 1
        v[j + 1] = x


def _forest_class(n: RawNode, meta: _Meta, expected: String, classifier: Bool, trees: Int) raises -> String:
    """The class the forest loads as: `expected` (a class's own load), else the export's class, else DecisionTree*
    for one tree and RandomForest* otherwise; a class of another kind refused."""
    var kind = String("Classifier") if classifier else String("Regressor")
    var family: List[String] = ["RandomForest" + kind, "ExtraTrees" + kind, "DecisionTree" + kind]
    var wanted = expected.copy() if expected.byte_length() > 0 else meta.get(String(ONNX_META_ESTIMATOR))
    if wanted.byte_length() > 0:
        for i in range(len(family)):  # small-loop(three classes)
            if family[i] == wanted:
                if i == 2 and trees != 1:
                    raise _refuse(n, "holds " + String(trees) + " trees; a " + wanted + " holds one")
                return wanted^
        if expected.byte_length() > 0:
            raise Error("TypeError: the model file holds a tree ensemble " + kind.lower() + ", not a " + expected
                + ": load it as a RandomForest" + kind + " (its own class's load, or the load of any class)")
    if trees == 1:
        return family[2].copy()
    return family[0].copy()


def _labels(buf: List[UInt8], n: RawNode, mut ints: List[Int], mut texts: List[String]) raises -> Int:
    """Read the operator's integer or string class labels and check their order."""
    var int_name = String("classlabels_int64s")
    if n.op == "LinearClassifier" and _attr_at(n, String("classlabels_ints")) >= 0:
        if _attr_at(n, int_name) >= 0:
            raise _refuse(n, "gives both classlabels_ints and classlabels_int64s")
        int_name = String("classlabels_ints")
    # Earlier Mojolearn LinearClassifier exports used the tree spelling.
    var has_i = _a_ints(buf, n, int_name, ints)
    var has_s = _a_texts(buf, n, String("classlabels_strings"), texts)
    if has_i and has_s and len(ints) > 0 and len(texts) > 0:
        raise _refuse(n, "gives both " + int_name + " and classlabels_strings")
    var k = len(ints) if len(ints) > 0 else len(texts)
    if k < 2:
        raise _refuse(n, "has fewer than two class labels")
    for c in range(1, k):  # small-loop(the classes)
        var up = ints[c] > ints[c - 1] if len(ints) > 0 else texts[c] > texts[c - 1]
        if not up:
            raise _refuse(n, "its class labels are not strictly increasing; Mojolearn keeps classes_ sorted, and "
                + "reordering the scores would change which class wins a tie")
    return k


def _classes_member(meta: _Meta, ints: List[Int], texts: List[String]) -> NativeArchiveMember:
    """The file's class table: int64 labels (float64 when the export says the fit's labels were real), else str."""
    if len(ints) > 0:
        if meta.get(String(ONNX_META_CLASSES_DTYPE)) == "float64":
            var reals = List[Float64]()
            for c in range(len(ints)):  # small-loop(the classes)
                reals.append(Float64(ints[c]))
            return archive_f64_words(String("classes"), reals)
        return archive_i64_words(String("classes"), ints)
    var points = List[List[UInt32]]()
    for c in range(len(texts)):  # small-loop(the classes)
        var one = List[UInt32]()
        for point in texts[c].codepoints():  # small-loop(one class name's code points)
            one.append(UInt32(Int(point)))
        points.append(one^)
    return archive_unicode(String("classes"), points)


def _forest_file(buf: List[UInt8], n: RawNode, meta: _Meta, expected: String, width: Int,
                 around: _Around, fold: _Fold) raises -> List[NativeArchiveMember]:
    var classifier = n.op == "TreeEnsembleClassifier"
    var ints = List[Int]()
    var texts = List[String]()
    var k = 1
    if classifier:
        k = _labels(buf, n, ints, texts)
    var trees: _Trees
    var scale_sum = False
    if n.op == "TreeEnsemble":
        if _a_int(n, String("n_targets"), 1) != 1:
            raise _refuse(n, "n_targets " + String(_a_int(n, String("n_targets"), 1)) + ": Mojolearn's forest "
                + "regressors predict one target (a TreeEnsemble classifier, one target per class, is not mapped)")
        var agg = _a_int(n, String("aggregate_function"), 1)
        if agg != 0 and agg != 1:
            raise _refuse(n, "aggregate_function " + String(agg) + " (MIN or MAX) has no forest form")
        scale_sum = agg == 1
        if _a_int(n, String("post_transform"), 0) != 0:
            raise _refuse(n, "post_transform " + String(_a_int(n, String("post_transform"), 0)) + ": the forest "
                + "applies no link (NONE maps)")
        if _attr_at(n, String("membership_values")) >= 0:
            var mv = List[Float64]()
            _ = _a_tensor_reals(buf, n, String("membership_values"), mv)
            if len(mv) > 0:
                raise _refuse(n, "membership_values (BRANCH_MEMBER) have no forest form")
        trees = _v5_trees(buf, n)
    else:
        var post = _a_text(buf, n, String("post_transform"), String("NONE"))
        if post != "NONE":
            raise _refuse(n, "post_transform " + post + ": the forest applies no link (NONE maps)")
        if classifier:
            scale_sum = True  # TreeEnsembleClassifier sums its trees
        else:
            if _a_int(n, String("n_targets"), 1) != 1:
                raise _refuse(n, "n_targets " + String(_a_int(n, String("n_targets"), 1)) + ": Mojolearn's forest "
                    + "regressors predict one target")
            var agg = _a_text(buf, n, String("aggregate_function"), String("SUM"))
            if agg != "SUM" and agg != "AVERAGE":
                raise _refuse(n, "aggregate_function " + agg + " has no forest form (AVERAGE and SUM map)")
            scale_sum = agg == "SUM"
        trees = _legacy_trees(buf, n, classifier, k)
    var count = len(trees.roots)
    if count < 1:
        raise _refuse(n, "holds no tree")
    # base_values, one per target or class (the classifier's binary single-score form refused)
    var base = List[Float64]()
    _ = _a_reals(buf, n, String("base_values"), base)
    if len(base) != 0 and len(base) != k:
        raise _refuse(n, "base_values holds " + String(len(base)) + " values for " + String(k)
            + (String(" classes") if classifier else String(" target")))
    if classifier and k == 2:
        var ids = List[Int]()
        _ = _a_ints(buf, n, String("class_ids"), ids)
        var one = True
        for i in range(len(ids)):  # cpu-route: model file parsing (the class ids, once per import)
            one = one and ids[i] == ids[0]
        if one:
            raise _refuse(n, "the binary single-score form (one class id for two labels) follows ONNX Runtime's "
                + "binary rule, which has no forest form: write a score for each class")
    # the scale of the leaves: the forest averages its trees; ONNX SUM is the average of the leaves times the count
    var scale = count if scale_sum else 1
    if around.divisor != 0.0:
        if not classifier or around.divisor != Float64(count):
            raise _refuse(n, "its scores are divided by " + String(around.divisor) + ", not by its tree count "
                + String(count))
        scale = 1
        for c in range(len(base)):  # small-loop(the classes)
            if base[c] != 0.0:
                raise _refuse(n, "base_values with a Div by the tree count has no forest form")
    var features = width
    for i in range(len(trees.feat)):  # cpu-route: model file parsing (the nodes, once per import)
        features = max(features, trees.feat[i] + 1)
    if features < 1:
        features = 1
    var lay = _layout(n, trees, scale, base, features, meta.get(String(ONNX_META_ESTIMATOR)).byte_length() > 0,
                      fold)
    var est = _forest_class(n, meta, expected, classifier, count)
    var extra = est.startswith("ExtraTrees")
    var meta_words: List[Int] = [features, count, k]
    if extra:
        var forest_words = meta.get(String(ONNX_META_FOREST))
        var saved = forest_words.split(",")  # slices of forest_words, which outlives them
        if len(saved) == 6 and meta.get(String(ONNX_META_ESTIMATOR)) == est:
            for w in range(3, 6):  # small-loop(ExtraTrees' three fitted words)
                meta_words.append(atol(String(saved[w])))
        else:
            # not in the file: the depth the trees reach as both depth words, every feature as max_features
            meta_words.append(lay.depth)
            meta_words.append(lay.depth)
            meta_words.append(features)
    var admitted = List[NativeArchiveMember]()
    if classifier:
        admitted.append(_classes_member(meta, ints, texts))
    admitted.append(archive_i32_words(String("colid"), lay.colid))
    admitted.append(_f32_member(String("leaves"), lay.leaves, [len(lay.leaves)]))
    admitted.append(archive_i32_words(String("left_child"), lay.left))
    admitted.append(archive_i32_words(String("offsets"), lay.offsets))
    admitted.append(_f32_member(String("quesval"), lay.quesval, [len(lay.quesval)]))
    var file = native_archive_forest_members(admitted^, est, extra, False, meta_words)
    # the construct values (core/archive_member_module.mojo's params text: "name\tkind\tvalue" lines, '#' a comment):
    # the export's own, else the tree count; never empty (the reader refuses an empty text member)
    var params = String("")
    if meta.get(String(ONNX_META_ESTIMATOR)) == est:
        params = meta.get(String(ONNX_META_PARAMS))
    if params.byte_length() == 0:
        params = String("# imported from an ONNX model\n")
        if not est.startswith("DecisionTree"):
            params += "n_estimators\ti\t" + String(count) + "\n"
    archive_add_named(file, archive_string(String("params"), params))
    if classifier:
        _mark_codes(file, meta)
    return file^


def _f32_member(name: String, values: List[Float64], var shape: List[Int]) -> NativeArchiveMember:
    """A `<f4` member of float32 values (each value already a float32, widened), C order."""
    var bytes = List[UInt8](capacity=4 * len(values))
    for i in range(len(values)):  # cpu-route: model file writing (one member's values, once per import)
        archive_uint(bytes, UInt64(bitcast[DType.uint32](Float32(values[i]))), 4)
    return archive_owned(name, "<f4", shape^, 4, bytes^)


# ---- linear models


def _f32_values(n: RawNode, values: List[Float64], what: String) raises:
    for i in range(len(values)):  # cpu-route: model file parsing (one attribute's values, once per import)
        if not _is_f32(values[i]):
            _inexact(n, what + " holds " + String(values[i]) + ", which is not a float32")


def _meta_intercepts(meta: _Meta, onnx: List[Float64]) -> List[Float64]:
    """The export's float64 intercepts (bits as 16 hex digits, comma-separated) when each rounds to the ONNX
    float32 intercept, else the ONNX values themselves."""
    var saved = meta.get(String(ONNX_META_INTERCEPTS))
    if saved.byte_length() == 0:
        return onnx.copy()
    var parts = saved.split(",")
    if len(parts) != len(onnx):
        return onnx.copy()
    var out = List[Float64]()
    for i in range(len(parts)):  # small-loop(the targets)
        var word = _hex64(String(parts[i]))
        var v = bitcast[DType.float64](UInt64(word))
        if Float64(Float32(v)) != onnx[i]:
            return onnx.copy()
        out.append(v)
    return out^


def _hex64(text: String) -> Int:
    """16 hexadecimal digits as a 64-bit word (0 for any other text)."""
    var b = text.as_bytes()
    if len(b) != 16:
        return 0
    var word = UInt64(0)
    for i in range(16):  # small-loop(16 digits)
        var c = Int(b[i])
        var d = 0
        if c >= 48 and c <= 57:
            d = c - 48
        elif c >= 97 and c <= 102:
            d = c - 87
        elif c >= 65 and c <= 70:
            d = c - 55
        else:
            return 0
        word = (word << UInt64(4)) | UInt64(d)
    return Int(bitcast[DType.int64](word))


def _linear_file(buf: List[UInt8], n: RawNode, meta: _Meta, expected: String,
                 width: Int) raises -> List[NativeArchiveMember]:
    var coef = List[Float64]()
    var bias = List[Float64]()
    _ = _a_reals(buf, n, String("coefficients"), coef)
    _ = _a_reals(buf, n, String("intercepts"), bias)
    var post = _a_text(buf, n, String("post_transform"), String("NONE"))
    if post != "NONE":
        raise _refuse(n, "post_transform " + post + ": a linear regression applies no link (NONE maps)")
    var targets = _a_int(n, String("targets"), 1)
    if targets < 1 or len(coef) == 0 or len(coef) % targets != 0:
        raise _refuse(n, "its " + String(len(coef)) + " coefficients do not divide into " + String(targets)
            + " targets")
    var features = len(coef) // targets
    if width >= 0 and width != features:
        raise _refuse(n, "reads " + String(width) + " features with " + String(features) + " coefficients a target")
    if len(bias) == 0:
        bias = List[Float64](length=targets, fill=0.0)
    if len(bias) != targets:
        raise _refuse(n, "holds " + String(len(bias)) + " intercepts for " + String(targets) + " targets")
    _f32_values(n, coef, String("coefficients"))
    var est = String("LinearRegression")
    var wanted = expected.copy() if expected.byte_length() > 0 else meta.get(String(ONNX_META_ESTIMATOR))
    if wanted == "Ridge":
        est = String("Ridge")
    elif wanted.byte_length() > 0 and wanted != "LinearRegression" and expected.byte_length() > 0:
        raise Error("TypeError: the model file holds a linear regression, not a " + expected
            + ": load it as a LinearRegression (its own class's load, or the load of any class)")
    var intercepts = _meta_intercepts(meta, bias)
    var fit_intercept = meta.get(String(ONNX_META_FIT_INTERCEPT)) == "1"
    for t in range(targets):  # small-loop(the targets)
        fit_intercept = fit_intercept or intercepts[t] != 0.0
    var alpha = 1.0
    var saved_alpha = meta.get(String(ONNX_META_ALPHA))
    if est == "Ridge" and saved_alpha.byte_length() == 16:
        alpha = bitcast[DType.float64](UInt64(_hex64(saved_alpha)))
    var shape: List[Int] = [features]
    if targets > 1:
        shape = [targets, features]
    var member = _f32_member(String("coef"), coef, shape^)
    return archive_linear_members(member^, est, _mode_text(meta), features, intercepts, fit_intercept,
                                  est == "Ridge", alpha)


def _logistic_file(buf: List[UInt8], n: RawNode, meta: _Meta, expected: String, width: Int,
                   around: _Around) raises -> List[NativeArchiveMember]:
    if expected.byte_length() > 0 and expected != "LogisticRegression":
        raise Error("TypeError: the model file holds a linear classifier, not a " + expected
            + ": load it as a LogisticRegression (its own class's load, or the load of any class)")
    var ints = List[Int]()
    var texts = List[String]()
    var k = _labels(buf, n, ints, texts)
    var coef = List[Float64]()
    var bias = List[Float64]()
    _ = _a_reals(buf, n, String("coefficients"), coef)
    _ = _a_reals(buf, n, String("intercepts"), bias)
    var post = _a_text(buf, n, String("post_transform"), String("NONE"))
    var rows = len(bias) if len(bias) > 0 else (k if k > 2 else (2 if len(coef) % 2 == 0 and _antisymmetric(
        coef, len(coef) // 2) else 1))
    if rows < 1 or len(coef) == 0 or len(coef) % rows != 0:
        raise _refuse(n, "its " + String(len(coef)) + " coefficients do not divide into " + String(rows) + " rows")
    var features = len(coef) // rows
    if width >= 0 and width != features:
        raise _refuse(n, "reads " + String(width) + " features with " + String(features) + " coefficients a row")
    if len(bias) == 0:
        bias = List[Float64](length=rows, fill=0.0)
    _f32_values(n, coef, String("coefficients"))
    _f32_values(n, bias, String("intercepts"))
    var targets = 1 if k == 2 else k
    var w_rows = List[Float64]()   # targets x features
    var w_bias = List[Float64]()   # targets
    if k == 2:
        if post == "LOGISTIC" and rows == 1:
            w_rows = coef.copy()
            w_bias = bias.copy()
        elif post == "LOGISTIC" and rows == 2:
            if not _antisymmetric(coef, features) or bias[0] != -bias[1]:
                raise _refuse(n, "two LOGISTIC rows map only as (-w, w) with intercepts (-b, b): each row's own "
                    + "sigmoid is not a two-class probability")
            for j in range(features):  # small-loop(the features)
                w_rows.append(coef[features + j])
            w_bias.append(bias[1])
        elif post == "SOFTMAX" and rows == 2:
            for j in range(features):  # small-loop(the features)
                var exact_d = True
                var d = _sum2(coef[features + j], -coef[j], exact_d)
                if not exact_d or not _is_f32(d):
                    _inexact(n, "the softmax of two rows is the sigmoid of their difference, which is not a float32")
                w_rows.append(Float64(Float32(d)))
            var exact_b = True
            var b = _sum2(bias[1], -bias[0], exact_b)
            if not exact_b or not _is_f32(b):
                _inexact(n, "the difference of the two intercepts is not a float32")
            w_bias.append(Float64(Float32(b)))
        else:
            raise _refuse(n, "post_transform " + post + " with " + String(rows) + " rows for two classes: "
                + "LogisticRegression's probabilities are the sigmoid (LOGISTIC, one row or (-w, w); SOFTMAX, two rows)")
        if around.l1 and post != "LOGISTIC":
            raise _refuse(n, "a Normalizer L1 follows only the LOGISTIC binary form")
    else:
        if post != "SOFTMAX" or rows != k:
            raise _refuse(n, "post_transform " + post + " with " + String(rows) + " rows for " + String(k)
                + " classes: LogisticRegression is multinomial (SOFTMAX over one row per class); one-vs-rest "
                + "(LOGISTIC) has no Mojolearn form")
        if around.l1:
            raise _refuse(n, "a Normalizer L1 after a SOFTMAX classifier has no LogisticRegression form")
        w_rows = coef.copy()
        w_bias = bias.copy()
    var fit_intercept = meta.get(String(ONNX_META_FIT_INTERCEPT)) == "1"
    for t in range(targets):  # small-loop(the targets)
        fit_intercept = fit_intercept or w_bias[t] != 0.0
    # the solver's weight block `_w` (glm/logistic_model_state.mojo): w[t + targets * j], then the intercepts
    var params = features + (1 if fit_intercept else 0)
    var w = List[Float64](length=params * targets, fill=0.0)
    for t in range(targets):  # small-loop(the targets)
        for j in range(features):  # cpu-route: model file parsing (one row's coefficients, once per import)
            w[t + targets * j] = w_rows[t * features + j]
        if fit_intercept:
            w[features * targets + t] = w_bias[t]
    var admitted = List[NativeArchiveMember]()
    admitted.append(_classes_member(meta, ints, texts))
    admitted.append(_f32_member(String("w"), w, [len(w)]))
    var meta_words: List[Int] = [features, 1 if fit_intercept else 0]
    var file = native_archive_logistic_members(admitted^, String("LogisticRegression"), _mode_text(meta) == "fast",
                                               meta_words)
    _mark_codes(file, meta)
    return file^


def _antisymmetric(coef: List[Float64], features: Int) -> Bool:
    """Two rows of `features` values with row 0 == -row 1, value by value."""
    if features < 1 or len(coef) != 2 * features:
        return False
    for j in range(features):  # small-loop(the features)
        if coef[j] != -coef[features + j]:
            return False
    return True


# ---- the preprocessing models with no model file format: the load the one tail makes (ONNX_ML_LOAD)

#: the StandardScaler member's count kind "one native int" (preprocessing/scaler_core.mojo SCALER_SEEN_INT: the
#: member's own word, restated: the floor imports no family module)
comptime _SCALER_SEEN_INT = 0
#: metadata of a written StandardScaler (core/onnx_ml_export.mojo): its exact scale_ words (8 hex digits each, as
#: float32 bits) and its with_mean / with_std
comptime ONNX_META_SCALE = "mojolearn.scale"
comptime ONNX_META_WITH_MEAN = "mojolearn.with_mean"
comptime ONNX_META_WITH_STD = "mojolearn.with_std"


def _expect(n: RawNode, expected: String, est: String) raises:
    if expected.byte_length() > 0 and expected != est:
        raise Error("TypeError: the model file holds a " + est + ", not a " + expected + ": load it as a " + est
            + " (its own class's load, or the load of any class)")


def _normalizer_load(buf: List[UInt8], n: RawNode, expected: String, width: Int) raises -> ArchiveLoad:
    """ONNX Normalizer (norm L1 or L2) as Normalizer(norm='l1' / 'l2'): the same function, row by row (MAX refused).
    Its n_features_in_ is the input's static width (refused in words when the input has none)."""
    _expect(n, expected, String("Normalizer"))
    var norm = _a_text(buf, n, String("norm"), String("MAX"))
    var word = String("l2")
    if norm == "L1":
        word = String("l1")
    elif norm == "MAX":
        # audit onnx-port: ONNX MAX is X / max(X) (the row's largest value, ONNX-ML Normalizer); Normalizer(norm='max')
        # is X / max(|X|): they differ on every row whose largest magnitude is negative. No exact form: refused
        raise _refuse(n, "norm MAX divides by the row's largest value, Normalizer(norm='max') by its largest "
            + "magnitude: no exact Mojolearn form (L1 and L2 map)")
    elif norm != "L2":
        raise _refuse(n, "norm " + norm + " is not MAX, L1 or L2")
    if width < 1:
        raise _refuse(n, "its input has no static width, which is the Normalizer's n_features_in_")
    var load = ArchiveLoad(String("Normalizer"))
    load.mode = -1  # the library's own (the file carries none)
    load.put(String("norm"), archive_value_text(word))
    var scalars: List[Float64] = [Float64(width)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.fitted_shape(width, width, 0)
    return load^


def _scaler_load(buf: List[UInt8], n: RawNode, meta: _Meta, expected: String, width: Int) raises -> ArchiveLoad:
    """ONNX Scaler, y = (x - offset) * scale, as StandardScaler, y = (x - mean_) / scale_: mean_ = offset and scale_ =
    1 / scale, exact when every 1 / scale is a float32 (a power of two; or the export's own scale_ words, which it
    restores from the metadata); any other scale is refused in `identical` and rounded in `fast`. A scale of 0 is
    refused. offset / scale of one value broadcast over the input's width. var_ and n_samples_seen_ are not in the
    file: the loaded scaler refuses them in words, as a loaded model lacks what its file does not hold."""
    _expect(n, expected, String("StandardScaler"))
    var offset = List[Float64]()
    var scale = List[Float64]()
    _ = _a_reals(buf, n, String("offset"), offset)
    _ = _a_reals(buf, n, String("scale"), scale)
    var d = width
    if d < 1:
        d = max(len(offset), len(scale))
    if d < 1:
        raise _refuse(n, "has no offset, no scale and no static input width")
    if (len(offset) != 1 and len(offset) != d and len(offset) != 0) or (len(scale) != 1 and len(scale) != d
            and len(scale) != 0):
        raise _refuse(n, "offset and scale hold one value or one value per feature (" + String(d) + ")")
    _f32_values(n, offset, String("offset"))
    _f32_values(n, scale, String("scale"))
    var saved = meta.get(String(ONNX_META_SCALE))
    var words = saved.split(",")  # slices of `saved`, which outlives them
    var restore = len(words) == d
    var mean = List[Float64](length=d, fill=0.0)
    var std = List[Float64](length=d, fill=1.0)
    var with_mean = meta.get(String(ONNX_META_WITH_MEAN)) == "1"
    var with_std = meta.get(String(ONNX_META_WITH_STD)) == "1"
    for j in range(d):  # cpu-route: model file parsing (one value per feature, once per import)
        var o = Float64(0.0)
        if len(offset) == 1:
            o = offset[0]
        elif len(offset) > 0:
            o = offset[j]
        var s = Float64(1.0)
        if len(scale) == 1:
            s = scale[0]
        elif len(scale) > 0:
            s = scale[j]
        if s == 0.0 or s != s:
            raise _refuse(n, "scale " + String(s) + " has no StandardScaler form (its scale_ would be 1 / " + String(s)
                + ")")
        mean[j] = o
        var r = 1.0 / s
        if restore:
            var bits = _hex64(String(words[j]))
            var exact_s = Float64(bitcast[DType.float32](UInt32(bits & 0xFFFFFFFF)))
            if Float64(Float32(1.0 / exact_s)) == s:
                r = exact_s  # the export's own scale_ word: its reciprocal is the ONNX value
        if not _is_f32(r):
            _inexact(n, "1 / scale (" + String(s) + ") is not a float32; StandardScaler divides by scale_")
        std[j] = Float64(Float32(r))
        with_mean = with_mean or o != 0.0
        with_std = with_std or std[j] != 1.0
    var load = ArchiveLoad(String("StandardScaler"))
    load.mode = -1  # the library's own unless the export says
    var saved_mode = meta.get(String(ONNX_META_MODE))
    if saved_mode == "identical":
        load.mode = 1
    elif saved_mode == "fast":
        load.mode = 0
    load.put(String("with_mean"), archive_value_bool(with_mean))
    load.put(String("with_std"), archive_value_bool(with_std))
    var scalars: List[Float64] = [Float64(d), Float64(_SCALER_SEEN_INT), 0.0]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    # the stats block (glm/archive_member_linear.mojo `archive_load_standard`): mean_, var_ (scale_ squared: the
    # attribute is refused below), scale_ rows, float32
    var stats = List[Float64](length=3 * d, fill=0.0)
    for j in range(d):  # cpu-route: model file parsing (one value per feature, once per import)
        stats[j] = mean[j]
        stats[d + j] = Float64(Float32(std[j]) * Float32(std[j]))
        stats[2 * d + j] = std[j]
    load.block(archive_block_f32(MEMBER_BLOCK_FAMILY, stats, 3, d))
    load.not_held(String("var_"))
    load.not_held(String("n_samples_seen_"))
    load.fitted_shape(d, d, 0)
    return load^


# ---- Imputer, OneHotEncoder, LabelEncoder (audit onnx-port, 2026-12-10): the three simple, exact preprocessing
# models, each built by the one load tail (`archive_load_state`) from the blocks its member's IMPORT takes
# (x_prep/prep_member.mojo, its "Fitted-state blocks" note; the walk the META hand-over already imports), so the
# loaded state runs the member's own transform. The block words are restated here (the floor imports no family
# module): PREP_BLOCK_CENTER = MEMBER_BLOCK_FAMILY, SCALE + 1, EXTRA + 2, ANCHOR + 3.

comptime _PREP_CENTER = MEMBER_BLOCK_FAMILY
comptime _PREP_SCALE = MEMBER_BLOCK_FAMILY + 1
comptime _PREP_EXTRA = MEMBER_BLOCK_FAMILY + 2
comptime _PREP_ANCHOR = MEMBER_BLOCK_FAMILY + 3
#: x_prep/prep_member.mojo PREP_LABEL_C_FORM: the C form's scalars word 1 (a LabelEncoder made by name)
comptime _PREP_LABEL_C_FORM = 4
#: TensorProto.DataType INT32 / INT64 (an OneHotEncoder's integer input)
comptime _ONNX_INT32 = 6
comptime _ONNX_INT64 = 7
#: 2**24: every integer of smaller magnitude is a float32, and no float32 rounding of a larger one falls below it
comptime _F32_INT_EXACT = 16777216


def _imputer_load(buf: List[UInt8], n: RawNode, expected: String, width: Int) raises -> ArchiveLoad:
    """ONNX Imputer, Y = X with each entry equal to replaced_value_float (a NaN entry when it is NaN; ONNX's default
    0.0) replaced by imputed_value_floats[j] (one value broadcast), as SimpleImputer with missing_values the replaced
    value (None: NaN) and its fitted fill the imputed values, every column kept and no indicator: the same function,
    entry by entry. The int64 form (imputed_value_int64s, an integer input) is refused: SimpleImputer reads float32 X.
    An input entry SimpleImputer refuses (an infinity; a NaN when the replaced value is a number) is refused in its
    words, never answered otherwise."""
    _expect(n, expected, String("SimpleImputer"))
    var ints = List[Int]()
    if _a_ints(buf, n, String("imputed_value_int64s"), ints) and len(ints) > 0:
        raise _refuse(n, "imputed_value_int64s (the int64 form) has no SimpleImputer form: it reads float32 X "
            + "(imputed_value_floats map)")
    var values = List[Float64]()
    _ = _a_reals(buf, n, String("imputed_value_floats"), values)
    if len(values) == 0:
        raise _refuse(n, "has no imputed_value_floats")
    var replaced = Float64(0.0)
    var at = _attr_at(n, String("replaced_value_float"))
    if at >= 0 and n.attrs[at].has_f:
        replaced = Float64(n.attrs[at].f)
    var d = width
    if d < 1 and len(values) > 1:
        d = len(values)
    if d < 1:
        raise _refuse(n, "has one imputed value and an input of no static width, which is SimpleImputer's "
            + "n_features_in_")
    if len(values) != 1 and len(values) != d:
        raise _refuse(n, "holds " + String(len(values)) + " imputed values for " + String(d) + " features")
    var fill = List[Float64](capacity=d)
    var kept = List[Float64](capacity=d)
    for j in range(d):  # cpu-route: model file parsing (one value per feature, once per import)
        fill.append(values[0] if len(values) == 1 else values[j])
        kept.append(Float64(j))
    var load = ArchiveLoad(String("SimpleImputer"))
    load.mode = -1  # the library's own (the file carries none)
    if replaced != replaced:
        load.put(String("missing_values"), archive_value_none())  # None: NaN marks a missing entry
    else:
        load.put(String("missing_values"), archive_value_float(replaced))
    var scalars: List[Float64] = [Float64(d), 1.0]  # [n_features_in_, statistics_ is the fill]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_f32(_PREP_CENTER, fill, 1, d))  # statistics_
    load.block(archive_block_f32(_PREP_SCALE, fill, 1, d))   # the fill transform writes
    load.block(archive_block_f32(_PREP_EXTRA, kept, 1, d))   # every column kept (the completing import)
    load.fitted_shape(d, d, 0)
    return load^


def _graph_input(g: RawGraph, name: String) -> Int:
    """The index of graph input `name` (-1: not a graph input)."""
    for i in range(len(g.inputs)):  # small-loop(the graph's inputs)
        if g.inputs[i].name == name:
            return i
    return -1


def _onehot_load(buf: List[UInt8], g: RawGraph, n: RawNode, expected: String) raises -> ArchiveLoad:
    """ONNX OneHotEncoder over an int64 / int32 input [N] or [N, C] with cats_int64s (strictly increasing, each of
    magnitude below 2**24), zeros 1 or 0, as OneHotEncoder with every column's categories_ the cats and
    handle_unknown 'ignore' (zeros 1: an unknown value is all zeros) or 'error' (zeros 0: ONNX fails too): output
    [N, C * K], the ONNX [N, C, K] in its row-major order. Exact for every integer input: an integer below 2**24 is
    its float32, and a larger one rounds to a float32 of magnitude 2**24 or more, which no category is. Refused in
    words: cats_strings (OneHotEncoder is numeric), a float or double input (ONNX-ML casts it to an integer before the
    lookup, OneHotEncoder compares the value itself), a category list out of order (reordering moves the output
    columns)."""
    _expect(n, expected, String("OneHotEncoder"))
    var texts = List[String]()
    if _a_texts(buf, n, String("cats_strings"), texts) and len(texts) > 0:
        raise _refuse(n, "cats_strings (string categories) have no OneHotEncoder form: it encodes numbers")
    var cats = List[Int]()
    _ = _a_ints(buf, n, String("cats_int64s"), cats)
    var k = len(cats)
    if k < 1:
        raise _refuse(n, "has no cats_int64s")
    for c in range(k):  # small-loop(the categories, once per import)
        if cats[c] >= _F32_INT_EXACT or cats[c] <= -_F32_INT_EXACT:
            raise _refuse(n, "category " + String(cats[c]) + " is not below 2**24 in magnitude, where OneHotEncoder's "
                + "float32 categories hold every integer exactly")
        if c > 0 and cats[c] <= cats[c - 1]:
            raise _refuse(n, "its cats_int64s are not strictly increasing; OneHotEncoder keeps categories_ sorted, and "
                + "reordering them moves the output columns")
    var at = _graph_input(g, n.inputs[0])
    if at < 0 or not g.inputs[at].has_type or (g.inputs[at].elem_type != _ONNX_INT64
                                               and g.inputs[at].elem_type != _ONNX_INT32):
        raise _refuse(n, "reads an input that is not an int64 or int32 graph input: ONNX-ML casts a float or double "
            + "input to an integer before the lookup, OneHotEncoder compares the value itself")
    ref vi = g.inputs[at]
    var rank = len(vi.dim_kind)
    var d = -1
    if rank == 1:
        d = 1
    elif rank == 2 and vi.dim_kind[1] == 1 and vi.dim_val[1] >= 1:
        d = vi.dim_val[1]
    if d < 1:
        raise _refuse(n, "reads an input that is not [N] or [N, C] with a static C, which is OneHotEncoder's "
            + "n_features_in_")
    var zeros = _a_int(n, String("zeros"), 1)
    if zeros != 0 and zeros != 1:
        raise _refuse(n, "zeros " + String(zeros) + " is not 0 or 1")
    var load = ArchiveLoad(String("OneHotEncoder"))
    load.mode = -1  # the library's own (the file carries none)
    load.put(String("handle_unknown"), archive_value_text(String("ignore") if zeros == 1 else String("error")))
    var scalars: List[Float64] = [Float64(d), Float64(k)]  # [n_features_in_, the widest column's category count]
    var block = List[Float64](capacity=d * k)
    var sizes = List[Float64](capacity=d)
    var none = List[Float64](capacity=d)
    for j in range(d):  # cpu-route: model file parsing (one row per feature, once per import)
        for c in range(k):  # small-loop(the categories)
            block.append(Float64(cats[c]))
        sizes.append(Float64(k))
        none.append(-1.0)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_f32(_PREP_CENTER, block, d, k))  # categories_, one row per feature
    load.block(archive_block_f32(_PREP_SCALE, sizes, 1, d))   # the category counts
    load.block(archive_block_f32(_PREP_EXTRA, none, 1, d))    # no NaN slot
    load.block(archive_block_f32(_PREP_ANCHOR, none, 1, d))   # no drop (`_drop_after` -1; the completing import)
    load.fitted_shape(d, d * k, 0)
    return load^


def _label_encoder_load(buf: List[UInt8], n: RawNode, expected: String) raises -> ArchiveLoad:
    """ONNX LabelEncoder from keys (keys_int64s, keys_floats or keys_strings, strictly increasing) to values_int64s
    0 .. K-1 in that order, as LabelEncoder with classes_ the keys: transform answers each known label's code, the
    same integers, and a label outside the keys the file's default_int64 (ONNX's -1 when absent), as ONNX does (lane
    onnx-ext: the imported state's default code word; a LabelEncoder fitted here still refuses an unseen label in
    scikit-learn's words). A default outside int32 is refused. Refused in words: values that are not the codes 0 ..
    K-1 in key order (that map is no LabelEncoder transform), string or float values, the tensor forms
    (keys_tensor / values_tensor / default_tensor), keys out of order."""
    _expect(n, expected, String("LabelEncoder"))
    var tensors: List[String] = ["keys_tensor", "values_tensor", "default_tensor"]
    for i in range(len(tensors)):  # small-loop(three names)
        if _attr_at(n, tensors[i]) >= 0:
            raise _refuse(n, tensors[i] + " (the tensor form) is not read in this version: keys_int64s, keys_floats "
                + "or keys_strings with values_int64s map")
    var kints = List[Int]()
    var kreals = List[Float64]()
    var ktexts = List[String]()
    _ = _a_ints(buf, n, String("keys_int64s"), kints)
    _ = _a_reals(buf, n, String("keys_floats"), kreals)
    _ = _a_texts(buf, n, String("keys_strings"), ktexts)
    var given = (1 if len(kints) > 0 else 0) + (1 if len(kreals) > 0 else 0) + (1 if len(ktexts) > 0 else 0)
    if given != 1:
        raise _refuse(n, "gives " + String(given) + " key lists; one of keys_int64s, keys_floats, keys_strings maps")
    var vtexts = List[String]()
    var vreals = List[Float64]()
    if (_a_texts(buf, n, String("values_strings"), vtexts) and len(vtexts) > 0) or (
            _a_reals(buf, n, String("values_floats"), vreals) and len(vreals) > 0):
        raise _refuse(n, "maps to string or float values; LabelEncoder's transform answers the codes 0 .. K-1 "
            + "(values_int64s)")
    var codes = List[Int]()
    _ = _a_ints(buf, n, String("values_int64s"), codes)
    var k = len(kints) + len(kreals) + len(ktexts)
    if len(codes) != k:
        raise _refuse(n, "holds " + String(len(codes)) + " values for " + String(k) + " keys")
    for c in range(k):  # small-loop(the classes, once per import)
        if codes[c] != c:
            raise _refuse(n, "maps key " + String(c) + " to " + String(codes[c]) + ": LabelEncoder's codes are 0 .. "
                + "K-1 in the sorted keys' order")
        if c > 0:
            var up: Bool
            if len(kints) > 0:
                up = kints[c] > kints[c - 1]
            elif len(kreals) > 0:
                up = kreals[c] > kreals[c - 1]  # False for a NaN
            else:
                up = ktexts[c] > ktexts[c - 1]
            if not up:
                raise _refuse(n, "its keys are not strictly increasing; LabelEncoder keeps classes_ sorted")
    if len(kreals) > 0 and kreals[0] != kreals[0]:
        raise _refuse(n, "a key is NaN")
    # lane onnx-ext (Andrew, 2026-12-11: "an imported model must predict what the file says"): ONNX answers
    # default_int64 (-1 when the attribute is absent) for a label outside the keys; the imported state carries it
    # (x_prep/prep_member.mojo PREP_LABEL_C_DEFAULT_WORD) and its transform answers it. The codes are int32 words.
    var default_code = _a_int(n, String("default_int64"), -1)
    if default_code < -2147483648 or default_code > 2147483647:
        raise _refuse(n, "default_int64 " + String(default_code) + " is outside int32, LabelEncoder's code words")
    var load = ArchiveLoad(String("LabelEncoder"))
    load.mode = -1  # the library's own (the file carries none)
    # the C form's walk (x_prep/prep_member.mojo `_fit_label_c`): [K, PREP_LABEL_C_FORM, neg_label 0, pos_label 1],
    # then the imported default code (word 4); its classes are the record's (restored below), no class block
    var scalars: List[Float64] = [Float64(k), Float64(_PREP_LABEL_C_FORM), 0.0, 1.0, Float64(default_code)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    if len(kints) > 0:
        load.labels_i64(kints)
    elif len(kreals) > 0:
        load.labels_f64(kreals)
    else:
        load.labels_text(ktexts)
    return load^
