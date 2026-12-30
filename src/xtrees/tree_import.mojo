# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Tree-model interchange: XGBoost JSON, CatBoost JSON and LightGBM text
models parsed in Mojo into `ImportedForest`, the
native representation that xtrees/tree_import_units.mojo predicts on every
column (the host runner xtrees/tree_import_host.mojo, the device runner
xtrees/tree_import_device.mojo).

SERIAL BY NATURE: parsing one text is a left-to-right scan (a JSON document
or a line-oriented model has no independent units before it is scanned), so
the load is one host pass, once per model, never per prediction. Prediction
is the parallel part (rows and trees in one launch, or across every host
task).

REFERENCES (file formats):
  * CatBoost `libs/model/model_export/json_model_helpers.cpp`: symmetric
    splits and flat leaf values or nested left/right trees, feature and CTR
    dictionaries, binary64 leaf values, model scale and bias.
  * XGBoost JSON model schema (`doc/model.schema`, `src/tree/tree_model.cc`
    `RegTree::LoadModel`, `src/predictor/predict_fn.h` `GetNextNode`,
    `src/common/categorical.h` `Decision`, `src/objective/*` `PredTransform`
    and `ProbToMargin`): node arrays per tree, a node is a leaf where
    `left_children` is -1 and its value is `split_conditions`; a numerical
    split sends `x < split_condition` LEFT and a missing value (NaN, or the
    DMatrix `missing` value) to its default child; a categorical split sends
    a category IN its set to the RIGHT and every other value (an invalid one:
    negative or >= 2^24, included) to the LEFT. `base_score` is stored in the
    objective's output space and becomes the margin through ProbToMargin.
    DART multiplies tree i by `weight_drop[i]`.
  * LightGBM text model (`src/io/tree.cpp` `Tree::Tree(const char*)`,
    `include/LightGBM/tree.h` `NumericalDecision` / `CategoricalDecision`,
    `src/boosting/gbdt_model_text.cpp`): `decision_type` bit 0 categorical,
    bit 1 default-left, bits 2-3 the missing type (0 none, 1 zero, 2 NaN); a
    numerical split sends `x <= threshold` LEFT in double; a categorical split
    sends a category IN its bitset LEFT, NaN and negative values RIGHT. Leaf
    values carry the shrinkage already; tree i belongs to class
    i % num_tree_per_iteration; `average_output` (rf) divides the sum by the
    number of iterations.

FLOAT32 IDENTITY. Inputs are float32 (as for every mojolearn tree model).
XGBoost thresholds are float32 in the source and compare `x < t` in float32:
the parsed value rounded to nearest float32 is the source's own threshold.
LightGBM thresholds are doubles compared `double(x) <= t`; for a float32 x
that is exactly `x <= floor32(t)` (the largest float32 not above t), so the
threshold is stored rounded DOWN to float32 and the float32 compare is the
double compare, bit for bit, for every float32 input. No model is refused
for needing float64: the only inputs on which LightGBM's double compare and
ours could differ are float64 values that are not float32 values, and those
are converted to float32 at the boundary like every other tree model's X
(documented on the public class). The sums (lane shap-interact-1; the rule
is xtrees/tree_import_units.mojo `imp_margin_unit` and `imp_margin_ff_unit`):
XGBoost leaves are float32 and are summed in float32, base margin first and
then the trees in order, which is XGBoost's own float32 sequence; LightGBM
leaves are doubles, kept as float-float pairs (value, value_lo) and summed
as pairs in the same fixed order, which carries about 48 significant bits on
every vendor (Metal has no float64), then rounded once to float32.

DEVIATIONS. Inputs and thresholds are flushed to zero where they are read
(denormals: Metal flushes compare operands), so a denormal x compares as 0.
Numbers are read by xtrees/tree_import_decimal.mojo (correctly rounded, no
C library call, no locale; XGBoost's float32 values directly to float32 by
one rounding, LightGBM's doubles to float64), so a shortest round-trip string
reads back as the source's own value on every host. Refused: UBJSON or binary
models, unknown objectives. XGBoost's linear booster, multi-target models and
vector leaves (multi_strategy multi_output_tree), and LightGBM linear trees are
read (lane gbdt-gaps-1, `_lgb_linear_leaves`).
"""
from std.math import isnan, isinf, nan, inf
from std.memory import bitcast
from core.checked_size import checked_mul
from checks.numerics import identical_log, identical_div, identical_mul, ftz
from core.special_scalar import special_expm1
from xtrees.catboost_features import (
    CatBoostFeatures, CodeProjection, build_catboost_features, cb_column_combination, cb_table_value,
)
from core.text_utf8 import text_of_file_replaced, text_holds_replacement  # the text rule: a model file's kept texts
from xtrees.tree_import_json import (
    JsonDoc, J_OBJ, J_ARR, J_STR, J_NUM, J_NULL, json_parse, _substr, imp_parse_int, imp_parse_f64,
)

# ------------------------------------------------------------------ codes --

comptime IMP_FORMAT_AUTO = 0
comptime IMP_FORMAT_XGBOOST = 1
comptime IMP_FORMAT_LIGHTGBM = 2
#: lane shap-gbdt-1: this library's own GradientBoosting model text
#: (gbdt/models/model_text.mojo), read only by TreeExplainer's door (never
#: by `format="auto"`, and ImportedTreeModel's door admits no such code)
comptime IMP_FORMAT_GBDT = 3
comptime IMP_FORMAT_CATBOOST = 4

#: TreeExplainer over XGBoost's linear booster (its contributions are ImportedTreeModel.predict(pred_contribs=True)'s)
comptime IMP_LINEAR_BOOSTER_SHAP = (
    "NotImplementedError: TreeExplainer: this XGBoost model is a linear booster (gblinear) and has no trees; its"
    " predict(pred_contribs=True) gives each feature's share"
)

#: output transforms (xtrees/tree_import_units.mojo `imp_transform_unit`)
comptime IMP_OBJ_IDENTITY = 0
comptime IMP_OBJ_SIGMOID = 1     # 1 / (1 + exp(-scale * m)), every output
comptime IMP_OBJ_SOFTMAX = 2
comptime IMP_OBJ_EXP = 3
comptime IMP_OBJ_ARGMAX = 4      # XGBoost multi:softmax: the class index
comptime IMP_OBJ_HINGE = 5       # XGBoost binary:hinge: 1 where m > 0
comptime IMP_OBJ_LOG1PEXP = 6    # LightGBM cross_entropy_lambda
comptime IMP_OBJ_SIGN_SQUARE = 7 # LightGBM regression with sqrt
comptime IMP_OBJ_ASCENDING = 8   # XGBoost's quantile error of several alphas: the row's values ascending
#: a loss whose output transform has no row here: the margins, leaves and contributions are defined, the transformed
#: answer is refused (xtrees/import_member.mojo `_ask`)
comptime IMP_OBJ_UNKNOWN = 9
comptime IMP_OBJ_VARIANCE = 10   # CatBoost RMSEWithUncertainty: the mean, and exp(2 m) of the log standard deviation
#: XGBoost's expectile error of several alphas: the first margin, then each column log(1 + exp(m)) + IMP_EXPECTILE_GAP above
#: the one before it, so that no two expectiles cross
comptime IMP_OBJ_EXPECTILES = 11
#: the least step between two expectiles, XGBoost's kRtEps. Read off XGBoost 3.4.1's own output: in three rows of three
#: expectiles each of the six steps exceeds log(1 + exp(m)) by 1.0e-6 to float32's rounding, and the margins of a saved
#: base_score are those of its steps less 1e-6 (the tests identity.w1060b.xgboost-expectiles*)
comptime IMP_EXPECTILE_GAP = Float32(1e-6)

#: node flag bits
comptime IMP_F_DEFAULT_LEFT = 1
comptime IMP_F_CAT = 2
comptime IMP_F_LGB = 4           # LightGBM decision rules (else XGBoost)
comptime IMP_F_MT_SHIFT = 3      # LightGBM missing type, two bits
comptime IMP_MT_NONE = 0
comptime IMP_MT_ZERO = 1
comptime IMP_MT_NAN = 2

#: meta words the load writes: [n_features, n_groups, n_trees, trees per
#: iteration, objective code, average_output, format, has categorical
#: splits, total nodes, has node covers]
comptime IMP_META_FEATURES = 0
comptime IMP_META_GROUPS = 1
comptime IMP_META_TREES = 2
comptime IMP_META_PER_ITER = 3
comptime IMP_META_OBJECTIVE = 4
comptime IMP_META_AVERAGE = 5
comptime IMP_META_FORMAT = 6
comptime IMP_META_CATEGORICAL = 7
comptime IMP_META_NODES = 8
#: lane shap-interact-1: 1 when the model carries node covers (`ImportedForest.cover`)
comptime IMP_META_COVERS = 9
#: lane gbdt-gaps-1: the class count of a classifier objective (0 for any other: `classes_`), and 1 for a
#: LightGBM model with linear trees
comptime IMP_META_CLASSES = 10
comptime IMP_META_LINEAR = 11
#: lane w1060: the copies of each tree of the file this forest holds, one an output (`ImportedForest.leaf_step`); 1 for
#: a linear booster (XGBoost's gblinear: no trees), and its boosting rounds
comptime IMP_META_LEAF_STEP = 12
comptime IMP_META_GBLINEAR = 13
comptime IMP_META_ROUNDS = 14
comptime IMP_META_WORDS = 15

#: XGBoost's out-of-range category (`common::OutOfRangeCat`, 2^24): a
#: category at or above it is invalid and goes to the left child.
comptime IMP_XGB_MAX_CAT = 16777216
#: the widest categorical bitset accepted (words per node)
comptime IMP_MAX_CAT_WORDS = 1 << 19


struct ImportedForest(Movable):
    """One imported model. Tree t owns nodes tree_off[t] .. tree_off[t+1];
    node 0 of a tree is its root; children are tree-relative; a leaf has
    feat == -1. A categorical node's set is cats[cat_off .. cat_off +
    cat_len) as a bitset (bit c of word c // 32)."""
    var n_features: Int
    var n_groups: Int
    var per_iter: Int
    var objective: Int
    var scale: Float32
    var average: Bool
    var format: Int
    var catboost_features: CatBoostFeatures
    var catboost_leaf_bits: List[UInt64]
    var catboost_scale: Float64
    var catboost_bias: List[Float64]
    var objective_name: String
    var base: List[Float32]
    var tree_off: List[Int32]
    var tree_group: List[Int32]
    var tree_weight: List[Float32]
    var feat: List[Int32]
    var thr: List[Float32]
    var left: List[Int32]
    var right: List[Int32]
    var flags: List[Int32]
    var value: List[Float32]
    var leaf_id: List[Int32]
    var cat_off: List[Int32]
    var cat_len: List[Int32]
    var cats: List[UInt32]
    var has_cat: Bool
    #: lane shap-interact-1: node covers from the file (XGBoost `sum_hessian`,
    #: LightGBM `internal_count` then `leaf_count`), one per node, or empty when
    #: any tree lacks them (TreeExplainer then needs background data)
    var cover: List[Float32]
    #: LightGBM leaf values are doubles: value = the nearest float32 and
    #: value_lo = the float32 nearest to the rest (empty for XGBoost, whose
    #: leaves are float32), summed as float-float pairs (tree_import_units)
    var value_lo: List[Float32]
    #: lane gbdt-gaps-1: the class count of a classifier objective (XGBoost
    #: binary:* and multi:*, LightGBM binary, multiclass and multiclassova), 0
    #: for every other objective; the feature names the file stores (XGBoost
    #: `feature_names`, LightGBM `feature_names=`), empty when it stores none
    var n_classes: Int
    var feature_names: List[String]
    #: lane cxb-catboost: the class labels a CatBoost classifier stores (class_params class_names, else
    #: class_to_label), one per class in score order, when every one is an exact integer; empty means the labels
    #: 0 .. n_classes - 1 (XGBoost and LightGBM store none). class_labels_text: the stored labels are not int64 words:
    #: strings (class_labels empty), or numbers of which one is not an integer (class_labels their float64 bits).
    var class_labels: List[Int64]
    var class_labels_text: Bool
    #: lane cxc-catboost: the stored labels as text, one per class in score order, when class_labels_text (a string
    #: as stored, a number in its JSON spelling), empty otherwise: what CatBoostClassifier.classes_ shows for them
    var class_label_texts: List[String]
    #: lane gbdt-gaps-1: LightGBM linear trees (`linear_tree=True`). Every
    #: leaf g of such a model holds entries lin_off[g] .. lin_off[g] +
    #: lin_len[g] of (lin_feat, lin_hi, lin_lo): first the constant (feature
    #: -1), then each (raw feature, coefficient) in the file's order, every
    #: double as a float-float pair. Empty for every other model.
    var linear: Bool
    var lin_off: List[Int32]
    var lin_len: List[Int32]
    var lin_feat: List[Int32]
    var lin_hi: List[Float32]
    var lin_lo: List[Float32]
    #: lane shap-gbdt-1: the features on which a NaN is refused, ascending
    #: (a GradientBoosting model's `as_is` features that carry borders: its
    #: predict refuses a NaN there, "no NaNs in the learn dataset"); empty for
    #: every XGBoost and LightGBM model
    var nan_refuse: List[Int32]
    #: lane cxc-catboost: TreeSHAP over a CatBoost model with one-hot or CTR splits. A split's DECISION column is
    #: `feat` (a column of the prepared matrix, xtrees/catboost_features.mojo); its IDENTITY on the SHAP path is
    #: shap_feat[node], a combination class (CatBoost's MapBinFeaturesToClasses: the set of input columns the split
    #: is credited to, `cb_column_combination`; equal sets share one class), -1 for a leaf. Class c credits input
    #: columns shap_cls_feat[shap_cls_off[c] .. shap_cls_off[c + 1]) equally (CatBoost's UnpackInternalShaps);
    #: input column f receives classes shap_feat_cls[shap_feat_off[f] .. shap_feat_off[f + 1]), ascending.
    #: shap_refusal: the reason TreeSHAP refuses this model (a CTR credited to no categorical column), else empty.
    #: All empty (shap_classes 0) for every other model, whose SHAP identity is `feat` itself.
    var shap_feat: List[Int32]
    var shap_classes: Int
    var shap_cls_off: List[Int32]
    var shap_cls_feat: List[Int32]
    var shap_feat_off: List[Int32]
    var shap_feat_cls: List[Int32]
    var shap_refusal: String
    #: lane w1060: a tree of the file with one value an output at each leaf is held as `leaf_step` consecutive trees of
    #: one output each (CatBoost, XGBoost's multi_strategy='multi_output_tree'); 1 for every other model
    var leaf_step: Int
    #: XGBoost's linear booster (gblinear): no trees; coef[f * n_groups + j] the weight of feature f for output j and
    #: coef[n_features * n_groups + j] output j's bias, `rounds` the boosting rounds the file states
    var gblinear: Bool
    var coef: List[Float32]
    var rounds: Int

    def __init__(out self):
        self.n_features = 0
        self.n_groups = 1
        self.per_iter = 1
        self.objective = IMP_OBJ_IDENTITY
        self.scale = 1.0
        self.average = False
        self.format = IMP_FORMAT_AUTO
        self.catboost_features = CatBoostFeatures()
        self.catboost_leaf_bits = List[UInt64]()
        self.catboost_scale = 1.0
        self.catboost_bias = List[Float64]()
        self.objective_name = String("")
        self.base = List[Float32]()
        self.tree_off = List[Int32]()
        self.tree_off.append(0)
        self.tree_group = List[Int32]()
        self.tree_weight = List[Float32]()
        self.feat = List[Int32]()
        self.thr = List[Float32]()
        self.left = List[Int32]()
        self.right = List[Int32]()
        self.flags = List[Int32]()
        self.value = List[Float32]()
        self.leaf_id = List[Int32]()
        self.cat_off = List[Int32]()
        self.cat_len = List[Int32]()
        self.cats = List[UInt32]()
        # word 0 is never a node's set: cat_off 0 means "no set"
        self.cats.append(0)
        self.has_cat = False
        self.cover = List[Float32]()
        self.value_lo = List[Float32]()
        self.n_classes = 0
        self.feature_names = List[String]()
        self.class_labels = List[Int64]()
        self.class_labels_text = False
        self.class_label_texts = List[String]()
        self.linear = False
        self.lin_off = List[Int32]()
        self.lin_len = List[Int32]()
        self.lin_feat = List[Int32]()
        self.lin_hi = List[Float32]()
        self.lin_lo = List[Float32]()
        self.nan_refuse = List[Int32]()
        self.shap_feat = List[Int32]()
        self.shap_classes = 0
        self.shap_cls_off = List[Int32]()
        self.shap_cls_feat = List[Int32]()
        self.shap_feat_off = List[Int32]()
        self.shap_feat_cls = List[Int32]()
        self.shap_refusal = String("")
        self.leaf_step = 1
        self.gblinear = False
        self.coef = List[Float32]()
        self.rounds = 0

    def n_trees(self) -> Int:
        return len(self.tree_off) - 1

    def n_nodes(self) -> Int:
        return len(self.feat)

    def catboost_form(self) -> Bool:
        """The trees take CatBoost's decision over the prepared matrix: a CatBoost model, or this library's own
        GradientBoosting with a split on a category (`_gbdt_projection`)."""
        return self.format == IMP_FORMAT_CATBOOST or len(self.catboost_features.descriptors) > 0

    def prediction_width(self) -> Int:
        return self.catboost_features.width() if self.catboost_form() else self.n_features

    def push_node(mut self, feat: Int, thr: Float32, left: Int, right: Int, flags: Int, value: Float32,
                  leaf_id: Int, cat_off: Int, cat_len: Int):
        self.feat.append(Int32(feat))
        self.thr.append(thr)
        self.left.append(Int32(left))
        self.right.append(Int32(right))
        self.flags.append(Int32(flags))
        self.value.append(value)
        self.leaf_id.append(Int32(leaf_id))
        self.cat_off.append(Int32(cat_off))
        self.cat_len.append(Int32(cat_len))

    def close_tree(mut self, group: Int, weight: Float32):
        self.tree_off.append(Int32(len(self.feat)))
        self.tree_group.append(Int32(group))
        self.tree_weight.append(weight)

    def meta_words(self, dst: MutPointer[Int32, MutUntrackedOrigin]):
        for i in range(IMP_META_WORDS):  # small-loop(the meta words)
            dst[unsafe_offset=i] = 0
        dst[unsafe_offset=IMP_META_FEATURES] = Int32(self.n_features)
        dst[unsafe_offset=IMP_META_GROUPS] = Int32(self.n_groups)
        dst[unsafe_offset=IMP_META_TREES] = Int32(self.n_trees())
        dst[unsafe_offset=IMP_META_PER_ITER] = Int32(self.per_iter)
        dst[unsafe_offset=IMP_META_OBJECTIVE] = Int32(self.objective)
        dst[unsafe_offset=IMP_META_AVERAGE] = Int32(1 if self.average else 0)
        dst[unsafe_offset=IMP_META_FORMAT] = Int32(self.format)
        dst[unsafe_offset=IMP_META_CATEGORICAL] = Int32(1 if self.has_cat else 0)
        dst[unsafe_offset=IMP_META_NODES] = Int32(self.n_nodes())
        dst[unsafe_offset=IMP_META_COVERS] = Int32(1 if len(self.cover) == self.n_nodes() else 0)
        dst[unsafe_offset=IMP_META_CLASSES] = Int32(self.n_classes)
        dst[unsafe_offset=IMP_META_LINEAR] = Int32(1 if self.linear else 0)
        dst[unsafe_offset=IMP_META_LEAF_STEP] = Int32(self.leaf_step)
        dst[unsafe_offset=IMP_META_GBLINEAR] = Int32(1 if self.gblinear else 0)
        dst[unsafe_offset=IMP_META_ROUNDS] = Int32(self.rounds)


# ------------------------------------------------------- float conversion --

def imp_f32_down(t: Float64) -> Float32:
    """The largest float32 not above t (t not NaN): `double(x) <= t` equals
    `x <= imp_f32_down(t)` for every float32 x."""
    var f = Float32(t)
    if Float64(f) <= t:
        return f
    var bits = bitcast[DType.uint32](f)
    if f > 0:
        return bitcast[DType.float32](bits - 1)
    if f == 0:
        # below +-0: the negative smallest subnormal
        return bitcast[DType.float32](UInt32(0x80000001))
    return bitcast[DType.float32](bits + 1)




# ------------------------------------------------------- tree validation --

def _check_tree(f: ImportedForest, lo: Int, count: Int, n_features: Int, who: String) raises:
    """Every child in range and every node reached once from the root (a
    tree, not a graph with a cycle): the kernels then walk without bounds
    checks beyond their own step limit."""
    var seen = List[Int8](length=count, fill=0)
    var todo = List[Int]()
    todo.append(0)
    seen[0] = 1
    while len(todo) > 0:  # driver-loop: over one tree's nodes, once per load
        var u = todo.pop()
        var g = lo + u
        if Int(f.feat[g]) < 0:
            continue
        if Int(f.feat[g]) >= n_features:
            raise Error("ValueError: " + who + ": a split uses feature " + String(Int(f.feat[g]))
                        + " of a model with " + String(n_features) + " features")
        for side in range(2):  # small-loop(two children)
            var c = Int(f.left[g]) if side == 0 else Int(f.right[g])
            if c < 0 or c >= count:
                raise Error("ValueError: " + who + ": a child index is out of range")
            if seen[c] != 0:
                raise Error("ValueError: " + who + ": a node is reached twice (not a tree)")
            seen[c] = 1
            todo.append(c)


def _set_from_categories(mut f: ImportedForest, cats: List[Int], a: Int, b: Int, who: String) raises -> Tuple[Int, Int]:
    """Append the bitset of the categories cats[a:b] (nonnegative ints);
    returns (offset, words)."""
    var hi = 0
    for i in range(a, b):  # driver-loop: over one node's categories, once per load
        if cats[i] < 0:
            raise Error("ValueError: " + who + ": negative category in a split")
        hi = max(hi, cats[i])
    var words = hi // 32 + 1
    if words > IMP_MAX_CAT_WORDS:
        raise Error("ValueError: " + who + ": a categorical split's category is too large")
    var off = len(f.cats)
    for _ in range(words):  # driver-loop: over one node's bitset words, once per load
        f.cats.append(0)
    for i in range(a, b):  # driver-loop: over one node's categories, once per load
        var c = cats[i]
        f.cats[off + c // 32] = f.cats[off + c // 32] | (UInt32(1) << UInt32(c % 32))
    f.has_cat = True
    return (off, words)


# ---------------------------------------------------------------- XGBoost --

def _xgb_objective(
    mut f: ImportedForest, name: String, base_prob: Float32, raw_margin_base: Bool
) raises -> Float32:
    """The transform of objective `name`; returns base_score as a margin
    (the objective's ProbToMargin, in float32 as XGBoost computes it).

    THE base_score RULE (lane shap-interact-1, from the format's definition:
    `LearnerModelParam` saves `base_score` as the user-facing intercept, in
    the OUTPUT space of the objective, and the learner turns it into the
    margin it starts every prediction from with `ObjFunction::ProbToMargin`,
    in float32). Per objective family:
      * identity link (reg:squarederror / linear / squaredlogerror /
        pseudohubererror / absoluteerror / quantileerror / expectileerror of one alpha, rank:*, binary:hinge,
        multi:softprob / softmax): ProbToMargin is the identity; the margin is
        base_score itself. (expectileerror of several alphas: `_xgb_base_margins`.)
      * logit link (binary:logistic, reg:logistic, binary:logitraw: LogitRaw
        shares the logistic loss's ProbToMargin): margin = -log(1 / b - 1);
        base_score must lie in (0, 1). The default 0.5 gives exactly 0.
      * log link (count:poisson, reg:gamma, reg:tweedie, survival:cox,
        survival:aft): margin = log(b); base_score must be positive.
    The float32 log here is mojolearn's `identical_log` (the same bits on
    every column); XGBoost calls the C library's logf, which is not
    correctly rounded on every platform, so for a logit- or log-link
    objective with base_score other than 0.5 (logit) or 1 (log) the base
    margin can differ from XGBoost's by one float32 unit in the last place.
    Every other step of the margin is XGBoost's own float32 sequence
    (xtrees/tree_import_units.mojo `imp_margin_unit`)."""
    # SETTLED AGAINST THE SOURCE (lane final-trees, XGBoost 3.5
    # `src/objective/*`; `include/xgboost/objective.h:104` the default
    # ProbToMargin is the identity, `include/xgboost/base.h:309` kRtEps 1e-6):
    #   * logistic (`logistic_obj.cc:113-122`, `logistic_obj.h:44-48`): a
    #     base_score in [0, 1] (inclusive, refused outside), CLAMPED to
    #     [kRtEps, 1 - kRtEps], then `Logit(x) = -logf(1 / x - 1)`
    #     (`common/math.h:47`).
    #   * binary:logitraw: the identity in a model saved by XGBoost >= 3.5
    #     (`logistic_obj.cc:107-121`: its InitEstimation turns the estimate
    #     into a margin before it is stored, and its ProbToMargin does
    #     nothing), so its base_score is already the margin; an older model
    #     stores the probability and takes the logistic ProbToMargin (the
    #     loader passes `raw_margin_base`, read from the model's `version`).
    #   * count:poisson, reg:tweedie (`poisson_obj.h:50-55`,
    #     `tweedie_obj.h:69-74`): `log(max(b, kRtEps))`, no refusal.
    #   * reg:gamma (`gamma_obj.cc:63-69`): b > 0 required, `log(b)`.
    #   * survival:aft (`aft_obj.cc:71-76`): `log(b)` (b > 0 required here:
    #     XGBoost's margin would be NaN or -inf and the model unusable).
    #   * survival:cox is not in the 3.5 source; an older model's rule (log)
    #     is kept as it was.
    var b = base_prob
    if (name == "reg:squarederror" or name == "reg:linear" or name == "reg:squaredlogerror"
            or name == "reg:pseudohubererror" or name == "reg:absoluteerror" or name == "reg:quantileerror"
            or name == "reg:expectileerror" or name == "rank:pairwise" or name == "rank:ndcg" or name == "rank:map"):
        # several alphas are several outputs: quantiles are answered in ascending order, expectiles as steps, so that no
        # two cross
        var ordered = f.n_groups > 1 and name == "reg:quantileerror"
        f.objective = IMP_OBJ_ASCENDING if ordered else IMP_OBJ_IDENTITY
        if f.n_groups > 1 and name == "reg:expectileerror":
            f.objective = IMP_OBJ_EXPECTILES  # (its base margins, from the whole row of them: `_xgb_base_margins`)
        return b
    if name == "binary:logitraw" and raw_margin_base:
        f.objective = IMP_OBJ_IDENTITY
        return b
    if name == "binary:logistic" or name == "reg:logistic" or name == "binary:logitraw":
        f.objective = IMP_OBJ_IDENTITY if name == "binary:logitraw" else IMP_OBJ_SIGMOID
        if not (b >= 0 and b <= 1):
            raise Error("ValueError: XGBoost JSON model: base_score must be in [0, 1] for " + name)
        comptime RT_EPS = Float32(1e-6)
        b = min(max(b, RT_EPS), Float32(1.0) - RT_EPS)
        # -log(1 / b - 1)
        return -identical_log(identical_div(Float32(1.0), b) - Float32(1.0))
    if name == "binary:hinge":
        f.objective = IMP_OBJ_HINGE
        return b
    if name == "count:poisson" or name == "reg:tweedie":
        f.objective = IMP_OBJ_EXP
        if isnan(b):
            raise Error("ValueError: XGBoost JSON model: base_score is NaN for " + name)
        return identical_log(max(b, Float32(1e-6)))
    if name == "reg:gamma" or name == "survival:cox" or name == "survival:aft":
        f.objective = IMP_OBJ_EXP
        if not (b > 0):
            raise Error("ValueError: XGBoost JSON model: base_score must be positive for " + name)
        return identical_log(b)
    if name == "multi:softprob":
        f.objective = IMP_OBJ_SOFTMAX
        return b
    if name == "multi:softmax":
        f.objective = IMP_OBJ_ARGMAX
        return b
    # every objective XGBoost registers has its row above; another name has no base margin (base_score is stored in the
    # objective's output space), and XGBoost refuses it in these words
    raise Error("ValueError: XGBoost JSON model: Unknown objective function: `" + name + "`")


def _xgb_base_margins(mut f: ImportedForest, name: String, base: List[Float32],
                      raw_margin_base: Bool) raises -> List[Float32]:
    """The base margin of every output, and `f.objective`: base_score (one value for all, or one an output) through
    `_xgb_objective`. Several expectiles: the first is itself, and output j's margin is the one whose step
    log(1 + exp(m)) + IMP_EXPECTILE_GAP leads from base_score[j - 1] to base_score[j]: with y that step less the gap,
    log(exp(y) - 1) = y + log(1 - exp(-y)), y at least IMP_EXPECTILE_GAP. Once per load."""
    var margins = List[Float32](capacity=f.n_groups)
    for j in range(f.n_groups):  # small-loop(outputs)
        margins.append(_xgb_objective(f, name, base[j if len(base) > 1 else 0], raw_margin_base))
    if f.objective == IMP_OBJ_EXPECTILES:
        for j in range(f.n_groups - 1, 0, -1):  # small-loop(outputs, the last first: each reads the one before it)
            var y = ftz(ftz(margins[j] - margins[j - 1]) - IMP_EXPECTILE_GAP)
            if y < IMP_EXPECTILE_GAP:  # equal or descending values: the least margin, ln(1e-6), as XGBoost 3.4.1 answers
                y = IMP_EXPECTILE_GAP
            margins[j] = ftz(y + ftz(identical_log(-special_expm1(-y))))
    return margins^


def _xgb_leaf_width(doc: JsonDoc, tree: Int) raises -> Int:
    """The values a leaf of this tree holds (`tree_param.size_leaf_vector`; 0 and 1: one)."""
    var at = doc.get(doc.get(tree, "tree_param"), "size_leaf_vector")
    return max(doc.integer(at), 1) if at >= 0 else 1


def _xgb_vector_leaves(doc: JsonDoc, tree: Int, lc: List[Int], rc: List[Int], k: Int,
                       mut row: List[Int]) raises -> List[Float32]:
    """The leaf values of a tree of XGBoost's multi_output_tree strategy, k a row, and `row[u]` the row of leaf u.
    Files before `leaf_weights` hold a row a node in `base_weights`; with it, a row a leaf, and a leaf's
    `right_children` entry is its row. Once per tree, at load."""
    var stored = doc.get(tree, "leaf_weights")
    var per_leaf = stored >= 0 and doc.count[stored] > 0
    var values = doc.floats32(stored if per_leaf else doc.need(tree, "base_weights", "a tree"))
    var count = len(lc)
    var rows = len(values) // k
    if len(values) != rows * k or (not per_leaf and rows != count):
        raise Error("ValueError: XGBoost JSON model: a tree's leaf vectors differ from its nodes and outputs")
    row = List[Int](length=count, fill=0)
    for u in range(count):  # driver-loop: over one tree's nodes, once per load
        if lc[u] != -1:
            continue
        row[u] = rc[u] if per_leaf else u
        if row[u] < 0 or row[u] >= rows:
            raise Error("ValueError: XGBoost JSON model: a leaf names no row of leaf_weights")
    return values^


def _xgb_linear(mut f: ImportedForest, doc: JsonDoc, model: Int, obj_name: String, base: List[Float32],
                raw_margin_base: Bool) raises:
    """XGBoost's linear booster (gblinear): `weights` holds a row of n_groups weights a feature, then the biases. The
    margin of output j is bias[j] + base margin[j], then x[f] * weight[f, j] for every feature that is not missing,
    features ascending (xtrees/tree_import_units.mojo `imp_linear_unit`)."""
    f.coef = doc.floats32(doc.need(model, "weights", "gblinear model"))
    if len(f.coef) != checked_mul(f.n_features + 1, f.n_groups, "an XGBoost linear model's weights"):
        raise Error("ValueError: XGBoost JSON model: a linear booster of " + String(f.n_features) + " features and "
                    + String(f.n_groups) + " outputs holds " + String(len(f.coef)) + " weights")
    f.gblinear = True
    var rounds = doc.get(model, "boosted_rounds")
    f.rounds = doc.integer(rounds) if rounds >= 0 else 0
    f.base = _xgb_base_margins(f, obj_name, base, raw_margin_base)


def xgboost_load(doc: JsonDoc) raises -> ImportedForest:
    """An XGBoost JSON model (`Booster.save_model("m.json")` or
    `save_raw("json")`): the gbtree, dart and gblinear boosters."""
    var f = ImportedForest()
    f.format = IMP_FORMAT_XGBOOST
    var root = 0
    if Int(doc.kind[root]) != J_OBJ:
        raise Error("ValueError: XGBoost JSON model: the document is not an object")
    var learner = doc.need(root, "learner", "the model")
    var lmp = doc.need(learner, "learner_model_param", "learner")
    f.n_features = doc.integer(doc.need(lmp, "num_feature", "learner_model_param"))
    if f.n_features < 1:
        raise Error("ValueError: XGBoost JSON model: num_feature must be positive")
    var num_class = 0
    var nc = doc.get(lmp, "num_class")
    if nc >= 0:
        num_class = doc.integer(nc)
    # one output a class, or one a target (a regression, multi-label or several-quantile model); XGBoost trains no
    # model of several classes and several targets, and refuses it in these words
    var nt = doc.get(lmp, "num_target")
    var num_target = doc.integer(nt) if nt >= 0 else 1
    if num_class > 1 and num_target > 1:
        raise Error("ValueError: XGBoost JSON model: multi-target-multi-class is not yet supported. Output classes: "
                    + String(num_class) + ", output targets: " + String(num_target))
    f.n_groups = max(max(num_class, num_target), 1)
    var obj = doc.need(learner, "objective", "learner")
    f.objective_name = doc.string(doc.need(obj, "name", "objective"))
    var bs = doc.get(lmp, "base_score")
    var base = List[Float32]()
    if bs >= 0:
        base = doc.floats32(bs)
    if len(base) == 0:
        base.append(0.5)
    if len(base) != 1 and len(base) != f.n_groups:
        raise Error("ValueError: XGBoost JSON model: base_score has " + String(len(base))
                    + " values for " + String(f.n_groups) + " outputs")
    var obj_name = f.objective_name
    # the writer's version ([major, minor, patch] at the document root):
    # binary:logitraw stores its base_score as a margin from 3.5 on
    # (`_xgb_objective`); a model without it is taken as older
    var ver = doc.ints(doc.get(root, "version"))
    var raw_margin_base = len(ver) >= 2 and (
        ver[0] > 3 or (ver[0] == 3 and ver[1] >= 5)
    )
    # the base margins per output are made below, once the tree count bounds the output count (lane w464)
    # lane gbdt-gaps-1: the classes of a classifier objective (XGBClassifier's
    # classes_ are 0 .. n - 1) and the feature names the learner stores
    if obj_name == "binary:logistic" or obj_name == "binary:logitraw" or obj_name == "binary:hinge":
        f.n_classes = 2
    elif obj_name == "multi:softprob" or obj_name == "multi:softmax":
        f.n_classes = f.n_groups
    f.feature_names = doc.strings(doc.get(learner, "feature_names"))
    if len(f.feature_names) != 0 and len(f.feature_names) != f.n_features:
        raise Error("ValueError: XGBoost JSON model: feature_names holds " + String(len(f.feature_names))
                    + " names for " + String(f.n_features) + " features")
    var gb = doc.need(learner, "gradient_booster", "learner")
    var gbname = doc.string(doc.need(gb, "name", "gradient_booster"))
    var model = -1
    var drop = List[Float32]()
    # THE TREE WEIGHTS (final-trees, settled against the XGBoost 3.5 source,
    # src/gbm/gbtree.cc:472-487 `GBTree::LoadModel` and
    # src/gbm/gbtree_model.cc:80-84, :128-135): since DART was folded into
    # gbtree, a DART model is SAVED as name "gbtree" with its per-tree
    # weights in `model.weight_drop`; an older model saved as "dart" keeps
    # them beside the tree model (`dart.weight_drop`). LoadModel reads the
    # model's array first and lets the booster-level array (the legacy place)
    # replace it, so the booster level wins when both exist. No array: every
    # weight is 1 (`TreeWeights()` is null).
    if gbname == "gbtree":
        model = doc.need(gb, "model", "gradient_booster")
    elif gbname == "dart":
        model = doc.need(doc.need(gb, "gbtree", "dart booster"), "model", "dart booster")
    elif gbname == "gblinear":
        _xgb_linear(f, doc, doc.need(gb, "model", "gradient_booster"), obj_name, base, raw_margin_base)
        return f^
    else:
        raise Error("ValueError: XGBoost JSON model: Unknown gbm type " + gbname
                    + " (XGBoost's boosters are gbtree, dart and gblinear)")
    var drop_at = doc.get(gb, "weight_drop")
    if drop_at < 0:
        drop_at = doc.get(model, "weight_drop")
    if drop_at >= 0:
        drop = doc.floats32(drop_at)
    var gparam = doc.need(model, "gbtree_model_param", "gbtree model")
    var npt = 1
    var p = doc.get(gparam, "num_parallel_tree")
    if p >= 0:
        npt = max(doc.integer(p), 1)
    # lane w464 (2026-12-17): checked, so it cannot wrap to 0 (a division by zero below) or to a small count
    f.per_iter = checked_mul(f.n_groups, npt, "an XGBoost JSON model's trees per iteration")
    var trees = doc.need(model, "trees", "gbtree model")
    var info = doc.ints(doc.need(model, "tree_info", "gbtree model"))
    # multi_strategy='multi_output_tree' (lane w1060): one tree holds a value an output at each leaf. It is held here as
    # one tree an output, side by side, so an iteration is n_groups * npt trees either way
    var vectors = doc.first[trees] >= 0 and _xgb_leaf_width(doc, doc.first[trees]) > 1
    if vectors:
        f.leaf_step = f.n_groups
    var stored_per_iter = npt if vectors else f.per_iter
    if doc.count[trees] != len(info):
        raise Error("ValueError: XGBoost JSON model: tree_info length differs from the tree count")
    if len(drop) != 0 and len(drop) != len(info):
        raise Error("ValueError: XGBoost JSON model: weight_drop length differs from the tree count")
    if len(info) == 0:
        raise Error("ValueError: XGBoost JSON model: the model holds no trees")
    if len(info) % stored_per_iter != 0:
        raise Error("ValueError: XGBoost JSON model: the tree count is not a whole number of iterations")
    if vectors and f.n_groups != _xgb_leaf_width(doc, doc.first[trees]):
        raise Error("ValueError: XGBoost JSON model: size_leaf_vector is " + String(_xgb_leaf_width(doc,
                    doc.first[trees])) + " in a model of " + String(f.n_groups) + " outputs")
    # the base margin of every output, now that the output count is at most the tree count (lane w464, 2026-12-17:
    # made before the trees were read, a num_class of 10**15 with one base_score ran this loop for ever), or at most
    # the leaf values of the first tree
    if vectors:
        var stored = doc.get(doc.first[trees], "leaf_weights")
        if stored < 0 or doc.count[stored] == 0:
            stored = doc.need(doc.first[trees], "base_weights", "a tree")
        if f.n_groups > doc.count[stored]:
            raise Error("ValueError: XGBoost JSON model: a tree holds fewer leaf values than the model has outputs")
    f.base = _xgb_base_margins(f, obj_name, base, raw_margin_base)
    var tree = doc.first[trees]
    var t = 0
    # node covers for TreeExplainer (lane shap-interact-1): each tree's
    # `sum_hessian`, kept only when every tree has one per node
    var covers = True
    while tree >= 0:  # driver-loop: over the model's trees, once per load
        var leaf_width = _xgb_leaf_width(doc, tree)
        if (leaf_width > 1) != vectors or (vectors and leaf_width != f.n_groups):
            raise Error("ValueError: XGBoost JSON model: the trees differ in size_leaf_vector")
        var lc = doc.ints(doc.need(tree, "left_children", "a tree"))
        var rc = doc.ints(doc.need(tree, "right_children", "a tree"))
        var si = doc.ints(doc.need(tree, "split_indices", "a tree"))
        var sc = doc.floats32(doc.need(tree, "split_conditions", "a tree"))
        var dl = doc.ints(doc.need(tree, "default_left", "a tree"))
        var st = doc.ints(doc.get(tree, "split_type"))
        var cats = doc.ints(doc.get(tree, "categories"))
        var cnodes = doc.ints(doc.get(tree, "categories_nodes"))
        var csegs = doc.ints(doc.get(tree, "categories_segments"))
        var csizes = doc.ints(doc.get(tree, "categories_sizes"))
        var count = len(lc)
        if (count < 1 or len(rc) != count or len(si) != count or len(sc) != count or len(dl) != count
                or (len(st) != 0 and len(st) != count)):
            raise Error("ValueError: XGBoost JSON model: a tree's node arrays differ in length")
        if len(cnodes) != len(csegs) or len(cnodes) != len(csizes):
            raise Error("ValueError: XGBoost JSON model: a tree's category arrays differ in length")
        var w = Float32(1.0)
        if len(drop) != 0:
            w = drop[t]
        if info[t] < 0 or info[t] >= f.n_groups:
            raise Error("ValueError: XGBoost JSON model: tree_info names an output out of range")
        var sh = List[Float32]()
        if covers:
            sh = doc.floats32(doc.get(tree, "sum_hessian"))
            covers = len(sh) == count
        # leaf u's value of output j is leaves[row[u] * n_groups + j] (vectors only)
        var row = List[Int]()
        var leaves = List[Float32]()
        if vectors:
            leaves = _xgb_vector_leaves(doc, tree, lc, rc, f.n_groups, row)
        # (each node's category set, read once and named by every output's copy; empty for a tree held once)
        var set_at = List[Int](length=count if vectors else 0, fill=0)
        var set_words = List[Int](length=count if vectors else 0, fill=0)
        # (node -> its first place among the tree's category sets, -1 for none; empty for a tree without one)
        var place_of = List[Int](length=count if len(cnodes) > 0 else 0, fill=-1)
        for q in range(len(cnodes) - 1, -1, -1):  # driver-loop: over the tree's categorical nodes, once per load
            if cnodes[q] >= 0 and cnodes[q] < count:
                place_of[cnodes[q]] = q
        for j in range(f.leaf_step):  # small-loop(the outputs of a vector leaf; one pass for every other model)
            var lo = len(f.feat)
            for u in range(count):  # driver-loop: over one tree's nodes, once per load
                if lc[u] == -1:
                    f.push_node(-1, 0.0, -1, -1, 0, leaves[row[u] * f.n_groups + j] if vectors else sc[u], u, 0, 0)
                    continue
                var fl = IMP_F_DEFAULT_LEFT if dl[u] != 0 else 0
                var co = 0
                var cl = 0
                if len(st) != 0 and st[u] == 1:
                    fl |= IMP_F_CAT
                    if j > 0:
                        co = set_at[u]
                        cl = set_words[u]
                    else:
                        var k = place_of[u] if len(cnodes) > 0 else -1
                        if k < 0 or csegs[k] < 0 or csizes[k] < 0 or csizes[k] > len(cats) - csegs[k]:  # w464: no wrap
                            raise Error("ValueError: XGBoost JSON model: a categorical split has no category set")
                        var r = _set_from_categories(f, cats, csegs[k], csegs[k] + csizes[k], "XGBoost JSON model")
                        co = r[0]
                        cl = r[1]
                        if vectors:
                            set_at[u] = co
                            set_words[u] = cl
                f.push_node(si[u], sc[u], lc[u], rc[u], fl, 0.0, -1, co, cl)
            f.close_tree(j if vectors else info[t], w)
            _check_tree(f, lo, count, f.n_features, "XGBoost JSON model")
            if covers:
                for u in range(count):  # driver-loop: over one tree's nodes, once per load
                    f.cover.append(sh[u])
        tree = doc.next[tree]
        t += 1
    if not covers:
        f.cover = List[Float32]()
    return f^


# --------------------------------------------------------------- LightGBM --

def _fields(text: String, a: Int, b: Int) -> List[Tuple[Int, Int]]:
    """The space-separated tokens of bytes [a, b)."""
    var out = List[Tuple[Int, Int]]()
    var bs = text.as_bytes()
    var s = a
    for j in range(a, b + 1):  # driver-loop: over one line, once per load
        if j == b or bs[j] == 32 or bs[j] == 9:
            if j > s:
                out.append((s, j))
            s = j + 1
    return out^


struct _LgbTree(Movable):
    var num_leaves: Int
    var split_feature: List[Int]
    var threshold: List[Float64]
    var decision_type: List[Int]
    var left_child: List[Int]
    var right_child: List[Int]
    var leaf_value: List[Float64]
    var cat_boundaries: List[Int]
    var cat_threshold: List[Int]
    var internal_count: List[Int]
    var leaf_count: List[Int]
    var linear: Bool
    #: lane gbdt-gaps-1: a linear tree's leaf models (`leaf_const`, `num_features`, `leaf_features`,
    #: `leaf_coeff`: the features and coefficients of every leaf, concatenated in leaf order)
    var leaf_const: List[Float64]
    var num_features: List[Int]
    var leaf_features: List[Int]
    var leaf_coeff: List[Float64]

    def __init__(out self):
        self.num_leaves = -1
        self.split_feature = List[Int]()
        self.threshold = List[Float64]()
        self.decision_type = List[Int]()
        self.left_child = List[Int]()
        self.right_child = List[Int]()
        self.leaf_value = List[Float64]()
        self.cat_boundaries = List[Int]()
        self.cat_threshold = List[Int]()
        self.internal_count = List[Int]()
        self.leaf_count = List[Int]()
        self.linear = False
        self.leaf_const = List[Float64]()
        self.num_features = List[Int]()
        self.leaf_features = List[Int]()
        self.leaf_coeff = List[Float64]()


def _lgb_ints(text: String, a: Int, b: Int) raises -> List[Int]:
    var out = List[Int]()
    var toks = _fields(text, a, b)
    for q in range(len(toks)):  # driver-loop: over one line's values, once per load
        out.append(imp_parse_int(text, toks[q][0], toks[q][1]))
    return out^


def _lgb_floats(text: String, a: Int, b: Int) raises -> List[Float64]:
    var out = List[Float64]()
    var toks = _fields(text, a, b)
    for q in range(len(toks)):  # driver-loop: over one line's values, once per load
        out.append(imp_parse_f64(text, toks[q][0], toks[q][1]))
    return out^


def _lgb_objective(mut f: ImportedForest, text: String, a: Int, b: Int) raises:
    var toks = _fields(text, a, b)
    if len(toks) == 0:
        f.objective = IMP_OBJ_IDENTITY
        f.objective_name = String("custom")
        return
    var name = _substr(text, toks[0][0], toks[0][1])
    f.objective_name = _substr(text, a, b)
    var sigmoid = Float64(1.0)
    var sqrt = False
    for i in range(1, len(toks)):  # small-loop(objective options)
        var tok = _substr(text, toks[i][0], toks[i][1])
        if tok.startswith("sigmoid:"):
            sigmoid = imp_parse_f64(text, toks[i][0] + 8, toks[i][1])
        elif tok == "sqrt":
            sqrt = True
    f.scale = Float32(sigmoid)
    # lane gbdt-gaps-1: a classifier's class count (LGBMClassifier's classes_ 0 .. n - 1); -1 is the
    # multiclass count, resolved from num_class once the header is read
    if name == "binary":
        f.n_classes = 2
    elif name == "multiclass" or name == "softmax" or name == "multiclassova":
        f.n_classes = -1
    if name == "binary" or name == "multiclassova" or name == "cross_entropy" or name == "xentropy":
        f.objective = IMP_OBJ_SIGMOID
        if name == "cross_entropy" or name == "xentropy":
            f.scale = 1.0
        if not (f.scale > 0):
            raise Error("ValueError: LightGBM text model: sigmoid must be positive")
        return
    if name == "multiclass" or name == "softmax":
        f.objective = IMP_OBJ_SOFTMAX
        return
    if name == "cross_entropy_lambda" or name == "xentlambda":
        f.objective = IMP_OBJ_LOG1PEXP
        return
    if name == "poisson" or name == "gamma" or name == "tweedie":
        f.objective = IMP_OBJ_EXP
        return
    if (name == "regression" or name == "regression_l2" or name == "l2" or name == "mean_squared_error"
            or name == "mse" or name == "regression_l1" or name == "l1" or name == "huber" or name == "fair"
            or name == "quantile" or name == "mape" or name == "lambdarank" or name == "rank_xendcg"
            or name == "custom"):
        f.objective = IMP_OBJ_SIGN_SQUARE if sqrt else IMP_OBJ_IDENTITY
        return
    # another name: the trees' sums are the raw scores whatever the objective
    f.objective = IMP_OBJ_UNKNOWN


@always_inline
def _ff_pair(v: Float64) -> Tuple[Float32, Float32]:
    """A double as a float-float pair: hi the nearest float32, lo the float32 nearest to the exact rest."""
    var hi = Float32(v)
    return (hi, Float32(v - Float64(hi)))


def _lgb_linear_leaves(mut f: ImportedForest, tr: _LgbTree, t: Int, lo: Int, ni: Int, nl: Int) raises:
    """LightGBM linear trees (lane gbdt-gaps-1; `Tree::Predict` with `is_linear_`): leaf i's output is
    `leaf_const[i] + sum_q leaf_coeff[i][q] * x[leaf_features[i][q]]` in double, the features in the file's
    order, and `leaf_value[i]` when any of its features is NaN. The entries of every node of a model that has a
    linear tree are filed here (`ImportedForest.lin_*`): nothing for a split, the constant and the terms for a
    linear leaf, nothing for a leaf of a tree that is not linear (its value is the leaf value). A model with no
    linear tree files nothing. Once per tree, at load."""
    if tr.linear and not f.linear:
        # the first linear tree: every node before it is a node of a tree that is not linear
        f.linear = True
        for _ in range(lo):  # driver-loop: over the earlier trees' nodes, once per load
            f.lin_off.append(0)
            f.lin_len.append(0)
    if not f.linear:
        return
    for _ in range(ni):  # driver-loop: over one tree's splits, once per load
        f.lin_off.append(0)
        f.lin_len.append(0)
    if not tr.linear:
        for _ in range(nl):  # driver-loop: over one tree's leaves, once per load
            f.lin_off.append(0)
            f.lin_len.append(0)
        return
    if len(tr.leaf_const) != nl or len(tr.num_features) != nl:
        raise Error("ValueError: LightGBM text model: linear tree " + String(t) + " has " + String(len(tr.leaf_const))
                    + " leaf_const and " + String(len(tr.num_features)) + " num_features values for " + String(nl)
                    + " leaves")
    var total = 0
    for i in range(nl):  # driver-loop: over one tree's leaves, once per load
        if tr.num_features[i] < 0:
            raise Error("ValueError: LightGBM text model: a negative num_features in linear tree " + String(t))
        if tr.num_features[i] > len(tr.leaf_features) - total:
            # lane w464 (2026-12-17): one compare in this per-leaf loop at load, so the sum cannot wrap back to the
            # listed count (the term loop below would then read past leaf_features)
            raise Error("ValueError: LightGBM text model: linear tree " + String(t) + " lists "
                        + String(len(tr.leaf_features)) + " leaf_features values for more terms than that")
        total += tr.num_features[i]
    if len(tr.leaf_features) != total or len(tr.leaf_coeff) != total:
        raise Error("ValueError: LightGBM text model: linear tree " + String(t) + " lists " + String(len(tr.leaf_features))
                    + " leaf_features and " + String(len(tr.leaf_coeff)) + " leaf_coeff values for "
                    + String(total) + " terms")
    var q = 0
    for i in range(nl):  # driver-loop: over one tree's leaves, once per load
        f.lin_off.append(Int32(len(f.lin_feat)))
        f.lin_len.append(Int32(1 + tr.num_features[i]))
        var c = _ff_pair(tr.leaf_const[i])
        f.lin_feat.append(-1)
        f.lin_hi.append(c[0])
        f.lin_lo.append(c[1])
        for _ in range(tr.num_features[i]):  # driver-loop: over one leaf's terms, once per load
            var feature = tr.leaf_features[q]
            if feature < 0 or feature >= f.n_features:
                raise Error("ValueError: LightGBM text model: linear tree " + String(t) + " names feature "
                            + String(feature) + " of " + String(f.n_features))
            var w = _ff_pair(tr.leaf_coeff[q])
            f.lin_feat.append(Int32(feature))
            f.lin_hi.append(w[0])
            f.lin_lo.append(w[1])
            q += 1


def _lgb_push(mut f: ImportedForest, tr: _LgbTree, t: Int, mut covers: Bool) raises:
    var who = String("LightGBM text model")
    var nl = tr.num_leaves
    if nl < 1 or len(tr.leaf_value) != nl:
        raise Error("ValueError: LightGBM text model: tree " + String(t) + " has a bad leaf count")
    var lo = len(f.feat)
    var ni = nl - 1
    if (len(tr.split_feature) != ni or len(tr.threshold) != ni or len(tr.decision_type) != ni
            or len(tr.left_child) != ni or len(tr.right_child) != ni):
        raise Error("ValueError: LightGBM text model: tree " + String(t) + "'s split arrays differ in length")
    for u in range(ni):  # driver-loop: over one tree's splits, once per load
        var dt = tr.decision_type[u]
        var fl = IMP_F_LGB
        if (dt & 2) != 0:
            fl |= IMP_F_DEFAULT_LEFT
        var mt = (dt >> 2) & 3
        if mt > IMP_MT_NAN:
            raise Error("ValueError: LightGBM text model: unknown missing type")
        fl |= mt << IMP_F_MT_SHIFT
        var thr = Float32(0.0)
        var co = 0
        var cl = 0
        if (dt & 1) != 0:
            fl |= IMP_F_CAT
            # lane w464 (2026-12-17): the range is tested on the stored double before it becomes an Int (a NaN, an
            # infinity or a value past 2**63 has no Int, and ci + 1 wrapped for the largest one)
            var index = tr.threshold[u]
            if not (index > -1.0 and index < Float64(len(tr.cat_boundaries) - 1)):  # what Int() truncates into range
                raise Error("ValueError: LightGBM text model: a categorical split's index is out of range")
            var ci = Int(index)
            var a = tr.cat_boundaries[ci]
            var b = tr.cat_boundaries[ci + 1]
            if a < 0 or b < a or b > len(tr.cat_threshold) or b - a > IMP_MAX_CAT_WORDS:
                raise Error("ValueError: LightGBM text model: bad cat_boundaries")
            co = len(f.cats)
            cl = b - a
            for w in range(a, b):  # driver-loop: over one split's bitset words, once per load
                f.cats.append(UInt32(tr.cat_threshold[w] & 0xFFFFFFFF))
            if cl == 0:
                co = 0
            f.has_cat = True
        else:
            if isnan(tr.threshold[u]):
                raise Error("ValueError: LightGBM text model: a NaN threshold")
            thr = imp_f32_down(tr.threshold[u])
        var l = tr.left_child[u]
        var r = tr.right_child[u]
        # internal nodes keep their index; leaf i (child ~i) is node ni + i
        var lc = l if l >= 0 else ni + (-l - 1)
        var rc = r if r >= 0 else ni + (-r - 1)
        f.push_node(tr.split_feature[u], thr, lc, rc, fl, 0.0, -1, co, cl)
    for _ in range(ni):  # driver-loop: over one tree's splits, once per load
        f.value_lo.append(0.0)
    for i in range(nl):  # driver-loop: over one tree's leaves, once per load
        # the double leaf as a float-float pair: hi the nearest float32, lo the
        # float32 nearest to the exact rest (v - hi is exact in float64)
        var v = tr.leaf_value[i]
        var hi = Float32(v)
        f.push_node(-1, 0.0, -1, -1, 0, hi, i, 0, 0)
        f.value_lo.append(Float32(v - Float64(hi)))
    _lgb_linear_leaves(f, tr, t, lo, ni, nl)
    f.close_tree(t % f.per_iter, Float32(1.0))
    _check_tree(f, lo, ni + nl, f.n_features, who)
    # node covers (lane shap-interact-1): the counts LightGBM's own TreeSHAP
    # uses (`internal_count` for splits, `leaf_count` for leaves)
    if covers and len(tr.internal_count) == ni and len(tr.leaf_count) == nl:
        for u in range(ni):  # driver-loop: over one tree's splits, once per load
            f.cover.append(Float32(tr.internal_count[u]))
        for i in range(nl):  # driver-loop: over one tree's leaves, once per load
            f.cover.append(Float32(tr.leaf_count[i]))
    else:
        covers = False


def lightgbm_load(text: String) raises -> ImportedForest:
    """A LightGBM text model (`Booster.save_model` / `model_to_string`)."""
    var f = ImportedForest()
    f.format = IMP_FORMAT_LIGHTGBM
    var bs = text.as_bytes()
    var n = len(bs)
    var num_class = 1
    var per_iter = -1
    var max_feature = -1
    var have_objective = False
    var in_tree = False
    var t = 0
    var tr = _LgbTree()
    var covers = True
    var ended = False
    var i = 0
    while i < n and not ended:  # driver-loop: one left-to-right scan of the model text (serial by nature)
        var e = i
        while e < n and bs[e] != 10:
            e += 1
        var a = i
        var b = e
        if b > a and bs[b - 1] == 13:
            b -= 1
        i = e + 1
        if b == a:
            continue
        var eq = -1
        for j in range(a, b):  # driver-loop: over one line, once per load
            if bs[j] == 61:
                eq = j
                break
        var key = _substr(text, a, eq if eq >= 0 else b)
        if key == "end of trees":
            ended = True
            continue
        if key == "Tree":
            if in_tree:
                _lgb_push(f, tr, t, covers)
                t += 1
            if per_iter < 1:
                if max_feature < 0:
                    raise Error("ValueError: LightGBM text model: no max_feature_idx before the trees")
                per_iter = num_class
                if per_iter < 1:
                    # lane w464 (2026-12-17): refused here, before the first tree is filed by `t % per_iter` (a
                    # num_class of 0 divided by zero, a negative one filed trees under a negative output)
                    raise Error("ValueError: LightGBM text model: bad header")
                f.n_features = max_feature + 1
                f.n_groups = per_iter
                f.per_iter = per_iter
            if imp_parse_int(text, eq + 1, b) != t:
                raise Error("ValueError: LightGBM text model: trees out of order")
            tr = _LgbTree()
            in_tree = True
            continue
        if not in_tree:
            if eq < 0:
                if key == "average_output":
                    f.average = True
                continue
            if key == "num_class":
                num_class = imp_parse_int(text, eq + 1, b)
            elif key == "num_tree_per_iteration":
                per_iter = imp_parse_int(text, eq + 1, b)
            elif key == "max_feature_idx":
                max_feature = imp_parse_int(text, eq + 1, b)
            elif key == "objective":
                _lgb_objective(f, text, eq + 1, b)
                have_objective = True
            elif key == "feature_names":
                # lane gbdt-gaps-1: the names LightGBM stores (Column_0 ... when none were given)
                var toks = _fields(text, eq + 1, b)
                for q in range(len(toks)):  # driver-loop: over the header's names, once per load
                    f.feature_names.append(_substr(text, toks[q][0], toks[q][1]))
            if per_iter >= 1 and max_feature >= 0:
                f.n_features = max_feature + 1
                f.n_groups = per_iter
                f.per_iter = per_iter
            continue
        if eq < 0:
            continue
        if key == "num_leaves":
            tr.num_leaves = imp_parse_int(text, eq + 1, b)
        elif key == "split_feature":
            tr.split_feature = _lgb_ints(text, eq + 1, b)
        elif key == "threshold":
            tr.threshold = _lgb_floats(text, eq + 1, b)
        elif key == "decision_type":
            tr.decision_type = _lgb_ints(text, eq + 1, b)
        elif key == "left_child":
            tr.left_child = _lgb_ints(text, eq + 1, b)
        elif key == "right_child":
            tr.right_child = _lgb_ints(text, eq + 1, b)
        elif key == "leaf_value":
            tr.leaf_value = _lgb_floats(text, eq + 1, b)
        elif key == "cat_boundaries":
            tr.cat_boundaries = _lgb_ints(text, eq + 1, b)
        elif key == "cat_threshold":
            tr.cat_threshold = _lgb_ints(text, eq + 1, b)
        elif key == "internal_count":
            tr.internal_count = _lgb_ints(text, eq + 1, b)
        elif key == "leaf_count":
            tr.leaf_count = _lgb_ints(text, eq + 1, b)
        elif key == "is_linear":
            tr.linear = imp_parse_int(text, eq + 1, b) != 0
        elif key == "leaf_const":
            tr.leaf_const = _lgb_floats(text, eq + 1, b)
        elif key == "num_features":
            tr.num_features = _lgb_ints(text, eq + 1, b)
        elif key == "leaf_features":
            tr.leaf_features = _lgb_ints(text, eq + 1, b)
        elif key == "leaf_coeff":
            tr.leaf_coeff = _lgb_floats(text, eq + 1, b)
    if in_tree:
        _lgb_push(f, tr, t, covers)
        t += 1
    if not covers:
        f.cover = List[Float32]()
    if t == 0:
        raise Error("ValueError: LightGBM text model: the model holds no trees")
    if not have_objective:
        f.objective = IMP_OBJ_IDENTITY
        f.objective_name = String("custom")
    if f.n_features < 1 or f.per_iter < 1:
        raise Error("ValueError: LightGBM text model: bad header")
    if t % f.per_iter != 0:
        raise Error("ValueError: LightGBM text model: the tree count is not a whole number of iterations")
    if f.objective == IMP_OBJ_SOFTMAX and f.n_groups < 2:
        raise Error("ValueError: LightGBM text model: a multiclass model needs num_class > 1")
    for _ in range(f.n_groups):  # small-loop(outputs): LightGBM folds its init score into the first trees
        f.base.append(0.0)
    if f.n_classes < 0:
        f.n_classes = f.n_groups
    if len(f.feature_names) != 0 and len(f.feature_names) != f.n_features:
        raise Error("ValueError: LightGBM text model: feature_names holds " + String(len(f.feature_names))
                    + " names for " + String(f.n_features) + " features")
    return f^


def imported_forest_load(text: String, format: Int) raises -> ImportedForest:
    """Select a JSON model by its top-level fields or LightGBM by its text header."""
    var fmt = format
    if fmt == IMP_FORMAT_AUTO:
        var bs = text.as_bytes()
        var i = 0
        if len(bs) >= 3 and bs[0] == 0xEF and bs[1] == 0xBB and bs[2] == 0xBF:
            i = 3
        while i < len(bs) and (bs[i] == 32 or bs[i] == 9 or bs[i] == 10 or bs[i] == 13):
            i += 1
        if i < len(bs) and bs[i] == 123:
            var doc = json_parse(text)
            var xgb = doc.get(0, "learner") >= 0
            var cb = doc.get(0, "features_info") >= 0 and (
                doc.get(0, "oblivious_trees") >= 0 or doc.get(0, "trees") >= 0)
            if cb and xgb:
                raise Error("ValueError: ambiguous tree model JSON: both CatBoost and XGBoost signatures")
            if xgb:
                return xgboost_load(doc)
            if cb:
                return catboost_load(doc)
            raise Error("ValueError: unrecognized tree model JSON: missing model format signature")
        elif i + 4 <= len(bs) and _substr(text, i, i + 4) == "tree":
            fmt = IMP_FORMAT_LIGHTGBM
        else:
            raise Error("ValueError: the model is neither an XGBoost JSON model nor a LightGBM text model"
                        " and has no CatBoost JSON signature (save XGBoost and CatBoost models as JSON; UBJSON and"
                        " binary models are not read)")
    if fmt == IMP_FORMAT_XGBOOST:
        return xgboost_load(json_parse(text))
    if fmt == IMP_FORMAT_CATBOOST:
        return catboost_load(json_parse(text))
    if fmt == IMP_FORMAT_LIGHTGBM:
        return lightgbm_load(text)
    if fmt == IMP_FORMAT_GBDT:
        # lane shap-gbdt-1: tested after the two import formats (only the
        # explainer's own code reaches it)
        return gbdt_text_load(text)
    raise Error("ValueError: unknown model format code " + String(fmt))


struct _CatBoostTree(Movable):
    var shape: _GbdtShape
    var dim: Int
    var values: List[Float64]
    var weights: List[Float64]

    def __init__(out self):
        self.shape = _GbdtShape()
        self.dim = 0
        self.values = List[Float64]()
        self.weights = List[Float64]()


def _cb_split(mut shape: _GbdtShape, features: CatBoostFeatures, doc: JsonDoc, split: Int) raises -> Int:
    var rule = features.split(doc, split)
    var flags = IMP_F_LGB | (IMP_MT_NAN << IMP_F_MT_SHIFT)
    # xtrees/catboost_split.mojo `catboost_gt`: a NaN goes right only for a nan_right split whose border is not
    # +inf. Marking a +inf border default-left changes nothing for the scorers (they send that NaN left either
    # way). Lane cxc-catboost: TreeSHAP no longer walks these nodes by the LightGBM rule; it calls the scorers' own
    # body (xtrees/catboost_predict.mojo `catboost_node_right`), so the flag is only the scorers' nan_right word.
    if not rule[2] or (isinf(rule[1]) and rule[1] > 0):
        flags |= IMP_F_DEFAULT_LEFT
    return shape.add_threshold(rule[0], rule[1], flags)


def _cb_values(doc: JsonDoc, node: Int, allow_scalar: Bool) raises -> List[Float64]:
    if node < 0:
        raise Error("ValueError: CatBoost JSON model: missing leaf values or weights")
    var values = List[Float64]()
    if allow_scalar and Int(doc.kind[node]) == J_NUM:
        values.append(doc.number(node))
        return values^
    if Int(doc.kind[node]) != J_ARR:
        raise Error("ValueError: CatBoost JSON model: expected an array of numbers")
    var child = doc.first[node]
    while child >= 0:  # driver-loop: over the stored values of one tree, read once at import
        if Int(doc.kind[child]) != J_NUM:
            raise Error("ValueError: CatBoost JSON model: expected a numerical tree value")
        values.append(doc.number(child))
        child = doc.next[child]
    return values^


def _cb_symmetric(doc: JsonDoc, node: Int, features: CatBoostFeatures) raises -> _CatBoostTree:
    # CatBoost GetObliviousModelTreesJson: a leaf's index is the bit for
    # each split in file order, least significant first; outputs are adjacent.
    var tree = _CatBoostTree()
    var splits = doc.need(node, "splits", "an oblivious tree")
    if Int(doc.kind[splits]) != J_NULL and Int(doc.kind[splits]) != J_ARR:
        raise Error("ValueError: CatBoost JSON model: expected the splits array of a symmetric tree")
    var depth = doc.count[splits]
    if depth > 30:
        raise Error("ValueError: CatBoost JSON model: expanded tree exceeds the signed node-index range")
    var count = 1 << depth
    tree.values = _cb_values(doc, doc.need(node, "leaf_values", "an oblivious tree"), False)
    if len(tree.values) < count or len(tree.values) % count != 0:
        raise Error("ValueError: CatBoost JSON model: leaf_values must hold every output of every leaf")
    tree.dim = len(tree.values) // count
    var weights = doc.get(node, "leaf_weights")
    if weights >= 0 and Int(doc.kind[weights]) != J_NULL:
        tree.weights = _cb_values(doc, weights, False)
        if len(tree.weights) != count:
            raise Error("ValueError: CatBoost JSON model: leaf_weights must hold one weight per leaf")
    var levels = _GbdtShape()
    var split = doc.first[splits]
    while split >= 0:  # driver-loop: over the splits of one tree, once per level
        _ = _cb_split(levels, features, doc, split)
        split = doc.next[split]
    tree.shape = _oblivious_shape(levels)
    return tree^


def _cb_asymmetric(doc: JsonDoc, root: Int, features: CatBoostFeatures) raises -> _CatBoostTree:
    # CatBoost GetNonSymmetricModelTrees imports the JSON left child before
    # the right and assigns leaf ids in that order. Use an explicit stack.
    var tree = _CatBoostTree()
    var pending = List[Tuple[Int, Int, Int]]()
    pending.append((root, -1, 0))
    while len(pending) > 0:  # driver-loop: over the nodes of one JSON tree, once per import
        var work = pending.pop()
        var node = work[0]
        var value = doc.get(node, "value")
        var split = doc.get(node, "split")
        var at: Int
        if value >= 0:
            if split >= 0 or doc.get(node, "left") >= 0 or doc.get(node, "right") >= 0:
                raise Error("ValueError: CatBoost JSON model: a leaf also declares a split or children")
            var vals = _cb_values(doc, value, True)
            if tree.dim == 0:
                tree.dim = len(vals)
            if tree.dim == 0 or len(vals) != tree.dim:
                raise Error("ValueError: CatBoost JSON model: inconsistent leaf output dimensions")
            at = tree.shape.add_leaf(len(tree.values) // tree.dim)
            for j in range(tree.dim):  # small-loop: this leaf's output dimensions
                tree.values.append(vals[j])
            var weight = doc.need(node, "weight", "a nonsymmetric leaf")
            if Int(doc.kind[weight]) != J_NUM:
                raise Error("ValueError: CatBoost JSON model: expected a numerical leaf weight")
            tree.weights.append(doc.number(weight))
        else:
            if split < 0:
                raise Error("ValueError: CatBoost JSON model: a node must carry a split or a leaf value")
            at = _cb_split(tree.shape, features, doc, split)
            pending.append((doc.need(node, "right", "a split node"), at, 1))
            pending.append((doc.need(node, "left", "a split node"), at, 0))
        tree.shape.link(work[1], work[2], at)
    return tree^


def _cb_labels(doc: JsonDoc, arr: Int, count: Int, mut f: ImportedForest) raises -> Bool:
    """The stored labels at `arr` into f.class_labels (or f.class_labels_text); False when absent or empty."""
    if arr < 0 or Int(doc.kind[arr]) == J_NULL:
        return False
    if Int(doc.kind[arr]) != J_ARR or (doc.count[arr] != 0 and doc.count[arr] != count):
        raise Error("ValueError: CatBoost JSON model: invalid class label count")
    if doc.count[arr] == 0:
        return False
    var labels = List[Int64](capacity=count)
    var reals = List[Int64](capacity=count)
    var texts = List[String](capacity=count)
    var text = False
    var real = False
    var child = doc.first[arr]
    while child >= 0:  # driver-loop: over the exported classifier's labels, at import
        var kind = Int(doc.kind[child])
        if kind == J_NUM:
            var v = doc.number(child)
            # the label as the model file spells it (its own token bytes, never reprinted from the double)
            texts.append(_substr(doc.text, doc.a[child], doc.b[child]))
            reals.append(bitcast[DType.int64](v))
            # an exact integer in int64's range (2^63 is the first double past it)
            if v == v and v >= -9223372036854775808.0 and v < 9223372036854775808.0 and Float64(Int64(v)) == v:
                labels.append(Int64(v))
            else:
                real = True
        elif kind == J_STR:
            text = True
            texts.append(doc.decoded_string(child))
        else:
            raise Error("ValueError: CatBoost JSON model: a class label must be a number or a string")
        child = doc.next[child]
    if text or real:
        # lane cxc-catboost: the labels kept as text (they reach the member through XT_IMPORT_TEXTS). Every label a
        # number and one of them not an integer: the labels are float64, their bits in class_labels
        f.class_labels = List[Int64]()
        if not text:
            swap(f.class_labels, reals)
        f.class_labels_text = True
        f.class_label_texts = texts^
    else:
        f.class_labels = labels^
    return True


def _cb_class_labels(doc: JsonDoc, info: Int, count: Int, mut f: ImportedForest) raises:
    # The labels CatBoost's classifier stores, in score order, as CatBoostClassifier.classes_ gives them
    # (class_names, else class_to_label); none stored: 0 .. n_classes - 1.
    var labels = doc.get(info, "class_params")
    if labels < 0:
        labels = doc.get(info, "multiclass_params")
    if labels >= 0:
        if Int(doc.kind[labels]) != J_OBJ:
            raise Error("ValueError: CatBoost JSON model: invalid class_params")
        if _cb_labels(doc, doc.get(labels, "class_names"), count, f):
            return
        var declared = doc.get(labels, "classes_count")
        if declared >= 0 and doc.integer(declared) > 0:
            if doc.integer(declared) != count:
                raise Error("ValueError: CatBoost JSON model: classes_count differs from the score dimensions")
            return
        if _cb_labels(doc, doc.get(labels, "class_to_label"), count, f):
            return
    var processing = doc.get(doc.get(info, "params"), "data_processing_options")
    _ = _cb_labels(doc, doc.get(processing, "class_names"), count, f)


def _cb_objective(mut f: ImportedForest, doc: JsonDoc) raises:
    var info = doc.get(0, "model_info")
    var params = doc.get(info, "params")
    var loss = doc.get(params, "loss_function")
    var name: String
    if loss >= 0:
        name = doc.string(doc.need(loss, "type", "loss_function"))
    else:
        # CatBoost GetLossDescription also accepts a serialized standalone
        # description when the model did not keep the training parameters.
        var stored = doc.need(info, "loss_function", "model_info")
        var desc = json_parse(doc.decoded_string(stored))
        name = desc.string(desc.need(0, "type", "loss_function"))
    f.objective_name = name
    if name == "Logloss" or name == "CrossEntropy" or name == "Focal":
        if f.n_groups != 1:
            raise Error("ValueError: CatBoost JSON model: a binary classifier requires one output")
        f.n_classes = 2
        f.objective = IMP_OBJ_SIGMOID
    elif name == "MultiClass" or name == "MultiClassOneVsAll":
        if f.n_groups < 2:
            raise Error("ValueError: CatBoost JSON model: a multiclass classifier requires multiple outputs")
        f.n_classes = f.n_groups
        f.objective = IMP_OBJ_SOFTMAX if name == "MultiClass" else IMP_OBJ_SIGMOID
    elif name == "MultiLogloss" or name == "MultiCrossEntropy":
        # a multi-label classifier: one probability a label
        f.n_classes = f.n_groups
        f.objective = IMP_OBJ_SIGMOID
    elif name == "Poisson" or name == "Tweedie":
        f.objective = IMP_OBJ_EXP
    elif (name == "RMSE" or name == "MAE" or name == "Quantile" or name == "MultiQuantile" or name == "MAPE"
          or name == "Huber" or name == "Lq" or name == "Expectile" or name == "LogCosh" or name == "FairLoss"
          or name == "MultiRMSE" or name == "MultiRMSEWithMissingValues" or name == "Cox"
          or name == "PairLogit" or name == "PairLogitPairwise" or name == "YetiRank" or name == "YetiRankPairwise"
          or name == "QueryRMSE" or name == "QuerySoftMax" or name == "QueryCrossEntropy"
          or name == "LambdaMart" or name == "StochasticRank" or name == "StochasticFilter"
          or name == "GroupQuantile" or name == "LogLinQuantile" or name == "SurvivalAft"):
        # (CatBoostRegressor.predict answers RawFormulaVal for every loss but Poisson, Tweedie and RMSEWithUncertainty)
        f.objective = IMP_OBJ_IDENTITY
    elif name == "RMSEWithUncertainty":
        if f.n_groups != 2:
            raise Error("ValueError: CatBoost JSON model: RMSEWithUncertainty requires two outputs")
        f.objective = IMP_OBJ_VARIANCE
    else:
        # the raw scores are the trees', scale and bias whatever the loss. (lane w1089b) A loss of the user's own is
        # saved as 'PythonUserDefinedPerObject' or 'PythonUserDefinedMultiTarget', and CatBoost's predict answers the
        # raw scores of such a model (Q13 of w1089/probes.txt); another name is no loss this reader knows
        f.objective = IMP_OBJ_IDENTITY if name.startswith("PythonUserDefined") else IMP_OBJ_UNKNOWN
    if f.n_classes > 0:
        var classes = f.n_classes  # a copy: f is passed mutably beside it
        _cb_class_labels(doc, info, classes, f)


def catboost_load(doc: JsonDoc) raises -> ImportedForest:
    """CatBoost's JSON export of symmetric and nonsymmetric tree ensembles."""
    var f = ImportedForest()
    f.format = IMP_FORMAT_CATBOOST
    var features = build_catboost_features(doc)
    f.n_features = features.raw_width
    swap(f.feature_names, features.feature_names)
    f.catboost_features = features^
    f.has_cat = f.prediction_width() > f.n_features
    var trees = doc.get(0, "oblivious_trees")
    var symmetric = trees >= 0
    if symmetric and doc.get(0, "trees") >= 0:
        raise Error("ValueError: CatBoost JSON model: conflicting symmetric and nonsymmetric tree arrays")
    if not symmetric:
        trees = doc.need(0, "trees", "the model")
    if Int(doc.kind[trees]) != J_ARR or doc.count[trees] == 0:
        raise Error("ValueError: CatBoost JSON model: expected a nonempty tree array")
    var node = doc.first[trees]
    var covered = True
    while node >= 0:  # driver-loop: over the stored ensemble in prediction order, once per load
        var tr: _CatBoostTree
        if symmetric:
            tr = _cb_symmetric(doc, node, f.catboost_features)
        else:
            tr = _cb_asymmetric(doc, node, f.catboost_features)
        if f.n_trees() == 0:
            f.n_groups = tr.dim
            f.per_iter = tr.dim
            f.leaf_step = tr.dim
        if tr.dim != f.n_groups:
            raise Error("ValueError: CatBoost JSON model: inconsistent output dimension across trees")
        if len(tr.shape.feat) > (2147483647 - f.n_nodes()) // tr.dim:
            raise Error("ValueError: CatBoost JSON model: expanded ensemble exceeds the signed node-index range")
        var covers = List[Float32]()
        if covered and len(tr.weights) > 0:
            covers = _leaf_covers(tr.shape, tr.weights)
        elif covered:
            covered = False
            f.cover = List[Float32]()
        for j in range(tr.dim):  # driver-loop: store each output as one group in this iteration
            for u in range(len(tr.shape.feat)):  # driver-loop: over one tree's nodes at import
                var leaf = Int(tr.shape.leaf[u])
                var v = Float64(0.0) if leaf < 0 else tr.values[leaf * tr.dim + j]
                f.push_node(Int(tr.shape.feat[u]), tr.shape.thr[u], Int(tr.shape.left[u]), Int(tr.shape.right[u]),
                            Int(tr.shape.flags[u]), Float32(v), leaf if leaf >= 0 else u, 0, 0)
                f.catboost_leaf_bits.append(bitcast[DType.uint64](v))
                if covered:
                    f.cover.append(covers[u])
            f.close_tree(j, 1.0)
        node = doc.next[node]
    _cb_objective(f, doc)
    var sb = doc.get(0, "scale_and_bias")
    if sb >= 0:
        if Int(doc.kind[sb]) != J_ARR or doc.count[sb] != 2:
            raise Error("ValueError: CatBoost JSON model: expected [scale, bias] in scale_and_bias")
        var scale = doc.first[sb]
        if Int(doc.kind[scale]) != J_NUM:
            raise Error("ValueError: CatBoost JSON model: expected a numerical scale")
        f.catboost_scale = doc.number(scale)
        if isnan(f.catboost_scale) or isinf(f.catboost_scale):
            raise Error("ValueError: CatBoost JSON model: scale must be finite")
        var bias = doc.next[scale]
        if Int(doc.kind[bias]) != J_NULL:
            # Exports before vector biases wrote one number; CatBoost's JSON
            # reader still accepts it (one output: the count check below).
            f.catboost_bias = _cb_values(doc, bias, True)
    if len(f.catboost_bias) == 0:
        f.catboost_bias = List[Float64](length=f.n_groups, fill=0.0)
    if len(f.catboost_bias) != f.n_groups:
        raise Error("ValueError: CatBoost JSON model: expected one bias per output")
    for bias in f.catboost_bias:  # small-loop: TModelTrees::SetScaleAndBias checks each output at load
        if isnan(bias) or isinf(bias):
            raise Error("ValueError: CatBoost JSON model: bias must be finite")
    # TreeSHAP's float32 form of the model: margin_j = scale * sum of tree leaves + bias_j. Lane cxc-catboost (was,
    # lane cxb-catboost: the binary64 leaf rounded to float32 and multiplied by the scale rounded to float32 as each
    # tree's weight, two roundings and a rounded product per leaf): each leaf's value is its binary64 value times
    # the binary64 scale, rounded ONCE to float32 here, every tree weight 1 (a rounded product by 1 is exact), and
    # output j's base the bias rounded once. The SHAP units (xtrees/shap_imported.mojo) take them as they take an
    # XGBoost model's leaves and base margin, the same statements on the host and every device. The contributions
    # sum to the scorer's margin only to float32 rounding (TreeSHAP's terms are products of path fractions, and the
    # scorer sums binary64 leaves and rounds once: xtrees/catboost_predict.mojo); no column claims more. The scorers
    # never read value, tree_weight or base for CatBoost.
    var scale = f.catboost_scale
    for g in range(f.n_nodes()):  # driver-loop: over the model's nodes, once per load
        if f.feat[g] < 0:
            f.value[g] = Float32(bitcast[DType.float64](f.catboost_leaf_bits[g]) * scale)
    f.base = List[Float32](capacity=f.n_groups)
    for j in range(f.n_groups):  # small-loop: one base per output, once per load
        f.base.append(Float32(f.catboost_bias[j]))
    if f.has_cat:
        _cb_shap_classes(f)
    return f^


def _cb_shap_classes(mut f: ImportedForest) raises:
    """Lane cxc-catboost: the SHAP identity of every split of a CatBoost model with one-hot or CTR splits
    (`ImportedForest.shap_feat`) and the class tables, once per load. A class is numbered at the first split (node
    order) whose credited column set is new; the numbering only names slots, and every column folds its classes in
    ascending class order on every column."""
    var width = f.prediction_width()
    var class_of_col = List[Int32](length=max(width, 1), fill=Int32(-1))
    var keys = Dict[String, Int]()
    var combos = List[List[Int]]()
    var nn = f.n_nodes()
    f.shap_feat = List[Int32](capacity=nn)
    for g in range(nn):  # driver-loop: over the model's nodes, once per load
        var col = Int(f.feat[g])
        if col < 0:
            f.shap_feat.append(Int32(-1))
            continue
        if col >= width:
            raise Error("ValueError: CatBoost JSON model: a split reads a column past the prepared input")
        if class_of_col[col] < 0:
            var combo = cb_column_combination(f.catboost_features, col)
            if len(combo) == 0 and f.shap_refusal.byte_length() == 0:
                f.shap_refusal = String(
                    "NotImplementedError: TreeExplainer: this CatBoost model has a CTR split whose projection holds"
                    " no categorical feature value (only exact values or float borders); CatBoost's ShapValues"
                    " credits such a split to no input column, so its SHAP values are not defined"
                )
            var key = String("")
            for i in range(len(combo)):  # small-loop(a class's few columns)
                key += String(combo[i]) + ","
            if key not in keys:
                keys[key] = len(combos)
                combos.append(combo.copy())
            class_of_col[col] = Int32(keys[key])
        f.shap_feat.append(class_of_col[col])
    var nc = len(combos)
    f.shap_classes = nc
    f.shap_cls_off = List[Int32](capacity=nc + 1)
    f.shap_cls_off.append(0)
    var d = f.n_features
    var per_feature = List[Int](length=max(d, 1), fill=0)
    for c in range(nc):  # driver-loop: over the classes, once per load
        for i in range(len(combos[c])):  # small-loop(a class's few columns)
            var col = combos[c][i]
            if col < 0 or col >= d:
                raise Error("ValueError: CatBoost JSON model: a split is credited to a column past the input")
            f.shap_cls_feat.append(Int32(col))
            per_feature[col] += 1
        f.shap_cls_off.append(Int32(len(f.shap_cls_feat)))
    f.shap_feat_off = List[Int32](capacity=d + 1)
    f.shap_feat_off.append(0)
    for col in range(d):  # driver-loop: over the input columns, once per load
        f.shap_feat_off.append(f.shap_feat_off[col] + Int32(per_feature[col]))
    f.shap_feat_cls = List[Int32](length=max(len(f.shap_cls_feat), 1), fill=Int32(0))
    var fill = List[Int](length=max(d, 1), fill=0)
    for c in range(nc):  # driver-loop: classes ascending, so each column's classes are ascending
        for i in range(len(combos[c])):  # small-loop(a class's few columns)
            var col = combos[c][i]
            f.shap_feat_cls[Int(f.shap_feat_off[col]) + fill[col]] = Int32(c)
            fill[col] += 1


def imported_forest_read(source: String, is_path: Bool, format: Int) raises -> ImportedForest:
    """`imported_forest_load` of the text `source`, or of the file it names."""
    if not is_path:
        return imported_forest_load(source, format)
    # THE TEXT RULE (core/text_utf8.mojo), once, here. A model file is never refused for a byte the reader discards
    # (LightGBM's parameters section holds paths in the writer's own encoding; a JSON model holds members this reader
    # never reads): `text_of_file_replaced` scans the file once and, only when it holds a byte that is not UTF-8,
    # replaces it by U+FFFD so that every word a refusal quotes is valid text. The texts the forest KEEPS are then
    # refused when one holds a replaced byte (`_kept_texts_check`), once per load and only for such a file
    var bytes = List[UInt8]()
    with open(source, "r") as fh:
        bytes = fh.read_bytes()
    var first_bad = -1
    var forest = imported_forest_load(text_of_file_replaced(bytes^, first_bad), format)
    if first_bad >= 0:
        _kept_texts_check(forest, source, first_bad)
    return forest^


def _kept_texts_check(forest: ImportedForest, path: String, first_bad: Int) raises:
    """The texts a forest keeps and answers (its objective, feature names and class labels), read from a file whose
    byte `first_bad` is not UTF-8 text: refused when one of them holds a replaced byte, never repaired (two different
    labels or names must not become one). Once per load of such a file; a valid file never reaches this."""
    var what = String("")
    if text_holds_replacement(forest.objective_name):
        what = String("objective")
    for i in range(len(forest.feature_names)):  # driver-loop: over the model's feature names, once per load
        if what.byte_length() == 0 and text_holds_replacement(forest.feature_names[i]):
            what = String("feature name " + String(i))
    for i in range(len(forest.class_label_texts)):  # driver-loop: over the model's class labels, once per load
        if what.byte_length() == 0 and text_holds_replacement(forest.class_label_texts[i]):
            what = String("class label " + String(i))
    if what.byte_length() > 0:
        raise Error("ValueError: " + path + ": the model file is not valid UTF-8 text (its byte " + String(first_bad)
                    + ") and its " + what + " holds a byte that is not text")


# ------------------------------------------------- GradientBoosting text --
# Lane shap-gbdt-1 (2026-11-29): TreeExplainer over this library's own
# GradientBoosting. The model text (gbdt/models/model_text.mojo, the format
# `GradientBoosting.model_` holds) is converted ONCE per explainer into an
# ImportedForest, so the imported model's TreeSHAP units
# (xtrees/shap_imported.mojo) explain it on every column; no unit, kernel or
# runner of any existing explainer changes.
#
# THE CONVERSION, AND WHY IT IS THE MODEL'S OWN PREDICT. GradientBoosting
# predicts (gbdt/gbdt_host_predict.mojo, the GPU kernels it mirrors) by
# quantizing x to the bin = the number of the feature's borders x EXCEEDS,
# then walking each tree on `bin > b` (TakeGreater), seeding every output
# with Float32(bias) and adding one float32 leaf value per tree in tree
# order. For non-decreasing borders, `bin > b` is exactly `x > border[b]`
# (every border before b is exceeded when border[b] is), so a split is
# LightGBM's numeric rule `x <= border[b]` LEFT (`imp_child`, IMP_F_LGB),
# threshold = the border's own float32; a bin index at or past the last
# border never goes right (threshold +inf). NaN: under `as_false` (nan_mode
# 'Min', the default) predict substitutes -inf, which exceeds no border:
# LEFT, the node's default direction with missing type NaN; under `as_true`
# ('Max') +inf, which exceeds every finite border: RIGHT; under `as_is` (a
# feature that held no NaN in training) predict REFUSES a NaN, and so does the
# explainer (`nan_refuse`, checked once per call over X and the background
# rows by xtrees/shap_imported.mojo `shap_imp_nan_unit`). The trees:
#   * oblivious (SymmetricTree): depth D, level l splits on split[l], leaf
#     index = sum over levels of (went right) << l; expanded to the full tree
#     of 2^D leaves, pre-order, the leaf reached being that index;
#   * non-symmetric (Depthwise, Lossguide): the pre-order `node` records,
#     whose subtree sizes are LEAF counts (left child i + 1, right child
#     i + left_subtree, a subtree of 1 a leaf, bin = the leaves to its left),
#     re-laid with explicit children; a tree with no node is one leaf.
# A tree of `dim` outputs becomes `dim` trees, tree t output j at position
# t * dim + j in group j, its leaves the values [leaf * dim + j]; base[j] =
# Float32(bias) for every j. So output j's margin through `imp_margin_unit` is
# predict's own sequence (Float32(bias), then each tree's float32 leaf in tree
# order, a product by the weight 1 being exact), bit for bit, but for the
# flush of subnormal inputs and partial sums every imported model shares.
# COVERS: every tree a fit of this version grew carries `weight` records (the
# training rows' weights a leaf: a non-symmetric tree's from its grower, a
# symmetric one's from the fit's importances, gbdt/gbdt_member.mojo
# `_text_view`): a leaf's cover is its weight and a split's the sum of its two
# children (float64, rounded once). A text without them (a symmetric model
# saved by an older version) has none, and TreeExplainer needs background data.
# CATEGORICAL MODELS (lane w1060) take the imported CatBoost model's form: the
# walks read a prepared matrix (xtrees/catboost_features.mojo: the input's
# columns, their categorical ones as the dense codes of the model's category
# map, then one 0 / 1 column a one-hot split and one value column a category
# statistic, a CTR or a combination of features), and a split is credited to
# the categorical columns it reads, equally (`_gbdt_projection`).
# REFUSED BY NAME: ExperimentalTwoLevelFeatureFreq's tensor columns, unsorted
# borders, a dim that differs between trees, an unknown record (the reader's
# rule: never skipped). The bits of every float are read from the hex half of
# its token, which is what the GBDT reader loads.

#: gbdt/data/quantization.mojo NAN_TREATMENT_* (the codes the model text
#: spells as_is, as_false, as_true)
comptime _GBDT_NAN_AS_IS = 0
comptime _GBDT_NAN_AS_FALSE = 1
comptime _GBDT_NAN_AS_TRUE = 2
#: gbdt/models/model_text.mojo MODEL_TEXT_NAME / MODEL_TEXT_VERSION
comptime _GBDT_TEXT_NAME = "mojolearn-model"
comptime _GBDT_TEXT_VERSION = 2
#: the GBDT reader's bounds (load_model_text): oblivious depth, node count
comptime _GBDT_MAX_DEPTH = 16
comptime _GBDT_MAX_NODES = 2147483646


# (lane w1089c) By design: no reference library has a model of this form (ExperimentalTwoLevelFeatureFreq is this
# library's own; CatBoost's combinations are tables of the input's categories, which are served), so there is no
# rule by which its second level's splits are credited to the input's columns.
def _gbdt_refuse_tensor() -> Error:
    return Error("NotImplementedError: TreeExplainer: this model's category statistics are tables of two levels"
                 " (ExperimentalTwoLevelFeatureFreq): a column of the second level is a statistic of a statistic."
                 " Explain a GradientBoosting model fitted with cat_features, or use KernelExplainer")


#: what a model column reads (the `type` token)
comptime _GBDT_COL_FLOAT = 0
comptime _GBDT_COL_CAT = 1       # a one-hot column: equality splits on its bins
comptime _GBDT_COL_CTR = 2       # a statistic of one categorical input column
comptime _GBDT_COL_TREE_CTR = 3  # a statistic of a combination of features (the model's last columns)
#: a combination's member kinds (gbdt/models/combination_map.mojo)
comptime _GBDT_MEMBER_CAT = 0
comptime _GBDT_MEMBER_FLOAT = 1
comptime _GBDT_MEMBER_ONE_HOT = 2


struct _GbdtTable(Copyable, Movable):
    """One `ctr_table` or `combination_table` record with its `ctr_entry` counts."""
    var column: Int
    var source: Int        # the categorical input column, or the combination's ordinal
    var combined: Bool
    var by_target: Bool    # Borders: counts per target class; else one count an entry over the denominator
    var pn: Float32
    var pd: Float32
    var shift: Float32
    var scale: Float32
    var denominator: Int
    var classes: Int
    var target: Int
    var entries: Int
    var counts: List[Int]

    def __init__(out self, t: List[String], who: String) raises:
        if len(t) != 22:
            raise Error(who + "a `" + t[0] + "` record has 22 fields")
        self.column = Int(t[1])
        self.source = Int(t[3])
        self.combined = t[0] == "combination_table"
        self.by_target = t[5] == "Borders"
        if not self.by_target and t[5] != "FeatureFreq" and t[5] != "Counter":
            raise Error(who + "a category table of the unknown type " + t[5])
        self.pn = _gbdt_f32(t[7])
        self.pd = _gbdt_f32(t[9])
        self.shift = _gbdt_f32(t[11])
        self.scale = _gbdt_f32(t[13])
        self.denominator = Int(t[15])
        self.classes = Int(t[17])
        self.target = Int(t[19])
        self.entries = Int(t[21])
        self.counts = List[Int]()
        if self.source < 0 or self.entries < 0 or self.denominator < 0:
            raise Error(who + "a category table holds a negative count")
        if self.by_target and (self.classes < 2 or self.target < 0 or self.target >= self.classes):
            raise Error(who + "a category table has invalid target classes")

    def width(self) -> Int:
        return self.classes if self.classes > 0 else 1

    def value(self, entry: Int) -> Float32:
        """Entry `entry`'s statistic; `entries` and above: a category the fit did not see."""
        var good = 0
        var total = self.denominator
        var seen = entry < self.entries
        if not self.by_target:
            if seen:
                good = self.counts[entry * self.width()]
        else:
            total = 0
            if seen:
                for c in range(self.classes):  # small-loop(target classes)
                    var hits = self.counts[entry * self.classes + c]
                    total += hits
                    if c > self.target:
                        good += hits
        return cb_table_value(good, total, self.pn, self.pd, self.shift, self.scale)


struct _GbdtCombination(Copyable, Movable):
    """One `combination` record: its members and the member tuples the fit held, one a table entry."""
    var declared: Int
    var groups: Int
    var kinds: List[Int]
    var features: List[Int]
    var borders: List[Float32]
    var codes: List[Int]
    var nan_above: List[Bool]
    var tuples: List[Int]

    def __init__(out self, declared: Int, groups: Int):
        self.declared = declared
        self.groups = groups
        self.kinds = List[Int]()
        self.features = List[Int]()
        self.borders = List[Float32]()
        self.codes = List[Int]()
        self.nan_above = List[Bool]()
        self.tuples = List[Int]()

    def add_member(mut self, t: List[String], who: String) raises:
        var kind = t[3] if len(t) > 4 else String("")
        var border = Float32(0.0)
        var code = 0
        var above = False
        if kind == "cat" and len(t) == 5:
            self.kinds.append(_GBDT_MEMBER_CAT)
        elif kind == "float" and len(t) == 9:
            self.kinds.append(_GBDT_MEMBER_FLOAT)
            border = bitcast[DType.float32](UInt32(Int(t[6])))
            above = Int(t[8]) != 0
        elif kind == "one_hot" and len(t) == 7:
            self.kinds.append(_GBDT_MEMBER_ONE_HOT)
            code = Int(t[6])
        else:
            raise Error(who + "malformed `combination_member` record")
        self.features.append(Int(t[4]))
        self.borders.append(border)
        self.codes.append(code)
        self.nan_above.append(above)


struct _GbdtColumns(Movable):
    """The model's columns as its records give them, in model order, with the tables behind them and the one-hot splits
    of its trees."""
    var kinds: List[Int]
    var tables: List[_GbdtTable]
    var combinations: List[_GbdtCombination]
    var hot_column: List[Int]   # each distinct (column, bin) of an equality split
    var hot_bin: List[Int]
    var hot_of: Dict[Int, Int]

    def __init__(out self):
        self.kinds = List[Int]()
        self.tables = List[_GbdtTable]()
        self.combinations = List[_GbdtCombination]()
        self.hot_column = List[Int]()
        self.hot_bin = List[Int]()
        self.hot_of = Dict[Int, Int]()

    def one_hot(mut self, column: Int, bin: Int) raises -> Int:
        """The ordinal of the equality split `bin` of the one-hot column `column`."""
        var b = min(bin, 65535)  # (a column has at most 256 bins: one past them is never reached)
        var name = column * 65536 + b
        if name not in self.hot_of:
            self.hot_of[name] = len(self.hot_column)
            self.hot_column.append(column)
            self.hot_bin.append(b)
        return self.hot_of[name]

    def record(mut self, t: List[String], who: String) raises:
        """One table or combination record (between the columns and the first tree)."""
        ref kind = t[0]
        if kind == "ctr_table" or kind == "combination_table":
            if len(self.tables) > 0 and len(self.tables[len(self.tables) - 1].counts) != (
                    self.tables[len(self.tables) - 1].entries * self.tables[len(self.tables) - 1].width()):
                raise Error(who + "a category table is incomplete")
            self.tables.append(_GbdtTable(t, who))
        elif kind == "ctr_entry":
            var last = len(self.tables) - 1
            if last < 0 or len(t) != 3 + self.tables[last].width() or Int(t[1]) != self.tables[last].column or (
                    Int(t[2]) * self.tables[last].width() != len(self.tables[last].counts)):
                raise Error(who + "`ctr_entry` records must follow their table, in order")
            for i in range(3, len(t)):  # small-loop(target classes)
                self.tables[last].counts.append(_count_of(t[i], who))
        elif kind == "combination":
            if len(t) != 6 or Int(t[1]) != len(self.combinations) or Int(t[3]) < 1 or Int(t[5]) < 1:
                raise Error(who + "malformed `combination` record")
            self.combinations.append(_GbdtCombination(Int(t[3]), Int(t[5])))
        elif kind == "combination_member" or kind == "combination_group":
            var last = len(self.combinations) - 1
            if last < 0 or len(t) < 4 or Int(t[1]) != last:
                raise Error(who + "a `" + kind + "` outside its `combination`")
            if kind == "combination_member":
                if Int(t[2]) != len(self.combinations[last].kinds):
                    raise Error(who + "`combination_member` records must arrive in order")
                self.combinations[last].add_member(t, who)
            else:
                if len(t) != 3 + self.combinations[last].declared or (
                        Int(t[2]) * self.combinations[last].declared != len(self.combinations[last].tuples)):
                    raise Error(who + "`combination_group` records must arrive in order")
                for i in range(3, len(t)):  # small-loop(a combination's members)
                    self.combinations[last].tuples.append(_count_of(t[i], who))
        else:
            raise Error(who + "unknown record `" + kind + "`")


def _count_of(tok: String, who: String) raises -> Int:
    var v = Int(tok)
    if v < 0 or v > 4294967295:
        raise Error(who + "a category table holds the count " + tok)
    return v


def _gbdt_projection(cols: _GbdtColumns, used: List[Bool], borders: List[List[Float32]], treat: List[Int],
                     who: String, mut plan: CatBoostFeatures, mut input_of: List[Int], mut at: List[Int]) raises:
    """The prepared matrix of a categorical model (`plan`), the input column each model column reads (`input_of`; -1 for
    a combination's), and the prepared column of each model column a split reads, then of each one-hot split (`at`; -1
    where none is made). A one-hot split tests whether predict's bin, the number of the column's borders its value
    exceeds, is the split's: above the border before it and not above the border after it. Once per load."""
    var n = len(cols.kinds)
    var table_of = List[Int](length=n, fill=-1)
    for i in range(len(cols.tables)):  # driver-loop: over the model's tables, once per load
        ref tab = cols.tables[i]
        if tab.column < 0 or tab.column >= n or table_of[tab.column] >= 0 or (
                cols.kinds[tab.column] != (_GBDT_COL_TREE_CTR if tab.combined else _GBDT_COL_CTR)):
            raise Error(who + "a category table names column " + String(tab.column) + ", which is not its own")
        if len(tab.counts) != tab.entries * tab.width():
            raise Error(who + "a category table is incomplete")
        table_of[tab.column] = i
    var inputs = 0
    var before = -1  # the categorical input of the statistics column just before
    for c in range(n):  # driver-loop: over the model's columns, once per load
        var kind = cols.kinds[c]
        if kind == _GBDT_COL_FLOAT or kind == _GBDT_COL_CAT:
            input_of.append(inputs)
            inputs += 1
            before = -1
            continue
        if table_of[c] < 0:
            raise Error(who + "the categorical statistic of column " + String(c) + " has no table")
        if kind == _GBDT_COL_TREE_CTR:
            input_of.append(-1)
            continue
        var source = cols.tables[table_of[c]].source
        if source != before:
            if source != inputs:
                raise Error(who + "the categorical statistics of column " + String(c) + " are out of order")
            inputs += 1
            before = source
        input_of.append(source)
    plan.raw_width = inputs
    plan.codes = True
    var ordinal = Dict[Int, Int]()
    for c in range(n):  # driver-loop: over the model's columns, once per load
        if cols.kinds[c] == _GBDT_COL_FLOAT:
            at.append(input_of[c])
            continue
        if cols.kinds[c] == _GBDT_COL_CAT or not used[c]:
            at.append(-1)
            continue
        ref tab = cols.tables[table_of[c]]
        var parts = CodeProjection()
        var credit = List[Int]()
        var keys = List[UInt64](capacity=tab.entries)
        if not tab.combined:
            parts.category(_ordinal_of(tab.source, ordinal, plan))
            credit.append(tab.source)
            for e in range(tab.entries):  # driver-loop: over one table's categories, once per load
                var operands: List[Int] = [e]
                keys.append(parts.key(operands))
        else:
            if tab.source >= len(cols.combinations):
                raise Error(who + "a category table names no combination")
            ref comb = cols.combinations[tab.source]
            var m = len(comb.kinds)
            if m != comb.declared or len(comb.tuples) != m * comb.groups or comb.groups != tab.entries:
                raise Error(who + "a combination of categorical features is incomplete")
            for j in range(m):  # small-loop(a combination's members)
                var f = comb.features[j]
                if f < 0 or f >= inputs:
                    raise Error(who + "a combination reads feature " + String(f) + " of " + String(inputs))
                if comb.kinds[j] == _GBDT_MEMBER_FLOAT:
                    parts.above(f, comb.borders[j], comb.nan_above[j])
                    continue
                if comb.kinds[j] == _GBDT_MEMBER_CAT:
                    parts.category(_ordinal_of(f, ordinal, plan))
                    _credit(credit, f)
                else:
                    parts.equals(_ordinal_of(f, ordinal, plan), comb.codes[j])
            for j in range(m if len(credit) == 0 else 0):  # small-loop(no categorical member: every member's column)
                _credit(credit, comb.features[j])
            for e in range(comb.groups):  # driver-loop: over one combination's groups, once per load
                var operands = List[Int](capacity=m)
                for j in range(m):  # small-loop(a combination's members)
                    operands.append(comb.tuples[e * m + j])
                keys.append(parts.key(operands))
        var values = List[Float32](capacity=tab.entries)
        for e in range(tab.entries):  # driver-loop: over one table's entries, once per load
            values.append(tab.value(e))
        at.append(plan.add_code_table(parts, keys, values, tab.value(tab.entries), credit))
    for h in range(len(cols.hot_column)):  # driver-loop: over the model's one-hot splits, once per load
        var c = cols.hot_column[h]
        var b = cols.hot_bin[h]
        var nb = len(borders[c])
        var nan_above = treat[c] == _GBDT_NAN_AS_TRUE
        var parts = CodeProjection()
        # (no value is above +inf, so the operand of a border that does not exist is 0; past the last bin it should be 1)
        var operands: List[Int] = [0, 0]
        if b > 0:
            parts.above(input_of[c], borders[c][b - 1] if b <= nb else inf[DType.float32](), nan_above)
            operands[0] = 1
        else:
            parts.above(input_of[c], inf[DType.float32](), False)
        parts.above(input_of[c], borders[c][b] if b < nb else inf[DType.float32](), nan_above)
        var keys: List[UInt64] = [parts.key(operands)]
        var values: List[Float32] = [Float32(1.0)]
        var credit: List[Int] = [input_of[c]]
        at.append(plan.add_code_table(parts, keys, values, Float32(0.0), credit))


def _credit(mut credit: List[Int], feature: Int):
    """`feature` among the credited columns, ascending, once."""
    var i = 0
    while i < len(credit) and credit[i] < feature:  # small-loop(a combination's few columns)
        i += 1
    if i == len(credit) or credit[i] != feature:
        credit.insert(i, feature)


def _ordinal_of(feature: Int, mut ordinal: Dict[Int, Int], mut plan: CatBoostFeatures) raises -> Int:
    """The place of categorical input column `feature` among the plan's categories."""
    if feature not in ordinal:
        ordinal[feature] = len(plan.categories)
        plan.categories.append(Int32(feature))
    return ordinal[feature]


def _gbdt_tokens(line: String) -> List[String]:
    """The record's fields: split on spaces, empty pieces dropped (the GBDT
    reader's `_fields`)."""
    var out = List[String]()
    for piece in line.split(" "):
        var s = String(piece)
        if s.byte_length() > 0:
            out.append(s)
    return out^


def _gbdt_word(t: List[String], i: Int, word: String, kind: String) raises:
    if i >= len(t) or t[i] != word:
        raise Error("ValueError: GradientBoosting model text: a `" + kind + "` record wants '" + word
                    + "' at position " + String(i))


def _gbdt_bits(tok: String, digits: Int) raises -> UInt64:
    """The IEEE bits of a `<decimal>/<hex>` token (the authoritative half)."""
    var bs = tok.as_bytes()
    var n = len(bs)
    var slash = -1
    for i in range(n):  # driver-loop: over one token's bytes, once per load
        if bs[i] == 47:
            slash = i
            break
    if slash < 0 or n - slash - 1 != digits:
        raise Error("ValueError: GradientBoosting model text: malformed float token '" + tok + "'")
    var v = UInt64(0)
    for i in range(slash + 1, n):  # driver-loop: over one token's hex digits, once per load
        var c = Int(bs[i])
        var h = 0
        if c >= 48 and c <= 57:
            h = c - 48
        elif c >= 97 and c <= 102:
            h = c - 87
        elif c >= 65 and c <= 70:
            h = c - 55
        else:
            raise Error("ValueError: GradientBoosting model text: malformed float token '" + tok + "'")
        v = (v << UInt64(4)) | UInt64(h)
    return v


def _gbdt_f32(tok: String) raises -> Float32:
    return bitcast[DType.float32](UInt32(_gbdt_bits(tok, 8)))


def _gbdt_f64(tok: String) raises -> Float64:
    return bitcast[DType.float64](_gbdt_bits(tok, 16))


struct _GbdtTree(Movable):
    """One tree of the text as its records give it."""
    var oblivious: Bool
    var depth: Int
    var nodes: Int
    var dim: Int
    var weighted: Bool
    var feature: List[Int]
    var bin: List[Int]
    var left: List[Int]
    var right: List[Int]
    var leaves: List[Float32]
    var weights: List[Float64]

    def __init__(out self, oblivious: Bool, depth: Int, nodes: Int, dim: Int, weighted: Bool):
        self.oblivious = oblivious
        self.depth = depth
        self.nodes = nodes
        self.dim = dim
        self.weighted = weighted
        self.feature = List[Int]()
        self.bin = List[Int]()
        self.left = List[Int]()
        self.right = List[Int]()
        self.leaves = List[Float32]()
        self.weights = List[Float64]()


struct _GbdtShape(Movable):
    """One converted tree's nodes, pre-order, tree-relative children; `leaf`
    is the leaf (bin) index of a leaf node, -1 for a split."""
    var feat: List[Int32]
    var thr: List[Float32]
    var left: List[Int32]
    var right: List[Int32]
    var flags: List[Int32]
    var leaf: List[Int32]

    def __init__(out self):
        self.feat = List[Int32]()
        self.thr = List[Float32]()
        self.left = List[Int32]()
        self.right = List[Int32]()
        self.flags = List[Int32]()
        self.leaf = List[Int32]()

    def add_leaf(mut self, leaf: Int) -> Int:
        var me = len(self.feat)
        self.feat.append(-1)
        self.thr.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.flags.append(0)
        self.leaf.append(Int32(leaf))
        return me

    def add_split(mut self, feature: Int, bin: Int, borders: List[List[Float32]], treat: List[Int]) -> Int:
        """A split on `bin > bin` of `feature`: LightGBM's rule `x <= thr`
        LEFT with missing type NaN, its default direction the side the
        model's NaN substitution lands on (the conversion notes above)."""
        var nb = len(borders[feature])
        var fl = IMP_F_LGB | (IMP_MT_NAN << IMP_F_MT_SHIFT)
        var t = inf[DType.float32]()
        if bin < nb:
            t = borders[feature][bin]
            if treat[feature] != _GBDT_NAN_AS_TRUE:
                fl |= IMP_F_DEFAULT_LEFT
        else:
            # never right: every value (and every substitution) is at most +inf
            fl |= IMP_F_DEFAULT_LEFT
        return self.add_threshold(feature, t, fl)

    def add_threshold(mut self, feature: Int, t: Float32, fl: Int) -> Int:
        var me = len(self.feat)
        self.feat.append(Int32(feature))
        self.thr.append(t)
        self.left.append(-1)
        self.right.append(-1)
        self.flags.append(Int32(fl))
        self.leaf.append(-1)
        return me

    def link(mut self, parent: Int, side: Int, child: Int):
        if parent < 0:
            return
        if side == 0:
            self.left[parent] = Int32(child)
        else:
            self.right[parent] = Int32(child)


def _gbdt_oblivious_shape(tr: _GbdtTree, borders: List[List[Float32]], treat: List[Int]) raises -> _GbdtShape:
    var levels = _GbdtShape()
    for i in range(tr.depth):  # driver-loop: one split rule per level, at import
        _ = levels.add_split(tr.feature[i], tr.bin[i], borders, treat)
    return _oblivious_shape(levels)


def _oblivious_shape(levels: _GbdtShape) -> _GbdtShape:
    """The full tree of an oblivious tree, pre-order (an explicit stack: no
    recursion on the binding's import path). Its LAST split is the root and
    split 0 the last level, so the leaves lie left to right in their stored
    order, as shap's reader of a CatBoost model lays them out: a value that
    follows covers down both branches depends on which split comes first
    (lane w1089c; Q21 of w1089/probes2.txt, 'weighted': the values shap
    0.54.1 printed are the last-split-first tree's. It was split 0 first)."""
    var sh = _GbdtShape()
    var lv = List[Int]()
    var px = List[Int]()
    var pa = List[Int]()
    var sd = List[Int]()
    lv.append(len(levels.feat) - 1)
    px.append(0)
    pa.append(-1)
    sd.append(0)
    while len(lv) > 0:  # driver-loop: over one tree's 2^(depth+1)-1 nodes, once per load
        var level = lv.pop()
        var prefix = px.pop()
        var parent = pa.pop()
        var side = sd.pop()
        if level < 0:
            var at = sh.add_leaf(prefix)
            sh.link(parent, side, at)
            continue
        var me = sh.add_threshold(Int(levels.feat[level]), levels.thr[level], Int(levels.flags[level]))
        sh.link(parent, side, me)
        # the right child (bit `level` set) is pushed first so the left
        # subtree is laid out first
        lv.append(level - 1)
        px.append(prefix | (1 << level))
        pa.append(me)
        sd.append(1)
        lv.append(level - 1)
        px.append(prefix)
        pa.append(me)
        sd.append(0)
    return sh^


def _gbdt_non_symmetric_shape(tr: _GbdtTree, borders: List[List[Float32]], treat: List[Int],
                              t: Int) raises -> _GbdtShape:
    """A non-symmetric tree with explicit children, pre-order. The walk is
    predict's (`ns_walk_step`): right adds the left subtree's leaf count to
    the bin; a subtree of one leaf is that leaf."""
    var sh = _GbdtShape()
    var n = tr.nodes
    if n == 0:
        _ = sh.add_leaf(0)
        return sh^
    var nd = List[Int]()
    var bn = List[Int]()
    var pa = List[Int]()
    var sd = List[Int]()
    nd.append(0)
    bn.append(0)
    pa.append(-1)
    sd.append(0)
    var who = "ValueError: GradientBoosting model text: non-symmetric tree " + String(t)
    while len(nd) > 0:  # driver-loop: over one tree's nodes and leaves, once per load
        var node = nd.pop()
        var bin = bn.pop()
        var parent = pa.pop()
        var side = sd.pop()
        if len(sh.feat) > 2 * n + 1:
            raise Error(who + " is not a tree (a node is reached twice)")
        if node < 0:
            # a leaf: its bin
            if bin > n:
                raise Error(who + " sends a row to bin " + String(bin) + " of " + String(n + 1))
            var at = sh.add_leaf(bin)
            sh.link(parent, side, at)
            continue
        if node >= n:
            raise Error(who + " walks to node " + String(node) + " of " + String(n))
        var me = sh.add_split(tr.feature[node], tr.bin[node], borders, treat)
        sh.link(parent, side, me)
        var ls = tr.left[node]
        var rs = tr.right[node]
        # right first, so the left subtree is laid out first
        nd.append(-1 if rs == 1 else node + ls)
        bn.append(bin + ls)
        pa.append(me)
        sd.append(1)
        nd.append(-1 if ls == 1 else node + 1)
        bn.append(bin)
        pa.append(me)
        sd.append(0)
    return sh^


def _leaf_covers(sh: _GbdtShape, weights: List[Float64]) -> List[Float32]:
    """Node covers from the leaf weights: a leaf's weight, a split's the sum
    of its two children (pre-order: children follow their parent, so one
    reverse pass), in float64, each rounded once to float32."""
    var n = len(sh.feat)
    var c64 = List[Float64](length=n, fill=0.0)
    for i in range(n - 1, -1, -1):  # driver-loop: over one tree's nodes, once per load
        if Int(sh.feat[i]) < 0:
            c64[i] = weights[Int(sh.leaf[i])]
        else:
            c64[i] = c64[Int(sh.left[i])] + c64[Int(sh.right[i])]
    var out = List[Float32](capacity=n)
    for i in range(n):  # driver-loop: over one tree's nodes, once per load
        out.append(Float32(c64[i]))
    return out^


def gbdt_text_load(text: String) raises -> ImportedForest:
    """A GradientBoosting model text as an ImportedForest (the conversion
    above). Serial by nature (one scan of the text), once per explainer."""
    var who = String("ValueError: GradientBoosting model text: ")
    var header = 0
    var n_features = -1
    var n_trees = -1
    var bias = Float64(0.0)
    var bias_rest = List[Float64]()
    var borders = List[List[Float32]]()
    var treat = List[Int]()
    var trees = List[_GbdtTree]()
    var splits_seen = List[Int]()
    var leaves_seen = List[Int]()
    var weights_seen = List[Int]()
    var cols = _GbdtColumns()
    var ctr_columns = 0
    for raw in text.split("\n"):  # driver-loop: over the model text's records, once per load
        var line = String(raw)
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var t = _gbdt_tokens(line)
        if len(t) == 0:
            continue
        var kind = t[0]
        if kind == "format":
            if header != 0 or len(t) != 3 or t[1] != _GBDT_TEXT_NAME:
                raise Error(who + "not a " + String(_GBDT_TEXT_NAME) + " text")
            if Int(t[2]) != _GBDT_TEXT_VERSION:
                raise Error(who + "format version " + t[2] + ", this reader reads version "
                            + String(_GBDT_TEXT_VERSION))
            header = 1
        elif header == 0:
            raise Error(who + "the text does not start with its `format` record")
        elif kind == "features":
            if len(t) != 3 or n_features >= 0:
                raise Error(who + "malformed `features` record")
            n_features = Int(t[1])
            if n_features < 1:
                raise Error(who + "the model reads no feature")
        elif kind == "trees":
            if len(t) != 2 or n_trees >= 0:
                raise Error(who + "malformed `trees` record")
            n_trees = Int(t[1])
        elif kind == "losses" or kind == "loss":
            continue
        elif kind == "bias":
            if len(t) < 2:
                raise Error(who + "`bias` takes one float token, or one an output")
            bias = _gbdt_f64(t[1])
            for j in range(2, len(t)):  # small-loop(outputs past the first: a MultiClass model's own starts)
                bias_rest.append(_gbdt_f64(t[j]))
        elif kind == "ctr_columns":
            if len(t) != 2:
                raise Error(who + "malformed `ctr_columns` record")
            ctr_columns = Int(t[1])
        elif kind == "tensor_ctr_registry" or kind == "feature_freq_tensor":
            raise _gbdt_refuse_tensor()
        elif kind == "ctr_table" or kind == "ctr_entry" or kind.startswith("combination"):
            if len(borders) != n_features or len(trees) > 0:
                raise Error(who + "a `" + kind + "` record belongs between the features and the trees")
            cols.record(t, who)
        elif kind == "feature":
            if n_features < 0 or len(t) < 12 or Int(t[1]) != len(borders):
                raise Error(who + "features must follow the header, in order, with 12 fields or more")
            _gbdt_word(t, 2, "folds", "feature")
            _gbdt_word(t, 4, "one_hot", "feature")
            _gbdt_word(t, 6, "type", "feature")
            if (t[7] == "cat") != (Int(t[5]) != 0):
                raise Error(who + "a categorical (`cat`) column is exactly a one-hot one; feature " + t[1]
                            + " says otherwise")
            if t[7] == "float":
                cols.kinds.append(_GBDT_COL_FLOAT)
            elif t[7] == "cat":
                cols.kinds.append(_GBDT_COL_CAT)
            elif t[7] == "ctr":
                cols.kinds.append(_GBDT_COL_CTR)
            elif t[7] == "tree_ctr":
                cols.kinds.append(_GBDT_COL_TREE_CTR)
            elif t[7] == "tensor_ctr":
                raise _gbdt_refuse_tensor()
            else:
                raise Error(who + "unknown feature type '" + t[7] + "'")
            _gbdt_word(t, 8, "nan", "feature")
            _gbdt_word(t, 10, "borders", "feature")
            var tr = -1
            if t[9] == "as_is":
                tr = _GBDT_NAN_AS_IS
            elif t[9] == "as_false":
                tr = _GBDT_NAN_AS_FALSE
            elif t[9] == "as_true":
                tr = _GBDT_NAN_AS_TRUE
            else:
                raise Error(who + "unknown nan treatment '" + t[9] + "'")
            var nb = Int(t[11])
            if nb < 0 or len(t) != 12 + nb:
                raise Error(who + "feature " + t[1] + " declares " + t[11] + " borders and carries "
                            + String(len(t) - 12))
            var bs = List[Float32](capacity=nb)
            for b in range(nb):  # driver-loop: over one feature's borders, once per load
                var v = _gbdt_f32(t[12 + b])
                if b > 0 and not (bs[b - 1] <= v):
                    raise Error(who + "feature " + t[1] + " has borders that are not non-decreasing; its"
                                + " splits are not thresholds")
                if isnan(v):
                    raise Error(who + "feature " + t[1] + " has a NaN border")
                bs.append(v)
            borders.append(bs^)
            treat.append(tr)
        elif kind == "tree" or kind == "ntree":
            if len(t) != 8 or Int(t[1]) != len(trees) or len(borders) != n_features:
                raise Error(who + "trees must follow every feature, in order")
            var oblivious = kind == "tree"
            _gbdt_word(t, 2, String("depth") if oblivious else String("nodes"), kind)
            _gbdt_word(t, 4, "dim", kind)
            _gbdt_word(t, 6, "weights", kind)
            var size = Int(t[3])
            var dim = Int(t[5])
            if oblivious and (size < 0 or size > _GBDT_MAX_DEPTH):
                raise Error(who + "tree depth " + t[3] + " is not sane")
            if not oblivious and (size < 0 or size > _GBDT_MAX_NODES):
                raise Error(who + "non-symmetric tree node count " + t[3] + " is not sane")
            if dim < 1 or (len(trees) > 0 and dim != trees[0].dim):
                raise Error(who + "tree " + t[1] + " has " + t[5] + " outputs; every tree must have the same")
            if len(trees) > 0 and oblivious != trees[0].oblivious:
                raise Error(who + "a model mixes oblivious and non-symmetric trees")
            trees.append(_GbdtTree(oblivious, size if oblivious else 0, 0 if oblivious else size, dim,
                                   Int(t[7]) != 0))
            splits_seen.append(0)
            leaves_seen.append(0)
            weights_seen.append(0)
        elif kind == "split" or kind == "node":
            var plain = 5 if kind == "split" else 7
            # (`split_type take_bin`: a one-hot equality split)
            var equality = len(t) == plain + 2 and t[plain] == "split_type" and t[plain + 1] == "take_bin"
            if len(t) != plain and not equality:
                raise Error(who + "malformed `" + kind + "` record")
            var ti = Int(t[1])
            if ti < 0 or ti >= len(trees) or trees[ti].oblivious != (kind == "split"):
                raise Error(who + "a `" + kind + "` record of no tree of its shape")
            if Int(t[2]) != splits_seen[ti]:
                raise Error(who + "tree " + t[1] + " records must arrive in order")
            var fid = Int(t[3])
            var bin = Int(t[4])
            if fid < 0 or fid >= n_features or bin < 0:
                raise Error(who + "tree " + t[1] + " splits on feature " + t[3] + " bin " + t[4] + " of "
                            + String(n_features) + " features")
            if equality != (cols.kinds[fid] == _GBDT_COL_CAT):
                raise Error(who + "tree " + t[1] + (" has a one-hot (take_bin) split on feature " if equality else
                            " has a threshold split on the one-hot feature ") + t[3] + ", which is "
                            + ("not categorical" if equality else "categorical"))
            if equality:
                # read as the first border of a column of its own, after the model's (`_gbdt_projection`)
                fid = n_features + cols.one_hot(fid, bin)
                bin = 0
            trees[ti].feature.append(fid)
            trees[ti].bin.append(bin)
            if kind == "node":
                var ls = Int(t[5])
                var rs = Int(t[6])
                if ls < 1 or rs < 1 or ls > _GBDT_MAX_NODES or rs > _GBDT_MAX_NODES:
                    raise Error(who + "tree " + t[1] + " node " + t[2] + " has subtree sizes " + t[5] + "/"
                                + t[6])
                trees[ti].left.append(ls)
                trees[ti].right.append(rs)
            splits_seen[ti] += 1
        elif kind == "leaf":
            if len(t) != 4:
                raise Error(who + "malformed `leaf` record")
            var ti = Int(t[1])
            if ti < 0 or ti >= len(trees) or Int(t[2]) != leaves_seen[ti]:
                raise Error(who + "leaf records must follow their tree, in order")
            trees[ti].leaves.append(_gbdt_f32(t[3]))
            leaves_seen[ti] += 1
        elif kind == "weight":
            if len(t) != 4:
                raise Error(who + "malformed `weight` record")
            var ti = Int(t[1])
            if ti < 0 or ti >= len(trees) or not trees[ti].weighted or Int(t[2]) != weights_seen[ti]:
                raise Error(who + "weight records must follow a weighted tree, in order")
            # 64-bit on the non-symmetric shape, 32-bit on the oblivious one
            if trees[ti].oblivious:
                trees[ti].weights.append(Float64(_gbdt_f32(t[3])))
            else:
                trees[ti].weights.append(_gbdt_f64(t[3]))
            weights_seen[ti] += 1
        else:
            raise Error(who + "unknown record `" + kind + "`; this reader refuses a record it does not"
                        + " understand rather than skipping it")
    if header == 0 or n_features < 1 or len(borders) != n_features:
        raise Error(who + "the header or the feature block is incomplete")
    if n_trees != len(trees) or len(trees) == 0:
        raise Error(who + "the model holds " + String(len(trees)) + " trees and declares " + String(n_trees)
                    + " (TreeExplainer needs at least one, as declared)")
    var dim = trees[0].dim
    # lane w464 (2026-12-17): every tree has this dim and at most max(2**_GBDT_MAX_DEPTH, _GBDT_MAX_NODES + 1)
    # bins, so one check here keeps every `bins * dim` below from wrapping (a wrapped leaf count could match the
    # leaves present while the expansion reads `leaves[lf * dim + j]` past them)
    _ = checked_mul(max(1 << _GBDT_MAX_DEPTH, _GBDT_MAX_NODES + 1), dim, "a GradientBoosting model's leaf outputs")
    var covered = True
    for ti in range(len(trees)):  # driver-loop: over the model's trees, once per load
        ref tr = trees[ti]
        var bins = (1 << tr.depth) if tr.oblivious else tr.nodes + 1
        if splits_seen[ti] != (tr.depth if tr.oblivious else tr.nodes) or leaves_seen[ti] != bins * dim:
            raise Error(who + "tree " + String(ti) + " is incomplete")
        if tr.weighted and weights_seen[ti] != bins:
            raise Error(who + "tree " + String(ti) + " declares weights and carries " + String(weights_seen[ti]))
        covered = covered and tr.weighted
    var f = ImportedForest()
    f.format = IMP_FORMAT_GBDT
    f.objective = IMP_OBJ_IDENTITY
    f.objective_name = String("gbdt")
    var statistics = 0
    var categorical = False
    for c in range(n_features):  # driver-loop: over the model's columns, once per load
        statistics += 1 if cols.kinds[c] == _GBDT_COL_CTR else 0
        categorical = categorical or cols.kinds[c] != _GBDT_COL_FLOAT
    if statistics != ctr_columns:
        raise Error(who + "the header declares " + String(ctr_columns) + " categorical statistics columns and the"
                    + " features hold " + String(statistics))
    var input_of = List[Int]()  # (a model of numbers only: each column is its own)
    var column_at = List[Int]()
    if categorical:
        var used = List[Bool](length=n_features + len(cols.hot_column), fill=False)
        for ti in range(len(trees)):  # driver-loop: over the model's trees, once per load
            for s in range(len(trees[ti].feature)):  # driver-loop: over one tree's splits, once per load
                used[trees[ti].feature[s]] = True
        _gbdt_projection(cols, used, borders, treat, who, f.catboost_features, input_of, column_at)
        for _ in range(len(cols.hot_column)):  # small-loop(the one-hot splits: columns of 0 and 1)
            borders.append(List[Float32](length=1, fill=Float32(0.5)))
            treat.append(_GBDT_NAN_AS_FALSE)
        f.has_cat = f.catboost_form()
    f.n_features = f.catboost_features.raw_width if categorical else n_features
    f.n_groups = dim
    f.per_iter = dim
    if len(bias_rest) != 0 and len(bias_rest) != dim - 1:
        raise Error(who + "`bias` holds " + String(len(bias_rest) + 1) + " starting points for " + String(dim)
                    + " outputs")
    for _ in range(dim):  # small-loop(outputs): every output starts at Float32(bias), predict's cursor seed
        f.base.append(Float32(bias))
    for j in range(len(bias_rest)):  # small-loop(outputs past the first whose starts are their own; none otherwise)
        f.base[j + 1] = Float32(bias_rest[j])
    for fe in range(n_features):  # driver-loop: over the model's features, once per load
        if treat[fe] == _GBDT_NAN_AS_IS and len(borders[fe]) > 0:
            if not categorical:
                f.nan_refuse.append(Int32(fe))
            elif cols.kinds[fe] == _GBDT_COL_FLOAT or cols.kinds[fe] == _GBDT_COL_CAT:
                f.nan_refuse.append(Int32(input_of[fe]))
    for ti in range(len(trees)):  # driver-loop: over the model's trees, once per load
        ref tr = trees[ti]
        var sh: _GbdtShape
        if tr.oblivious:
            sh = _gbdt_oblivious_shape(tr, borders, treat)
        else:
            sh = _gbdt_non_symmetric_shape(tr, borders, treat, ti)
        var cov = List[Float32]()
        if covered:
            cov = _leaf_covers(sh, tr.weights)
        var count = len(sh.feat)
        if f.n_nodes() + count * dim > 2147483647:
            raise Error(who + "the model's expanded trees exceed 2^31 nodes")
        for j in range(dim):  # small-loop(outputs): output j's copy of the tree
            for u in range(count):  # driver-loop: over one tree's nodes, once per load
                var lf = Int(sh.leaf[u])
                var v = Float32(0.0) if lf < 0 else tr.leaves[lf * dim + j]
                var fe = Int(sh.feat[u])
                if categorical:
                    fe = column_at[fe] if fe >= 0 else fe
                    f.catboost_leaf_bits.append(bitcast[DType.uint64](Float64(v)))
                f.push_node(fe, sh.thr[u], Int(sh.left[u]), Int(sh.right[u]), Int(sh.flags[u]), v,
                            lf if lf >= 0 else u, 0, 0)
                if covered:
                    f.cover.append(cov[u])
            f.close_tree(j, Float32(1.0))
            _check_tree(f, Int(f.tree_off[len(f.tree_off) - 2]), count, f.prediction_width(), "GradientBoosting model")
    if f.has_cat:
        for j in range(dim):  # small-loop(outputs)
            f.catboost_bias.append(Float64(f.base[j]))
        _cb_shap_classes(f)
    return f^


# ------------------------------------------------- this library's flat forests
# Lane w1060: TreeExplainer's interventional values, its approximation and its tree limit over a random forest, an
# extra-trees forest, a decision tree or a DART model run the imported model's units (xtrees/shap_imported.mojo): the
# flat arrays (xtrees/shap.mojo: a leaf has left -1, the children left and left + 1, x <= quesval goes left and every
# other number right) are filed once an explainer as an ImportedForest, a tree of k outputs as k trees of one output
# each, side by side. A NaN takes the side the model stores for the node (lane w1101: the missing sides, one byte a node,
# ensemble/forest_missing.mojo), as shap reads scikit-learn's missing_go_to_left; without them (a DART model) the right.


def flat_forest_load(forest: List[Int], scales: Int, cover: Int, base: Int, n_trees: Int, n_nodes: Int, k: Int,
                     d: Int) raises -> ImportedForest:
    """`forest`: the addresses of offsets (Int32 n_trees + 1), column ids, thresholds, left children, leaves
    (Float32 n_nodes x k) and the missing sides (UInt8 n_nodes, 1 left; address 0: none, a NaN goes right); scales Float32 n_trees, cover Int32 n_nodes, base Float32 k. Once per explainer."""
    var offsets = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=forest[0])
    var colid = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=forest[1])
    var quesval = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=forest[2])
    var left = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=forest[3])
    var leaves = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=forest[4])
    var sided = forest[5]  # the sides' address; a pointer is made of it only where the model holds them
    var scale = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=scales)
    var counts = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cover)
    var start = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=base)
    if checked_mul(n_nodes, k, "a tree model's leaf values") > 2147483647:
        raise Error("ValueError: TreeExplainer: the model's trees exceed 2^31 nodes")
    var f = ImportedForest()
    f.format = IMP_FORMAT_GBDT
    f.objective_name = String("forest")
    f.n_features = d
    f.n_groups = k
    f.per_iter = k
    f.leaf_step = k
    for j in range(k):  # small-loop(outputs)
        f.base.append(start[unsafe_offset=j])
    var rule = IMP_F_LGB | (IMP_MT_NAN << IMP_F_MT_SHIFT)  # a NaN takes the split's other side than IMP_F_DEFAULT_LEFT: right
    for t in range(n_trees):  # driver-loop: over the model's trees, once per explainer
        var lo = Int(offsets[unsafe_offset=t])
        var count = Int(offsets[unsafe_offset=t + 1]) - lo
        for j in range(k):  # small-loop(outputs: output j's copy of the tree)
            var first = len(f.feat)
            for u in range(count):  # driver-loop: over one tree's nodes, once per explainer
                var g = lo + u
                var l = Int(left[unsafe_offset=g])
                if l == -1:
                    f.push_node(-1, 0.0, -1, -1, 0, leaves[unsafe_offset=g * k + j], u, 0, 0)
                else:
                    f.push_node(Int(colid[unsafe_offset=g]), quesval[unsafe_offset=g], l, l + 1, rule, 0.0, -1, 0, 0)
                f.cover.append(Float32(Int(counts[unsafe_offset=g])))
            f.close_tree(j, scale[unsafe_offset=t])
            _check_tree(f, first, count, d, "TreeExplainer")
            if sided != 0:
                _side_flags(f, first, MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=sided).unsafe_offset(lo))
    return f^


def _side_flags(mut f: ImportedForest, first: Int, sides: MutPointer[UInt8, MutUntrackedOrigin]):
    """The tree filed last, from its node `first`: each split whose model sends a NaN left (`sides`, a byte a node of the
    tree, the caller's array, alive through the filing) says so. Asked for a model whose fit held a NaN alone."""
    for u in range(len(f.flags) - first):  # driver-loop: over one tree's nodes, once per explainer
        if sides[unsafe_offset=u] != UInt8(0):
            f.flags[first + u] = f.flags[first + u] | Int32(IMP_F_DEFAULT_LEFT)
