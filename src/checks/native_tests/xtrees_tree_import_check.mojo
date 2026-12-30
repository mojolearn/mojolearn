# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Imported CatBoost models against exported reference scores, and XGBoost / LightGBM models against hand-computed values (lane gbdt-import-1,
2026-11-29; xtrees/tree_import.mojo, xtrees/tree_import_units.mojo, xtrees/tree_import_host.mojo, the same units the
device kernels run one thread per unit).

Every model is a few nodes written out below, with leaf values exactly representable in float32, so each expected
margin is a sum of exact terms (the reference's own tree walk, done by hand from the format rules):
    XGBoost numerical splits: `x < t` left, NaN and the `missing` value to the default child; leaf ids are node ids
    XGBoost categorical splits: a category in the set goes right, any other (an invalid one too) left
    base_score through ProbToMargin; DART's weight_drop; tree_info's output groups; iteration_range
    LightGBM: `x <= t` in double (0.3f is above the threshold 0.30000000000000004, which rounds to 0.3f at nearest),
    missing type zero with default left, missing type none (NaN read as 0), categorical bitsets (NaN, negatives
    right; C truncation of 1.7 and -0.5), leaf indices, average_output
    the refusals: gblinear, a linear tree without its leaf models, a cycle, an unknown text
    lane gbdt-gaps-1: the multi-class and DART orders on sums whose float32 result depends on the order;
    num_parallel_tree iterations; the log-link and ranking objectives' base margins and transforms; LightGBM
    linear trees (a linear leaf, a leaf with no terms, a NaN term, a tree that is not linear); the class count
    and feature names a model stores
"""
from std.math import nan
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.oracle_fixture import ORACLE_ROOT, oracle_check_out, oracle_read, widen
from core.admission_table import TABLE_INFO_WORDS
from core.category_map import category_key_text
from checks.numerics import identical_sigmoid, identical_exp, identical_div, identical_mul, identical_log, ftz
from xtrees.tree_import import imp_f32_down, IMP_FORMAT_AUTO, IMP_META_WORDS, IMP_META_GROUPS, IMP_META_TREES
from xtrees.tree_import import IMP_META_CLASSES, IMP_META_LINEAR
from xtrees.tree_import import IMP_FORMAT_CATBOOST, IMP_META_FORMAT
from xtrees.tree_import_kinds import IMP_KIND_MARGIN, IMP_KIND_OUTPUT, IMP_KIND_LEAF
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
import xtrees.tree_import_host as host
import xtrees.tree_import_device as device
import xtrees.tree_import_shap_host as shap_host
import xtrees.tree_import_shap_device as shap_device


def import_load(source: String, is_path: Bool, format: Int, meta: Int) raises -> Int:
    comptime if CPU_COLUMN_BUILD:
        return host.import_load(source, is_path, format, meta)
    else:
        return device.import_load(source, is_path, format, meta)


def import_predict(handle: Int, x: Int, dst: Int, n: Int, d: Int, kind: Int, begin: Int, end: Int,
                   missing: Float32, missing_set: Bool, keys: Int = 0, info: Int = 0, keyed: Int = 0) raises:
    comptime if CPU_COLUMN_BUILD:
        host.import_predict(handle, x, dst, n, d, kind, begin, end, missing, missing_set, keys, info, keyed)
    else:
        device.import_predict(handle, x, dst, n, d, kind, begin, end, missing, missing_set, keys, info, keyed)


def import_feature_names(handle: Int) raises -> List[String]:
    comptime if CPU_COLUMN_BUILD:
        return host.import_feature_names(handle)
    else:
        return device.import_feature_names(handle)


def import_release(handle: Int) raises:
    comptime if CPU_COLUMN_BUILD:
        host.import_release(handle)
    else:
        device.import_release(handle)


def import_class_labels(handle: Int, mut text: Bool) raises -> List[Int64]:
    comptime if CPU_COLUMN_BUILD:
        return host.import_class_labels(handle, text)
    else:
        return device.import_class_labels(handle, text)


def import_class_label_texts(handle: Int) raises -> List[String]:
    comptime if CPU_COLUMN_BUILD:
        return host.import_class_label_texts(handle)
    else:
        return device.import_class_label_texts(handle)


def import_shap_contribs_of(handle: Int, x: List[Float32], n: Int, d: Int, k: Int, keys: Int = 0, info: Int = 0,
                            keyed: Int = 0, inter: Bool = False, into: Int = 0) raises -> List[Float32]:
    """The model's own contributions layout (n x k x (d + 1), the expected value last; with `inter` the n x k x
    (d + 1) x (d + 1) interactions) from the stored covers, as the member's predict(pred_contribs=True) computes
    them (xtrees/import_member.mojo `_predict`), the category keys as predict takes them. into != 0: written to
    that caller's buffer instead (the returned list is then untouched)."""
    var ev = List[Float32](length=max(k, 1), fill=0.0)
    var meta = List[Int32](length=3, fill=0)
    var out = List[Float32](length=n * k * (d + 1) * ((d + 1) if inter else 1), fill=-12345.0)
    var dst = into if into != 0 else Int(out.unsafe_ptr())
    comptime if CPU_COLUMN_BUILD:
        var e = shap_host.import_shap_prepare(handle, 0, 0, d, Int(ev.unsafe_ptr()), Int(meta.unsafe_ptr()))
        try:
            shap_host.import_shap_contribs(e, Int(x.unsafe_ptr()), dst, n, Int(meta[0]),
                                           _path_width(meta), inter, keys, info, keyed)
        except err:
            shap_host.import_shap_release(e)
            raise err^
        shap_host.import_shap_release(e)
    else:
        var e = shap_device.import_shap_prepare(handle, 0, 0, d, Int(ev.unsafe_ptr()), Int(meta.unsafe_ptr()))
        try:
            shap_device.import_shap_contribs(e, Int(x.unsafe_ptr()), dst, n, Int(meta[0]),
                                             _path_width(meta), inter, keys, info, keyed)
        except err:
            shap_device.import_shap_release(e)
            raise err^
        shap_device.import_shap_release(e)
    _ = ev^  # written by the prepare through its address
    return out^


def _path_width(meta: List[Int32]) -> Int:
    """The member's path width: the power of two from 8 above min(slots, depth) (xtrees/import_member.mojo)."""
    var width = 8
    while width < min(Int(meta[0]), Int(meta[1])) + 1:
        width *= 2
    return width


def _nan() -> Float32:
    return nan[DType.float32]()


def _load(text: String) raises -> Int:
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(text, False, IMP_FORMAT_AUTO, Int(meta.unsafe_ptr()))
    _ = meta^
    return h


def _run(h: Int, x: List[Float32], n: Int, d: Int, kind: Int, t0: Int, t1: Int, width: Int,
         missing: Float32 = 0.0, missing_set: Bool = False) raises -> List[Float32]:
    var out = List[Float32](length=n * width, fill=-12345.0)
    import_predict(h, Int(x.unsafe_ptr()), Int(out.unsafe_ptr()), n, d, kind, t0, t1, missing, missing_set)
    return out^


def _leaves(h: Int, x: List[Float32], n: Int, d: Int, t0: Int, t1: Int) raises -> List[Int32]:
    var out = List[Int32](length=n * (t1 - t0), fill=-7)
    import_predict(h, Int(x.unsafe_ptr()), Int(out.unsafe_ptr()), n, d, IMP_KIND_LEAF, t0, t1, 0.0, False)
    return out^


def _same(got: List[Float32], want: List[Float32], what: String) raises:
    require(len(got) == len(want), what + ": length")
    for i in range(len(want)):
        require(got[i] == want[i], what + "[" + String(i) + "] = " + String(got[i]) + ", want " + String(want[i]))


def _same_i(got: List[Int32], want: List[Int32], what: String) raises:
    require(len(got) == len(want), what + ": length")
    for i in range(len(want)):
        require(got[i] == want[i], what + "[" + String(i) + "] = " + String(got[i]) + ", want " + String(want[i]))


def _refused(text: String, needle: String) raises:
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    try:
        _ = import_load(text, False, IMP_FORMAT_AUTO, Int(meta.unsafe_ptr()))
        _ = len(meta)  # import_load wrote the words through its address
    except e:
        require(needle in String(e), "refusal text: " + String(e))
        return
    raise Error("expected a refusal containing '" + needle + "'")


comptime XGB_REG = """{"learner":{"attributes":{},"feature_names":[],"feature_types":[],
"gradient_booster":{"model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"2"},
"iteration_indptr":[0,1,2],"tree_info":[0,0],"trees":[
{"base_weights":[0,1,2],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],
"default_left":[1,0,0],"id":0,"left_children":[1,-1,-1],"loss_changes":[1,0,0],"parents":[2147483647,0,0],
"right_children":[2,-1,-1],"split_conditions":[5E-1,1E0,2E0],"split_indices":[0,0,0],"split_type":[0,0,0],
"sum_hessian":[2,1,1],"tree_param":{"num_deleted":"0","num_feature":"2","num_nodes":"3","size_leaf_vector":"1"}},
{"base_weights":[0,0.25,-0.5],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],
"default_left":[0,0,0],"id":1,"left_children":[1,-1,-1],"loss_changes":[1,0,0],"parents":[2147483647,0,0],
"right_children":[2,-1,-1],"split_conditions":[0E0,2.5E-1,-5E-1],"split_indices":[1,0,0],"split_type":[0,0,0],
"sum_hessian":[2,1,1],"tree_param":{"num_deleted":"0","num_feature":"2","num_nodes":"3","size_leaf_vector":"1"}}
]},"name":"gbtree"},
"learner_model_param":{"base_score":"5E-1","boost_from_average":"1","num_class":"0","num_feature":"2","num_target":"1"},
"objective":{"name":"reg:squarederror","reg_loss_param":{"scale_pos_weight":"1"}}},"version":[2,0,3]}"""


def test_xgboost_regression() raises:
    var h = _load(XGB_REG)
    var x: List[Float32] = [0.25, -1.0, 0.5, 0.0, _nan(), _nan()]
    # 0.5 + 1 + 0.25; 0.5 + 2 - 0.5; NaN: tree 0 default left (1), tree 1 default right (-0.5)
    var want: List[Float32] = [1.75, 2.0, 1.0]
    _same(_run(h, x, 3, 2, IMP_KIND_MARGIN, 0, 2, 1), want, "xgb margin")
    _same(_run(h, x, 3, 2, IMP_KIND_OUTPUT, 0, 2, 1), want, "xgb output (identity)")
    var first: List[Float32] = [1.5, 2.5, 1.5]
    _same(_run(h, x, 3, 2, IMP_KIND_MARGIN, 0, 1, 1), first, "xgb iteration_range (0, 1)")
    var leaf: List[Int32] = [1, 1, 2, 2, 1, 2]
    _same_i(_leaves(h, x, 3, 2, 0, 2), leaf, "xgb leaf ids")
    # missing=-1: x1 = -1 is missing, so tree 1 takes its default (right, -0.5) instead of -1 < 0 (left, 0.25)
    var x2: List[Float32] = [0.0, -1.0]
    var want2: List[Float32] = [1.0]
    _same(_run(h, x2, 1, 2, IMP_KIND_MARGIN, 0, 2, 1, -1.0, True), want2, "xgb missing=-1")
    var want3: List[Float32] = [1.75]
    _same(_run(h, x2, 1, 2, IMP_KIND_MARGIN, 0, 2, 1), want3, "xgb missing unset")
    import_release(h)


def _xgb_one_leaf_trees(objective: String, num_class: Int, base: String, leaves: List[String], info: String,
                        booster: String = "gbtree", drop: String = "", npt: Int = 1) -> String:
    var trees = String("")
    for i in range(len(leaves)):
        if i > 0:
            trees += ","
        trees += ("{\"default_left\":[0],\"left_children\":[-1],\"right_children\":[-1],\"split_indices\":[0],"
                  + "\"split_conditions\":[" + leaves[i] + "],\"split_type\":[0],\"tree_param\":{\"num_nodes\":\"1\"}}")
    var model = ("{\"gbtree_model_param\":{\"num_parallel_tree\":\"" + String(npt) + "\",\"num_trees\":\"" + String(len(leaves))
                 + "\"},\"tree_info\":[" + info + "],\"trees\":[" + trees + "]}")
    var gb = String("{\"name\":\"gbtree\",\"model\":") + model + "}"
    if booster == "dart":
        gb = String("{\"name\":\"dart\",\"gbtree\":{\"name\":\"gbtree\",\"model\":") + model + "},\"weight_drop\":[" + drop + "]}"
    if booster == "gblinear":
        gb = String("{\"name\":\"gblinear\",\"model\":{}}")
    return ("{\"learner\":{\"learner_model_param\":{\"base_score\":\"" + base + "\",\"num_class\":\"" + String(num_class)
            + "\",\"num_feature\":\"2\"},\"objective\":{\"name\":\"" + objective + "\"},\"gradient_booster\":" + gb
            + "},\"version\":[2,0,3]}")


def test_xgboost_logistic_softprob_dart() raises:
    var x: List[Float32] = [0.0, 0.0]
    var lv: List[String] = ["1E0"]
    var h = _load(_xgb_one_leaf_trees("binary:logistic", 0, "5E-1", lv, "0"))
    var m: List[Float32] = [1.0]
    _same(_run(h, x, 1, 2, IMP_KIND_MARGIN, 0, 1, 1), m, "logistic margin (base 0.5 is margin 0)")
    var p: List[Float32] = [ftz(identical_sigmoid(Float32(1.0)))]
    _same(_run(h, x, 1, 2, IMP_KIND_OUTPUT, 0, 1, 1), p, "logistic probability")
    import_release(h)
    var lv3: List[String] = ["0E0", "1E0", "2E0"]
    var hs = _load(_xgb_one_leaf_trees("multi:softprob", 3, "5E-1", lv3, "0,1,2"))
    var ms: List[Float32] = [0.5, 1.5, 2.5]
    _same(_run(hs, x, 1, 2, IMP_KIND_MARGIN, 0, 3, 3), ms, "softprob margins (tree_info groups)")
    var e0 = ftz(identical_exp(Float32(-2.0)))
    var e1 = ftz(identical_exp(Float32(-1.0)))
    var e2 = ftz(identical_exp(Float32(0.0)))
    var s = ftz(ftz(ftz(Float32(0.0) + e0) + e1) + e2)
    var ps: List[Float32] = [ftz(identical_div(e0, s)), ftz(identical_div(e1, s)), ftz(identical_div(e2, s))]
    _same(_run(hs, x, 1, 2, IMP_KIND_OUTPUT, 0, 3, 3), ps, "softprob probabilities")
    import_release(hs)
    var ha = _load(_xgb_one_leaf_trees("multi:softmax", 3, "5E-1", lv3, "0,1,2"))
    var am: List[Float32] = [2.0]
    _same(_run(ha, x, 1, 2, IMP_KIND_OUTPUT, 0, 3, 1), am, "softmax class index")
    import_release(ha)
    var lvd: List[String] = ["1E0", "2.5E-1"]
    var hd = _load(_xgb_one_leaf_trees("reg:squarederror", 0, "0E0", lvd, "0,0", "dart", "5E-1,2E0"))
    var md: List[Float32] = [1.0]  # 0 + 1 * 0.5 + 0.25 * 2
    _same(_run(hd, x, 1, 2, IMP_KIND_MARGIN, 0, 2, 1), md, "dart weight_drop")
    import_release(hd)


comptime XGB_CAT = """{"learner":{"learner_model_param":{"base_score":"0E0","num_class":"0","num_feature":"1"},
"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{
"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"tree_info":[0],"trees":[
{"default_left":[0,0,0],"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[0,0,0],
"split_conditions":[0E0,1E1,2E1],"split_type":[1,0,0],"categories":[1,3],"categories_nodes":[0],
"categories_segments":[0],"categories_sizes":[2],"tree_param":{"num_nodes":"3"}}]}}},"version":[2,0,3]}"""


def test_xgboost_categorical() raises:
    var h = _load(XGB_CAT)
    var x: List[Float32] = [1.0, 2.0, 3.0, -1.0, _nan(), 16777216.0, 40.0]
    # in {1, 3} right (20); 2 and 40 not in the set, -1 and 2^24 invalid: left (10); NaN default right (20)
    var want: List[Float32] = [20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 10.0]
    _same(_run(h, x, 7, 1, IMP_KIND_MARGIN, 0, 1, 1), want, "xgb categorical")
    import_release(h)


comptime LGB_REG = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=regression
feature_names=a b
feature_infos=[0:1] [-1:5]
tree_sizes=400

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
split_gain=1 1
threshold=0.30000000000000004 0
decision_type=2 6
left_child=1 -2
right_child=-1 -3
leaf_value=0.5 -0.25 1
leaf_weight=1 1 1
leaf_count=1 1 1
internal_value=0 0
internal_weight=0 0
internal_count=2 2
is_linear=0
shrinkage=1


end of trees

feature_importances:
a=1
b=1

parameters:
[boosting: gbdt]
end of parameters
"""


def test_lightgbm_numerical() raises:
    var t = Float64(0.30000000000000004)
    var down = imp_f32_down(t)
    require(Float64(down) <= t and Float64(Float32(0.3)) > t, "threshold rounded down below 0.3f")
    var h = _load(LGB_REG)
    var x: List[Float32] = [0.3, 5.0, 0.25, 5.0, 0.25, 0.0, _nan(), -1.0]
    # 0.3f > 0.30000000000000004: right, leaf 0; 0.25 left then 5 > 0 right, leaf 2; x1 = 0 is a zero (missing
    # type zero, default left): leaf 1; NaN with missing type none reads 0 (left), then -1 <= 0 left: leaf 1
    var want: List[Float32] = [0.5, 1.0, -0.25, -0.25]
    _same(_run(h, x, 4, 2, IMP_KIND_MARGIN, 0, 1, 1), want, "lgb margin")
    var leaf: List[Int32] = [0, 2, 1, 1]
    _same_i(_leaves(h, x, 4, 2, 0, 1), leaf, "lgb leaf indices")
    import_release(h)


comptime LGB_CAT = """tree
version=v4
num_class=1
num_tree_per_iteration=1
max_feature_idx=0
objective=regression

Tree=0
num_leaves=2
num_cat=1
split_feature=0
threshold=0
decision_type=1
left_child=-1
right_child=-2
leaf_value=7 9
cat_boundaries=0 1
cat_threshold=10
is_linear=0
shrinkage=1

end of trees
"""


def test_lightgbm_categorical() raises:
    var h = _load(LGB_CAT)
    var x: List[Float32] = [1.0, 2.0, 3.0, -1.0, _nan(), 1.7, -0.5, 40.0]
    # bitset 10 = {1, 3} left (7); 2, 40 right; -1 and NaN right; 1.7 truncates to 1 (left); -0.5 to 0 (not in, right)
    var want: List[Float32] = [7.0, 9.0, 7.0, 9.0, 9.0, 7.0, 9.0, 9.0]
    _same(_run(h, x, 8, 1, IMP_KIND_MARGIN, 0, 1, 1), want, "lgb categorical")
    import_release(h)


def _lgb_leaves(header: String, per_iter: Int, values: List[String]) -> String:
    var text = String("tree\nversion=v4\nnum_class=") + String(per_iter) + "\nnum_tree_per_iteration=" + String(per_iter)
    text += "\nmax_feature_idx=1\n" + header + "\n\n"
    for i in range(len(values)):
        text += "Tree=" + String(i) + "\nnum_leaves=1\nnum_cat=0\nleaf_value=" + values[i] + "\nis_linear=0\nshrinkage=1\n\n"
    return text + "end of trees\n"


def test_lightgbm_multiclass_average() raises:
    var x: List[Float32] = [0.0, 0.0]
    var v3: List[String] = ["0.5", "1", "1.5", "0.25", "0.25", "0.25"]
    var h = _load(_lgb_leaves("objective=multiclass num_class:3", 3, v3))
    var m: List[Float32] = [0.75, 1.25, 1.75]
    _same(_run(h, x, 1, 2, IMP_KIND_MARGIN, 0, 6, 3), m, "lgb multiclass: tree i is class i % 3")
    var m1: List[Float32] = [0.5, 1.0, 1.5]
    _same(_run(h, x, 1, 2, IMP_KIND_MARGIN, 0, 3, 3), m1, "lgb multiclass first iteration")
    import_release(h)
    var v2: List[String] = ["1", "2"]
    var ha = _load(_lgb_leaves("objective=regression\naverage_output", 1, v2))
    var avg: List[Float32] = [1.5]
    _same(_run(ha, x, 1, 2, IMP_KIND_MARGIN, 0, 2, 1), avg, "lgb average_output")
    import_release(ha)


def _meta(text: String) raises -> List[Int32]:
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(text, False, IMP_FORMAT_AUTO, Int(meta.unsafe_ptr()))
    import_release(h)
    return meta^


def test_xgboost_class_order_dart_and_parallel_trees() raises:
    """Lane gbdt-gaps-1: the multi-class rule and the DART rule (xtrees/tree_import_units.mojo) on sums whose
    float32 result depends on the order."""
    var x: List[Float32] = [0.0, 0.0]
    # class 0: 2^24 then 1 then 1 from base 0: each + 1 is a tie that rounds to the even 2^24 (any other order
    # would give 2^24 + 2); class 1: 1 then 2^24 then -2^24: 0 (1 is lost), where 2^24 - 2^24 + 1 would be 1
    var lv: List[String] = ["1.6777216E7", "1E0", "1E0", "1.6777216E7", "1E0", "-1.6777216E7"]
    var h = _load(_xgb_one_leaf_trees("multi:softprob", 2, "0E0", lv, "0,1,0,1,0,1"))
    var m: List[Float32] = [16777216.0, 0.0]
    _same(_run(h, x, 1, 2, IMP_KIND_MARGIN, 0, 6, 2), m, "multi-class margins in tree_info order")
    var m01: List[Float32] = [16777216.0, 1.0]
    _same(_run(h, x, 1, 2, IMP_KIND_MARGIN, 0, 2, 2), m01, "first iteration")
    var meta = _meta(_xgb_one_leaf_trees("multi:softprob", 2, "0E0", lv, "0,1,0,1,0,1"))
    require(Int(meta[IMP_META_CLASSES]) == 2, "multi:softprob is a two-class classifier")
    import_release(h)
    # num_parallel_tree 2 and two classes: an iteration is four trees [class 0, class 0, class 1, class 1]
    var lp: List[String] = ["1E0", "2E0", "3E0", "4E0", "5E0", "6E0", "7E0", "8E0"]
    var hp = _load(_xgb_one_leaf_trees("multi:softprob", 2, "0E0", lp, "0,0,1,1,0,0,1,1", "gbtree", "", 2))
    var all_it: List[Float32] = [14.0, 22.0]
    _same(_run(hp, x, 1, 2, IMP_KIND_MARGIN, 0, 8, 2), all_it, "num_parallel_tree: both iterations")
    var second: List[Float32] = [11.0, 15.0]
    _same(_run(hp, x, 1, 2, IMP_KIND_MARGIN, 4, 8, 2), second, "num_parallel_tree: the second iteration")
    import_release(hp)
    # DART, two classes: each leaf times its weight_drop rounded once, then added, in model order
    var ld: List[String] = ["1.6777216E7", "3E0", "3E0", "1E0"]
    var hd = _load(_xgb_one_leaf_trees("multi:softprob", 2, "0E0", ld, "0,1,0,1", "dart", "1E0,1E-1,5E-1,1E-1"))
    var w = Float32(0.1)
    var c0 = ftz(ftz(Float32(0.0) + Float32(16777216.0)) + ftz(identical_mul(Float32(3.0), Float32(0.5))))
    var c1 = ftz(ftz(Float32(0.0) + ftz(identical_mul(Float32(3.0), w))) + ftz(identical_mul(Float32(1.0), w)))
    var md: List[Float32] = [c0, c1]
    require(c0 == Float32(16777218.0), "2^24 + 1.5 rounds to 2^24 + 2")
    _same(_run(hd, x, 1, 2, IMP_KIND_MARGIN, 0, 4, 2), md, "dart: rounded products added in model order")
    import_release(hd)


def test_xgboost_log_link_and_ranking_objectives() raises:
    """Lane gbdt-gaps-1: count:poisson, reg:gamma, reg:tweedie, survival:cox and survival:aft start from
    log(base_score) and predict exp(margin); rank:pairwise / ndcg / map predict the margin; none is a
    classifier, binary:logistic is a two-class one."""
    var x: List[Float32] = [0.0, 0.0]
    var lv: List[String] = ["5E-1"]
    var names: List[String] = ["count:poisson", "reg:gamma", "reg:tweedie", "survival:cox", "survival:aft"]
    for i in range(len(names)):
        var h = _load(_xgb_one_leaf_trees(names[i], 0, "2E0", lv, "0"))
        var m = ftz(ftz(identical_log(Float32(2.0))) + Float32(0.5))
        var mw: List[Float32] = [m]
        _same(_run(h, x, 1, 2, IMP_KIND_MARGIN, 0, 1, 1), mw, names[i] + " margin: log(base_score) + leaf")
        var ow: List[Float32] = [ftz(identical_exp(m))]
        _same(_run(h, x, 1, 2, IMP_KIND_OUTPUT, 0, 1, 1), ow, names[i] + " output: exp(margin)")
        import_release(h)
        var meta = _meta(_xgb_one_leaf_trees(names[i], 0, "2E0", lv, "0"))
        require(Int(meta[IMP_META_CLASSES]) == 0, names[i] + " is not a classifier")
    var ranks: List[String] = ["rank:pairwise", "rank:ndcg", "rank:map"]
    for i in range(len(ranks)):
        var h = _load(_xgb_one_leaf_trees(ranks[i], 0, "5E-1", lv, "0"))
        var mw: List[Float32] = [1.0]
        _same(_run(h, x, 1, 2, IMP_KIND_OUTPUT, 0, 1, 1), mw, ranks[i] + " output: the margin")
        import_release(h)
    var meta = _meta(_xgb_one_leaf_trees("binary:logistic", 0, "5E-1", lv, "0"))
    require(Int(meta[IMP_META_CLASSES]) == 2, "binary:logistic is a two-class classifier")


comptime LGB_LINEAR = """tree
version=v4
num_class=1
num_tree_per_iteration=1
max_feature_idx=1
objective=regression
feature_names=a b

Tree=0
num_leaves=2
num_cat=0
split_feature=0
threshold=0.5
decision_type=2
left_child=-1
right_child=-2
leaf_value=7 9
is_linear=1
leaf_const=1 -0.5
num_features=1 0
leaf_features=1
leaf_coeff=2
shrinkage=1

Tree=1
num_leaves=1
num_cat=0
leaf_value=0.25
is_linear=0
shrinkage=1

end of trees
"""


def test_lightgbm_linear_trees() raises:
    """Lane gbdt-gaps-1: leaf 0 is 1 + 2 x1, leaf 1 is the constant -0.5 (not its leaf value 9), a NaN x1 in
    leaf 0 gives its leaf value 7, and tree 1 (not linear) adds its value 0.25."""
    var h = _load(LGB_LINEAR)
    var x: List[Float32] = [0.25, 1.5, 0.75, 1.5, 0.25, _nan(), 0.75, _nan()]
    var want: List[Float32] = [4.25, -0.25, 7.25, -0.25]
    _same(_run(h, x, 4, 2, IMP_KIND_MARGIN, 0, 2, 1), want, "lgb linear margins")
    var first: List[Float32] = [4.0, -0.5, 7.0, -0.5]
    _same(_run(h, x, 4, 2, IMP_KIND_MARGIN, 0, 1, 1), first, "lgb linear first tree")
    import_release(h)
    var meta = _meta(LGB_LINEAR)
    require(Int(meta[IMP_META_LINEAR]) == 1 and Int(meta[IMP_META_CLASSES]) == 0, "linear, not a classifier")
    var zeros: List[String] = ["0", "0", "0"]
    var lmeta = _meta(_lgb_leaves("objective=multiclass num_class:3", 3, zeros))
    require(Int(lmeta[IMP_META_CLASSES]) == 3 and Int(lmeta[IMP_META_LINEAR]) == 0, "multiclass: three classes")
    # the fixture's line is "leaf_features=1" with no trailing blanks (the old needle "leaf_features=1  " matched
    # nothing, so the model loaded unchanged and was not refused)
    var bad = String(LGB_LINEAR).replace("\nleaf_features=1\n", "\nleaf_features=5\n")
    require(bad != String(LGB_LINEAR), "the feature-5 fixture differs from the linear fixture")
    _refused(bad, "names feature 5")


def test_feature_names() raises:
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(LGB_REG, False, IMP_FORMAT_AUTO, Int(meta.unsafe_ptr()))
    var names = import_feature_names(h)
    require(len(names) == 2 and names[0] == "a" and names[1] == "b", "LightGBM feature_names")
    import_release(h)
    var hx = import_load(XGB_REG, False, IMP_FORMAT_AUTO, Int(meta.unsafe_ptr()))
    require(len(import_feature_names(hx)) == 0, "an XGBoost model with an empty feature_names stores none")
    import_release(hx)
    _ = meta^  # import_load wrote the words through its address


def _catboost_export(name: String, format: Int) raises:
    var base = String(ORACLE_ROOT) + "/catboost_import/" + name
    var fx = oracle_read(base + ".oracle", "catboost_import")
    require(len(fx.cases) == 1, name + ": oracle case")
    ref c = fx.cases[0]
    var n = c.items
    var d = c.word("columns", 0)
    var nt = c.word("trees", 0)
    var groups = c.word("groups", 1)
    var keyed = c.word("categories", 0)
    var keys = List[UInt64](length=keyed * n, fill=0)
    var info = List[Int64](length=keyed * TABLE_INFO_WORDS, fill=0)
    if keyed:
        var f = open(base + ".categories", "r")
        var text = f.read()
        f.close()
        var lines = text.split("\n")
        var count = len(lines)
        if count > 0 and lines[count - 1].byte_length() == 0:
            count -= 1
        require(count == keyed, name + ": expected " + String(keyed) + " keyed columns, read " + String(count)
                + " in " + String(text.byte_length()) + " bytes from " + base + ".categories")
        for col in range(keyed):  # one info row and key buffer per categorical input column
            var fields = lines[col].split("\t")
            require(len(fields) == n + 1, name + ": probe categories")
            info[col * TABLE_INFO_WORDS] = Int64(Int(String(fields[0])))
            for row in range(n):
                var value = String(fields[row + 1])
                keys[col * n + row] = category_key_text(Int(value.unsafe_ptr()), value.byte_length())
                _ = value^
    var meta = List[Int32](length=IMP_META_WORDS, fill=0)
    var h = import_load(base + ".json", True, format, Int(meta.unsafe_ptr()))
    try:
        require(Int(meta[IMP_META_FORMAT]) == IMP_FORMAT_CATBOOST, name + ": format detection")
        require(Int(meta[IMP_META_GROUPS]) == groups, name + ": output groups")
        var internal_trees = Int(meta[IMP_META_TREES])
        require(internal_trees == nt * groups, name + ": per-group tree count")
        var margins = List[Float32](length=n * groups, fill=-12345)
        var leaves = List[Int32](length=n * nt, fill=-1)
        var x_addr = Int(c.ins[0].words.unsafe_ptr())
        var keys_addr = Int(keys.unsafe_ptr()) if keyed else 0
        var info_addr = Int(info.unsafe_ptr()) if keyed else 0
        import_predict(h, x_addr, Int(margins.unsafe_ptr()), n, d, IMP_KIND_MARGIN, 0, internal_trees,
                       0.0, False, keys_addr, info_addr, keyed)
        import_predict(h, x_addr, Int(leaves.unsafe_ptr()), n, d, IMP_KIND_LEAF, 0, internal_trees,
                       0.0, False, keys_addr, info_addr, keyed)
        oracle_check_out(c, 0, widen(margins))
        var leaf_numbers = List[Float64](capacity=n * nt)
        for leaf in leaves:
            leaf_numbers.append(Float64(leaf))
        oracle_check_out(c, 1, leaf_numbers)
        # outs[2] is the probabilities unless it is the recorded ShapValues (word shap_out, lane cxc-catboost)
        var shap_at = c.word("shap_out", -1)
        if len(c.outs) > 2 and shap_at != 2:
            var proba = List[Float32](length=n * groups, fill=-1)
            import_predict(h, x_addr, Int(proba.unsafe_ptr()), n, d, IMP_KIND_OUTPUT, 0, internal_trees,
                           0.0, False, keys_addr, info_addr, keyed)
            oracle_check_out(c, 2, widen(proba))
        # lane cxc-catboost: TreeSHAP over every exported model, one-hot and CTR splits included (combination
        # classes). Each row's contributions plus the expected value sum to its margin (TreeSHAP's local accuracy;
        # float32 sums, so to a relative 1e-4); when the generator recorded CatBoost's own ShapValues (outs[shap_out],
        # tools/oracle/gen_catboost_import.py) the contributions are checked against them as well.
        var contribs = import_shap_contribs_of(h, c.ins[0].words, n, d, groups, keys_addr, info_addr, keyed)
        for r in range(n):
            for j in range(groups):
                var total = Float64(0.0)
                for col in range(d + 1):
                    total += Float64(contribs[(r * groups + j) * (d + 1) + col])
                var m = Float64(margins[r * groups + j])
                require(abs(total - m) <= 1e-4 * (1.0 + abs(m)), name + ": row " + String(r) + " output "
                        + String(j) + " contributions sum to " + String(total) + ", margin " + String(m))
        if shap_at >= 0:
            require(shap_at < len(c.outs), name + ": recorded ShapValues output")
            oracle_check_out(c, shap_at, widen(contribs))
        _ = keys^
        _ = info^
    except e:
        import_release(h)
        raise e^
    import_release(h)


def test_catboost_exported_models() raises:
    _catboost_export("number", IMP_FORMAT_AUTO)
    _catboost_export("asymmetric", IMP_FORMAT_AUTO)
    _catboost_export("multiclass", IMP_FORMAT_AUTO)
    _catboost_export("onehot", IMP_FORMAT_CATBOOST)
    _catboost_export("combination", IMP_FORMAT_AUTO)
    _catboost_export("mixed_projection", IMP_FORMAT_AUTO)
    var types: List[String] = ["Borders", "Buckets", "BinarizedTargetMeanValue", "FloatTargetMeanValue",
                               "Counter", "FeatureFreq"]
    for name in types:
        _catboost_export("ctr_" + name, IMP_FORMAT_CATBOOST)


def test_catboost_integer_categories_and_invalid_rows() raises:
    # CatBoost hashes the decimal spelling of an integer category.
    var f = open(String(ORACLE_ROOT) + "/catboost_import/onehot.json", "r")
    var original = f.read()
    f.close()
    var token = String("-42")
    var hash = Int32(UInt32(category_key_text(Int(token.unsafe_ptr()), token.byte_length())))
    _ = token^  # read through its address by the hash: named after it
    var h = _load(original.replace("1550966616", String(hash)))
    try:
        var x: List[Float32] = [0, -42, 0, 7]
        var scores = List[Float32](length=2, fill=0)
        import_predict(h, Int(x.unsafe_ptr()), Int(scores.unsafe_ptr()), 2, 2, IMP_KIND_MARGIN, 0, 3, 0, False)
        require(abs(scores[0] - 2.1793666) < 0.00001 and abs(scores[1] + 3.4384711) < 0.00001,
                "integer category must take the same split as its decimal string")
        x[3] = 1.5
        var refused = False
        # lane cxb-catboost: the refusal leaves the caller's output untouched on the CPU and the GPU (the device
        # checked the category words only after the scores were copied out)
        scores[0] = -777.0
        scores[1] = -777.0
        try:
            import_predict(h, Int(x.unsafe_ptr()), Int(scores.unsafe_ptr()), 2, 2, IMP_KIND_MARGIN, 0, 3, 0, False)
        except e:
            require("feature 1 at row 1" in String(e), "wrong categorical error location: " + String(e))
            refused = True
        require(refused, "nonintegral category must be refused")
        require(scores[0] == -777.0 and scores[1] == -777.0, "a refused predict must not write its output")
        var ids = List[Int32](length=6, fill=-9)
        refused = False
        try:
            import_predict(h, Int(x.unsafe_ptr()), Int(ids.unsafe_ptr()), 2, 2, IMP_KIND_LEAF, 0, 3, 0, False)
        except e:
            refused = "feature 1 at row 1" in String(e)
        require(refused, "nonintegral category must be refused for leaf ids too")
        for i in range(6):
            require(ids[i] == -9, "a refused leaf predict must not write its output")
        _ = ids^
        _ = x^
        _ = scores^
    except e:
        import_release(h)
        raise e^
    import_release(h)


def test_catboost_invalid_split_and_missing_ctr_table() raises:
    var dir = String(ORACLE_ROOT) + "/catboost_import/"
    var onehot_file = open(dir + "onehot.json", "r")
    var onehot = onehot_file.read()
    onehot_file.close()
    var bad = onehot.replace('"split_type":"OneHotFeature"', '"split_type":"UnknownSplit"')
    require(bad != onehot, "one-hot export contains a categorical split")
    _refused(bad, "CatBoost")
    # lane cxb-catboost: stored labels are the model's classes_ (were refused at load): integers as given, in
    # score order; string labels load and predict, flagged as not expressible in int64
    var named = onehot.replace('"class_names":[0,1]', '"class_names":[10,-20]')
    require(named != onehot, "classifier export contains its label order")
    var hn = _load(named)
    var text = True
    var labels = import_class_labels(hn, text)
    require(not text and len(labels) == 2 and labels[0] == 10 and labels[1] == -20, "stored integer class labels")
    import_release(hn)
    var worded = onehot.replace('"class_names":[0,1]', '"class_names":["no","yes"]')
    require(worded != onehot, "classifier export with string labels")
    var hw = _load(worded)
    labels = import_class_labels(hw, text)
    require(text and len(labels) == 0, "string class labels are flagged, not given as integers")
    # lane cxc-catboost: and kept as text, in score order
    var texts = import_class_label_texts(hw)
    require(len(texts) == 2 and texts[0] == "no" and texts[1] == "yes", "string class labels kept as text")
    import_release(hw)
    # lane cxe-catboost: a non-integral numeric label keeps the model file's own spelling (never reprinted)
    var spelled = onehot.replace('"class_names":[0,1]', '"class_names":[2.50E-1,1]')
    require(spelled != onehot, "classifier export with a non-integral numeric label")
    var hs = _load(spelled)
    labels = import_class_labels(hs, text)
    # 0.25 is 2^-2 (exponent word 1021) and 1.0 is 2^0 (1023)
    require(text and len(labels) == 2 and labels[0] == Int64(1021) * 4503599627370496
            and labels[1] == Int64(1023) * 4503599627370496,
            "numeric labels of which one is not an integer are their float64 bits")
    texts = import_class_label_texts(hs)
    require(len(texts) == 2 and texts[0] == "2.50E-1" and texts[1] == "1", "numeric labels keep their file spelling")
    import_release(hs)
    var plain = _load(onehot)
    labels = import_class_labels(plain, text)
    require(not text and len(labels) == 2 and labels[0] == 0 and labels[1] == 1, "the export's own labels 0, 1")
    import_release(plain)
    var ctr_file = open(dir + "combination.json", "r")
    var combined = ctr_file.read()
    ctr_file.close()
    var missing = combined.replace('"ctr_data":', '"omitted_ctr_data":')
    require(missing != combined, "combination export contains a CTR table")
    _refused(missing, "CatBoost")


def test_catboost_invalid_tree_shape_and_values() raises:
    var tree = String("""{"features_info":{"float_features":[{"feature_index":0,"flat_feature_index":0,
"feature_id":"x","borders":[1.5],"has_nans":false,"nan_value_treatment":"AsFalse"}]},
"model_info":{"params":{"loss_function":{"type":"RMSE","params":{}}}},"scale_and_bias":[1,[0]],
"oblivious_trees":[{"leaf_weights":[3,1],"leaf_values":[-2,3],"splits":[{"float_feature_index":0,
"border":1.5,"split_type":"FloatFeature","split_index":0}]}]}""")
    var ok = _load(tree)
    import_release(ok)
    _refused(tree.replace("[-2,3]", '["bad",3]'), "CatBoost")
    _refused(tree.replace("[-2,3]", "[-2]"), "CatBoost")
    _refused(tree.replace('"split_index":0', '"split_index":100'), "CatBoost")


def test_catboost_scalar_bias() raises:
    """Lane cxb-catboost: the one-number bias of older exports (CatBoost's JSON reader takes it) is read for one
    output, x <= 1.5 -> 2 * -2 + 0.5, else 2 * 3 + 0.5; a model of several outputs needs one bias per output."""
    var tree = String("""{"features_info":{"float_features":[{"feature_index":0,"flat_feature_index":0,
"feature_id":"x","borders":[1.5],"has_nans":false,"nan_value_treatment":"AsFalse"}]},
"model_info":{"params":{"loss_function":{"type":"RMSE","params":{}}}},"scale_and_bias":[2,0.5],
"oblivious_trees":[{"leaf_weights":[3,1],"leaf_values":[-2,3],"splits":[{"float_feature_index":0,
"border":1.5,"split_type":"FloatFeature","split_index":0}]}]}""")
    var h = _load(tree)
    var x: List[Float32] = [0.0, 1.5, 2.0]
    var want: List[Float32] = [-3.5, -3.5, 6.5]
    _same(_run(h, x, 3, 1, IMP_KIND_MARGIN, 0, 1, 1), want, "scalar bias margins")
    import_release(h)
    var multi = tree.replace('"leaf_values":[-2,3]', '"leaf_values":[-2,1,3,4]').replace(
        '"type":"RMSE"', '"type":"MultiRMSE"')
    _refused(multi, "one bias per output")
    var vector = multi.replace('"scale_and_bias":[2,0.5]', '"scale_and_bias":[2,[0.5,0.25]]')
    var hv = _load(vector)
    var want2: List[Float32] = [-3.5, 2.25, -3.5, 2.25, 6.5, 8.25]
    _same(_run(hv, x, 3, 1, IMP_KIND_MARGIN, 0, 2, 2), want2, "two-output margins with a bias per output")
    import_release(hv)


def test_catboost_numerical_tree_shap() raises:
    """Lane cxb-catboost: TreeSHAP over a CatBoost model with numerical splits, from its leaf weights (covers 3 and
    1 of 4): expected value 2 * (-2 * 3 + 3 * 1) / 4 + 0.5 = -1; a left row's contribution 2 * (-2 - -0.75) = -2.5,
    a right row's 2 * (3 - -0.75) = 7.5 (each row sums to its margin). Every path weight is 1 and every product
    dyadic, so the float32 values are exact (recomputed by hand by lane cxc-catboost: z = 3/4 and 1/4, w = 1;
    left row (1 - 3/4) * 2 * -2 + (0 - 1/4) * 2 * 3 = -2.5, right row (0 - 3/4) * 2 * -2 + (1 - 1/4) * 2 * 3 = 7.5).
    Lane cxc-catboost: with the border at 0, the smallest subnormal input goes right in predict (`x > border` on the
    stored bits) and in TreeSHAP (was: flushed to 0 and sent left)."""
    var tree = String("""{"features_info":{"float_features":[{"feature_index":0,"flat_feature_index":0,
"feature_id":"x","borders":[1.5],"has_nans":false,"nan_value_treatment":"AsFalse"}]},
"model_info":{"params":{"loss_function":{"type":"RMSE","params":{}}}},"scale_and_bias":[2,[0.5]],
"oblivious_trees":[{"leaf_weights":[3,1],"leaf_values":[-2,3],"splits":[{"float_feature_index":0,
"border":1.5,"split_type":"FloatFeature","split_index":0}]}]}""")
    var h = _load(tree)
    var x: List[Float32] = [0.0, 2.0]
    var want: List[Float32] = [-2.5, -1.0, 7.5, -1.0]
    _same(import_shap_contribs_of(h, x, 2, 1, 1), want, "CatBoost numerical contributions")
    import_release(h)
    var zero = tree.replace('"borders":[1.5]', '"borders":[0]').replace('"border":1.5', '"border":0')
    require(zero != tree, "border 0 model")
    var hz = _load(zero)
    var tiny: List[Float32] = [bitcast[DType.float32](UInt32(1)), 0.0]
    var margins: List[Float32] = [6.5, -3.5]
    _same(_run(hz, tiny, 2, 1, IMP_KIND_MARGIN, 0, 1, 1), margins, "a subnormal input above border 0 goes right")
    var want_tiny: List[Float32] = [7.5, -1.0, -2.5, -1.0]
    _same(import_shap_contribs_of(hz, tiny, 2, 1, 1), want_tiny, "TreeSHAP sends the subnormal input right as predict")
    import_release(hz)


def test_catboost_one_hot_tree_shap() raises:
    """Lane cxc-catboost: TreeSHAP over a one-hot split (was refused). One symmetric tree, splits [category == 7
    (one-hot on input column 1), x > 0.5 (input column 0)], leaf index c + 2 x, values f(c, x) = 0, 4, 8, 16, every
    leaf weight 1, scale 1, bias 0. Each split is credited to its own input column (CatBoost's classes {1} and {0}),
    so the values are the two-player Shapley values of f over uniform covers, computed by hand:
      E f = (0 + 4 + 8 + 16) / 4 = 7.
      row (x 0, category 7):  v{c} = (4 + 16) / 2 = 10, v{x} = (0 + 4) / 2 = 2, f = 4;
          phi_c = (10 - 7) / 2 + (4 - 2) / 2 = 2.5, phi_x = (2 - 7) / 2 + (4 - 10) / 2 = -5.5.
      row (x 1, category 3):  v{c} = (0 + 8) / 2 = 4, v{x} = (8 + 16) / 2 = 12, f = 8;
          phi_c = (4 - 7) / 2 + (8 - 12) / 2 = -3.5, phi_x = (12 - 7) / 2 + (8 - 4) / 2 = 4.5.
    The interaction of c and x is half of f - v{c} - v{x} + E f, on each side of the diagonal: (4 - 10 - 2 + 7) / 2 = -0.5
    and (8 - 4 - 12 + 7) / 2 = -0.5; the diagonal is phi less it: x -5 and 5, c 3 and -3; the corner is E f.
    All terms are dyadic, so the float32 values are exact. A category that is not an exact integer is refused before the
    output is written."""
    var token = String("7")
    var hash = Int32(UInt32(category_key_text(Int(token.unsafe_ptr()), token.byte_length())))
    _ = token^  # read through its address by the hash: named after it
    var model = String("""{"features_info":{"float_features":[{"feature_index":0,"flat_feature_index":0,
"feature_id":"x","borders":[0.5],"has_nans":false,"nan_value_treatment":"AsIs"}],
"categorical_features":[{"feature_id":"c","feature_index":0,"flat_feature_index":1,"values":[HASH]}]},
"model_info":{"params":{"loss_function":{"type":"RMSE","params":{}}}},"scale_and_bias":[1,[0]],
"oblivious_trees":[{"leaf_weights":[1,1,1,1],"leaf_values":[0,4,8,16],"splits":[
{"cat_feature_index":0,"value":HASH,"split_type":"OneHotFeature","split_index":1},
{"float_feature_index":0,"border":0.5,"split_type":"FloatFeature","split_index":0}]}]}""").replace(
        "HASH", String(hash))
    var h = _load(model)
    try:
        var x: List[Float32] = [0.0, 7.0, 1.0, 3.0]
        var margins: List[Float32] = [4.0, 8.0]
        _same(_run(h, x, 2, 2, IMP_KIND_MARGIN, 0, 1, 1), margins, "one-hot model margins")
        var want: List[Float32] = [-5.5, 2.5, 7.0, 4.5, -3.5, 7.0]
        _same(import_shap_contribs_of(h, x, 2, 2, 1), want, "one-hot TreeSHAP contributions")
        var pairs: List[Float32] = [-5.0, -0.5, 0.0, -0.5, 3.0, 0.0, 0.0, 0.0, 7.0,
                                    5.0, -0.5, 0.0, -0.5, -3.0, 0.0, 0.0, 0.0, 7.0]
        _same(import_shap_contribs_of(h, x, 2, 2, 1, inter=True), pairs, "one-hot TreeSHAP interactions")
        var bad: List[Float32] = [0.0, 7.0, 1.0, 3.5]
        var out = List[Float32](length=6, fill=-777.0)
        var refused = False
        try:
            _ = import_shap_contribs_of(h, bad, 2, 2, 1, into=Int(out.unsafe_ptr()))
        except e:
            refused = "feature 1 at row 1" in String(e)
        require(refused, "a nonintegral category is refused by TreeSHAP")
        for i in range(6):
            require(out[i] == -777.0, "a refused TreeSHAP call leaves its output untouched")
        _ = out^
    except e:
        import_release(h)
        raise e^
    import_release(h)


def test_refusals() raises:
    var lv: List[String] = ["1E0"]
    _refused(_xgb_one_leaf_trees("reg:squarederror", 0, "5E-1", lv, "0", "gblinear"), "gblinear")
    _refused(_xgb_one_leaf_trees("reg:nonesuch", 0, "5E-1", lv, "0"), "objective")
    # lane gbdt-gaps-1: linear trees are read; one that lacks its leaf models is refused
    var linear = String(LGB_CAT).replace("is_linear=0", "is_linear=1")
    _refused(linear, "leaf_const")
    var cycle = String(XGB_CAT).replace("\"left_children\":[1,-1,-1]", "\"left_children\":[0,-1,-1]")
    _refused(cycle, "reached twice")
    _refused(String("not a model"), "neither")
    _refused(String('{"metadata":{"learner":{}}}'), "unrecognized tree model JSON")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
