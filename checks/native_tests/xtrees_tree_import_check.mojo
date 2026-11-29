# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Imported XGBoost / LightGBM models on the host column against values computed by hand (lane gbdt-import-1,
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
    the refusals: gblinear, linear trees, a cycle, an unknown text
"""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import identical_sigmoid, identical_exp, identical_div, ftz
from xtrees.tree_import import imp_f32_down, IMP_FORMAT_AUTO, IMP_META_WORDS, IMP_META_GROUPS, IMP_META_TREES
from xtrees.tree_import_kinds import IMP_KIND_MARGIN, IMP_KIND_OUTPUT, IMP_KIND_LEAF
from xtrees.tree_import_host import import_load, import_predict, import_release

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
                        booster: String = "gbtree", drop: String = "") -> String:
    var trees = String("")
    for i in range(len(leaves)):
        if i > 0:
            trees += ","
        trees += ("{\"default_left\":[0],\"left_children\":[-1],\"right_children\":[-1],\"split_indices\":[0],"
                  + "\"split_conditions\":[" + leaves[i] + "],\"split_type\":[0],\"tree_param\":{\"num_nodes\":\"1\"}}")
    var model = ("{\"gbtree_model_param\":{\"num_parallel_tree\":\"1\",\"num_trees\":\"" + String(len(leaves))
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


def test_refusals() raises:
    var lv: List[String] = ["1E0"]
    _refused(_xgb_one_leaf_trees("reg:squarederror", 0, "5E-1", lv, "0", "gblinear"), "gblinear")
    _refused(_xgb_one_leaf_trees("reg:nonesuch", 0, "5E-1", lv, "0"), "objective")
    var linear = String(LGB_CAT).replace("is_linear=0", "is_linear=1")
    _refused(linear, "linear trees")
    var cycle = String(XGB_CAT).replace("\"left_children\":[1,-1,-1]", "\"left_children\":[0,-1,-1]")
    _refused(cycle, "reached twice")
    _refused(String("not a model"), "neither")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
