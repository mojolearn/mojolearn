# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_trees_suite.mojo and its wrapper
# parity_b_trees_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""IMPORTED TREE MODELS AND TREE EXPLAINERS AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old
test_trees_import.py (ids 853-862), test_trees_shap_gbdt.py (868-874) and test_trees_shap_interactions.py (875-879)
rows with no successor check, driven by name: ImportedTreeModel(model_str=...) and TreeExplainer(model=<a state
handle>, data=<rows>) (core/schema/explain.json). The models are the old tests' hand-written XGBoost JSON and LightGBM
text; the hand cases are checks/native_tests/xtrees_tree_import_check.mojo, xtrees_shap_gbdt_check.mojo and
xtrees_shap_interactions_check.mojo. X = [[.25, -1], [.75, 1], [NaN, 0], [.5, NaN]].

  check_xgboost_predict        [862] format_ xgboost, objective_ binary:logistic, n_features_in_ 2, n_outputs_ 1,
                               n_trees_ 2, n_iterations_ 2; predict in (0, 1); margin [1.25, -1.25, .75, -1.25] ==
                               raw_score; leaves [[1, 1], [2, 2], [1, 2], [2, 2]]; iteration_range (0, 1) margin
                               [1, -1, 1, -1]; strict_shape 4 x 1; missing -1 on row 0 gives .75
  check_lightgbm_multiclass    [860] format_ lightgbm, n_outputs_ 3, n_iterations_ 1; predict 4 x 3 rows summing to
                               1; raw column 0 [.5, -.5, .5, .5]; start_iteration 0 / num_iteration 1 the same raw;
                               leaves 4 x 3 (the old file path form: the text given as model_str)
  check_device_cpu_matches     [857] device 'cpu' predicts the default's bits
  check_construction_refusals  [855] nothing given; both model_str and model_file; format 'ubjson'; junk text;
                               gblinear; a linear LightGBM tree marked twice; device 'tpu' (the bytes model_str is a
                               Python type: no Mojo form)
  check_contributions          [856] with covers: pred_contribs 4 x 3 [[1, .25, 0], [-1, -.25, 0], [1, -.25, 0],
                               [-1, -.25, 0]] summing to the margin; strict_shape 4 x 1 x 3; pred_contrib the same;
                               pred_interactions 4 x 3 x 3 summing to the contributions, the bias row and column 0
  check_predict_refusals       [861] eleven predict refusals of the old test
  check_feature_count          [858] one and four columns refused; validate_features False takes four; LightGBM's
                               missing 0 refused
  check_close                  [854] a freed model refuses a predict (the C form of close: the state freed)
  check_classes_and_names      [853] feature_names None; classes_ 0, 1 and n_classes_ 2; LightGBM classes 0..2;
                               the linear regressor has feature names a, b and no classes_; a named XGBoost u, v
  check_lightgbm_linear        [859] the linear trees predict [4, -.5, 7]; TreeExplainer of it refused
  check_gbdt_symmetric         [874] GradientBoosting(8, depth 4) with 100 background rows: shap 6 x 4, one
                               expected_value, n_outputs_ 1, n_features_in_ 4; phi + ev = predict (1e-4);
                               interactions 6 x 4 x 4 summing to phi, symmetric (1e-5)
  check_gbdt_without_data      [873] a SymmetricTree model without data (the leaf weights its fit kept): additive to
                               predict, interactions summing to phi, expected_value the mean of predict over the
                               fit's rows
  check_gbdt_depthwise         [869] Depthwise with and without data: additive to predict
  check_gbdt_multiclass        [871] loss MultiClass on 3 classes: shap 5 x 3 x K, expected K, additive to the raw
                               predict; interactions 5 x 3 x 3 x K summing to shap
  check_gbdt_adapters          [868] GradientBoostingClassifier additive to decision_function, Regressor to predict
  check_gbdt_missing           [870] a NaN-trained model, a NaN query on a clean model and in its background:
                               additive; nan_mode 'Forbidden' refuses a NaN query and a NaN background
  check_gbdt_refusals_close    [872] an unfitted model refused; 3-column background and query refused; after close
                               shap_values and shap_interaction_values refused
  check_forest_interactions    [876] RandomForestRegressor(4, depth 4): interactions 6 x 4 x 4 summing to shap and,
                               with expected_value, to predict; symmetric
  check_forest_classifier_axis [875] RandomForestClassifier on 3 classes: interactions 5 x 3 x 3 x 3 summing to shap
  check_forest_refusals_close  [879] a 3-column query refused; after close refused; without data (the path-dependent
                               form): an unweighted forest and its saved and loaded model additive to predict;
                               fits with sample_weight additive too (a bootstrap forest: the draws' counts; a
                               decision tree, an ExtraTrees forest and a weighted classifier: each node's summed
                               weights, also from the saved file); all weights equal give the unweighted fit's
                               values; a RandomForestRegressor.from_arrays (was HostForest) is refused in the
                               explainer's words
                               without n_node_samples and answers the hand values with them; counts that do not sum,
                               are no whole numbers or are too few refused; a weighted ExtraTrees bootstrap that draws
                               one heavy row several times: every root cover the hand value of its draws, additive;
                               an AdaBoostClassifier's second tree additive
  check_large_label_bootstrap  RandomForest and ExtraTrees regressors, one and two targets, whose bootstrap draws the
                               one large target several times: every tree's leaf the hand value; a RandomForest whose
                               weights draw that row alone; one whose 2^19 light rows are drawn by their quanta
  check_imported_background    [877] no covers and no data refused; with four background rows the hand matrix
                               [[-1.25, -.125], [-.125, -.25]]; 3-column background and query refused; the caller's model
                               freed: the explainer answers the same bytes from its own copy, a new explainer refuses
  check_imported_lightgbm      [878] three classes with covers: expected_value 3; interactions 4 x 2 x 2 x 3 summing
                               with ev to predict(raw_score)

Moderate: 400-row fits of a few small trees; serial.
"""
from std.math import nan, isnan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_new_refusal, pb_free, pb_fit, pb_fit_labels, pb_call, pb_call_kw,
    pb_call_refusal, pb_attr, pb_attr_texts, pb_attr_refusal, pb_param, f64s, det, fl, same_values, all_close,
    same_texts, shown_texts, has_words, shown, count_of, pb_fit_weighted, pb_fit_codes_weighted, pb_save, pb_load,
    pb_fit_codes, pb_attr_state, pb_fit_y2,
)

# TreeExplainer's refusal of a model without node counts (xtrees/explain_member.mojo `_NO_COUNTS`), the words the
# forest refusals check asserts
comptime _NO_COUNTS = "holds no training node counts"
comptime _NO_COUNTS_ARGUMENT = "it was made by from_arrays without the n_node_samples argument"


def _xgb() -> String:
    return String(
        '{"learner":{"learner_model_param":{"base_score":"5E-1","num_class":"0","num_feature":"2"},'
        + '"objective":{"name":"binary:logistic"},"gradient_booster":{"name":"gbtree","model":{'
        + '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"2"},"tree_info":[0,0],"trees":['
        + '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[0,0,0],'
        + '"split_conditions":[5E-1,1E0,-1E0],"default_left":[1,0,0],"split_type":[0,0,0]},'
        + '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[1,0,0],'
        + '"split_conditions":[0E0,2.5E-1,-2.5E-1],"default_left":[0,0,0],"split_type":[0,0,0]}]}}},'
        + '"version":[2,0,3]}'
    )


def _xgb_covers() -> String:
    return _xgb().replace('"split_type":[0,0,0]}', '"split_type":[0,0,0],"sum_hessian":[4E0,2E0,2E0]}')


def _lgb() -> String:
    return String(
        "tree\nversion=v4\nnum_class=3\nnum_tree_per_iteration=3\nmax_feature_idx=1\nobjective=multiclass num_class:3\n"
        + "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.5\ndecision_type=2\nleft_child=-1\n"
        + "right_child=-2\nleaf_value=0.5 -0.5\nis_linear=0\nshrinkage=1\n"
        + "Tree=1\nnum_leaves=1\nnum_cat=0\nleaf_value=0.25\nis_linear=0\nshrinkage=1\n"
        + "Tree=2\nnum_leaves=1\nnum_cat=0\nleaf_value=-0.25\nis_linear=0\nshrinkage=1\nend of trees\n"
    )


def _lgb_linear() -> String:
    return String(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=1\nobjective=regression\n"
        + "feature_names=a b\nTree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.5\ndecision_type=2\n"
        + "left_child=-1\nright_child=-2\nleaf_value=7 9\nis_linear=1\nleaf_const=1 -0.5\nnum_features=1 0\n"
        + "leaf_features=1  \nleaf_coeff=2  \nshrinkage=1\nend of trees\n"
    )


def _xgb_covers5() -> String:
    """The interactions test's one-tree regression model with covers (base score 0)."""
    return String(
        '{"learner":{"learner_model_param":{"base_score":"0E0","num_class":"0","num_feature":"2"},'
        + '"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{'
        + '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"tree_info":[0],"trees":['
        + '{"default_left":[0,0,0,0,0],"left_children":[1,3,-1,-1,-1],"right_children":[2,4,-1,-1,-1],'
        + '"split_indices":[0,1,0,0,0],"split_conditions":[5E-1,5E-1,4E0,1E0,2E0],"split_type":[0,0,0,0,0],'
        + '"sum_hessian":[4E0,2E0,2E0,1E0,1E0]}]}}},"version":[2,0,3]}'
    )


def _lgb_covers() -> String:
    return String(
        "tree\nversion=v4\nnum_class=3\nnum_tree_per_iteration=3\nmax_feature_idx=1\nobjective=multiclass num_class:3\n"
        + "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.5\ndecision_type=2\nleft_child=-1\n"
        + "right_child=-2\nleaf_value=0.5 -0.5\nleaf_count=3 5\ninternal_count=8\nis_linear=0\nshrinkage=1\n"
        + "Tree=1\nnum_leaves=2\nnum_cat=0\nsplit_feature=1\nthreshold=0\ndecision_type=2\nleft_child=-1\n"
        + "right_child=-2\nleaf_value=0.25 -0.75\nleaf_count=4 4\ninternal_count=8\nis_linear=0\nshrinkage=1\n"
        + "Tree=2\nnum_leaves=1\nnum_cat=0\nleaf_value=-0.25\nleaf_count=8\nis_linear=0\nshrinkage=1\nend of trees\n"
    )


def _x() -> List[Float32]:
    var x: List[Float32] = [0.25, -1.0, 0.75, 1.0, nan[DType.float32](), 0.0, 0.5, nan[DType.float32]()]
    return x^


def _x2() -> List[Float32]:
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0, 0.25, 0.75, nan[DType.float32](), 0.0]
    return x^


def _imported(text: String) raises -> Int:
    var kw = Kw()
    kw.put_text(String("model_str"), text)
    return pb_new(String("ImportedTreeModel"), kw)


def _predict(h: Int, x: List[Float32], rows: Int, cols: Int, kw: Kw) raises -> List[Float64]:
    return f64s(pb_call_kw(h, String("predict"), x, rows, cols, kw)[0])


def _flag(key: String) -> Kw:
    var kw = Kw()
    kw.put_bool(key, True)
    return kw^


def _f32(values: List[Float64]) -> List[Float64]:
    """The float32 rounding of each value (an expected float32 answer written in float64)."""
    var out = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a few values)
        out.append(Float64(Float32(values[i])))
    return out^


# ---- ImportedTreeModel [853]-[862]

def check_xgboost_predict() raises:
    var m = _imported(_xgb())
    try:
        require(pb_attr_texts(m, String("format_"))[0] == "xgboost", "format_")
        require(pb_attr_texts(m, String("objective_"))[0] == "binary:logistic", "objective_")
        require(same_values(fl(pb_attr(m, String("n_features_in_"))[0], pb_attr(m, String("n_outputs_"))[0],
                               pb_attr(m, String("n_trees_"))[0], pb_attr(m, String("n_iterations_"))[0]),
                            fl(2.0, 1.0, 2.0, 2.0)), "counts")
        var p = _predict(m, _x(), 4, 2, Kw())
        require(len(p) == 4, "predict is not 4 long")
        for i in range(4):  # small-loop(four rows)
            require(p[i] > 0.0 and p[i] < 1.0, "a probability outside (0, 1)")
        var margin = _predict(m, _x(), 4, 2, _flag(String("output_margin")))
        require(same_values(margin, _f32(fl(1.25, -1.25, 0.75, -1.25))), "margin " + shown(margin))
        require(same_values(_predict(m, _x(), 4, 2, _flag(String("raw_score"))), margin), "raw_score != margin")
        var leaf = _predict(m, _x(), 4, 2, _flag(String("pred_leaf")))
        require(same_values(leaf, fl(1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0)), "leaves " + shown(leaf))
        var ir = _flag(String("output_margin"))
        ir.put_numbers(String("iteration_range"), fl(0.0, 1.0))
        require(same_values(_predict(m, _x(), 4, 2, ir), _f32(fl(1.0, -1.0, 1.0, -1.0))), "iteration_range (0, 1)")
        var strict = pb_call_kw(m, String("predict"), _x(), 4, 2, _flag(String("strict_shape")))
        require(count_of(strict[0]) == 4, "strict_shape is not 4 x 1")
        var miss = _flag(String("output_margin"))
        miss.put_float(String("missing"), -1.0)
        var row0: List[Float32] = [0.25, -1.0]
        require(same_values(_predict(m, row0, 1, 2, miss), _f32(fl(0.75))), "missing -1 on row 0")
    finally:
        pb_free(m)


def check_lightgbm_multiclass() raises:
    var m = _imported(_lgb())
    try:
        require(pb_attr_texts(m, String("format_"))[0] == "lightgbm", "format_")
        require(pb_attr(m, String("n_outputs_"))[0] == 3.0 and pb_attr(m, String("n_iterations_"))[0] == 1.0, "counts")
        var p = _predict(m, _x(), 4, 2, Kw())
        require(len(p) == 12, "predict is not 4 x 3")
        for r in range(4):  # small-loop(four rows)
            require(abs(p[r * 3] + p[r * 3 + 1] + p[r * 3 + 2] - 1.0) <= 1e-6, "a row does not sum to 1")
        var raw = _predict(m, _x(), 4, 2, _flag(String("raw_score")))
        require(same_values(fl(raw[0], raw[3], raw[6], raw[9]), fl(0.5, -0.5, 0.5, 0.5)), "raw column 0")
        var it = _flag(String("raw_score"))
        it.put_int(String("start_iteration"), 0)
        it.put_int(String("num_iteration"), 1)
        require(same_values(_predict(m, _x(), 4, 2, it), raw), "start_iteration 0, num_iteration 1")
        require(len(_predict(m, _x(), 4, 2, _flag(String("pred_leaf")))) == 12, "leaves are not 4 x 3")
    finally:
        pb_free(m)


def check_device_cpu_matches() raises:
    var a = _imported(_xgb())
    var kw = Kw()
    kw.put_text(String("model_str"), _xgb())
    kw.put_text(String("device"), String("cpu"))
    var b = pb_new(String("ImportedTreeModel"), kw)
    try:
        require(same_values(_predict(b, _x(), 4, 2, Kw()), _predict(a, _x(), 4, 2, Kw())), "device 'cpu' differs")
    finally:
        pb_free(a)
        pb_free(b)


def check_construction_refusals() raises:
    var failures = Failures()
    failures.ran = 7
    for which in range(7):  # small-loop(seven refusals)
        var kw = Kw()
        if which == 1:
            kw.put_text(String("model_str"), _xgb())
            kw.put_text(String("model_file"), String("x.json"))
        elif which == 2:
            kw.put_text(String("model_str"), _xgb())
            kw.put_text(String("format"), String("ubjson"))
        elif which == 3:
            kw.put_text(String("model_str"), String("not a model"))
        elif which == 4:
            kw.put_text(String("model_str"), _xgb().replace('gbtree","model', 'gblinear","model'))
        elif which == 5:
            # every tree marked linear with no leaf coefficients (the old test marked the first)
            kw.put_text(String("model_str"), _lgb().replace("is_linear=0", "is_linear=1"))
        elif which == 6:
            kw.put_text(String("model_str"), _xgb())
            kw.put_text(String("device"), String("tpu"))
        try:
            require(pb_new_refusal(String("ImportedTreeModel"), kw).byte_length() > 0, "constructed")
        except error:
            failures.note(String("refusal ") + String(which), error)
    failures.raise_if_any(String("ImportedTreeModel construction refusals"))


def check_contributions() raises:
    var m = _imported(_xgb_covers())
    try:
        var c = _predict(m, _x(), 4, 2, _flag(String("pred_contribs")))
        require(same_values(c, _f32(fl(1.0, 0.25, 0.0, -1.0, -0.25, 0.0, 1.0, -0.25, 0.0, -1.0, -0.25, 0.0))),
                "contributions " + shown(c))
        var margin = _predict(m, _x(), 4, 2, _flag(String("output_margin")))
        for r in range(4):  # small-loop(four rows)
            require(Float32(c[r * 3] + c[r * 3 + 1] + c[r * 3 + 2]) == Float32(margin[r]), "contributions != margin")
        var strict = _flag(String("pred_contribs"))
        strict.put_bool(String("strict_shape"), True)
        require(len(_predict(m, _x(), 4, 2, strict)) == 12, "strict_shape is not 4 x 1 x 3")
        require(same_values(_predict(m, _x(), 4, 2, _flag(String("pred_contrib"))), c), "pred_contrib != pred_contribs")
        var inter = _predict(m, _x(), 4, 2, _flag(String("pred_interactions")))
        require(len(inter) == 36, "interactions are not 4 x 3 x 3")
        for r in range(4):  # small-loop(four rows)
            for i in range(3):
                var s = 0.0
                for j in range(3):
                    s += inter[r * 9 + i * 3 + j]
                    if i == 2 or j == 2:
                        require(inter[r * 9 + i * 3 + j] == 0.0, "the bias row or column is not 0")
                require(Float32(s) == Float32(c[r * 3 + i]), "an interaction row does not sum to its contribution")
    finally:
        pb_free(m)


def check_predict_refusals() raises:
    var m = _imported(_xgb())
    var failures = Failures()
    failures.ran = 11
    try:
        for which in range(11):  # small-loop(eleven refusals)
            var kw = Kw()
            if which == 0:
                kw.put_bool(String("pred_contribs"), True)
            elif which == 1:
                kw.put_bool(String("pred_interactions"), True)
            elif which == 2:
                # (read with the contributions only; this model stores no covers for them)
                kw.put_bool(String("pred_contribs"), True)
                kw.put_bool(String("approx_contribs"), True)
            elif which == 3:
                kw.put_bool(String("pred_contribs"), True)
                kw.put_bool(String("output_margin"), True)
            elif which == 4:
                kw.put_bool(String("pred_contribs"), True)
                kw.put_bool(String("pred_contrib"), True)
            elif which == 5:
                kw.put_bool(String("pred_contribs"), True)
                kw.put_numbers(String("iteration_range"), fl(1.0, 2.0))
            elif which == 6:
                kw.put_int(String("output_margin"), 1)
            elif which == 7:
                kw.put_bool(String("pred_leaf"), True)
                kw.put_bool(String("output_margin"), True)
            elif which == 8:
                kw.put_numbers(String("iteration_range"), fl(0.0, 3.0))
            elif which == 9:
                kw.put_numbers(String("iteration_range"), fl(1.0, 2.0))
                kw.put_int(String("num_iteration"), 1)
            else:
                kw.put_int(String("start_iteration"), 5)
            try:
                var said = String("")
                try:
                    _ = _predict(m, _x(), 4, 2, kw)
                except error:
                    said = String(error)
                require(said.byte_length() > 0, "answered")
            except error:
                failures.note(String("refusal ") + String(which), error)
    finally:
        pb_free(m)
    failures.raise_if_any(String("ImportedTreeModel predict refusals"))


def check_feature_count() raises:
    var m = _imported(_xgb())
    var lgb = _imported(_lgb())
    try:
        var one: List[Float32] = [0.25, 0.75, 0.0, 0.5]
        require(pb_call_refusal(m, String("predict"), one, 4, 1).byte_length() > 0, "one column answered")
        var four = List[Float32](capacity=16)
        var x = _x()
        for r in range(4):  # small-loop(four rows)
            for k in range(2):
                four.append(x[r * 2])
                four.append(x[r * 2 + 1])
        require(pb_call_refusal(m, String("predict"), four, 4, 4).byte_length() > 0, "four columns answered")
        var nv = Kw()
        nv.put_bool(String("validate_features"), False)
        require(len(_predict(m, four, 4, 4, nv)) == 4, "validate_features False did not take four columns")
        var miss = Kw()
        miss.put_float(String("missing"), 0.0)
        var said = String("")
        try:
            _ = _predict(lgb, _x(), 4, 2, miss)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "LightGBM's missing 0 answered")
    finally:
        pb_free(m)
        pb_free(lgb)


def check_close() raises:
    var m = _imported(_xgb())
    pb_free(m)
    var said = String("")
    try:
        _ = pb_call(m, String("predict"), _x(), 4, 2)
    except error:
        said = String(error)
    require(said.byte_length() > 0, "a freed model answered")


def check_classes_and_names() raises:
    var m = _imported(_xgb())
    var lgb = _imported(_lgb())
    var reg = _imported(_lgb_linear())
    var named = _imported(_xgb().replace('"num_feature":"2"}', '"num_feature":"2"},"feature_names":["u","v"]'))
    try:
        var no_names = pb_attr_refusal(m, String("feature_names"))
        if no_names.byte_length() == 0:
            require(len(pb_attr_texts(m, String("feature_names"))) == 0, "the XGBoost model has feature names")
        require(same_values(pb_attr(m, String("classes_")), fl(0.0, 1.0)), "classes_ is not 0, 1")
        require(pb_attr(m, String("n_classes_"))[0] == 2.0, "n_classes_ is not 2")
        require(same_values(pb_attr(lgb, String("classes_")), fl(0.0, 1.0, 2.0)), "LightGBM classes_")
        require(pb_attr(lgb, String("n_classes_"))[0] == 3.0, "LightGBM n_classes_")
        var ab: List[String] = ["a", "b"]
        require(same_texts(pb_attr_texts(reg, String("feature_names")), ab), "the linear model's feature names")
        var unset = pb_attr_refusal(reg, String("classes_"))
        if unset.byte_length() == 0:
            require(len(pb_attr(reg, String("classes_"))) == 0, "a regressor has classes_")
        var uv: List[String] = ["u", "v"]
        require(same_texts(pb_attr_texts(named, String("feature_names")), uv), "a named XGBoost model's names")
    finally:
        pb_free(m)
        pb_free(lgb)
        pb_free(reg)
        pb_free(named)


def check_lightgbm_linear() raises:
    var m = _imported(_lgb_linear())
    try:
        var x: List[Float32] = [0.25, 1.5, 0.75, 1.5, 0.25, nan[DType.float32]()]
        require(same_values(_predict(m, x, 3, 2, Kw()), fl(4.0, -0.5, 7.0)), "linear trees predict")
        var kw = Kw()
        kw.put_estimator(String("model"), m)
        var said = String("")
        try:
            var e = pb_new(String("TreeExplainer"), kw)
            try:
                _ = pb_call(e, String("shap_values"), x, 3, 2)
            finally:
                pb_free(e)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "an explainer of linear trees answered")
    finally:
        pb_free(m)


# ---- TreeExplainer over GradientBoosting and forests [868]-[879]

def _gx(rows: Int, cols: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=rows * cols)
    for i in range(rows * cols):  # small-loop(fixture cells)
        x.append(Float32((det(i, seed) + 1.0) / 2.0))
    return x^


def _gy(x: List[Float32], rows: Int, cols: Int) -> List[Float32]:
    var y = List[Float32](capacity=rows)
    for i in range(rows):  # small-loop(fixture rows)
        y.append(x[i * cols] * x[i * cols + 1] + x[i * cols + 2])
    return y^


def _head(x: List[Float32], rows: Int, cols: Int) -> List[Float32]:
    var h = List[Float32](capacity=rows * cols)
    for i in range(rows * cols):  # small-loop(the first rows)
        h.append(x[i])
    return h^


def _as_array(x: List[Float32]) -> List[Float64]:
    var a = List[Float64](capacity=len(x))
    for i in range(len(x)):  # small-loop(background cells)
        a.append(Float64(x[i]))
    return a^


def _explainer(model: Int, data: List[Float32], cols: Int) raises -> Int:
    var kw = Kw()
    kw.put_estimator(String("model"), model)
    if len(data) > 0:
        kw.put_array(String("data"), _as_array(data), cols)
    return pb_new(String("TreeExplainer"), kw)


def _additive(e: Int, x: List[Float32], rows: Int, cols: Int, raw: List[Float64], outputs: Int) raises -> List[Float64]:
    """phi summed over features plus the expected value is the raw score (1e-4); phi returned."""
    var phi = f64s(pb_call(e, String("shap_values"), x, rows, cols)[0])
    var ev = pb_attr(e, String("expected_value"))
    require(len(phi) == rows * cols * outputs, "shap_values holds " + String(len(phi)))
    for r in range(rows):  # small-loop(a few rows)
        for o in range(outputs):
            var s = ev[o]
            for f in range(cols):
                s += phi[(r * cols + f) * outputs + o]
            require(abs(s - raw[r * outputs + o]) <= 1e-4, "row " + String(r) + " output " + String(o) + ": "
                    + String(s) + " != " + String(raw[r * outputs + o]))
    return phi^


def _interactions_sum(e: Int, x: List[Float32], rows: Int, cols: Int, phi: List[Float64], outputs: Int,
                      symmetric: Bool) raises:
    var inter = f64s(pb_call(e, String("shap_interaction_values"), x, rows, cols)[0])
    require(len(inter) == rows * cols * cols * outputs, "interactions hold " + String(len(inter)))
    for r in range(rows):  # small-loop(a few rows)
        for i in range(cols):
            for o in range(outputs):
                var s = 0.0
                for j in range(cols):
                    s += inter[((r * cols + i) * cols + j) * outputs + o]
                    if symmetric:
                        require(abs(inter[((r * cols + i) * cols + j) * outputs + o]
                                    - inter[((r * cols + j) * cols + i) * outputs + o]) <= 1e-5, "not symmetric")
                require(abs(s - phi[(r * cols + i) * outputs + o]) <= 1e-4, "an interaction row != its SHAP value")


def _gb(kw: Kw, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> Int:
    var h = pb_new(String("GradientBoosting"), kw)
    try:
        pb_fit(h, x, rows, cols, y)
    except error:
        pb_free(h)
        raise error^
    return h


def _gb_kw(n: Int, depth: Int) -> Kw:
    var kw = Kw()
    kw.put_int(String("n_estimators"), n)
    kw.put_int(String("max_depth"), depth)
    kw.put_int(String("random_state"), 0)
    return kw^


def check_gbdt_symmetric() raises:
    var x = _gx(400, 4, 0)
    var model = _gb(_gb_kw(8, 4), x, 400, 4, _gy(x, 400, 4))
    var e = 0
    try:
        e = _explainer(model, _head(x, 100, 4), 4)
        var q = _head(x, 6, 4)
        require(len(pb_attr(e, String("expected_value"))) == 1, "expected_value is not one value")
        require(pb_attr(e, String("n_outputs_"))[0] == 1.0 and pb_attr(e, String("n_features_in_"))[0] == 4.0, "counts")
        var raw = f64s(pb_call(model, String("predict"), q, 6, 4)[0])
        var phi = _additive(e, q, 6, 4, raw, 1)
        _interactions_sum(e, q, 6, 4, phi, 1, True)
    finally:
        if e != 0:
            pb_free(e)
        pb_free(model)


def check_gbdt_without_data() raises:
    var x = _gx(400, 4, 0)
    var model = _gb(_gb_kw(4, 3), x, 400, 4, _gy(x, 400, 4))
    try:
        var q = _head(x, 6, 4)
        var raw = f64s(pb_call(model, String("predict"), q, 6, 4)[0])
        var bare = _explainer(model, List[Float32](), 4)
        try:
            var phi = _additive(bare, q, 6, 4, raw, 1)
            _interactions_sum(bare, q, 6, 4, phi, 1, True)
            # (the leaf weights the fit kept are its rows': the expected value is the mean of predict over them)
            var all = f64s(pb_call(model, String("predict"), x, 400, 4)[0])
            var mean = 0.0
            for i in range(400):  # small-loop(the fit's rows)
                mean += all[i] / 400.0
            var ev = pb_attr(bare, String("expected_value"))[0]
            require(abs(ev - mean) <= 1e-4, "expected_value " + String(ev) + ", the mean of predict " + String(mean))
        finally:
            pb_free(bare)
    finally:
        pb_free(model)


def check_gbdt_depthwise() raises:
    var x = _gx(400, 4, 1)
    var kw = _gb_kw(6, 4)
    kw.put_text(String("grow_policy"), String("Depthwise"))
    var model = _gb(kw, x, 400, 4, _gy(x, 400, 4))
    try:
        var q = _head(x, 8, 4)
        var raw = f64s(pb_call(model, String("predict"), q, 8, 4)[0])
        var bare = _explainer(model, List[Float32](), 4)
        try:
            _ = _additive(bare, q, 8, 4, raw, 1)
        finally:
            pb_free(bare)
        var with_data = _explainer(model, _head(x, 100, 4), 4)
        try:
            _ = _additive(with_data, q, 8, 4, raw, 1)
        finally:
            pb_free(with_data)
    finally:
        pb_free(model)


def check_gbdt_multiclass() raises:
    var x = _gx(300, 3, 2)
    var c = List[Float32](capacity=300)
    for i in range(300):  # small-loop(300 rows)
        c.append(Float32(min(Int(x[i * 3] * 3.0), 2)))
    var kw = _gb_kw(4, 3)
    kw.put_text(String("loss_function"), String("MultiClass"))
    var model = pb_new(String("GradientBoosting"), kw)
    var e = 0
    try:
        # GradientBoosting is ONE regressor-role class whose loss picks the task (core/schema/gbdt.json role
        # "regressor"): its MultiClass y is the class values as float targets, as Python's fit(X, c) hands them, never
        # labels the core encodes (refused 'not a classifier: its y is not class labels')
        pb_fit(model, x, 300, 3, c)
        e = _explainer(model, _head(x, 80, 3), 3)
        var q = _head(x, 5, 3)
        var form = Kw()  # (predict's own answer for MultiClass is the class)
        form.put_text(String("prediction_type"), String("RawFormulaVal"))
        var raw = f64s(pb_call_kw(model, String("predict"), q, 5, 3, form)[0])
        var k = len(raw) // 5
        require(len(pb_attr(e, String("expected_value"))) == k, "expected_value is not one per output")
        var phi = _additive(e, q, 5, 3, raw, k)
        _interactions_sum(e, q, 5, 3, phi, k, False)
    finally:
        if e != 0:
            pb_free(e)
        pb_free(model)


def check_gbdt_adapters() raises:
    var x = _gx(400, 4, 3)
    var y = _gy(x, 400, 4)
    var sorted_y = y.copy()
    for i in range(len(sorted_y)):  # small-loop(insertion sort of 400 targets)
        var j = i
        while j > 0 and sorted_y[j - 1] > sorted_y[j]:
            var t = sorted_y[j]
            sorted_y[j] = sorted_y[j - 1]
            sorted_y[j - 1] = t
            j -= 1
    var med = (sorted_y[199] + sorted_y[200]) / 2.0
    var labels = List[Float32](capacity=400)
    for i in range(400):  # small-loop(400 rows)
        labels.append(Float32(1.0) if y[i] > med else Float32(0.0))
    var kw = Kw()
    kw.put_int(String("n_estimators"), 6)
    kw.put_int(String("max_depth"), 3)
    kw.put_int(String("random_state"), 0)
    var clf = pb_new(String("GradientBoostingClassifier"), kw)
    var reg = pb_new(String("GradientBoostingRegressor"), kw)
    try:
        pb_fit_labels(clf, x, 400, 4, labels, 1)
        pb_fit(reg, x, 400, 4, y)
        var q = _head(x, 6, 4)
        var ec = _explainer(clf, _head(x, 100, 4), 4)
        try:
            _ = _additive(ec, q, 6, 4, f64s(pb_call(clf, String("decision_function"), q, 6, 4)[0]), 1)
        finally:
            pb_free(ec)
        var er = _explainer(reg, _head(x, 100, 4), 4)
        try:
            _ = _additive(er, q, 6, 4, f64s(pb_call(reg, String("predict"), q, 6, 4)[0]), 1)
        finally:
            pb_free(er)
    finally:
        pb_free(clf)
        pb_free(reg)


def check_gbdt_missing() raises:
    var x = _gx(400, 4, 4)
    var y = _gy(x, 400, 4)
    var xn = x.copy()
    for i in range(0, 1600, 7):  # small-loop(every seventh cell)
        xn[i] = nan[DType.float32]()
    var model = _gb(_gb_kw(6, 4), xn, 400, 4, y)
    try:
        var e = _explainer(model, _head(xn, 100, 4), 4)
        try:
            var q = _head(xn, 10, 4)
            _ = _additive(e, q, 10, 4, f64s(pb_call(model, String("predict"), q, 10, 4)[0]), 1)
        finally:
            pb_free(e)
    finally:
        pb_free(model)
    var clean = _gb(_gb_kw(4, 3), x, 400, 4, y)
    var bad = _head(x, 3, 4)
    bad[1 * 4 + 2] = nan[DType.float32]()
    try:
        var raw = f64s(pb_call(clean, String("predict"), bad, 3, 4)[0])
        var ce = _explainer(clean, _head(x, 100, 4), 4)
        try:
            _ = _additive(ce, bad, 3, 4, raw, 1)
        finally:
            pb_free(ce)
        var bg = bad.copy()
        for i in range(97 * 4):  # small-loop(97 background rows)
            bg.append(x[i])
        var be = _explainer(clean, bg, 4)
        try:
            _ = _additive(be, bad, 3, 4, raw, 1)
        finally:
            pb_free(be)
    finally:
        pb_free(clean)
    var fkw = _gb_kw(4, 3)
    fkw.put_text(String("nan_mode"), String("Forbidden"))
    var forbidden = _gb(fkw, x, 400, 4, y)
    try:
        var fe = _explainer(forbidden, _head(x, 100, 4), 4)
        try:
            require(pb_call_refusal(fe, String("shap_values"), bad, 3, 4).byte_length() > 0, "a NaN query answered")
        finally:
            pb_free(fe)
        var said = String("")
        try:
            var nb = _explainer(forbidden, bad, 4)
            pb_free(nb)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "a NaN background was taken")
    finally:
        pb_free(forbidden)


def check_gbdt_refusals_close() raises:
    var x = _gx(400, 4, 5)
    var unfitted = pb_new0(String("GradientBoosting"))
    try:
        var said = String("")
        try:
            var e0 = _explainer(unfitted, _head(x, 10, 4), 4)
            pb_free(e0)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "an explainer of an unfitted model was made")
    finally:
        pb_free(unfitted)
    var model = _gb(_gb_kw(4, 3), x, 400, 4, _gy(x, 400, 4))
    try:
        var narrow = List[Float32](capacity=30)
        for i in range(10):  # small-loop(ten rows)
            for j in range(3):
                narrow.append(x[i * 4 + j])
        var said = String("")
        try:
            var e1 = _explainer(model, narrow, 3)
            pb_free(e1)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "a 3-column background was taken")
        var e = _explainer(model, _head(x, 50, 4), 4)
        try:
            require(pb_call_refusal(e, String("shap_values"), _head(narrow, 3, 3), 3, 3).byte_length() > 0,
                    "a 3-column query answered")
            _ = pb_call(e, String("close"), List[Float32](), 0, 0)
            require(pb_call_refusal(e, String("shap_values"), _head(x, 3, 4), 3, 4).byte_length() > 0,
                    "shap_values after close answered")
            require(pb_call_refusal(e, String("shap_interaction_values"), _head(x, 3, 4), 3, 4).byte_length() > 0,
                    "shap_interaction_values after close answered")
        finally:
            pb_free(e)
    finally:
        pb_free(model)


def _forest(classifier: Bool) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_estimators"), 3 if classifier else 4)
    kw.put_int(String("max_depth"), 4)
    kw.put_int(String("random_state"), 0)
    if classifier:
        var x = _gx(300, 3, 1)
        var c = List[Float32](capacity=300)
        for i in range(300):  # small-loop(300 rows)
            c.append(Float32(min(Int(x[i * 3] * 3.0), 2)))
        var h = pb_new(String("RandomForestClassifier"), kw)
        pb_fit_labels(h, x, 300, 3, c, 1)
        return h
    var x = _gx(400, 4, 0)
    var h = pb_new(String("RandomForestRegressor"), kw)
    pb_fit(h, x, 400, 4, _gy(x, 400, 4))
    return h


def check_forest_interactions() raises:
    var model = _forest(False)
    var x = _gx(400, 4, 0)
    var e = 0
    try:
        e = _explainer(model, _head(x, 100, 4), 4)
        var q = _head(x, 6, 4)
        var phi = f64s(pb_call(e, String("shap_values"), q, 6, 4)[0])
        _interactions_sum(e, q, 6, 4, phi, 1, True)
        var inter = f64s(pb_call(e, String("shap_interaction_values"), q, 6, 4)[0])
        var pred = f64s(pb_call(model, String("predict"), q, 6, 4)[0])
        var ev = pb_attr(e, String("expected_value"))[0]
        for r in range(6):  # small-loop(six rows)
            var s = ev
            for k in range(16):
                s += inter[r * 16 + k]
            require(abs(s - pred[r]) <= 1e-4, "interactions + ev != predict at row " + String(r))
    finally:
        if e != 0:
            pb_free(e)
        pb_free(model)


def check_forest_classifier_axis() raises:
    var model = _forest(True)
    var x = _gx(300, 3, 1)
    var e = 0
    try:
        e = _explainer(model, _head(x, 80, 3), 3)
        var q = _head(x, 5, 3)
        var phi = f64s(pb_call(e, String("shap_values"), q, 5, 3)[0])
        require(len(phi) == 45, "shap_values is not 5 x 3 x 3")
        _interactions_sum(e, q, 5, 3, phi, 3, False)
    finally:
        if e != 0:
            pb_free(e)
        pb_free(model)


def _weighted_objective_additive(name: String, x: List[Float32], w: List[Float32], q: List[Float32]) raises:
    """A regressor `name` (no bootstrap: a fit over the weighted objective) fitted on the 400 x 4 fixture with the
    row weights `w`: TreeExplainer made over it without data is additive to its predict on the six rows `q`, and so
    is the explainer of its saved and loaded model (the file's n_node_samples member carries the covers)."""
    var kw = Kw()
    kw.put_int(String("max_depth"), 4)
    if name != "DecisionTreeRegressor":
        kw.put_int(String("n_estimators"), 3)
        kw.put_int(String("random_state"), 0)
    var model = pb_new(name, kw)
    try:
        pb_fit_weighted(model, x, 400, 4, _gy(x, 400, 4), w)
        var e = _explainer(model, List[Float32](), 4)
        try:
            _ = _additive(e, q, 6, 4, f64s(pb_call(model, String("predict"), q, 6, 4)[0]), 1)
        finally:
            pb_free(e)
        var loaded = pb_load(pb_save(model))
        try:
            var e_loaded = _explainer(loaded, List[Float32](), 4)
            try:
                _ = _additive(e_loaded, q, 6, 4, f64s(pb_call(loaded, String("predict"), q, 6, 4)[0]), 1)
            finally:
                pb_free(e_loaded)
        finally:
            pb_free(loaded)
    finally:
        pb_free(model)


def _heavy_row_bootstrap(classifier: Bool) raises:
    """A BOOTSTRAP THAT DRAWS ONE HEAVY ROW SEVERAL TIMES: an ExtraTrees forest of 512 stumps, each on 60 draws of 60
    rows, row 0 weighing 1,000,000 and every other row 1. The fit sums a row's fixed-point weight as often as the tree
    drew it, so the weight scale must leave room for the repeats (extratrees/checks/fixed_point.mojo
    `choose_scale_drawn`): at the scale of the distinct rows' total, 1024 a unit weight, three draws of row 0 pass
    int32 and five wrap to a positive word.

    THE ROOTS BY HAND. The scale is the largest power of two at which 60 draws of row 0 stay below 2^30: 60,000,000 s
    <= 1,073,741,823 gives s = 16 (32 fails that and the probability bound both). A tree that drew row 0 k times and
    59 others 60 - k times has the root cover 16 (1,000,000 k + 60 - k) = 960 + 15,999,984 k, exactly, and its two
    children sum to it. The check asks that some tree drew row 0 at least three times: one tree does with
    probability .08, so 512 trees miss it for fewer than one seed in 10^18. The targets are in [0, 2] and the
    codes' shares in [0, 1], so the weighted means are too; and the explainer without data is additive to the
    prediction."""
    var x = _gx(60, 3, 2)
    var w = List[Float32](length=60, fill=Float32(1.0))
    w[0] = Float32(1000000.0)
    var q = _head(x, 6, 3)
    var kw = Kw()
    kw.put_int(String("n_estimators"), 512)
    kw.put_int(String("max_depth"), 1)
    kw.put_int(String("random_state"), 0)
    kw.put_bool(String("bootstrap"), True)
    var outputs = 3 if classifier else 1
    var model = pb_new(String("ExtraTreesClassifier") if classifier else String("ExtraTreesRegressor"), kw)
    try:
        if classifier:
            var codes = List[Int32](capacity=60)
            for i in range(60):  # small-loop(60 rows)
                codes.append(Int32(i % 3))
            pb_fit_codes_weighted(model, x, 60, 3, codes, 3, w)
        else:
            pb_fit_weighted(model, x, 60, 3, _gy(x, 60, 3), w)
        var offsets = pb_attr(model, String("_offsets"))
        var left = pb_attr(model, String("_left_child"))
        var covers = pb_attr(model, String("_n_node_samples"))
        require(len(offsets) == 513 and len(covers) == len(left), "the heavy forest's arrays")
        var most = 0
        for t in range(512):  # small-loop(the trees)
            var root = Int(offsets[t])
            var draws = (Int(covers[root]) - 960) // 15999984
            require(draws >= 0 and draws <= 60 and Int(covers[root]) == 960 + 15999984 * draws,
                    "tree " + String(t) + ": the root cover " + String(Int(covers[root])) + " is no whole number of draws")
            most = max(most, draws)
            var child = Int(left[root])
            if child >= 0:
                require(covers[root + child] >= 0.0 and covers[root + child + 1] >= 0.0
                        and covers[root] == covers[root + child] + covers[root + child + 1],
                        "tree " + String(t) + ": the root cover is not its children's sum")
        require(most >= 3, "no tree drew the heavy row three times: the most is " + String(most))
        var raw = f64s(pb_call(model, String("predict_proba") if classifier else String("predict"), q, 6, 3)[0])
        for i in range(len(raw)):  # small-loop(the answers)
            require(raw[i] >= 0.0 and raw[i] <= (1.0 if classifier else 2.0) + 1e-6,
                    "the heavy forest answers " + String(raw[i]))
        var e = _explainer(model, List[Float32](), 3)
        try:
            _ = _additive(e, q, 6, 3, raw, outputs)
        finally:
            pb_free(e)
    finally:
        pb_free(model)


def _single_leaf_kw(trees: Int) -> Kw:
    """`trees` trees on 8 draws of 8 rows with min_samples_leaf 8: no split is allowed, every tree is its root."""
    var kw = Kw()
    kw.put_int(String("n_estimators"), trees)
    kw.put_int(String("min_samples_leaf"), 8)
    kw.put_int(String("random_state"), 0)
    kw.put_bool(String("bootstrap"), True)
    return kw^


def _heavy_label_bootstrap(name: String, targets: Int) raises:
    """A BOOTSTRAP THAT DRAWS THE ONE LARGE TARGET SEVERAL TIMES, without row weights: 8 rows, y = 2,000,000 at row 0
    and 0 elsewhere (a second target, when asked for, is 1 everywhere), 512 trees of one leaf each.

    BY HAND. A tree that drew row 0 k times predicts k 2,000,000 / 8 = 250,000 k, and 1 for the second target; every
    number is exact in float32 at any power-of-two label scale from 1 up. The scale of the distinct rows' sum is 512
    (1.024e9 units a draw), where three draws pass int32; the drawn total's is 64 (checks/fixed_point.mojo
    `choose_scale_drawn`). One tree draws row 0 three times or more with probability .067, so 512 trees miss it for
    fewer than one seed in 10^15. The forest predicts the trees' mean."""
    var x = _gx(8, 2, 3)
    var y = List[Float32](length=8 * targets, fill=Float32(0.0))
    for i in range(8):  # small-loop(8 rows)
        if targets == 2:
            y[i * 2 + 1] = Float32(1.0)
    y[0] = Float32(2000000.0)
    var model = pb_new(name, _single_leaf_kw(512))
    try:
        if targets == 2:
            pb_fit_y2(model, x, 8, 2, y, 2)
        else:
            pb_fit(model, x, 8, 2, y)
        var leaves = pb_attr(model, String("_leaves"))
        require(len(leaves) == 512 * targets, name + ": " + String(len(leaves)) + " leaf values for 512 single leaves")
        var most = 0
        var total = 0.0
        for t in range(512):  # small-loop(the trees)
            var value = leaves[t * targets]
            require(value >= 0.0 and value <= 2000000.0, name + ": a tree predicts " + String(value))
            var draws = Int(value / 250000.0)
            require(value == 250000.0 * Float64(draws), name + ": a tree predicts " + String(value)
                    + ", no whole number of draws of the large target")
            most = max(most, draws)
            total += value
            if targets == 2:
                require(leaves[t * 2 + 1] == 1.0, name + ": the constant target's leaf is " + String(leaves[t * 2 + 1]))
        require(most >= 3, name + ": no tree drew the large target three times")
        var raw = f64s(pb_call(model, String("predict"), x, 8, 2)[0])
        require(abs(raw[0] - total / 512.0) <= 1e-4 * total / 512.0, name + ": predicts " + String(raw[0])
                + ", its trees' mean is " + String(total / 512.0))
    finally:
        pb_free(model)


def _weight_drawn_large_label() raises:
    """RandomForestRegressor with sample_weight and a bootstrap draws its rows BY WEIGHT: with row 0 weighing 10^12
    against 1, all 8 draws of each of 16 trees are row 0 (the draw is by the weights' quanta: row 0's is
    1,953,124,992, every other row's the floor 1, so another row appears with probability 7 x 128 / 1.95e9, below
    5 10^-7, over the 128 draws),
    whose y is 2,000,000 (the others' 0). Every tree is one leaf and predicts exactly 2,000,000. At the scale of the
    rows' sum, 512, the eight draws wrap int32 for every seed; the drawn total's is 64 (checks/fixed_point.mojo
    `choose_scale_weight_drawn`)."""
    var x = _gx(8, 2, 3)
    var y = List[Float32](length=8, fill=Float32(0.0))
    y[0] = Float32(2000000.0)
    var w = List[Float32](length=8, fill=Float32(1.0))
    w[0] = Float32(1.0e12)
    var model = pb_new(String("RandomForestRegressor"), _single_leaf_kw(16))
    try:
        pb_fit_weighted(model, x, 8, 2, y, w)
        var raw = f64s(pb_call(model, String("predict"), x, 8, 2)[0])
        for i in range(len(raw)):  # small-loop(8 rows)
            require(raw[i] == 2000000.0, "a forest of draws of one row predicts " + String(raw[i]))
    finally:
        pb_free(model)


def _light_rows_quanta() raises:
    """A DRAW BY WEIGHT TAKES LIGHT ROWS AS OFTEN AS THEIR QUANTA SAY: RandomForestRegressor, 2^19 = 524,288 rows, row
    0 weighing 1 with y = 0, every other row weighing 1e-12 with y = 1,000,000; two trees of one leaf (min_samples_leaf
    the row count). The draw's quanta (ensemble/weighted_bootstrap_device.mojo `weight_quantum`) give row 0 2^30 and
    each light row the floor 1, so a draw is a light row with chance 524,287 / (2^30 + 524,287) = 4.9e-4 and a tree's
    524,288 draws take k of them, k about 256 (below 135 with chance under 10^-13). By the weights alone (sum w |y| =
    0.52) the scale was 16, at which 135 light draws already pass int32 (135 x 1.6e7 = 2.16e9); with the quanta it is
    1 (checks/fixed_point.mojo `choose_scale_weight_drawn`).

    BY HAND. A tree's leaf is k 1,000,000 / 524,288 = k 1.9073486328125, exact in float32 for any k up to 1,000; a
    wrapped sum gives k - m 268.435456 draws, no whole number."""
    var n = 524288
    var x = _gx(n, 2, 5)
    var y = List[Float32](length=n, fill=Float32(1000000.0))
    var w = List[Float32](length=n, fill=Float32(1.0e-12))
    y[0] = Float32(0.0)
    w[0] = Float32(1.0)
    var kw = Kw()
    kw.put_int(String("n_estimators"), 2)
    kw.put_int(String("min_samples_leaf"), n)
    kw.put_int(String("random_state"), 0)
    kw.put_bool(String("bootstrap"), True)
    var model = pb_new(String("RandomForestRegressor"), kw^)
    try:
        pb_fit_weighted(model, x, n, 2, y, w)
        var leaves = pb_attr(model, String("_leaves"))
        require(len(leaves) == 2, "the light-rows forest has " + String(len(leaves)) + " leaf values for 2 leaves")
        for t in range(2):  # small-loop(the trees)
            var draws = Int(leaves[t] / 1.9073486328125 + 0.5)
            require(leaves[t] == 1.9073486328125 * Float64(draws), "a tree of light draws predicts "
                    + String(leaves[t]) + ", no whole number of draws")
            require(draws >= 135, "a tree drew " + String(draws) + " light rows; the quanta give about 256")
    finally:
        pb_free(model)


def check_large_label_bootstrap() raises:
    _light_rows_quanta()
    _heavy_label_bootstrap(String("RandomForestRegressor"), 1)
    _heavy_label_bootstrap(String("RandomForestRegressor"), 2)
    _heavy_label_bootstrap(String("ExtraTreesRegressor"), 1)
    _heavy_label_bootstrap(String("ExtraTreesRegressor"), 2)
    _weight_drawn_large_label()


def _adaboost_round_additive() raises:
    """The SECOND tree of an AdaBoostClassifier (a stump fitted on the first round's reweighted rows, estimators_[1])
    holds the summed round weights as its covers: TreeExplainer made over it without data is additive to its
    predict_proba."""
    var x = _gx(300, 3, 1)
    var codes = List[Int32](capacity=300)
    for i in range(300):  # small-loop(300 rows)
        codes.append(Int32(min(Int(x[i * 3] * 3.0), 2)))
    var kw = Kw()
    kw.put_int(String("n_estimators"), 3)
    kw.put_int(String("random_state"), 0)
    var ada = pb_new(String("AdaBoostClassifier"), kw)
    try:
        pb_fit_codes(ada, x, 300, 3, codes, 3)
        var tree = pb_attr_state(ada, String("estimators_"), 1)
        try:
            var q = _head(x, 5, 3)
            var e = _explainer(tree, List[Float32](), 3)
            try:
                _ = _additive(e, q, 5, 3, f64s(pb_call(tree, String("predict_proba"), q, 5, 3)[0]), 3)
            finally:
                pb_free(e)
        finally:
            pb_free(tree)
    finally:
        pb_free(ada)


def _stump_refusal(counts: List[Float64]) -> String:
    """The refusal words of the stump RandomForestRegressor.from_arrays made with `counts`, "" when it was made."""
    try:
        pb_free(_stump_forest(counts))
    except error:
        return String(error)
    return String("")


def _stump_forest(counts: List[Float64]) raises -> Int:
    """RandomForestRegressor.from_arrays (was HostForest) of one stump (x0 <= 0.5 predicts 1.0, else 2.0; three
    features); `counts` the optional n_node_samples, empty: not given."""
    var offsets: List[Float64] = [0.0, 3.0]
    var colid: List[Float64] = [0.0, 0.0, 0.0]
    var quesval: List[Float64] = [0.5, 0.0, 0.0]
    var left_child: List[Float64] = [1.0, -1.0, -1.0]
    var leaves: List[Float64] = [1.5, 1.0, 2.0]
    var hkw = Kw()
    hkw.put_array(String("offsets"), offsets^, 0)
    hkw.put_array(String("colid"), colid^, 0)
    hkw.put_array(String("quesval"), quesval^, 0)
    hkw.put_array(String("left_child"), left_child^, 0)
    hkw.put_array(String("leaves"), leaves^, 0)
    hkw.put_int(String("n_features"), 3)
    hkw.put_int(String("n_trees"), 1)
    hkw.put_int(String("num_outputs"), 1)
    if len(counts) > 0:
        hkw.put_array(String("n_node_samples"), counts.copy(), 0)
    return pb_new(String("RandomForestRegressor.from_arrays"), hkw)


def check_forest_refusals_close() raises:
    var model = _forest(False)
    var x = _gx(400, 4, 0)
    try:
        var e = _explainer(model, _head(x, 100, 4), 4)
        try:
            var narrow = List[Float32](length=9, fill=Float32(0.5))
            require(pb_call_refusal(e, String("shap_interaction_values"), narrow, 3, 3).byte_length() > 0,
                    "a 3-column query answered")
            _ = pb_call(e, String("close"), List[Float32](), 0, 0)
            require(pb_call_refusal(e, String("shap_interaction_values"), _head(x, 3, 4), 3, 4).byte_length() > 0,
                    "after close answered")
        finally:
            pb_free(e)
        # Without data (shap's path-dependent form, 2026-12-15): an unweighted fit keeps each node's training row
        # count, so the explainer is made from the model alone and is additive (phi + expected_value = predict)
        var q = _head(x, 6, 4)
        var pred = f64s(pb_call(model, String("predict"), q, 6, 4)[0])
        var bare = _explainer(model, List[Float32](), 4)
        try:
            _ = _additive(bare, q, 6, 4, pred, 1)
        finally:
            pb_free(bare)
        # the model file carries the counts (member n_node_samples): the loaded model explains without data too
        var loaded = pb_load(pb_save(model))
        try:
            var bare_loaded = _explainer(loaded, List[Float32](), 4)
            try:
                _ = _additive(bare_loaded, q, 6, 4, f64s(pb_call(loaded, String("predict"), q, 6, 4)[0]), 1)
            finally:
                pb_free(bare_loaded)
        finally:
            pb_free(loaded)
    finally:
        pb_free(model)
    # A fit with sample_weight keeps its covers (2026-12-16; such a fit kept no counts and the explainer without data
    # was refused in words). A BOOTSTRAP forest draws its rows by weight and fits the drawn rows by count: its covers
    # are the draws' row counts, and the explainer is additive
    var w = List[Float32](capacity=400)
    for i in range(400):  # small-loop(400 rows)
        w.append(Float32(1 + i % 3))
    var q_w = _head(x, 6, 4)
    var kw = Kw()
    kw.put_int(String("n_estimators"), 4)
    kw.put_int(String("max_depth"), 4)
    kw.put_int(String("random_state"), 0)
    var weighted = pb_new(String("RandomForestRegressor"), kw)
    try:
        pb_fit_weighted(weighted, x, 400, 4, _gy(x, 400, 4), w)
        var e_w = _explainer(weighted, List[Float32](), 4)
        try:
            _ = _additive(e_w, q_w, 6, 4, f64s(pb_call(weighted, String("predict"), q_w, 6, 4)[0]), 1)
        finally:
            pb_free(e_w)
    finally:
        pb_free(weighted)
    # THE WEIGHTED OBJECTIVE (no bootstrap: a decision tree, an ExtraTrees forest): the covers are each node's summed
    # row weights in the fit's weight units (the leaf pass's integer totals folded up the tree), a split's children
    # summing to it, so the explainer without data is additive; the model file carries them (n_node_samples)
    _weighted_objective_additive(String("DecisionTreeRegressor"), x, w, q_w)
    _weighted_objective_additive(String("ExtraTreesRegressor"), x, w, q_w)
    _heavy_row_bootstrap(False)
    _heavy_row_bootstrap(True)
    _adaboost_round_additive()
    # a weighted CLASSIFIER (the weighted class tallies' total a leaf): additive per class against predict_proba
    var xc = _gx(300, 3, 1)
    var codes = List[Int32](capacity=300)
    var wc = List[Float32](capacity=300)
    for i in range(300):  # small-loop(300 rows)
        codes.append(Int32(min(Int(xc[i * 3] * 3.0), 2)))
        wc.append(Float32(1 + i % 2))
    var ckw = Kw()
    ckw.put_int(String("max_depth"), 3)
    var weighted_clf = pb_new(String("DecisionTreeClassifier"), ckw)
    try:
        pb_fit_codes_weighted(weighted_clf, xc, 300, 3, codes, 3, wc)
        var qc = _head(xc, 5, 3)
        var e_c = _explainer(weighted_clf, List[Float32](), 3)
        try:
            _ = _additive(e_c, qc, 5, 3, f64s(pb_call(weighted_clf, String("predict_proba"), qc, 5, 3)[0]), 3)
        finally:
            pb_free(e_c)
    finally:
        pb_free(weighted_clf)
    # ALL WEIGHTS EQUAL give the unweighted answer: every cover is its row count times one constant (the weight in
    # the fit's fixed-point units, a power of two for the weight 2) and the values read covers only as ratios; the
    # weighted fit's split gains are the unweighted ones scaled by powers of two, so it grows the same tree
    var tkw = Kw()
    tkw.put_int(String("max_depth"), 4)
    var plain = pb_new(String("DecisionTreeRegressor"), tkw)
    var even = pb_new(String("DecisionTreeRegressor"), tkw)
    try:
        var twos = List[Float32](length=400, fill=Float32(2.0))
        pb_fit(plain, x, 400, 4, _gy(x, 400, 4))
        pb_fit_weighted(even, x, 400, 4, _gy(x, 400, 4), twos)
        var e_plain = _explainer(plain, List[Float32](), 4)
        var e_even = 0
        try:
            e_even = _explainer(even, List[Float32](), 4)
            var phi_plain = f64s(pb_call(e_plain, String("shap_values"), q_w, 6, 4)[0])
            var phi_even = f64s(pb_call(e_even, String("shap_values"), q_w, 6, 4)[0])
            require(all_close(phi_even, phi_plain, 1e-5), "equal weights: shap_values " + shown(phi_even)
                    + " differ from the unweighted fit's " + shown(phi_plain))
            var ev_plain = pb_attr(e_plain, String("expected_value"))
            var ev_even = pb_attr(e_even, String("expected_value"))
            require(all_close(ev_even, ev_plain, 1e-5), "equal weights: expected_value " + shown(ev_even)
                    + " differs from the unweighted fit's " + shown(ev_plain))
        finally:
            pb_free(e_plain)
            if e_even != 0:
                pb_free(e_even)
    finally:
        pb_free(plain)
        pb_free(even)
    # RandomForestRegressor.from_arrays (was HostForest; loaded by core/archive_load_state.mojo `archive_load_state`,
    # the tail a model file goes through; the stump of capi/tests/member_cases_csmoke_c.json host_forest_attributes_random_forest):
    # without the optional n_node_samples it holds no counts and the explainer without data is refused in words that
    # name the argument; with them (4, 1, 3) the explainer reads them as its covers: expected_value
    # (1 x 1.0 + 3 x 2.0) / 4 = 1.75, and a row's value for x0 (the one split) is its prediction minus that
    var bare_forest = _stump_forest(List[Float64]())
    try:
        var said = String("")
        try:
            var e_a = _explainer(bare_forest, List[Float32](), 3)
            pb_free(e_a)
        except error:
            said = String(error)
        var what = String("made")
        if said.byte_length() > 0:
            what = said
        require(has_words(said, String(_NO_COUNTS)) and has_words(said, String(_NO_COUNTS_ARGUMENT)),
                "an explainer without data of a forest with no counts: " + what)
    finally:
        pb_free(bare_forest)
    var stump_counts: List[Float64] = [4.0, 1.0, 3.0]
    var counted_forest = _stump_forest(stump_counts)
    try:
        var e_n = _explainer(counted_forest, List[Float32](), 3)
        try:
            var two_rows: List[Float32] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            var phi_n = f64s(pb_call(e_n, String("shap_values"), two_rows, 2, 3)[0])
            require(all_close(phi_n, fl(-0.75, 0.0, 0.0, 0.25, 0.0, 0.0), 1e-6), "the stump's values " + shown(phi_n))
            var ev_n = pb_attr(e_n, String("expected_value"))
            require(len(ev_n) == 1 and abs(ev_n[0] - 1.75) <= 1e-6, "the stump's expected value " + shown(ev_n))
        finally:
            pb_free(e_n)
    finally:
        pb_free(counted_forest)
    # counts the explainer could not answer rightly from are refused at the construction: a split node that is not its
    # children's sum, a value that is no whole number, a negative one, one value too few
    var unsummed: List[Float64] = [5.0, 1.0, 3.0]
    var fractional: List[Float64] = [4.0, 1.5, 2.5]
    var negative: List[Float64] = [4.0, -1.0, 5.0]
    var short: List[Float64] = [4.0, 1.0]
    var said_unsummed = _stump_refusal(unsummed)
    require(has_words(said_unsummed, "node 0 holds 5 but its two children hold 1 and 3"),
            "a node that is not its children's sum: " + said_unsummed)
    var said_fractional = _stump_refusal(fractional)
    require(has_words(said_fractional, "must hold whole numbers from 0"), "a fractional count: " + said_fractional)
    var said_negative = _stump_refusal(negative)
    require(has_words(said_negative, "must hold whole numbers from 0"), "a negative count: " + said_negative)
    var said_short = _stump_refusal(short)
    require(has_words(said_short, "must hold one value per node (3), got 2"), "two counts for three nodes: " + said_short)


def check_imported_background() raises:
    var bare_text = _xgb_covers5().replace(',"sum_hessian":[4E0,2E0,2E0,1E0,1E0]', "")
    var m = _imported(bare_text)
    var freed = False
    try:
        var said = String("")
        try:
            var e0 = _explainer(m, List[Float32](), 2)
            pb_free(e0)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "no covers and no data: an explainer was made")
        var bg: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
        var e = _explainer(m, bg, 2)
        try:
            var row: List[Float32] = [0.0, 0.0]
            var inter = f64s(pb_call(e, String("shap_interaction_values"), row, 1, 2)[0])
            require(all_close(inter, fl(-1.25, -0.125, -0.125, -0.25), 1e-6), "the hand matrix " + shown(inter))
            var wide = List[Float32](length=12, fill=Float32(0.0))
            var said1 = String("")
            try:
                var e3 = _explainer(m, wide, 3)
                pb_free(e3)
            except error:
                said1 = String(error)
            require(said1.byte_length() > 0, "a 3-column background was taken")
            var q3 = List[Float32](length=6, fill=Float32(0.0))
            require(pb_call_refusal(e, String("shap_interaction_values"), q3, 2, 3).byte_length() > 0,
                    "a 3-column query answered")
            # The explainer holds its OWN fitted copy of the model (xtrees/explain_member.mojo THE MODEL), so freeing
            # the caller's handle leaves it whole: it answers the same bytes from its copy and never reads the freed
            # state (the old package's close() freed one shared state, so its explainer refused)
            var before = f64s(pb_call(e, String("shap_values"), _x2(), 4, 2)[0])
            pb_free(m)
            freed = True
            require(same_values(f64s(pb_call(e, String("shap_values"), _x2(), 4, 2)[0]), before),
                    "the explainer's answer moved when the caller's model was freed")
        finally:
            pb_free(e)
        var said2 = String("")
        try:
            var again = _explainer(m, bg, 2)
            pb_free(again)
        except error:
            said2 = String(error)
        require(said2.byte_length() > 0, "an explainer of a freed model was made")
    finally:
        if not freed:
            pb_free(m)


def check_imported_lightgbm() raises:
    var m = _imported(_lgb_covers())
    var e = 0
    try:
        e = _explainer(m, List[Float32](), 2)
        var ev = pb_attr(e, String("expected_value"))
        require(len(ev) == 3, "expected_value is not 3 long")
        var inter = f64s(pb_call(e, String("shap_interaction_values"), _x2(), 4, 2)[0])
        require(len(inter) == 48, "interactions are not 4 x 2 x 2 x 3")
        var raw = _predict(m, _x2(), 4, 2, _flag(String("raw_score")))
        for r in range(4):  # small-loop(four rows)
            for o in range(3):
                var s = ev[o]
                for k in range(4):
                    s += inter[(r * 4 + k) * 3 + o]
                require(abs(s - raw[r * 3 + o]) <= 1e-5, "interactions + ev != raw at row " + String(r))
    finally:
        if e != 0:
            pb_free(e)
        pb_free(m)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        "xgboost_predict", "lightgbm_multiclass", "device_cpu_matches", "construction_refusals", "contributions",
        "predict_refusals", "feature_count", "close", "classes_and_names", "lightgbm_linear", "gbdt_symmetric",
        "gbdt_without_data", "gbdt_depthwise", "gbdt_multiclass", "gbdt_adapters", "gbdt_missing",
        "gbdt_refusals_close", "forest_interactions", "forest_classifier_axis", "forest_refusals_close",
        "imported_background", "imported_lightgbm",
    ]
    failures.ran = len(names)
    for k in range(len(names)):  # small-loop(22 checks)
        try:
            if k == 0:
                check_xgboost_predict()
            elif k == 1:
                check_lightgbm_multiclass()
            elif k == 2:
                check_device_cpu_matches()
            elif k == 3:
                check_construction_refusals()
            elif k == 4:
                check_contributions()
            elif k == 5:
                check_predict_refusals()
            elif k == 6:
                check_feature_count()
            elif k == 7:
                check_close()
            elif k == 8:
                check_classes_and_names()
            elif k == 9:
                check_lightgbm_linear()
            elif k == 10:
                check_gbdt_symmetric()
            elif k == 11:
                check_gbdt_without_data()
            elif k == 12:
                check_gbdt_depthwise()
            elif k == 13:
                check_gbdt_multiclass()
            elif k == 14:
                check_gbdt_adapters()
            elif k == 15:
                check_gbdt_missing()
            elif k == 16:
                check_gbdt_refusals_close()
            elif k == 17:
                check_forest_interactions()
            elif k == 18:
                check_forest_classifier_axis()
            elif k == 19:
                check_forest_refusals_close()
            elif k == 20:
                check_imported_background()
            else:
                check_imported_lightgbm()
        except error:
            failures.note(names[k], error)
    failures.raise_if_any(String("parity_b trees"))


def test_xgboost_predict() raises:
    check_xgboost_predict()


def test_lightgbm_multiclass() raises:
    check_lightgbm_multiclass()


def test_device_cpu_matches() raises:
    check_device_cpu_matches()


def test_construction_refusals() raises:
    check_construction_refusals()


def test_contributions() raises:
    check_contributions()


def test_predict_refusals() raises:
    check_predict_refusals()


def test_feature_count() raises:
    check_feature_count()


def test_close() raises:
    check_close()


def test_classes_and_names() raises:
    check_classes_and_names()


def test_lightgbm_linear() raises:
    check_lightgbm_linear()


def test_gbdt_symmetric() raises:
    check_gbdt_symmetric()


def test_gbdt_without_data() raises:
    check_gbdt_without_data()


def test_gbdt_depthwise() raises:
    check_gbdt_depthwise()


def test_gbdt_multiclass() raises:
    check_gbdt_multiclass()


def test_gbdt_adapters() raises:
    check_gbdt_adapters()


def test_gbdt_missing() raises:
    check_gbdt_missing()


def test_gbdt_refusals_close() raises:
    check_gbdt_refusals_close()


def test_forest_interactions() raises:
    check_forest_interactions()


def test_forest_classifier_axis() raises:
    check_forest_classifier_axis()


def test_forest_refusals_close() raises:
    check_forest_refusals_close()


def test_large_label_bootstrap() raises:
    check_large_label_bootstrap()


def test_imported_background() raises:
    check_imported_background()


def test_imported_lightgbm() raises:
    check_imported_lightgbm()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
