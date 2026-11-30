# SPDX-License-Identifier: Apache-2.0
"""The public boundary of imported tree models (lane gbdt-import-1, 2026-11-29): `mojolearn.ImportedTreeModel`.
Admission of the model text, the file and the predict words, the refusals, returned objects, their shapes and
dtypes. No XGBoost or LightGBM is imported: the models are written out here. The numerical cases live in
checks/native_tests/xtrees_tree_import_check.mojo. NOT RUN by the lane (lanes do not run tests)."""
import numpy as np
import pytest

import mojolearn as ml

XGB = ('{"learner":{"learner_model_param":{"base_score":"5E-1","num_class":"0","num_feature":"2"},'
       '"objective":{"name":"binary:logistic"},"gradient_booster":{"name":"gbtree","model":{'
       '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"2"},"tree_info":[0,0],"trees":['
       '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[0,0,0],'
       '"split_conditions":[5E-1,1E0,-1E0],"default_left":[1,0,0],"split_type":[0,0,0]},'
       '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[1,0,0],'
       '"split_conditions":[0E0,2.5E-1,-2.5E-1],"default_left":[0,0,0],"split_type":[0,0,0]}]}}},'
       '"version":[2,0,3]}')

LGB = """tree
version=v4
num_class=3
num_tree_per_iteration=3
max_feature_idx=1
objective=multiclass num_class:3

Tree=0
num_leaves=2
num_cat=0
split_feature=0
threshold=0.5
decision_type=2
left_child=-1
right_child=-2
leaf_value=0.5 -0.5
is_linear=0
shrinkage=1

Tree=1
num_leaves=1
num_cat=0
leaf_value=0.25
is_linear=0
shrinkage=1

Tree=2
num_leaves=1
num_cat=0
leaf_value=-0.25
is_linear=0
shrinkage=1

end of trees
"""

X = np.array([[0.25, -1.0], [0.75, 1.0], [np.nan, 0.0], [0.5, np.nan]], np.float32)


def test_xgboost_shapes_types_and_attributes():
    m = ml.ImportedTreeModel(model_str=XGB)
    assert m.format_ == "xgboost"
    assert m.objective_ == "binary:logistic"
    assert (m.n_features_in_, m.n_outputs_, m.n_trees_, m.n_iterations_) == (2, 1, 2, 2)
    p = np.asarray(m.predict(X))
    assert p.shape == (4,) and p.dtype == np.float32
    assert np.all((p > 0) & (p < 1))
    margin = np.asarray(m.predict(X, output_margin=True))
    np.testing.assert_array_equal(margin, np.float32([1.25, -1.25, 0.75, -1.25]))
    np.testing.assert_array_equal(np.asarray(m.predict(X, raw_score=True)), margin)
    leaf = np.asarray(m.predict(X, pred_leaf=True))
    assert leaf.shape == (4, 2) and leaf.dtype == np.int32
    np.testing.assert_array_equal(leaf, np.int32([[1, 1], [2, 2], [1, 2], [2, 2]]))
    np.testing.assert_array_equal(np.asarray(m.predict(X, output_margin=True, iteration_range=(0, 1))),
                                  np.float32([1.0, -1.0, 1.0, -1.0]))
    assert np.asarray(m.predict(X, strict_shape=True)).shape == (4, 1)
    # missing=-1.0: row 0's x1 is missing, so tree 1 takes its default (right)
    np.testing.assert_array_equal(np.asarray(m.predict(X[:1], output_margin=True, missing=-1.0)), np.float32([0.75]))


def test_lightgbm_multiclass(tmp_path):
    path = tmp_path / "model.txt"
    path.write_text(LGB)
    m = ml.ImportedTreeModel(str(path))
    assert m.format_ == "lightgbm" and m.n_outputs_ == 3 and m.n_iterations_ == 1
    p = np.asarray(m.predict(X))
    assert p.shape == (4, 3) and p.dtype == np.float32
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-6)
    raw = np.asarray(m.predict(X, raw_score=True))
    # 0.5 <= 0.5 goes left; NaN with missing type none reads 0 (left)
    np.testing.assert_array_equal(raw[:, 0], np.float32([0.5, -0.5, 0.5, 0.5]))
    np.testing.assert_array_equal(np.asarray(m.predict(X, raw_score=True, start_iteration=0, num_iteration=1)), raw)
    assert np.asarray(m.predict(X, pred_leaf=True)).shape == (4, 3)


def test_device_cpu_matches_default():
    a = np.asarray(ml.ImportedTreeModel(model_str=XGB).predict(X))
    b = np.asarray(ml.ImportedTreeModel(model_str=XGB, device="cpu").predict(X))
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("kwargs, error", [
    (dict(), TypeError),
    (dict(model_str=XGB, model_file="x.json"), TypeError),
    (dict(model_str=XGB.encode()), TypeError),
    (dict(model_str=XGB, format="ubjson"), ValueError),
    (dict(model_str="not a model"), ValueError),
    (dict(model_str=XGB.replace("gbtree\",\"model", "gblinear\",\"model")), NotImplementedError),
    # a linear tree without its leaf models (lane gbdt-gaps-1: linear trees are read)
    (dict(model_str=LGB.replace("is_linear=0", "is_linear=1", 1)), ValueError),
    (dict(model_str=XGB, device="tpu"), ValueError),
])
def test_construction_refusals(kwargs, error):
    with pytest.raises(error):
        ml.ImportedTreeModel(**kwargs)


def test_contributions_layouts():
    # lane api-gaps-tab: XGBoost's pred_contribs / pred_interactions layout (bias last), LightGBM's pred_contrib.
    # Covers [4, 2, 2] (sum_hessian): each tree's expected value is 0 and base_score 0.5 is margin 0, so the bias
    # is 0 and each row's contributions are its two leaves.
    m = ml.ImportedTreeModel(model_str=XGB_COVERS)
    c = np.asarray(m.predict(X, pred_contribs=True))
    assert c.shape == (4, 3) and c.dtype == np.float32
    np.testing.assert_array_equal(c, np.float32([[1, 0.25, 0], [-1, -0.25, 0], [1, -0.25, 0], [-1, -0.25, 0]]))
    np.testing.assert_array_equal(c.sum(axis=1), np.asarray(m.predict(X, output_margin=True)))
    assert np.asarray(m.predict(X, pred_contribs=True, strict_shape=True)).shape == (4, 1, 3)
    np.testing.assert_array_equal(np.asarray(m.predict(X, pred_contrib=True)), c)
    inter = np.asarray(m.predict(X, pred_interactions=True))
    assert inter.shape == (4, 3, 3)
    np.testing.assert_array_equal(inter.sum(axis=2), c)
    assert np.all(inter[:, 2, :] == 0) and np.all(inter[:, :, 2] == 0)


XGB_COVERS = XGB.replace('"split_type":[0,0,0]}', '"split_type":[0,0,0],"sum_hessian":[4E0,2E0,2E0]}')


@pytest.mark.parametrize("kwargs, error", [
    (dict(pred_contribs=True), NotImplementedError),  # XGB stores no sum_hessian: no covers
    (dict(pred_interactions=True), NotImplementedError),
    (dict(approx_contribs=True), NotImplementedError),
    (dict(pred_contribs=True, output_margin=True), ValueError),
    (dict(pred_contribs=True, pred_contrib=True), ValueError),
    (dict(training=True), NotImplementedError),
    (dict(output_margin=1), TypeError),
    (dict(pred_leaf=True, output_margin=True), ValueError),
    (dict(iteration_range=(0, 3)), ValueError),
    (dict(iteration_range=(1, 2), num_iteration=1), ValueError),
    (dict(start_iteration=5), ValueError),
])
def test_predict_refusals(kwargs, error):
    m = ml.ImportedTreeModel(model_str=XGB)
    with pytest.raises(error):
        m.predict(X, **kwargs)


def test_feature_count_and_lightgbm_missing():
    m = ml.ImportedTreeModel(model_str=XGB)
    with pytest.raises(ValueError):
        m.predict(X[:, :1])
    with pytest.raises(ValueError):
        m.predict(np.hstack([X, X]))
    assert np.asarray(m.predict(np.hstack([X, X]), validate_features=False)).shape == (4,)
    lgb = ml.ImportedTreeModel(model_str=LGB)
    with pytest.raises(ValueError):
        lgb.predict(X, missing=0.0)


def test_close():
    m = ml.ImportedTreeModel(model_str=XGB)
    m.close()
    with pytest.raises(RuntimeError):
        m.predict(X)


# lane gbdt-gaps-1: the attributes users of the source libraries read, and LightGBM linear trees

LGB_LINEAR = """tree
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

end of trees
"""


def test_classes_and_feature_names():
    m = ml.ImportedTreeModel(model_str=XGB)
    assert m.feature_names is None
    np.testing.assert_array_equal(m.classes_, np.arange(2))
    assert np.asarray(m.classes_).dtype == np.int64 and m.n_classes_ == 2  # an Array (NUMPY_FREE_CONTRACT.md)
    lgb = ml.ImportedTreeModel(model_str=LGB)
    np.testing.assert_array_equal(lgb.classes_, np.arange(3))
    assert lgb.n_classes_ == 3
    reg = ml.ImportedTreeModel(model_str=LGB_LINEAR)
    assert reg.feature_names == ["a", "b"]
    assert not hasattr(reg, "classes_") and not hasattr(reg, "n_classes_")
    named = ml.ImportedTreeModel(model_str=XGB.replace('"num_feature":"2"}', '"num_feature":"2"},"feature_names":["u","v"]', 1))
    assert named.feature_names == ["u", "v"]


def test_lightgbm_linear_trees_and_their_explainer_refusal():
    m = ml.ImportedTreeModel(model_str=LGB_LINEAR)
    x = np.array([[0.25, 1.5], [0.75, 1.5], [0.25, np.nan]], np.float32)
    # leaf 0: 1 + 2 x1, leaf 1: the constant -0.5, a NaN x1 in leaf 0: its leaf value 7
    np.testing.assert_array_equal(np.asarray(m.predict(x)), np.float32([4.0, -0.5, 7.0]))
    with pytest.raises(NotImplementedError):
        ml.TreeExplainer(m).shap_values(x)
