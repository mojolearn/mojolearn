# SPDX-License-Identifier: Apache-2.0
"""SHAP interaction values and TreeExplainer over forests and imported models at the Python boundary: what the old
package's bindings/mojolearn/tests/test_trees_shap_interactions.py (last at e8b04101e1^) checked there and no current
file did (audit parity-tests E, chunk 8): `TreeExplainer.shap_interaction_values`, `TreeExplainer(ImportedTreeModel,
data=None | rows)`, admission, refusals, close(), shapes and dtypes, and the additivity the values promise. The models
are written out here (no XGBoost, LightGBM or shap). The hand values (-1.375, -0.375; [[-1.25, -0.125], [-0.125,
-0.25]]; expected value 2.75) are the native check src/checks/native_tests/xtrees_shap_interactions_check.mojo; this
file asserts the same literals through the boundary. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


# x0 < 0.5 ? (x1 < 0.5 ? 1 : 2) : 4, with the hessian sums XGBoost stores (data=None uses them)
XGB_COVERS = ('{"learner":{"learner_model_param":{"base_score":"0E0","num_class":"0","num_feature":"2"},'
              '"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{'
              '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"tree_info":[0],"trees":['
              '{"default_left":[0,0,0,0,0],"left_children":[1,3,-1,-1,-1],"right_children":[2,4,-1,-1,-1],'
              '"split_indices":[0,1,0,0,0],"split_conditions":[5E-1,5E-1,4E0,1E0,2E0],"split_type":[0,0,0,0,0],'
              '"sum_hessian":[4E0,2E0,2E0,1E0,1E0]}]}}},"version":[2,0,3]}')
# the same tree without covers: data=None is refused
XGB_BARE = XGB_COVERS.replace(',"sum_hessian":[4E0,2E0,2E0,1E0,1E0]', "")

LGB_COVERS = """tree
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
leaf_count=3 5
internal_count=8
is_linear=0
shrinkage=1

Tree=1
num_leaves=2
num_cat=0
split_feature=1
threshold=0
decision_type=2
left_child=-1
right_child=-2
leaf_value=0.25 -0.75
leaf_count=4 4
internal_count=8
is_linear=0
shrinkage=1

Tree=2
num_leaves=1
num_cat=0
leaf_value=-0.25
leaf_count=8
is_linear=0
shrinkage=1

end of trees
"""

X2 = np.array([[0.0, 0.0], [1.0, 1.0], [0.25, 0.75], [np.nan, 0.0]], np.float32)


def _forest():
    rng = np.random.default_rng(0)
    X = rng.random((400, 4), dtype=np.float32)
    y = (X[:, 0] * X[:, 1] + X[:, 2]).astype(np.float32)
    return X, ml.RandomForestRegressor(n_estimators=4, max_depth=4, random_state=0).fit(X, y)


def test_forest_shapes_dtype_and_additivity():
    X, model = _forest()
    e = ml.TreeExplainer(model, X[:100])
    inter = np.asarray(e.shap_interaction_values(X[:6]))
    phi = np.asarray(e.shap_values(X[:6]))
    assert inter.shape == (6, 4, 4) and inter.dtype == np.float32
    np.testing.assert_allclose(inter.sum(axis=2), phi, atol=1e-4)
    np.testing.assert_allclose(inter, inter.transpose(0, 2, 1), atol=1e-5)
    pred = np.asarray(model.predict(X[:6]), dtype=np.float64)
    np.testing.assert_allclose(inter.sum(axis=(1, 2)) + e.expected_value, pred, atol=1e-4)


def test_classifier_has_an_output_axis():
    rng = np.random.default_rng(1)
    X = rng.random((300, 3), dtype=np.float32)
    y = (X[:, 0] * 3).astype(np.int64)
    model = ml.RandomForestClassifier(n_estimators=3, max_depth=4, random_state=0).fit(X, y)
    e = ml.TreeExplainer(model, X[:80])
    inter = np.asarray(e.shap_interaction_values(X[:5]))
    assert inter.shape == (5, 3, 3, 3)
    np.testing.assert_allclose(inter.sum(axis=2), np.asarray(e.shap_values(X[:5])), atol=1e-4)


def test_refusals_and_close():
    X, model = _forest()
    e = ml.TreeExplainer(model, X[:100])
    with pytest.raises(ValueError):
        e.shap_interaction_values(X[:3, :3])
    e.close()
    with pytest.raises(RuntimeError):
        e.shap_interaction_values(X[:3])
    with pytest.raises(NotImplementedError):
        ml.TreeExplainer(model)  # a mojolearn forest stores no covers: data is required, as before


def test_imported_xgboost_file_covers():
    m = ml.ImportedTreeModel(model_str=XGB_COVERS)
    e = ml.TreeExplainer(m)
    assert isinstance(e.expected_value, float) and abs(e.expected_value - 2.75) < 1e-6
    phi = np.asarray(e.shap_values(X2))
    inter = np.asarray(e.shap_interaction_values(X2))
    assert phi.shape == (4, 2) and inter.shape == (4, 2, 2) and inter.dtype == np.float32
    np.testing.assert_allclose(phi[0], [-1.375, -0.375], atol=1e-6)
    np.testing.assert_allclose(inter[0], [[-1.25, -0.125], [-0.125, -0.25]], atol=1e-6)
    margin = np.asarray(m.predict(X2, output_margin=True), dtype=np.float64)
    np.testing.assert_allclose(inter.sum(axis=(1, 2)) + e.expected_value, margin, atol=1e-5)
    np.testing.assert_allclose(inter.sum(axis=2), phi, atol=1e-5)


def test_imported_background_and_refusals():
    m = ml.ImportedTreeModel(model_str=XGB_BARE)
    with pytest.raises(NotImplementedError):
        ml.TreeExplainer(m)  # no covers in the file and no data
    bg = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
    e = ml.TreeExplainer(m, bg)
    np.testing.assert_allclose(np.asarray(e.shap_interaction_values(X2[:1]))[0], [[-1.25, -0.125], [-0.125, -0.25]],
                               atol=1e-6)
    with pytest.raises(ValueError):
        ml.TreeExplainer(m, np.zeros((4, 3), np.float32))
    with pytest.raises(ValueError):
        e.shap_interaction_values(np.zeros((2, 3), np.float32))
    m.close()
    with pytest.raises(Exception):
        e.shap_values(X2)  # the model's native state is gone: refused, never read
    with pytest.raises(RuntimeError):
        ml.TreeExplainer(m, bg)


def test_imported_lightgbm_multiclass():
    m = ml.ImportedTreeModel(model_str=LGB_COVERS)
    e = ml.TreeExplainer(m)
    ev = np.asarray(e.expected_value)
    assert ev.shape == (3,)
    inter = np.asarray(e.shap_interaction_values(X2))
    assert inter.shape == (4, 2, 2, 3) and inter.dtype == np.float32
    raw = np.asarray(m.predict(X2, raw_score=True), dtype=np.float64)
    np.testing.assert_allclose(inter.sum(axis=(1, 2)) + ev, raw, atol=1e-5)
