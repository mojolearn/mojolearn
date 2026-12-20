# SPDX-License-Identifier: Apache-2.0
"""Python boundary tests: CatBoost / XGBoost / LightGBM parameter names on the
gradient-boosting classes of the shipped adapter (`mojolearn_capi`; the core maps
the other libraries' names, gbdt/gbdt_schema.mojo).

Construction and set_params only; nothing here fits a model.
"""
import pytest

# ------------------------------------------------------------ the classes

mojolearn = pytest.importorskip("mojolearn_capi")

# lane w520-s4 (2026-12-20): only GradientBoosting takes the other libraries' names (core/schema/gbdt.json kwargs_names,
# core/gbdt_names.mojo gbdt_schema_names). GradientBoostingClassifier / GradientBoostingRegressor take scikit-learn's
# parameters, which have no other spellings (test_scikit_learn_classes_take_scikit_learn_names below).
ALL = (mojolearn.GradientBoosting,)
SKLEARN = (mojolearn.GradientBoostingClassifier, mojolearn.GradientBoostingRegressor)

# (Deleted: test_every_canonical_name_is_a_parameter read the old package's name table,
# bindings/mojolearn/_boosting_param_names.py; the table is the core's now, gbdt/gbdt_schema.mojo.)


@pytest.mark.parametrize("cls", ALL)
def test_signature_and_get_params_report_canonical_names(cls):
    params = cls().get_params()
    assert "iterations" not in params and "aliases" not in params
    assert "n_estimators" in params


@pytest.mark.parametrize("cls", ALL)
def test_constructor_stores_under_the_canonical_name(cls):
    model = cls(iterations=50, eta=0.1, depth=4, reg_lambda=2.0, random_seed=7)
    params = model.get_params()
    assert params["n_estimators"] == 50
    assert params["learning_rate"] == 0.1
    assert params["max_depth"] == 4
    assert params["l2_leaf_reg"] == 2.0
    assert params["random_state"] == 7


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("name", ["num_boost_round", "num_trees", "n_iter", "num_iterations"])
def test_other_tree_count_names(cls, name):
    assert cls(**{name: 30}).get_params()["n_estimators"] == 30


@pytest.mark.parametrize("cls", ALL)
def test_python_keyword_name_is_accepted_through_a_dict(cls):
    assert cls(**{"lambda": 4.0}).get_params()["l2_leaf_reg"] == 4.0


@pytest.mark.parametrize("cls", ALL)
def test_two_names_same_value_is_accepted(cls):
    assert cls(n_estimators=40, iterations=40).get_params()["n_estimators"] == 40
    assert cls(iterations=40, num_trees=40).get_params()["n_estimators"] == 40


@pytest.mark.parametrize("cls", ALL)
def test_two_names_different_values_is_refused(cls):
    with pytest.raises(ValueError, match="n_estimators was given twice"):
        cls(n_estimators=40, iterations=50)
    with pytest.raises(ValueError, match="given twice"):
        cls(iterations=40, num_trees=50)


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("name,alternative", [
    ("max_bin", "border_count"), ("early_stopping_rounds", "od_wait"), ("gamma", "min_split_gain"),
    ("colsample_bylevel", "feature_fraction"), ("min_child_samples", "min_data_in_leaf"),
    ("task_type", "device"), ("boosting", "boosting_type"),
])
def test_different_meaning_is_refused_with_its_alternative(cls, name, alternative):
    with pytest.raises(ValueError, match=alternative):
        cls(**{name: 1})


@pytest.mark.parametrize("cls", ALL)
def test_unknown_name_is_still_a_type_error(cls):
    with pytest.raises(TypeError, match="not_a_parameter"):
        cls(not_a_parameter=1)


@pytest.mark.parametrize("cls", ALL)
def test_set_params_takes_other_names(cls):
    model = cls().set_params(iterations=60, depth=5)
    params = model.get_params()
    assert params["n_estimators"] == 60 and params["max_depth"] == 5


@pytest.mark.parametrize("cls", ALL)
def test_set_params_refuses_different_meaning_and_conflict(cls):
    with pytest.raises(ValueError, match="border_count"):
        cls().set_params(max_bin=32)
    with pytest.raises(ValueError, match="given twice"):
        cls().set_params(n_estimators=10, iterations=20)


@pytest.mark.parametrize("cls", ALL)
def test_set_params_unknown_name_keeps_its_error(cls):
    with pytest.raises(ValueError, match="not_a_parameter"):
        cls().set_params(not_a_parameter=1)


def test_gradient_boosting_only_names():
    model = mojolearn.GradientBoosting(loss_function="Logloss", categorical_feature=[0])
    params = model.get_params()
    assert params["loss"] == "Logloss" and list(params["cat_features"]) == [0]
    for cls in (mojolearn.GradientBoostingClassifier, mojolearn.GradientBoostingRegressor):
        with pytest.raises(TypeError, match="loss_function"):
            cls(loss_function="Logloss")


def test_gradient_boosting_positional_conflict_rule():
    # A canonical value equal to its default yields to the other name; any
    # other canonical value with a different other-name value is refused.
    assert mojolearn.GradientBoosting(max_depth=6, depth=8).get_params()["max_depth"] == 8
    with pytest.raises(ValueError, match="max_depth was given twice"):
        mojolearn.GradientBoosting(max_depth=4, depth=8)


@pytest.mark.parametrize("cls", ALL)
def test_clone_round_trips_canonical_names(cls):
    base = pytest.importorskip("sklearn.base")
    model = cls(iterations=25, eta=0.2)
    copy = base.clone(model)
    assert copy.get_params()["n_estimators"] == 25
    assert copy.get_params()["learning_rate"] == 0.2


@pytest.mark.parametrize("cls", SKLEARN)
def test_scikit_learn_classes_take_scikit_learn_names(cls):
    # lane w520-s4: scikit-learn 1.9.1's parameters and defaults (sklearn/ensemble/_gb.py); the CatBoost names and their
    # aliases are GradientBoosting's, never a second spelling here
    params = cls().get_params()
    for name, value in (("learning_rate", 0.1), ("n_estimators", 100), ("subsample", 1.0), ("criterion", "deprecated"),
                        ("min_samples_split", 2), ("min_samples_leaf", 1), ("min_weight_fraction_leaf", 0.0),
                        ("max_depth", 3), ("min_impurity_decrease", 0.0), ("init", None), ("random_state", None),
                        ("max_features", None), ("verbose", 0), ("max_leaf_nodes", None), ("warm_start", False),
                        ("validation_fraction", 0.1), ("n_iter_no_change", None), ("tol", 1e-4),
                        ("ccp_alpha", 0.0)):
        assert params[name] == value, name
    for gone in ("l2_leaf_reg", "border_count", "bootstrap_type", "od_type", "grow_policy", "feature_fraction"):
        assert gone not in params
    with pytest.raises(TypeError, match="iterations"):
        cls(iterations=50)


@pytest.mark.parametrize("cls", (mojolearn.HistGradientBoostingClassifier, mojolearn.HistGradientBoostingRegressor))
def test_hist_gradient_boosting_takes_scikit_learn_names(cls):
    # lane w520-s4a: scikit-learn 1.9.1's HistGradientBoosting parameters and defaults
    # (sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py), on the GBDT kernels' best-first growth
    params = cls().get_params()
    for name, value in (("learning_rate", 0.1), ("max_iter", 100), ("max_leaf_nodes", 31), ("max_depth", None),
                        ("min_samples_leaf", 20), ("l2_regularization", 0.0), ("max_features", 1.0), ("max_bins", 255),
                        ("categorical_features", "from_dtype"), ("monotonic_cst", None), ("interaction_cst", None),
                        ("warm_start", False), ("early_stopping", "auto"), ("scoring", "loss"),
                        ("validation_fraction", 0.1), ("n_iter_no_change", 10), ("tol", 1e-7), ("verbose", 0),
                        ("random_state", None)):
        assert params[name] == value, name
    assert params["loss"] == ("log_loss" if cls is mojolearn.HistGradientBoostingClassifier else "squared_error")
    for gone in ("n_estimators", "l2_leaf_reg", "border_count", "grow_policy"):
        assert gone not in params
