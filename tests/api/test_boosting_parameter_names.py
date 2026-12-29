# SPDX-License-Identifier: Apache-2.0
"""Python boundary tests: CatBoost / XGBoost / LightGBM parameter names on the
gradient-boosting classes of the shipped adapter (`mojolearn_capi`; the core maps
the other libraries' names, gbdt/gbdt_schema.mojo).

Construction and set_params only; nothing here fits a model.
"""
import pytest

# ------------------------------------------------------------ the classes

mojolearn = pytest.importorskip("mojolearn_capi")

# Only GradientBoosting takes other names: its schema rows declare them (core/schema/gbdt.json "aliases" and
# "refused_names"), core/member_param_aliases.mojo resolves them. GradientBoostingClassifier / GradientBoostingRegressor take scikit-learn's
# parameters, which have no other spellings (test_scikit_learn_classes_take_scikit_learn_names below).
ALL = (mojolearn.GradientBoosting,)
SKLEARN = (mojolearn.GradientBoostingClassifier, mojolearn.GradientBoostingRegressor)

# (Deleted: test_every_canonical_name_is_a_parameter read the old package's name table,
# bindings/mojolearn/_boosting_param_names.py; the table is the core's now, gbdt/gbdt_schema.mojo.)


@pytest.mark.parametrize("cls", ALL)
def test_signature_and_get_params_report_canonical_names(cls):
    params = cls().get_params()
    assert "n_estimators" not in params and "aliases" not in params
    for name in ("iterations", "learning_rate", "depth", "l2_leaf_reg", "rsm", "loss_function", "random_seed"):
        assert name in params
    for gone in ("loss", "loss_alpha", "loss_q", "loss_delta", "loss_variance_power", "loss_border", "max_depth",
                 "random_state", "min_child_hessian", "objective"):
        assert gone not in params


@pytest.mark.parametrize("cls", ALL)
def test_positional_order_is_catboost_s(cls):
    params = cls(50, 0.1, 4, 2.0).get_params()
    assert (params["iterations"], params["learning_rate"], params["depth"], params["l2_leaf_reg"]) == (50, 0.1, 4, 2.0)
    with pytest.raises(TypeError):
        cls(50, 0.1, 4, 2.0, "RMSE")


@pytest.mark.parametrize("cls", ALL)
def test_constructor_stores_under_the_canonical_name(cls):
    model = cls(n_estimators=50, eta=0.1, max_depth=4, reg_lambda=2.0, random_state=7, objective="Logloss")
    params = model.get_params()
    assert params["iterations"] == 50
    assert params["learning_rate"] == 0.1
    assert params["depth"] == 4
    assert params["l2_leaf_reg"] == 2.0
    assert params["random_seed"] == 7
    assert params["loss_function"] == "Logloss"


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("name", ["num_boost_round", "n_estimators", "num_trees", "n_iter", "num_iterations"])
def test_other_tree_count_names(cls, name):
    assert cls(**{name: 30}).get_params()["iterations"] == 30


@pytest.mark.parametrize("cls", ALL)
def test_python_keyword_name_is_accepted_through_a_dict(cls):
    assert cls(**{"lambda": 4.0}).get_params()["l2_leaf_reg"] == 4.0


@pytest.mark.parametrize("cls", ALL)
def test_two_names_of_one_parameter_are_refused(cls):
    # (the constructor sends its own parameters first, then the other names)
    with pytest.raises(ValueError, match="iterations was given twice, as iterations and n_estimators"):
        cls(n_estimators=40, iterations=50)
    with pytest.raises(ValueError, match="iterations was given twice, as num_trees and n_estimators"):
        cls(num_trees=40, n_estimators=40)


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("name,alternative", [
    ("max_bin", "border_count"), ("early_stopping_rounds", "od_wait"), ("gamma", "min_split_gain"),
    ("min_samples_leaf", "min_data_in_leaf"), ("task_type", "device"), ("boosting", "boosting_type"),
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
    model = cls().set_params(n_estimators=60, max_depth=5)
    params = model.get_params()
    assert params["iterations"] == 60 and params["depth"] == 5


@pytest.mark.parametrize("cls", ALL)
def test_set_params_refuses_different_meaning_and_conflict(cls):
    with pytest.raises(ValueError, match="border_count"):
        cls().set_params(max_bin=32)
    with pytest.raises(ValueError, match="given twice"):
        cls().set_params(n_estimators=10, iterations=20)
    with pytest.raises(ValueError, match="given twice"):  # (set_params sends no defaults: 1000 is a second value too)
        cls().set_params(n_estimators=10, iterations=1000)


@pytest.mark.parametrize("cls", ALL)
def test_set_params_unknown_name_keeps_its_error(cls):
    with pytest.raises(ValueError, match="not_a_parameter"):
        cls().set_params(not_a_parameter=1)


def test_gradient_boosting_only_names():
    model = mojolearn.GradientBoosting(loss_function="Logloss", categorical_feature=[0])
    params = model.get_params()
    assert params["loss_function"] == "Logloss" and list(params["cat_features"]) == [0]
    for cls in (mojolearn.GradientBoostingClassifier, mojolearn.GradientBoostingRegressor):
        with pytest.raises(TypeError, match="loss_function"):
            cls(loss_function="Logloss")


def test_a_canonical_default_yields_to_the_other_name():
    # An adapter may send every parameter: the canonical name at its default is not a second value.
    assert mojolearn.GradientBoosting(iterations=1000, n_estimators=8).get_params()["iterations"] == 8
    with pytest.raises(ValueError, match="depth was given twice"):
        mojolearn.GradientBoosting(depth=4, max_depth=8)


def test_rsm_is_taken_under_every_grow_policy_searcher_and_boosting_type():
    # lanes w1074, w1074b: rsm below 1 draws features at each split selection: each leaf of a Depthwise or Lossguide
    # tree, each level of a symmetric one (CatBoost's default grow policy, which an unset grow_policy keeps)
    assert mojolearn.GradientBoosting(colsample_bylevel=0.5).get_params()["rsm"] == 0.5
    assert mojolearn.GradientBoosting(rsm=1.0).get_params()["rsm"] == 1.0
    for extra in (
        {"grow_policy": "SymmetricTree"},
        {"grow_policy": "Depthwise"},
        {"grow_policy": "Lossguide"},
        {"use_pointwise_searcher": True},
        {"boosting_type": "Ordered"},
        {"loss_function": "MultiClass"},
    ):
        assert mojolearn.GradientBoosting(rsm=0.5, **extra).get_params()["rsm"] == 0.5
    # lane w1074c: with feature combinations too (a level draws among its own candidates); the pair was refused
    model = mojolearn.GradientBoosting(rsm=0.5, cat_features=[0], max_ctr_complexity=2)
    assert model.get_params()["max_ctr_complexity"] == 2


def test_monotone_constraints_method_takes_lightgbm_s_three_words():
    # lane w1074: 'intermediate' and 'advanced' are served; a method with no constraints is read by nothing.
    # lane w1074c: the default is None (the word not given keeps the search a monotone fit always ran); 'basic'
    # is a word given like the two others
    assert mojolearn.GradientBoosting().get_params()["monotone_constraints_method"] is None
    model = mojolearn.GradientBoosting(monotone_constraints=[1, 0], mc_method="advanced")
    assert model.get_params()["monotone_constraints_method"] == "advanced"
    named = mojolearn.GradientBoosting(monotone_constraints=[1, 0], monotone_constraints_method="basic")
    assert named.get_params()["monotone_constraints_method"] == "basic"
    with pytest.raises(ValueError, match="read only with monotone_constraints"):
        mojolearn.GradientBoosting(monotone_constraints_method="intermediate")
    with pytest.raises(ValueError, match="read only with monotone_constraints"):
        mojolearn.GradientBoosting(monotone_constraints_method="basic")
    with pytest.raises(ValueError, match="must be 'basic', 'intermediate' or 'advanced'"):
        mojolearn.GradientBoosting(monotone_constraints=[1, 0], monotone_constraints_method="exact")


@pytest.mark.parametrize("cls", ALL)
def test_clone_round_trips_canonical_names(cls):
    base = pytest.importorskip("sklearn.base")
    model = cls(iterations=25, eta=0.2)
    copy = base.clone(model)
    assert copy.get_params()["iterations"] == 25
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
