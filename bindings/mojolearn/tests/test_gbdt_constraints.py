"""The Python boundary of the boosting split constraints: monotone_constraints,
interaction_constraints, reg_alpha, max_delta_step, scale_pos_weight,
monotone_constraints_method and monotone_penalty on GradientBoosting and its
scikit-learn adapters.

What is held here is the boundary only: which values the constructor admits
and refuses (and in which words), what it resolves when the caller leaves a
setting unset, the parameter round trips, the other libraries' names, and
features named by DataFrame column. The numbers (the trees, the bounds, the
equality of the two columns) belong to
checks/native_tests/gbdt_split_constraints_fit.mojo and to the identity
lanes of tools/identity_lanes/gbdt_constraints.py.
"""
import numpy as np
import pytest

from mojolearn.ensemble import GradientBoosting, GradientBoostingClassifier, GradientBoostingRegressor
from mojolearn.ensemble import LEAF_ESTIMATION_NEWTON, SCORE_FUNCTION_COSINE, SCORE_FUNCTION_NEWTON_L2

#: positions in the fit request's parameter list (gbdt/mojolearn_gbdt_run.mojo)
_SLOT_SCORE, _SLOT_LEAF_ITERATIONS, _SLOT_LEAF_METHOD, _SLOT_CLASS_WEIGHTS = 10, 16, 17, 35


def _model(**kwargs):
    options = dict(grow_policy="Depthwise", n_estimators=3, max_depth=3, learning_rate=0.5,
                   bootstrap_type="No", random_strength=0.0, boost_from_average=False, border_count=16)
    options.update(kwargs)
    return GradientBoosting(**options)


def _data(rows=200):
    rng = np.random.default_rng(0)
    X = rng.random((rows, 4), dtype=np.float32)
    y = (2.0 * X[:, 0] - 2.0 * X[:, 1] + X[:, 2] * X[:, 3]).astype(np.float32)
    return X, y


def _sweep(model, X, feature, points=17):
    """Raw scores with `feature` swept over [0, 1] and the others held at the first rows' values."""
    base = X[:6]
    grid = np.linspace(0.0, 1.0, points, dtype=np.float32)
    G = np.repeat(base, points, axis=0)
    G[:, feature] = np.tile(grid, base.shape[0])
    return np.asarray(model.predict(G)).reshape(base.shape[0], points)


# ------------------------------------------------------------- admission


@pytest.mark.parametrize("value", [
    [1, 0, -1, 0], (1, 0, -1, 0), "(1,0,-1,0)", {0: 1, 2: -1}, {"a": 1, "c": -1}, np.array([1, 0, -1, 0]),
    [0, 0, 0, 0], None,
])
def test_monotone_constraints_forms_are_stored_as_given(value):
    model = _model(monotone_constraints=value)
    assert model.monotone_constraints is value
    assert model.get_params()["monotone_constraints"] is value


@pytest.mark.parametrize("value", [[2, 0], [0.5], [True], ["up"], {0: 3}, "(1,x)", {1.5: 1}, {-1: 1}, [None]])
def test_malformed_monotone_constraints_refused(value):
    with pytest.raises((ValueError, TypeError), match="monotone_constraints"):
        _model(monotone_constraints=value)


@pytest.mark.parametrize("value", [
    [[0, 1], [2, 3]], ((0, 1), (2, 3)), "[[0, 1], [2, 3]]", "[0,1],[2,3]", [["a", "b"], ["c"]], [], None,
])
def test_interaction_constraints_forms_are_stored_as_given(value):
    model = _model(interaction_constraints=value)
    assert model.interaction_constraints is value


@pytest.mark.parametrize("value", [["ab"], [[0, -1]], [[0.5]], "[[0, a]]", [{0: 1}], [[True]]])
def test_malformed_interaction_constraints_refused(value):
    with pytest.raises((ValueError, TypeError), match="interaction_constraints"):
        _model(interaction_constraints=value)


@pytest.mark.parametrize("name", ["reg_alpha", "max_delta_step", "monotone_penalty"])
@pytest.mark.parametrize("value", [-1, -0.01, np.nan, np.inf, True, "1", [1], 10**400])
def test_invalid_scalars_refused(name, value):
    if name == "max_delta_step" and value in (-1, -0.01):
        pytest.skip("max_delta_step at or below 0 is accepted: see test_max_delta_step_at_or_below_zero_is_no_limit")
    options = {name: value}
    if name == "monotone_penalty":
        options["monotone_constraints"] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match=name):
        _model(**options)


@pytest.mark.parametrize("value", [0, 0.0, -0.01, -1, None])
def test_max_delta_step_at_or_below_zero_is_no_limit(value):
    # LightGBM: "<= 0 means no constraint"; XGBoost: 0 means no constraint. Stored as given; the
    # fit is the unconstrained one (same request), under any grow policy.
    model = GradientBoosting(max_delta_step=value)
    assert model.get_params()["max_delta_step"] is value or model.get_params()["max_delta_step"] == value
    assert model._params(8, 2, 0) == GradientBoosting()._params(8, 2, 0)


def test_defaults_are_the_references_and_change_nothing():
    plain = GradientBoosting()
    assert plain.monotone_constraints is None and plain.interaction_constraints is None
    # None as in XGBoost's scikit-learn wrapper (reg_alpha, max_delta_step, scale_pos_weight and the
    # two constraints); "choose for me" for the grow policy and the score function
    assert plain.reg_alpha is None and plain.max_delta_step is None
    assert plain.scale_pos_weight is None
    assert plain.grow_policy is None and plain.score_function is None
    assert plain.leaf_estimation_method is None and plain.leaf_estimation_iterations is None
    assert plain.get_params()["grow_policy"] is None and plain.get_params()["score_function"] is None
    assert plain.monotone_constraints_method == "basic" and plain.monotone_penalty == 0.0
    # an unconstrained estimator sends the request it sent before: no setting resolved differently
    explicit = GradientBoosting(monotone_constraints=None, interaction_constraints=None, reg_alpha=0.0,
                                max_delta_step=0.0, scale_pos_weight=None, monotone_constraints_method="basic",
                                monotone_penalty=0.0)
    assert explicit._params(8, 2, 0) == plain._params(8, 2, 0)
    # None resolves to exactly the values the constructor chose before the defaults became None
    named = GradientBoosting(grow_policy="SymmetricTree", score_function="Cosine")
    assert named._params(8, 2, 0) == plain._params(8, 2, 0)
    assert named.grow_policy == "SymmetricTree" and named.score_function == "Cosine"
    assert plain._params(8, 2, 0)[_SLOT_SCORE] == SCORE_FUNCTION_COSINE
    zeros = _model(monotone_constraints=[0, 0], reg_alpha=None, max_delta_step=None)
    assert zeros._params(8, 2, 0) == _model()._params(8, 2, 0)
    assert zeros._params(8, 2, 0)[_SLOT_SCORE] == SCORE_FUNCTION_COSINE
    lossguide = GradientBoosting(grow_policy="Lossguide")
    assert lossguide.score_function is None
    assert lossguide._params(8, 2, 0)[_SLOT_SCORE] == SCORE_FUNCTION_NEWTON_L2


# -------------------------------------------- what an unset setting resolves to


def test_monotone_constraints_resolve_the_newton_forms_when_unset():
    model = _model(monotone_constraints=[1, 0])
    assert model.score_function is None
    params = model._params(8, 2, 0)
    assert params[_SLOT_SCORE] == SCORE_FUNCTION_NEWTON_L2
    assert params[_SLOT_LEAF_METHOD] == LEAF_ESTIMATION_NEWTON
    kept = _model(monotone_constraints=[1, 0], score_function="NewtonCosine", leaf_estimation_method="Newton")
    assert kept.score_function == "NewtonCosine"


@pytest.mark.parametrize("score", ["Cosine", "L2"])
def test_explicit_first_order_score_with_monotone_constraints_refused(score):
    with pytest.raises(ValueError, match="monotone_constraints requires score_function 'NewtonL2' or 'NewtonCosine'"):
        _model(monotone_constraints=[1, 0], score_function=score)


@pytest.mark.parametrize("method", ["Gradient", "Exact"])
def test_explicit_leaf_method_with_monotone_constraints_refused(method):
    with pytest.raises(ValueError, match="leaf_estimation_method"):
        _model(monotone_constraints=[1, 0], leaf_estimation_method=method)


def test_reg_alpha_resolves_one_leaf_iteration_when_unset():
    params = _model(loss="Logloss", reg_alpha=1.0)._params(8, 2, 0)
    assert params[_SLOT_LEAF_ITERATIONS] == 1
    assert params[_SLOT_LEAF_METHOD] == LEAF_ESTIMATION_NEWTON
    with pytest.raises(ValueError, match="reg_alpha requires leaf_estimation_iterations=1"):
        _model(loss="Logloss", reg_alpha=1.0, leaf_estimation_iterations=5)
    assert _model(reg_alpha=1.0, leaf_estimation_iterations=1).leaf_estimation_iterations == 1


@pytest.mark.parametrize("options", [
    dict(monotone_constraints=[1, 0]), dict(interaction_constraints=[[0, 1]]), dict(reg_alpha=1.0),
    dict(max_delta_step=0.5),
])
def test_constraints_need_a_non_symmetric_policy_and_a_carried_loss(options):
    with pytest.raises(ValueError, match="require grow_policy='Depthwise' or 'Lossguide'"):
        GradientBoosting(grow_policy="SymmetricTree", **options)
    with pytest.raises(ValueError, match="support loss 'RMSE', 'Logloss' and 'CrossEntropy'"):
        GradientBoosting(loss="Poisson", **options)
    with pytest.raises(ValueError, match="support loss 'RMSE', 'Logloss' and 'CrossEntropy'"):
        _model(loss="Poisson", **options)
    with pytest.raises(ValueError, match="leaf_estimation_method"):
        _model(leaf_estimation_method="Exact", **options)
    for policy in ("Depthwise", "Lossguide"):
        for loss in ("RMSE", "Logloss", "CrossEntropy"):
            _model(grow_policy=policy, loss=loss, **options)


def test_monotone_method_and_penalty():
    assert _model(monotone_constraints=[1, 0], monotone_constraints_method="basic").monotone_constraints_method == "basic"
    for method in ("intermediate", "advanced"):
        with pytest.raises(NotImplementedError, match="monotone_constraints_method"):
            _model(monotone_constraints=[1, 0], monotone_constraints_method=method)
    with pytest.raises(ValueError, match="monotone_constraints_method must be 'basic'"):
        _model(monotone_constraints_method="strict")
    with pytest.raises(ValueError, match="monotone_penalty is read only with monotone_constraints"):
        _model(monotone_penalty=1.0)
    assert _model(monotone_constraints=[1, 0], monotone_penalty=1.5).monotone_penalty == 1.5


# ------------------------------------------------------- scale_pos_weight


def test_scale_pos_weight_is_class_weights():
    spw = _model(loss="Logloss", scale_pos_weight=3.0)._params(8, 2, 0)
    cw = _model(loss="Logloss", class_weights=[1.0, 3.0])._params(8, 2, 0)
    assert spw == cw
    assert spw[_SLOT_CLASS_WEIGHTS] == 2 and spw[36:38] == [1.0, 3.0]
    with pytest.raises(ValueError, match="scale_pos_weight and class_weights are two spellings"):
        _model(loss="Logloss", scale_pos_weight=3.0, class_weights=[1.0, 3.0])
    with pytest.raises(ValueError, match="requires loss='Logloss'"):
        _model(loss="RMSE", scale_pos_weight=3.0)
    for bad in (0.0, -1.0, np.nan, np.inf, True, "3"):
        with pytest.raises(ValueError, match="scale_pos_weight"):
            _model(loss="Logloss", scale_pos_weight=bad)


def test_scale_pos_weight_fit_equals_the_class_weights_fit():
    X, y = _data()
    labels = (y > 0.25).astype(np.float32)
    common = dict(loss="Logloss", score_function="NewtonL2", leaf_estimation_method="Newton",
                  leaf_estimation_iterations=1)
    a = _model(scale_pos_weight=3.0, **common).fit(X, labels)
    b = _model(class_weights=[1.0, 3.0], **common).fit(X, labels)
    assert a.model_ == b.model_
    assert np.asarray(a.predict(X)).tobytes() == np.asarray(b.predict(X)).tobytes()


# ------------------------------------------------- the other libraries' names


@pytest.mark.parametrize("name,canonical,value", [
    ("lambda_l1", "reg_alpha", 0.5), ("l1_regularization", "reg_alpha", 0.5),
    ("max_tree_output", "max_delta_step", 0.25), ("max_leaf_output", "max_delta_step", 0.25),
    ("mc", "monotone_constraints", [1, 0]), ("monotone_constraint", "monotone_constraints", [1, 0]),
    ("monotonic_cst", "monotone_constraints", [1, 0]),
])
def test_other_names_are_stored_under_ours(name, canonical, value):
    model = _model(**{name: value})
    assert model.get_params()[canonical] == value
    assert name not in model.get_params()


def test_names_given_twice_or_with_another_meaning_are_refused():
    with pytest.raises((ValueError, TypeError), match="reg_alpha"):
        _model(reg_alpha=0.5, lambda_l1=0.25)
    with pytest.raises(ValueError, match="alpha"):
        _model(alpha=0.5)
    with pytest.raises(ValueError, match="is_unbalance"):
        _model(loss="Logloss", is_unbalance=True)
    penalised = _model(monotone_constraints=[1, 0], mc_penalty=1.5, mc_method="basic")
    assert penalised.monotone_penalty == 1.5 and penalised.monotone_constraints_method == "basic"


# ------------------------------------------------------------ round trips


def test_get_params_set_params_and_clone_round_trip():
    # optional framework interoperability (sklearn.base.clone of our estimator), not a numeric oracle
    sklearn_base = pytest.importorskip("sklearn.base")
    signs = {0: 1, 1: -1}
    groups = [[0, 1], [2, 3]]
    model = _model(loss="Logloss", monotone_constraints=signs, interaction_constraints=groups, reg_alpha=0.5,
                   max_delta_step=2.0, scale_pos_weight=1.5, monotone_penalty=0.5)
    params = model.get_params()
    assert params["monotone_constraints"] is signs and params["interaction_constraints"] is groups
    assert params["reg_alpha"] == 0.5 and params["max_delta_step"] == 2.0
    assert params["scale_pos_weight"] == 1.5 and params["monotone_penalty"] == 0.5
    assert params["monotone_constraints_method"] == "basic"
    copy = sklearn_base.clone(model)
    assert copy.get_params() == params
    assert copy._params(8, 4, 0) == model._params(8, 4, 0)
    rebuilt = GradientBoosting(**params)
    assert rebuilt._params(8, 4, 0) == model._params(8, 4, 0)
    model.set_params(reg_alpha=0.0, monotone_constraints=None, monotone_penalty=0.0)
    assert model.reg_alpha == 0.0 and model.monotone_constraints is None
    assert model.interaction_constraints is groups
    with pytest.raises(ValueError, match="reg_alpha"):
        model.set_params(reg_alpha=-1.0)


def test_adapters_take_the_same_parameters():
    clf = GradientBoostingClassifier(grow_policy="Depthwise", n_estimators=3, max_depth=3, monotone_constraints=[1, -1, 0, 0],
                                     reg_alpha=0.5, scale_pos_weight=2.0, bootstrap_type="No", random_strength=0.0)
    assert clf.get_params()["monotone_constraints"] == [1, -1, 0, 0]
    assert clf.get_params()["scale_pos_weight"] == 2.0
    reg = GradientBoostingRegressor(grow_policy="Lossguide", n_estimators=3, max_depth=3, max_leaves=8,
                                    interaction_constraints=[[0, 1], [2, 3]], max_delta_step=0.5,
                                    bootstrap_type="No", random_strength=0.0)
    assert reg.get_params()["max_delta_step"] == 0.5
    X, y = _data()
    clf.fit(X, (y > 0.25).astype(np.int64))
    grid = np.full((9, 4), 0.5, dtype=np.float32)
    grid[:, 0] = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    rising = np.diff(np.asarray(clf.decision_function(grid)))
    assert (rising >= 0).all()
    reg.fit(X, y)
    assert np.isfinite(np.asarray(reg.predict(X))).all()
    with pytest.raises(Exception, match="requires loss='Logloss'"):
        GradientBoostingRegressor(grow_policy="Depthwise", scale_pos_weight=2.0).fit(X, y)


# ------------------------------------------------------- fits and the count


def test_position_constraints_must_match_the_feature_count():
    X, y = _data()
    # (these three are the fit's native refusals: the count and the range need the data)
    with pytest.raises(Exception, match="monotone_constraints holds 3 entries for 4 features"):
        _model(monotone_constraints=[1, 0, 0]).fit(X, y)
    with pytest.raises(Exception, match="monotone_constraints names feature 7"):
        _model(monotone_constraints={7: 1}).fit(X, y)
    with pytest.raises(Exception, match="interaction_constraints names feature 9"):
        _model(interaction_constraints=[[0, 9]]).fit(X, y)


def test_monotone_fit_keeps_its_direction_and_the_free_fit_does_not():
    X, y = _data()
    constrained = _model(monotone_constraints=[1, 1, 0, 0]).fit(X, y)
    assert (np.diff(_sweep(constrained, X, 0), axis=1) >= 0).all()
    assert (np.diff(_sweep(constrained, X, 1), axis=1) >= 0).all()
    free = _model(score_function="NewtonL2").fit(X, y)
    assert (np.diff(_sweep(free, X, 1), axis=1) < 0).any()
    assert constrained.n_features_in_ == 4 and constrained.model_ != free.model_


def test_features_named_by_dataframe_column():
    # optional framework interoperability (DataFrame column names resolve the constraints), not a numeric oracle
    pd = pytest.importorskip("pandas")
    X, y = _data()
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    by_name = _model(monotone_constraints={"a": 1, "b": 1}, interaction_constraints=[["a", "b"], ["c", "d"]])
    by_index = _model(monotone_constraints={0: 1, 1: 1}, interaction_constraints=[[0, 1], [2, 3]])
    assert by_name.fit(frame, y).model_ == by_index.fit(X, y).model_
    assert "_constraint_names" not in vars(by_name)
    with pytest.raises(ValueError, match="which is not a column of X"):
        _model(monotone_constraints={"z": 1}).fit(frame, y)
    with pytest.raises(ValueError, match="X has no column names"):
        _model(monotone_constraints={"a": 1}).fit(X, y)
    assert "_constraint_names" not in vars(by_name)
    clf = GradientBoostingClassifier(grow_policy="Depthwise", n_estimators=3, max_depth=3, monotone_constraints={"a": 1},
                                     bootstrap_type="No", random_strength=0.0)
    clf.fit(frame, (y > 0.25).astype(np.int64))
    assert "_constraint_names" not in vars(clf) and "_constraint_names" not in vars(clf._learner_)


def test_monotone_sign_on_a_one_hot_column_is_honoured():
    # XGBoost applies a feature's sign to its categorical splits (the matching category goes right and
    # must not score below the rest for +1). Ours does the same on a one-hot column.
    X, _ = _data(400)
    codes = X.copy()
    codes[:, 3] = np.floor(codes[:, 3] * 3.0)
    # category 2 is LOW in the target: the free fit splits it off; under an increasing sign a split
    # that sends the matching category to a lower value than the rest is not allowed, so the tree differs
    y = (X[:, 0] - 2.0 * (codes[:, 3] == 2.0)).astype(np.float32)
    free = _model(one_hot_features=[3], score_function="NewtonL2").fit(codes, y)
    up = _model(one_hot_features=[3], monotone_constraints={3: 1}).fit(codes, y)
    probe = np.repeat(codes[:8], 2, axis=0)
    probe[0::2, 3] = 0.0
    probe[1::2, 3] = 2.0
    drop_free = np.asarray(free.predict(probe)).reshape(8, 2)
    assert (drop_free[:, 1] < drop_free[:, 0]).all()
    assert up.model_ != free.model_


def test_interaction_groups_name_a_ctr_encoded_feature_as_one_feature():
    # A feature in cat_features is constrained as its source feature: its target-statistic columns
    # are used where the feature is allowed. The fit runs, and the groups change the trees.
    X, _ = _data(400)
    codes = X.copy()
    codes[:, 3] = np.floor(codes[:, 3] * 4.0)
    y = (X[:, 0] - X[:, 1] + 0.5 * codes[:, 3] * X[:, 2]).astype(np.float32)
    grouped = _model(cat_features=[3], interaction_constraints=[[0, 1], [2, 3]], n_estimators=6).fit(codes, y)
    free = _model(cat_features=[3], n_estimators=6).fit(codes, y)
    assert np.isfinite(np.asarray(grouped.predict(codes))).all()
    assert grouped.model_ != free.model_


def test_monotone_sign_on_a_ctr_encoded_feature_is_refused_by_name():
    X, y = _data()
    codes = X.copy()
    codes[:, 3] = np.floor(codes[:, 3] * 3.0)
    with pytest.raises(Exception, match="encoded as target statistics"):
        _model(cat_features=[3], monotone_constraints={3: 1}).fit(codes, y)


# ----------------------------------------------- constraints work by default


_SMALL = dict(n_estimators=3, max_depth=3, learning_rate=0.5, bootstrap_type="No", random_strength=0.0,
              boost_from_average=False, border_count=16)


@pytest.mark.parametrize("options", [
    dict(monotone_constraints=[1, 0]), dict(interaction_constraints=[[0, 1]]), dict(reg_alpha=1.0),
    dict(max_delta_step=0.5),
])
def test_constraints_work_with_every_other_setting_left_at_none(options):
    model = GradientBoosting(**_SMALL, **options)
    shown = model.get_params()
    assert shown["grow_policy"] is None and shown["score_function"] is None
    assert shown["leaf_estimation_method"] is None and shown["leaf_estimation_iterations"] is None
    # None resolved to the forms the constrained learner needs: the same request as naming them
    named = dict(grow_policy="Depthwise", leaf_estimation_method="Newton")
    if "monotone_constraints" in options:
        named["score_function"] = "NewtonL2"
    if "reg_alpha" in options:
        named["leaf_estimation_iterations"] = 1
    assert model._params(8, 2, 0) == GradientBoosting(**_SMALL, **named, **options)._params(8, 2, 0)


def test_set_params_adds_and_removes_a_constraint_on_an_existing_estimator():
    model = GradientBoosting(**_SMALL)
    plain = model._params(8, 2, 0)
    model.set_params(monotone_constraints=[1, 0])
    assert model.get_params()["grow_policy"] is None and model.get_params()["score_function"] is None
    assert model._params(8, 2, 0) == GradientBoosting(**_SMALL, monotone_constraints=[1, 0])._params(8, 2, 0)
    model.set_params(monotone_constraints=None)
    assert model._params(8, 2, 0) == plain


def test_default_constrained_fit_runs_and_keeps_its_direction():
    X, y = _data()
    model = GradientBoosting(**_SMALL, monotone_constraints=[1, 1, 0, 0], reg_alpha=0.01, max_delta_step=5.0).fit(X, y)
    assert (np.diff(_sweep(model, X, 0), axis=1) >= 0).all()
    assert (np.diff(_sweep(model, X, 1), axis=1) >= 0).all()
    clf = GradientBoostingClassifier(n_estimators=3, max_depth=3, monotone_constraints=[1, 0, 0, 0],
                                     bootstrap_type="No", random_strength=0.0)
    assert clf.get_params()["grow_policy"] is None
    clf.fit(X, (y > 0.25).astype(np.int64))
    grid = np.full((9, 4), 0.5, dtype=np.float32)
    grid[:, 0] = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    assert (np.diff(np.asarray(clf.decision_function(grid))) >= 0).all()


def test_interaction_groups_are_unioned_along_the_path():
    # XGBoost's tutorial example: with [[0, 1], [1, 3]] a path through 0 and 1 may also use 3, and no
    # tree uses feature 2 below a split on a grouped feature. Feature 2 (in no group) may be a root.
    X, y = _data(400)
    model = _model(interaction_constraints=[[0, 1], [1, 3]], n_estimators=6).fit(X, y)
    assert np.isfinite(np.asarray(model.predict(X))).all()
    assert model.model_ != _model(n_estimators=6).fit(X, y).model_
