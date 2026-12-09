# SPDX-License-Identifier: Apache-2.0
"""GradientBoosting at the Python boundary of the generated adapter: CatBoost's defaults as the fit resolves them
(learning_rate_, boosting_type_, bias_, the iteration count), the constructor's and the fit's refusals in their
exception classes and words, group_id, the input refusals, the model file's numeric mode, and HostGBDT's CTR lookups.

Moved from the old package's tests (audit parity-tests E, chunk 2, 2026-12-09), each test's inputs and expected
values as they were, from bindings/mojolearn/tests/ at e8b04101e1^: test_gbdt_catboost_defaults.py,
test_gbdt_feature_fraction.py, test_gbdt_group_id.py, test_gbdt_host_ctr.py, test_gbdt_input_safety.py,
test_gbdt_mode_serialization.py and test_gbdt_search_option_guards.py.

What changed in the move, and why:
- The old tests read the binding's 36 parameter slots (`_params(rows, features, flags)`), a private method of the
  old door's ABI. Here the slots a user can see are read from the fitted attributes (learning_rate_, boosting_type_,
  len(loss_curve_), bias_); the slots without one (leaf-estimation iterations, the resolved random_strength, the
  Ordered thresholds at sizes too large to fit here) are the native check
  src/checks/native_tests/parity_gbdt_catboost.mojo, as are CatBoost's CPU learning-rate rows (the function's
  `table=` keyword has no C value form and is refused by the core).
- A refusal the old door raised at construction may now be raised at construction or at the fit (the core checks a
  fit-stage parameter at the fit): each refusal is asserted around both, with the old class and words.
- The old `numeric_mode` loops over 'fast' and 'identical' run in the loaded library's own mode (one library is one
  mode; the other mode's answer is test_conformance.py's).
- No expected value is computed here: rates are compared with ml.ensemble.catboost_auto_learning_rate (the core's
  own function), everything else with the old tests' literals.

PARALLEL PLAN: every test makes its own estimators and files (tmp_path); nothing is shared, so `pytest -n <cores>`
splits them. The heaviest single test is the 1000-iteration default fit on 64 rows at depth 2.
"""
import math

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

COLUMN = ml.column()
MODE = COLUMN["numeric_mode"]
GB = ml.GradientBoosting


def _rate(loss, rows, iterations, use_best_model, boost_from_average):
    """ml.ensemble.catboost_auto_learning_rate as a float, or None where CatBoost has no row."""
    r = ml.ensemble.catboost_auto_learning_rate(loss, rows, iterations, use_best_model, boost_from_average)
    return None if r is None else float(np.asarray(r).reshape(-1)[0])


def _xy(rows=64):
    X = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3) / 7
    y = (np.arange(rows) % 2).astype(np.float32)
    return X, y


def _refused(make, exc, match, fit=True):
    """The refusal at construction or, for a fit-stage parameter, at the fit on the small data."""
    X, y = _xy()
    with pytest.raises(exc, match=match):
        model = make()
        if fit:
            model.fit(X, y)


# ---------------------------------------------------------------- test_gbdt_catboost_defaults.py


def test_symmetric_defaults_are_catboost_gpu():
    p = GB().get_params()
    assert p["n_estimators"] is None and p["bootstrap_type"] is None
    assert p["bagging_temperature"] == 1.0
    assert p["max_depth"] == 6 and p["border_count"] == 128 and p["nan_mode"] == "Min"
    assert p["score_function"] is None and p["grow_policy"] is None
    assert p["learning_rate"] is None and p["random_strength"] is None
    # resolved at the fit: 1000 iterations under SymmetricTree, the GPU table's rate for RMSE with
    # boost_from_average True and no eval set (Plain asked for: 1000 Ordered iterations would only cost time)
    X, y = _xy()
    m = GB(max_depth=2, boosting_type="Plain").fit(X, y)
    assert len(np.asarray(m.loss_curve_)) == 1000
    assert m.learning_rate_ == _rate("RMSE", 64, 1000, False, True)


@pytest.mark.parametrize("policy", ["Depthwise", "Lossguide"])
def test_non_symmetric_policies_keep_their_defaults(policy):
    m = GB(grow_policy=policy, loss="Logloss", max_depth=2)
    assert m.get_params()["n_estimators"] is None and m.get_params()["bootstrap_type"] is None
    X, y = _xy()
    m.fit(X, y)
    assert len(np.asarray(m.loss_curve_)) == 100  # None resolves to 100 under Depthwise / Lossguide
    assert m.learning_rate_ == 0.03


def test_learning_rate_auto_is_switched_off_as_theirs():
    X, y = _xy()
    base = dict(loss="Logloss", n_estimators=20, max_depth=2, boosting_type="Plain")
    auto = _rate("Logloss", 64, 20, False, False)
    assert GB(**base).fit(X, y).learning_rate_ == auto
    # options_helper.cpp:273-278: any of these set keeps 0.03
    for extra in (dict(l2_leaf_reg=3.0), dict(leaf_estimation_method="Newton"), dict(leaf_estimation_iterations=10)):
        assert GB(**base, **extra).fit(X, y).learning_rate_ == 0.03, extra
    assert GB(**base, learning_rate=0.2).fit(X, y).learning_rate_ == 0.2
    assert GB(**dict(base, loss="CrossEntropy")).fit(X, y).learning_rate_ == 0.03


def test_learning_rate_key_reads_use_best_model_and_boost_from_average():
    X, y = _xy()
    kw = dict(loss="RMSE", n_estimators=20, max_depth=2, boosting_type="Plain")
    assert GB(**kw).fit(X, y).learning_rate_ == _rate("RMSE", 64, 20, False, True)
    # an eval set with a non-constant target turns use_best_model on; a constant one does not
    varied = (X[:8], y[:8])
    constant = (X[:8], np.ones(8, np.float32))
    assert GB(**kw).fit(X, y, eval_set=varied).learning_rate_ == _rate("RMSE", 64, 20, True, True)
    assert GB(**kw).fit(X, y, eval_set=constant).learning_rate_ == _rate("RMSE", 64, 20, False, True)
    off = GB(**kw, boost_from_average=False).fit(X, y)
    assert off.learning_rate_ == _rate("RMSE", 64, 20, False, False)


@pytest.mark.parametrize("loss", ["QueryRMSE", "PairLogit", "YetiRank"])
def test_querywise_default_uses_bayesian_row_bootstrap(loss):
    assert GB(loss=loss).get_params()["bootstrap_type"] is None
    assert GB(loss=loss, bootstrap_type="No").get_params()["bootstrap_type"] == "No"


def test_default_bayesian_refuses_subsample_in_catboost_words():
    _refused(lambda: GB(subsample=0.5), ValueError, "default bootstrap_type='Bayesian'")


@pytest.mark.parametrize("cls,loss", [("GradientBoostingClassifier", "Logloss"),
                                      ("GradientBoostingRegressor", "RMSE")])
def test_adapters_inherit_the_learner_defaults(cls, loss):
    adapter = getattr(ml, cls)
    p = adapter().get_params()
    assert p["n_estimators"] is None and p["bootstrap_type"] is None
    assert p["learning_rate"] is None and p["l2_leaf_reg"] is None
    X, y = _xy()
    m = adapter(n_estimators=20, max_depth=2, boosting_type="Plain").fit(X, y.astype(np.int64) if loss == "Logloss"
                                                                         else y)
    assert m.learning_rate_ == _rate(loss, 64, 20, False, loss == "RMSE")


@pytest.mark.parametrize("kw", [
    dict(loss="MultiClass"), dict(loss="MultiClassOneVsAll"), dict(score_function="L2"),
    dict(score_function="NewtonL2"), dict(grow_policy="Depthwise", loss="Logloss"),
    dict(grow_policy="Lossguide", loss="Logloss"), dict(use_pointwise_searcher=True),
    dict(feature_fraction=0.5),
])
def test_boosting_type_unset_resolves_plain_where_theirs_does(kw):
    # 500 iterations on 64 rows resolves Ordered unless the setting forces Plain (the thresholds themselves:
    # parity_gbdt_catboost.mojo test_boosting_type_default)
    X, y = _xy()
    m = GB(n_estimators=500, max_depth=2, **kw).fit(X, y)
    assert m.boosting_type_ == "Plain"


@pytest.mark.parametrize("kw,exc,match", [
    (dict(grow_policy="Depthwise", loss="Logloss"), ValueError, "nonsymmetric"),
    (dict(loss="MultiClass"), ValueError, "can't be used with ordered"),
    (dict(score_function="L2"), ValueError, "can't be used with ordered"),
    (dict(leaf_estimation_method="Exact", loss="MAE"), ValueError, "Exact leaf estimation"),
    (dict(loss="QueryRMSE", bootstrap_type="No"), NotImplementedError, "query grouping"),
    (dict(use_pointwise_searcher=True), ValueError, "doc-parallel"),
    (dict(feature_fraction=0.5), NotImplementedError, "feature_fraction"),
])
def test_explicit_ordered_refusals_by_name(kw, exc, match):
    _refused(lambda: GB(boosting_type="Ordered", **kw), exc, match)


def test_fold_options_are_ordered_only():
    _refused(lambda: GB(fold_len_multiplier=1.0), ValueError, "greater than 1")
    _refused(lambda: GB(boosting_type="Plain", fold_len_multiplier=3.0), ValueError, "read only by Ordered")
    # unset boosting type resolving Plain at fit time (100 iterations)
    _refused(lambda: GB(n_estimators=100, max_depth=2, fold_permutation_block=16), ValueError, "read only by Ordered")
    GB(permutation_count=2)  # permutation_count is Ordered's too, and refused where the fit is Plain
    _refused(lambda: GB(boosting_type="Plain", permutation_count=2), ValueError, "permutation_count")
    _refused(lambda: GB(n_estimators=100, max_depth=2, permutation_count=2), ValueError, "permutation_count")


def test_ordered_fit_resolves_ordered():
    X, y = _xy()
    m = GB(loss="Logloss", n_estimators=20, max_depth=2, boosting_type="Ordered", fold_len_multiplier=1.5,
           fold_permutation_block=16).fit(X, y)
    assert m.boosting_type_ == "Ordered"
    assert np.all(np.isfinite(np.asarray(m.predict(np.ones((2, 3), np.float32)))))
    p = GB(n_estimators=100, max_depth=2).fit(X, y)  # a default fit of 100 iterations resolves Plain
    assert p.boosting_type_ == "Plain"


def test_ordered_fit_takes_an_eval_set():
    X, y = _xy()
    m = GB(loss="Logloss", n_estimators=20, max_depth=2, boosting_type="Ordered")
    m.fit(X, y, eval_set=(np.ones((4, 3), np.float32), np.array([0, 1, 0, 1], np.float32)))
    assert m.boosting_type_ == "Ordered"
    assert m.loss_curve_ is not None


# `get_scale_and_bias()[1]` of CatBoost 1.2.10 CPU (iterations=1, depth=2, boost_from_average=True,
# thread_count=1) on the cases `_bias_cases` draws, as float64 bits (the old test's stored values).
CATBOOST_CPU_BIAS_BITS = [
    '000000c01677f63f', '000000602b1bc3bf', '000000c01677f63f', '000000803a77e23f',
    '000000e0fdffef3f', '000000e0fdffefbf', '000000e0fdffef3f', '0000000000000080',
    '000000c035d4eb3f', '00000000f496fcbf', '000000c035d4eb3f', '00000000076ad83f',
    '000000000100f03f', '000000e0fdffefbf', '000000000100f03f', '000000000000f03f',
    '00000060b24ce13f', '00000000b650f5bf', '00000060b24ce13f', '00000000166cb13f',
    '000000a0f7c6b0be', '00000000ffffffbf', '000000a0f7c6b0be', '000000000000e039',
    '000000c0593def3f', '000000c08956f2bf', '000000c0593def3f', '000000803bd1d23f',
    '000000000100f03f', '000000e0fdffefbf', '000000000100f03f', '0000000000000000',
    '000000c0f63af03f', '0000008012e6f0bf', '000000c0f63af03f', '0000008058e5d73f',
    '000000e0fdffef3f', '000000e0fdffefbf', '000000e0fdffef3f', '000000000000c839',
]


def _bias_cases():
    rng = np.random.default_rng(3)
    for n in (37, 99, 100, 1000, 5003):
        for kind in ("cont", "ties"):
            X = rng.normal(size=(n, 4)).astype(np.float32)
            y = rng.normal(size=n).astype(np.float32) * 3 + 1
            if kind == "ties":
                y = np.round(y).astype(np.float32)
            for loss, alpha in (("MAE", None), ("Quantile", 0.25), ("Quantile", 0.5), ("MAPE", None)):
                yield X, y, loss, alpha


def test_boost_from_average_bias_is_catboost_cpu_bits():
    got = []
    for X, y, loss, alpha in _bias_cases():
        extra = {} if alpha is None else {"loss_alpha": alpha}
        m = GB(n_estimators=1, max_depth=2, loss=loss, random_strength=0.0, bootstrap_type="No", **extra).fit(X, y)
        got.append(np.float64(m.bias_).tobytes().hex())
    assert got == CATBOOST_CPU_BIAS_BITS


def test_max_ctr_complexity_default_is_unset_and_explicit_values_are_checked():
    assert GB().get_params()["max_ctr_complexity"] is None
    GB(cat_features=[0], grow_policy="Depthwise")
    GB(cat_features=[0], use_pointwise_searcher=True)
    GB(cat_features=[0], max_ctr_complexity=4)
    GB(max_ctr_complexity=1)
    for kw in (dict(max_ctr_complexity=0), dict(max_ctr_complexity=2),
               dict(cat_features=[0], grow_policy="Depthwise", max_ctr_complexity=2),
               dict(cat_features=[0], use_pointwise_searcher=True, max_ctr_complexity=4)):
        _refused(lambda: GB(**kw), ValueError, "max_ctr_complexity")


# ---------------------------------------------------------------- test_gbdt_feature_fraction.py


@pytest.mark.parametrize("value", [None, 0, -0., -1, 1.1, float(np.nextafter(1., 2.)), math.nan, math.inf, -math.inf,
                                   True, np.bool_(False), "0.5", [0.5], 1 + 0j, 10 ** 400])
def test_invalid_fraction_refused(value):
    _refused(lambda: GB(feature_fraction=value), ValueError, "feature_fraction")


@pytest.mark.parametrize("value", [1, np.int64(1), np.float32(.5), np.float64(.5000000000001),
                                   float(np.nextafter(0., 1.))])
def test_fraction_kept_as_given(value):
    model = GB(feature_fraction=value)
    assert model.feature_fraction == float(value)
    assert model.get_params()["feature_fraction"] == float(value)


@pytest.mark.parametrize("name", ["cat_features", "one_hot_features"])
@pytest.mark.parametrize("value", [[0], np.array([0, 2], dtype=np.int32)])
def test_enabled_fraction_refuses_categorical_paths(name, value):
    _refused(lambda: GB(feature_fraction=.5, **{name: value}), NotImplementedError, "numeric features")


@pytest.mark.parametrize("name", ["cat_features", "one_hot_features"])
def test_default_does_not_disable_existing_categorical_options(name):
    model = GB(**{name: [0]})
    assert model.feature_fraction == 1.


@pytest.mark.parametrize("cls", ["GradientBoostingClassifier", "GradientBoostingRegressor"])
def test_adapter_reuses_validation_and_preserves_raw_parameter(cls):
    fraction = np.float64(.5000000000001)
    model = getattr(ml, cls)(feature_fraction=fraction)
    assert model.get_params()["feature_fraction"] is fraction
    with pytest.raises(ValueError, match="feature_fraction"):
        model.set_params(feature_fraction=False)
        model.fit([[0.0], [1.0]], [0.0, 1.0])
    model.set_params(feature_fraction=fraction)
    assert model.feature_fraction is fraction
    model.set_params(feature_fraction=.25)
    assert model.get_params()["feature_fraction"] == .25


@pytest.mark.parametrize("cls", ["GradientBoostingClassifier", "GradientBoostingRegressor"])
def test_adapter_sklearn_clone_preserves_fraction(cls):
    base = pytest.importorskip("sklearn.base")
    model = getattr(ml, cls)(feature_fraction=np.float64(.5), numeric_mode=MODE)
    cloned = base.clone(model)
    assert cloned.get_params() == model.get_params()
    assert not cloned.__sklearn_is_fitted__()


# ---------------------------------------------------------------- test_gbdt_group_id.py

GROUP_REFUSAL = "group_id is read only by the querywise and pairwise losses"


def _small():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((64, 3)).astype(np.float32)
    y = rng.integers(0, 3, size=64).astype(np.float32)
    group = np.repeat(np.arange(11), [1, 2, 9, 1, 5, 6, 4, 8, 12, 7, 9])
    return X, y, group


@pytest.mark.parametrize("loss", ["RMSE", "Logloss"])
def test_every_trained_loss_refuses_group_id_by_name(loss):
    X, y, group = _small()
    target = (y > 1).astype(np.float32) if loss == "Logloss" else y
    with pytest.raises(Exception, match=GROUP_REFUSAL):
        GB(n_estimators=2, max_depth=2, loss=loss).fit(X, target, group_id=group)


def test_split_group_is_refused():
    X, y, group = _small()
    group = group.copy()
    group[-1] = 0
    with pytest.raises(ValueError, match="group Ids are not consecutive"):
        GB(n_estimators=2, max_depth=2).fit(X, y, group_id=group)


def test_subgroup_id_and_pairs_are_refused_by_name():
    X, y, group = _small()
    with pytest.raises(NotImplementedError, match="subgroup_id"):
        GB(n_estimators=2).fit(X, y, subgroup_id=group)
    with pytest.raises(NotImplementedError, match="pairs"):
        GB(n_estimators=2).fit(X, y, pairs=[(0, 1)])


def _ranker():
    return GB(n_estimators=2, max_depth=2, loss="QueryRMSE", bootstrap_type="No", random_strength=0.0)


def _ranked(group_id, X, y):
    return np.asarray(_ranker().fit(X, y, group_id=group_id).predict(X)).tobytes()


def test_spellings_of_one_grouping_give_one_model():
    X, y, group = _small()
    base = _ranked(group, X, y)
    # an int array, a list of ints, strings, bytes and int32 are one grouping; CatBoost hashes ToString<i64>(id) for
    # an integer, so 7 and "7" are the same group
    spellings = [
        group.tolist(),
        [str(v) for v in group.tolist()],
        [str(v).encode("ascii") for v in group.tolist()],
        group.astype(np.int32),
        [v if i % 2 else str(v) for i, v in enumerate(group.tolist())],
    ]
    for ids in spellings:
        assert _ranked(ids, X, y) == base
    assert _ranked(np.zeros(len(group), np.int64), X, y) != base  # a different grouping, a different model


@pytest.mark.parametrize("bad", [1.0, np.float32(2.0), True, None, (1,)])
def test_unsuitable_ids_are_refused_in_their_words(bad):
    X, y, group = _small()
    ids = group.tolist()
    ids[1] = bad
    with pytest.raises(ValueError, match=r"should be string or integral type"):
        _ranker().fit(X, y, group_id=ids)


def test_split_and_length_refusals():
    X, y, group = _small()
    n = len(group)
    ids = ["a"] * n
    ids[1] = 7
    with pytest.raises(ValueError, match="group Ids are not consecutive"):
        _ranker().fit(X, y, group_id=ids)
    with pytest.raises(ValueError, match=f"Length of group_id={n - 1} and length of data={n}"):
        _ranker().fit(X, y, group_id=group[:-1])
    with pytest.raises(ValueError, match="must be array like"):
        _ranker().fit(X, y, group_id=5)


# ---------------------------------------------------------------- test_gbdt_host_ctr.py

_HEADER = "format mojolearn-model 2\n"

#: one categorical input with three categories behind one FeatureFreq column (counts 6, 3, 1 over 10 learn rows,
#: prior {0, 1}); the depth-2 tree's leaves are the path: 0.25 unseen, 0.5 the category seen once, 1.0 the frequent
CTR_TEXT = _HEADER + (
    "features 1 0\ntrees 1\nlosses 0\nctr_columns 1\n"
    "feature 0 folds 2 one_hot 0 type ctr nan as_is borders 2 0.05/3d4ccccd 0.2/3e4ccccd\n"
    "ctr_table 0 source 0 type FeatureFreq prior_num 0/00000000 prior_denom 1/3f800000 "
    "shift 0/00000000 scale 1/3f800000 denom 10 classes 0 target_border 0 entries 3\n"
    "ctr_entry 0 0 6\nctr_entry 0 1 3\nctr_entry 0 2 1\n"
    "tree 0 depth 2 dim 1 weights 0\nsplit 0 0 0 0\nsplit 0 1 0 1\n"
    "leaf 0 0 0.25/3e800000\nleaf 0 1 0.5/3f000000\nleaf 0 2 0.75/3f400000\nleaf 0 3 1/3f800000\n"
)

#: two categorical sources (two categories each) and one tensor FeatureFreq column over them: combination counts
#: 5, 3, 1, 1 over 10 rows, prior {0, 1}; a source-0 code past its cardinality takes key -1, count 0, bin 0
TENSOR_TEXT = _HEADER + (
    "features 3 3\ntrees 1\nlosses 0\ntensor_ctr_registry 2 1\n"
    "feature_freq_tensor 2 hash_hi 1728849600 hash_lo 1827803631 sources 2 0 1 cardinalities 2 2 2 splits 0 "
    "classes 0 target_border -1 prior_bits 0 1065353216 denominator 10 counts 4 5 3 1 1\n"
    "feature 0 folds 1 one_hot 1 type cat nan as_is borders 1 0.5/3f000000\n"
    "feature 1 folds 1 one_hot 1 type cat nan as_is borders 1 0.5/3f000000\n"
    "feature 2 folds 2 one_hot 0 type tensor_ctr nan as_is borders 2 0.05/3d4ccccd 0.2/3e4ccccd\n"
    "tree 0 depth 2 dim 1 weights 0\nsplit 0 0 2 0\nsplit 0 1 2 1\n"
    "leaf 0 0 0.25/3e800000\nleaf 0 1 0.5/3f000000\nleaf 0 2 0.75/3f400000\nleaf 0 3 1/3f800000\n"
)


def _host(text, n_inputs):
    return ml.HostGBDT(loss="RMSE", text=text, n_features_in=n_inputs, approx_dim=1)


def test_ctr_lookup_unseen_seen_once_and_nan():
    host = _host(CTR_TEXT, 1)
    got = np.asarray(host.predict(np.array([[0.0], [1.0], [2.0], [3.0], [40.0]], np.float32))).reshape(-1).tolist()
    assert got == [1.0, 1.0, 0.5, 0.25, 0.25], got
    for row, needle in (([math.nan], "is not finite"), ([1.5], "exact non-negative integer code"),
                        ([-1.0], "outside the UInt32 code range")):
        with pytest.raises(Exception, match=needle):
            host.predict(np.array([row], np.float32))


def test_tensor_combination_and_past_cardinality():
    host = _host(TENSOR_TEXT, 2)
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 0.0]], np.float32)
    got = np.asarray(host.predict(x)).reshape(-1).tolist()
    assert got == [1.0, 1.0, 0.5, 0.5, 0.25], got
    with pytest.raises(Exception, match="cannot quantize NaN"):
        host.predict(np.array([[math.nan, 0.0]], np.float32))


# ---------------------------------------------------------------- test_gbdt_input_safety.py


@pytest.mark.parametrize("loss", ["MultiClass", "MultiClassOneVsAll"])
@pytest.mark.parametrize("labels", [
    [-1, 0, 1], [0, 0.5, 1], [0, math.nan, 1], [0, math.inf, 1],
    [0, 0, 0], [1, 2, 3], [0, 2, 2], [0, 1, 1e30],
])
def test_multiclass_invalid_labels_refused(loss, labels):
    with pytest.raises(ValueError, match="class"):
        GB(loss=loss).fit(np.zeros((3, 2), np.float32), labels)


@pytest.mark.parametrize("loss", ["MultiClass", "MultiClassOneVsAll"])
@pytest.mark.parametrize("labels", [[-1], [0.5], [math.nan], [math.inf], [2]])
def test_eval_class_codes_are_bounded_by_training(loss, labels):
    with pytest.raises(ValueError, match="eval_set labels"):
        GB(loss=loss).fit(np.zeros((3, 2), np.float32), [0, 1, 1], eval_set=(np.zeros((1, 2), np.float32), labels))


@pytest.mark.parametrize("loss", ["MultiClass", "MultiClassOneVsAll"])
def test_class_weight_count_checked(loss):
    with pytest.raises(ValueError, match="class_weights"):
        GB(loss=loss, class_weights=[1, 2, 3]).fit(np.zeros((3, 2), np.float32), [0, 1, 1])


@pytest.mark.parametrize("weights", [[1, math.nan], [1, math.inf], [-1, 1], [0, 0]])
def test_invalid_sample_weight_refused(weights):
    with pytest.raises(ValueError, match=r"[Ss]ample[_ ]weight"):
        GB().fit(np.zeros((2, 2), np.float32), [0, 1], sample_weight=weights)


@pytest.mark.parametrize("weights", [[1, math.nan], [1, math.inf], [-1, 1]])
def test_nonfinite_class_weights_refused(weights):
    _refused(lambda: GB(loss="MultiClass", class_weights=weights), ValueError, "class_weights")


def test_forbidden_nan_refused():
    with pytest.raises(ValueError, match="Forbidden"):
        GB(nan_mode="Forbidden").fit([[0, math.nan], [1, 2]], [0, 1])


@pytest.mark.parametrize("shape", [(0, 2), (2, 0)])
def test_empty_training_shape_refused(shape):
    with pytest.raises(ValueError):
        GB().fit(np.zeros(shape, np.float32), np.zeros(shape[0], np.float32))


# ---------------------------------------------------------------- test_gbdt_mode_serialization.py

_MX = np.random.default_rng(0).random((32, 3), dtype=np.float32)
_MY = (2.0 * _MX[:, 0] + _MX[:, 1]).astype(np.float32)


def _fitted(cls_name="GradientBoosting", mode=MODE):
    if cls_name == "OrderedRMSE":
        return ml.OrderedRMSE(n_estimators=2, max_depth=2, numeric_mode=mode).fit(_MX, _MY,
                                                                                 permutation=list(range(len(_MY))))
    return GB(n_estimators=2, max_depth=2, bootstrap_type="No", random_strength=0.0, numeric_mode=mode).fit(_MX, _MY)


@pytest.mark.parametrize("cls_name", ["GradientBoosting", "OrderedRMSE"])
def test_explicit_mode_survives_save_and_load(cls_name, tmp_path):
    obj = _fitted(cls_name)
    expected = np.asarray(obj.predict(_MX)).view(np.uint32).copy()
    path = tmp_path / "model.mojolearn"
    obj.save(path)
    restored = getattr(ml, cls_name).load(path)
    assert restored.get_params()["numeric_mode"] == MODE
    np.testing.assert_array_equal(np.asarray(restored.predict(_MX)).view(np.uint32), expected)


def test_save_normalizes_the_mode_spelling(tmp_path):
    obj = _fitted(mode=" %s " % MODE.upper())
    path = tmp_path / "model.mojolearn"
    obj.save(path)
    assert GB.load(path).get_params()["numeric_mode"] == MODE


def test_invalid_live_mode_does_not_overwrite_the_file(tmp_path):
    obj = _fitted()
    path = tmp_path / "model.mojolearn"
    obj.save(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="numeric_mode"):
        obj.numeric_mode = "unsupported"
        obj.save(path)
    assert path.read_bytes() == original


# ---------------------------------------------------------------- test_gbdt_search_option_guards.py

_F32_MAX = float(np.finfo(np.float32).max)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1., True, "1", 1 + 0j, 10 ** 400,
                                   float(np.nextafter(_F32_MAX, math.inf))])
def test_invalid_noise_refused_at_construction_and_after_a_change(value):
    _refused(lambda: GB(random_strength=value, numeric_mode=MODE), ValueError, "random_strength must be finite")
    model = GB(numeric_mode=MODE)
    X, y = _xy()
    with pytest.raises(ValueError, match="random_strength must be finite"):
        model.random_strength = value
        model.fit(X, y)


@pytest.mark.parametrize("score", ["L2", "NewtonL2"])
def test_noise_score_conflict_rechecked_after_a_change(score):
    X, y = _xy()
    _refused(lambda: GB(score_function=score, random_strength=1., numeric_mode=MODE), ValueError, "does nothing")
    model = GB(score_function=score, numeric_mode=MODE)
    with pytest.raises(ValueError, match="does nothing"):
        model.random_strength = 1.
        model.fit(X, y)
    model = GB(random_strength=1., numeric_mode=MODE)
    with pytest.raises(ValueError, match="does nothing"):
        model.score_function = score
        model.fit(X, y)


@pytest.mark.parametrize("policy", ["Depthwise", "Lossguide"])
def test_pointwise_policy_conflict_rechecked_after_a_change(policy):
    X, y = _xy()
    _refused(lambda: GB(grow_policy=policy, use_pointwise_searcher=True, numeric_mode=MODE), ValueError, "OBLIVIOUS")
    model = GB(grow_policy=policy, numeric_mode=MODE)
    with pytest.raises(ValueError, match="OBLIVIOUS"):
        model.use_pointwise_searcher = True
        model.fit(X, y)
    model = GB(use_pointwise_searcher=True, numeric_mode=MODE)
    with pytest.raises(ValueError, match="OBLIVIOUS"):
        model.grow_policy = policy
        model.fit(X, y)


@pytest.mark.parametrize("pointwise", [False, True])
@pytest.mark.parametrize("strength", [0., -0., 1., np.float32(.5), _F32_MAX])
def test_supported_noise_and_pointwise_are_kept(pointwise, strength):
    model = GB(random_strength=strength, use_pointwise_searcher=pointwise, numeric_mode=MODE)
    p = model.get_params()
    assert p["random_strength"] == strength and p["use_pointwise_searcher"] is pointwise
    X, y = _xy()
    model.set_params(n_estimators=2, max_depth=2).fit(X, y)
    assert model.__sklearn_is_fitted__()
