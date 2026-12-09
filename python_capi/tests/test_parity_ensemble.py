# SPDX-License-Identifier: Apache-2.0
"""`fit_loop_` at the public boundary of the bagging and AdaBoost ensembles through the C library: after `fit` it is
a tuple `(int, float)` whose count is the members built (bagging: `n_estimators`) or the boosting rounds run
(AdaBoost: `len(estimators_)` plus at most the one refused round), and before `fit` it raises AttributeError like
the other fitted attributes.

Moved from the old package's test (audit parity-tests E, 2026-12-09): bindings/mojolearn/tests/
test_ensemble_fit_loop.py at e8b04101e1^ (same data, parameters and assertions). The estimators named here are
generated classes (python_capi/mojolearn_capi/_generated_estimators.py BaggingClassifier, BaggingRegressor,
AdaBoostClassifier, AdaBoostRegressor, DecisionTreeClassifier, DecisionTreeRegressor; `fit_loop_` in each
ensemble's _ATTRIBUTE_NAMES).

PARALLEL PLAN: every test is independent (its own estimators, no shared state), so `pytest -n <cores>` splits the
cases over every core.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

K = 3


def _data(classifier):
    rng = np.random.default_rng(0)
    X = rng.random((60, 4), dtype=np.float32)
    if classifier:
        return X, (X[:, 0] + 0.3 * rng.random(60) > 0.6).astype(np.int32)
    return X, (2.0 * X[:, 0] + X[:, 1] + 0.1 * rng.random(60)).astype(np.float32)


def _check(loop):
    assert type(loop) is tuple and len(loop) == 2
    assert type(loop[0]) is int and type(loop[1]) is float
    assert loop[1] >= 0.0


@pytest.mark.parametrize("cls,classifier", [(ml.BaggingClassifier, True), (ml.BaggingRegressor, False)],
                         ids=["BaggingClassifier", "BaggingRegressor"])
def test_bagging_tree_bag_reports_members(cls, classifier):
    X, y = _data(classifier)
    model = cls(n_estimators=K, random_state=0).fit(X, y)
    _check(model.fit_loop_)
    assert model.fit_loop_[0] == K


@pytest.mark.parametrize("cls,member,classifier", [(ml.BaggingClassifier, ml.DecisionTreeClassifier, True),
                                                    (ml.BaggingRegressor, ml.DecisionTreeRegressor, False)],
                         ids=["BaggingClassifier", "BaggingRegressor"])
def test_bagging_member_waves_report_members(cls, member, classifier):
    # max_features below every column: not the one-forest bag, so the member waves run
    X, y = _data(classifier)
    model = cls(estimator=member(max_depth=3, random_state=0), n_estimators=K, max_features=2,
                random_state=0).fit(X, y)
    _check(model.fit_loop_)
    assert model.fit_loop_[0] == K == len(model.estimators_)


@pytest.mark.parametrize("cls,member,classifier", [(ml.AdaBoostClassifier, ml.DecisionTreeClassifier, True),
                                                    (ml.AdaBoostRegressor, ml.DecisionTreeRegressor, False)],
                         ids=["AdaBoostClassifier", "AdaBoostRegressor"])
def test_adaboost_reports_rounds(cls, member, classifier):
    X, y = _data(classifier)
    model = cls(estimator=member(max_depth=1, random_state=0), n_estimators=K, random_state=0).fit(X, y)
    _check(model.fit_loop_)
    kept = len(model.estimators_)
    assert kept <= model.fit_loop_[0] <= min(K, kept + 1)


@pytest.mark.parametrize("cls", [ml.BaggingClassifier, ml.BaggingRegressor, ml.AdaBoostClassifier,
                                 ml.AdaBoostRegressor], ids=lambda c: c.__name__)
def test_fit_loop_before_fit_raises(cls):
    model = cls(n_estimators=K, random_state=0)
    with pytest.raises(AttributeError):
        model.fit_loop_
    assert not hasattr(model, "fit_loop_")
