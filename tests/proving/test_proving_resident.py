# SPDX-License-Identifier: Apache-2.0
"""The resident route of model selection (lane ma-core round 6, arena; converted by lane old-python-core r3 RES,
2026-12-08): a cross-validation over a member keeps X on the device for every fold and candidate, gives the scores the
same member gives fitted fold by fold, and leaves no reference on X.

The old package's private `mojolearn._arena_io.resident()` scope (opened by its model selection on the caller's behalf,
and by a caller around several calls) is gone with that package. The core now opens that scope itself around every
search and cv tool fit whose caller gives none (core/ensemble_member.mojo `_fit_search`, THE CALL'S OWN RESIDENT
SCOPE), so one call uploads X once. The scope lives inside the call, so its (uploads, hits) counters are not a public
observable: these tests check what a caller sees (the same scores as the per-fold fits, which take no scope; no pin
left on X; the fold count changes no score) and the error_score rules on the same route.

The resident store is device state, so every test here is `gpu`.
"""
import sys

import numpy as np
import pytest

from _proving import assert_same, binary, cls, data

pytestmark = pytest.mark.gpu

X, Y, C = data(rows=240)


def _fold_by_fold(name, X_, y, n_splits):
    """The scores of `name` fitted and scored one fold at a time (separate public calls: no search, no scope), over
    the folds StratifiedKFold(n_splits) gives."""
    splitter = cls("StratifiedKFold")(n_splits=n_splits)
    scores = []
    for train, test in splitter.split(X_, y):
        model = cls(name)().fit(X_[train], y[train])
        scores.append(float(model.score(X_[test], y[test])))
    return np.asarray(scores, dtype=np.float64)


def test_gaussian_nb_cross_val_score_on_the_resident_route_equals_the_fold_by_fold_fits():
    for n_splits in (5, 3):
        expected = _fold_by_fold("GaussianNB", X, C, n_splits)
        before = sys.getrefcount(X)
        scores = np.asarray(cls("cross_val_score")(cls("GaussianNB")(), X, C,
                                                   cv=cls("StratifiedKFold")(n_splits=n_splits)), dtype=np.float64)
        assert sys.getrefcount(X) == before, "the cross-validation left a reference on X"
        assert_same(scores, expected, f"cross_val_score cv={n_splits} against the fold-by-fold fits")


def test_failing_unit_on_the_resident_route_gives_error_score_and_releases_the_pin():
    # A number for error_score ("error_score : 'raise' or numeric", cross_validate's and cross_val_score's
    # docstrings): the failing units score it, with scikit-learn's warnings (lane w3f3-b).
    bad = X.copy()
    bad[5, 2] = np.nan
    before = sys.getrefcount(bad)
    first = np.asarray(cls("cross_validate")(cls("GaussianNB")(), bad, binary(C), cv=3,
                                             error_score=0.0)["test_score"])
    second = np.asarray(cls("cross_validate")(cls("GaussianNB")(), bad, binary(C), cv=3,
                                              error_score=0.0)["test_score"])
    assert sys.getrefcount(bad) == before, "a failing unit left a reference on X"
    assert_same(second, first, "error_score on two calls")
    assert np.any(first == 0.0)


def test_numeric_error_score_forgives_a_failing_fit_and_a_failing_score_and_raise_raises():
    # cross_validate's docstring: "'raise' propagates a fit or scoring error; a number is recorded as the fold's
    # score instead" (scikit-learn's _fit_and_score). Split A has the NaN row in its training rows (the fit fails),
    # split B in its test rows (the fit works, the score fails), split C has no NaN row (a real score).
    bad = X.copy()
    bad[5, 2] = np.nan
    rows = np.arange(len(bad))
    clean = rows[rows != 5]
    splits = [(rows[:160], rows[160:]), (rows[80:], rows[:80]), (clean[80:], clean[:80])]
    for name in ("GaussianNB", "Ridge"):
        y = binary(C) if name == "GaussianNB" else Y
        scores = np.asarray(cls("cross_validate")(cls(name)(), bad, y, cv=splits, error_score=-7.0)["test_score"])
        assert scores[0] == -7.0 and scores[1] == -7.0, (name, scores)
        assert np.isfinite(scores[2]) and scores[2] != -7.0, (name, scores)
        with pytest.raises(ValueError):
            cls("cross_validate")(cls(name)(), bad, y, cv=splits[1:2], error_score="raise")


def test_repeated_cross_validation_calls_give_the_same_scores():
    # The old nested resident() scope shared the outer uploads across calls; each call now owns its scope (freed
    # when the call returns), so a second call uploads again and must give the same scores.
    first = np.asarray(cls("cross_val_score")(cls("GaussianNB")(), X, C, cv=3))
    second = np.asarray(cls("cross_val_score")(cls("GaussianNB")(), X, C, cv=3))
    assert_same(second, first, "two calls")
