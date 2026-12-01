# SPDX-License-Identifier: Apache-2.0
"""`digest_` of the conformal estimator wrappers at the Python API boundary (lane cov-nf-c, 2026-12-01): none before
`conformalize` / `fit_conformalize` (AttributeError, so hasattr is False), a 64-digit hex string after, unmoved by the
answer calls, and moved by a different conformalization set. The hashing itself is the shared native walk
(bindings/fitted_digest_door.mojo); the wrapped estimator contributes its own digest."""
import numpy as np

import mojolearn
from mojolearn import conformal

X = np.arange(40, dtype=np.float64).reshape(20, 2)
Y = X[:, 0] + 0.5 * X[:, 1] + np.tile([0.25, -0.5, 0.0, 0.75], 5)


def test_split_regressor_digest():
    scr = conformal.SplitConformalRegressor(mojolearn.LinearRegression(), confidence_level=0.8, prefit=False)
    assert not hasattr(scr, "digest_")
    scr.fit(X[:10], Y[:10]).conformalize(X[10:], Y[10:])
    first = scr.digest_
    assert isinstance(first, str) and len(first) == 64
    scr.predict_interval(X[:3])
    scr.predict(X[:3])
    assert scr.digest_ == first
    other = conformal.SplitConformalRegressor(mojolearn.LinearRegression(), confidence_level=0.8, prefit=False)
    other.fit(X[:10], Y[:10]).conformalize(X[12:], Y[12:])
    assert other.digest_ != first


def test_cross_regressor_digest():
    ccr = conformal.CrossConformalRegressor(mojolearn.LinearRegression(), confidence_level=0.8, cv=3, random_state=1)
    assert not hasattr(ccr, "digest_")
    ccr.fit_conformalize(X, Y)
    first = ccr.digest_
    ccr.predict_interval(X[:4])
    assert len(first) == 64 and ccr.digest_ == first
