# SPDX-License-Identifier: Apache-2.0
"""PCA at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): the public half of the old package's
bindings/mojolearn/tests/test_pca_native_boundary.py (last at e8b04101e1^). Its provider, factory-replacement,
admission-cache and mutable-fitted-array seams are gone with the old Python owner (the core owns the fitted state);
PCA's numerics are native (src/checks/native_tests/pca_native.mojo and its neighbours); copies, pickling and
collection are the shared runtime's (python_capi/tests/test_runtime.py test_pickle_and_copies_make_new_states,
test_the_collector_frees).

Ported: for each solver, whitened, fit returns the estimator, fit_transform answers transform's scores (the old
tolerance), the scores are (8, 2) and finite, inverse_transform returns (8, 4), the estimator runs in identical mode
and names its vendor; a query with fewer features than the fit is refused in words naming "features".

Names called: python_capi/mojolearn_capi/_generated_estimators.py PCA (fit, fit_transform, transform,
inverse_transform); _runtime.py `_Estimator.numeric_mode_used`, `vendor_used`, `column`.

PARALLEL PLAN: independent parametrized tests: `pytest -n <cores>`.
"""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
IDENTICAL = ml.column()["numeric_mode"] == "identical"


def _data():
    return np.array([
        [-4, 1, 0, 2], [-2, -1, 1, 0], [-1, 2, -2, 1], [0, -2, 2, -1],
        [1, 0, -1, 3], [2, 3, 2, 1], [3, -1, 0, -2], [5, 2, 1, 0],
    ], dtype=np.float32)


def _model(**settings):
    options = dict(n_components=2, svd_solver="covariance_eigh", random_state=7)
    if IDENTICAL:
        options["numeric_mode"] = "identical"
    options.update(settings)
    return ml.PCA(**options)


@pytest.mark.parametrize("solver", ["covariance_eigh", "full", "randomized"])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_pca_solvers_whitened_answers(solver, method):
    model = _model(svd_solver=solver, whiten=True)
    result = getattr(model, method)(_data())
    scores = np.asarray(model.transform(_data()))
    assert scores.shape == (8, 2)
    assert np.isfinite(scores).all()
    assert np.asarray(model.inverse_transform(scores)).shape == (8, 4)
    if method == "fit":
        assert result is model
    else:
        np.testing.assert_allclose(np.asarray(result), scores, rtol=2e-4, atol=2e-4)
    if IDENTICAL:
        assert model.numeric_mode_used() == "identical"
    assert isinstance(model.vendor_used(), str)


def test_query_width_refusal():
    model = _model().fit(_data())
    with pytest.raises(ValueError, match="features"):
        model.transform(_data()[:, :3])
