# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): KernelDensity's public boundary as the old test_kde_native_boundary.py checked it
(bindings/mojolearn/tests/ at e8b04101e1^): a weighted fit, its outputs and a refit; the Minkowski p=3 refusal of an
array metric parameter; the fit's own snapshot of the caller's rows and weights; a copy and a pickle scoring the
same; no record keeping the model alive; NumPy scalar parameter forms admitted. The numerics are
src/checks/native_tests/kde_native.mojo and kde_contract.mojo; the old door's legacy entries, descriptor factory,
scalar and mapping hooks, NumPy formatters, private `_x` / `_w` / `_resident` fields were mechanisms of the old
package and are gone with it.

PARALLEL PLAN: independent tests (own estimators): `pytest -n <cores>`."""
import copy
import gc
import pickle
import weakref

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _x():
    return np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)


def _model(**options):
    settings = dict(bandwidth=0.75, numeric_mode="identical")
    settings.update(options)
    return ml.KernelDensity(**settings)


def test_kde_weighted_fit_outputs_and_refit():
    model = _model().fit(_x(), sample_weight=np.array([1, 2, 1], dtype=np.float32))
    assert np.asarray(model.score_samples(_x())).shape == (3,)
    assert isinstance(model.score(_x()), float)
    assert model.fit(_x()) is model


def test_kde_invalid_array_metric_parameter_is_refused():
    with pytest.raises(NotImplementedError, match="Minkowski p=3"):
        _model(metric_params={"p": np.array(3.0)}).fit(_x())


def test_kde_fit_keeps_caller_snapshots():
    x = _x()
    weights = np.array([1, 2, 1], dtype=np.float32)
    model = _model().fit(x, sample_weight=weights)
    before = np.asarray(model.score_samples(_x())).copy()
    x[:] = 100
    weights[:] = 10
    np.testing.assert_array_equal(np.asarray(model.score_samples(_x())), before)


def test_kde_copy_and_pickle_score_the_same():
    model = _model().fit(_x())
    before = np.asarray(model.score_samples(_x())).copy()
    np.testing.assert_array_equal(np.asarray(copy.deepcopy(model).score_samples(_x())), before)
    np.testing.assert_array_equal(np.asarray(pickle.loads(pickle.dumps(model)).score_samples(_x())), before)
    np.testing.assert_array_equal(np.asarray(model.score_samples(_x())), before)


def test_kde_native_cache_and_resident_owner_do_not_keep_model_alive():
    model = _model().fit(_x())
    model.score_samples(_x())
    reference = weakref.ref(model)
    del model
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("bandwidth,kernel,metric", [(np.float32(0.75), np.str_("gaussian"), np.str_("euclidean")),
                                                     (np.array(0.75), "gaussian", "euclidean")])
def test_kde_native_scalar_forms_remain_admitted(bandwidth, kernel, metric):
    model = _model(bandwidth=bandwidth, kernel=kernel, metric=metric).fit(_x())
    assert np.asarray(model.score_samples(_x())).shape == (3,)
