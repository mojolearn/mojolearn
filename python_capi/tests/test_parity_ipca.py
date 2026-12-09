# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): IncrementalPCA's public boundary as the old test_ipca_native_boundary.py checked it
(bindings/mojolearn/tests/ at e8b04101e1^): the shapes of every operation and the running sample count, a refused
n_components leaving the fit unpublished, the input and query width refusals, partial_fit's own batching, an
assigned fitted array read by the next query, and no record keeping the model alive. The numerics are
src/checks/native_tests/ipca_native.mojo; the old door's legacy entries, replaced descriptors, Python scalar hooks,
zero-dimensional text fields and whiten truth protocols were mechanisms of the old package and are gone with it.

PARALLEL PLAN: independent tests (own estimators): `pytest -n <cores>`."""
import gc
import weakref

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data():
    return np.array([[1, 2, 1], [3, 1, 2], [1, 1, 4], [2, 3, 1], [1, 2, 2], [4, 1, 1]], dtype=np.float32)


def _model(**options):
    settings = dict(n_components=2, batch_size=3, numeric_mode="identical")
    settings.update(options)
    return ml.IncrementalPCA(**settings)


@pytest.mark.parametrize("whiten", [False, True])
def test_ipca_public_methods_shapes_and_running_count(whiten):
    model = _model(whiten=whiten)
    scores = model.fit_transform(_data())
    assert np.asarray(scores).shape == (6, 2)
    assert np.asarray(model.transform(_data())).shape == (6, 2)
    assert np.asarray(model.inverse_transform(scores)).shape == (6, 3)
    assert model.partial_fit(_data()) is model
    assert model.n_samples_seen_ == 12


def test_ipca_refused_component_count_leaves_no_new_fit():
    model = _model().fit(_data())
    model.set_params(batch_size=None, n_components=4)
    with pytest.raises(ValueError, match="n_components"):
        model.fit(_data())
    assert model.batch_size_ == 15  # 5 * n_features, published before the count is refused


def test_ipca_input_and_query_width_refusals():
    with pytest.raises(ValueError):
        _model().fit(np.ones(3, dtype=np.float32))
    model = _model().fit(_data())
    with pytest.raises(ValueError, match="features"):
        model.transform(np.ones((2, 4), dtype=np.float32))


def test_ipca_partial_fit_ignores_fit_batch_size_and_keeps_running_count():
    model = _model(n_components=None, batch_size=1)
    assert model.partial_fit(_data()[:3]) is model
    assert model.n_components_ == 3 and model.n_samples_seen_ == 3
    assert model.partial_fit(_data()[3:]) is model
    assert model.n_samples_seen_ == 6


@pytest.mark.parametrize("field", ["components_", "mean_", "explained_variance_"])
def test_ipca_query_reads_an_assigned_fitted_array(field):
    model = _model(whiten=True).fit(_data())
    before = np.asarray(model.transform(_data())).copy()
    changed = np.asarray(getattr(model, field)) * (np.float32(2) if field != "mean_" else np.float32(0))
    setattr(model, field, changed)
    after = np.asarray(model.transform(_data()))
    assert not np.array_equal(before, after)
    np.testing.assert_array_equal(np.asarray(getattr(model, field)), changed)


def test_ipca_resident_records_do_not_keep_model_alive():
    model = _model().fit(_data())
    model.transform(_data())
    reference = weakref.ref(model)
    del model
    gc.collect()
    assert reference() is None
