# SPDX-License-Identifier: Apache-2.0
"""NMF at the Python boundary: what the old package's bindings/mojolearn/tests/test_nmf_native_boundary.py (last at
e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 5): the public methods' returned
shapes and attribute types for every init and solver, the ignored W and H of a non-custom init, a refused fit that
publishes no fitted attribute, a transform that leaves the fitted attributes as they were, an unknown solver or init
refused, and a non-array X refused.

The factor values, the inverse, the refusal texts of the core and the regularization are the native checks
src/checks/native_tests/nmf_native.mojo and nmf_contract.mojo. No expected value is computed with NumPy: NumPy only
lays out inputs; expected values are the old tests' literals or equalities of two calls.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data():
    return np.array([[1, 2, 1], [3, 1, 2], [1, 1, 4], [2, 3, 1], [1, 2, 2], [4, 1, 1]], dtype=np.float32)


def _model(**settings):
    options = dict(n_components=2, init="random", solver="cd", max_iter=3, random_state=7, numeric_mode="identical")
    options.update(settings)
    return ml.NMF(**options)


@pytest.mark.parametrize("init", ["random", "nndsvd", "nndsvda", "nndsvdar", "custom"])
@pytest.mark.parametrize("solver", ["cd", "mu"])
def test_public_methods_shapes_and_attribute_types(init, solver):
    # old: test_nmf_public_methods_do_not_call_legacy_python_entries (its public half)
    model = _model(init=init, solver=solver)
    kwargs = {"W": np.ones((6, 2), dtype=np.float32), "H": np.ones((2, 3), dtype=np.float32)} if init == "custom" else {}
    scores = model.fit_transform(_data(), **kwargs)
    assert np.asarray(scores).shape == (6, 2)
    assert np.asarray(model.transform(_data())).shape == (6, 2)
    assert np.asarray(model.inverse_transform(scores)).shape == (6, 3)
    assert isinstance(model.n_iter_, (int, np.integer))
    assert isinstance(model.reconstruction_err_, (float, np.floating))


def test_noncustom_initialization_ignores_w_and_h():
    # old: test_noncustom_initialization_does_not_inspect_ignored_w_and_h: W and H given to a random init change nothing
    plain = _model().fit(_data())
    given = _model().fit(_data(), W=np.full((6, 2), 3.0, dtype=np.float32), H=np.full((2, 3), 5.0, dtype=np.float32))
    assert np.asarray(given.components_).tobytes() == np.asarray(plain.components_).tobytes()
    assert given.n_iter_ == plain.n_iter_


@pytest.mark.parametrize("invalid", [float("nan"), -1.0])
def test_refused_fit_publishes_no_fitted_attribute(invalid):
    # old: test_failed_input_keeps_mode_but_does_not_publish_fitted_outputs
    source = _data()
    source[0, 0] = invalid
    model = _model()
    with pytest.raises(ValueError, match="NaN|finite|Negative"):
        model.fit(source)
    for name in ("components_", "n_components_", "n_iter_", "n_features_in_", "reconstruction_err_"):
        with pytest.raises(AttributeError):
            getattr(model, name)


def test_transform_keeps_the_fitted_attributes():
    # old: test_fixed_h_transform_preserves_fitted_public_state
    model = _model().fit(_data())
    before = (model.n_iter_, model.reconstruction_err_, np.asarray(model.components_).copy())
    model.transform(_data())
    assert model.n_iter_ == before[0]
    assert model.reconstruction_err_ == before[1]
    assert np.asarray(model.components_).tobytes() == before[2].tobytes()


@pytest.mark.parametrize("field", ["solver", "init"])
def test_unknown_solver_or_init_is_refused(field):
    # old: test_invalid_native_array_options_do_not_call_numpy_formatters (the public refusal of an unknown word)
    with pytest.raises(ValueError):
        _model(**{field: "unsupported"}).fit(_data())


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_a_non_array_source_is_refused(method):
    # old: test_nmf_sparse_metadata_probe_never_calls_source_metaclass (the public refusal of an object that is no array)
    class Source:
        pass

    with pytest.raises((TypeError, ValueError)):
        getattr(_model(), method)(Source())
