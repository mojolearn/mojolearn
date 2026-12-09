# SPDX-License-Identifier: Apache-2.0
"""The manifold estimators at the Python boundary (audit parity-tests E, chunk 4): what the old package's
bindings/mojolearn/tests/test_manifold_device_boundary.py, test_manifold_installed_contract.py and
test_manifold_native_lifecycle.py (last at e8b04101e1^) checked there and no current file did:

- the default device is this installation's column (vendor_used(), get_params()["device"] None);
- the public module path, the numeric_mode default, fit returning self, set_params returning self, fit_transform /
  transform answering float32 arrays of (n_samples, n_components), embedding_, Isomap's reconstruction_error a float,
  and a passive user subclass inheriting the methods and answering the same;
- X admission refusals (scalar, 1-D, no rows, no columns, complex) and the ignored y's checks (its length, NaN or
  infinity, complex), in the core's words (src/core/admitted_f32_plan.mojo, x_decomp/decomp_families_host_admit.mojo
  `manifold_ignored_y`);
- transform before fit is NotFittedError and never runs the input's Python protocol.

The other column's device refusal is the conformance replay (python_capi/tests/test_conformance.py
test_digest_device_and_numeric_mode, each class's 'device' row); a result without NumPy is test_runtime.py
test_without_numpy. The old tests' two-device process (a CPU binary beside the GPU one, the activity record, the
_check_both device twin), the fitted-tracking envelope around user overrides, the after-fit callback hook and the
_ManifoldMatrix owner are mechanisms of the old package and are not ported. No expected value is computed.

PARALLEL PLAN: every test is independent (its own estimators, no shared state, no file written), so
`pytest -n <cores>` splits them over every core."""
import importlib

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

CASES = [("ClassicalMDS", {}), ("Isomap", {"n_neighbors": 2}),
         ("LocallyLinearEmbedding", {"n_neighbors": 3}),
         ("MDS", {"max_iter": 2, "n_init": 1}),
         ("TSNE", {"perplexity": 2, "max_iter": 2, "init": "random"})]
DEVICE_CASES = [("UMAP", dict(n_neighbors=8, n_epochs=30, random_state=3, init="random")),
                ("TSNE", dict(perplexity=8.0, max_iter=60, random_state=3)),
                ("Isomap", dict(n_neighbors=8)),
                ("LocallyLinearEmbedding", dict(n_neighbors=8, random_state=3)),
                ("MDS", dict(max_iter=40, random_state=3)),
                ("ClassicalMDS", dict())]
ids = [c[0] for c in CASES]


def _x():
    return np.random.default_rng(17).normal(size=(8, 4)).astype(np.float32)


def _array_result(result):
    result = np.asarray(result)
    assert result.shape == (8, 2)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()


@pytest.mark.parametrize("name, settings", DEVICE_CASES, ids=[c[0] for c in DEVICE_CASES])
def test_default_device_is_this_installations_device(name, settings):
    x = np.random.default_rng(9).random((72, 5), dtype=np.float32)
    model = getattr(ml, name)(**settings)
    assert np.asarray(model.fit_transform(x)).shape[0] == len(x)
    assert model.vendor_used() == ml.vendor()
    assert model.get_params()["device"] is None


@pytest.mark.parametrize("name, settings", CASES, ids=ids)
def test_public_path_and_numeric_mode_default(name, settings):
    cls = getattr(ml, name)
    assert getattr(importlib.import_module(ml.__name__ + ".manifold"), name) is cls
    assert cls().get_params()["numeric_mode"] is None
    assert cls(numeric_mode=ml.numeric_mode()).get_params()["numeric_mode"] == ml.numeric_mode()

    class Passive(cls):
        pass

    assert Passive.fit is cls.fit and Passive.fit_transform is cls.fit_transform


@pytest.mark.parametrize("name, settings", CASES, ids=ids)
def test_methods_return_self_and_float32_arrays(name, settings):
    cls = getattr(ml, name)
    x = _x()
    model = cls(**settings)
    assert model.fit(x) is model
    assert type(model.get_params()) is dict
    assert model.set_params(n_components=2) is model
    _array_result(model.fit_transform(x))
    _array_result(model.embedding_)
    if name in ("Isomap", "LocallyLinearEmbedding"):
        _array_result(model.transform(x))
    if name == "Isomap":
        assert type(model.reconstruction_error()) is float

    class Passive(cls):
        pass

    _array_result(Passive(**settings).fit_transform(x))


@pytest.mark.parametrize("name, settings", CASES, ids=ids)
@pytest.mark.parametrize("x, message", [
    (np.array(1, dtype=np.float32), "2D|2-D"),
    (np.ones(3, dtype=np.float32), "2D|2-D"),
    (np.empty((0, 3), dtype=np.float32), "0 sample"),
    (np.empty((3, 0), dtype=np.float32), "0 feature"),
    (np.ones((3, 2), dtype=np.complex64), "[Cc]omplex"),
], ids=["scalar", "1d", "no-rows", "no-columns", "complex"])
def test_input_refusals(name, settings, x, message):
    with pytest.raises((ValueError, TypeError), match=message):
        getattr(ml, name)(**settings).fit(x)


@pytest.mark.parametrize("name, settings", CASES, ids=ids)
def test_ignored_target_is_still_checked(name, settings):
    cls = getattr(ml, name)
    x = np.ones((6, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        cls(**settings).fit(x, np.zeros(5, dtype=np.float64))
    with pytest.raises(ValueError, match="NaN or infinity"):
        cls(**settings).fit(x, np.full(6, np.inf, dtype=np.float64))
    with pytest.raises(ValueError, match="[Cc]omplex"):
        cls(**settings).fit(x, np.ones(6, dtype=np.complex128))


@pytest.mark.parametrize("name", ["Isomap", "LocallyLinearEmbedding"])
def test_transform_before_fit_is_refused_before_the_input_protocol(name):
    calls = []

    class Input:
        def __array__(self, *args, **kwargs):
            calls.append("array")
            raise AssertionError("input protocol ran")

    with pytest.raises(ml.NotFittedError):
        getattr(ml, name)().transform(Input())
    assert calls == []
