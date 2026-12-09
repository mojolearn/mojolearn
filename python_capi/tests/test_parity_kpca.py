# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): KernelPCA's public boundary as the old test_kpca_native_boundary.py checked it
(bindings/mojolearn/tests/ at e8b04101e1^): output shapes for linear, rbf and precomputed kernels; a callable kernel
refused without being called; 0-d text arrays and false containers admitted as parameter values; a value that is not
a number refused; an assigned short fitted array refused before any kernel read; a fit that keeps answering after the
caller drops its rows and an assigned eigenvectors_ read by the next query. The kernels, centering and eigen
identities are src/checks/native_tests/kpca_native.mojo. The old door's legacy entries, descriptor tables, Python
scalar hooks, kernel table keys, eigensolver acquisition and image metadata were mechanisms of the old package and are
gone with it.

PARALLEL PLAN: independent tests (own estimators): `pytest -n <cores>`."""
import gc

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data():
    return np.array([[1, 2, 1], [3, 1, 2], [1, 1, 4], [2, 3, 1], [1, 2, 2], [4, 1, 1]], dtype=np.float32)


def _model(**options):
    settings = dict(n_components=2, kernel="linear", numeric_mode="identical")
    settings.update(options)
    return ml.KernelPCA(**settings)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "precomputed"])
def test_kpca_public_method_shapes(kernel):
    x = _data()
    source = x @ x.T if kernel == "precomputed" else x  # the Gram matrix is the input of a precomputed kernel
    model = _model(kernel=kernel)
    assert np.asarray(model.fit_transform(source)).shape == (6, 2)
    assert np.asarray(model.transform(source[:2])).shape == (2, 2)
    assert model.fit(source) is model


def test_kpca_callable_kernel_is_refused_without_calling_it():
    calls = []

    class Kernel:
        def __call__(self, *args):
            calls.append("call")
            raise AssertionError("Python kernel called")

    with pytest.raises((NotImplementedError, TypeError), match="callable|native kernel|kernel"):
        _model(kernel=Kernel()).fit(_data())
    assert calls == []


@pytest.mark.parametrize("dtype", ["U", "S"])
def test_kpca_zero_dimensional_text_scalars_convert(dtype):
    model = _model(n_components=np.array("2", dtype=dtype), gamma=np.array("0.5", dtype=dtype),
                   degree=np.array("3", dtype=dtype), coef0=np.array("1.0", dtype=dtype),
                   kernel=np.str_("linear"), eigen_solver=np.array("auto"))
    assert np.asarray(model.fit_transform(_data())).shape == (6, 2)
    assert np.asarray(model.transform(_data()[:2])).shape == (2, 2)


@pytest.mark.parametrize("value", [False, None, 0, "", [], (), {}, set(), np.array([0]), np.array([""])])
def test_kpca_false_options_keep_container_truth(value):
    assert _model(fit_inverse_transform=value, kernel_params=value, remove_zero_eig=value).fit(_data()) is not None


@pytest.mark.parametrize("field", ["gamma", "n_components", "degree", "coef0"])
def test_kpca_a_value_that_is_not_a_number_is_refused(field):
    with pytest.raises(ValueError):
        _model(gamma=0.5, **{field: "bad-number"}).fit(_data())


@pytest.mark.parametrize("field,shape", [("eigenvalues_", (0,)), ("eigenvectors_", (5, 2))])
def test_kpca_assigned_short_storage_is_refused(field, shape):
    model = _model().fit(_data())
    setattr(model, field, np.ones(shape, dtype=np.float32))
    with pytest.raises(ValueError, match="shorter|cover the fitted row|is empty"):
        model.transform(_data()[:2])


def test_kpca_fit_keeps_answering_and_an_assigned_array_reaches_the_next_query():
    x = _data()
    model = _model().fit(x)
    query = _data()[:2]
    before = np.asarray(model.transform(query)).copy()
    del x
    gc.collect()
    np.testing.assert_array_equal(np.asarray(model.transform(query)), before)
    vectors = np.asarray(model.eigenvectors_).copy()
    model.eigenvectors_ = vectors
    np.testing.assert_array_equal(np.asarray(model.transform(query)), before)
    model.eigenvectors_ = vectors * np.float32(2)
    np.testing.assert_allclose(np.asarray(model.transform(query)), before * 2, rtol=2e-5, atol=2e-5)
