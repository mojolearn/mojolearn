# SPDX-License-Identifier: Apache-2.0
"""PCA, TruncatedSVD and PolynomialCountSketch at the Python boundary, through the shipped adapter over the C library
(audit parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's tests (bindings/mojolearn/tests/, last held at e8b04101e1^): test_pca_full_surface,
test_pca_whitening_surface and test_pcs_native_boundary. These keep the exception classes and words the public
calls give and the order of the boundary's refusals; the core's own refusal functions are checked natively in
src/checks/native_tests/parity_pca.mojo and pcs_contract.mojo. Expected values are literals the old tests asserted or
the outputs of a second call of the same estimator (no NumPy math). Independent tests (pytest -n <cores>).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _identical_column():
    return ml.column()["numeric_mode"] == "identical"


# ---- PCA / TruncatedSVD (old test_pca_full_surface)

@pytest.mark.skipif(not _identical_column(), reason="outside identical the wide full fit is refused first "
                    "(parity_pca.mojo shape case 0)")
def test_full_component_bound_refused_before_the_fit():
    with pytest.raises(ValueError, match="cannot exceed min"):
        ml.PCA(4, svd_solver="full").fit(np.ones((3, 8), dtype=np.float32))


@pytest.mark.parametrize("kwargs", [dict(svd_solver="arpack"), dict(tol=1e-4)])
def test_pca_refuses_arpack_by_name(kwargs):
    x = np.arange(24, dtype=np.float32).reshape(8, 3)
    with pytest.raises(NotImplementedError, match="arpack|ARPACK"):
        ml.PCA(2, **kwargs).fit(x)


@pytest.mark.parametrize("kwargs", [dict(algorithm="arpack"), dict(tol=1e-4)])
def test_truncated_svd_refuses_arpack_by_name(kwargs):
    x = np.arange(24, dtype=np.float32).reshape(8, 3)
    with pytest.raises(NotImplementedError, match="arpack|ARPACK"):
        ml.TruncatedSVD(2, **kwargs).fit(x)


# ---- PCA whitening input (old test_pca_whitening_surface)

def test_whitened_pca_refuses_nan_input_at_fit_transform_and_inverse():
    x = np.random.default_rng(6).random((8, 2), dtype=np.float32)
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="Input X contains NaN"):
        ml.PCA(2, whiten=True).fit(bad)
    model = ml.PCA(2, whiten=True).fit(x)
    with pytest.raises(ValueError, match="Input X contains NaN"):
        model.transform(bad)
    with pytest.raises(ValueError, match="Input X contains NaN"):
        model.inverse_transform(bad)


# ---- PolynomialCountSketch (old test_pcs_native_boundary)

def _pcs_data():
    return np.array([[1, 2, 1], [3, 1, 2], [1, 1, 4], [2, 3, 1]], dtype=np.float32)


def _pcs(**options):
    settings = dict(degree=3, n_components=16, gamma=0.5, coef0=1.0, random_state=7)
    settings.update(options)
    return ml.PolynomialCountSketch(**settings)


def _same_hashes(a, b):
    assert np.asarray(a.indexHash_).tobytes() == np.asarray(b.indexHash_).tobytes()
    assert np.asarray(a.bitHash_).tobytes() == np.asarray(b.bitHash_).tobytes()


@pytest.mark.parametrize("seed", [0, 7, -1, (1 << 160) + 7, -((1 << 170) + 5)])
def test_pcs_arbitrary_precision_seed_uses_its_low_word(seed):
    _same_hashes(_pcs(random_state=seed).fit(_pcs_data()), _pcs(random_state=seed & 0xFFFFFFFF).fit(_pcs_data()))


def test_pcs_randomstate_consumes_exactly_one_seed_word():
    state = np.random.RandomState(4)
    reference = np.random.RandomState(4)
    word = int(reference.randint(0, 2**31, size=1)[0])
    _same_hashes(_pcs(random_state=state).fit(_pcs_data()), _pcs(random_state=word).fit(_pcs_data()))
    assert state.randint(0, 2**31, size=5).tolist() == reference.randint(0, 2**31, size=5).tolist()


def test_pcs_integer_seed_subclass_is_refused_before_conversion():
    calls = []

    class Seed(int):
        def __int__(self):
            calls.append("int")
            return 7

        def __index__(self):
            calls.append("index")
            return 7

        def __and__(self, other):
            calls.append("and")
            return 7

    with pytest.raises(TypeError, match="exact int|callbacks"):
        _pcs(random_state=Seed(7)).fit(_pcs_data())
    assert calls == []


def test_pcs_fit_does_not_convert_gamma_until_the_query():
    model = _pcs(gamma="invalid")
    assert model.fit(_pcs_data()) is model
    with pytest.raises(TypeError, match="gamma.*native real"):
        model.transform(_pcs_data())


def test_pcs_size_refusal_precedes_coef0_conversion_and_publishes_nothing():
    model = _pcs(degree=0, coef0="invalid")
    with pytest.raises(ValueError, match="degree and n_components must be >= 1"):
        model.fit(_pcs_data())
    assert not hasattr(model, "indexHash_")
    assert not hasattr(model, "n_features_in_")
