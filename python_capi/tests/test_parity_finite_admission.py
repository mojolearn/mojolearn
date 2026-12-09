# SPDX-License-Identifier: Apache-2.0
"""Non-finite input refused at fit and at a query, in every admitted layout, through the shipped adapter over the C
library (audit parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_parallel_finite_scan.py (last held at e8b04101e1^). The
word-position sweep of the scans is native (src/checks/native_tests/finite_scan.mojo); these small fixtures keep the
Python buffer admission: C order, Fortran order, float64 and a row-strided view each reach the core's finite check,
and a finite input fits to the same bits in every float32 layout. Expected values are the C-order fit's own outputs.
Independent tests, no shared state (pytest -n <cores>).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ROWS, COLS = 32, 8
LAYOUTS = ("c", "f", "f64", "strided")


def _x(dtype=np.float32):
    return np.random.default_rng(7).standard_normal((ROWS, COLS)).astype(dtype)


def _layout(x, layout):
    if layout == "c":
        return np.ascontiguousarray(x)
    if layout == "f":
        return np.asfortranarray(x)
    if layout == "f64":
        return np.ascontiguousarray(x, dtype=np.float64)
    wide = np.zeros((ROWS * 2, COLS), dtype=x.dtype)
    wide[::2] = x
    return wide[::2]


def _target():
    return np.arange(ROWS, dtype=np.float32) % 7


def _fitters():
    y = _target()
    return {
        "ridge": lambda X: ml.Ridge().fit(X, y),
        "kmeans": lambda X: ml.KMeans(n_clusters=3, n_init=1, random_state=0).fit(X),
        "pca": lambda X: ml.PCA(n_components=4).fit(X),
    }


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("estimator", sorted(_fitters()))
def test_fit_refuses_nonfinite_admitted_layout(estimator, layout, bad):
    base = _x()
    base[ROWS // 2, COLS // 2] = bad
    with pytest.raises(Exception, match=r"(?i)nan|inf|finite"):
        _fitters()[estimator](_layout(base, layout))


@pytest.mark.parametrize("estimator", ["kmeans", "pca"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_query_refuses_nonfinite_admitted_layout(estimator, layout):
    X = _x()
    model = _fitters()[estimator](X)
    Q = X.copy()
    Q[ROWS // 2, COLS // 2] = np.nan
    with pytest.raises(Exception, match=r"(?i)nan|inf|finite"):
        (model.predict if estimator == "kmeans" else model.transform)(_layout(Q, layout))


@pytest.mark.parametrize("layout", ["c", "f", "strided"])
def test_finite_layouts_fit_the_same(layout):
    X = _x()
    y = _target()
    ref = np.asarray(ml.Ridge().fit(X, y).coef_)
    got = np.asarray(ml.Ridge().fit(_layout(X, layout), y).coef_)
    assert got.dtype == ref.dtype and got.tobytes() == ref.tobytes(), layout
