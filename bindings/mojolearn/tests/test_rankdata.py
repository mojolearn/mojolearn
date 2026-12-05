# SPDX-License-Identifier: Apache-2.0
"""mojolearn.rankdata at the Python API boundary (lane flowsom-1, 2026-11-29): scipy.stats.rankdata's documented
values, every method against a NumPy oracle (no SciPy), the axes, the NaN policies and the refusals. The kernels'
exact checks are native (checks/native_tests/prep_rankdata_check.mojo)."""
import numpy as np
import pytest

import mojolearn


def _oracle(v, method):
    """scipy.stats.rankdata on a 1-D float array without NaN, by NumPy (the stable sort's order)."""
    v = np.asarray(v, dtype=np.float32).astype(np.float64)
    order = np.argsort(v, kind="stable")
    ordinal = np.empty(len(v), dtype=np.float64)
    ordinal[order] = np.arange(1, len(v) + 1)
    if method == "ordinal":
        return ordinal
    sv = v[order]
    lo = np.searchsorted(sv, v, side="left") + 1
    hi = np.searchsorted(sv, v, side="right")
    if method == "min":
        return lo.astype(np.float64)
    if method == "max":
        return hi.astype(np.float64)
    if method == "average":
        return (lo + hi) / 2.0
    return np.searchsorted(np.unique(sv), v) + 1.0


def test_documented_values():
    a = [0, 2, 3, 2]
    assert np.array_equal(mojolearn.rankdata(a), [1, 2.5, 4, 2.5])
    assert np.array_equal(mojolearn.rankdata(a, method="min"), [1, 2, 4, 2])
    assert np.array_equal(mojolearn.rankdata(a, method="max"), [1, 3, 4, 3])
    assert np.array_equal(mojolearn.rankdata(a, method="dense"), [1, 2, 3, 2])
    assert np.array_equal(mojolearn.rankdata(a, method="ordinal"), [1, 2, 4, 3])
    assert np.array_equal(mojolearn.rankdata([[0, 2, 2], [3, 2, 5]]), [1, 3, 3, 5, 3, 6])
    assert np.array_equal(mojolearn.rankdata([[0, 2, 2], [3, 2, 5]], axis=1), [[1, 2.5, 2.5], [2, 1, 3]])
    r = np.asarray(mojolearn.rankdata([0, 2, 3, np.nan, -2, np.nan], nan_policy="omit"))
    assert np.array_equal(r, [2, 3, 4, np.nan, 1, np.nan], equal_nan=True)
    assert np.all(np.isnan(np.asarray(mojolearn.rankdata([0, 2, 3, np.nan, -2, np.nan]))))


@pytest.mark.parametrize("method", ["average", "min", "max", "dense", "ordinal"])
def test_methods_against_the_oracle(method):
    rng = np.random.default_rng(1)
    A = np.round(rng.normal(size=(300, 7)), 1).astype(np.float32)
    flat = np.asarray(mojolearn.rankdata(A, method))
    assert flat.dtype == np.float32 and flat.shape == (A.size,)
    assert np.array_equal(flat, _oracle(A.ravel(), method))
    rows = np.asarray(mojolearn.rankdata(A, method, axis=-1))
    assert rows.shape == A.shape
    assert np.array_equal(rows, np.stack([_oracle(r, method) for r in A]))
    cols = np.asarray(mojolearn.rankdata(A, method, axis=0))
    assert np.array_equal(cols, np.stack([_oracle(c, method) for c in A.T]).T)
    big = np.round(rng.normal(size=5000), 1).astype(np.float32)   # several sorted chunks
    assert np.array_equal(np.asarray(mojolearn.rankdata(big, method)), _oracle(big, method))


def test_nan_policies_by_row():
    A = np.array([[1, np.nan, 0], [2, 2, 1]], dtype=np.float32)
    r = np.asarray(mojolearn.rankdata(A, axis=1))
    assert np.all(np.isnan(r[0])) and np.array_equal(r[1], [2.5, 2.5, 1])
    o = np.asarray(mojolearn.rankdata(A, axis=1, nan_policy="omit"))
    assert np.array_equal(o, [[2, np.nan, 1], [2.5, 2.5, 1]], equal_nan=True)
    with pytest.raises(ValueError, match="nan"):
        mojolearn.rankdata(A, nan_policy="raise")
    assert np.array_equal(mojolearn.rankdata([3, 1, np.inf], nan_policy="raise"), [2, 1, 3])


def test_refusals():
    with pytest.raises(ValueError, match="method"):
        mojolearn.rankdata([1, 2], method="first")
    with pytest.raises(ValueError, match="nan_policy"):
        mojolearn.rankdata([1, 2], nan_policy="skip")
    with pytest.raises(ValueError, match="out of bounds"):
        mojolearn.rankdata([1, 2], axis=1)
    with pytest.raises(ValueError, match="2-D"):
        mojolearn.rankdata(np.zeros((2, 2, 2), np.float32), axis=2)
