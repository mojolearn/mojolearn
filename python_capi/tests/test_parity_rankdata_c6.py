# SPDX-License-Identifier: Apache-2.0
"""mojolearn.rankdata at the Python boundary, through the shipped adapter over the C library (audit parity-tests E,
chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_rankdata.py (last held at e8b04101e1^): scipy.stats.rankdata's
documented values (literals), every method on a 300 x 7 matrix flattened, by row and by column and on 5,000 values
against stored ranks (src/checks/native_tests/fixtures/parity_rankdata_c6/ranks.json, written by
tools/oracle/gen_parity_rankdata_c6.py), the NaN policies by row and the refusals. The ranking body is native
(src/checks/native_tests/prep_rankdata_check.mojo). Independent tests (pytest -n <cores>).
"""
import json
import os

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "src", "checks",
                        "native_tests", "fixtures", "parity_rankdata_c6", "ranks.json")


def _ref():
    if not os.path.exists(_FIXTURE):
        pytest.skip("run tools/oracle/gen_parity_rankdata_c6.py --write first")
    with open(_FIXTURE) as f:
        return json.load(f)


def _eq(got, want):
    g = np.asarray(got, dtype=np.float64)
    w = np.asarray(want, dtype=np.float64)
    return g.shape == w.shape and np.array_equal(g, w, equal_nan=True)


def test_documented_values():
    a = [0, 2, 3, 2]
    assert _eq(ml.rankdata(a), [1, 2.5, 4, 2.5])
    assert _eq(ml.rankdata(a, method="min"), [1, 2, 4, 2])
    assert _eq(ml.rankdata(a, method="max"), [1, 3, 4, 3])
    assert _eq(ml.rankdata(a, method="dense"), [1, 2, 3, 2])
    assert _eq(ml.rankdata(a, method="ordinal"), [1, 2, 4, 3])
    assert _eq(ml.rankdata([[0, 2, 2], [3, 2, 5]]), [1, 3, 3, 5, 3, 6])
    assert _eq(ml.rankdata([[0, 2, 2], [3, 2, 5]], axis=1), [[1, 2.5, 2.5], [2, 1, 3]])
    nan = float("nan")
    assert _eq(ml.rankdata([0, 2, 3, nan, -2, nan], nan_policy="omit"), [2, 3, 4, nan, 1, nan])
    assert np.all(np.isnan(np.asarray(ml.rankdata([0, 2, 3, nan, -2, nan]))))


@pytest.mark.parametrize("method", ["average", "min", "max", "dense", "ordinal"])
def test_methods_against_the_stored_ranks(method):
    ref = _ref()
    A = np.asarray(ref["A"], dtype=np.float32)
    want = ref["methods"][method]
    flat = np.asarray(ml.rankdata(A, method))
    assert flat.dtype == np.float32 and flat.shape == (A.size,)
    assert _eq(flat, want["flat"])
    rows = np.asarray(ml.rankdata(A, method, axis=-1))
    assert rows.shape == A.shape and _eq(rows, want["rows"])
    assert _eq(ml.rankdata(A, method, axis=0), want["cols"])
    big = np.asarray(ref["big"], dtype=np.float32)  # several sorted chunks
    assert _eq(ml.rankdata(big, method), want["big"])


def test_nan_policies_by_row():
    nan = float("nan")
    A = np.array([[1, nan, 0], [2, 2, 1]], dtype=np.float32)
    r = np.asarray(ml.rankdata(A, axis=1))
    assert np.all(np.isnan(r[0])) and _eq(r[1], [2.5, 2.5, 1])
    assert _eq(ml.rankdata(A, axis=1, nan_policy="omit"), [[2, nan, 1], [2.5, 2.5, 1]])
    with pytest.raises(ValueError, match="nan"):
        ml.rankdata(A, nan_policy="raise")
    assert _eq(ml.rankdata([3, 1, float("inf")], nan_policy="raise"), [2, 1, 3])


def test_refusals():
    with pytest.raises(ValueError, match="method"):
        ml.rankdata([1, 2], method="first")
    with pytest.raises(ValueError, match="nan_policy"):
        ml.rankdata([1, 2], nan_policy="skip")
    with pytest.raises(ValueError, match="out of bounds"):
        ml.rankdata([1, 2], axis=1)
    with pytest.raises(ValueError, match="2-D"):
        ml.rankdata(np.zeros((2, 2, 2), np.float32), axis=2)
