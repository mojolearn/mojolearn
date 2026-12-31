# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PYTHON'S OPERATORS AND A[..] ON THE SPARSE MATRIX TYPES (lane w1238): which method each one is, and SciPy as the outside
judge of the answer. What the core computes is its verify tests' (identity.w1238.*, sparse.array_*)."""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")

DENSE = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]])
OTHER = np.array([[4.0, 0.0, 1.0], [5.0, 3.0, 0.0]])
KINDS = ["csr", "csc", "coo", "bsr", "dia"]


def _pair(kind, dense=DENSE):
    return getattr(ml.sparse, kind + "_array")(dense), getattr(sp, kind + "_array")(dense)


@pytest.mark.parametrize("kind", KINDS + ["dok", "lil"])
def test_arrays_are_scipys(kind):
    ours, theirs = _pair(kind)
    assert ours.shape == theirs.shape and ours.nnz == theirs.nnz
    assert ours.toarray().tolist() == DENSE.tolist()
    if kind in ("csr", "csc", "bsr"):
        assert ours.indices.tolist() == theirs.indices.tolist() and ours.indptr.tolist() == theirs.indptr.tolist()
        assert ours.data.tolist() == theirs.data.tolist()


@pytest.mark.parametrize("kind", KINDS)
def test_operators_are_methods(kind):
    (a, a_), (b, b_) = _pair(kind), _pair(kind, OTHER)
    x = np.array([1.0, 2.0, 3.0])
    assert (a @ x).tolist() == (a_ @ x).tolist()
    assert (x[:2] @ a).tolist() == (x[:2] @ a_).tolist()
    assert (a @ b.T).toarray().tolist() == (a_ @ b_.T).toarray().tolist()
    for ours, theirs in ((a + b, a_ + b_), (a - b, a_ - b_), (a * b, a_ * b_), (a * 2.0, a_ * 2.0), (2.0 * a, 2.0 * a_),
                         (a / 2.0, a_ / 2.0), (-a, -a_), (abs(-a), abs(-a_)), (a ** 2, a_ ** 2)):
        assert ours.toarray().tolist() == theirs.toarray().tolist()


def test_the_older_classes_have_no_star():
    a = ml.sparse.csr_matrix(DENSE)
    with pytest.raises(TypeError):
        a * a
    assert a.multiply(a).toarray().tolist() == (DENSE * DENSE).tolist()


@pytest.mark.parametrize("key", [
    (slice(None), 1), (1, slice(None)), (slice(0, 2), slice(1, None)), ([1, 0], slice(None)), (slice(None), [2, 0]),
    (slice(None), np.array([True, False, True]))])
def test_rows_and_columns(key):
    got = ml.sparse.csr_array(DENSE)[key]
    assert got.toarray().reshape(-1).tolist() == DENSE[key].reshape(-1).tolist()


def test_places():
    a = ml.sparse.csr_array(DENSE)
    assert float(a[1, 2]) == 4.0 and float(a[-1, 0]) == 0.0
    assert a[[0, 1], [1, 2]].tolist() == [2.0, 4.0]
    with pytest.raises(IndexError):
        a[5, 0]


def test_a_matrix_is_built_and_converted_once():
    a = ml.sparse.lil_array((2, 3))
    a[0, 1] = 5.0
    a[1, :] = [7.0, 0.0, 8.0]
    assert a.tocsr().toarray().tolist() == [[0.0, 5.0, 0.0], [7.0, 0.0, 8.0]]
    assert a.nnz == 3


def test_a_type_is_taken_where_a_sparse_matrix_is():
    a = ml.sparse.csr_array(np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32))
    x, info = ml.sparse.linalg.cg(a, np.array([4.0, 5.0], dtype=np.float32))
    assert info == 0 and np.allclose(x, [1.0, 2.0], atol=1e-4)
    assert ml.sparse.hstack([a, a]).shape == (2, 4)
