# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PYTHON'S OPERATORS AND A[..] ON THE SPARSE MATRIX TYPES (lane w1238): which method each one is, and SciPy as the outside
judge of the answer. What the core computes is its verify tests' (identity.w1238.*, sparse.array_*)."""
import copy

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


SQUARE = np.array([[1.0, 2.0], [0.0, 3.0]])


def test_the_star_of_the_older_classes_is_the_matrix_product():
    a, a_ = ml.sparse.csr_matrix(SQUARE), sp.csr_matrix(SQUARE)
    x = np.array([5.0, 7.0])
    assert (a * a).toarray().tolist() == (a_ * a_).toarray().tolist()
    assert (a * x).tolist() == (a_ * x).tolist() and (x * a).tolist() == (x * a_).tolist()
    assert (a * 2).toarray().tolist() == (2 * a).toarray().tolist() == (2.0 * SQUARE).tolist()
    for n in (0, 1, 3):
        made = a ** n
        assert type(made) is type(a) and made.toarray().tolist() == (a_ ** n).toarray().tolist()
    assert a.multiply(a).toarray().tolist() == (SQUARE * SQUARE).tolist()
    assert a.power(2).toarray().tolist() == (SQUARE * SQUARE).tolist()


@pytest.mark.parametrize("kind", KINDS)
def test_comparisons(kind):
    (a, a_), (b, b_) = _pair(kind), _pair(kind, OTHER)
    for ours, theirs in ((a == b, a_ == b_), (a != b, a_ != b_), (a < b, a_ < b_), (a > b, a_ > b_), (a <= b, a_ <= b_),
                         (a >= b, a_ >= b_), (a > 2, a_ > 2), (a != 0, a_ != 0)):
        assert ours.toarray().tolist() == theirs.toarray().astype(int).tolist()
    assert (a == None) is False and len({a, b}) == 2  # noqa: E711
    with pytest.raises(ValueError):
        bool(a == b)


def test_the_kinds_of_an_answer():
    (coo, coo_), (dia, dia_), (csr, _) = _pair("coo"), _pair("dia"), _pair("csr")
    assert (coo + coo).format == (coo_ + coo_).format == "csr"
    assert (dia + dia).format == (dia_ + dia_).format == "dia" and (dia + csr).format == "csr"
    assert csr.asformat("csc").format == "csc" and type(csr.asformat("csc")) is ml.sparse.csc_array
    assert csr.asformat("csr") is csr and csr.asformat(None) is csr
    with pytest.raises(ValueError):
        csr.asformat("cube")


@pytest.mark.parametrize("name", ["max", "min"])
def test_extremes(name):
    ours, theirs = _pair("csr", DENSE - 3.0 * (DENSE > 0))
    assert float(getattr(ours, name)()) == getattr(theirs, name)()
    for axis in (0, 1):
        made, wanted = getattr(ours, name)(axis=axis), sp.coo_array(getattr(theirs, name)(axis=axis))
        assert type(made) is ml.sparse.coo_array and made.toarray().reshape(-1).tolist() == wanted.toarray().reshape(-1).tolist()
        assert np.asarray(getattr(ours, "arg" + name)(axis=axis)).tolist() == np.asarray(
            getattr(theirs, "arg" + name)(axis=axis)).reshape(-1).tolist()


@pytest.mark.parametrize("name", ["sin", "tan", "arcsin", "arctan", "sinh", "tanh", "arcsinh", "arctanh", "rint", "sign", "expm1",
                                  "log1p", "deg2rad", "rad2deg", "floor", "ceil", "trunc", "sqrt"])
def test_functions_of_each_number(name):
    ours, theirs = _pair("csr", DENSE / 8.0)
    assert np.allclose(getattr(ours, name)().toarray(), getattr(theirs, name)().toarray(), rtol=1e-14, atol=0)


def test_what_the_methods_answer():
    ours, theirs = _pair("csr", SQUARE)
    assert [p.tolist() for p in ours.nonzero()] == [p.tolist() for p in theirs.nonzero()]
    assert ours.diagonal(k=1).tolist() == theirs.diagonal(k=1).tolist() and float(ours.trace(offset=1)) == 2.0
    old = ml.sparse.csr_matrix(SQUARE)
    assert old.getrow(1).toarray().tolist() == [[0.0, 3.0]] and old.getcol(1).toarray().tolist() == [[2.0], [3.0]]
    assert ours.shape == (2, 2)


@pytest.mark.parametrize("kind", ["dok", "lil"])
def test_places_noted_are_one_set(kind, monkeypatch):
    a, a_ = getattr(ml.sparse, kind + "_array")((40, 50)), np.zeros((40, 50))
    calls, own = [], type(a).set
    monkeypatch.setattr(type(a), "set", lambda self, *args: (calls.append(1), own(self, *args))[1])
    for k in range(200):
        i, j = (7 * k) % 40, (11 * k) % 50
        a[i, j] = a_[i, j] = float(k % 5)
    assert not calls
    twin = copy.copy(a)
    assert twin.toarray().tolist() == a_.tolist() and a.nnz == np.count_nonzero(a_) and len(calls) == 1
    a[0, 0] = 9
    assert float(a[0, 0]) == 9.0 and float(twin[0, 0]) == a_[0, 0]
    with pytest.raises(IndexError):
        a[40, 0] = 1.0


def test_a_whole_number_fills_a_row():
    a = ml.sparse.csr_array(DENSE)
    a[0, :] = 5
    assert a.toarray().tolist() == [[5.0, 5.0, 5.0], [0.0, 3.0, 4.0]]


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
