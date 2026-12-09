# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): `linalg.matmul` (profile mojolearn.identical.gemm.fp32.v1) and `linalg.matmul_int15`
at the Python boundary, as the old test_linalg_identity.py gate (arms REFUSALS, ORIENTATION, STRIDES, OUT,
INVARIANCE, FAST) and test_linalg_int15.py checked them (bindings/mojolearn/tests/ at e8b04101e1^): every refusal of
the door with its class and words; the three orientations, strided / reversed / Fortran operands, `out=` and row or
column slices give the same bits as the plain product (relations between the library's own calls, never a
tolerance); the fast column's mode discipline. The profile fields, one product and the both-transposes refusal are
the function conformance replay; the arithmetic against the oracle is native (src/checks/native_tests/oracle_linalg.mojo,
src/gemm/checks/gemm_device_check.mojo, gemm_int15_check_suite.mojo). The old CARD arm (hashes of the bench reference
card through tools/identity_trace_diff.py) is not ported: cross-column bits are the core verify.

PARALLEL PLAN: independent tests (own operands): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

linalg = ml.linalg
IDENTICAL = ml.column()["numeric_mode"] == "identical"


def _operands(m=6, k=200, n=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, k)).astype(np.float32), rng.standard_normal((k, n)).astype(np.float32)


def _bits(a):
    return np.ascontiguousarray(np.asarray(a)).view(np.uint32)


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(_bits(a), _bits(b))


def _extra():
    return {} if IDENTICAL else {"identical": False}


def test_refusals():
    a, b = _operands()
    kw = _extra()
    with pytest.raises(ValueError, match="three operations"):
        linalg.matmul(a, b, transpose_a=True, transpose_b=True, **kw)
    if IDENTICAL:
        with pytest.raises(TypeError, match="float32"):
            linalg.matmul(a.astype(np.float64), b.astype(np.float64))
    with pytest.raises(ValueError, match="must be 2-D"):
        linalg.matmul(a.ravel(), b, **kw)
    with pytest.raises(ValueError, match="no elements"):
        linalg.matmul(a[:0], b, **kw)
    with pytest.raises(ValueError, match="contracted extents disagree"):
        linalg.matmul(a, b[:199], **kw)
    good = np.empty((6, 5), dtype=np.float32)
    with pytest.raises(TypeError, match="out must be a numpy array"):
        linalg.matmul(a, b, out=[[0.0] * 5] * 6, **kw)
    with pytest.raises(TypeError, match="float32"):
        linalg.matmul(a, b, out=good.astype(np.float64), **kw)
    with pytest.raises(ValueError, match=r"want \(6, 5\)"):
        linalg.matmul(a, b, out=np.empty((5, 6), dtype=np.float32), **kw)
    with pytest.raises(ValueError, match="C-contiguous"):
        linalg.matmul(a, b, out=np.empty((5, 6), dtype=np.float32).T, **kw)
    ro = np.empty((6, 5), dtype=np.float32)
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        linalg.matmul(a, b, out=ro, **kw)


@pytest.mark.skipif(not IDENTICAL, reason="bit relations are promised in identical mode")
@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (7, 33, 5), (64, 200, 48), (3, 4097, 2)])
def test_orientations_are_one_product(m, k, n):
    a, b = _operands(m, k, n, seed=m + k + n)
    nn = linalg.matmul(a, b)
    assert np.asarray(nn).shape == (m, n) and np.asarray(nn).dtype == np.float32
    assert _same(linalg.matmul(a, np.ascontiguousarray(b.T), transpose_b=True), nn)
    assert _same(linalg.matmul(np.ascontiguousarray(a.T), b, transpose_a=True), nn)


@pytest.mark.skipif(not IDENTICAL, reason="bit relations are promised in identical mode")
def test_a_column_product_is_its_column_of_the_wide_product():
    a, b = _operands(9, 40, 8, seed=2)
    bt = np.ascontiguousarray(b.T)
    wide = np.asarray(linalg.matmul(a, bt, transpose_b=True))
    col = linalg.matmul(a, np.ascontiguousarray(bt[4:5]), transpose_b=True)
    assert np.asarray(col).shape == (9, 1) and _same(col, wide[:, 4:5])


@pytest.mark.skipif(not IDENTICAL, reason="bit relations are promised in identical mode")
def test_strided_operands_are_read_not_misread():
    a, b = _operands(12, 30, 7, seed=3)
    base = linalg.matmul(a, b)
    big = np.zeros((24, 60), np.float32)
    big[::2, ::2] = a
    view_a = big[::2, ::2]
    assert not view_a.flags["C_CONTIGUOUS"]
    assert _same(linalg.matmul(view_a, b), base)
    rev_a = a[::-1]
    assert _same(linalg.matmul(rev_a, b), linalg.matmul(np.ascontiguousarray(rev_a), b))
    f_a = np.asfortranarray(a)
    assert not f_a.flags["C_CONTIGUOUS"] and _same(linalg.matmul(f_a, b), base)
    assert _same(linalg.matmul(a.T, b, transpose_a=True), linalg.matmul(np.ascontiguousarray(a.T), b, transpose_a=True))
    view_b = np.zeros((30, 14), np.float32)
    view_b[:, ::2] = b
    assert _same(linalg.matmul(a, view_b[:, ::2]), base)


@pytest.mark.skipif(not IDENTICAL, reason="bit relations are promised in identical mode")
@pytest.mark.parametrize("m,k,n", [(6, 200, 5), (1, 1, 1), (17, 3, 31)])
def test_out_is_the_callers_array_and_the_same_bits(m, k, n):
    a, b = _operands(m, k, n, seed=4)
    alloc = linalg.matmul(a, b)
    out = np.full((m, n), np.nan, dtype=np.float32)
    got = linalg.matmul(a, b, out=out)
    assert got is out and not np.isnan(out).any() and _same(out, alloc)


@pytest.mark.skipif(not IDENTICAL, reason="bit relations are promised in identical mode")
def test_rows_and_columns_alone_are_their_slice_of_the_batch():
    a, b = _operands(32, 77, 16, seed=5)
    full = np.asarray(linalg.matmul(a, b))
    assert _same(linalg.matmul(a, b), full)
    for i in (0, 5, 31):
        assert _same(linalg.matmul(a[i:i + 1], b), full[i:i + 1])
    assert _same(linalg.matmul(a[8:24], b), full[8:24])
    rows = [3, 17, 3, 0]
    got = np.asarray(linalg.matmul(np.ascontiguousarray(a[rows]), b))
    for q, i in enumerate(rows):
        assert _same(got[q:q + 1], full[i:i + 1])
    assert _same(linalg.matmul(a, np.ascontiguousarray(b[:, 7:8])), full[:, 7:8])
    assert _same(linalg.matmul(a, np.ascontiguousarray(b[:, 4:12])), full[:, 4:12])


@pytest.mark.skipif(IDENTICAL, reason="the mode discipline of a fast column")
def test_fast_column_makes_no_identity_claim():
    assert linalg.profile()["identity_claimed"] is False
    a, b = _operands()
    with pytest.raises(RuntimeError):
        linalg.matmul(a, b)  # identical=True (the default) asks an identity the fast build does not make
    got = linalg.matmul(a, b, identical=False)
    assert np.asarray(got).shape == (6, 5) and np.asarray(got).dtype == np.float32 and np.isfinite(got).all()
    assert _same(linalg.matmul(a, b, identical=False), got)


def _vals(shape, seed):
    rng = np.random.default_rng(seed)
    mant = 1.0 + rng.integers(0, 1 << 20, size=shape) / float(1 << 20)
    e = rng.integers(-4, 4, size=shape)
    sign = np.where(rng.integers(0, 2, size=shape) == 1, -1.0, 1.0)
    return (sign * mant * np.ldexp(1.0, e)).astype(np.float32)  # input construction


def test_int15_contracted_extent_above_the_bound_is_refused_by_name():
    k = ml.linalg.INT15_MAX_K + 1 if hasattr(ml.linalg, "INT15_MAX_K") else 65537
    z = np.zeros((1, k), np.int8)
    with pytest.raises(Exception, match="65536"):
        linalg.matmul_int15((z, z, np.zeros(1, np.int32)), (z, z, np.zeros(1, np.int32)))


def test_int15_operands_of_the_wrong_kind_are_refused():
    x = _vals((3, 8), 5)
    with pytest.raises(TypeError):
        linalg.matmul_int15((x, x), x)
    hi, lo, _ = linalg.quantize_int15(x)
    with pytest.raises(ValueError):
        linalg.matmul_int15((hi, lo, np.zeros(4, np.int32)), x)
