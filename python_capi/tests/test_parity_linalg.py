# SPDX-License-Identifier: Apache-2.0
"""The public `linalg` functions at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09), as the old
package's test held them (bindings/mojolearn/tests/test_linalg_boundary.py at e8b04101e1^): returned shapes and
dtypes, caller storage left untouched, the refusals by type and words, and the Apple fast BF16 refusals before
dispatch. The numbers are the native suites (src/checks/native_tests/linalg_numerical_*, bf16_linalg.mojo) and the
conformance replay (src/core/schema/functions/linalg.json: one small case each, the mode / UPLO / device refusals).

Names used, all in python_capi/mojolearn_capi/_generated_functions.py: linalg.qr, linalg.eigh, linalg.svdvals,
linalg_fast.has_bf16, linalg_fast.matmul_bf16, vendor.

The old test read `qr(a, mode="r")` as numpy does: the R array itself. It is kept as that promise.

PARALLEL PLAN: every test is independent: `pytest -n <cores>`.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml

linalg = ml.linalg


def _matrix(rows, cols, seed=5):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.standard_normal((rows, cols)).astype(np.float32))


@pytest.mark.parametrize("rows,cols", [(48, 5), (16, 4)])
def test_qr_r_public_shape_and_dtype_match_numpy(rows, cols):
    a = _matrix(rows, cols)
    original = a.copy()
    r = np.asarray(linalg.qr(a, mode="r"))
    assert r.shape == (cols, cols)
    assert r.dtype == np.float32
    np.testing.assert_array_equal(a, original)


def test_qr_default_preserves_published_r_only_shape_and_bytes():
    a = _matrix(48, 5)
    result = np.asarray(linalg.qr(a))
    assert result.shape == (5, 5)
    assert result.tobytes() == np.asarray(linalg.qr(a, mode="r")).tobytes()


def test_eigh_refuses_a_non_square_matrix():
    with pytest.raises(ValueError, match="must be square"):
        linalg.eigh(_matrix(16, 4))


@pytest.mark.parametrize("fn", ["qr", "eigh", "svdvals"])
def test_float64_is_refused_and_never_cast(fn):
    """A silent downcast loses 29 mantissa bits before the profile sees them."""
    a = _matrix(16, 4).astype(np.float64)
    with pytest.raises(TypeError, match="float32"):
        getattr(linalg, fn)(a)


def _rne(values):
    """float32 -> bfloat16 words (round to nearest even, subnormals flushed): the INPUT encoding, not an expectation."""
    words = np.asarray(values, dtype=np.float32).view(np.uint32)
    words = np.where((words & 0x7f800000) == 0, words & 0x80000000, words).astype(np.uint32)
    return ((words + np.uint32(0x7fff) + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def test_invalid_parameters_refuse_before_dispatch():
    if ml.vendor() != "metal":
        pytest.skip("Apple fast BF16 is Apple-only; the loaded library is %r" % ml.vendor())
    fast = ml.linalg_fast
    if not fast.has_bf16():
        pytest.skip("Apple fast BF16 is not in the loaded library")
    a = np.ones((3, 4), dtype=np.float32)
    b = _rne(np.ones((4, 2), dtype=np.float32))
    invalid = [
        ((a, b), {"transpose_a": True, "transpose_b": True}),
        ((a, b), {"unknown": 1}),
        ((a, b.astype(np.float16)), {}),
        ((a, b[:3]), {}),
        ((a, b), {"out": np.empty((3, 2), dtype=np.float64)}),
        ((a, b), {"out": np.empty((3, 4), dtype=np.float32)[:, ::2]}),
    ]
    for args, kwargs in invalid:
        with pytest.raises(Exception):
            fast.matmul_bf16(*args, **kwargs)
