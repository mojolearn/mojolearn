# SPDX-License-Identifier: Apache-2.0
"""The cross-entropy function's scalar reductions at the Python boundary through the C library: 'mean' and 'sum'
return a Python float equal to the fold of the 'none' rows (the ignored target -100 left out, 'mean' over the kept
rows), and `return_grad=True` returns the same loss with a (rows, classes) gradient.

Moved from the old package's test (audit parity-tests E, 2026-12-09): bindings/mojolearn/tests/
test_ne3_blocks_embedding_entries.py `test_cross_entropy_scalar_reductions_without_row_buffer` at e8b04101e1^ (the
same logits, targets and assertions; the old entry was mojolearn._training_impl.cross_entropy, the public function
is `cross_entropy`, python_capi/mojolearn_capi/_generated_functions.py). The expected value is a relation between
two calls of the product (the rows' fold), never a NumPy computation of the loss. The embedding refusals of the same
old file are the native check src/checks/native_tests/parity_ne3_embedding.mojo.

PARALLEL PLAN: the two cases are independent (no shared state), so `pytest -n <cores>` splits them.
"""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

X = np.array([[.2, .7, -.3], [.9, -.2, .5], [-.7, .8, .1], [.3, .1, .2]], dtype="f4")
Y = np.array([2, 0, -100, 1], dtype="i4")


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_cross_entropy_scalar_reductions_without_row_buffer(reduction):
    if ml.numeric_mode() != "identical":
        pytest.skip("the old test pinned numeric_mode='identical'")
    rows = ml.cross_entropy(X, Y, reduction="none", numeric_mode="identical")
    total = ml.cross_entropy(X, Y, reduction=reduction, numeric_mode="identical")
    assert isinstance(total, float)
    assert np.asarray(rows).shape == (4,)
    folded = math.fsum(float(v) for v in np.asarray(rows).reshape(-1))
    if reduction == "mean":
        folded /= 3  # three kept rows (the -100 target is ignored)
    assert total == pytest.approx(folded, rel=1e-6)
    loss, grad = ml.cross_entropy(X, Y, reduction=reduction, return_grad=True, numeric_mode="identical")
    assert loss == total
    assert np.asarray(grad).shape == (4, 3)
