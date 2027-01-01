# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""splu's SuperLU given back to splu_solve as `factor` (lane w1437): the Python half, the object that owns the RESULT and the arrays
that read its bytes. The solves themselves are checks/native_tests/sparse_factor_handle.mojo's. By hand: A = [[4, 1], [2, 3]] and the
right side (5, 10) have x = (0.5, 3); A^T has (-0.5, 3.5)."""
import copy
import gc

import numpy as np
import pytest

from mojolearn_capi.sparse import linalg

A = np.array([[4, 1], [2, 3]], dtype=np.float32)
B = np.array([5, 10], dtype=np.float32)


def solve(lu, factor, trans="N"):
    return linalg.splu_solve(lu.L, lu.U, lu.perm_r, lu.perm_c, B, trans, factor=factor).tolist()


@pytest.mark.parametrize("make", [lambda: linalg.splu(A, permc_spec="NATURAL"), lambda: linalg.factorized(A),
                                  lambda: linalg.spilu(A, drop_tol=0.0, permc_spec="NATURAL")])
def test_a_factorization_is_solved_with_many_times(make):
    lu = make()
    for _ in range(3):
        assert solve(lu, lu) == pytest.approx([0.5, 3.0], rel=1e-6)  # (factorized orders the columns itself: thirds appear)
        assert solve(lu, lu, "T") == pytest.approx([-0.5, 3.5], rel=1e-6)
    assert solve(lu, None) == solve(lu, lu)


def test_the_arrays_outlive_the_object():
    lu = linalg.splu(A, permc_spec="NATURAL")
    data, column = lu.L.data, lu.U.indices[1:]
    del lu
    gc.collect()
    assert data.tolist() == [1.0, 0.5, 1.0]
    assert column.tolist() == [1, 1]


def test_a_copy_holds_the_fields_and_no_factorization():
    lu = linalg.splu(A, permc_spec="NATURAL")
    deep = copy.deepcopy(lu)
    assert solve(deep, None) == [0.5, 3.0]
    with pytest.raises(TypeError, match="factor is a copy"):
        solve(deep, deep)
    del deep
    gc.collect()
    assert solve(lu, lu) == [0.5, 3.0]


def test_another_value_is_refused_by_the_library():
    lu = linalg.splu(A, permc_spec="NATURAL")
    with pytest.raises(TypeError, match="factor is"):
        solve(lu, "lu")
    with pytest.raises(TypeError, match="factor is not what"):
        solve(lu, 7)
