# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT PYTHON GIVES AND GETS BACK, IN SCIPY'S FORMS (audit w1000a): Rotation.align_vectors and RotationSpline answer Rotation
objects, None is an empty block, and a dia matrix of this library is taken where a sparse matrix is. The numbers are the core's,
judged by its verify tests; those here are worked by hand to tell one form from another."""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
H = 0.7071067811865476  # the sine and the cosine of 45 degrees


def test_align_vectors_answers_a_rotation():
    transform = ml.spatial.transform
    a, b = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]  # a quarter turn about z apart
    turn, rssd = transform.Rotation.align_vectors(a, b)
    assert isinstance(turn, transform.Rotation) and float(rssd) < 1e-7
    assert np.allclose(turn.apply([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    turn, rssd, sensitivity = transform.Rotation.align_vectors(a, b, return_sensitivity=True)
    assert isinstance(turn, transform.Rotation) and np.shape(sensitivity) == (3, 3)


def test_a_spline_answers_rotations_at_order_0_alone():
    transform = ml.spatial.transform
    spline = transform.RotationSpline([0.0, 1.0], [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, H, H]])
    there = spline(1.0)
    assert isinstance(there, transform.Rotation)
    assert np.allclose(there.as_quat(), [0.0, 0.0, H, H], atol=1e-12)
    rate = spline(0.5, order=1)  # a quarter turn in a unit of time
    assert not isinstance(rate, transform.Rotation) and np.allclose(rate, [0.0, 0.0, 1.5707963267948966], atol=1e-12)


def test_reduce_answers_a_rotation_and_the_numbers_asked_for():
    transform = ml.spatial.transform
    group = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]  # no turn, and half a turn about z
    turns = transform.Rotation.from_quat(group)
    least = turns.reduce(group)  # (each is undone by itself: two rotations of no angle)
    assert isinstance(least, transform.Rotation) and np.shape(least.as_quat()) == (2, 4)
    assert np.allclose(least.magnitude(), [0.0, 0.0], atol=1e-12)
    least, left, right = turns.reduce(group, return_indices=True)
    assert isinstance(least, transform.Rotation) and np.asarray(left).tolist() == [0, 1] and right is None
    least, left, right = turns.reduce(right=group, return_indices=True)
    assert left is None and np.asarray(right).tolist() == [0, 1]


def test_none_is_an_empty_block():
    made = ml.sparse.block_array([[[[1.0, 2.0]], None], [None, [[3.0]]]], format="csr")
    assert [int(n) for n in made.shape] == [2, 3]
    assert np.asarray(made.indices).tolist() == [0, 1, 2] and np.asarray(made.data).tolist() == [1.0, 2.0, 3.0]


def test_a_dia_matrix_of_ours_is_taken():
    lower = ml.sparse.tril(ml.sparse.eye(2, format="dia"), format="csr")
    assert np.asarray(lower.indices).tolist() == [0, 1] and np.asarray(lower.data).tolist() == [1.0, 1.0]


def test_a_bsr_matrix_of_ours_is_refused_in_words():
    blocks = ml.sparse.kron([[1.0]], [[1.0, 2.0]], format="bsr")
    with pytest.raises(TypeError, match="make it with format='csr'"):
        ml.sparse.tril(blocks)
