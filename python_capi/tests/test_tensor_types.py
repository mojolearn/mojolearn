# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Python forms of mojolearn.tensor's answers (lane w1362): a (weights, factors) tuple, a (core, factors) tuple and a list of
cores, each with to_tensor, and a decomposition given back as one argument. The numbers are judged by verify
(core/schema/verify_lanes.d/tensor_w1362.json); here the forms are."""
import pickle

import numpy as np
import pytest

import mojolearn_capi as ml

X = np.array([[3.0, 4.0], [6.0, 8.0]], dtype=np.float32)  # (1, 2) o (3, 4)


def near(got):
    return got.shape == X.shape and np.abs(np.asarray(got) - X).max() < 1e-4


def test_a_cp_decomposition_is_a_pair_that_goes_back_as_one_argument():
    made = ml.tensor.parafac(X, 1, return_errors=True)
    weights, factors = made
    assert made.weights is weights and made.factors is factors
    assert [f.shape for f in factors] == [(2, 1), (2, 1)] and made.errors.ndim == 1
    assert near(made.to_tensor())
    assert near(ml.tensor.cp_to_tensor(made)) and near(ml.tensor.cp_to_tensor((weights, factors)))
    assert not near(ml.tensor.cp_to_tensor((2 * np.asarray(weights), factors)))  # (the fault: weights that are not the answer's)
    assert near(ml.tensor.cp_to_tensor((None, factors)))  # (the weights are ones here)
    with pytest.raises(TypeError, match=r"cp_tensor must be a \(weights, factors\) pair, got ndarray"):
        ml.tensor.cp_to_tensor(X)


def test_a_tucker_decomposition_is_a_pair_that_goes_back_as_one_argument():
    ml.tensor.partial_tucker(X, 1, modes=[0])  # (its answer has no to_tensor, and must not take tucker's away)
    made = ml.tensor.tucker(X, 1)
    core, factors = made
    assert core.shape == (1, 1) and len(factors) == 2
    assert near(made.to_tensor()) and near(ml.tensor.tucker_to_tensor((core, factors)))


def test_parafac2_is_a_tuple_of_three_with_a_projection_a_slice():
    slices = [X, np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]], dtype=np.float32)]
    made = ml.tensor.parafac2(slices, 1, n_iter_max=16)
    weights, factors, projections = made
    assert made.weights is weights and made.projections is projections and not hasattr(made, "errors")
    assert [f.shape for f in factors] == [(2, 1), (1, 1), (2, 1)] and [p.shape for p in projections] == [(2, 1), (3, 1)]


def test_a_train_is_a_list_of_cores_with_to_tensor():
    made = ml.tensor.tensor_train(X, 1)
    assert isinstance(made, list) and [c.shape for c in made] == [(1, 2, 1), (1, 2, 1)]
    assert near(made.to_tensor()) and near(ml.tensor.tt_to_tensor(made)) and near(ml.tensor.tt_to_tensor(list(made)))
    assert type(pickle.loads(pickle.dumps(made))) is list
    assert near(ml.tensor.tensor_ring(X, 1).to_tensor())
    assert ml.tensor.tensor_train_matrix(X, 1).to_tensor().shape == (2, 2)
