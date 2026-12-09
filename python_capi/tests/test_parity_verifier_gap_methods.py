# SPDX-License-Identifier: Apache-2.0
"""Parity of the old bindings/mojolearn/tests/test_public_verifier_gap_methods.py (last held at e8b04101e1^) at the
Python boundary: the Theta variants' 2-D batch and 1-D single-series admission and returned shapes (the batch-equals-
single numerics are src/checks/native_tests/sequence_theta_variants.mojo), johnson_lindenstrauss_min_dim at three
points of its stated bound and its three refusals, and residual_dropout's refusal of a probability outside [0, 1).
The training vendor is python_capi/tests/test_runtime_functions.py `test_training_functions_report_the_library`.
Audit parity-tests E, chunk 1 (2026-12-09).

Independent tests (pytest -n <cores>). The JL dimensions are stored literals: int(4 ln n / (eps^2 / 2 - eps^3 / 3)),
written out by hand from that bound (n = 1: 0; n = 17, eps = 0.25: 11.3328534 / 0.0260416667 = 435.18; n = 1000,
eps = 0.4: 27.6310211 / 0.0586666667 = 470.98), never recomputed here.
"""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("name", ["DynamicTheta", "OptimizedTheta"])
def test_theta_variant_public_batch_and_single_shapes(name):
    # old: test_theta_variant_public_batch_and_single_shapes
    cls = getattr(ml, name)
    time = np.arange(48, dtype=np.float32)
    y = np.stack([20 + time * np.float32(0.1), 30 + time * np.float32(0.2)]).astype("f4")
    batch = np.asarray(cls(season_length=1, alpha=0.3).fit(y).predict(7)["mean"])
    single = np.asarray(cls(season_length=1, alpha=0.3).fit(y[0]).predict(7)["mean"])
    assert batch.shape == (2, 7)
    assert single.reshape(-1).shape == (7,)


@pytest.mark.parametrize("n,eps,want", [(1, 0.2, 0), (17, 0.25, 435), (1000, 0.4, 470)])
def test_johnson_lindenstrauss_dimension_matches_stated_bound(n, eps, want):
    # old: test_johnson_lindenstrauss_dimension_matches_stated_bound
    got = ml.johnson_lindenstrauss_min_dim(n, eps=eps)
    assert int(np.asarray(got).reshape(-1)[0]) == want


@pytest.mark.parametrize("n,eps,words", [(0, 0.2, "n_samples greater than zero"), (5, 0.0, "eps in ]0, 1["),
                                         (5, 1.0, "eps in ]0, 1[")])
def test_johnson_lindenstrauss_refuses_invalid_bound_parameters(n, eps, words):
    # old: test_johnson_lindenstrauss_refuses_invalid_bound_parameters (a ValueError, as scikit-learn's)
    with pytest.raises(ValueError) as e:
        ml.johnson_lindenstrauss_min_dim(n, eps=eps)
    assert words in str(e.value)


@pytest.mark.parametrize("probability", [-0.1, 1.0])
def test_residual_dropout_rejects_invalid_probability(probability):
    # old: test_residual_dropout_rejects_invalid_probability
    values = np.ones((2, 3), dtype="f4")
    # the core's words: training/residual_dropout_contract.mojo `residual_dropout_admit` ("p must be finite and in
    # [0,1)"); the old test held the class only, so the class is what is asserted
    with pytest.raises(ValueError):
        ml.training.residual_dropout(values, values, p=probability)
    with pytest.raises(ValueError):
        ml.training.residual_dropout_backward(values, p=probability)
