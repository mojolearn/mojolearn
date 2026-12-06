# SPDX-License-Identifier: Apache-2.0
"""mojolearn.conformal split conformal prediction at the Python API boundary (lane nf-conformal, 2026-12-01):
parameters, admission and refusals, the arrays returned. The expected values are hand-solved (the same cases as
conformal/checks/conformal_suite.mojo, which checks the kernels exactly)."""
import math

import numpy as np
import pytest

import mojolearn
from mojolearn import conformal

Y_CAL = [1.0, 2.0, 3.0, 4.0]
P_CAL = [1.5, 2.0, 2.0, 5.0]


def test_interval_shape_and_values():
    iv = np.asarray(conformal.split_conformal_interval([10.0, 0.0], Y_CAL, P_CAL, confidence_level=[0.5, 0.9]))
    assert iv.shape == (2, 2, 2) and iv.dtype == np.float64
    assert iv[0, :, 0].tolist() == [9.0, 11.0]
    assert iv[1, :, 0].tolist() == [-1.0, 1.0]
    # 0.9 of four rows asks for rank 5: the largest score without allow_infinite_bounds
    assert iv[0, :, 1].tolist() == [9.0, 11.0]


def test_interval_infinite_bounds():
    iv = np.asarray(conformal.split_conformal_interval([10.0], Y_CAL, P_CAL, confidence_level=0.9,
                                                       allow_infinite_bounds=True))
    assert math.isinf(iv[0, 0, 0]) and iv[0, 0, 0] < 0 and math.isinf(iv[0, 1, 0]) and iv[0, 1, 0] > 0


def test_interval_normalized():
    iv = np.asarray(conformal.split_conformal_interval([10.0], Y_CAL, P_CAL, confidence_level=0.5,
                                                       conformity_score="residual_normalized", sigma=[2.0],
                                                       sigma_conformalize=[0.5, 1.0, 2.0, 1.0]))
    assert iv[0, :, 0].tolist() == [8.0, 12.0]


def test_interval_refusals():
    with pytest.raises(ValueError, match="confidence_level"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, confidence_level=1.0)
    with pytest.raises(ValueError, match="conformity_score"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, conformity_score="gamma")
    with pytest.raises(ValueError, match="sigma"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, conformity_score="residual_normalized")
    with pytest.raises(ValueError, match="sigma"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, sigma=[1.0])
    with pytest.raises(ValueError, match="positive"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, conformity_score="residual_normalized",
                                           sigma=[1.0], sigma_conformalize=[1.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="rows"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL[:3])
    with pytest.raises(ValueError, match="finite"):
        conformal.split_conformal_interval([float("nan")], Y_CAL, P_CAL)
    # device="gpu" (lane tfix2-misc): refused only where there is no GPU. The conformal family gained its GPU
    # column after this test was written (2775932a0f, conformal GPU-gap: _CONF_HAS_GPU), so on a GPU installation
    # the call runs there and answers the host column's words.
    if str(mojolearn.vendor()) == "cpu":
        with pytest.raises(ValueError, match="gpu|GPU"):
            conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, device="gpu")
    else:
        gpu = np.asarray(conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, device="gpu"))
        cpu = np.asarray(conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, device="cpu"))
        assert gpu.tobytes() == cpu.tobytes()
    with pytest.raises(TypeError):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, allow_infinite_bounds=1)


PROBA_CAL = [[0.5, 0.25, 0.25], [0.125, 0.625, 0.25], [0.75, 0.125, 0.125]]
Y_CLS = [1, 0, 0]
PROBA_TEST = [[0.5, 0.25, 0.25], [0.25, 0.25, 0.5]]


def test_set_lac():
    sets = np.asarray(conformal.split_conformal_set([[0.625, 0.375], [0.5, 0.5]], [0, 1, 1],
                                                    [[0.75, 0.25], [0.5, 0.5], [0.875, 0.125]], confidence_level=0.5))
    assert sets.shape == (2, 2, 1) and sets.dtype == np.uint8
    assert sets[:, :, 0].tolist() == [[1, 0], [1, 1]]


def test_set_aps_and_raps():
    aps = np.asarray(conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, confidence_level=0.5,
                                                   conformity_score="aps"))
    assert aps[:, :, 0].tolist() == [[1, 1, 0], [1, 0, 1]]
    raps = np.asarray(conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, confidence_level=0.5,
                                                    conformity_score="raps", k_reg=1, lambda_reg=0.25))
    assert raps[0, :, 0].tolist() == [1, 1, 0]


def test_set_randomized_repeats_under_a_seed():
    a = np.asarray(conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, confidence_level=0.5,
                                                 conformity_score="aps", include_last_label="randomized",
                                                 random_state=5))
    b = np.asarray(conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, confidence_level=0.5,
                                                 conformity_score="aps", include_last_label="randomized",
                                                 random_state=5))
    assert a.tolist() == b.tolist()


def test_set_refusals():
    with pytest.raises(ValueError, match="class indices"):
        conformal.split_conformal_set(PROBA_TEST, [1, 0, 3], PROBA_CAL)
    with pytest.raises(ValueError, match="class indices"):
        conformal.split_conformal_set(PROBA_TEST, [1, 0, 0.5], PROBA_CAL)
    with pytest.raises(ValueError, match="columns"):
        conformal.split_conformal_set([[0.5, 0.5]], Y_CLS, PROBA_CAL)
    with pytest.raises(ValueError, match="include_last_label"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="aps",
                                      include_last_label="sometimes")
    with pytest.raises(ValueError, match="k_reg"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="raps", k_reg=-1)
    with pytest.raises(ValueError, match="lambda_reg"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="raps", lambda_reg=-0.1)
    with pytest.raises(TypeError, match="random_state"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="aps",
                                      include_last_label="randomized", random_state=1.5)


def test_metrics():
    iv = np.array([[0.0, 2.0], [0.0, 2.0]])
    assert np.asarray(conformal.regression_coverage_score([1.0, 5.0], iv)).tolist() == [0.5]
    assert np.asarray(conformal.regression_mean_width_score(np.array([[0.0, 2.0], [1.0, 2.0]]))).tolist() == [1.5]
    sets = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    assert np.asarray(conformal.classification_coverage_score([0, 1], sets)).tolist() == [0.5]
    assert np.asarray(conformal.classification_mean_width_score(np.array([[1, 1], [1, 0]], dtype=bool))).tolist() == [1.5]
    with pytest.raises(TypeError, match="C-contiguous"):
        conformal.regression_coverage_score([1.0, 5.0], iv.astype(np.float32))
    with pytest.raises(ValueError, match="shape"):
        conformal.regression_mean_width_score(np.zeros((2, 3)))


def test_metrics_read_back_the_functions_output():
    iv = conformal.split_conformal_interval([10.0, 0.0], Y_CAL, P_CAL, confidence_level=[0.5, 0.9])
    assert np.asarray(conformal.regression_coverage_score([10.5, 3.0], iv)).tolist() == [0.5, 0.5]
    assert np.asarray(conformal.regression_mean_width_score(iv)).tolist() == [2.0, 2.0]
