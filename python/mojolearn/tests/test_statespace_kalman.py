# SPDX-License-Identifier: Apache-2.0
"""mojolearn.statespace at the Python API boundary (lane nf-kalman, 2026-12-01): parameters, admission, refusals and
the objects returned. The expected values are hand-computed fixtures (a constant scalar state, unit variances: the
same closed forms statespace/checks/kalman_suite.mojo checks exactly)."""
import numpy as np
import pytest

from mojolearn import statespace
from mojolearn.statespace import ExtendedKalmanFilter, KalmanFilter, UnscentedKalmanFilter

STATIC = dict(transition_covariance=[[0.0]], observation_covariance=[[1.0]], initial_state_mean=[0.0],
              initial_state_covariance=[[1.0]])


def test_defaults_and_params():
    kf = KalmanFilter()
    assert kf.transition_matrices is None and kf.n_dim_state is None and kf.device is None
    assert kf.em_vars == ['transition_covariance', 'observation_covariance', 'initial_state_mean',
                          'initial_state_covariance']
    params = KalmanFilter(n_dim_state=2).get_params()
    assert params["n_dim_state"] == 2 and "device" in params
    kf2 = KalmanFilter().set_params(observation_covariance=[[2.0]])
    assert kf2.observation_covariance == [[2.0]]
    ukf = UnscentedKalmanFilter()
    assert ukf.alpha == 1.0 and ukf.beta == 2.0 and ukf.kappa == 0.0 and ukf.square_root is False
    assert ExtendedKalmanFilter().transition_model == "constant_velocity"
    assert statespace.__all__ == ["KalmanFilter", "ExtendedKalmanFilter", "UnscentedKalmanFilter"]


def test_filter_closed_form():
    means, covs = KalmanFilter(**STATIC).filter(np.ones((2, 1), dtype=np.float32))
    means, covs = np.asarray(means), np.asarray(covs)
    assert means.shape == (2, 1) and covs.shape == (2, 1, 1) and means.dtype == np.float32
    np.testing.assert_allclose(means[:, 0], [0.5, 2.0 / 3.0], rtol=1e-6)
    np.testing.assert_allclose(covs[:, 0, 0], [0.5, 1.0 / 3.0], rtol=1e-6)


def test_smooth_and_loglikelihood():
    means, covs = KalmanFilter(**STATIC).smooth(np.ones((2, 1), dtype=np.float32))
    np.testing.assert_allclose(np.asarray(means)[:, 0], [2.0 / 3.0, 2.0 / 3.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(covs)[:, 0, 0], [1.0 / 3.0, 1.0 / 3.0], rtol=1e-6)
    ll = KalmanFilter(**STATIC).loglikelihood(np.ones((1, 1), dtype=np.float32))
    assert isinstance(ll, float)
    # log N(1; 0, 2) = -(log(2 pi) + log 2 + 1/2) / 2
    assert ll == pytest.approx(-1.5155121234846453, rel=1e-6)


def test_missing_observation_is_nan():
    X = np.array([[1.0], [np.nan], [1.0]], dtype=np.float32)
    means, covs = KalmanFilter(**STATIC).filter(X)
    means = np.asarray(means)
    assert means[1, 0] == means[0, 0]
    np.testing.assert_allclose(means[2, 0], 2.0 / 3.0, rtol=1e-6)
    ll_gap = KalmanFilter(**STATIC).loglikelihood(X)
    ll_two = KalmanFilter(**STATIC).loglikelihood(np.ones((2, 1), dtype=np.float32))
    assert ll_gap == pytest.approx(ll_two, rel=1e-6)


def test_batch_shapes_and_per_filter_arrays():
    X = np.ones((3, 4, 1), dtype=np.float32)
    means, covs = KalmanFilter(**STATIC).filter(X)
    assert np.asarray(means).shape == (3, 4, 1) and np.asarray(covs).shape == (3, 4, 1, 1)
    ll = KalmanFilter(**STATIC).loglikelihood(X)
    assert np.asarray(ll).shape == (3,)
    per = dict(STATIC, observation_covariance=np.array([[[1.0]], [[2.0]], [[4.0]]], dtype=np.float32))
    means, _ = KalmanFilter(**per).filter(X)
    m = np.asarray(means)
    assert m[0, 0, 0] == pytest.approx(0.5) and m[1, 0, 0] == pytest.approx(1.0 / 3.0)
    one, _ = KalmanFilter(**STATIC).filter(X[0])
    np.testing.assert_array_equal(np.asarray(one), m[0])


def test_information_form():
    y, Y = KalmanFilter(transition_covariance=[[0.0]]).filter_information(
        np.ones((3, 1), dtype=np.float32), [0.0], [[0.0]])
    np.testing.assert_allclose(np.asarray(Y)[:, 0, 0], [1.0, 2.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(y)[:, 0], [1.0, 2.0, 3.0], rtol=1e-6)
    with pytest.raises(ValueError, match="both"):
        KalmanFilter().filter_information(np.ones((3, 1)), [0.0], None)


def test_refusals():
    kf = KalmanFilter(**STATIC)
    with pytest.raises(TypeError, match="masked"):
        kf.filter(np.ma.masked_array(np.ones((3, 1)), mask=[[0], [1], [0]]))
    with pytest.raises(ValueError, match="infinity"):
        kf.filter(np.array([[1.0], [np.inf]]))
    with pytest.raises(ValueError, match="time-varying"):
        KalmanFilter(transition_matrices=np.ones((5, 1, 1))).filter(np.ones((5, 1)))
    with pytest.raises(ValueError, match="n_dim_state"):
        KalmanFilter(transition_matrices=np.eye(2), n_dim_state=3).filter(np.ones((4, 2)))
    with pytest.raises(ValueError, match="at most 16"):
        KalmanFilter(n_dim_state=17).filter(np.ones((4, 1)))
    with pytest.raises(ValueError, match="innovation covariance"):
        KalmanFilter(observation_covariance=[[0.0]], initial_state_covariance=[[0.0]]).filter(np.ones((2, 1)))
    with pytest.raises(ValueError, match="finite"):
        KalmanFilter(transition_matrices=[[np.nan]]).filter(np.ones((2, 1)))


def test_nonlinear_filters():
    X = np.array([[10.0, 0.0], [10.5, 0.05], [11.1, 0.1]], dtype=np.float32)
    for cls in (ExtendedKalmanFilter, UnscentedKalmanFilter):
        for sq in (False, True):
            f = cls(observation_model="range_bearing", sensor_position=(-1.0, 0.0), square_root=sq)
            means, covs = f.filter(X)
            assert np.asarray(means).shape == (3, 4) and np.asarray(covs).shape == (3, 4, 4)
            assert isinstance(f.loglikelihood(X), float)
    means, _ = UnscentedKalmanFilter(transition_model="constant_turn", dt=0.5).filter(X)
    assert np.asarray(means).shape == (3, 5)
    with pytest.raises(TypeError, match="callables"):
        UnscentedKalmanFilter(transition_functions=lambda x: x).filter(X)
    with pytest.raises(ValueError, match="transition_model"):
        ExtendedKalmanFilter(transition_model="ballistic").filter(X)
    with pytest.raises(ValueError, match="2 observed components"):
        ExtendedKalmanFilter().filter(np.ones((3, 3)))
    with pytest.raises(ValueError, match="alpha"):
        UnscentedKalmanFilter(alpha=0.0).filter(X)
    with pytest.raises(ValueError, match="dt"):
        ExtendedKalmanFilter(dt=0.0).filter(X)


def test_device_word():
    with pytest.raises((ValueError, TypeError)):
        KalmanFilter(device="tpu").filter(np.ones((2, 1)))
    means, _ = KalmanFilter(**STATIC, device="cpu").filter(np.ones((2, 1), dtype=np.float32))
    np.testing.assert_allclose(np.asarray(means)[:, 0], [0.5, 2.0 / 3.0], rtol=1e-6)
