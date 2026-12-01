# SPDX-License-Identifier: Apache-2.0
"""mojolearn.CategoricalHMM and mojolearn.GaussianHMM at the Python API boundary (lane nf-particle-hmm, 2026-12-01):
parameters, admission and refusals, the attributes and objects returned. The kernels are checked against
enumeration and closed forms natively (seqmc/checks/hmm_suite.mojo); no reference library is computed here."""
import math

import numpy as np
import pytest

import mojolearn
from mojolearn.seqmc import ConvergenceMonitor

SYM = np.array([0, 1, 1, 0, 2, 2, 1, 0, 0, 2, 1, 1], dtype=np.int64).reshape(-1, 1)
X = np.array([[0.1, 1.0], [0.3, 0.8], [5.2, 4.0], [4.9, 4.2], [0.2, 1.1], [5.1, 3.9], [0.0, 0.9], [5.0, 4.1]],
             dtype=np.float32)


def _gpu_installation():
    from mojolearn import _backend
    return _backend._CPU_ONLY is None


def test_defaults_match_hmmlearn():
    c = mojolearn.CategoricalHMM()
    assert (c.n_components, c.startprob_prior, c.transmat_prior, c.emissionprob_prior, c.n_features) == (
        1, 1.0, 1.0, 1.0, None)
    assert (c.algorithm, c.random_state, c.n_iter, c.tol, c.verbose, c.params, c.init_params, c.implementation) == (
        "viterbi", None, 10, 1e-2, False, "ste", "ste", "log")
    g = mojolearn.GaussianHMM()
    assert (g.covariance_type, g.min_covar, g.means_prior, g.means_weight, g.covars_prior, g.covars_weight) == (
        "diag", 1e-3, 0, 0, 1e-2, 1)
    assert (g.params, g.init_params, g.device) == ("stmc", "stmc", None)


def test_get_and_set_params():
    c = mojolearn.CategoricalHMM(n_components=3)
    p = c.get_params()
    assert p["n_components"] == 3 and p["algorithm"] == "viterbi"
    assert c.set_params(n_iter=4) is c and c.n_iter == 4
    with pytest.raises(ValueError, match="Invalid parameter"):
        c.set_params(bogus=1)


def test_categorical_fit_attributes():
    m = mojolearn.CategoricalHMM(n_components=2, n_iter=4, random_state=3)
    assert m.fit(SYM, [7, 5]) is m
    assert np.asarray(m.startprob_).shape == (2,) and np.asarray(m.startprob_).dtype == np.float64
    assert np.asarray(m.transmat_).shape == (2, 2)
    assert np.asarray(m.emissionprob_).shape == (2, 3)
    assert m.n_features == 3
    np.testing.assert_allclose(np.asarray(m.transmat_).sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(m.emissionprob_).sum(axis=1), 1.0, atol=1e-6)
    assert isinstance(m.monitor_, ConvergenceMonitor)
    assert 1 <= m.monitor_.iter <= 4 and isinstance(m.monitor_.converged, bool)
    assert len(np.asarray(m.monitor_.history)) == min(m.monitor_.iter, 2)


def test_inference_objects():
    m = mojolearn.CategoricalHMM(n_components=2, n_iter=3, random_state=0).fit(SYM)
    s = m.score(SYM)
    assert isinstance(s, float) and s < 0.0
    lp, post = m.score_samples(SYM)
    assert lp == s
    post = np.asarray(post)
    assert post.shape == (12, 2)
    np.testing.assert_allclose(post.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(m.predict_proba(SYM)), post)
    states = np.asarray(m.predict(SYM))
    assert states.shape == (12,) and states.dtype == np.int64
    logp, path = m.decode(SYM, algorithm="viterbi")
    assert isinstance(logp, float) and logp <= s + 1e-4
    np.testing.assert_array_equal(np.asarray(path), states)
    mp, mpath = m.decode(SYM, algorithm="map")
    np.testing.assert_array_equal(np.asarray(mpath), post.argmax(axis=1))
    assert mp == pytest.approx(post.max(axis=1).sum(), rel=1e-5)


def test_uniform_model_ties_to_lowest_state():
    m = mojolearn.CategoricalHMM(n_components=3)
    m.startprob_ = np.full(3, 1.0 / 3.0)
    m.transmat_ = np.full((3, 3), 1.0 / 3.0)
    m.emissionprob_ = np.full((3, 3), 1.0 / 3.0)
    m.n_features = 3
    np.testing.assert_array_equal(np.asarray(m.predict(SYM)), np.zeros(12))
    assert m.score(SYM) == pytest.approx(12 * math.log(1.0 / 3.0), rel=1e-5)


def test_gaussian_fit_and_covars_forms():
    g = mojolearn.GaussianHMM(n_components=2, n_iter=5).fit(X)
    assert np.asarray(g.means_).shape == (2, 2)
    cov = np.asarray(g.covars_)
    assert cov.shape == (2, 2, 2)
    assert np.all(cov[:, 0, 1] == 0.0) and np.all(np.diagonal(cov, axis1=1, axis2=2) > 0.0)
    s = g.score(X)
    g.covars_ = np.diagonal(cov, axis1=1, axis2=2).copy()  # the diagonal form, as hmmlearn's setter takes
    assert g.score(X) == s
    sph = mojolearn.GaussianHMM(n_components=2, covariance_type="spherical", n_iter=3).fit(X)
    c = np.asarray(sph.covars_)
    assert np.all(c[:, 0, 0] == c[:, 1, 1])


def test_refusals():
    with pytest.raises(ValueError, match="covariance_type"):
        mojolearn.GaussianHMM(covariance_type="full").fit(X)
    with pytest.raises(ValueError, match="verbose"):
        mojolearn.CategoricalHMM(verbose=True).fit(SYM)
    with pytest.raises(ValueError, match="random_state"):
        mojolearn.CategoricalHMM(random_state=np.random.RandomState(0)).fit(SYM)
    with pytest.raises(ValueError, match="sum to"):
        mojolearn.CategoricalHMM(n_components=2).fit(SYM, [5, 5])
    with pytest.raises(ValueError, match="symbols"):
        mojolearn.CategoricalHMM(n_components=2).fit(np.array([[0], [-1], [1]]))
    with pytest.raises(ValueError, match="finite"):
        mojolearn.GaussianHMM(n_components=2).fit(np.array([[0.0], [np.nan], [1.0]]))
    with pytest.raises(ValueError, match="Largest symbol"):
        mojolearn.CategoricalHMM(n_components=2, n_features=2).fit(SYM)
    with pytest.raises(ValueError, match="not fitted"):
        mojolearn.CategoricalHMM(n_components=2).predict(SYM)
    with pytest.raises(ValueError, match="algorithm"):
        mojolearn.CategoricalHMM(n_components=2, n_iter=1).fit(SYM).decode(SYM, algorithm="beam")


@pytest.mark.skipif(_gpu_installation(), reason="a GPU installation runs device='gpu'")
def test_gpu_refused_on_cpu_installation():
    with pytest.raises(ValueError):
        mojolearn.CategoricalHMM(n_components=2, device="gpu").fit(SYM)


@pytest.mark.skipif(not _gpu_installation(), reason="needs a GPU installation")
def test_devices_agree():
    a = mojolearn.GaussianHMM(n_components=2, n_iter=4, device="gpu").fit(X)
    b = mojolearn.GaussianHMM(n_components=2, n_iter=4, device="cpu").fit(X)
    np.testing.assert_array_equal(np.asarray(a.means_), np.asarray(b.means_))
    np.testing.assert_array_equal(np.asarray(a.transmat_), np.asarray(b.transmat_))
    assert a.score(X) == b.score(X)
