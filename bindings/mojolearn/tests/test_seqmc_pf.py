# SPDX-License-Identifier: Apache-2.0
"""mojolearn.seqmc.ParticleFilter and its models at the Python API boundary (lane nf-particle-hmm, 2026-12-01):
parameters, admission and refusals, the shapes and types of the results. The filter is checked against the Kalman
filter natively (seqmc/checks/pf_suite.mojo); no reference library is computed here."""
import numpy as np
import pytest

from mojolearn import seqmc

Y = np.array([0.3, -0.5, 1.2, 0.8, 0.1, -0.9, -1.4, -0.2], dtype=np.float32)


def _gpu_installation():
    from mojolearn import _backend
    return _backend._CPU_ONLY is None


def test_defaults_match_particles():
    pf = seqmc.ParticleFilter(seqmc.StochVol())
    assert (pf.N, pf.resampling, pf.ESSrmin, pf.auxiliary, pf.store_history, pf.verbose, pf.qmc, pf.collect) == (
        100, "systematic", 0.5, False, False, False, False, None)
    sv = seqmc.StochVol()
    assert (sv.mu, sv.rho, sv.sigma) == (-1.02, 0.9702, 0.178)
    lg = seqmc.LinearGauss()
    assert (lg.sigmaX, lg.sigmaY, lg.rho, lg.sigma0) == (1.0, 0.2, 0.9, None)


def test_single_filter_shapes():
    pf = seqmc.ParticleFilter(seqmc.LinearGauss(), N=64, random_state=1)
    assert pf.filter(Y) is pf
    assert isinstance(pf.logLt_, float)
    assert np.asarray(pf.logLts_).shape == (8,)
    assert np.asarray(pf.logLts_)[-1] == pf.logLt_
    assert np.asarray(pf.ESSs_).shape == (8,)
    flags = np.asarray(pf.rs_flags_)
    assert flags.shape == (8,) and flags.dtype == np.int64 and flags[0] == 0
    assert np.asarray(pf.means_).shape == (8, 1) and np.asarray(pf.vars_).shape == (8, 1)
    assert np.all(np.asarray(pf.vars_) >= 0.0)
    assert np.asarray(pf.X_).shape == (64, 1)
    lw = np.asarray(pf.lw_)
    assert lw.shape == (64,)
    assert abs(np.log(np.exp(lw - lw.max()).sum()) + lw.max()) < 1e-3


def test_batch_and_models():
    batch = np.stack([Y, -Y, 0.5 * Y]).reshape(3, 8, 1)
    pf = seqmc.ParticleFilter(seqmc.LinearGauss(), N=32, random_state=2).filter(batch)
    assert np.asarray(pf.logLt_).shape == (3,)
    assert np.asarray(pf.means_).shape == (3, 8, 1)
    mv = seqmc.MVLinearGauss(F=np.eye(2) * 0.9, G=np.array([[1.0, 0.5]]), covX=np.eye(2) * 0.2,
                             covY=np.array([[0.3]]))
    pf = seqmc.ParticleFilter(mv, N=32, auxiliary=True, resampling="stratified").filter(Y.reshape(8, 1))
    assert np.asarray(pf.means_).shape == (8, 2)
    pf = seqmc.ParticleFilter(seqmc.BearingsOnly(), N=32).filter(np.full(8, 0.5, dtype=np.float32))
    assert np.asarray(pf.X_).shape == (32, 4)


def test_same_seed_same_bits():
    a = seqmc.ParticleFilter(seqmc.StochVol(), N=50, random_state=5).filter(Y)
    b = seqmc.ParticleFilter(seqmc.StochVol(), N=50, random_state=5).filter(Y)
    np.testing.assert_array_equal(np.asarray(a.X_), np.asarray(b.X_))
    assert a.logLt_ == b.logLt_


def test_refusals():
    with pytest.raises(ValueError, match="resampling"):
        seqmc.ParticleFilter(seqmc.StochVol(), resampling="multinomial").filter(Y)
    with pytest.raises(ValueError, match="store_history"):
        seqmc.ParticleFilter(seqmc.StochVol(), store_history=True).filter(Y)
    with pytest.raises(TypeError, match="model"):
        seqmc.ParticleFilter(object()).filter(Y)
    with pytest.raises(ValueError, match="finite"):
        seqmc.ParticleFilter(seqmc.StochVol()).filter(np.array([0.1, np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="rho"):
        seqmc.ParticleFilter(seqmc.StochVol(rho=1.0)).filter(Y)
    with pytest.raises(ValueError, match="numbers per step"):
        seqmc.ParticleFilter(seqmc.LinearGauss()).filter(np.zeros((8, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="random_state"):
        seqmc.ParticleFilter(seqmc.StochVol(), random_state=np.random.default_rng(0)).filter(Y)


@pytest.mark.skipif(not _gpu_installation(), reason="needs a GPU installation")
def test_devices_agree():
    a = seqmc.ParticleFilter(seqmc.StochVol(), N=300, random_state=3, device="gpu").filter(Y)
    b = seqmc.ParticleFilter(seqmc.StochVol(), N=300, random_state=3, device="cpu").filter(Y)
    np.testing.assert_array_equal(np.asarray(a.X_), np.asarray(b.X_))
    np.testing.assert_array_equal(np.asarray(a.logLts_), np.asarray(b.logLts_))
