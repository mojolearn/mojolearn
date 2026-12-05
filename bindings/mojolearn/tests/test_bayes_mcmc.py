# SPDX-License-Identifier: Apache-2.0
"""mojolearn.bayes samplers at the Python API boundary (lane nf-mcmc, 2026-12-01): parameters and their defaults,
admission and refusals, the objects returned and their shapes. The samplers' arithmetic is checked natively
(bayes/checks/sampler_checks.mojo: moments on a Gaussian target, device against host word for word); no reference
is computed here."""
import numpy as np
import pytest

from mojolearn import bayes

LOC = np.array([1.0, -1.0], dtype=np.float32)
COV = np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float32)
X = np.array([[0.1, 1.0], [0.5, -0.2], [-0.3, 0.4], [0.9, 0.1], [-0.6, -0.8], [0.2, 0.3]], dtype=np.float32)
Y = np.array([1.2, 0.4, -0.1, 1.5, -1.0, 0.6], dtype=np.float32)
YB = np.array([1, 0, 0, 1, 0, 1], dtype=np.float32)
Y8 = np.array([28, 8, -3, 7, -1, 1, 18, 12], dtype=np.float32)
S8 = np.array([15, 10, 16, 11, 9, 11, 10, 18], dtype=np.float32)


def _mvn():
    return bayes.MultivariateNormalModel(LOC, COV)


def test_defaults_follow_numpyro():
    n = bayes.NUTS(_mvn())
    assert (n.step_size, n.adapt_step_size, n.adapt_mass_matrix, n.dense_mass, n.target_accept_prob,
            n.max_tree_depth) == (1.0, True, True, False, 0.8, 10)
    h = bayes.HMC(_mvn())
    assert h.num_steps is None and h.trajectory_length == pytest.approx(2 * np.pi)
    m = bayes.MCMC(n, num_warmup=10, num_samples=20)
    assert (m.num_chains, m.thinning, m.postprocess_fn, m.chain_method, m.progress_bar, m.jit_model_args,
            m.device) == (1, 1, None, "parallel", True, False, None)
    assert bayes.RandomWalkMetropolis(_mvn()).scale == 1.0


def test_run_shapes_and_dtypes():
    m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=50, num_samples=40, num_chains=3)
    assert m.run(0) is None
    s = m.get_samples()
    assert list(s) == ["x"]
    x = np.asarray(s["x"])
    assert x.shape == (120, 2) and x.dtype == np.float32
    g = np.asarray(m.get_samples(group_by_chain=True)["x"])
    assert g.shape == (3, 40, 2)
    np.testing.assert_array_equal(g.reshape(120, 2), x)
    e = m.get_extra_fields()
    assert list(e) == ["diverging"] and np.asarray(e["diverging"]).shape == (120,)
    assert set(np.unique(np.asarray(e["diverging"]))) <= {0, 1}
    assert np.asarray(m.last_state["z"]).shape == (3, 2)
    assert np.asarray(m.last_state["step_size"]).shape == (3,)
    assert np.asarray(m.last_state["inverse_mass_matrix"]).shape == (3, 2)


def test_extra_fields():
    m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=30, num_samples=20, num_chains=2)
    m.run(1, extra_fields=("accept_prob", "num_steps", "tree_depth", "potential_energy"))
    e = m.get_extra_fields(group_by_chain=True)
    assert list(e) == ["accept_prob", "potential_energy", "diverging", "num_steps", "tree_depth"]
    acc = np.asarray(e["accept_prob"])
    assert acc.shape == (2, 20) and acc.dtype == np.float32 and np.all((acc >= 0) & (acc <= 1))
    assert np.asarray(e["num_steps"]).dtype == np.int64
    depth = np.asarray(e["tree_depth"])
    assert np.all((depth >= 1) & (depth <= 10))
    with pytest.raises(ValueError, match="extra field"):
        m.run(1, extra_fields=("energy_error",))


def test_same_seed_same_draws_and_chains_are_independent_streams():
    def draws(chains, seed):
        m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=40, num_samples=30, num_chains=chains)
        m.run(seed)
        return np.asarray(m.get_samples(group_by_chain=True)["x"])

    a = draws(2, 5)
    np.testing.assert_array_equal(a, draws(2, 5))
    # chain c reads its own stream: chain 0 of a 4-chain run is chain 0 of a 2-chain run
    np.testing.assert_array_equal(draws(4, 5)[:2], a)
    assert not np.array_equal(a, draws(2, 6))


def test_hmc_and_rwm_and_thinning():
    m = bayes.MCMC(bayes.HMC(_mvn(), num_steps=5), num_warmup=30, num_samples=20, num_chains=2)
    m.run(0, extra_fields=("num_steps",))
    assert np.all(np.asarray(m.get_extra_fields()["num_steps"]) == 5)
    r = bayes.MCMC(bayes.RandomWalkMetropolis(_mvn(), scale=0.5), num_warmup=10, num_samples=21, thinning=2)
    r.run(0)
    assert np.asarray(r.get_samples()["x"]).shape == (10, 2)


def test_models_and_site_names():
    lin = bayes.MCMC(bayes.NUTS(bayes.LinearRegressionModel(X, Y)), num_warmup=30, num_samples=10)
    lin.run(0)
    s = lin.get_samples()
    assert list(s) == ["coef", "intercept", "sigma"]
    assert np.asarray(s["coef"]).shape == (10, 2) and np.asarray(s["sigma"]).shape == (10,)
    assert np.all(np.asarray(s["sigma"]) > 0)
    lo = bayes.MCMC(bayes.NUTS(bayes.LogisticRegressionModel(X, YB, fit_intercept=False)), num_warmup=30,
                    num_samples=10)
    lo.run(0)
    assert list(lo.get_samples()) == ["coef"]
    h = bayes.MCMC(bayes.NUTS(bayes.HierarchicalNormalModel(Y8, S8)), num_warmup=30, num_samples=10)
    h.run(0)
    s = h.get_samples()
    assert list(s) == ["mu", "tau", "theta", "eta"]
    assert np.asarray(s["theta"]).shape == (10, 8) and np.all(np.asarray(s["tau"]) > 0)


def test_init_params():
    m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5, num_chains=2)
    m.run(0, init_params=np.array([0.5, 0.5], dtype=np.float32))
    m.run(0, init_params=np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="init_params"):
        m.run(0, init_params=np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        m.run(0, init_params=np.array([np.nan, 0.0], dtype=np.float32))


def test_refusals():
    with pytest.raises(ValueError, match="dense_mass"):
        bayes.MCMC(bayes.NUTS(_mvn(), dense_mass=True), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="postprocess_fn"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5, postprocess_fn=lambda x: x).run(0)
    with pytest.raises(TypeError, match="model arguments"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5).run(0, X)
    with pytest.raises(TypeError, match="rng_key"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5).run(1.5)
    with pytest.raises(ValueError, match="max_tree_depth"):
        bayes.MCMC(bayes.NUTS(_mvn(), max_tree_depth=40), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="thinning"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=3, thinning=4).run(0)
    with pytest.raises(ValueError, match="positive definite"):
        bayes.MCMC(bayes.NUTS(bayes.MultivariateNormalModel(LOC, -COV)), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="0 and 1"):
        bayes.MCMC(bayes.NUTS(bayes.LogisticRegressionModel(X, Y)), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="sigma must be positive"):
        bayes.MCMC(bayes.NUTS(bayes.HierarchicalNormalModel(Y8, -S8)), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(TypeError, match="Python log-density"):
        bayes.MCMC(bayes.NUTS(lambda x: -x * x), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(RuntimeError, match="run"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5).get_samples()


def test_device_cpu_matches_default():
    def draws(device):
        m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=40, num_samples=20, num_chains=2, device=device)
        m.run(3)
        return np.asarray(m.get_samples()["x"])

    np.testing.assert_array_equal(draws("cpu"), draws(None))
