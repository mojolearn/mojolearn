# SPDX-License-Identifier: Apache-2.0
"""mojolearn.bayes samplers and UserModel at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09), as the
old package's tests held them (bindings/mojolearn/tests/test_bayes_digest.py, test_bayes_mcmc.py and
test_bayes_usermodel.py at e8b04101e1^): parameters and their defaults, the objects returned and their shapes, the
seed and chain streams, the refusals, digest_. MCMC is skipped by the conformance replay ('nested',
python_capi/tests/conformance_generated.py SKIPPED), so none of this was reached. The samplers' arithmetic and the
device-against-host words are native (src/bayes/checks/sampler_checks.mojo via src/checks/native_tests/bayes_check.mojo);
the user Gaussian equal to the built-in one is src/bayes/checks/usermodel_checks.mojo:98 via
src/checks/native_tests/usermodel_check.mojo.

Names used, all in python_capi/mojolearn_capi/_generated_estimators.py (module 'bayes'): MCMC (run, get_samples,
get_extra_fields, summary, last_state), NUTS, HMC, RandomWalkMetropolis, UserModel, MultivariateNormalModel,
LinearRegressionModel, LogisticRegressionModel, HierarchicalNormalModel; digest_ is _runtime.py _Estimator.digest_;
ops.Session (tensor, sub, mul, sum, scale, capture) and Program.save.

No expected value is computed: shapes, names, classes, equalities of two runs.

PARALLEL PLAN: every test is independent (its own samplers, its own tmp_path): `pytest -n <cores>`.
"""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml

bayes = ml.bayes

LOC = np.array([1.0, -1.0], dtype=np.float32)
COV = np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float32)
X = np.array([[0.1, 1.0], [0.5, -0.2], [-0.3, 0.4], [0.9, 0.1], [-0.6, -0.8], [0.2, 0.3]], dtype=np.float32)
Y = np.array([1.2, 0.4, -0.1, 1.5, -1.0, 0.6], dtype=np.float32)
YB = np.array([1, 0, 0, 1, 0, 1], dtype=np.float32)
Y8 = np.array([28, 8, -3, 7, -1, 1, 18, 12], dtype=np.float32)
S8 = np.array([15, 10, 16, 11, 9, 11, 10, 18], dtype=np.float32)
NEG_COV = np.array([[-1.0, -0.5], [-0.5, -2.0]], dtype=np.float32)
NEG_S8 = np.array([-15, -10, -16, -11, -9, -11, -10, -18], dtype=np.float32)


def _mvn():
    return bayes.MultivariateNormalModel(LOC, COV)


# ---------------------------------------------------------------- digest_ (test_bayes_digest.py)


def _digest_run(seed):
    m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=20, num_samples=8, num_chains=2, device="cpu")
    m.run(seed)
    return m


def test_mcmc_digest():
    m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=20, num_samples=8)
    assert not hasattr(m, "digest_")
    a = _digest_run(3)
    first = a.digest_
    assert isinstance(first, str) and len(first) == 64
    a.get_samples()
    a.get_extra_fields(group_by_chain=True)
    a.summary()
    assert a.digest_ == first
    assert _digest_run(3).digest_ == first
    assert _digest_run(4).digest_ != first


# ---------------------------------------------------------------- samplers (test_bayes_mcmc.py)


def test_defaults_follow_numpyro():
    n = bayes.NUTS(_mvn())
    assert (n.step_size, n.adapt_step_size, n.adapt_mass_matrix, n.dense_mass, n.target_accept_prob,
            n.max_tree_depth) == (1.0, True, True, False, 0.8, 10)
    h = bayes.HMC(_mvn())
    assert h.num_steps is None and h.trajectory_length == pytest.approx(2 * math.pi)
    m = bayes.MCMC(n, num_warmup=10, num_samples=20)
    assert (m.num_chains, m.thinning, m.postprocess_fn, m.chain_method, m.progress_bar, m.jit_model_args,
            m.device) == (1, 1, None, "parallel", True, False, None)
    assert bayes.RandomWalkMetropolis(_mvn()).scale == 1.0


def test_run_shapes_and_dtypes():
    m = bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=50, num_samples=40, num_chains=3)
    # numpyro's MCMC.run returns None (the old package's too)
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
    assert set(np.unique(np.asarray(e["diverging"])).tolist()) <= {0, 1}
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
        m.run(0, init_params=np.array([float("nan"), 0.0], dtype=np.float32))


def test_refusals():
    with pytest.raises(ValueError, match="dense_mass"):
        bayes.MCMC(bayes.NUTS(_mvn(), dense_mass=True), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="postprocess_fn"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5, postprocess_fn=lambda x: x).run(0)
    # model arguments after the key: MCMC.run(rng_key, *, ...) takes none (the old package's words were "model
    # arguments"; a positional extra is now refused by the signature, still a TypeError)
    with pytest.raises(TypeError):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5).run(0, X)
    with pytest.raises(TypeError, match="rng_key"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5).run(1.5)
    with pytest.raises(ValueError, match="max_tree_depth"):
        bayes.MCMC(bayes.NUTS(_mvn(), max_tree_depth=40), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="thinning"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=3, thinning=4).run(0)
    with pytest.raises(ValueError, match="positive definite"):
        bayes.MCMC(bayes.NUTS(bayes.MultivariateNormalModel(LOC, NEG_COV)), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="0 and 1"):
        bayes.MCMC(bayes.NUTS(bayes.LogisticRegressionModel(X, Y)), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(ValueError, match="sigma must be positive"):
        bayes.MCMC(bayes.NUTS(bayes.HierarchicalNormalModel(Y8, NEG_S8)), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(TypeError, match="Python log-density"):
        bayes.MCMC(bayes.NUTS(lambda x: -x * x), num_warmup=5, num_samples=5).run(0)
    with pytest.raises(RuntimeError, match="run"):
        bayes.MCMC(bayes.NUTS(_mvn()), num_warmup=5, num_samples=5).get_samples()


# ---------------------------------------------------------------- UserModel (test_bayes_usermodel.py)

# -1/2 sum((x - m)^2), x (2,), m (2,) a parameter (the record words of ops Program.save)
GAUSS_INTS = [1, 1, 1, 2, 1, 1, 2, 4,
              3, 2, 0, -1, 0, 0,
              4, 2, 1, 1, 0, 0,
              15, 1, 2, 1, -1, 0,
              12, 1, 3, 0, 1,
              1, 4, 2, 1, 1]


def _gauss(m=(0.5, -1.0)):
    return (np.array(GAUSS_INTS, np.int64), np.array([-0.5], np.float32), np.array(m, np.float32))


def _user_run(model, sampler=None, **kw):
    sampler = sampler or bayes.NUTS
    mcmc = bayes.MCMC(sampler(model), num_warmup=20, num_samples=10, num_chains=2, **kw)
    mcmc.run(3)
    return mcmc


def test_record_runs_and_names_sites():
    m = _user_run(bayes.UserModel(_gauss(), param_names=["x"]))
    s = m.get_samples()
    x = np.asarray(s["x"])
    assert list(s) == ["x"] and x.shape == (20, 2) and x.dtype == np.float32
    assert np.asarray(m.last_state["z"]).shape == (2, 2)
    assert list(_user_run(bayes.UserModel(_gauss())).get_samples()) == ["theta"]


def test_saved_program_path(tmp_path):
    path = str(tmp_path / "gauss.mlp")
    with ml.ops.Session() as s:
        x = s.tensor(np.zeros(2, np.float32))
        r = s.sub(x, s.tensor(np.array([0.5, -1.0], np.float32)))
        logp = s.scale(s.sum(s.mul(r, r)), -0.5)
        s.capture(inputs=[x], outputs=[logp]).save(path)
    assert np.asarray(_user_run(bayes.UserModel(path)).get_samples()["theta"]).shape == (20, 2)


def test_python_callable_is_refused():
    with pytest.raises(TypeError, match="never run"):
        _user_run(bayes.UserModel(lambda x: -0.5 * (x * x).sum()))


def test_program_object_is_refused():
    class FakeProgram:
        input_shapes = ((2,),)

        def save(self, path):
            raise AssertionError("never called")

    # the old words named program.save; the class is the boundary's promise
    with pytest.raises(TypeError):
        _user_run(bayes.UserModel(FakeProgram()))


def test_malformed_records_are_refused():
    with pytest.raises(TypeError, match="record"):
        _user_run(bayes.UserModel((np.array(GAUSS_INTS, np.int64), np.array([-0.5], np.float32))))
    with pytest.raises(ValueError, match="parameters"):
        _user_run(bayes.UserModel((np.array(GAUSS_INTS, np.int64), np.array([-0.5], np.float32),
                                   np.zeros(3, np.float32))))


def test_param_names_must_match():
    with pytest.raises(ValueError, match="param_names"):
        _user_run(bayes.UserModel(_gauss(), param_names=["a", "b"]))
    with pytest.raises(TypeError, match="param_names"):
        _user_run(bayes.UserModel(_gauss(), param_names="x"))


def test_init_params_shape_is_the_unknowns():
    mcmc = bayes.MCMC(bayes.HMC(bayes.UserModel(_gauss()), num_steps=3), num_warmup=0, num_samples=5)
    mcmc.run(1, init_params=np.array([0.0, 0.0], np.float32))
    with pytest.raises(ValueError, match="init_params"):
        mcmc.run(1, init_params=np.zeros(3, np.float32))
