# SPDX-License-Identifier: Apache-2.0
"""mojolearn.bayes.UserModel at the Python API boundary (lane nf-usermodels, 2026-12-01): the program forms admitted
(a saved program's path, a record tuple), the refusals (a Python callable, a Program object, a malformed record, an
operation outside the language, param_names that do not match), and the objects returned. The arithmetic is checked
natively (usermodel/checks/usermodel_suite.mojo, bayes/checks/usermodel_checks.mojo: a user Gaussian gives the
built-in multivariate normal's draws word for word); no reference is computed here."""
import numpy as np
import pytest

from mojolearn import bayes

# -1/2 sum((x - m)^2), x (2,), m (2,) a parameter (the record words of mojolearn.ops Program.save)
GAUSS_INTS = [1, 1, 1, 2, 1, 1, 2, 4,
              3, 2, 0, -1, 0, 0,
              4, 2, 1, 1, 0, 0,
              15, 1, 2, 1, -1, 0,
              12, 1, 3, 0, 1,
              1, 4, 2, 1, 1]


def _gauss(m=(0.5, -1.0)):
    return (np.array(GAUSS_INTS, np.int64), np.array([-0.5], np.float32), np.array(m, np.float32))


def _run(model, sampler=bayes.NUTS, **kw):
    mcmc = bayes.MCMC(sampler(model), num_warmup=20, num_samples=10, num_chains=2, **kw)
    mcmc.run(3)
    return mcmc


def test_record_runs_and_names_sites():
    m = _run(bayes.UserModel(_gauss(), param_names=["x"]))
    s = m.get_samples()
    assert list(s) == ["x"] and s["x"].shape == (20, 2) and s["x"].dtype == np.float32
    assert m.last_state["z"].shape == (2, 2)
    assert list(_run(bayes.UserModel(_gauss())).get_samples()) == ["theta"]


def test_same_draws_as_builtin_gaussian():
    user = _run(bayes.UserModel(_gauss(), param_names=["x"]))
    builtin = _run(bayes.MultivariateNormalModel(np.array([0.5, -1.0], np.float32), np.eye(2, dtype=np.float32)))
    assert np.array_equal(user.get_samples()["x"].view(np.uint32), builtin.get_samples()["x"].view(np.uint32))


def test_saved_program_path(tmp_path):
    ops = pytest.importorskip("mojolearn.ops")
    path = str(tmp_path / "gauss.mlp")
    with ops.Session() as s:
        x = s.tensor(np.zeros(2, np.float32))
        r = s.sub(x, s.tensor(np.array([0.5, -1.0], np.float32)))
        logp = s.scale(s.sum(s.mul(r, r)), -0.5)
        s.capture(inputs=[x], outputs=[logp]).save(path)
    assert _run(bayes.UserModel(path)).get_samples()["theta"].shape == (20, 2)


def test_python_callable_is_refused():
    with pytest.raises(TypeError, match="never run"):
        _run(bayes.UserModel(lambda x: -0.5 * (x * x).sum()))


def test_program_object_is_refused():
    class FakeProgram:
        input_shapes = ((2,),)

        def save(self, path):
            raise AssertionError("never called")

    with pytest.raises(TypeError, match="program.save"):
        _run(bayes.UserModel(FakeProgram()))


def test_malformed_records_are_refused():
    with pytest.raises(TypeError, match="record"):
        _run(bayes.UserModel((np.array(GAUSS_INTS, np.int64), np.array([-0.5], np.float32))))
    ints = list(GAUSS_INTS)
    ints[20] = 17  # node 2 becomes a softmax
    with pytest.raises(ValueError, match="not in the user-model language"):
        _run(bayes.UserModel((np.array(ints, np.int64), np.array([-0.5], np.float32), np.zeros(2, np.float32))))
    with pytest.raises(ValueError, match="parameters"):
        _run(bayes.UserModel((np.array(GAUSS_INTS, np.int64), np.array([-0.5], np.float32), np.zeros(3, np.float32))))


def test_param_names_must_match():
    with pytest.raises(ValueError, match="param_names"):
        _run(bayes.UserModel(_gauss(), param_names=["a", "b"]))
    with pytest.raises(TypeError, match="param_names"):
        _run(bayes.UserModel(_gauss(), param_names="x"))


def test_init_params_shape_is_the_unknowns():
    mcmc = bayes.MCMC(bayes.HMC(bayes.UserModel(_gauss()), num_steps=3), num_warmup=0, num_samples=5)
    mcmc.run(1, init_params=np.array([0.0, 0.0], np.float32))
    with pytest.raises(ValueError, match="init_params"):
        mcmc.run(1, init_params=np.zeros(3, np.float32))
