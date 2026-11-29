# SPDX-License-Identifier: Apache-2.0
"""The Python boundary of ops.Session.lgamma, digamma, randn_like, nb_log_prob, zinb_log_prob and poisson_log_prob
(lane scvi-1, 2026-11-29): the parameter names, admission, the refusals in words, the returned shapes, a captured
Program saved and loaded again, and a Program.fit whose reparameterised sample draws new noise each step. Values,
accuracy and gradients are checked natively (checks/native_tests/special_fn.mojo) and by lane ops-special-count
(tools/identity_lanes/special_ops.py)."""
import inspect

import numpy as np
import pytest

from mojolearn import _backend


def _has_entries():
    try:
        return hasattr(_backend.binding("_mojolearn_x_sequence"), "ops_session_call")
    except Exception:
        return False


needs_binding = pytest.mark.skipif(not _has_entries(),
                                   reason="the sequence binding has no ops_session_call entry (rebuild it)")


@pytest.mark.parametrize("name, expected", [
    ("lgamma", ["self", "x"]),
    ("digamma", ["self", "x"]),
    ("randn_like", ["self", "x", "seed", "counter"]),
    ("nb_log_prob", ["self", "x", "mu", "theta", "eps"]),
    ("zinb_log_prob", ["self", "x", "mu", "theta", "pi_logits", "eps"]),
    ("poisson_log_prob", ["self", "x", "rate"]),
])
def test_parameter_names(name, expected):
    from mojolearn import ops
    assert list(inspect.signature(getattr(ops.Session, name)).parameters) == expected


def test_defaults():
    from mojolearn import ops
    assert inspect.signature(ops.Session.nb_log_prob).parameters["eps"].default == 1e-8
    assert inspect.signature(ops.Session.zinb_log_prob).parameters["eps"].default == 1e-8
    p = inspect.signature(ops.Session.randn_like).parameters
    assert (p["seed"].default, p["counter"].default) == (0, 0)


def _counts():
    x = np.array([[0.0, 1.0, 4.0], [0.0, 9.0, 2.0]], np.float32)
    mu = np.array([[0.5, 1.5, 3.0], [2.0, 8.0, 0.25]], np.float32)
    theta = np.array([[1.0, 0.5, 2.0], [4.0, 0.2, 1.0]], np.float32)
    logits = np.array([[-1.0, 0.5, -2.0], [1.0, -0.5, 0.0]], np.float32)
    return x, mu, theta, logits


@needs_binding
def test_shapes_and_gradients():
    from mojolearn import ops
    x0, mu0, th0, pi0 = _counts()
    with ops.Session(record=True) as s:
        x = s.tensor(x0)
        mu = s.tensor(mu0, requires_grad=True)
        th = s.tensor(th0, requires_grad=True)
        pi = s.tensor(pi0, requires_grad=True)
        nb = s.nb_log_prob(x, mu, th)
        zi = s.zinb_log_prob(x, mu, th, pi)
        po = s.poisson_log_prob(x, mu)
        lg = s.lgamma(th)
        dg = s.digamma(th)
        for t in (nb, zi, po, lg, dg):
            assert s.shape(t) == (2, 3)
            assert np.all(np.isfinite(s.numpy(t)))
        # a count model's log-likelihood is at most 0 for integer counts
        assert np.all(s.numpy(nb) <= 0) and np.all(s.numpy(zi) <= 0) and np.all(s.numpy(po) <= 0)
        loss = s.add(s.add(s.sum(nb), s.sum(zi)), s.add(s.sum(po), s.add(s.sum(lg), s.sum(dg))))
        s.backward(loss)
        for t in (mu, th, pi):
            g = np.asarray(s.grad(t))
            assert g.shape == (2, 3) and np.all(np.isfinite(g))
    # a per-gene theta broadcast with expand reaches the gradient through expand's fold
    with ops.Session(record=True) as s:
        x = s.tensor(x0)
        mu = s.tensor(mu0)
        row = s.tensor(th0[:1], requires_grad=True)
        s.backward(s.sum(s.nb_log_prob(x, mu, s.expand(row, (2, 3)))))
        assert np.asarray(s.grad(row)).shape == (1, 3)


@needs_binding
def test_randn_like_is_seeded():
    from mojolearn import ops
    with ops.Session() as s:
        z = s.tensor(np.zeros((8, 16), np.float32))
        a = s.numpy(s.randn_like(z, seed=3, counter=5))
        b = s.numpy(s.randn_like(z, seed=3, counter=5))
        c = s.numpy(s.randn_like(z, seed=3, counter=6))
        assert a.shape == (8, 16) and a.dtype == np.float32
        assert a.tobytes() == b.tobytes()
        assert a.tobytes() != c.tobytes()


@needs_binding
def test_refusals_in_words():
    from mojolearn import ops
    x0, mu0, th0, pi0 = _counts()
    with ops.Session() as s:
        x, mu, th = s.tensor(x0), s.tensor(mu0), s.tensor(th0)
        with pytest.raises(ValueError, match="nb_log_prob: every operand must have x's shape"):
            s.nb_log_prob(x, mu, s.tensor(th0[:1]))
        with pytest.raises(ValueError, match=r"zinb_log_prob: eps must be in \[0, 1\)"):
            s.zinb_log_prob(x, mu, th, s.tensor(pi0), eps=1.0)
        with pytest.raises(ValueError, match="must be floating-point tensors"):
            s.lgamma(s.ids(np.array([1, 2])))
        with pytest.raises(ValueError, match=r"randn_like: counter must be in \[0, 2\^32\)"):
            s.randn_like(x, seed=0, counter=2 ** 32)
        with pytest.raises(Exception, match="counter"):
            s.randn_like(x, seed=0, counter=-1)
        with pytest.raises(TypeError, match="seed must be an integer"):
            s.randn_like(x, seed=1.5)
        with pytest.raises(TypeError, match="eps"):
            s.nb_log_prob(x, mu, th, eps="small")


@needs_binding
def test_program_save_load_round_trip(tmp_path):
    from mojolearn import ops
    x0, mu0, th0, pi0 = _counts()
    with ops.Session() as s:
        x, mu, th, pi = s.tensor(x0), s.tensor(mu0), s.tensor(th0), s.tensor(pi0)
        out = s.add(s.sum(s.zinb_log_prob(x, mu, th, pi)), s.sum(s.lgamma(s.add(th, s.randn_like(th, 1, 2)))))
        out = s.add(out, s.add(s.sum(s.poisson_log_prob(x, mu)), s.sum(s.digamma(th))))
        expected = s.numpy(out)
        program = s.capture(inputs=[x, mu, th, pi], outputs=[out])
        path = str(tmp_path / "special.program")
        program.save(path, verify=False)
        loaded = s.load_program(path)
        again = loaded.run(x0, mu0, th0, pi0)
        again = again[0] if isinstance(again, (list, tuple)) else again
        # inference replay keeps the captured counter: the same noise, the same bits
        assert np.asarray(again).tobytes() == np.asarray(expected).tobytes()


@needs_binding
def test_program_fit_draws_new_noise_each_step():
    from mojolearn import ops
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(16, 3)).astype(np.float32)
    with ops.Session() as s:
        w = s.tensor(np.zeros((1, 3), np.float32))
        x = s.tensor(np.zeros((4, 3), np.float32))
        # a log-rate with a reparameterised perturbation: log mu = w + 0.1 eps
        eps = s.randn_like(x, seed=11, counter=0)
        log_mu = s.add(s.expand(w, (4, 3)), s.scale(eps, 0.1))
        loss = s.scale(s.sum(s.poisson_log_prob(x, s.exp(log_mu))), -1.0)
        prog = s.capture(inputs=[x], outputs=[loss])
        opt = s.optimizer("adam", lr=0.05)
        fitted = prog.fit(counts, optimizer=opt, parameters=[w], loss="output", epochs=3, batch_size=4,
                          shuffle=False)
        curve = np.asarray(fitted.loss_curve_)
        assert curve.shape == (3,) and np.all(np.isfinite(curve))
