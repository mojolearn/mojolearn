# SPDX-License-Identifier: Apache-2.0
"""mojolearn.bayes diagnostics at the Python API boundary (lane nf-mcmc, 2026-12-01): ArviZ's call shapes, the
returned objects, refusals. The values are checked natively against hand-worked cases
(bayes/checks/diagnostics_checks.mojo); the two hand values below are the same ones."""
import math

import numpy as np
import pytest

from mojolearn import bayes

TWO = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])


def test_hand_values():
    assert bayes.rhat(TWO, method="identity") == pytest.approx(math.sqrt(0.75), rel=1e-14)
    assert bayes.rhat(TWO, method="split") == pytest.approx(math.sqrt((8 / 3 / 0.5 + 1) / 2), rel=1e-14)


def test_shapes_and_dicts():
    a = np.arange(2 * 10 * 3, dtype=np.float32).reshape(2, 10, 3) % 7
    r = bayes.rhat(a)
    assert np.asarray(r).shape == (3,) and np.asarray(r).dtype == np.float64
    assert isinstance(bayes.ess(a[:, :, 0]), float)
    d = bayes.ess({"a": a, "b": a[:, :, 0]}, method="tail")
    assert list(d) == ["a", "b"] and isinstance(d["b"], float)
    assert list(bayes.mcse({"a": a, "b": a[:, :, 0]}, var_names=["b"])) == ["b"]
    rel = bayes.ess(a[:, :, 0], relative=True)
    assert rel == pytest.approx(bayes.ess(a[:, :, 0]) / 20.0, rel=1e-12)


def test_summary_columns():
    a = (np.arange(4 * 20, dtype=np.float64).reshape(4, 20) * 0.37) % 1.0
    s = bayes.summary(a)
    assert list(s) == ["x"]
    assert list(s["x"]) == ["mean", "sd", "mcse_mean", "mcse_sd", "ess_bulk", "ess_tail", "r_hat"]
    m = bayes.MCMC(bayes.NUTS(bayes.MultivariateNormalModel(np.zeros(2, np.float32), np.eye(2, dtype=np.float32))),
                   num_warmup=30, num_samples=20, num_chains=2)
    m.run(0)
    t = m.summary()
    assert list(t) == ["x"] and np.asarray(t["x"]["r_hat"]).shape == (2,)


def test_methods_and_refusals():
    a = (np.arange(2 * 12, dtype=np.float64).reshape(2, 12) * 0.61) % 1.0
    for method in ("rank", "split", "folded", "z_scale", "identity"):
        assert isinstance(bayes.rhat(a, method=method), float)
    for method in ("bulk", "tail", "mean", "sd", "median", "identity"):
        assert isinstance(bayes.ess(a, method=method), float)
    for method in ("mean", "sd"):
        assert isinstance(bayes.mcse(a, method=method), float)
    with pytest.raises(ValueError, match="method"):
        bayes.ess(a, method="local")
    with pytest.raises(ValueError, match="4 draws"):
        bayes.rhat(a[:, :3])
    with pytest.raises(ValueError, match="chain, draw"):
        bayes.rhat(a[0])
    with pytest.raises(ValueError, match="finite"):
        bayes.rhat(np.where(a > 0.5, np.nan, a))
    # the device column and the host column return the same words (lane cov-nf-c-gpu-bayesbe, 2026-12-01)
    assert np.float64(bayes.rhat(a, device="cpu")).tobytes() == np.float64(bayes.rhat(a)).tobytes()
    assert np.float64(bayes.mcse(a, method="sd", device="cpu")).tobytes() == \
        np.float64(bayes.mcse(a, method="sd")).tobytes()
    with pytest.raises(ValueError, match="var_names"):
        bayes.rhat({"a": a}, var_names=["b"])
