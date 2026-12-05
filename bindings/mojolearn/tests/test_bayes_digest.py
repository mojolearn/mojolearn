# SPDX-License-Identifier: Apache-2.0
"""`digest_` of a run MCMC at the Python API boundary (lane cov-nf-c, 2026-12-01): none before `run`
(AttributeError, so hasattr is False), a 64-digit hex string after, unmoved by the read-only calls, the same for the
same seed and different for another seed. The hashing itself is the shared native walk
(bindings/fitted_digest_door.mojo)."""
import numpy as np

from mojolearn import bayes

LOC = np.array([1.0, -1.0], dtype=np.float32)
COV = np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float32)


def _run(seed):
    m = bayes.MCMC(bayes.NUTS(bayes.MultivariateNormalModel(LOC, COV)), num_warmup=20, num_samples=8, num_chains=2,
                   device="cpu")
    m.run(seed)
    return m


def test_mcmc_digest():
    m = bayes.MCMC(bayes.NUTS(bayes.MultivariateNormalModel(LOC, COV)), num_warmup=20, num_samples=8)
    assert not hasattr(m, "digest_")
    a = _run(3)
    first = a.digest_
    assert isinstance(first, str) and len(first) == 64
    a.get_samples()
    a.get_extra_fields(group_by_chain=True)
    a.summary()
    assert a.digest_ == first
    assert _run(3).digest_ == first
    assert _run(4).digest_ != first
