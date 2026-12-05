# SPDX-License-Identifier: Apache-2.0
"""`digest_` of the seqmc family's hidden Markov models and particle filter at the Python API boundary (lane cov-nf-a,
2026-12-01): it exists, it is 64 lowercase hex digits, a read-only answer call does not move it, and an unfitted model
refuses it in words. The hash itself is native (bindings/fitted_digest_door.mojo); its values are compared across
devices by the verify lanes (tools/identity_lanes/seqmc.py), not here."""
import re

import numpy as np
import pytest

import mojolearn

HEX = re.compile(r"[0-9a-f]{64}")
SYM = np.array([0, 1, 1, 0, 2, 2, 1, 0, 0, 2, 1, 1], dtype=np.int64).reshape(-1, 1)
X = np.array([[0.1, 1.0], [0.3, 0.8], [5.2, 4.0], [4.9, 4.2], [0.2, 1.1], [5.1, 3.9], [0.0, 0.9], [5.0, 4.1]],
             dtype=np.float32)


def test_hmm_digest_is_stable_across_answer_calls():
    m = mojolearn.CategoricalHMM(n_components=2, n_iter=3, random_state=0).fit(SYM)
    first = m.digest_
    assert HEX.fullmatch(first)
    m.score(SYM)
    m.predict_proba(SYM)
    m.decode(SYM, algorithm="map")
    assert m.digest_ == first
    assert HEX.fullmatch(m.training_digest_)
    g = mojolearn.GaussianHMM(n_components=2, n_iter=3).fit(X)
    assert HEX.fullmatch(g.digest_) and g.digest_ != first


def test_hmm_digest_follows_answer_parameters():
    m = mojolearn.CategoricalHMM(n_components=2, n_iter=3, random_state=0).fit(SYM)
    viterbi = m.digest_
    m.algorithm = "map"
    assert m.digest_ != viterbi


def test_unfitted_hmm_refuses_digest():
    with pytest.raises(AttributeError, match="not fitted"):
        mojolearn.CategoricalHMM().digest_


def test_particle_filter_digest():
    pf = mojolearn.ParticleFilter(mojolearn.LinearGauss(), N=64, random_state=1)
    with pytest.raises(AttributeError, match="not fitted"):
        pf.digest_
    pf.filter(np.linspace(-1.0, 1.0, 10).astype(np.float32))
    assert HEX.fullmatch(pf.digest_)
    assert not hasattr(pf, "check")
