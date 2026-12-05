# SPDX-License-Identifier: Apache-2.0
"""`digest_` of the state-space family's structural-model results at the Python API boundary (lane cov-nf-a,
2026-12-01): it exists, it is 64 lowercase hex digits, a read-only answer call does not move it, and the three
filters, which hold no fitted state, refuse it in words. The hash itself is native (bindings/fitted_digest_door.mojo);
its values are compared across devices by the verify lanes (tools/identity_lanes/statespace.py), not here."""
import re

import numpy as np
import pytest

from mojolearn import statespace

HEX = re.compile(r"[0-9a-f]{64}")


def test_unobserved_components_results_digest():
    y = (np.cumsum(np.ones(24, dtype=np.float32)) + np.tile([0.5, -0.5], 12).astype(np.float32))
    res = statespace.UnobservedComponents(y, level="local level", seasonal=2).fit(maxiter=20)
    assert HEX.fullmatch(res.digest_) and res.digest_ == res.digest_
    assert HEX.fullmatch(res.training_digest_) and res.training_digest_ != res.digest_


def test_kalman_filters_refuse_digest_in_words():
    for cls in (statespace.KalmanFilter, statespace.ExtendedKalmanFilter, statespace.UnscentedKalmanFilter):
        with pytest.raises(AttributeError, match="no fitted state"):
            cls().digest_
