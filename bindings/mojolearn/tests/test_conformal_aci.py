# SPDX-License-Identifier: Apache-2.0
"""mojolearn.conformal.adaptive_conformal_interval at the Python API boundary (lane nf-conformal, 2026-12-01): the
returned arrays, the window, the level's path, and the refusals. The values are the hand-followed series of
conformal/checks/conformal_suite.mojo."""
import math

import numpy as np
import pytest

from mojolearn import conformal

Y = [1.0, 2.0, 0.5, 3.0]
P = [0.0, 0.0, 0.0, 0.0]


def test_aci_values():
    iv, alpha = conformal.adaptive_conformal_interval(Y, P, confidence_level=0.5, gamma=0.1)
    iv, alpha = np.asarray(iv), np.asarray(alpha)
    assert iv.shape == (4, 2, 1) and alpha.shape == (4,)
    assert math.isinf(iv[0, 0, 0]) and math.isinf(iv[0, 1, 0])
    assert iv[1:, :, 0].tolist() == [[-1.0, 1.0], [-2.0, 2.0], [-1.0, 1.0]]
    assert alpha[0] == 0.5 and alpha[1] == 0.5 + 0.1 * 0.5


def test_aci_window_and_fixed_level():
    iv, _ = conformal.adaptive_conformal_interval(Y, P, confidence_level=0.5, gamma=0.1, window=1)
    assert np.asarray(iv)[3, :, 0].tolist() == [-0.5, 0.5]
    _, alpha = conformal.adaptive_conformal_interval(Y, P, confidence_level=0.5, gamma=0.0)
    assert np.asarray(alpha).tolist() == [0.5] * 4


def test_aci_refusals():
    with pytest.raises(ValueError, match="gamma"):
        conformal.adaptive_conformal_interval(Y, P, gamma=-0.1)
    with pytest.raises(ValueError, match="window"):
        conformal.adaptive_conformal_interval(Y, P, window=0)
    with pytest.raises(ValueError, match="one float"):
        conformal.adaptive_conformal_interval(Y, P, confidence_level=[0.8, 0.9])
    with pytest.raises(ValueError, match="rows"):
        conformal.adaptive_conformal_interval(Y, P[:3])
