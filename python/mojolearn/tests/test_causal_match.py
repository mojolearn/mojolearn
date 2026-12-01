# SPDX-License-Identifier: Apache-2.0
"""mojolearn.causal.NearestNeighborMatch at the Python API boundary (lane nf-causal, 2026-12-01): parameters,
admission and refusals, the pairs and attributes returned. The values are the hand-worked matches of
causal/checks/match_check.mojo."""
import math

import numpy as np
import pytest

from mojolearn import causal

S = [0.25, 0.5, 0.75, 0.625, 0.5, 0.5, 1.0]
T = [0, 1, 0, 1, 0, 0, 1]
Y = [0.0, 3.0, 1.0, 4.0, 2.0, 2.0, 5.0]


def test_defaults():
    m = causal.NearestNeighborMatch()
    assert m.caliper == 0.2 and m.replace is False and m.ratio == 1 and m.shuffle is True
    assert m.random_state is None and m.n_jobs == -1


def test_pairs_and_att():
    m = causal.NearestNeighborMatch(caliper=None, replace=True, shuffle=False)
    treated, control = m.match(S, T)
    assert np.asarray(treated).dtype == np.int64
    np.testing.assert_array_equal(np.asarray(treated), [1, 3, 6])
    np.testing.assert_array_equal(np.asarray(control), [4, 2, 2])
    att, se = m.estimate_att(Y, S, T)
    assert att == pytest.approx(8 / 3, rel=1e-15) and se == pytest.approx(math.sqrt(7) / 3, rel=1e-14)
    assert m.n_matched_ == 3 and math.isinf(m.caliper_)
    lo, hi = m.att_interval()
    assert lo < att < hi
    g = causal.NearestNeighborMatch(caliper=None, shuffle=False)
    np.testing.assert_array_equal(np.asarray(g.match(S, T)[1]), [4, 2, 5])
    k = causal.NearestNeighborMatch(caliper=None, replace=True, ratio=2, shuffle=False)
    np.testing.assert_array_equal(np.asarray(k.match(S, T)[1]), [4, 5, 2, 4, 2, 4])


def test_refusals():
    with pytest.raises(ValueError, match="ratio"):
        causal.NearestNeighborMatch(ratio=0).match(S, T)
    with pytest.raises(ValueError, match="caliper"):
        causal.NearestNeighborMatch(caliper=-1.0).match(S, T)
    with pytest.raises(ValueError, match="n_jobs"):
        causal.NearestNeighborMatch(n_jobs=4).match(S, T)
    with pytest.raises(ValueError, match="values"):
        causal.NearestNeighborMatch().estimate_att(Y[:3], S, T)
    with pytest.raises(ValueError, match="binary"):
        causal.NearestNeighborMatch().match(S, [0, 1, 2, 1, 0, 0, 1])
