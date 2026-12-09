# SPDX-License-Identifier: Apache-2.0
"""Random projection inverse_transform without compute_inverse_components at the Python boundary: what the old
package's bindings/mojolearn/tests/test_random_projection_inverse.py (last at e8b04101e1^) checked and no current file
did (audit parity-tests E, chunk 8): the call is accepted, it returns float32 (6, 12) with the same bits as the model
that stored the inverse at fit, on every call; no inverse_components_ attribute is published; a pickled model makes
the same inverse again; an assigned components_ is followed; a refit drops the kept inverse. The numbers are the
native check src/checks/native_tests/rp_inverse_pinv.mojo. PARALLEL PLAN: every test is independent."""
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _words(a):
    return np.ascontiguousarray(np.asarray(a, np.float32)).view(np.uint32)


def _check(name, **kwargs):
    cls = getattr(ml, name)
    x = np.random.default_rng(3).random((40, 12), dtype=np.float32)
    plain = cls(n_components=5, random_state=7, **kwargs).fit(x)
    stored = cls(n_components=5, random_state=7, compute_inverse_components=True, **kwargs).fit(x)
    assert not hasattr(plain, "inverse_components_")
    y = np.asarray(plain.transform(x[:6]))
    first = np.asarray(plain.inverse_transform(y))
    second = np.asarray(plain.inverse_transform(y))
    assert first.shape == (6, 12) and first.dtype == np.float32
    expected = _words(stored.inverse_transform(y))
    assert np.array_equal(_words(first), expected)
    assert np.array_equal(_words(second), expected)
    assert not hasattr(plain, "inverse_components_")  # kept with the state, never published
    again = pickle.loads(pickle.dumps(plain))
    assert not hasattr(again, "inverse_components_")
    assert np.array_equal(_words(again.inverse_transform(y)), expected)
    # an assigned components_ is followed (the inverse is made again from the new words)
    other = cls(n_components=5, random_state=8, compute_inverse_components=True, **kwargs).fit(x)
    plain.components_ = np.array(np.asarray(other.components_), copy=True)
    assert np.array_equal(_words(plain.inverse_transform(y)), _words(other.inverse_transform(y)))
    # a refit drops it
    plain.fit(x)
    assert np.array_equal(_words(plain.inverse_transform(y)), expected)


def test_gaussian():
    _check("GaussianRandomProjection")


def test_sparse():
    _check("SparseRandomProjection", density=0.5)
