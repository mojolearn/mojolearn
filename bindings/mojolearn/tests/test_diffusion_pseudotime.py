# SPDX-License-Identifier: Apache-2.0
"""The diffusion pseudotime at the Python API boundary (lane sc-dpt-1, 2026-11-28): DiffusionMap.pseudotime and
mojolearn.manifold.diffusion_pseudotime. What they admit, refuse and return; NumPy (Scanpy's `_get_dpt_row` and
`_set_pseudotime` restated on the fitted map's own eigenpairs) is the independent oracle. The kernels' numerical
checks are native (checks/native_tests/spectral_dpt_check.mojo)."""
import numpy as np
import pytest

import mojolearn
from mojolearn.exceptions import NotFittedError


def _graph(n=80, k=8, seed=4):
    """A symmetric kNN connectivity of random points (NumPy brute force), unit weights."""
    x = np.random.default_rng(seed).normal(size=(n, 3))
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1, kind="stable")[:, :k]
    w = np.zeros((n, n), np.float32)
    w[np.repeat(np.arange(n), k), nn.ravel()] = 1.0
    return np.maximum(w, w.T)


def _scanpy_dpt(evecs, evals, root, n_dcs=None):
    """Scanpy's tl.dpt pseudotime (n_branchings=0) from the map's eigenpairs, float32 as Scanpy holds them."""
    evals = np.asarray(evals, np.float32)[:n_dcs]
    evecs = np.asarray(evecs, np.float32)[:, :n_dcs]
    row = sum(((evals[l] / (1 - evals[l])) * (evecs[root, l] - evecs[:, l])) ** 2
              for l in range(evals.size) if evals[l] < 0.9994)
    row = row + sum((evecs[root, l] - evecs[:, l]) ** 2 for l in range(evals.size) if evals[l] >= 0.9994)
    d = np.sqrt(row)
    return d / np.max(d[d < np.inf])


def test_pseudotime_matches_scanpy_formula():
    dm = mojolearn.manifold.DiffusionMap(n_comps=8).fit(_graph())
    t = np.asarray(dm.pseudotime(5))
    assert t.dtype == np.float32 and t.shape == (80,)
    assert t[5] == 0 and t.max() == 1
    np.testing.assert_allclose(t, _scanpy_dpt(dm.embedding_, dm.eigenvalues_, 5), rtol=1e-5, atol=1e-6)
    # numpy integer root, n_dcs, and the function form give the same words as the method
    t4 = dm.pseudotime(np.int64(5), n_dcs=4)
    np.testing.assert_allclose(t4, _scanpy_dpt(dm.embedding_, dm.eigenvalues_, 5, 4), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(mojolearn.manifold.diffusion_pseudotime(dm, 5, n_dcs=4), t4)
    np.testing.assert_array_equal(mojolearn.manifold.diffusion_pseudotime(dm, 5), t)


def test_pseudotime_is_pure():
    # the map is unchanged and a second call gives the same words
    dm = mojolearn.manifold.DiffusionMap(n_comps=5).fit(_graph(seed=7))
    emb = np.array(dm.embedding_, copy=True)
    first = dm.pseudotime(0)
    np.testing.assert_array_equal(dm.pseudotime(0), first)
    np.testing.assert_array_equal(np.asarray(dm.embedding_), emb)


def test_pseudotime_refusals():
    dm = mojolearn.manifold.DiffusionMap(n_comps=4)
    with pytest.raises(NotFittedError):
        dm.pseudotime(0)
    dm.fit(_graph(n=40))
    with pytest.raises(ValueError, match="root"):
        dm.pseudotime(40)
    with pytest.raises(ValueError, match="root"):
        dm.pseudotime(-1)
    with pytest.raises(TypeError, match="root"):
        dm.pseudotime(1.5)
    with pytest.raises(TypeError, match="root"):
        dm.pseudotime(True)
    with pytest.raises(ValueError, match="n_dcs"):
        dm.pseudotime(0, n_dcs=5)
    with pytest.raises(ValueError, match="n_dcs"):
        dm.pseudotime(0, n_dcs=0)
    with pytest.raises(NotImplementedError, match="n_branchings"):
        dm.pseudotime(0, n_branchings=1)
    with pytest.raises(ValueError, match="n_branchings"):
        dm.pseudotime(0, n_branchings=-1)
    with pytest.raises(TypeError, match="DiffusionMap"):
        mojolearn.manifold.diffusion_pseudotime(mojolearn.SpectralEmbedding(), 0)
    with pytest.raises((ValueError, TypeError), match="device"):
        mojolearn.manifold.diffusion_pseudotime(dm, 0, device="nowhere")
