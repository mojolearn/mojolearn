# SPDX-License-Identifier: Apache-2.0
"""The fingerprint functions at the Python API boundary (lane chem-graph-1, 2026-11-29):
mojolearn.tanimoto_similarity, minmax_similarity, fingerprint_distances, fingerprint_kneighbors and
fingerprint_radius_neighbors_graph. The input forms they admit (uint8 packed bits, uint64 words, counts), their
refusals, their parameters and what they return, and the Tanimoto kernel in SVC(kernel="precomputed"); NumPy serves
as the independent external oracle. The kernels' numerical checks are native
(checks/native_tests/x_neighbors_fingerprint_check.mojo)."""
import numpy as np
import pytest

import mojolearn


def _bits(n, n_bits=320, rate=0.08, seed=0):
    bits = np.random.default_rng(seed).random((n, n_bits)) < rate
    bits[1] = False
    return bits


def _tanimoto(a, b):
    """NumPy oracle on unpacked boolean rows: |a & b| / |a | b|, 1 for two empty rows."""
    inter = (a[:, None, :] & b[None, :, :]).sum(-1)
    uni = (a[:, None, :] | b[None, :, :]).sum(-1)
    return np.where(uni > 0, inter / np.maximum(uni, 1), 1.0)


def test_tanimoto_matches_numpy_and_word_forms():
    a = _bits(30)
    b = _bits(20, seed=1)
    pa, pb = np.packbits(a, axis=1), np.packbits(b, axis=1)
    s = mojolearn.tanimoto_similarity(pa, pb)
    assert isinstance(s, np.ndarray) and s.dtype == np.float32 and s.shape == (30, 20)
    np.testing.assert_allclose(s, _tanimoto(a, b), rtol=0, atol=1e-7)
    # the same bytes as uint64 words give the same bits
    s64 = mojolearn.tanimoto_similarity(pa.view(np.uint64), pb.view(np.uint64))
    assert np.array_equal(s64.view(np.uint32), s.view(np.uint32))
    # Y=None compares X with itself: a unit diagonal, the empty row included
    ss = mojolearn.tanimoto_similarity(pa)
    assert np.all(np.diag(ss) == 1.0)


def test_boolean_rows_are_the_same_index():
    # lane chem-graph-2: boolean rows (one column per bit, scikit-learn's 'jaccard' input) give the packed result
    a = _bits(12)
    b = _bits(9, seed=4)
    s_bool = mojolearn.tanimoto_similarity(a, b)
    s_packed = mojolearn.tanimoto_similarity(np.packbits(a, axis=1), np.packbits(b, axis=1))
    assert np.array_equal(s_bool.view(np.uint32), s_packed.view(np.uint32))
    d = mojolearn.fingerprint_distances(a, metric="jaccard")
    np.testing.assert_allclose(d, 1.0 - _tanimoto(a, a), rtol=0, atol=1e-6)


def test_distances_are_one_minus_similarity():
    pa = np.packbits(_bits(25), axis=1)
    d = mojolearn.fingerprint_distances(pa)
    s = mojolearn.tanimoto_similarity(pa)
    np.testing.assert_allclose(d, 1.0 - s, rtol=0, atol=1e-6)
    dj = mojolearn.fingerprint_distances(pa, metric="jaccard")
    assert np.array_equal(dj, d)


def test_minmax():
    c = np.random.default_rng(3).poisson(0.5, size=(15, 40)).astype(np.float64)
    s = mojolearn.minmax_similarity(c)
    lo = np.minimum(c[:, None, :], c[None, :, :]).sum(-1)
    hi = np.maximum(c[:, None, :], c[None, :, :]).sum(-1)
    np.testing.assert_allclose(s, np.where(hi > 0, lo / np.maximum(hi, 1), 1.0), rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="finite non-negative counts"):
        mojolearn.minmax_similarity(-c)
    with pytest.raises(ValueError, match="finite non-negative counts"):
        mojolearn.fingerprint_distances(np.full((2, 3), np.nan), metric="minmax")


def test_kneighbors():
    lib_bits = _bits(300, seed=5)
    lib = np.packbits(lib_bits, axis=1)
    q = lib[:4]
    dist, idx = mojolearn.fingerprint_kneighbors(q, lib, n_neighbors=6)
    # int64 indices, as NearestNeighbors.kneighbors returns them (lane chem-graph-2)
    assert dist.shape == (4, 6) and idx.shape == (4, 6) and idx.dtype == np.int64 and dist.dtype == np.float32
    full = 1.0 - _tanimoto(lib_bits[:4], lib_bits)
    want = np.argsort(full, axis=1, kind="stable")[:, :6]
    assert np.array_equal(idx, want)
    np.testing.assert_allclose(dist, np.take_along_axis(full, want, 1), rtol=0, atol=1e-6)
    only = mojolearn.fingerprint_kneighbors(q, lib, n_neighbors=6, return_distance=False)
    assert np.array_equal(only, idx)
    # without Y each row is left out of its own list
    _, self_idx = mojolearn.fingerprint_kneighbors(lib[:40], n_neighbors=3)
    assert not np.any(self_idx == np.arange(40)[:, None])


def test_kneighbors_refusals():
    pa = np.packbits(_bits(10), axis=1)
    with pytest.raises(ValueError, match="n_neighbors <= n_samples_fit"):
        mojolearn.fingerprint_kneighbors(pa, n_neighbors=10)
    with pytest.raises(ValueError, match="n_neighbors > 0"):
        mojolearn.fingerprint_kneighbors(pa, pa, n_neighbors=0)
    with pytest.raises(TypeError):
        mojolearn.fingerprint_kneighbors(pa, pa, n_neighbors=2.5)
    with pytest.raises(TypeError, match="bool"):
        mojolearn.fingerprint_kneighbors(pa, pa, n_neighbors=True)


def test_radius_graph():
    bits = _bits(80, seed=9)
    pa = np.packbits(bits, axis=1)
    g = mojolearn.fingerprint_radius_neighbors_graph(pa, radius=0.8)
    assert g.format == "csr" and g.shape == (80, 80)
    full = 1.0 - _tanimoto(bits, bits)
    np.fill_diagonal(full, np.inf)
    indptr, indices = np.asarray(g.indptr), np.asarray(g.indices)
    for r in range(80):
        want = np.nonzero(full[r] <= np.float32(0.8))[0]
        assert np.array_equal(indices[indptr[r]:indptr[r + 1]], want)
    with pytest.raises(ValueError, match="radius"):
        mojolearn.fingerprint_radius_neighbors_graph(pa, radius=-0.1)


def test_refusals():
    pa = np.packbits(_bits(5), axis=1)
    with pytest.raises(TypeError, match="packbits"):
        mojolearn.tanimoto_similarity(np.ones((3, 8), np.float32))
    with pytest.raises(ValueError, match="same fingerprint length"):
        mojolearn.tanimoto_similarity(pa, pa[:, :8])
    with pytest.raises(ValueError, match="metric"):
        mojolearn.fingerprint_distances(pa, metric="dice")


def test_tanimoto_kernel_in_svc():
    bits = _bits(60, seed=11)
    y = (bits[:, :40].sum(1) > np.median(bits[:, :40].sum(1))).astype(np.int32)
    K = mojolearn.tanimoto_similarity(np.packbits(bits, axis=1))
    model = mojolearn.SVC(kernel="precomputed").fit(K, y)
    assert model.predict(K).shape == (60,)


# ---- lane chem-graph-2 (2026-11-29): the k-NN estimators on the fingerprint metrics


def test_nearest_neighbors_tanimoto_matches_numpy():
    bits = _bits(120, seed=21)
    packed = np.packbits(bits, axis=1)
    nn = mojolearn.NearestNeighbors(n_neighbors=5, metric="tanimoto").fit(packed)
    assert nn.n_samples_fit_ == 120 and nn.n_features_in_ == packed.shape[1]
    dist, idx = nn.kneighbors(packed[:10])
    assert dist.dtype == np.float32 and idx.dtype == np.int64 and idx.shape == (10, 5)
    full = 1.0 - _tanimoto(bits[:10], bits)
    want = np.argsort(full, axis=1, kind="stable")[:, :5]
    assert np.array_equal(np.asarray(idx), want)
    np.testing.assert_allclose(np.asarray(dist), np.take_along_axis(full, want, 1), rtol=0, atol=1e-6)
    # each query finds itself first (distance 0)
    assert np.all(np.asarray(idx)[:, 0] == np.arange(10)) or np.all(np.asarray(dist)[:, 0] == 0)
    only = nn.kneighbors(packed[:10], n_neighbors=3, return_distance=False)
    assert np.array_equal(np.asarray(only), want[:, :3])
    # 'jaccard' on the boolean rows gives the same bits
    jd, ji = mojolearn.NearestNeighbors(n_neighbors=5, metric="jaccard").fit(bits).kneighbors(bits[:10])
    assert np.array_equal(np.asarray(ji), np.asarray(idx))
    assert np.array_equal(np.asarray(jd).view(np.uint32), np.asarray(dist).view(np.uint32))


def test_nearest_neighbors_fingerprint_refusals():
    packed = np.packbits(_bits(30, seed=22), axis=1)
    nn = mojolearn.NearestNeighbors(n_neighbors=3, metric="tanimoto").fit(packed)
    with pytest.raises(ValueError, match="packed bytes"):
        nn.kneighbors(packed[:, :8])
    with pytest.raises(ValueError, match="n_neighbors"):
        nn.kneighbors(packed, n_neighbors=31)
    with pytest.raises(TypeError, match="packbits"):
        nn.kneighbors(packed.astype(np.float32))
    with pytest.raises(TypeError, match="packbits"):
        mojolearn.NearestNeighbors(metric="tanimoto").fit(packed.astype(np.float32))
    with pytest.raises(ValueError, match="brute force only"):
        mojolearn.NearestNeighbors(metric="tanimoto", algorithm="rbc").fit(packed)
    with pytest.raises(ValueError, match="p is read only"):
        mojolearn.NearestNeighbors(metric="tanimoto", p=3).fit(packed)
    with pytest.raises(RuntimeError, match="fingerprint metric"):
        nn.save("never-written.npz")
    with pytest.raises(ValueError, match="finite non-negative counts"):
        mojolearn.NearestNeighbors(metric="minmax").fit(-np.ones((4, 3), np.float32))


def test_kneighbors_classifier_and_regressor_on_fingerprints():
    bits = _bits(90, seed=23)
    packed = np.packbits(bits, axis=1)
    y = (bits[:, :40].sum(1) % 3).astype(np.int32)
    k = 7
    full = 1.0 - _tanimoto(bits, bits)
    nbr = np.argsort(full, axis=1, kind="stable")[:, :k]
    clf = mojolearn.KNeighborsClassifier(n_neighbors=k, metric="tanimoto").fit(packed, y)
    proba = clf.predict_proba(packed)
    assert proba.shape == (90, 3)
    want = np.stack([(y[nbr] == c).mean(1) for c in range(3)], axis=1)
    np.testing.assert_allclose(proba, want, rtol=0, atol=1e-6)
    pred = clf.predict(packed)
    assert pred.dtype == np.int64 and pred.shape == (90,)
    assert clf.score(packed, y) == pytest.approx(float((pred == y).mean()))
    # string labels decode
    names = np.array(["a", "b", "c"])[y]
    assert set(mojolearn.KNeighborsClassifier(n_neighbors=k, metric="jaccard").fit(bits, names).predict(bits)) <= {"a", "b", "c"}
    counts = np.random.default_rng(24).poisson(0.5, size=(60, 20)).astype(np.float32)
    target = counts[:, :4].sum(1).astype(np.float32)
    reg = mojolearn.KNeighborsRegressor(n_neighbors=4, metric="minmax").fit(counts, target)
    out = reg.predict(counts)
    lo = np.minimum(counts[:, None, :], counts[None, :, :]).sum(-1)
    hi = np.maximum(counts[:, None, :], counts[None, :, :]).sum(-1)
    dmm = 1.0 - np.where(hi > 0, lo / np.maximum(hi, 1), 1.0)
    nb = np.argsort(dmm, axis=1, kind="stable")[:, :4]
    np.testing.assert_allclose(out, target[nb].mean(1), rtol=1e-5, atol=1e-5)
    # a refit on an older metric answers from the float32 index again
    nn = mojolearn.NearestNeighbors(n_neighbors=2, metric="tanimoto").fit(packed)
    nn.set_params(metric="euclidean")
    nn.fit(counts)
    assert np.asarray(nn.kneighbors(counts[:3])[1]).shape == (3, 2)
