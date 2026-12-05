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


def _assert_neighbors(dist, idx, full, k, atol=1e-6):
    """The k nearest rows of each query against the float64 NumPy oracle `full`, compared as SETS within
    ties (lane chem-graph-3): float32 kernel distances may order two rows whose float64 distances differ by
    less than the tolerance either way, so the check is the distances in order, each returned row at its
    returned distance, k distinct rows, and every row clearly nearer than the k-th among them."""
    dist, idx = np.asarray(dist), np.asarray(idx)
    want = np.sort(full, axis=1)[:, :k]
    np.testing.assert_allclose(dist, want, rtol=0, atol=atol)
    np.testing.assert_allclose(np.take_along_axis(full, idx, 1), dist, rtol=0, atol=atol)
    for r in range(len(idx)):
        assert len(set(idx[r].tolist())) == k
        sure = np.nonzero(full[r] < want[r, -1] - atol)[0]
        assert set(sure.tolist()) <= set(idx[r].tolist())


def test_tanimoto_matches_numpy_and_word_forms():
    a = _bits(30)
    b = _bits(20, seed=1)
    pa, pb = np.packbits(a, axis=1), np.packbits(b, axis=1)
    # outputs are mojolearn.Array (bindings/mojolearn/NUMPY_FREE_CONTRACT.md); numpy.asarray is the zero-copy view
    raw = mojolearn.tanimoto_similarity(pa, pb)
    assert isinstance(raw, mojolearn.Array)
    s = np.asarray(raw)
    assert s.dtype == np.float32 and s.shape == (30, 20)
    np.testing.assert_allclose(s, _tanimoto(a, b), rtol=0, atol=1e-7)
    # the same bytes as uint64 words give the same bits
    s64 = np.asarray(mojolearn.tanimoto_similarity(pa.view(np.uint64), pb.view(np.uint64)))
    assert np.array_equal(s64.view(np.uint32), s.view(np.uint32))
    # Y=None compares X with itself: a unit diagonal, the empty row included
    ss = np.asarray(mojolearn.tanimoto_similarity(pa))
    assert np.all(np.diag(ss) == 1.0)


def test_boolean_rows_are_the_same_index():
    # lane chem-graph-2: boolean rows (one column per bit, scikit-learn's 'jaccard' input) give the packed result
    a = _bits(12)
    b = _bits(9, seed=4)
    s_bool = np.asarray(mojolearn.tanimoto_similarity(a, b))
    s_packed = np.asarray(mojolearn.tanimoto_similarity(np.packbits(a, axis=1), np.packbits(b, axis=1)))
    assert np.array_equal(s_bool.view(np.uint32), s_packed.view(np.uint32))
    d = mojolearn.fingerprint_distances(a, metric="jaccard")
    np.testing.assert_allclose(d, 1.0 - _tanimoto(a, a), rtol=0, atol=1e-6)


def test_distances_are_one_minus_similarity():
    pa = np.packbits(_bits(25), axis=1)
    d = np.asarray(mojolearn.fingerprint_distances(pa))
    s = np.asarray(mojolearn.tanimoto_similarity(pa))
    np.testing.assert_allclose(d, 1.0 - s, rtol=0, atol=1e-6)
    dj = np.asarray(mojolearn.fingerprint_distances(pa, metric="jaccard"))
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
    dist, idx = map(np.asarray, mojolearn.fingerprint_kneighbors(q, lib, n_neighbors=6))
    # int64 indices, as NearestNeighbors.kneighbors returns them (lane chem-graph-2)
    assert dist.shape == (4, 6) and idx.shape == (4, 6) and idx.dtype == np.int64 and dist.dtype == np.float32
    full = 1.0 - _tanimoto(lib_bits[:4], lib_bits)
    _assert_neighbors(dist, idx, full, 6)
    only = np.asarray(mojolearn.fingerprint_kneighbors(q, lib, n_neighbors=6, return_distance=False))
    assert np.array_equal(only, idx)
    # without Y each row is left out of its own list
    self_idx = np.asarray(mojolearn.fingerprint_kneighbors(lib[:40], n_neighbors=3)[1])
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
    dist, idx = map(np.asarray, nn.kneighbors(packed[:10]))
    assert dist.dtype == np.float32 and idx.dtype == np.int64 and idx.shape == (10, 5)
    full = 1.0 - _tanimoto(bits[:10], bits)
    _assert_neighbors(dist, idx, full, 5)
    only = nn.kneighbors(packed[:10], n_neighbors=3, return_distance=False)
    assert np.array_equal(np.asarray(only), np.asarray(idx)[:, :3])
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
    clf = mojolearn.KNeighborsClassifier(n_neighbors=k, metric="tanimoto").fit(packed, y)
    # the vote is checked on the model's own neighbours, which are checked against the oracle within ties
    nd, nbr = clf.kneighbors(packed)
    _assert_neighbors(nd, nbr, full, k)
    nbr = np.asarray(nbr)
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
    rd, nb = reg.kneighbors(counts)
    _assert_neighbors(rd, nb, dmm, 4, atol=1e-5)
    np.testing.assert_allclose(out, target[np.asarray(nb)].mean(1), rtol=1e-5, atol=1e-5)
    # a refit on an older metric answers from the float32 index again
    nn = mojolearn.NearestNeighbors(n_neighbors=2, metric="tanimoto").fit(packed)
    nn.set_params(metric="euclidean")
    nn.fit(counts)
    assert np.asarray(nn.kneighbors(counts[:3])[1]).shape == (3, 2)
    # lane chem-graph-3: and the fingerprint rows are released at that refit
    assert nn.__dict__.get("_fp_index") is None


# ---- lane chem-graph-3 (2026-11-29): RadiusNeighbors on the fingerprint metrics


def test_radius_neighbors_tanimoto_matches_numpy():
    bits = _bits(150, seed=31)
    packed = np.packbits(bits, axis=1)
    radius = 0.75
    rn = mojolearn.RadiusNeighbors(radius=radius, metric="tanimoto").fit(packed)
    assert rn.n_samples_fit_ == 150 and rn.n_features_in_ == packed.shape[1]
    full = 1.0 - _tanimoto(bits[:12], bits)
    dist, ind = rn.radius_neighbors(packed[:12])
    assert len(dist) == 12 and len(ind) == 12
    for r in range(12):
        row_i, row_d = np.asarray(ind[r]), np.asarray(dist[r])
        assert row_i.dtype == np.int64 and row_d.dtype == np.float32
        # unsorted rows come in ascending index order; membership is compared away from the boundary
        assert np.all(np.diff(row_i) > 0)
        np.testing.assert_allclose(row_d, full[r, row_i], rtol=0, atol=1e-6)
        assert np.all(row_d <= np.float32(radius))
        sure = np.nonzero(full[r] < radius - 1e-6)[0]
        assert set(sure.tolist()) <= set(row_i.tolist())
    # sort_results: ascending distance, the lower index on a tie
    sd, si = rn.radius_neighbors(packed[:12], sort_results=True)
    for r in range(12):
        d_r, i_r = np.asarray(sd[r]), np.asarray(si[r])
        order = np.lexsort((np.asarray(ind[r]), np.asarray(dist[r])))
        assert np.array_equal(i_r, np.asarray(ind[r])[order])
        assert np.array_equal(d_r.view(np.uint32), np.asarray(dist[r])[order].view(np.uint32))
    # a per-call radius, indices only, and X=None (each row in its own list, as the older metrics)
    only = rn.radius_neighbors(packed[:12], radius=0.5, return_distance=False)
    assert all(set(np.asarray(only[r]).tolist()) <= set(np.asarray(ind[r]).tolist()) for r in range(12))
    own = rn.radius_neighbors(return_distance=False)
    assert len(own) == 150 and all(r in set(np.asarray(own[r]).tolist()) for r in range(150))
    # 'jaccard' on the boolean rows gives the same bits
    jd, ji = mojolearn.RadiusNeighbors(radius=radius, metric="jaccard").fit(bits).radius_neighbors(bits[:12])
    for r in range(12):
        assert np.array_equal(np.asarray(ji[r]), np.asarray(ind[r]))
        assert np.array_equal(np.asarray(jd[r]).view(np.uint32), np.asarray(dist[r]).view(np.uint32))


def test_radius_neighbors_minmax_and_refusals():
    counts = np.random.default_rng(32).poisson(0.6, size=(70, 24)).astype(np.float32)
    rn = mojolearn.RadiusNeighbors(radius=0.6, metric="minmax", algorithm="brute").fit(counts)
    lo = np.minimum(counts[:8, None, :], counts[None, :, :]).sum(-1)
    hi = np.maximum(counts[:8, None, :], counts[None, :, :]).sum(-1)
    full = 1.0 - np.where(hi > 0, lo / np.maximum(hi, 1), 1.0)
    dist, ind = rn.radius_neighbors(counts[:8])
    for r in range(8):
        np.testing.assert_allclose(np.asarray(dist[r]), full[r, np.asarray(ind[r])], rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="finite non-negative counts"):
        rn.radius_neighbors(-counts[:2])
    with pytest.raises(ValueError, match="finite non-negative counts"):
        mojolearn.RadiusNeighbors(metric="minmax").fit(-counts)
    packed = np.packbits(_bits(40, seed=33), axis=1)
    fitted = mojolearn.RadiusNeighbors(radius=0.7, metric="tanimoto").fit(packed)
    with pytest.raises(ValueError, match="packed bytes"):
        fitted.radius_neighbors(packed[:, :8])
    with pytest.raises(TypeError, match="packbits"):
        fitted.radius_neighbors(packed.astype(np.float32))
    with pytest.raises(ValueError, match="sort_results"):
        fitted.radius_neighbors(packed, return_distance=False, sort_results=True)
    with pytest.raises(ValueError, match="radius"):
        fitted.radius_neighbors(packed, radius=-1.0)
    with pytest.raises(TypeError, match="packbits"):
        mojolearn.RadiusNeighbors(metric="tanimoto").fit(packed.astype(np.float32))
    with pytest.raises(ValueError, match="brute force"):
        mojolearn.RadiusNeighbors(metric="tanimoto", algorithm="rbc").fit(packed)
    with pytest.raises(ValueError, match="p is read only"):
        mojolearn.RadiusNeighbors(metric="tanimoto", p=3).fit(packed)
    with pytest.raises(ValueError, match="positive and finite"):
        mojolearn.RadiusNeighbors(radius=0.0, metric="tanimoto").fit(packed)
    with pytest.raises(RuntimeError, match="fingerprint metric"):
        fitted.save("never-written.npz")
    # a refit on an older metric answers from the float32 index and releases the fingerprint rows
    fitted.metric = "euclidean"
    fitted.fit(counts)
    assert fitted.__dict__.get("_fp_index") is None
    assert len(fitted.radius_neighbors(counts[:3], radius=2.0, return_distance=False)) == 3


# ---- lane chem-graph-3 (2026-11-29): SVC / SVR kernel='tanimoto' | 'minmax'


def test_svc_tanimoto_kernel_is_the_precomputed_gram():
    bits = _bits(80, seed=41)
    packed = np.packbits(bits, axis=1)
    y = (bits[:, :40].sum(1) > np.median(bits[:, :40].sum(1))).astype(np.int64)
    clf = mojolearn.SVC(kernel="tanimoto", C=2.0).fit(packed, y)
    assert clf.n_features_in_ == packed.shape[1]
    # the same Gram matrix through kernel='precomputed' solves the same problem bit for bit
    K = mojolearn.tanimoto_similarity(packed)
    ref = mojolearn.SVC(kernel="precomputed", C=2.0).fit(K, y)
    q = packed[:17]
    Kq = mojolearn.tanimoto_similarity(q, packed)
    assert np.array_equal(np.asarray(clf.support_), np.asarray(ref.support_))
    # lane chem-graph-4: support_vectors_ are the support rows of X (dual_coef_ and n_support_ as the Gram fit)
    sv = np.asarray(clf.support_vectors_)
    assert sv.dtype == np.uint8 and np.array_equal(sv, packed[np.asarray(clf.support_)])
    assert np.array_equal(np.asarray(clf.dual_coef_), np.asarray(ref.dual_coef_))
    assert np.array_equal(np.asarray(clf.n_support_), np.asarray(ref.n_support_))
    got, want = np.asarray(clf.decision_function(q)), np.asarray(ref.decision_function(Kq))
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
    assert np.array_equal(np.asarray(clf.predict(q)), np.asarray(ref.predict(Kq)))
    # three classes (one-vs-one) and boolean rows
    y3 = (bits[:, :30].sum(1) % 3).astype(np.int64)
    multi = mojolearn.SVC(kernel="tanimoto").fit(bits, y3)
    assert np.asarray(multi.predict(bits[:9])).shape == (9,)
    assert np.array_equal(np.asarray(multi.support_vectors_), bits[np.asarray(multi.support_)].astype(np.uint8))
    words = np.ascontiguousarray(packed[:, :32]).view(np.uint32)
    w32 = mojolearn.SVC(kernel="tanimoto").fit(words, y)
    assert np.array_equal(np.asarray(w32.support_vectors_), words[np.asarray(w32.support_)])


def test_svr_minmax_kernel_is_the_precomputed_gram():
    counts = np.random.default_rng(42).poisson(0.7, size=(70, 16)).astype(np.float32)
    target = counts[:, :3].sum(1).astype(np.float32)
    reg = mojolearn.SVR(kernel="minmax", C=3.0).fit(counts, target)
    assert reg.n_features_in_ == 16
    sv = np.asarray(reg.support_vectors_)
    assert sv.dtype == np.float32 and np.array_equal(sv, counts[np.asarray(reg.support_)])
    ref = mojolearn.SVR(kernel="precomputed", C=3.0).fit(mojolearn.minmax_similarity(counts), target)
    got = np.asarray(reg.predict(counts[:11]))
    want = np.asarray(ref.predict(mojolearn.minmax_similarity(counts[:11], counts)))
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_svm_fingerprint_kernel_refusals():
    packed = np.packbits(_bits(40, seed=43), axis=1)
    y = (np.arange(40) % 2).astype(np.int64)
    clf = mojolearn.SVC(kernel="tanimoto").fit(packed, y)
    with pytest.raises(TypeError, match="packbits"):
        mojolearn.SVC(kernel="tanimoto").fit(packed.astype(np.float32), y)
    with pytest.raises(ValueError, match="packed bytes"):
        clf.predict(packed[:, :8])
    with pytest.raises(RuntimeError, match="tanimoto"):
        clf.save("never-written.npz")
    with pytest.raises(ValueError, match="finite non-negative counts"):
        mojolearn.SVR(kernel="minmax").fit(-np.ones((6, 3), np.float32), np.zeros(6, np.float32))
    with pytest.raises(NotImplementedError, match="degree"):
        mojolearn.SVC(kernel="tanimoto", degree=2).fit(packed, y)
    # a refit on another kernel releases the fingerprint rows
    clf.kernel = "rbf"
    clf.fit(packed.astype(np.float32), y)
    assert clf.__dict__.get("_fp_kernel_rows") is None
