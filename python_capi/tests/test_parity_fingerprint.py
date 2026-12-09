# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): the fingerprint functions and the fingerprint metrics / kernels of the neighbour and
SVM estimators at the Python boundary, as the old test_fingerprint.py checked them (bindings/mojolearn/tests/
test_fingerprint.py at e8b04101e1^): the input forms (packed uint8 bytes, uint64 / uint32 words, boolean rows,
counts), returned dtypes and shapes, refusals and their classes, and the equality of two routes (a fingerprint
kernel against the same Gram matrix through kernel='precomputed', 'jaccard' on boolean rows against 'tanimoto' on
packed bytes). No reference is computed here: the kernels' values are checked natively by
src/checks/native_tests/x_neighbors_fingerprint_check.mojo (hand-checked cells and a single-bit brute force).

PARALLEL PLAN: independent tests (own inputs and estimators, no shared state, no file written): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _bits(n, n_bits=320, rate=0.08, seed=0):
    bits = np.random.default_rng(seed).random((n, n_bits)) < rate
    bits[1] = False
    return bits


def _counts(n, d, lam, seed):
    return np.random.default_rng(seed).poisson(lam, size=(n, d)).astype(np.float32)


def _same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_tanimoto_word_forms_dtype_and_unit_diagonal():
    pa, pb = np.packbits(_bits(30), axis=1), np.packbits(_bits(20, seed=1), axis=1)
    s = np.asarray(ml.tanimoto_similarity(pa, pb))
    assert s.dtype == np.float32 and s.shape == (30, 20)
    assert _same_bits(ml.tanimoto_similarity(pa.view(np.uint64), pb.view(np.uint64)), s)
    ss = np.asarray(ml.tanimoto_similarity(pa))
    assert np.all(np.diag(ss) == 1.0)  # the empty row 1 included


def test_boolean_rows_are_the_same_index_and_jaccard_is_tanimoto():
    a, b = _bits(12), _bits(9, seed=4)
    assert _same_bits(ml.tanimoto_similarity(a, b),
                      ml.tanimoto_similarity(np.packbits(a, axis=1), np.packbits(b, axis=1)))
    pa = np.packbits(a, axis=1)
    assert np.array_equal(np.asarray(ml.fingerprint_distances(pa, metric="jaccard")),
                          np.asarray(ml.fingerprint_distances(pa)))
    assert _same_bits(ml.fingerprint_distances(a, metric="jaccard"), ml.fingerprint_distances(pa))


def test_minmax_refusals():
    c = _counts(15, 40, 0.5, 3)
    with pytest.raises(ValueError, match="finite non-negative counts"):
        ml.minmax_similarity(-c)
    with pytest.raises(ValueError, match="finite non-negative counts"):
        ml.fingerprint_distances(np.full((2, 3), np.nan), metric="minmax")


def test_kneighbors_dtypes_indices_only_and_self_left_out():
    lib = np.packbits(_bits(300, seed=5), axis=1)
    dist, idx = map(np.asarray, ml.fingerprint_kneighbors(lib[:4], lib, n_neighbors=6))
    assert dist.shape == (4, 6) and idx.shape == (4, 6) and idx.dtype == np.int64 and dist.dtype == np.float32
    only = np.asarray(ml.fingerprint_kneighbors(lib[:4], lib, n_neighbors=6, return_distance=False))
    assert np.array_equal(only, idx)
    self_idx = np.asarray(ml.fingerprint_kneighbors(lib[:40], n_neighbors=3)[1])
    assert not np.any(self_idx == np.arange(40)[:, None])


def test_kneighbors_refusals():
    pa = np.packbits(_bits(10), axis=1)
    with pytest.raises(ValueError, match="n_neighbors <= n_samples_fit"):
        ml.fingerprint_kneighbors(pa, n_neighbors=10)
    with pytest.raises(ValueError, match="n_neighbors > 0"):
        ml.fingerprint_kneighbors(pa, pa, n_neighbors=0)
    with pytest.raises(TypeError):
        ml.fingerprint_kneighbors(pa, pa, n_neighbors=2.5)
    with pytest.raises(TypeError, match="bool"):
        ml.fingerprint_kneighbors(pa, pa, n_neighbors=True)


def test_radius_graph_is_csr_and_refuses_a_negative_radius():
    pa = np.packbits(_bits(80, seed=9), axis=1)
    g = ml.fingerprint_radius_neighbors_graph(pa, radius=0.8)
    assert g.format == "csr" and g.shape == (80, 80)
    with pytest.raises(ValueError, match="radius"):
        ml.fingerprint_radius_neighbors_graph(pa, radius=-0.1)


def test_refusals():
    pa = np.packbits(_bits(5), axis=1)
    with pytest.raises(TypeError, match="packbits"):
        ml.tanimoto_similarity(np.ones((3, 8), np.float32))
    with pytest.raises(ValueError, match="same fingerprint length"):
        ml.tanimoto_similarity(pa, pa[:, :8])
    with pytest.raises(ValueError, match="metric"):
        ml.fingerprint_distances(pa, metric="dice")


def test_tanimoto_kernel_in_svc():
    bits = _bits(60, seed=11)
    y = (np.arange(60) % 2).astype(np.int32)
    K = ml.tanimoto_similarity(np.packbits(bits, axis=1))
    assert np.asarray(ml.SVC(kernel="precomputed").fit(K, y).predict(K)).shape == (60,)


def test_nearest_neighbors_tanimoto_surface_and_jaccard_bits():
    bits = _bits(120, seed=21)
    packed = np.packbits(bits, axis=1)
    nn = ml.NearestNeighbors(n_neighbors=5, metric="tanimoto").fit(packed)
    assert nn.n_samples_fit_ == 120 and nn.n_features_in_ == packed.shape[1]
    dist, idx = map(np.asarray, nn.kneighbors(packed[:10]))
    assert dist.dtype == np.float32 and idx.dtype == np.int64 and idx.shape == (10, 5)
    only = nn.kneighbors(packed[:10], n_neighbors=3, return_distance=False)
    assert np.array_equal(np.asarray(only), idx[:, :3])
    jd, ji = ml.NearestNeighbors(n_neighbors=5, metric="jaccard").fit(bits).kneighbors(bits[:10])
    assert np.array_equal(np.asarray(ji), idx) and _same_bits(jd, dist)


def test_nearest_neighbors_fingerprint_refusals(tmp_path):
    packed = np.packbits(_bits(30, seed=22), axis=1)
    nn = ml.NearestNeighbors(n_neighbors=3, metric="tanimoto").fit(packed)
    with pytest.raises(ValueError, match="packed bytes"):
        nn.kneighbors(packed[:, :8])
    with pytest.raises(ValueError, match="n_neighbors"):
        nn.kneighbors(packed, n_neighbors=31)
    with pytest.raises(TypeError, match="packbits"):
        nn.kneighbors(packed.astype(np.float32))
    with pytest.raises(TypeError, match="packbits"):
        ml.NearestNeighbors(metric="tanimoto").fit(packed.astype(np.float32))
    with pytest.raises(ValueError, match="brute force only"):
        ml.NearestNeighbors(metric="tanimoto", algorithm="rbc").fit(packed)
    with pytest.raises(ValueError, match="p is read only"):
        ml.NearestNeighbors(metric="tanimoto", p=3).fit(packed)
    with pytest.raises(Exception, match="fingerprint metric"):
        nn.save(tmp_path / "never-written")
    with pytest.raises(ValueError, match="finite non-negative counts"):
        ml.NearestNeighbors(metric="minmax").fit(-np.ones((4, 3), np.float32))


def test_kneighbors_classifier_and_regressor_on_fingerprints():
    bits = _bits(90, seed=23)
    packed = np.packbits(bits, axis=1)
    y = (np.arange(90) % 3).astype(np.int32)
    clf = ml.KNeighborsClassifier(n_neighbors=7, metric="tanimoto").fit(packed, y)
    proba = np.asarray(clf.predict_proba(packed))
    assert proba.shape == (90, 3)
    assert np.all(np.isin(np.round(proba * 7), np.arange(8)))  # each a count of the 7 neighbours' votes
    pred = np.asarray(clf.predict(packed))
    assert pred.dtype == np.int64 and pred.shape == (90,)
    names = np.array(["a", "b", "c"])[y]
    got = ml.KNeighborsClassifier(n_neighbors=7, metric="jaccard").fit(bits, names).predict(bits)
    assert set(np.asarray(got).tolist()) <= {"a", "b", "c"}
    counts = _counts(60, 20, 0.5, 24)
    target = np.arange(60, dtype=np.float32)
    reg = ml.KNeighborsRegressor(n_neighbors=4, metric="minmax").fit(counts, target)
    assert np.asarray(reg.predict(counts)).shape == (60,)
    nn = ml.NearestNeighbors(n_neighbors=2, metric="tanimoto").fit(packed)
    nn.set_params(metric="euclidean")
    nn.fit(counts)
    assert np.asarray(nn.kneighbors(counts[:3])[1]).shape == (3, 2)


def test_radius_neighbors_tanimoto_surface():
    bits = _bits(150, seed=31)
    packed = np.packbits(bits, axis=1)
    rn = ml.RadiusNeighbors(radius=0.75, metric="tanimoto").fit(packed)
    assert rn.n_samples_fit_ == 150 and rn.n_features_in_ == packed.shape[1]
    dist, ind = rn.radius_neighbors(packed[:12])
    assert len(dist) == 12 and len(ind) == 12
    for r in range(12):
        row_i, row_d = np.asarray(ind[r]), np.asarray(dist[r])
        assert row_i.dtype == np.int64 and row_d.dtype == np.float32
        assert np.all(np.diff(row_i) > 0) and np.all(row_d <= np.float32(0.75))
    sd, si = rn.radius_neighbors(packed[:12], sort_results=True)
    for r in range(12):
        assert sorted(np.asarray(si[r]).tolist()) == np.asarray(ind[r]).tolist()
        d = np.asarray(sd[r])
        assert np.all(d[1:] >= d[:-1])
    only = rn.radius_neighbors(packed[:12], radius=0.5, return_distance=False)
    assert all(set(np.asarray(only[r]).tolist()) <= set(np.asarray(ind[r]).tolist()) for r in range(12))
    own = rn.radius_neighbors(return_distance=False)
    assert len(own) == 150 and all(r in set(np.asarray(own[r]).tolist()) for r in range(150))
    jd, ji = ml.RadiusNeighbors(radius=0.75, metric="jaccard").fit(bits).radius_neighbors(bits[:12])
    for r in range(12):
        assert np.array_equal(np.asarray(ji[r]), np.asarray(ind[r])) and _same_bits(jd[r], dist[r])


def test_radius_neighbors_minmax_and_refusals(tmp_path):
    counts = _counts(70, 24, 0.6, 32)
    rn = ml.RadiusNeighbors(radius=0.6, metric="minmax", algorithm="brute").fit(counts)
    with pytest.raises(ValueError, match="finite non-negative counts"):
        rn.radius_neighbors(-counts[:2])
    with pytest.raises(ValueError, match="finite non-negative counts"):
        ml.RadiusNeighbors(metric="minmax").fit(-counts)
    packed = np.packbits(_bits(40, seed=33), axis=1)
    fitted = ml.RadiusNeighbors(radius=0.7, metric="tanimoto").fit(packed)
    with pytest.raises(ValueError, match="packed bytes"):
        fitted.radius_neighbors(packed[:, :8])
    with pytest.raises(TypeError, match="packbits"):
        fitted.radius_neighbors(packed.astype(np.float32))
    with pytest.raises(ValueError, match="sort_results"):
        fitted.radius_neighbors(packed, return_distance=False, sort_results=True)
    with pytest.raises(ValueError, match="radius"):
        fitted.radius_neighbors(packed, radius=-1.0)
    with pytest.raises(TypeError, match="packbits"):
        ml.RadiusNeighbors(metric="tanimoto").fit(packed.astype(np.float32))
    with pytest.raises(ValueError, match="brute force"):
        ml.RadiusNeighbors(metric="tanimoto", algorithm="rbc").fit(packed)
    with pytest.raises(ValueError, match="p is read only"):
        ml.RadiusNeighbors(metric="tanimoto", p=3).fit(packed)
    with pytest.raises(ValueError, match="positive and finite"):
        ml.RadiusNeighbors(radius=0.0, metric="tanimoto").fit(packed)
    with pytest.raises(Exception, match="fingerprint metric"):
        fitted.save(tmp_path / "never-written")
    fitted.set_params(metric="euclidean")
    fitted.fit(counts)
    assert len(fitted.radius_neighbors(counts[:3], radius=2.0, return_distance=False)) == 3


def test_svc_tanimoto_kernel_is_the_precomputed_gram():
    bits = _bits(80, seed=41)
    packed = np.packbits(bits, axis=1)
    y = (np.arange(80) % 2).astype(np.int64)
    clf = ml.SVC(kernel="tanimoto", C=2.0).fit(packed, y)
    assert clf.n_features_in_ == packed.shape[1]
    ref = ml.SVC(kernel="precomputed", C=2.0).fit(ml.tanimoto_similarity(packed), y)
    q = packed[:17]
    Kq = ml.tanimoto_similarity(q, packed)
    support = np.asarray(clf.support_)
    assert np.array_equal(support, np.asarray(ref.support_))
    sv = np.asarray(clf.support_vectors_)
    assert sv.dtype == np.uint8 and np.array_equal(sv, packed[support])
    assert np.array_equal(np.asarray(clf.dual_coef_), np.asarray(ref.dual_coef_))
    assert np.array_equal(np.asarray(clf.n_support_), np.asarray(ref.n_support_))
    assert _same_bits(clf.decision_function(q), ref.decision_function(Kq))
    assert np.array_equal(np.asarray(clf.predict(q)), np.asarray(ref.predict(Kq)))
    y3 = (np.arange(80) % 3).astype(np.int64)
    multi = ml.SVC(kernel="tanimoto").fit(bits, y3)
    assert np.asarray(multi.predict(bits[:9])).shape == (9,)
    assert np.array_equal(np.asarray(multi.support_vectors_), bits[np.asarray(multi.support_)].astype(np.uint8))
    words = np.ascontiguousarray(packed[:, :32]).view(np.uint32)
    w32 = ml.SVC(kernel="tanimoto").fit(words, y)
    assert np.array_equal(np.asarray(w32.support_vectors_), words[np.asarray(w32.support_)])


def test_svr_minmax_kernel_is_the_precomputed_gram():
    counts = _counts(70, 16, 0.7, 42)
    target = np.arange(70, dtype=np.float32) / 10
    reg = ml.SVR(kernel="minmax", C=3.0).fit(counts, target)
    assert reg.n_features_in_ == 16
    sv = np.asarray(reg.support_vectors_)
    assert sv.dtype == np.float32 and np.array_equal(sv, counts[np.asarray(reg.support_)])
    ref = ml.SVR(kernel="precomputed", C=3.0).fit(ml.minmax_similarity(counts), target)
    assert _same_bits(reg.predict(counts[:11]), ref.predict(ml.minmax_similarity(counts[:11], counts)))


def test_svm_fingerprint_kernel_refusals(tmp_path):
    packed = np.packbits(_bits(40, seed=43), axis=1)
    y = (np.arange(40) % 2).astype(np.int64)
    clf = ml.SVC(kernel="tanimoto").fit(packed, y)
    with pytest.raises(TypeError, match="packbits"):
        ml.SVC(kernel="tanimoto").fit(packed.astype(np.float32), y)
    with pytest.raises(ValueError, match="packed bytes"):
        clf.predict(packed[:, :8])
    with pytest.raises(Exception, match="tanimoto"):
        clf.save(tmp_path / "never-written")
    with pytest.raises(ValueError, match="finite non-negative counts"):
        ml.SVR(kernel="minmax").fit(-np.ones((6, 3), np.float32), np.zeros(6, np.float32))
    with pytest.raises(NotImplementedError, match="degree"):
        ml.SVC(kernel="tanimoto", degree=2).fit(packed, y)
    clf.set_params(kernel="rbf")
    assert np.asarray(clf.fit(packed.astype(np.float32), y).predict(packed.astype(np.float32))).shape == (40,)
