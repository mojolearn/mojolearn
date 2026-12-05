# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DECOMP LANE'S IDENTITY LANES.
#
# Owned by the `decomp` expansion lane. tools/identity_break.py executes this
# file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`), so a lane here is written exactly like a lane there:
#
#     @lane("decomp-example")
#     def _(ml, X, yc, yr, Xh=None):
#         m = ml.Example().fit(X)
#         return _fit(dict(out=_h(m.transform(X[:256]))), m, lambda e: (e.transform(Xh[:256]),))
#
#     _batch_decl(_rows_calls("transform", sl=slice(0, 256)), "decomp-example")
#
# Rules the loader enforces: spell every lane name literally; add only your
# own lanes (to LANES and the per-lane registries); rebind no existing name;
# prefix your own helpers with `_decomp_`. No imports are needed: np, _h,
# _fit, _rows_calls and the rest are this module's.


@lane("x-decomp-ipca")
def _(ml, X, yc, yr, Xh=None):
    m = ml.IncrementalPCA(n_components=6, batch_size=4000).fit(X)
    w = ml.IncrementalPCA(n_components=4, whiten=True, batch_size=5000).fit(X[:10000])
    return _fit(dict(components=_h(m.components_), sv=_h(m.singular_values_), mean=_h(m.mean_),
                     var=_h(m.var_), ev=_h(m.explained_variance_), evr=_h(m.explained_variance_ratio_),
                     noise=_h(np.float32(m.noise_variance_)), transform=_h(m.transform(X[:256])),
                     inverse=_h(m.inverse_transform(m.transform(X[:64]))),
                     white=_h(w.transform(X[:256]), w.inverse_transform(w.transform(X[:64])))),
                m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-decomp-ipca")


@lane("x-decomp-grp")
def _(ml, X, yc, yr, Xh=None):
    m = ml.GaussianRandomProjection(n_components=8, random_state=11, compute_inverse_components=True).fit(X)
    return _fit(dict(components=_h(m.components_), inverse=_h(m.inverse_components_),
                     transform=_h(m.transform(X[:512])), back=_h(m.inverse_transform(m.transform(X[:64])))),
                m, lambda e: (e.transform(Xh[:512]),))


@lane("x-decomp-srp")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SparseRandomProjection(n_components=12, random_state=5).fit(X)
    t = ml.SparseRandomProjection(n_components=6, density=0.6, random_state=9,
                                  compute_inverse_components=True).fit(X)
    return _fit(dict(components=_h(m.components_), transform=_h(m.transform(X[:512])),
                     t_components=_h(t.components_), t_inverse=_h(t.inverse_components_),
                     t_transform=_h(t.transform(X[:512]))),
                m, lambda e: (e.transform(Xh[:512]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-decomp-grp", "x-decomp-srp")



@lane("x-decomp-nmf")
def _(ml, X, yc, yr, Xh=None):
    A = np.abs(X[:2000])
    m = ml.NMF(n_components=5, max_iter=40, tol=1e-6)
    W = m.fit_transform(A)
    u = ml.NMF(n_components=4, solver="mu", init="random", random_state=3, max_iter=40, tol=1e-6,
               alpha_W=0.01, l1_ratio=0.5)
    Wu = u.fit_transform(A)
    a = ml.NMF(n_components=3, init="nndsvdar", random_state=1, max_iter=20).fit(A[:500])
    sh = ml.NMF(n_components=3, shuffle=True, random_state=4, max_iter=15, tol=1e-6).fit(A[:500])
    kl = ml.NMF(n_components=3, solver="mu", beta_loss="kullback-leibler", max_iter=20, tol=1e-6).fit(A[:500])
    isd = ml.NMF(n_components=2, solver="mu", beta_loss="itakura-saito", init="random", random_state=2,
                 max_iter=20, tol=1e-6).fit(A[:500] + np.float32(0.1))
    return _fit(dict(W=_h(W), H=_h(m.components_), err=_h(np.float32(m.reconstruction_err_)),
                     it=_h(np.int32(m.n_iter_)), T=_h(m.transform(A[:128])), Wu=_h(Wu), Hu=_h(u.components_),
                     Tu=_h(u.transform(A[:128])), Ha=_h(a.components_), Hsh=_h(sh.components_), Hkl=_h(kl.components_), ekl=_h(np.float64(kl.reconstruction_err_)),
                     His=_h(isd.components_)),
                m, lambda e: (e.transform(np.abs(Xh[:128])),))


@lane("x-decomp-fastica")
def _(ml, X, yc, yr, Xh=None):
    # lane verify-light-1, 2026-11-28 (`_Dealer`): the parallel logcosh fit is the anchor on every cell; the
    # deflation exp and the cube fits are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1) (12 s on the worst 0.9.0
    # Apple cell). Every size, option and iteration count is unchanged.
    deal = _Dealer()
    S = X[:3000]
    m = ml.FastICA(n_components=5, random_state=2, max_iter=60)
    src = m.fit_transform(S)
    deal.take()
    parts = dict(src=_h(src), comp=_h(m.components_), mix=_h(m.mixing_), white=_h(m.whitening_),
                 it=_h(np.int32(m.n_iter_)), inv=_h(m.inverse_transform(src[:64])))
    if deal.take():
        e = ml.FastICA(n_components=3, fun="exp", algorithm="deflation", whiten="arbitrary-variance",
                       random_state=4, max_iter=40).fit(S)
        parts.update(ecomp=_h(e.components_), et=_h(e.transform(S[:64])))
    if deal.take():
        c = ml.FastICA(fun="cube", random_state=6, max_iter=30).fit(S[:1000])
        parts["ccomp"] = _h(c.components_)
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-decomp-fastica")


@lane("x-decomp-factor-analysis")
def _(ml, X, yc, yr, Xh=None):
    # 2026-11-28 lane/verify-speed-2: EM iterations 60 -> 16, 40 -> 12, the fit_transform 20 -> 8 (36.3 s a cell
    # on the 0.9.0 Apple record against 0.08 s on the CPU column: the Metal cost is per EM step). Each EM step is the
    # same SVD / Gram update and the same tolerance test, so 16, 12 and 8 still repeat it and still read the test;
    # the rows (the n >= d QR, one pass) and every rotation are unchanged.
    # lane verify-light-1, 2026-11-28 (`_Dealer`): the main fit is the anchor on every cell; the varimax, the
    # quartimax and the fit_transform fits are dealt to `base` and one other fixture each (lane verify-strength-1) (62 s on the worst 0.9.0 Apple cell)
    deal = _Dealer()
    m = ml.FactorAnalysis(n_components=4, max_iter=16).fit(X[:5000])
    parts = dict(comp=_h(m.components_), psi=_h(m.noise_variance_), ll=_h(np.float64(m.loglike_)),
                 T=_h(m.transform(X[:256])), cov=_h(m.get_covariance()), prec=_h(m.get_precision()),
                 ss=_h(m.score_samples(X[:256])))
    deal.take()
    if deal.take():
        parts["vcomp"] = _h(ml.FactorAnalysis(n_components=3, rotation="varimax", max_iter=12).fit(X[:2000]).components_)
    if deal.take():
        parts["qcomp"] = _h(ml.FactorAnalysis(n_components=3, rotation="quartimax", max_iter=12).fit(X[:2000]).components_)
    if deal.take():
        # fit_transform: fit, then transform, in one call
        parts["ft"] = _h(ml.FactorAnalysis(n_components=3, max_iter=8).fit_transform(X[:2000]))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]), e.score_samples(Xh[:256])))


_batch_decl(_rows_calls("transform", "score_samples", sl=slice(0, 256)), "x-decomp-factor-analysis")


@lane("x-decomp-spectral-rbf")
def _(ml, X, yc, yr, Xh=None):
    # per-column scale to [-1, 1] (elementwise IEEE division, the same bytes on
    # every box) so the `wide` fixture's 1e4 columns do not underflow every
    # off-diagonal affinity to zero
    S = (X[:300] / (np.abs(X[:300]).max(axis=0) + np.float32(1))).astype(np.float32)
    m = ml.SpectralEmbedding(n_components=3, affinity="rbf", gamma=0.5).fit(S)
    d = ml.SpectralEmbedding(n_components=2, affinity="rbf").fit(S[:200])
    # a distance matrix from the lane's own (identical) affinity: 1 - aff is
    # one IEEE subtraction per entry, the same bytes on every box
    dist = (np.float32(1) - np.asarray(m.affinity_matrix_)).astype(np.float32)
    p = ml.SpectralEmbedding(n_components=2, affinity="precomputed_nearest_neighbors", n_neighbors=12).fit(dist)
    # a float eigen_tol (the Lanczos tolerance) on both binding entries: the
    # precomputed graph (rbf) and the dataset's kNN graph
    t = ml.SpectralEmbedding(n_components=3, affinity="rbf", gamma=0.5, eigen_tol=1e-3).fit(S)
    tk = ml.SpectralEmbedding(n_components=2, n_neighbors=10, eigen_tol=2e-2).fit(S)
    return _fit(dict(emb=_h(m.embedding_), aff=_h(m.affinity_matrix_), demb=_h(d.embedding_),
                     pemb=_h(p.embedding_), paff=_h(p.affinity_matrix_),
                     temb=_h(t.embedding_), tkemb=_h(tk.embedding_)))


@lane("x-decomp-lu")
def _(ml, X, yc, yr, Xh=None):
    n = X.shape[1]
    A = np.ascontiguousarray(X[:n, :n])
    B = np.ascontiguousarray(X[n:n + 24, :n].T)
    lu, piv = ml.lu_factor(A)
    x = ml.lu_solve((lu, piv), B)
    v = ml.lu_solve((lu, piv), np.ascontiguousarray(X[200, :n]))
    s = ml.solve(np.ascontiguousarray(X[300:300 + n, :n].T), np.ascontiguousarray(X[400, :n]))
    xt = ml.lu_solve((lu, piv), B, trans=1)
    # the pair lu_factor returned (its device factor or its own copy of A),
    # not a rebuilt (lu, piv) tuple
    pair = ml.lu_factor(A)
    xp = ml.lu_solve(pair, B)
    vp = ml.lu_solve(pair, np.ascontiguousarray(X[200, :n]))
    # numpy's eigh reads ONE triangle: a non-symmetric input, both triangles
    G = np.ascontiguousarray(X[:6, :6])
    wl, vl = ml.linalg.eigh(G)
    wu, vu = ml.linalg.eigh(G, UPLO="U")
    # numpy.linalg.qr's Q modes and svd's U (geqrf + orgqr, DEVIATION 5320):
    # tall, wide and a duplicated column (a null direction of U)
    T = np.ascontiguousarray(X[:40, :n])
    W = np.ascontiguousarray(X[:max(1, min(5, n - 1)), :n])          # wide: fewer rows than columns
    D = np.ascontiguousarray(np.stack([X[:30, 0], X[:30, 1], X[:30, 1], X[:30, 2]], 1))
    qt, rt = ml.linalg.qr(T, mode="reduced")
    qc, rc = ml.linalg.qr(T, mode="complete")
    hw, tw = ml.linalg.qr(W, mode="raw")
    qw, rw = ml.linalg.qr(W, mode="reduced")
    us, ss, vs = ml.linalg.svd(T, full_matrices=False)
    ud, sd, vd = ml.linalg.svd(D)
    uw, sw, vw = ml.linalg.svd(W)
    return _fit(dict(lu=_h(lu), piv=_h(piv), x=_h(x), v=_h(v), s=_h(s), xt=_h(xt), pair=_h(xp, vp),
                     eigl=_h(wl, vl), eigu=_h(wu, vu),
                     qr=_h(qt, rt, qc, rc), qraw=_h(hw, tw, qw, rw), svd=_h(us, ss, vs), svdd=_h(ud, sd, vd),
                     svdw=_h(uw, sw, vw)))


@lane("x-decomp-lstsq-rsvd")
def _(ml, X, yc, yr, Xh=None):
    U, s, Vt = ml.randomized_svd(X[:4000], 4, random_state=0)
    Ut, st, Vtt = ml.randomized_svd(np.ascontiguousarray(X[:12].T), 3, n_iter=2, random_state=1)
    x, res, rank, sv = ml.lstsq(X[:600], yr[:600])
    xm, resm, rankm, _ = ml.lstsq(X[:300], np.ascontiguousarray(X[300:600, :3]))
    return _fit(dict(U=_h(U), s=_h(s), Vt=_h(Vt), Ut=_h(Ut), st=_h(st), Vtt=_h(Vtt), x=_h(x), res=_h(res),
                     rank=_h(np.int32(rank)), sv=_h(sv), xm=_h(xm), resm=_h(resm), rankm=_h(np.int32(rankm))))


@lane("x-decomp-pls")
def _(ml, X, yc, yr, Xh=None):
    # lane verify-light-1, 2026-11-28 (`_Dealer`): the PLSRegression is the anchor on every cell; the canonical, CCA,
    # svd-canonical and two-target fits are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1) with its own score
    # (13 s on the worst 0.9.0 Apple cell). Every size and option is unchanged.
    deal = _Dealer()
    m = ml.PLSRegression(n_components=3).fit(X[:2000], yr[:2000])
    deal.take()
    parts = dict(coef=_h(m.coef_), xw=_h(m.x_weights_), xr=_h(m.x_rotations_), pred=_h(m.predict(X[:256])),
                 T=_h(m.transform(X[:256])), it=_h(np.int32(m.n_iter_)),
                 # score: y as float32, predict, R^2, in one call
                 score=_h(np.float64(m.score(X[:256], yr[:256]))))
    if deal.take():
        c = ml.PLSCanonical(n_components=2).fit(X[:2000, :10], np.ascontiguousarray(X[:2000, 10:14]))
        parts.update(c_xr=_h(c.x_rotations_), c_yr=_h(c.y_rotations_),
                     c_T=_h(*c.transform(X[:256, :10], np.ascontiguousarray(X[:256, 10:14]))),
                     c_score=_h(np.float64(c.score(X[:256, :10], np.ascontiguousarray(X[:256, 10:14])))))
    if deal.take():
        a = ml.CCA(n_components=2, max_iter=100).fit(X[:1000, :8], np.ascontiguousarray(X[:1000, 8:12]))
        parts.update(a_xr=_h(a.x_rotations_), a_yr=_h(a.y_rotations_), a_it=_h(np.int32(a.n_iter_)))
    if deal.take():
        cs = ml.PLSCanonical(n_components=2, algorithm="svd").fit(X[:2000, :10], np.ascontiguousarray(X[:2000, 10:14]))
        parts["cs_xr"] = _h(cs.x_rotations_, cs.y_rotations_)
    if deal.take():
        Y2 = np.ascontiguousarray(np.stack([yr[:2000], X[:2000, 3]], axis=1))
        m2 = ml.PLSRegression(n_components=2, scale=False).fit(X[:2000], Y2)
        parts.update(m2=_h(m2.coef_, m2.predict(X[:256])), m2_score=_h(np.float64(m2.score(X[:256], Y2[:256]))))
    return _fit(parts, m, lambda e: (e.predict(Xh[:256]), e.transform(Xh[:256])))


_batch_decl(_rows_calls("predict", "transform", sl=slice(0, 256)), "x-decomp-pls")


@lane("x-decomp-dict-learning")
def _(ml, X, yc, yr, Xh=None):
    # lane verify-light-1, 2026-11-28 (`_Dealer`): the first DictionaryLearning and the three SparseCoders over its
    # dictionary are the anchor on every cell; the cd, threshold and mini-batch fits are dealt to `base` and one of
    # the other eight fixtures each (lane verify-strength-1), each twice per side (11 s on the worst 0.9.0 Apple
    # cell). Every size and option is unchanged.
    deal = _Dealer()
    S = X[:300]
    m = ml.DictionaryLearning(n_components=6, alpha=0.5, max_iter=8, random_state=0)
    code = m.fit_transform(S)
    deal.take()
    sc = ml.SparseCoder(m.components_, transform_algorithm="lasso_cd", transform_alpha=0.2)
    sct = ml.SparseCoder(m.components_, transform_algorithm="threshold", transform_alpha=0.1, split_sign=True)
    scl = ml.SparseCoder(m.components_, transform_algorithm="lars", transform_n_nonzero_coefs=3)
    parts = dict(sc=_h(sc.transform(S[:128]), sct.transform(S[:128])), scl=_h(scl.transform(S[:32])), code=_h(code),
                 D=_h(m.components_), err=_h(np.float64(m.error_)), T=_h(m.transform(S[:128])))
    if deal.take():
        c = ml.DictionaryLearning(n_components=5, alpha=0.3, max_iter=6, fit_algorithm="cd",
                                  transform_algorithm="lasso_cd", split_sign=True, random_state=1).fit(S)
        parts.update(cD=_h(c.components_), cT=_h(c.transform(S[:128])))
    if deal.take():
        t = ml.DictionaryLearning(n_components=4, alpha=0.2, max_iter=5, transform_algorithm="threshold",
                                  transform_alpha=0.1, positive_dict=True, positive_code=True).fit(S[:200])
        parts["tT"] = _h(t.transform(S[:128]), t.components_)
    if deal.take():
        mb = ml.MiniBatchDictionaryLearning(n_components=5, alpha=0.4, batch_size=64, max_iter=3, random_state=2,
                                            transform_algorithm="lasso_lars").fit(X[:600])
        parts.update(mbD=_h(mb.components_), mbT=_h(mb.transform(S[:128])), mbn=_h(np.int32(mb.n_steps_)))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


@lane("x-decomp-sparse-pca")
def _(ml, X, yc, yr, Xh=None):
    S = X[:300]
    m = ml.SparsePCA(n_components=4, alpha=1, max_iter=8, random_state=0).fit(S)
    c = ml.SparsePCA(n_components=3, alpha=0.5, max_iter=6, method="cd").fit(S)
    b = ml.MiniBatchSparsePCA(n_components=3, alpha=1, max_iter=4, batch_size=4, random_state=3).fit(X[:200])
    return _fit(dict(comp=_h(m.components_), T=_h(m.transform(S[:128])), err=_h(np.float64(m.error_)),
                     ccomp=_h(c.components_), bcomp=_h(b.components_), bT=_h(b.transform(S[:128]))),
                m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-decomp-dict-learning", "x-decomp-sparse-pca")


@lane("x-decomp-lda")
def _(ml, X, yc, yr, Xh=None):
    # counts: |X| rounded down to integers (elementwise, the same bytes on every box)
    C = np.floor(np.abs(X[:400]) * np.float32(3)).astype(np.float32)
    C = np.minimum(C, np.float32(50))
    m = ml.LatentDirichletAllocation(n_components=4, max_iter=5, random_state=0).fit(C)
    o = ml.LatentDirichletAllocation(n_components=3, learning_method="online", batch_size=100, max_iter=2,
                                     random_state=1).fit(C)
    return _fit(dict(comp=_h(m.components_), bound=_h(np.float32(m.bound_)), T=_h(m.transform(C[:128])),
                     score=_h(np.float64(m.score(C[:128]))), ocomp=_h(o.components_), oT=_h(o.transform(C[:128]))),
                m, lambda e: (e.transform(np.minimum(np.floor(np.abs(Xh[:256]) * np.float32(3)), np.float32(50)).astype(np.float32)),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256),
                        prep=lambda Xh: np.minimum(np.floor(np.abs(Xh) * np.float32(3)), np.float32(50)).astype(np.float32)),
            "x-decomp-lda")


@lane("x-decomp-manifold")
def _(ml, X, yc, yr, Xh=None):
    S = X[:160]
    iso = ml.Isomap(n_neighbors=8, n_components=3).fit(S)
    # 2026-11-05 lane/slow-verification-lanes: SMACOF iterations halved
    # (40 -> 20, 30 -> 15, nonmetric 25 -> 12; each iteration is the same
    # Guttman step) and the shift-invert LLE at 240 rows (was 300; the
    # 'auto' rule takes it past 200 rows, bindings/mojolearn/_expansion_decomp.py:4385).
    # Every other size is kept: each fit's eigh stays on its side of n = 64
    # and the radius Isomap's graph keeps the radius it was built for.
    # 2026-11-28 lane/verify-speed-2: SMACOF iterations again (20 -> 8, 15 -> 6, nonmetric 12 -> 6; 29.8 s a cell
    # on the 0.9.0 Apple record against 1.3 s on the CPU column): each iteration is the same Guttman step and
    # stress test, n_init stays 2 (the best-of-inits choice). Every Isomap and LLE fit is unchanged.
    # lane verify-light-1, 2026-11-28 (`_Dealer`): the first Isomap fit is the anchor on every cell (it answers the
    # infer and batch columns and sets the radius below); the other fourteen fits are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1),
    # each twice per side (38 s on the worst 0.9.0 Apple cell). Every size, option and iteration count is unchanged.
    rad = float(np.asarray(iso.dist_matrix_).max()) * 0.25

    def md_part():
        md = ml.MDS(n_components=2, init="random", n_init=2, max_iter=8, random_state=0)
        emb = md.fit_transform(S[:100])
        return dict(md=_h(emb), mds=_h(np.float64(md.stress_)))

    def ir_part():
        # the radius is a quarter of the largest kNN geodesic (this lane's own identical output, one exact float64
        # product)
        ir = ml.Isomap(n_neighbors=None, radius=rad, n_components=2, path_method="FW").fit(S[:100])
        return dict(ir=_h(ir.embedding_, ir.dist_matrix_, ir.transform(S[:32])))

    def nm_part():
        nm = ml.MDS(n_components=2, metric_mds=False, init="random", max_iter=6, random_state=1)
        nemb = nm.fit_transform(S[:60])
        return dict(nm=_h(nemb, np.float64(nm.stress_), np.int32(nm.n_iter_)))

    def lle_part():
        lle = ml.LocallyLinearEmbedding(n_neighbors=10, n_components=2).fit(S)
        return dict(lle=_h(lle.embedding_), lleT=_h(lle.transform(Xh[:64])))

    def li_part():
        # past 200 rows: the shift-invert subspace iteration (eigen_solver='auto')
        li = ml.LocallyLinearEmbedding(n_neighbors=10, n_components=2, random_state=0).fit(X[:240])
        return dict(li=_h(li.embedding_, np.float64(li.reconstruction_error_)))

    def mo_part():
        mo = ml.LocallyLinearEmbedding(n_neighbors=10, n_components=2, method="modified").fit(S[:80])
        return dict(mo=_h(mo.embedding_, np.float64(mo.reconstruction_error_)))

    def iso_metric_part(key, **kw):
        def part():
            m = ml.Isomap(n_neighbors=8, n_components=2, **kw).fit(S[:100])
            return {key: _h(m.embedding_, m.transform(S[:16]) if key != "ip" else m.dist_matrix_)}
        return part

    units = [
        lambda: dict(cm=_h(ml.ClassicalMDS(n_components=2).fit(S).embedding_)),
        md_part,
        lambda: dict(mc=_h(ml.MDS(n_components=2, init="classical_mds", max_iter=6).fit(S[:100]).embedding_)),
        lle_part,
        li_part,
        lambda: dict(lt=_h(ml.LocallyLinearEmbedding(n_neighbors=8, n_components=2, method="ltsa").fit(S[:80]).embedding_)),
        lambda: dict(he=_h(ml.LocallyLinearEmbedding(n_neighbors=10, n_components=2, method="hessian").fit(S[:80]).embedding_)),
        mo_part,
        ir_part,
        nm_part,
        iso_metric_part("im", metric="manhattan"),
        iso_metric_part("ic", metric="cosine"),
        iso_metric_part("ip", metric="minkowski", p=3),
        lambda: (lambda cc: dict(cc=_h(cc.embedding_, cc.dissimilarity_matrix_)))(
            ml.ClassicalMDS(n_components=2, metric="chebyshev").fit(S[:80])),
    ]
    parts = dict(iso=_h(iso.embedding_), isod=_h(iso.dist_matrix_), isoT=_h(iso.transform(Xh[:64])))
    for unit in _spread(units, anchor=0):  # driver-loop: over this cell's dealt manifold fits
        parts.update(unit())
    return _fit(parts, iso, lambda e: (e.transform(Xh[:128]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 128)), "x-decomp-manifold")


@lane("x-decomp-robust-cov")
def _(ml, X, yc, yr, Xh=None):
    # lane verify-light-1, 2026-11-28 (AGENTS.md "Verification has light fixtures"): 49.3 s a cell on the 0.9.0
    # Apple record, every C-step of three searches paying its launches and one wait on Metal. ONE multivariate
    # search now: the EllipticEnvelope fit IS a MinCovDet fit (its subclass), so its raw and reweighted state,
    # support, distances and mahalanobis are the MinCovDet parts (was a second MinCovDet(random_state=0) search
    # on the same rows at the default support; the default-support MinCovDet is generic-attrs-decomp's and
    # check-generic-decomp's, the d = 1 default here). Rows 400 (the n <= 500 plan) and every option unchanged.
    # lane fixtures-light-2, 2026-11-29: the 400 x 6 rows are `_decomp_mcd_core` (280 core rows = h at support
    # 0.7, 120 pushed out), so the ten kept candidates each stop after one C-step instead of running to their
    # natural stop; the 30 trials' two steps, the loop's finite stopping test, the reweighting, the envelope's
    # offset and scores are reached as before. Every arm of the lane is a one-ulp sum / GEMM / LU / upload or
    # count fault, reached by any rows the search runs on.
    S = _decomp_mcd_core(X, 400, 6, 280)
    e = ml.EllipticEnvelope(contamination=0.05, random_state=1, support_fraction=0.7).fit(S)
    m = e
    one = ml.MinCovDet().fit(np.ascontiguousarray(X[:300, 5:6]))
    lab = np.where(X[:128, 0] > 0, 1, -1).astype(np.int32)
    esc = np.float64([e.score(S[:128], lab), e.score(S[:128], lab, sample_weight=np.abs(X[:128, 1]) + np.float32(1))])
    return _fit(dict(loc=_h(m.location_), cov=_h(m.covariance_), rloc=_h(m.raw_location_), rcov=_h(m.raw_covariance_),
                     sup=_h(np.asarray(m.support_, dtype=np.int8)), dist=_h(m.dist_), maha=_h(m.mahalanobis(S[:128])),
                     eoff=_h(np.float64(e.offset_)), esc=_h(esc), one=_h(one.location_, one.covariance_, one.dist_), edec=_h(e.decision_function(S[:128])), epred=_h(e.predict(S[:128]))),
                e, lambda est: (est.decision_function(np.ascontiguousarray(Xh[:256, :6])),
                                est.predict(np.ascontiguousarray(Xh[:256, :6]))))


_batch_decl(_rows_calls("decision_function", "predict", sl=np.s_[:256, :6]), "x-decomp-robust-cov")


@lane("x-decomp-als")
def _(ml, X, yc, yr, Xh=None):
    # implicit feedback: positive entries of the first 300 rows, 16 items
    R = np.maximum(X[:300], np.float32(0)).astype(np.float32)
    m = ml.AlternatingLeastSquares(factors=6, regularization=0.05, alpha=2.0, iterations=4, random_state=0).fit(R)
    ids, sc = m.recommend(3, R, N=5)
    sid, ssc = m.similar_items(2, N=4)
    lo = ml.AlternatingLeastSquares(factors=4, regularization=0.1, iterations=3, calculate_training_loss=True,
                                    random_state=2).fit(R[:120])
    # implicit's conjugate-gradient solver (use_cg=True, DEVIATION 5321)
    cg = ml.AlternatingLeastSquares(factors=6, regularization=0.05, alpha=2.0, iterations=4, use_cg=True,
                                    random_state=0).fit(R)
    cg1 = ml.AlternatingLeastSquares(factors=5, iterations=2, use_cg=True, cg_steps=1, random_state=4).fit(R[:150])
    return _fit(dict(U=_h(m.user_factors), V=_h(m.item_factors), rid=_h(ids), rsc=_h(sc), sid=_h(sid), ssc=_h(ssc),
                     loss=_h(np.float64(lo.training_loss_), lo.user_factors),
                     cg=_h(cg.user_factors, cg.item_factors), cg1=_h(cg1.user_factors, cg1.item_factors)), est=m)


@lane("x-decomp-pca-randomized")
def _(ml, X, yc, yr, Xh=None):
    # lane verify-light-1, 2026-11-28 (`_Dealer`): the randomized PCA is the anchor on every cell (it answers the
    # infer and batch columns); the six other fits are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1) (17 s on the
    # worst 0.9.0 Apple cell). Every size and option is unchanged.
    deal = _Dealer()
    p = ml.PCA(n_components=4, svd_solver="randomized", random_state=3).fit(X[:4000])
    deal.take()
    parts = dict(pc=_h(p.components_), pev=_h(p.explained_variance_, p.explained_variance_ratio_, p.singular_values_),
                 pnv=_h(np.float64(p.noise_variance_)), pT=_h(p.transform(X[:256])))
    if deal.take():
        w = ml.PCA(n_components=3, svd_solver="randomized", whiten=True, iterated_power=2).fit(X[:2000])
        parts["wT"] = _h(w.transform(X[:256]))
    if deal.take():
        t = ml.TruncatedSVD(n_components=5, algorithm="randomized", random_state=1).fit(X[:4000])
        parts.update(tc=_h(t.components_, t.singular_values_, t.explained_variance_ratio_), tT=_h(t.transform(X[:256])))
    if deal.take():
        f = ml.PCA(n_components=0.8, svd_solver="full").fit(X[:3000])
        parts.update(fc=_h(f.components_, f.explained_variance_), fnv=_h(np.float64(f.noise_variance_)),
                     fT=_h(f.transform(X[:256])))
    if deal.take():
        # svd_solver='arpack' is refused by name (merge review, 2026-09-27); this
        # part is the 'full' arm at the same n_components it ran, the same bits
        a = ml.PCA(n_components=3, svd_solver="full").fit(X[:3000])
        parts["ac"] = _h(a.components_, a.explained_variance_, a.transform(X[:256]))
    if deal.take():
        mle = ml.PCA(n_components="mle", svd_solver="full").fit(X[:3000])
        parts["mle"] = _h(np.int32(mle.n_components_), mle.components_, np.float64(mle.noise_variance_))
    if deal.take():
        ta = ml.TruncatedSVD(n_components=4).fit(X[:4000])   # was 'arpack' (refused now): the same arm
        parts["ta"] = _h(ta.components_, ta.singular_values_, ta.explained_variance_, ta.explained_variance_ratio_)
    return _fit(parts, p, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-decomp-pca-randomized")


# ---------------------------------------------------------------- sparse (CSR) PCA and TruncatedSVD
# Lane sc-sparse-pca-1 (2026-11-28; RECORD OWED: the lane has no reference yet, the next release records it).
# The doors take the sparse route for an exact SciPy CSR container (bindings/host_sparse_native_door.mojo
# `host_sparse_format`, which recognizes the container by its loaded module and reads its instance storage:
# `_shape`, `data`, `indices`, `indptr`). Verification installs no SciPy, so when `scipy.sparse` is not loaded
# the lane builds a stand-in of that storage layout under the module names the admission recognizes, for the
# lane's own calls only, and removes it afterwards; when SciPy is loaded its own `csr_matrix` is used. Both hand
# the doors the same words, so the same digests.

class _decomp_csr_stand_in:
    """`with _decomp_csr_stand_in() as csr:` gives `csr(A)`, the CSR form of the dense float32 block A (row order,
    zeros dropped): SciPy's `csr_matrix` when SciPy is loaded, else the storage stand-in described above."""

    def __enter__(self):
        import sys
        import types
        self._added = []
        real = sys.modules.get("scipy.sparse")
        if real is not None and hasattr(real, "csr_matrix"):
            self._cls = None
            self._real = real
            return self._make
        parent = types.ModuleType("scipy.sparse")
        child = types.ModuleType("scipy.sparse._csr")
        cls = type("csr_matrix", (), {"__module__": "scipy.sparse._csr"})
        child.csr_matrix = cls
        for name, module in (("scipy.sparse", parent), ("scipy.sparse._csr", child)):  # glue: two module names
            if name not in sys.modules:
                sys.modules[name] = module
                self._added.append(name)
        self._cls = cls
        self._real = None
        return self._make

    def _make(self, A, index_dtype=np.int32):
        A = np.ascontiguousarray(A, dtype=np.float32)
        nz = A != 0
        indptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(index_dtype)
        indices = np.nonzero(nz)[1].astype(index_dtype)
        data = A[nz].astype(np.float32)
        if self._real is not None:
            return self._real.csr_matrix((data, indices, indptr), shape=A.shape)
        m = object.__new__(self._cls)
        m._shape = (int(A.shape[0]), int(A.shape[1]))
        m.data, m.indices, m.indptr = data, indices, indptr
        return m

    def __exit__(self, *exc):
        import sys
        for name in self._added:  # glue: the names this lane added
            sys.modules.pop(name, None)
        return False


@lane("x-decomp-pca-csr")
def _(ml, X, yc, yr, Xh=None):
    """PCA and TruncatedSVD on a CSR X without densifying: the exact covariance solver ('auto' and
    'covariance_eigh'), the randomized solver (tall, wide: the sketch on X^T), TruncatedSVD's randomized solver,
    fit_transform and the sparse transform, and int64 index buffers (narrowed: the same words). 3000 rows of
    the fixture with the entries |x| <= 0.8 dropped (about 42% stored)."""
    A = np.where(np.abs(X[:3000]) > np.float32(0.8), X[:3000], np.float32(0)).astype(np.float32)
    Q = np.where(np.abs(X[3000:3256]) > np.float32(0.8), X[3000:3256], np.float32(0)).astype(np.float32)
    with _decomp_csr_stand_in() as csr:
        S, T = csr(A), csr(Q)
        c = ml.PCA(n_components=5).fit(S)
        parts = dict(cc=_h(c.components_, c.explained_variance_, c.explained_variance_ratio_, c.singular_values_,
                           c.mean_), cnv=_h(np.float64(c.noise_variance_)), cT=_h(c.transform(T)))
        e = ml.PCA(n_components=4, svd_solver="covariance_eigh")
        parts.update(eF=_h(e.fit_transform(S)), ec=_h(e.components_, e.explained_variance_))
        r = ml.PCA(n_components=4, svd_solver="randomized", random_state=3).fit(S)
        parts.update(rc=_h(r.components_, r.explained_variance_, r.explained_variance_ratio_, r.singular_values_,
                           r.mean_), rnv=_h(np.float64(r.noise_variance_)), rT=_h(r.transform(T)))
        w = ml.PCA(n_components=3, svd_solver="randomized", iterated_power=2, random_state=1).fit(csr(A[:10]))
        parts["wc"] = _h(w.components_, w.singular_values_)
        t = ml.TruncatedSVD(n_components=5, algorithm="randomized", random_state=1)
        parts.update(tF=_h(t.fit_transform(S)), tc=_h(t.components_, t.singular_values_, t.explained_variance_,
                                                       t.explained_variance_ratio_), tT=_h(t.transform(T)))
        i64 = ml.PCA(n_components=5).fit(csr(A, np.int64))
        parts["i64"] = _h(i64.components_)
    return _fit(parts, c, lambda m: (m.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-decomp-pca-csr")


@lane("x-decomp-umap-options")
def _(ml, X, yc, yr, Xh=None):
    """UMAP option parity (lane/algos-decomp, 2026-09-27): init 'random',
    'pca' and an array; the kNN metrics (manhattan, cosine, minkowski p);
    local_connectivity != 1 (DEVIATION 5323); n_components 1 and 5 (the
    run-time-dimension optimizer, DEVIATION 5322); a and b given; supervised
    categorical and continuous targets (DEVIATION 5324). 192 rows of eight
    columns, four epochs. The spectral start on a disconnected neighbor graph
    (lane umap-optin-1, 2026-11-28): init 'multi_component' and the default,
    on 48 rows in three groups with no neighbor in common."""
    # 2026-11-05 lane/slow-verification-lanes: 192 rows (was 384) and 4 epochs
    # (was 8). Every option is a per-fit setting with no row threshold in
    # umap/: spectral init needs n >= 2 n_components + 4 = 14
    # (umap/spectral_init.mojo:206), the kNN needs n > n_neighbors = 8, and
    # 4 epochs still run each epoch's edge and negative-sample steps.
    Z = X[:192, :8]
    lab = (yc[:192] % 3).astype(np.int64)
    # lane verify-light-1, 2026-11-28 (`_spread`): the n_components 5 fit is the anchor on every cell (it answers the
    # infer and batch columns); the eleven other option fits are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1)
    # (30 s on the worst 0.9.0 Apple cell). Every option, size and epoch count is unchanged.
    # Lane umap-optin-1 appended two units (`mc`, `dsc`, option slots 11 and 12: `base`, and `denormal` / `denormal_ftz`).
    u = dict(n_neighbors=8, n_epochs=4, random_state=3)
    # The disconnected fixture (lane umap-optin-1): 48 rows in three groups of 16. The eight fixture columns are
    # kept word for word (so each fixture's own values, ties and denormals reach the neighbor search) and a ninth
    # column holds the group number times a gap sixteen times the largest magnitude of those rows (plus one), so no
    # row has a neighbor outside its group at n_neighbors 5: the neighbor graph has at least three connected
    # components on every fixture. 48 x 9 rows, 4 epochs, 2 dimensions: two fits of a fraction of the 192-row ones.
    D = np.zeros((48, 9), dtype=np.float32)
    D[:, :8] = Z[:48]
    D[:, 8] = np.repeat(np.arange(3, dtype=np.float32), 16) * np.float32(16.0 * (float(np.abs(D[:, :8]).max()) + 1.0))
    v = dict(n_neighbors=5, n_epochs=4, random_state=3)
    fits = dict(
        c5=lambda: ml.UMAP(n_components=5, **u).fit(Z),
        rnd=lambda: ml.UMAP(init="random", **u).fit(Z),
        pca=lambda: ml.UMAP(init="pca", **u).fit(Z),
        arr=lambda: ml.UMAP(init=np.asarray(ml.UMAP(n_neighbors=6, n_epochs=2, init="random", random_state=1)
                                            .fit(Z).embedding_), **u).fit(Z),
        man=lambda: ml.UMAP(metric="manhattan", **u).fit(Z),
        cos=lambda: ml.UMAP(metric="cosine", **u).fit(Z),
        mink=lambda: ml.UMAP(metric="minkowski", metric_kwds={"p": 3.0}, **u).fit(Z),
        lc=lambda: ml.UMAP(local_connectivity=1.5, **u).fit(Z),
        c1=lambda: ml.UMAP(n_components=1, **u).fit(Z),
        ab=lambda: ml.UMAP(a=1.2, b=0.9, **u).fit(Z),
        cat=lambda: ml.UMAP(**u).fit(Z, lab),
        cont=lambda: ml.UMAP(target_metric="l2", target_weight=0.3, **u).fit(Z, yr[:192].astype(np.float32)),
        # lane umap-optin-1, 2026-11-28: the spectral start on a DISCONNECTED neighbor graph, both forms, appended
        # so that every unit above keeps its dealt fixture. `mc`: init='multi_component' (the connected
        # components, then a layout per component). `dsc`: the default start on the same rows (the released
        # whole-graph solve of a graph that is not connected stays covered).
        mc=lambda: ml.UMAP(init="multi_component", **v).fit(D),
        dsc=lambda: ml.UMAP(**v).fit(D),
    )
    runs = {k: fits[k]() for k in _spread(list(fits))}
    parts = {k: _h(v.embedding_) for k, v in runs.items()}
    if "man" in runs:
        parts["t_man"] = _h(runs["man"].transform(X[192:256, :8]))
    parts["t_c5"] = _h(runs["c5"].transform(X[192:256, :8]))
    return _fit(parts, runs["c5"], lambda e: (e.transform(Xh[:64, :8]),))

_batch_decl(_batch_umap, "x-decomp-umap-options", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:transductive eigensystem (spectral embedding solves the full affinity matrix; "
            "subsetting rows changes the eigenproblem and no transform is exposed)", "x-decomp-spectral-rbf", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:matrix factorization (LU, triangular solves and eigendecompositions consume complete "
            "matrices; removing rows changes the operator rather than batching independent queries)", "x-decomp-lu", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:matrix factorization (least squares and randomized SVD depend on all matrix rows; "
            "this lane has no fitted out-of-sample estimator)", "x-decomp-lstsq-rsvd", revision="expansion-batch-2026-09-28-v1")

# NMF.transform solves W jointly with a global convergence criterion. CD
# sums row violations before stopping; MU also initializes from the input's
# global mean. Removing rows changes this finite iterative solve's contract.
# inverse_transform instead multiplies independent coefficient rows by the
# fitted components, so it has the row-batching property checked here.
def _decomp_batch_nmf(ml, e, Xh):
    R = np.ascontiguousarray(Xh[:128, :int(e.n_components_)])
    return [_BatchRows("inverse_transform", R, lambda rows: (e.inverse_transform(rows),))]


_batch_decl(_decomp_batch_nmf, "x-decomp-nmf", revision="nmf-inverse-batch-2026-09-28-v2")


def _decomp_batch_als(ml, e, Xh):
    # The API accepts one user/item at a time. Its genuine variable-length
    # inference axis is top-N: shorter results must be prefixes of the same rank.
    count = int(e.item_factors.shape[0])
    return [_BatchPrefix("similar_items top-N", count, lambda n: tuple(e.similar_items(2, N=n)), 0),
            _BatchPrefix("recommend unfiltered top-N", count,
                         lambda n: tuple(e.recommend(3, None, N=n, filter_already_liked_items=False)), 0)]


_batch_decl(_decomp_batch_als, "x-decomp-als", revision="expansion-batch-2026-09-28-v1")


# ---------------------------------------------------------------------------
# WIDE EIGH LANES (lane eigh-wide-fixtures, 2026-10-13).
#
# Since lane apple-neighbors-gpu-cpu (2026-10-13) every IDENTICAL eigh from
# n = TD_MIN_N takes the tridiagonal solve (x_decomp/eigh_tridiag_cells.mojo
# TD_MIN_N = 2 TD_NB = 64; DevExec._eigh_on, the resident Kit.eigh at
# x_decomp/kit_device.mojo `eigh`, and HostExec.eigh on the CPU column), the
# Jacobi below it or on a refusal. Every lane above decomposes a matrix at most
# the fixture's 16 (or `odd`'s 17) columns wide, so none of them reaches that
# route. These lanes do, through each public consumer of the kit's eigh, and
# leave every lane above (and its reference rows) untouched.
#
# THE WIDTHS come from the route's own boundary, not from any board shape:
#   72  just above TD_MIN_N: two full 32-wide panels and a partial third
#       (the trailing-panel arm of the blocked reduction);
#   128 comfortably above it: four full panels, no partial panel (the
#       exact-multiple arm), twice the minimum.
# Each matrix is built so its spectrum is separated where it can be (more
# rows than columns), so the solve is taken rather than refused; the
# `repeated` part of the linalg lane is the deliberate refusal arm at n >= 64.
# Sizes keep each cell to a few seconds on one device.
#
# THE INPUT: the fixture's own float32 values re-cut row-major to the needed
# (rows, width). A reshape of a contiguous array moves bytes and does no
# arithmetic, so every box hands the solver the same matrix.
_decomp_eigh_widths = (72, 128)

# THE LEAN WIDTHS (lane/slow-verification-lanes, 2026-11-05: "fixtures should
# be small"). Read against x_decomp/eigh_tridiag_host.mojo: the blocked
# reduction runs over nref = n - 1 columns in panels of TD_NB = 32
# (`cnt = min(TD_NB, nref - k)`), so 128 (nref 127 = 3 x 32 + 31) has a
# partial last panel exactly like 72 (nref 71 = 2 x 32 + 7); it is NOT the
# exact-multiple arm the note above claims. Every per-column kernel grid is
# ceil((n - j - 1) / TD_TPB = 256) = one block at both widths, the one-launch
# small Jacobi stops at IDN_EIGH_SMALL_N = 32 and the block Jacobi is opt-in
# (RB_MIN_N 512), so no default branch selects 128 over 72. 65 does select
# arms 72 lacks: nref 64 = 2 x 32 exactly (no partial panel), and an odd n
# pads the round-robin Jacobi (`m = n + (n % 2)`, x_decomp/device.mojo) on a
# refusal. Its eigh costs ~(65/128)^3 = 1/8 of 128's. The kpca lane (outside
# this change) keeps `_decomp_eigh_widths`.
_decomp_eigh_widths_lean = (72, 65)


def _decomp_eigh_wide(A, rows, width, start=0):
    """Test input only: A's values from flat offset `start`, re-cut to
    (rows, width) in row-major order (byte moves, no arithmetic)."""
    flat = np.ascontiguousarray(A, dtype=np.float32).reshape(-1)
    need = rows * width
    if start + need > flat.size:
        raise ValueError(f"wide eigh fixture: {rows}x{width} from offset {start} needs "
                         f"{start + need} values, the fixture has {flat.size}")
    return np.ascontiguousarray(flat[start:start + need].reshape(rows, width))


@lane("x-decomp-eigh-wide-linalg")
def _(ml, X, yc, yr, Xh=None):
    """`linalg.eigh` (x_decomp's kit eigh) at n = 72 and 65. Three parts a
    width: a Gram of 2n rows (full rank, separated spectrum: the
    tridiagonal solve), a non-symmetric square read through each triangle
    (L and U: the mirror before the solve), and a diagonal with a repeated
    eigenvalue block (the refusal, so the Jacobi fallback at n >= 64)."""
    out = {}
    for w in _decomp_eigh_widths_lean:
        gram = _fixture_gram(_decomp_eigh_wide(X, 2 * w, w))
        ns = _decomp_eigh_wide(X, w, w, start=2 * w * w)
        d = np.arange(1, w + 1, dtype=np.float32)
        d[:8] = np.float32(4.0)
        rep = np.ascontiguousarray(np.diag(d))
        for name, m, uplo in (("gram", gram, "L"), ("lower", ns, "L"), ("upper", ns, "U"), ("repeated", rep, "L")):
            ev, V = ml.linalg.eigh(m, UPLO=uplo)
            out[f"{name}{w}"] = _h(ev, V)
    return _fit(out)


@lane("x-decomp-eigh-wide-fastica")
def _(ml, X, yc, yr, Xh=None):
    """FastICA at d = 72 with n_components = d: the whitening eigh of
    the d x d Gram and, every iteration, the parallel decorrelation's eigh of
    W W^T (n_components x n_components), both from n = 64. 4d rows."""
    out, first = {}, None
    # lane verify-light-1, 2026-11-28: d = 72 only (was 72 and 65; 13 s on the worst 0.9.0 Apple cell): one wide
    # matrix reaches both eighs; 65's exact-panel and odd-pad arms are x-decomp-eigh-wide-linalg's
    for w in _decomp_eigh_widths_lean[:1]:
        S = _decomp_eigh_wide(X, 4 * w, w)
        # 4 iterations (was 8, 2026-11-05 lane/slow-verification-lanes): every
        # iteration takes the same decorrelation eigh, so 4 still repeats it
        m = ml.FastICA(n_components=w, random_state=2, max_iter=4)
        src = m.fit_transform(S)
        out[f"fit{w}"] = _h(src, m.components_, m.mixing_, m.whitening_, np.int32(m.n_iter_))
        out[f"inv{w}"] = _h(m.inverse_transform(src[:32]))
        first = m if first is None else first
    return _fit(out, first, lambda e: (e.transform(_decomp_eigh_wide(Xh, 256, 72)),))


#: x-decomp-eigh-wide-rotation's width: the smallest n_components whose rotation eigh (n_components square)
#: takes the tridiagonal solve, TD_MIN_N = 2 TD_NB = 64 (x_decomp/eigh_tridiag_cells.mojo).
_decomp_rotation_nc = 64


def _decomp_rotation_coupled(A, rows, d):
    """Test input only (lane verify-strength-1, 2026-11-28): `_decomp_rotation_simple` with every column also
    carried, times 1/256, into the next column (cyclically): S + S P / 256, P the cyclic column shift. Each row
    then holds two values, x in its own column and x / 256 (a power-of-two scale, exact) in the next, so the
    sample covariance is no longer diagonal: it is the cyclic tridiagonal B^T N B with B = I + P / 256 and N the
    diagonal of the simple input (entries n_k on the diagonal, n_k / 256 beside it). Its principal axes, so the
    unrotated FactorAnalysis loadings, are those of a chain whose neighbouring levels sit about 2 / (64 + k) apart
    (the 1 + k / 64 ladder squared) against a coupling of 1 / 256: each axis mixes its neighbours by about an eighth to a
    quarter of its own weight (the mix is largest where the fixture kind leaves the ladder alone, `ties`), not at
    rounding level. The loadings B^T N^(1/2) the data was built from are still near simple structure (one large
    and one 1 / 256 entry a row), so the rotation has a real, dense, non-identity rotation to find and a clean
    optimum to stop at: with R = Q^T (I + W) near the optimum, one step maps W to about W / (n_components - 1)
    (the first-order map of rotation_dev.mojo's polar step on a simple-structure target), so the stopping test
    (the singular-value sum grows by less than a relative 1e-6) is expected to end it after about three to six
    steps, not two and not _ROT_MAX_ITER = 100. The step count is from that reasoning, not from a run: the
    record's seconds for this lane say whether it holds (RUN OWED, lane verify-strength-1). Every value is one
    IEEE float32 operation on the simple input's values, so every box builds the same bytes."""
    S = _decomp_rotation_simple(A, rows, d)
    # column k of S lands in column k + 1 (cyclic); each sum is a value plus an exact zero
    C = S + np.roll(S, 1, axis=1) * np.float32(1.0 / 256.0)
    return np.ascontiguousarray(C.astype(np.float32))


def _decomp_rotation_simple(A, rows, d):
    """Test input only (lane verify-light-1, 2026-11-28): a (rows, d) matrix whose columns have DISJOINT row
    supports and come in exact +x / -x row pairs, so every sample covariance off the diagonal is a sum of exact
    zeros minus a column-mean product that the pairs hold at rounding level. The principal axes, so the
    unrotated FactorAnalysis loadings, are then the coordinate axes (simple structure), varimax's optimum is the
    start, and the rotation's stopping test (x_decomp/rotation_dev.mojo: the singular-value sum stops growing by
    a relative 1e-6) ends it after its second step instead of running toward _ROT_MAX_ITER = 100
    (x_decomp/fa_owner.mojo:36). Row r holds column (r // 2) % d; its magnitude is 16 (1 + j / 64)(1 + fmod(|v|,
    1)) for the fixture's own value v at flat offset r // 2, so each fixture kind hands different bytes, the
    column variances are distinct (the 1 + j / 64 ladder: no exactly repeated eigenvalue even on `ties`, whose
    fmod is 0) and above the unit noise start, and the spread of A^T A stays well inside float32 (column scales
    within 4.4x, so its eigenvalues within about 1.4e5). Every step is one IEEE float32 operation (fmod and the power-of-two and j / 64 factors are exact), so
    every box builds the same bytes."""
    flat = np.ascontiguousarray(A, dtype=np.float32).reshape(-1)
    pairs = (rows + 1) // 2
    if pairs > flat.size:
        raise ValueError(f"rotation fixture: {rows} rows need {pairs} values, the fixture has {flat.size}")
    v = flat[:pairs]
    mag = (np.float32(1.0) + np.fmod(np.abs(v), np.float32(1.0))).astype(np.float32)
    col = np.arange(pairs) % d
    ladder = (np.float32(1.0) + col.astype(np.float32) / np.float32(64.0)).astype(np.float32)
    x = (mag * ladder * np.float32(16.0)).astype(np.float32)
    S = np.zeros((rows, d), dtype=np.float32)
    r = np.arange(rows)
    S[r, col[r // 2]] = np.where(r % 2 == 0, x[r // 2], -x[r // 2]).astype(np.float32)
    return np.ascontiguousarray(S)


@lane("x-decomp-eigh-wide-rotation")
def _(ml, X, yc, yr, Xh=None):
    """FactorAnalysis rotations at n_components = 64, varimax and quartimax: `_polar`'s eigh of A^T A is
    n_components x n_components, every rotation step, the smallest width that takes the wide (tridiagonal)
    solve. d = n_components + 8 (spare features), 16d rows (the n >= d EM branch), a short EM, on a
    non-diagonal input whose loadings are a real rotation away from near-simple structure
    (`_decomp_rotation_coupled`), so the rotation takes several steps on dense matrices and then stops on its
    own test."""
    # lane verify-light-1, 2026-11-28 (AGENTS.md "Verification has light fixtures"): 2,553 s, 21% of the 0.9.0
    # Apple record (283.7 s a cell: two fits x up to 100 rotation steps x one ~0.7 s Metal eigh on a general
    # matrix, varimax 72 and quartimax 65); it cut the lane to ONE varimax at 64 on `_decomp_rotation_simple`.
    # lane verify-strength-1, 2026-11-28: on that input the unrotated loadings are already the axes, so the
    # rotation was the identity up to rounding, its two eighs factored a diagonal matrix, and no lane reached
    # quartimax at a wide width (x-decomp-factor-analysis rotates 3 components). Now the coupled input: the
    # rotation is dense and real (rotation_dev.mojo: polar input, scale, eigh, R, the two words home, the
    # stopping test with a nonzero previous sum taken more than once). Varimax is the anchor on every cell;
    # quartimax (the same loop with the cube target alone) is dealt (`_Dealer`: `base` and one other fixture).
    # Expected rotation steps a fit: about three to six (the helper's docstring; from reasoning, RUN OWED).
    # 65's exact-panel arm stays x-decomp-eigh-wide-linalg's. EM 2, sizes and width as verify-light-1 left them.
    nc = _decomp_rotation_nc
    d = nc + 8
    S = _decomp_rotation_coupled(X, 16 * d, d)
    deal = _Dealer()
    out, m = {}, None
    for method in deal.units(["varimax", "quartimax"]):  # driver-loop: over this cell's dealt rotation methods
        fa = ml.FactorAnalysis(n_components=nc, rotation=method, max_iter=2).fit(S)
        out[f"{method}{nc}"] = _h(fa.components_, fa.noise_variance_, fa.transform(S[:64]))
        m = fa if m is None else m
    return _fit(out, m, lambda e: (e.transform(_decomp_rotation_coupled(Xh, 256, d)),))


@lane("x-decomp-eigh-wide-factor-analysis")
def _(ml, X, yc, yr, Xh=None):
    """FactorAnalysis with fewer rows than features (the n < d EM branch,
    every iteration an eigh of the d x d scaled Gram) at d = 72.
    n = d - 1: one null direction, a single isolated zero eigenvalue rather
    than a cluster, so the tridiagonal solve is taken."""
    out, first = {}, None
    # lane verify-light-1, 2026-11-28: d = 72 only (was 72 and 65; 31 s on the worst 0.9.0 Apple cell): one wide
    # matrix reaches the n < d EM eigh; 65's exact-panel and odd-pad arms are x-decomp-eigh-wide-linalg's
    for w in _decomp_eigh_widths_lean[:1]:
        S = _decomp_eigh_wide(X, w - 1, w)
        # 2 EM steps (was 10, then 4 from 2026-11-05 lane/slow-verification-lanes; 2 from 2026-11-28
        # lane/verify-speed-2: 19.9 s a cell on the 0.9.0 Apple record, each step one d x d eigh at about
        # 0.7 s on Metal): each step takes the same d x d eigh, so 2 still repeats it and the second
        # step still reads the first one's tolerance test
        m = ml.FactorAnalysis(n_components=4, max_iter=2).fit(S)
        out[f"fit{w}"] = _h(m.components_, m.noise_variance_, np.asarray(m.loglike_, dtype=np.float64), np.int32(m.n_iter_))
        out[f"T{w}"] = _h(m.transform(S[:32]), m.score_samples(S[:32]))
        out[f"cov{w}"] = _h(m.get_covariance(), m.get_precision())
        first = m if first is None else first
    return _fit(out, first, lambda e: (e.transform(_decomp_eigh_wide(Xh, 256, 72)),
                                       e.score_samples(_decomp_eigh_wide(Xh, 256, 72))))


@lane("x-decomp-eigh-wide-mincovdet")
def _(ml, X, yc, yr, Xh=None):
    """MinCovDet at d = 64: precision_ is the pseudo-inverse of the
    reweighted d x d covariance through eigh, and so is every C-step
    candidate's precision (DKit.pinvh, x_decomp/kit_device.mojo). Two fits.
    The singular one (3d rows, on every cell): the last column repeats the
    first byte for byte (`_decomp_mcd_singular`), so every covariance carries
    one exact null direction: the pseudo-inverse's cut is live, and each
    candidate's log determinant is -inf, so no candidate runs a C-step
    iteration. The breaker one (6d rows, dealt): one row breaks the repeat
    (`_decomp_mcd_breaker`), so the ten kept candidates start singular and
    each takes a wide NON-singular C-step, with a finite log determinant
    that orders them."""
    # lane verify-light-1, 2026-11-28 (AGENTS.md "Verification has light fixtures"): 267.5 s a cell on the 0.9.0
    # Apple record: two fits (72, 65) x the 30-trial and 10-candidate search, every C-step a ~0.7 s Metal wide
    # eigh. Now ONE fit at 64 (the smallest width TD_MIN_N = 2 TD_NB takes; 65's exact-panel arm is
    # x-decomp-eigh-wide-linalg's) on input whose -inf log determinants stop each candidate before its loop,
    # so the wide pinvh runs about a dozen times (the 10 initial precisions, the kept candidate, the
    # reweighting and precision_) instead of a hundred or more.
    w = 64
    S = _decomp_mcd_singular(X, 3 * w, w)
    m = ml.MinCovDet(random_state=0).fit(S)
    out = {f"fit{w}": _h(m.location_, m.covariance_, m.precision_, np.asarray(m.support_, dtype=np.int8),
                         m.dist_, m.raw_location_, m.raw_covariance_),
           f"maha{w}": _h(m.mahalanobis(S[:64]))}
    # lane verify-strength-1, 2026-11-28: THE WIDE NON-SINGULAR C-STEP. On the singular input above no candidate
    # ever runs the C-step loop (x_decomp/mcd.mojo `c_step`: `while det < prev_det and iters > 0 and det != -inf`),
    # and x-decomp-robust-cov runs it at d = 6 only, so at a wide width nothing reached: the pseudo-inverse of a
    # full-rank candidate covariance (the tridiagonal solve, not refused), the distances and the reselection it
    # feeds, a finite log determinant from the wide LU, the loop's stopping test on two finite values, and the
    # final order of the kept candidates by a finite determinant. The old lane reached them on a general 3d x d
    # input at 133 s a fit on the Apple record (every one of 30 trials and 10 candidates a full-rank search).
    # `_decomp_mcd_breaker` reaches them with the fewest solves the product's fixed plan (30 trials, 10 kept, the
    # n <= 500 route) allows: a random subset without the breaker row is exactly singular (-inf, no solve); each
    # of the ten kept candidates then takes the singular first solve, reselects (the breaker row is the nearest
    # row to any subset, so it enters), and runs ONE full-rank C-step whose reselection is its own subset again
    # (h = 72 rows in 64 columns: a subset's own rows are far nearer under its own covariance than any other
    # row), so the determinant repeats and the loop stops. About 27 wide solves (20 for the ten candidates, about
    # 6 for the trials that drew the breaker, the reweighted precision) against the singular fit's 12. The solve
    # count is from reading mcd.mojo, not from a run (RUN OWED, lane verify-strength-1): at the ~0.7 s Metal wide
    # eigh this unit is about 20 to 40 s on the Apple column, above the 10 s cell budget, which is why it is
    # dealt (`base` and one other fixture) and not on every cell; the product fixes the 30 trials and 10 kept.
    # The (not hashed) check below makes the unit fail loudly if the search ever keeps a singular candidate.
    if _Dealer(anchor=0).take():
        rows, h = 6 * w, 72
        B = _decomp_mcd_breaker(X, rows, w)
        b = ml.MinCovDet(random_state=0, support_fraction=h / rows).fit(B)
        if not bool(np.asarray(b.raw_support_).reshape(-1)[0]):
            raise RuntimeError("x-decomp-eigh-wide-mincovdet: the breaker row is not in the raw support, so the "
                               "search kept a singular candidate and no wide non-singular C-step was kept; "
                               "rebuild `_decomp_mcd_breaker`")
        out[f"breaker{w}"] = _h(b.location_, b.covariance_, b.precision_, np.asarray(b.support_, dtype=np.int8),
                                np.asarray(b.raw_support_, dtype=np.int8), b.dist_, b.raw_location_,
                                b.raw_covariance_)
    return _fit(out, m, lambda e: (e.mahalanobis(_decomp_mcd_singular(Xh, 256, 64)),))


def _decomp_mcd_breaker(A, rows, width):
    """Test input only (lane verify-strength-1, 2026-11-28). A (rows, width) matrix: hashed uniform values on
    [-1, 1) (`_hw`, the same on every box and fixture kind) plus fmod(|v|, 1) / 16 for the fixture's own value v
    at the same flat offset (so each fixture kind hands different bytes, and a pathological kind cannot change
    the shape of the data: the search's cost is the same on every kind); the last column a byte copy of the
    first (`_decomp_mcd_singular`'s exact null direction); and row 0, the BREAKER: zero everywhere except 0.5
    in the last column. A subset of rows without row 0 has two identical covariance rows, so its LU meets an
    exactly zero pivot (log determinant -inf); a subset with row 0 has full rank, the direction (e_0 - e_last)
    carrying 0.125 / h of variance against a largest eigenvalue near 1.3, four orders above the pseudo-inverse's
    cut (max |w| * 64 * float32 eps), so it is kept. Row 0 sits at the centre of the box, so under any subset's
    (pseudo-)inverse covariance it is the nearest row and every reselection takes it. Every step is one IEEE
    float32 operation (fmod and the divide by 16 are exact, the sum rounds once), so every box builds the same
    bytes."""
    flat = np.ascontiguousarray(A, dtype=np.float32).reshape(-1)
    need = rows * width
    if need > flat.size:
        raise ValueError(f"breaker fixture: {rows}x{width} needs {need} values, the fixture has {flat.size}")
    v = flat[:need].reshape(rows, width)
    S = _hw((rows, width), "x-decomp-eigh-wide-mincovdet:breaker", -1.0, 1.0)
    S = (S + np.fmod(np.abs(v), np.float32(1.0)) / np.float32(16.0)).astype(np.float32)
    S[:, width - 1] = S[:, 0]
    S[0, :] = np.float32(0.0)
    S[0, width - 1] = np.float32(0.5)
    return np.ascontiguousarray(S)


def _decomp_mcd_singular(A, rows, width):
    """Test input only (lane verify-light-1, 2026-11-28): `_decomp_eigh_wide`'s re-cut with the last column a
    byte copy of the first. Two identical rows and columns stay identical under every elimination step (the
    same operations on the same operands), so the LU meets an exactly zero pivot and the log determinant is
    -inf on every box; the eigh sees one isolated null direction, (e_0 - e_last) / sqrt(2), not a cluster, so
    the tridiagonal solve is taken (as x-decomp-eigh-wide-factor-analysis's n = d - 1)."""
    S = _decomp_eigh_wide(A, rows, width).copy()
    S[:, width - 1] = S[:, 0]
    return np.ascontiguousarray(S)


def _decomp_mcd_core(A, rows, width, core):
    """Test input only (lane fixtures-light-2, 2026-11-29): a (rows, width) matrix on which every MinCovDet C-step
    search stops at once. Hashed uniform values on [-1, 1) (`_hw`) plus fmod(|v|, 1) / 16 for the fixture's own
    value v at the same flat offset (as `_decomp_mcd_breaker`: each fixture kind hands different bytes, none can
    change the shape of the data, so the search's cost is the same on every kind); rows `core` onward are pushed
    out by 16 along the sign of each coordinate. With `core` equal to the support size h, the first C-step from
    any random h-subset selects exactly the core rows (an outlier's distance under any subset's covariance is
    orders above a core row's), so each of the 30 trials takes its two steps and each of the 10 kept candidates
    stops after ONE step (an equal, finite log determinant: the loop's stopping test on two finite values) where
    general rows take several (x_decomp/mcd.mojo `c_step`). Every step is one IEEE float32 operation, so every
    box builds the same bytes."""
    flat = np.ascontiguousarray(A, dtype=np.float32).reshape(-1)
    need = rows * width
    if need > flat.size:
        raise ValueError(f"core fixture: {rows}x{width} needs {need} values, the fixture has {flat.size}")
    v = flat[:need].reshape(rows, width)
    S = _hw((rows, width), "x-decomp-robust-cov:core", -1.0, 1.0)
    S = (S + np.fmod(np.abs(v), np.float32(1.0)) / np.float32(16.0)).astype(np.float32)
    S[core:] = (S[core:] + np.where(S[core:] < 0, np.float32(-16.0), np.float32(16.0))).astype(np.float32)
    return np.ascontiguousarray(S)


@lane("x-decomp-eigh-wide-kpca")
def _(ml, X, yc, yr, Xh=None):
    """KernelPCA's dense eigensolve (x_decomp's eigh of the centered n x n
    kernel matrix) at n = 72 and 128 samples of the fixture's own columns:
    rbf (full rank, separated spectrum: the tridiagonal solve) and cosine
    (rank at most the fixture's width, a cluster of zero eigenvalues: the
    refusal and the Jacobi fallback at n >= 64)."""
    out, first = {}, None
    for w in _decomp_eigh_widths:
        for kern in ("rbf", "cosine"):
            m = ml.KernelPCA(n_components=4, kernel=kern, eigen_solver="dense")
            Z = m.fit_transform(X[:w])
            out[f"{kern}{w}"] = _h(Z, m.eigenvalues_, m.eigenvectors_)
            first = m if first is None else first
    return _fit(out, first, lambda e: (e.transform(Xh[:128]),))


_batch_decl("n/a:matrix factorization (each eigh consumes a complete square matrix; there is no row "
            "axis whose elements are independent queries)", "x-decomp-eigh-wide-linalg")
_batch_decl(_rows_calls("transform", prep=lambda Xh: _decomp_eigh_wide(Xh, 256, 72)), "x-decomp-eigh-wide-fastica")
_batch_decl(_rows_calls("transform", prep=lambda Xh: _decomp_rotation_coupled(Xh, 256, _decomp_rotation_nc + 8)),
            "x-decomp-eigh-wide-rotation")
_batch_decl(_rows_calls("transform", "score_samples", prep=lambda Xh: _decomp_eigh_wide(Xh, 256, 72)),
            "x-decomp-eigh-wide-factor-analysis")
_batch_decl(_rows_calls("mahalanobis", prep=lambda Xh: _decomp_mcd_singular(Xh, 256, 64)), "x-decomp-eigh-wide-mincovdet")
_batch_decl(_rows_calls("transform", sl=slice(0, 128)), "x-decomp-eigh-wide-kpca")
