# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SEQUENTIAL-MODELS FAMILY'S LANES (release family `seqmc`; lane nf-particle-hmm, 2026-12-01; RECORD OWED).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in id order),
# so the `_functions_*` helpers defined there exist. Every lane here loads the family's bindings
# (`_mojolearn_x_seqmc_host`, and `_mojolearn_x_seqmc` on a GPU) and nothing of another family, so a seqmc change
# re-records only these lanes (bindings/lane_tests/seqmc.json declares them).
# Every operation has both columns (the same bodies on the host cores and on the device): every lane records both
# sides, and the GPU column must equal the CPU column word for word. Fixtures are light: seeded hashed-stream inputs,
# a few hundred observations, five Baum-Welch iterations, a few hundred particles over a few dozen steps.


def _seqmc_symbols(n, m, tag):
    """n symbols in [0, m) from the hashed stream (float32 words, floored: IEEE on every box)."""
    u = _hw((n,), tag, 0.0, float(m))
    return np.minimum(np.floor(u).astype(np.int64), m - 1).reshape(n, 1)


def _seqmc_regimes(n, d, tag):
    """n float32 rows of d features in two regimes (rows of blocks of 15 alternate between means 0 and 3), plus
    hashed-stream noise: elementwise IEEE operations only."""
    noise = _hw((n, d), tag, -1.0, 1.0)
    level = ((np.arange(n) // 15) % 2).astype(np.float32) * np.float32(3.0)
    return np.ascontiguousarray(noise + level[:, None])


def _seqmc_digest_words(m, before):
    """`m.digest_` as uint8 words (lane cov-nf-a, 2026-12-01): read once before a part's answer calls (`before`) and
    again after them. The answer calls are read-only, so a digest that moved between the two reads fails the cell; the
    words join the part, so both sides' digests of the same fitted model must agree."""
    after = m.digest_
    if after != before:
        raise RuntimeError(f"{type(m).__name__}.digest_ moved across read-only calls: {before} -> {after}")
    return np.frombuffer(after.encode("ascii"), dtype=np.uint8)


@lane("fn-seqmc-hmm-categorical")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.CategoricalHMM (lane nf-particle-hmm, 2026-12-01; RECORD OWED): 100 symbols of 4 in three sequences
    (40, 25, 35); a 3-state Baum-Welch fit of five iterations from the counter-based random emission start (seed 7),
    a fit with priors and a partial `params`, then score, score_samples, Viterbi and MAP decoding; and a model whose
    every transition and emission is uniform, so every Viterbi and MAP choice is a tie (the pinned rule: the lowest
    state index) on both sides."""
    sym = _seqmc_symbols(100, 4, "fn-seqmc-hmm-categorical:x")
    lengths = np.array([40, 25, 35])

    def parts(m):
        before = m.digest_  # lane cov-nf-a: the digest of the fitted model, read again after the answer calls
        lp, post = m.score_samples(sym, lengths)
        vit = m.decode(sym, lengths, algorithm="viterbi")
        mp = m.decode(sym, lengths, algorithm="map")
        return _functions_d(m.startprob_, m.transmat_, m.emissionprob_, m.monitor_.history, int(m.monitor_.iter),
                            bool(m.monitor_.converged), float(m.score(sym, lengths)), float(lp), post,
                            float(vit[0]), vit[1], float(mp[0]), mp[1], m.predict(sym, lengths),
                            m.predict_proba(sym, lengths), _seqmc_digest_words(m, before))

    def ties():
        m = ml.CategoricalHMM(n_components=3)
        m.startprob_ = np.full(3, 1.0 / 3.0)
        m.transmat_ = np.full((3, 3), 1.0 / 3.0)
        m.emissionprob_ = np.full((3, 4), 0.25)
        m.n_features = 4
        vit = m.decode(sym, lengths, algorithm="viterbi")
        mp = m.decode(sym, lengths, algorithm="map")
        return _functions_d(float(vit[0]), vit[1], float(mp[0]), mp[1], float(m.score(sym, lengths)))

    return _functions_resident(ml, "CategoricalHMM", lambda p: dict(
        # nf-integrate-1 (2026-12-01): the fit part's model is built through set_params(**get_params()) of the same
        # constructor (every public method reached; the parameters, so the part, are those of the constructor)
        fit=parts(ml.CategoricalHMM().set_params(**ml.CategoricalHMM(n_components=3, n_iter=5, tol=0.0,
                                                                     random_state=7).get_params()).fit(sym, lengths)),
        priors=parts(ml.CategoricalHMM(n_components=3, startprob_prior=2.0, transmat_prior=1.5,
                                       emissionprob_prior=1.2, n_iter=5, tol=0.0, params="te",
                                       random_state=11).fit(sym, lengths)),
        ties=ties()), form="scalar")


@lane("fn-seqmc-hmm-gaussian")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.GaussianHMM (lane nf-particle-hmm, 2026-12-01; RECORD OWED): 100 float32 rows of 2 features in two
    regimes, two sequences (60, 40); the diagonal fit, the spherical fit and a fit with means and covariance priors
    (five iterations each), then score, score_samples, Viterbi and MAP decoding."""
    x = _seqmc_regimes(100, 2, "fn-seqmc-hmm-gaussian:x")
    lengths = np.array([60, 40])

    def parts(m):
        before = m.digest_  # lane cov-nf-a: the digest of the fitted model, read again after the answer calls
        lp, post = m.score_samples(x, lengths)
        vit = m.decode(x, lengths, algorithm="viterbi")
        mp = m.decode(x, lengths, algorithm="map")
        return _functions_d(m.startprob_, m.transmat_, m.means_, m.covars_, m.monitor_.history,
                            int(m.monitor_.iter), bool(m.monitor_.converged), float(lp), post, float(vit[0]),
                            vit[1], float(mp[0]), mp[1],
                            # nf-integrate-1 (2026-12-01): score, predict and predict_proba too
                            float(m.score(x, lengths)), m.predict(x, lengths), m.predict_proba(x, lengths),
                            _seqmc_digest_words(m, before))

    return _functions_resident(ml, "GaussianHMM", lambda p: dict(
        diag=parts(ml.GaussianHMM().set_params(**ml.GaussianHMM(n_components=2, n_iter=5,
                                                               tol=0.0).get_params()).fit(x, lengths)),
        spherical=parts(ml.GaussianHMM(n_components=2, covariance_type="spherical", n_iter=5,
                                       tol=0.0).fit(x, lengths)),
        priors=parts(ml.GaussianHMM(n_components=3, means_prior=0.5, means_weight=1.0, covars_prior=0.1,
                                    covars_weight=2.0, n_iter=5, tol=0.0).fit(x, lengths))), form="scalar")


def _seqmc_pf_parts(pf):
    """Every result of a filtering run, in a fixed order."""
    # lane cov-nf-a (2026-12-01): and the filter's digest_ (its results, hashed natively), read twice
    return _functions_d(pf.logLt_, pf.logLts_, pf.ESSs_, pf.rs_flags_, pf.means_, pf.vars_, pf.X_, pf.lw_,
                        _seqmc_digest_words(pf, pf.digest_))


def _seqmc_mv(ml):
    """A 2-state, 1-observation linear Gaussian model (correlated state noise)."""
    return ml.MVLinearGauss(F=np.array([[0.9, 0.1], [0.0, 0.8]]), G=np.array([[1.0, 0.5]]),
                                  covX=np.array([[0.2, 0.05], [0.05, 0.1]]), covY=np.array([[0.3]]))


@lane("fn-seqmc-pf-bootstrap")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.seqmc.ParticleFilter, bootstrap (lane nf-particle-hmm, 2026-12-01; RECORD OWED): LinearGauss over 30
    steps with 256 particles, systematic at ESSrmin 0.5 and stratified at every step; MVLinearGauss (2 states, 1
    observation) over 20 steps; StochVol over 30 steps with 300 particles (the blocked scan's second chunk); a
    bearings track over 20 steps whose bearings straddle +-pi (the wrap's both branches); three LinearGauss
    filters at once. Each part digests the log-likelihood path, the ESS and resampling flags, the filtering moments
    and the final particles and log-weights."""
    y30 = _hw((30,), "fn-seqmc-pf-bootstrap:y", -2.0, 2.0)
    yv = _hw((30,), "fn-seqmc-pf-bootstrap:v", -1.0, 1.0)
    ym = _hw((20, 1), "fn-seqmc-pf-bootstrap:m", -1.5, 1.5)
    yb = np.ascontiguousarray(np.where(np.arange(20) % 2 == 0, np.float32(3.1), np.float32(-3.1))
                              + _hw((20,), "fn-seqmc-pf-bootstrap:b", -0.03, 0.03))
    batch = _hw((3, 15, 1), "fn-seqmc-pf-bootstrap:batch", -2.0, 2.0)
    pf = ml.ParticleFilter
    track = ml.BearingsOnly().set_params(**ml.BearingsOnly(sigmaX=0.01, sigmaY=0.02, x0=(-1.0, 0.0, 0.01, 0.0),
                                                           sigma0=0.05).get_params())
    return _functions_resident(ml, "ParticleFilter", lambda p: dict(
        # nf-integrate-1 (2026-12-01): the models and the filter of lg_sys, sv, bearings and mv pass through
        # set_params(**get_params()) (every public method reached; the parameters are unchanged)
        lg_sys=_seqmc_pf_parts(pf(ml.LinearGauss().set_params(**ml.LinearGauss().get_params()), N=64)
                               .set_params(**pf(ml.LinearGauss(), N=256, random_state=3).get_params()).filter(y30)),
        lg_strat=_seqmc_pf_parts(pf(ml.LinearGauss(sigmaY=0.5), N=256, resampling="stratified", ESSrmin=1.0,
                                    random_state=4).filter(y30)),
        mv=_seqmc_pf_parts(pf(_seqmc_mv(ml).set_params(**_seqmc_mv(ml).get_params()), N=256,
                              random_state=5).filter(ym)),
        sv=_seqmc_pf_parts(pf(ml.StochVol().set_params(**ml.StochVol().get_params()), N=300, ESSrmin=0.9,
                              random_state=6).filter(yv)),
        bearings=_seqmc_pf_parts(pf(track, N=256, random_state=7).filter(yb)),
        batch=_seqmc_pf_parts(pf(ml.LinearGauss(), N=128, random_state=8).filter(batch))), form="scalar")


@lane("fn-seqmc-pf-auxiliary")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.seqmc.ParticleFilter, auxiliary (lane nf-particle-hmm, 2026-12-01; RECORD OWED): StochVol over 25
    steps with 300 particles (systematic) and MVLinearGauss over 20 steps with 256 particles (stratified, at every
    step): the look-ahead weights, the first-stage resampling and the second-stage correction."""
    yv = _hw((25,), "fn-seqmc-pf-auxiliary:v", -1.0, 1.0)
    ym = _hw((20, 1), "fn-seqmc-pf-auxiliary:m", -1.5, 1.5)
    pf = ml.ParticleFilter
    return _functions_resident(ml, "ParticleFilter", lambda p: dict(
        sv=_seqmc_pf_parts(pf(ml.StochVol(), N=300, ESSrmin=0.9, auxiliary=True, random_state=9).filter(yv)),
        mv=_seqmc_pf_parts(pf(_seqmc_mv(ml), N=256, resampling="stratified", ESSrmin=1.0, auxiliary=True,
                              random_state=10).filter(ym))), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-seqmc-hmm-categorical", "fn-seqmc-hmm-gaussian", "fn-seqmc-pf-bootstrap",
            "fn-seqmc-pf-auxiliary")
