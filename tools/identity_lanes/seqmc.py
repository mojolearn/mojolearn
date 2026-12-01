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
        lp, post = m.score_samples(sym, lengths)
        vit = m.decode(sym, lengths, algorithm="viterbi")
        mp = m.decode(sym, lengths, algorithm="map")
        return _functions_d(m.startprob_, m.transmat_, m.emissionprob_, m.monitor_.history, int(m.monitor_.iter),
                            bool(m.monitor_.converged), float(m.score(sym, lengths)), float(lp), post,
                            float(vit[0]), vit[1], float(mp[0]), mp[1], m.predict(sym, lengths),
                            m.predict_proba(sym, lengths))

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
        fit=parts(ml.CategoricalHMM(n_components=3, n_iter=5, tol=0.0, random_state=7).fit(sym, lengths)),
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
        lp, post = m.score_samples(x, lengths)
        vit = m.decode(x, lengths, algorithm="viterbi")
        mp = m.decode(x, lengths, algorithm="map")
        return _functions_d(m.startprob_, m.transmat_, m.means_, m.covars_, m.monitor_.history,
                            int(m.monitor_.iter), bool(m.monitor_.converged), float(lp), post, float(vit[0]),
                            vit[1], float(mp[0]), mp[1])

    return _functions_resident(ml, "GaussianHMM", lambda p: dict(
        diag=parts(ml.GaussianHMM(n_components=2, n_iter=5, tol=0.0).fit(x, lengths)),
        spherical=parts(ml.GaussianHMM(n_components=2, covariance_type="spherical", n_iter=5,
                                       tol=0.0).fit(x, lengths)),
        priors=parts(ml.GaussianHMM(n_components=3, means_prior=0.5, means_weight=1.0, covars_prior=0.1,
                                    covars_weight=2.0, n_iter=5, tol=0.0).fit(x, lengths))), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-seqmc-hmm-categorical", "fn-seqmc-hmm-gaussian")
