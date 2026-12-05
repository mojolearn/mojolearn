# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEW-API DIGEST LANE OF THE COPULAS (lane verify-new-api, 2026-12-02; RECORD OWED: the release's one verification
# records it).
#
# Andrew, 2026-12-02: every exposed API endpoint new since 0.8.66 is verified on its CPU, GPU and digest paths, each
# with a fault-injection arm that verify catches. The five copulas of mojolearn.mcrisk have `digest_` (lane cov-nf-b:
# the parameters that decide rvs, pdf, logpdf and cdf; bindings/mojolearn/_digest_rows_mcrisk.py), but no lane read it.
# This lane reads it: digest_ twice and again after rvs and logpdf (it must not move), and `mojolearn.digest(copula)`,
# which must be `digest_`; then the copula built from the parameter fit_corr_param returns on its own draws, whose
# digest_ moves with every fault in the draws or the fit.
#
# It loads only the mcrisk bindings (`_mojolearn_mcrisk_host`, and `_mojolearn_mcrisk` on a GPU;
# bindings/lane_tests/new_api_mcrisk.json), as fn-mcrisk-copula does. Both sides. Fixtures are light: 128 draws per
# copula, 32 points.
#
# tools/identity_break.py executes this file in the harness's namespace (`_load_lane_fragments`): every lane name is
# literal, nothing existing is rebound, every helper is prefixed `_new_api_mcrisk_`.

_NEW_API_MCRISK_BATCH_NA = ("n/a:verification-endpoint (the lane reads a copula's digest; a row subset of its draws "
                            "is another draw, so there is no row-wise batch proposition)")


def _new_api_mcrisk_digest(ml, label, cop, u):
    """`cop.digest_` as words: read twice, after rvs and logpdf (read-only calls), and through mojolearn.digest."""
    first = cop.digest_
    if cop.digest_ != first:
        raise AssertionError(f"{label}.digest_ read twice gives two values")
    cop.rvs(16, random_state=7)
    cop.logpdf(u)
    if cop.digest_ != first or ml.digest(cop) != first:
        raise AssertionError(f"{label}.digest_ moves across rvs / logpdf, or mojolearn.digest(copula) differs")
    return np.frombuffer(first.encode("ascii"), dtype=np.uint8)


@lane("fn-mcrisk-copula-digest")
def _(ml, X, yc, yr, Xh=None):
    """digest_ of mcrisk.GaussianCopula, StudentTCopula (3-D), ClaytonCopula, GumbelCopula and FrankCopula (lane
    verify-new-api, 2026-12-02; RECORD OWED): per copula, the given copula's digest_ (read twice, after rvs and
    logpdf, and through mojolearn.digest) and the digest_ of the same family rebuilt from fit_corr_param on 128 of its
    own draws. Both sides. Arms: vna-mcrisk-digest-tau-b (cpu+gpu: Kendall's tau-b of the fit, one body),
    vna-mcrisk-digest-cholesky (cpu+gpu: the elliptical draws), vna-core-digest-chunk-tail (the digest walk)."""
    m = ml.mcrisk
    u2 = np.ascontiguousarray(_hw((32, 2), "fn-mcrisk-copula-digest:u2", 0.02, 0.98))
    u3 = np.ascontiguousarray(_hw((32, 3), "fn-mcrisk-copula-digest:u3", 0.02, 0.98))
    corr3 = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]], dtype=np.float32)
    d = _new_api_mcrisk_digest
    parts = {}
    g = m.GaussianCopula(corr=0.6)
    parts["gauss"] = _h(d(ml, "GaussianCopula", g, u2),
                        d(ml, "GaussianCopula(fit)", m.GaussianCopula(corr=float(np.asarray(
                            g.fit_corr_param(g.rvs(128, random_state=601))).ravel()[0])), u2))
    t = m.StudentTCopula(corr=corr3, df=5.0, k_dim=3)
    parts["t"] = _h(d(ml, "StudentTCopula", t, u3))
    c = m.ClaytonCopula(theta=2.0)
    parts["clayton"] = _h(d(ml, "ClaytonCopula", c, u2),
                          d(ml, "ClaytonCopula(fit)", m.ClaytonCopula(theta=float(np.asarray(
                              c.fit_corr_param(c.rvs(128, random_state=602))).ravel()[0])), u2))
    gu = m.GumbelCopula(theta=1.8)
    parts["gumbel"] = _h(d(ml, "GumbelCopula", gu, u2),
                         d(ml, "GumbelCopula(fit)", m.GumbelCopula(theta=float(np.asarray(
                             gu.fit_corr_param(gu.rvs(128, random_state=603))).ravel()[0])), u2))
    fr = m.FrankCopula(theta=4.0)
    parts["frank"] = _h(d(ml, "FrankCopula", fr, u2),
                        d(ml, "FrankCopula(fit)", m.FrankCopula(theta=float(np.asarray(
                            fr.fit_corr_param(fr.rvs(128, random_state=604))).ravel()[0])), u2))
    return _fit(parts)


_batch_decl(_NEW_API_MCRISK_BATCH_NA, "fn-mcrisk-copula-digest")
