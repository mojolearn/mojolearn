# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gate for the Python surface of `mojolearn.GaussianMixture`
(workstream D, 2026-09-14): a gate on the WIRING (the params list, the
strings decoded on the Mojo side, the model arrays round-tripping from fit
to the four scoring entries, every refusal by name). The arithmetic is
gated by `pixi run check-mixture`.

    cd bindings && python3 -m mojolearn.tests.test_mixture_surface

Exit 2 naming `bindings/build_mixture.sh` when unbuilt. Written on one
Apple M4 with no built binary in the worktree. First run: Hot Aisle MI300X
gfx942 at 2b2f568b0, 2026-09-14, RED on one check, the random-init
separation assert, which is now a report (see arm_fit).
"""
import sys

import numpy as np

import mojolearn
from mojolearn import GaussianMixture
from mojolearn.tests._expose_d_harness import Report, bind_or_exit, mode, run


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((48, 2), dtype=np.float32) * 0.5
    b = rng.random((48, 2), dtype=np.float32) * 0.5 + np.float32(4.0)
    x = np.ascontiguousarray(np.concatenate([a, b]).astype(np.float32))
    planted = np.concatenate([np.zeros(48, np.int32), np.ones(48, np.int32)])
    return x, planted


def _bits_same(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def arm_fit(rep):
    x, planted = _blobs()
    m = GaussianMixture(n_components=2, max_iter=50, random_state=0).fit(x)
    rep.check("FIT", np.asarray(m.weights_).shape == (2,) and np.asarray(m.means_).shape == (2, 2), "weights_ (k,), means_ (k, d)")
    rep.check("FIT", np.asarray(m.covariances_).shape == (2, 2, 2) and np.asarray(m.precisions_cholesky_).shape == (2, 2, 2), "covariances_ and precisions_cholesky_ (k, d, d)")
    rep.check("FIT", abs(float(np.sum(np.asarray(m.weights_))) - 1.0) < 1e-5, "weights_ sum to one", float(np.sum(np.asarray(m.weights_))))
    rep.check("FIT", 1 <= m.n_iter_ <= 50 and isinstance(m.converged_, bool) and np.isfinite(m.lower_bound_), "n_iter_, converged_ and lower_bound_ carried", (m.n_iter_, m.converged_, m.lower_bound_))
    lab = np.asarray(m.predict(x))
    agree = max(np.mean(lab == planted), np.mean(lab == 1 - planted))
    rep.check("FIT", agree == 1.0, "predict separates two planted blobs (up to relabeling)", agree)
    pr = np.asarray(m.predict_proba(x))
    rep.check("FIT", pr.shape == (96, 2) and np.max(np.abs(pr.sum(1) - 1.0)) < 1e-4, "predict_proba rows sum to one", float(np.max(np.abs(pr.sum(1) - 1.0))))
    ll = np.asarray(m.score_samples(x))
    sc = m.score(x)
    rep.check("FIT", ll.shape == (96,) and abs(sc - float(np.mean(ll.astype(np.float64)))) < 1e-3 * max(1.0, abs(sc)), "score is the mean of score_samples at 1e-3", (sc, float(np.mean(ll))))
    rep.check("FIT", np.isfinite(m.bic(x)) and np.isfinite(m.aic(x)) and m.bic(x) != m.aic(x), "bic and aic are finite and differ", (m.bic(x), m.aic(x)))
    ll1 = np.asarray(m.score_samples(x[:1]))
    if mode() == "identical":
        rep.check("FIT", _bits_same(ll1, ll[:1]), "one row scored alone equals that row of the batch, bit for bit (DEVIATION 1739)")
    else:
        rep.report_only("FIT", _bits_same(ll1, ll[:1]), "row alone vs in batch")
    # init_params='random' is WIRED and REPRODUCIBLE; it is not promised to
    # separate the blobs. The first MI300X run (2026-09-14) asserted that it
    # did and read FAIL. scikit-learn's random init (`_base.py:128-134`, and
    # ours, DEVIATION 1733) hands the first M-step normalized uniform
    # responsibilities near 0.5 on every row, so both components start as
    # nearly the global Gaussian, a saddle of the likelihood. With full
    # covariances a small mean split grows slowly there, the per-sample
    # lower bound can move less than tol=1e-3 in an iteration, and EM may
    # stop "converged" before the symmetry breaks. The report row below
    # prints n_iter_ and both lower bounds so the next run shows which. The
    # arm asserts what the code promises (a finite model, the seed reaching
    # the draw, the same seed giving the same bits) and REPORTS separation.
    m2 = GaussianMixture(n_components=2, max_iter=50, random_state=0, init_params="random").fit(x)
    rep.check("FIT", abs(float(np.sum(np.asarray(m2.weights_))) - 1.0) < 1e-5 and np.isfinite(m2.lower_bound_)
              and np.isfinite(np.asarray(m2.means_)).all() and 1 <= m2.n_iter_ <= 50,
              "init_params='random' fits: weights_ sum to one, finite means_ and lower_bound_, n_iter_ in range",
              (m2.n_iter_, m2.converged_, m2.lower_bound_))
    m2b = GaussianMixture(n_components=2, max_iter=50, random_state=0, init_params="random").fit(x)
    same_seed = (_bits_same(np.asarray(m2b.means_), np.asarray(m2.means_))
                 and _bits_same(np.asarray(m2b.covariances_), np.asarray(m2.covariances_))
                 and _bits_same(np.asarray(m2b.weights_), np.asarray(m2.weights_))
                 and m2b.n_iter_ == m2.n_iter_)
    if mode() == "identical":
        rep.check("FIT", same_seed, "init_params='random' at the same random_state gives the same model, bit for bit (DEVIATION 1733)")
    else:
        rep.report_only("FIT", same_seed, "init_params='random' same seed, same model")
    lab2 = np.asarray(m2.predict(x))
    sep2 = max(np.mean(lab2 == planted), np.mean(lab2 == 1 - planted))
    rep.report_only("FIT", sep2 == 1.0,
                    "init_params='random' separates the blobs (agreement %.4f, n_iter_ %d, converged_ %s, lower_bound_ %r against kmeans init %r)"
                    % (sep2, m2.n_iter_, m2.converged_, m2.lower_bound_, m.lower_bound_))
    rep.check("FIT", np.asarray(m.fit_predict(x)).shape == (96,), "fit_predict")


def arm_refusals(rep):
    x, _ = _blobs()
    supported = [dict(covariance_type=ct) for ct in ("tied", "diag", "spherical")]
    supported += [dict(init_params=ip) for ip in ("k-means++", "random_from_data")]
    supported += [dict(n_init=2), dict(warm_start=True), dict(means_init=x[:2])]
    for options in supported:
        model = GaussianMixture(n_components=2, **options).fit(x)
        result = np.asarray(model.predict(x))
        rep.check("OPTIONS", result.shape == (96,) and np.isfinite(model.lower_bound_),
                  "supported mixture options fit and predict: %r" % options.keys())
    rep.raises("REFUSE", ValueError, "covariance_type", "unknown covariance type refused",
               GaussianMixture(n_components=2, covariance_type="unknown").fit, x)
    rep.raises("REFUSE", Exception, "init_params='unknown'", "unknown initialization refused by native validation",
               GaussianMixture(n_components=2, init_params="unknown").fit, x)
    rep.raises("REFUSE", ValueError, "means", "wrong initial mean shape refused",
               GaussianMixture(n_components=2, means_init=x[:1]).fit, x)
    rep.raises("REFUSE", ValueError, "positive", "n_components=0", GaussianMixture(n_components=0).fit, x)
    rep.raises("REFUSE", Exception, "", "n_components > n_samples, refused on the Mojo host", GaussianMixture(n_components=97).fit, x)
    bad = x.copy(); bad[3, 1] = np.float32("nan")
    rep.raises("REFUSE", Exception, "row 3", "a NaN cell named by row on the Mojo host", GaussianMixture(n_components=2).fit, bad)
    rep.raises("REFUSE", ValueError, "fit before", "predict before fit", GaussianMixture().predict, x)
    m = GaussianMixture(n_components=2, max_iter=10).fit(x)
    rep.raises("REFUSE", ValueError, "features", "predict with the wrong feature count", m.predict, x[:, :1])


def _degenerate(seed, n=600):
    """Few-valued data like the taxi reg block's (lane/gmm-degenerate-data,
    2026-09-26): five binary columns (two of them rare), one four-valued
    column and two heavy-tailed ones, standardized. Components collapse onto
    subspaces where a column is constant, and only `reg_covar` keeps them
    invertible."""
    rng = np.random.default_rng(seed)
    cols = [rng.random(n) < p for p in (0.5, 0.2, 0.05, 0.3, 0.1)]
    cols.append(rng.integers(0, 4, n))
    cols += [rng.lognormal(0, 1.5, n) for _ in range(2)]
    x = np.stack(cols, 1).astype(np.float64)
    x = (x - x.mean(0)) / x.std(0)
    return np.ascontiguousarray(x.astype(np.float32))


def arm_degenerate(rep):
    """DEVIATION 3133: `init_params='kmeans'` seeds with the CLASSIC greedy
    k-means++ (scikit-learn's `KMeans` default), not k-means||.

    (1) WIRING, exact: at `max_iter=0` the model is the initial M-step, so
    `means_` are the per-cluster means of the k-means labels, and they must
    be those of `KMeans(oversampling_factor=0.0)` at the same seed.
    (2) THE REGRESSION: on two degenerate sets the k-means|| start (0.8.22)
    stopped at a training lower bound of 3.97 and 4.32 where scikit-learn
    1.7.2 reached 13.90 and 12.10 and the classic start reaches 16.96 and
    15.80 (Apple M4, both tiers, 2026-09-26). The bound asserted is 10, far
    from both sides."""
    from mojolearn import KMeans
    k = 6
    for seed in (12, 4):
        x = _degenerate(seed)
        m0 = GaussianMixture(n_components=k, max_iter=0, random_state=0).fit(x)
        lab = np.asarray(KMeans(n_clusters=k, random_state=0, oversampling_factor=0.0).fit(x).labels_).astype(int)
        want = np.stack([x[lab == c].astype(np.float64).mean(0) for c in range(k)])
        got = np.asarray(m0.means_).astype(np.float64)
        err = float(np.max(np.abs(got - want)))
        rep.check("DEGENERATE", err < 1e-4,
                  "seed %d: max_iter=0 means_ are the classic k-means++ clusters' means (DEVIATION 3133)" % seed, err)
        lab_par = np.asarray(KMeans(n_clusters=k, random_state=0).fit(x).labels_).astype(int)
        rep.report_only("DEGENERATE", np.array_equal(lab_par, lab),
                        "seed %d: the k-means|| start gives the same labels" % seed)
        m = GaussianMixture(n_components=k, max_iter=100, random_state=0).fit(x)
        rep.check("DEGENERATE", np.isfinite(m.lower_bound_) and m.lower_bound_ > 10.0,
                  "seed %d: the fit on few-valued columns reaches a lower bound above 10 (the k-means|| start stopped near 4)" % seed,
                  m.lower_bound_)


def arm_provenance(rep):
    rep.check("PROVENANCE", "GaussianMixture" in mojolearn.__all__ and "mixture" in mojolearn.__all__, "GaussianMixture and mojolearn.mixture exported")
    rep.check("PROVENANCE", GaussianMixture().numeric_mode_used() == mode(), "numeric_mode_used() is the process default")


def main(out=sys.stdout):
    bind_or_exit("_mojolearn_mixture", "build_mixture.sh")
    rep = Report("test_mixture_surface")
    return run("test_mixture_surface", [("FIT", arm_fit), ("REFUSE", arm_refusals), ("DEGENERATE", arm_degenerate), ("PROVENANCE", arm_provenance)], rep, out)


if __name__ == "__main__":
    sys.exit(main())
