#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the neighbors family: k-NN, radius, nearest centroid, semi-supervised, PageRank and connected
components (lane oracle-G7b, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_neighbors.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/neighbors/ differ from what it would write (exit
1 when any does); with --write it rewrites them. scikit-learn, networkx and SciPy (the versions on each file's
`reference` line) are called here, offline, once per regeneration; nothing here is imported by a test or by the
product. Every reference is computed from the float32-rounded inputs (the words the door hands the native entry).

The fixture's words (checks/native_tests/oracle_neighbors.mojo maps them onto the RUN functions):
  KNN_SEARCH      words N Q D K METRIC (0 euclidean, 1 manhattan, 2 chebyshev, 3 minkowski, 4 cosine), float P;
                  inputs X (N x D), queries (Q x D); outputs distances, ids (Q x K, ascending)
  KNN_CLASSIFY    words N Q D K C OUTPUTS WEIGHTS (0 uniform, 1 distance) PROBA; inputs X, queries, label codes
                  (OUTPUTS x N, output-major, codes 0..C-1 = the classes); output predict_proba (Q x C) or predict
                  (Q x OUTPUTS codes)
  KNN_REGRESS     words N Q D K OUTPUTS WEIGHTS; inputs X, queries, targets (OUTPUTS x N); output predict
  RADIUS          words N Q D METRIC SORT, float RADIUS; inputs X, queries; outputs the row starts (Q + 1), the ids
                  and the distances in CSR order (an empty result is one -1 word each)
  RADIUS_CLASSIFY words N Q D C WEIGHTS PROBA OUTLIER (the outlier label's code), float RADIUS; inputs X, queries,
                  codes; output predict_proba or predict
  RADIUS_REGRESS  words N Q D WEIGHTS, float RADIUS; inputs X, queries, targets; output predict (NaN: no neighbour)
  NC              words N D C Q METRIC (0 euclidean, 1 manhattan) PRIORS (0 empirical, 1 uniform), float SHRINK;
                  inputs X, codes, queries; outputs centroids_, within_class_std_dev_, class_prior_, deviations_,
                  predict codes, and for euclidean decision_function and predict_proba
  LP              words N D C Q SPREADING KNN K MAX_ITER MARKER (the code of the unlabeled -1, or C), floats GAMMA
                  ALPHA TOL; inputs X, codes (np.unique's inverse over y with -1), queries; outputs
                  label_distributions_, transduction_ codes, n_iter_, predict_proba, predict codes
  PAGERANK        words N CSR BINARY MAX_ITER HAS_P HAS_D HAS_S, floats ALPHA TOL; inputs the dense adjacency
                  (N x N, A[i, j] the weight of i -> j), then the personalization, dangling and nstart vectors that
                  are present; output pagerank_
  CC              words N CSR; input the dense adjacency; outputs n_components, labels
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import scipy
import sklearn
from scipy.sparse import csgraph, csr_matrix
from sklearn import neighbors as skn
from sklearn import semi_supervised as sks

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "neighbors"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_neighbors.py --write"
SK = f"scikit-learn {sklearn.__version__}"
EXACT = "ids, codes and counts are integers: exact"
DIST_WHY = ("float32 distances of float32 words against scikit-learn's float64 distances of the same words: "
            "rtol 2e-6 + atol 2e-6 covers the float32 accumulation over D <= 8 features")
METRICS = {0: ("euclidean", 2.0), 1: ("manhattan", 1.0), 2: ("chebyshev", 2.0), 3: ("minkowski", 3.0),
           4: ("cosine", 2.0)}


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def fx(name, ref, call):
    return Fixture(FAMILY, "mojolearn." + name, ref, call, REGEN)


def well_separated_knn(r, n, q, d, k, metric, p, scale=1.0):
    """Random rows whose k-th and (k+1)-th neighbour distances differ by more than 1e-4 relative for every query
    (no tie for the float32 search to order differently from scikit-learn's)."""
    for _ in range(200):
        x = f32(r.normal(size=(n, d)) * scale)
        qq = f32(r.normal(size=(q, d)) * scale)
        nn = skn.NearestNeighbors(n_neighbors=min(n, k + 1), metric=metric, p=p, algorithm="brute").fit(x)
        dist, _ = nn.kneighbors(qq)
        gaps = np.diff(dist, axis=1)
        if np.all(gaps > 1e-4 * (1.0 + dist[:, 1:])):
            return x, qq
    raise RuntimeError("no tie-free draw")


# ---------------------------------------------------------------- k-NN


def gen_nearest_neighbors():
    f = fx("NearestNeighbors", f"{SK} sklearn.neighbors.NearestNeighbors(algorithm='brute').kneighbors",
           "mojolearn.NearestNeighbors(n_neighbors=K, metric=...).fit(X).kneighbors(Q)")
    shapes = [("random", 40, 7, 5, 4), ("one_feature", 25, 6, 1, 3), ("one_query", 30, 1, 4, 5),
              ("k_is_n", 9, 4, 3, 9), ("k_one", 33, 5, 8, 1)]
    for code, (metric, p) in METRICS.items():
        for tag, n, q, d, k in shapes:
            if metric == "cosine" and d == 1:
                continue  # every one-feature row has cosine distance 0 or 2: all ties
            r = rng(f"nn-{metric}-{tag}")
            x, qq = well_separated_knn(r, n, q, d, k, metric, p)
            nn = skn.NearestNeighbors(n_neighbors=k, metric=metric, p=p, algorithm="brute").fit(x)
            dist, ids = nn.kneighbors(qq)
            c = f.case(f"{metric}_{tag}").op("KNN_SEARCH")
            c.word("N", n).word("Q", q).word("D", d).word("K", k).word("METRIC", code).float("P", p)
            c.input(x, d).input(qq, d)
            c.output(dist, k, 2e-6, 2e-6).output(ids, k, 0.0, 0.0).why(DIST_WHY + "; " + EXACT)
    # a query equal to an index row: the zero distance comes first
    r = rng("nn-self")
    x, _ = well_separated_knn(r, 20, 1, 3, 3, "euclidean", 2.0)
    qq = x[[4, 11]]
    dist, ids = skn.NearestNeighbors(n_neighbors=3, algorithm="brute").fit(x).kneighbors(qq)
    c = f.case("euclidean_query_is_an_index_row").op("KNN_SEARCH")
    c.word("N", 20).word("Q", 2).word("D", 3).word("K", 3).word("METRIC", 0).float("P", 2.0)
    c.input(x, 3).input(qq, 3)
    c.output(dist, 3, 2e-6, 2e-6).output(ids, 3, 0.0, 0.0).why(DIST_WHY + "; the own row at distance 0 first")
    return f


def labels_for(r, n, classes, outputs=1):
    while True:
        y = r.integers(0, classes, size=(outputs, n))
        if all(len(np.unique(y[o])) == classes for o in range(outputs)):
            return y


def gen_knn_classifier():
    f = fx("KNeighborsClassifier", f"{SK} sklearn.neighbors.KNeighborsClassifier(algorithm='brute')",
           "mojolearn.KNeighborsClassifier(n_neighbors=K, weights=...).fit(X, y).predict_proba(Q) / .predict(Q)")
    why_p = ("float32 vote fractions (uniform: j/K exactly; distance: 1/d normalized) against scikit-learn's "
             "float64: atol 2e-6")
    for weights in (0, 1):
        wname = ("uniform", "distance")[weights]
        for tag, n, q, d, k, classes in [("three_classes", 40, 9, 4, 5, 3), ("binary", 30, 6, 2, 3, 2),
                                         ("k_one", 25, 5, 3, 1, 4), ("many_classes", 50, 8, 5, 7, 6)]:
            r = rng(f"knc-{wname}-{tag}")
            x, qq = well_separated_knn(r, n, q, d, k, "minkowski", 2.0)
            y = labels_for(r, n, classes)
            m = skn.KNeighborsClassifier(n_neighbors=k, weights=wname, algorithm="brute").fit(x, y[0])
            for proba in (1, 0):
                c = f.case(f"{wname}_{tag}_{'proba' if proba else 'predict'}").op("KNN_CLASSIFY")
                c.word("N", n).word("Q", q).word("D", d).word("K", k).word("C", classes).word("OUTPUTS", 1)
                c.word("WEIGHTS", weights).word("PROBA", proba)
                c.input(x, d).input(qq, d).input(y, n)
                if proba:
                    c.output(m.predict_proba(qq), classes, 0.0, 2e-6).why(why_p)
                else:
                    c.output(m.predict(qq), 1, 0.0, 0.0).why(EXACT + " (the predicted class codes)")
        # two outputs (a multi-output y), predict
        r = rng(f"knc-{wname}-two-outputs")
        x, qq = well_separated_knn(r, 36, 7, 3, 5, "minkowski", 2.0)
        y = labels_for(r, 36, 3, 2)
        m = skn.KNeighborsClassifier(n_neighbors=5, weights=wname, algorithm="brute").fit(x, y.T)
        c = f.case(f"{wname}_two_outputs_predict").op("KNN_CLASSIFY")
        c.word("N", 36).word("Q", 7).word("D", 3).word("K", 5).word("C", 3).word("OUTPUTS", 2)
        c.word("WEIGHTS", weights).word("PROBA", 0)
        c.input(x, 3).input(qq, 3).input(y, 36)
        c.output(m.predict(qq), 2, 0.0, 0.0).why(EXACT + " (codes, row-major query x output)")
    # weights='distance' with a query on an index row: that row takes the whole vote (scikit-learn's inf mask)
    r = rng("knc-zero-distance")
    x, _ = well_separated_knn(r, 24, 1, 3, 4, "minkowski", 2.0)
    y = labels_for(r, 24, 3)
    qq = np.concatenate([x[[2, 17]], f32(r.normal(size=(2, 3)))])
    m = skn.KNeighborsClassifier(n_neighbors=4, weights="distance", algorithm="brute").fit(x, y[0])
    c = f.case("distance_zero_distance_proba").op("KNN_CLASSIFY")
    c.word("N", 24).word("Q", 4).word("D", 3).word("K", 4).word("C", 3).word("OUTPUTS", 1)
    c.word("WEIGHTS", 1).word("PROBA", 1)
    c.input(x, 3).input(qq, 3).input(y, 24)
    c.output(m.predict_proba(qq), 3, 0.0, 2e-6).why(why_p + "; a zero distance takes the row (one-hot)")
    return f


def gen_knn_regressor():
    f = fx("KNeighborsRegressor", f"{SK} sklearn.neighbors.KNeighborsRegressor(algorithm='brute')",
           "mojolearn.KNeighborsRegressor(n_neighbors=K, weights=...).fit(X, y).predict(Q)")
    why = ("float32 mean of float32 targets (uniform) or 1/d-weighted mean (distance) against scikit-learn's "
           "float64: rtol 4e-6 + atol 4e-6 (targets of order 1..10)")
    for weights in (0, 1):
        wname = ("uniform", "distance")[weights]
        for tag, n, q, d, k, outputs in [("one_output", 40, 9, 4, 5, 1), ("two_outputs", 30, 6, 3, 4, 2),
                                         ("k_one", 25, 5, 2, 1, 1), ("k_is_n", 12, 4, 3, 12, 1)]:
            r = rng(f"knr-{wname}-{tag}")
            x, qq = well_separated_knn(r, n, q, d, k, "minkowski", 2.0)
            y = f32(r.normal(size=(outputs, n)) * 3.0 + 1.0)
            m = skn.KNeighborsRegressor(n_neighbors=k, weights=wname, algorithm="brute")
            m.fit(x, y[0] if outputs == 1 else y.T)
            c = f.case(f"{wname}_{tag}").op("KNN_REGRESS")
            c.word("N", n).word("Q", q).word("D", d).word("K", k).word("OUTPUTS", outputs).word("WEIGHTS", weights)
            c.input(x, d).input(qq, d).input(y, n)
            c.output(m.predict(qq), outputs, 4e-6, 4e-6).why(why)
    r = rng("knr-zero-distance")
    x, _ = well_separated_knn(r, 20, 1, 2, 3, "minkowski", 2.0)
    y = f32(r.normal(size=(1, 20)))
    qq = np.concatenate([x[[5]], f32(r.normal(size=(1, 2)))])
    m = skn.KNeighborsRegressor(n_neighbors=3, weights="distance", algorithm="brute").fit(x, y[0])
    c = f.case("distance_zero_distance").op("KNN_REGRESS")
    c.word("N", 20).word("Q", 2).word("D", 2).word("K", 3).word("OUTPUTS", 1).word("WEIGHTS", 1)
    c.input(x, 2).input(qq, 2).input(y, 20)
    c.output(m.predict(qq), 1, 4e-6, 4e-6).why(why + "; a zero distance takes the row: its own target")
    return f


# ---------------------------------------------------------------- radius


def radius_rows(r, n, q, d, metric, radius):
    """Random rows with no distance within 1e-4 of the radius (no boundary case for float32 to decide the other
    way)."""
    for _ in range(200):
        x = f32(r.uniform(-1, 1, size=(n, d)))
        qq = f32(r.uniform(-1, 1, size=(q, d)))
        nn = skn.NearestNeighbors(metric=metric, algorithm="brute").fit(x)
        dist, _ = nn.kneighbors(qq, n_neighbors=n)
        if np.all(np.abs(dist - radius) > 1e-4):
            return x, qq
    raise RuntimeError("no boundary-free draw")


def csr_words(ind, dist):
    starts = [0]
    ids, ds = [], []
    for row_i, row_d in zip(ind, dist):
        ids.extend(row_i)
        ds.extend(row_d)
        starts.append(len(ids))
    return starts, (ids or [-1]), (ds or [-1])


def gen_radius_neighbors():
    f = fx("NearestNeighbors.radius_neighbors",
           f"{SK} sklearn.neighbors.NearestNeighbors(algorithm='brute').radius_neighbors",
           "mojolearn.NearestNeighbors(radius=r, metric=...).fit(X).radius_neighbors(Q, sort_results=...)")
    for code in (0, 1, 2):
        metric = METRICS[code][0]
        for tag, n, q, d, radius in [("random", 40, 8, 3, 0.7), ("one_feature", 20, 5, 1, 0.15),
                                     ("empty_rows", 30, 6, 4, 0.35), ("nothing", 10, 3, 2, 1e-3)]:
            r = rng(f"rn-{metric}-{tag}")
            x, qq = radius_rows(r, n, q, d, metric, radius)
            nn = skn.NearestNeighbors(radius=radius, metric=metric, algorithm="brute").fit(x)
            for sort in (0, 1):
                dist, ind = nn.radius_neighbors(qq, sort_results=bool(sort))
                if not sort:
                    # scikit-learn's brute force returns each row's ids ascending (np.where); pinned as such
                    order = [np.argsort(i, kind="stable") for i in ind]
                    ind = [i[o] for i, o in zip(ind, order)]
                    dist = [dd[o] for dd, o in zip(dist, order)]
                starts, ids, ds = csr_words(ind, dist)
                c = f.case(f"{metric}_{tag}_{'sorted' if sort else 'unsorted'}").op("RADIUS")
                c.word("N", n).word("Q", q).word("D", d).word("METRIC", code).word("SORT", sort)
                c.float("RADIUS", radius).input(x, d).input(qq, d)
                c.output(starts, 1, 0.0, 0.0).output(ids, 1, 0.0, 0.0).output(ds, 1, 2e-6, 2e-6)
                c.why(EXACT + " (row starts, ids: no distance within 1e-4 of the radius, no distance tie); "
                      + DIST_WHY)
    return f


def gen_radius_classifier():
    f = fx("RadiusNeighborsClassifier", f"{SK} sklearn.neighbors.RadiusNeighborsClassifier(algorithm='brute')",
           "mojolearn.RadiusNeighborsClassifier(radius=r, weights=..., outlier_label=...).fit(X, y).predict_proba(Q)")
    why_p = "float32 vote fractions against scikit-learn's float64: atol 2e-6"
    for weights in (0, 1):
        wname = ("uniform", "distance")[weights]
        for tag, n, q, d, classes, radius, outlier in [("three_classes", 40, 8, 2, 3, 0.6, 1),
                                                       ("with_outliers", 30, 7, 3, 2, 0.4, 0),
                                                       ("four_classes", 45, 6, 2, 4, 0.5, 3)]:
            r = rng(f"rnc-{wname}-{tag}")
            x, qq = radius_rows(r, n, q, d, "euclidean", radius)
            y = labels_for(r, n, classes)
            m = skn.RadiusNeighborsClassifier(radius=radius, weights=wname, outlier_label=outlier,
                                              algorithm="brute").fit(x, y[0])
            for proba in (1, 0):
                c = f.case(f"{wname}_{tag}_{'proba' if proba else 'predict'}").op("RADIUS_CLASSIFY")
                c.word("N", n).word("Q", q).word("D", d).word("C", classes).word("WEIGHTS", weights)
                c.word("PROBA", proba).word("OUTLIER", outlier).float("RADIUS", radius)
                c.input(x, d).input(qq, d).input(y, n)
                if proba:
                    c.output(m.predict_proba(qq), classes, 0.0, 2e-6).why(
                        why_p + "; a row without neighbours is the outlier label's one-hot")
                else:
                    c.output(m.predict(qq), 1, 0.0, 0.0).why(EXACT + " (codes; no neighbour: the outlier label)")
    return f


def gen_radius_regressor():
    f = fx("RadiusNeighborsRegressor", f"{SK} sklearn.neighbors.RadiusNeighborsRegressor(algorithm='brute')",
           "mojolearn.RadiusNeighborsRegressor(radius=r, weights=...).fit(X, y).predict(Q)")
    why = ("float32 (weighted) mean against scikit-learn's float64: rtol 4e-6 + atol 4e-6; a query without "
           "neighbours is NaN, as scikit-learn's (with its warning)")
    for weights in (0, 1):
        wname = ("uniform", "distance")[weights]
        for tag, n, q, d, radius in [("random", 40, 8, 2, 0.6), ("with_empty", 30, 7, 3, 0.35),
                                     ("wide", 25, 5, 2, 3.0)]:
            r = rng(f"rnr-{wname}-{tag}")
            x, qq = radius_rows(r, n, q, d, "euclidean", radius)
            y = f32(r.normal(size=(1, n)) * 2.0)
            m = skn.RadiusNeighborsRegressor(radius=radius, weights=wname, algorithm="brute").fit(x, y[0])
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = m.predict(qq)
            c = f.case(f"{wname}_{tag}").op("RADIUS_REGRESS")
            c.word("N", n).word("Q", q).word("D", d).word("WEIGHTS", weights).float("RADIUS", radius)
            c.input(x, d).input(qq, d).input(y, n)
            c.output(pred, 1, 4e-6, 4e-6).why(why)
    return f


# ---------------------------------------------------------------- nearest centroid


def gen_nearest_centroid():
    f = fx("NearestCentroid", f"{SK} sklearn.neighbors.NearestCentroid",
           "mojolearn.NearestCentroid(metric=..., shrink_threshold=..., priors=...).fit(X, y): centroids_, "
           "within_class_std_dev_, class_prior_, deviations_, predict, decision_function, predict_proba")
    why = ("float32 class means / medians, pooled deviations and shrinkage of float32 words against scikit-learn's "
           "float64: rtol 1e-5 + atol 1e-5 (values of order 1); the discriminant scores and probabilities "
           "rtol 1e-4 + atol 1e-5 (squared standardized distances of order 10..100); predict codes exact "
           "(no score within 1e-3 of a tie)")
    for metric in (0, 1):
        mname = ("euclidean", "manhattan")[metric]
        for tag, n, d, classes, q, shrink, priors in [("plain", 36, 4, 3, 7, None, 0),
                                                      ("shrink", 40, 5, 3, 6, 0.5, 0),
                                                      ("binary", 30, 3, 2, 6, None, 0),
                                                      ("binary_shrink_uniform", 28, 3, 2, 5, 0.3, 1),
                                                      ("uniform", 33, 4, 4, 6, None, 1)]:
            if metric == 1 and shrink is not None:
                continue  # scikit-learn's shrunken centroids are the euclidean model's
            r = rng(f"nc-{mname}-{tag}")
            while True:
                y = labels_for(r, n, classes)[0]
                means = r.normal(size=(classes, d)) * 2.0
                x = f32(means[y] + r.normal(size=(n, d)))
                qq = f32(r.normal(size=(q, d)) * 2.0)
                m = skn.NearestCentroid(metric=mname, shrink_threshold=shrink,
                                        priors="uniform" if priors else "empirical").fit(x, y)
                # no near tie in either rule predict may take: the distance to the centroids (uniform priors)
                # or the discriminant under the fitted metric (`_decision_function`, other priors)
                s = np.sort(m._decision_function(qq), axis=1)
                ok = np.all(s[:, -1] - s[:, -2] > 1e-3)
                dist = np.abs(qq[:, None, :] - m.centroids_[None])
                dd = np.sort((dist ** 2).sum(-1) if metric == 0 else dist.sum(-1), axis=1)
                ok = ok and np.all(dd[:, 1] - dd[:, 0] > 1e-3)
                if ok:
                    break
            c = f.case(f"{mname}_{tag}").op("NC")
            c.word("N", n).word("D", d).word("C", classes).word("Q", q).word("METRIC", metric)
            c.word("PRIORS", priors).float("SHRINK", shrink or 0.0)
            c.input(x, d).input(y, n).input(qq, d)
            c.output(m.centroids_, d, 1e-5, 1e-5).output(m.within_class_std_dev_, d, 1e-5, 1e-5)
            c.output(m.class_prior_, classes, 1e-6, 1e-7).output(m.deviations_, d, 1e-5, 1e-5)
            c.output(m.predict(qq), 1, 0.0, 0.0)
            if metric == 0:
                c.output(m.decision_function(qq), 1 if classes == 2 else classes, 1e-4, 1e-5)
                c.output(m.predict_proba(qq), classes, 1e-4, 1e-5)
            c.why(why)
    return f


# ---------------------------------------------------------------- semi-supervised


def semi_case(f, spreading, kernel, tag, r, n, d, classes, q, unlabeled_share, **kw):
    for _ in range(100):
        centers = r.uniform(0, 1, size=(classes, d))
        y_true = labels_for(r, n, classes)[0]
        x = f32(centers[y_true] + r.normal(size=(n, d)) * 0.08)
        y = y_true.copy()
        hide = r.random(n) < unlabeled_share
        y[hide] = -1
        if len(np.unique(y[y >= 0])) != classes:
            continue
        qq = f32(r.uniform(0, 1, size=(q, d)))
        cls = sks.LabelSpreading if spreading else sks.LabelPropagation
        m = cls(kernel=kernel, **kw)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(x, y)
        ld = m.label_distributions_
        pr = m.predict_proba(qq)
        s1 = np.sort(ld, axis=1)
        s2 = np.sort(pr, axis=1)
        if np.all(s1[:, -1] - s1[:, -2] > 2e-2) and np.all(s2[:, -1] - s2[:, -2] > 2e-2):
            break
    else:
        raise RuntimeError("no margin draw")
    u, inv = np.unique(y, return_inverse=True)
    marker = 0 if u[0] == -1 else len(u)
    k = kw.get("n_neighbors", 7)
    c = f.case(tag).op("LP")
    c.word("N", n).word("D", d).word("C", classes).word("Q", q).word("SPREADING", int(spreading))
    c.word("KNN", int(kernel == "knn")).word("K", min(k, n)).word("MAX_ITER", m.max_iter).word("MARKER", marker)
    c.float("GAMMA", m.gamma).float("ALPHA", m.alpha if spreading else 0.0).float("TOL", m.tol)
    c.input(x, d).input(inv, 1).input(qq, d)
    c.output(ld, classes, 0.0, 2e-3).output(m.transduction_, 1, 0.0, 0.0).output([m.n_iter_], 1, 0.0, 1.0)
    c.output(pr, classes, 0.0, 2e-3).output(m.predict(qq), 1, 0.0, 0.0)
    c.why("the float32 loop stops on sum |change| < tol as scikit-learn's float64 loop does, so the two can stop "
          "one step apart: n_iter_ atol 1 and the distributions atol 2e-3 (one step moves the summed rows by less "
          "than tol = 1e-3, spread over rows of order 1); every row's best class leads by more than 2e-2, so the "
          "codes are exact")


def gen_label_propagation():
    f = fx("LabelPropagation", f"{SK} sklearn.semi_supervised.LabelPropagation",
           "mojolearn.LabelPropagation(kernel=..., gamma, n_neighbors, max_iter, tol).fit(X, y): "
           "label_distributions_, transduction_, n_iter_, predict_proba, predict")
    semi_case(f, False, "rbf", "rbf_default", rng("lp-rbf"), 40, 2, 3, 8, 0.6)
    semi_case(f, False, "rbf", "rbf_gamma5_two_classes", rng("lp-rbf5"), 30, 3, 2, 6, 0.5, gamma=5.0)
    semi_case(f, False, "rbf", "rbf_all_labeled", rng("lp-rbf-all"), 24, 2, 3, 5, 0.0)
    semi_case(f, False, "knn", "knn_default", rng("lp-knn"), 45, 2, 3, 8, 0.6)
    semi_case(f, False, "knn", "knn_k4", rng("lp-knn4"), 36, 3, 4, 7, 0.5, n_neighbors=4)
    return f


def gen_label_spreading():
    f = fx("LabelSpreading", f"{SK} sklearn.semi_supervised.LabelSpreading",
           "mojolearn.LabelSpreading(kernel=..., gamma, n_neighbors, alpha, max_iter, tol).fit(X, y): "
           "label_distributions_, transduction_, n_iter_, predict_proba, predict")
    semi_case(f, True, "rbf", "rbf_default", rng("ls-rbf"), 40, 2, 3, 8, 0.6)
    semi_case(f, True, "rbf", "rbf_alpha05", rng("ls-rbf05"), 30, 3, 2, 6, 0.5, alpha=0.5, gamma=8.0)
    semi_case(f, True, "knn", "knn_default", rng("ls-knn"), 45, 2, 3, 8, 0.6)
    semi_case(f, True, "knn", "knn_k5_alpha01", rng("ls-knn5"), 36, 3, 4, 7, 0.5, n_neighbors=5, alpha=0.1)
    return f


# ---------------------------------------------------------------- graphs


def gen_pagerank():
    f = fx("PageRank", f"networkx {nx.__version__} networkx.pagerank (_pagerank_scipy)",
           "mojolearn.PageRank(alpha, personalization, max_iter, tol, nstart, weight, dangling).fit(A).pagerank_")
    cases = [
        ("weighted_dangling", 30, 0.85, {}, True),
        ("binary", 30, 0.85, {}, False),
        ("personalization", 25, 0.85, {"p": True}, True),
        ("dangling_vector", 25, 0.9, {"d": True}, True),
        ("nstart_alpha_half", 20, 0.5, {"s": True}, True),
        ("all_three", 22, 0.7, {"p": True, "d": True, "s": True}, True),
        ("no_edges", 6, 0.85, {}, True),
    ]
    for tag, n, alpha, vec, weighted in cases:
        r = rng(f"pr-{tag}")
        a = (r.random((n, n)) < 0.12).astype(np.float64) * r.uniform(0.5, 3.0, size=(n, n))
        np.fill_diagonal(a, 0.0)
        if tag == "no_edges":
            a[:] = 0.0
        else:
            a[: max(1, n // 8)] = 0.0  # dangling nodes
        a = f32(a)
        g = nx.from_numpy_array(a, create_using=nx.DiGraph)
        p = f32(r.uniform(0.1, 1.0, size=n)) if vec.get("p") else None
        dv = f32(r.uniform(0.0, 1.0, size=n)) if vec.get("d") else None
        s = f32(r.uniform(0.1, 1.0, size=n)) if vec.get("s") else None
        as_dict = (lambda v: None if v is None else {i: float(v[i]) for i in range(n)})
        tol = 1e-6
        pr = nx.pagerank(g, alpha=alpha, personalization=as_dict(p), max_iter=100, tol=tol, nstart=as_dict(s),
                         weight="weight" if weighted else None, dangling=as_dict(dv))
        want = [pr[i] for i in range(n)]
        for csr in (0, 1):
            c = f.case(f"{tag}_{'csr' if csr else 'dense'}").op("PAGERANK")
            c.word("N", n).word("CSR", csr).word("BINARY", int(not weighted)).word("MAX_ITER", 100)
            c.word("HAS_P", int(p is not None)).word("HAS_D", int(dv is not None)).word("HAS_S", int(s is not None))
            c.float("ALPHA", alpha).float("TOL", tol).input(a, n)
            for v in (p, dv, s):
                if v is not None:
                    c.input(v, 1)
            atol = n * tol * alpha / (1.0 - alpha) + 2e-6
            c.output(want, 1, 0.0, atol).why(
                f"both stop once sum |x - x_last| < n * tol, so each is within n * tol * alpha / (1 - alpha) of the "
                f"fixed point (the power iteration's geometric tail); plus 2e-6 of float32 rounding: atol {atol:.3g}")
    return f


def gen_connected_components():
    f = fx("connected_components", f"SciPy {scipy.__version__} scipy.sparse.csgraph.connected_components",
           "mojolearn.sparse.csgraph.connected_components(csgraph, directed=..., connection='weak')")
    for tag, n, density, directed in [("sparse_directed", 40, 0.02, True), ("sparse_undirected", 40, 0.03, False),
                                      ("dense", 20, 0.3, True), ("isolated", 12, 0.0, True),
                                      ("one_node", 1, 0.0, False), ("chain", 15, None, True)]:
        r = rng(f"cc-{tag}")
        if density is None:
            a = np.zeros((n, n))
            perm = r.permutation(n)
            for i in range(n - 1):
                a[perm[i + 1], perm[i]] = 1.0  # a directed chain in a random order: one weak component
        else:
            a = (r.random((n, n)) < density).astype(np.float64) * r.uniform(0.5, 2.0, size=(n, n))
        if not directed:
            a = np.maximum(a, a.T)
        a = f32(a)
        count, labels = csgraph.connected_components(csr_matrix(a), directed=directed, connection="weak")
        for csr in (0, 1):
            c = f.case(f"{tag}_{'csr' if csr else 'dense'}").op("CC").word("N", n).word("CSR", csr)
            c.input(a, n).output([count], 1, 0.0, 0.0).output(labels, 1, 0.0, 0.0)
            c.why(EXACT + " (components numbered in order of their lowest node, as SciPy numbers them)")
    return f


BUILDERS = [gen_nearest_neighbors, gen_knn_classifier, gen_knn_regressor, gen_radius_neighbors,
            gen_radius_classifier, gen_radius_regressor, gen_nearest_centroid, gen_label_propagation,
            gen_label_spreading, gen_pagerank, gen_connected_components]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
