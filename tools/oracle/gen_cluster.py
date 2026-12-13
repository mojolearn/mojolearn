#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the clustering family (lanes oracle-G4 and oracle-G4b, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_cluster.py [--write] [--jobs N]

Without --write it reports which files differ from what it would write (exit 1 when any does); with --write it
rewrites them. scikit-learn (its version on each file's `reference` line) and networkx are called here, offline,
ONCE per regeneration; nothing here is imported by a test or by the product.

checks/oracle_fixtures/cluster/ holds every estimator's file; checks/native_tests/oracle_cluster.mojo runs each case
through the estimator's host native driver.

Words: ROWS, COLS (X is float32, C order, rows x cols, input slot 0); K the cluster count; MAX_ITER; floats TOL, EPS;
MIN_SAMPLES; METRIC 0 euclidean (KMeans: squared distances, its 'euclidean'). Labels are compared after
canonicalisation where the estimator's numbering is arbitrary: each cluster renumbered by its first row in index
order (noise -1 kept); a fixture says when it is canonical (`why`). The data are separated blobs (and, for DBSCAN, no
pair distance within 1e-3 relative of eps), so the partition is unique and its comparison exact.
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import sklearn
import sklearn.cluster as skc
import sklearn.mixture as skm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_cluster.py --write"
SK = f"scikit-learn {sklearn.__version__}"
EPS32 = float(np.finfo(np.float32).eps)


def fx(family, name, reference, call):
    return Fixture(family, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def blobs(r, centers, per, spread):
    pts = [r.normal(loc=c, scale=spread, size=(per, len(c))) for c in centers]
    x = np.concatenate(pts)
    return f32(x[r.permutation(len(x))])


def canonical(labels):
    """Each cluster renumbered by its first row in index order; -1 (noise) kept."""
    labels = np.asarray(labels)
    out = np.full(labels.shape, -1, dtype=np.int64)
    seen = {}
    for i, v in enumerate(labels):
        if v < 0:
            continue
        if v not in seen:
            seen[v] = len(seen)
        out[i] = seen[v]
    return out


def sig10(v):
    """Values to 10 significant digits (a run-to-run stable expectation where the tolerance is far wider)."""
    return np.array([float(f"{t:.10g}") for t in np.ravel(v)])


def x_words(c, x):
    x = np.asarray(x, np.float32)
    c.word("ROWS", x.shape[0]).word("COLS", x.shape[1]).input(x, 0)
    return c


# ---------------------------------------------------------------------------------------------------- with a check


def gen_kmeans():
    fix = fx("cluster", "KMeans", f"{SK} sklearn.cluster.KMeans(n_clusters, init=<array>, n_init=1, max_iter, tol=0,"
             " algorithm='lloyd')", "mojolearn.KMeans(n_clusters, init=<array>, n_init=1, max_iter).fit(X)")
    r = rng("kmeans")
    rows = [("three_blobs_2d", [(0, 0), (6, 0), (0, 7)], 40, 0.8, 300),
            ("four_blobs_5d", [(0,) * 5, (5,) * 5, (-5, 5, 0, 5, -5), (5, -5, 5, -5, 0)], 30, 1.0, 300),
            ("one_cluster", [(1.0, 2.0, 3.0)], 25, 1.0, 300),
            ("large_scale", [(0, 0), (6e4, 0)], 30, 8e3, 300),
            ("two_iterations_cap", [(0, 0), (4, 0), (0, 4)], 30, 1.2, 2)]
    for name, centers, per, spread, max_iter in rows:
        x = blobs(r, centers, per, spread)
        k = len(centers)
        init = f32(x[r.choice(len(x), size=k, replace=False)])
        if name != "two_iterations_cap":
            # one starting center inside each blob (the partition is then the blobs')
            init = f32([x[np.argmin(np.sum((x - np.asarray(cc, float)) ** 2, axis=1))] for cc in centers])
        m = skc.KMeans(n_clusters=k, init=init.astype(np.float64), n_init=1, max_iter=max_iter, tol=0.0,
                       algorithm="lloyd").fit(x.astype(np.float64))
        c = fix.case(name).op("KMEANS_FIT").word("K", k).word("MAX_ITER", max_iter).float("TOL", 0.0).word("METRIC", 0)
        x_words(c, x)
        c.input(init, 0)
        scale = float(np.max(np.abs(x)))
        c.output(m.cluster_centers_, 1, 1e-5, 4e-6 * scale).output(m.labels_.astype(float), 1, 0.0, 0.0)
        c.output([m.inertia_], 1, 1e-4, 0.0)
        c.why("float32 means against scikit-learn's float64 Lloyd from the same starting centers: centers rtol 1e-5 +"
              " 4e-6 max|X|, labels exact (numbered by the starting centers on both sides), inertia rtol 1e-4 (float32"
              " distances, fixed-point sums). n_iter_ is not compared: scikit-learn stops at strict convergence (labels"
              " unchanged) while Mojolearn's documented stop is the centre shift against tol (cuVS's); with tol 0 the"
              " fixed point is the same")
    return fix


def far_from_eps(x, eps):
    d = np.sqrt(np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1))
    return not np.any(np.abs(d - eps) <= 1e-3 * eps)


def gen_dbscan():
    fix = fx("cluster", "DBSCAN", f"{SK} sklearn.cluster.DBSCAN(eps, min_samples, metric='euclidean',"
             " algorithm='brute')", "mojolearn.DBSCAN(eps, min_samples).fit(X)")
    r = rng("dbscan")
    rows = [("three_blobs_noise", [(0, 0), (8, 0), (0, 8)], 30, 0.6, 1.0, 5, 6),
            ("min_samples_one", [(0, 0, 0), (9, 9, 9)], 12, 0.5, 1.2, 1, 0),
            ("all_noise", [(0, 0)], 10, 5.0, 0.05, 3, 0),
            ("dense_eps_large", [(0, 0), (3, 3)], 25, 0.7, 10.0, 4, 0)]
    for name, centers, per, spread, eps, min_samples, n_noise in rows:
        for attempt in range(100):
            x = blobs(r, centers, per, spread)
            if n_noise:
                x = f32(np.concatenate([x, r.uniform(-20, 28, size=(n_noise, x.shape[1]))]))
            if far_from_eps(x.astype(np.float64), eps):
                break
        else:
            raise AssertionError(f"{name}: no draw keeps every pair distance away from eps")
        m = skc.DBSCAN(eps=eps, min_samples=min_samples, algorithm="brute").fit(x.astype(np.float64))
        core = np.zeros(len(x))
        core[m.core_sample_indices_] = 1.0
        c = fix.case(name).op("DBSCAN_FIT").float("EPS", eps).word("MIN_SAMPLES", min_samples).word("METRIC", 0)
        x_words(c, x)
        c.output(canonical(m.labels_).astype(float), 1, 0.0, 0.0).output(core, 1, 0.0, 0.0)
        c.why("labels canonical (each cluster numbered by its first row; noise -1) and the core mask, exact: no pair"
              " distance is within 1e-3 relative of eps, so float32 distances decide every neighbourhood as float64"
              " does, and the blobs leave no border point between two clusters")
    return fix


# ---------------------------------------------------------------------------------------------------- the rest

OWED = "cluster"


def sep_blobs(tag, centers, per, spread):
    return blobs(rng(tag), centers, per, spread)


def gen_agglomerative():
    fix = fx(OWED, "AgglomerativeClustering", f"{SK} sklearn.cluster.AgglomerativeClustering(n_clusters, linkage,"
             " metric='euclidean')", "mojolearn.AgglomerativeClustering(n_clusters, linkage=...).fit(X)")
    x = sep_blobs("agglo", [(0, 0), (7, 0), (0, 7), (7, 7)], 15, 0.7)
    for k, linkage in enumerate(("ward", "complete", "average", "single")):
        m = skc.AgglomerativeClustering(n_clusters=4, linkage=linkage).fit(x.astype(np.float64))
        c = fix.case(linkage).op("AGGLOMERATIVE_FIT").word("K", 4).word("LINKAGE", k)
        x_words(c, x)
        c.output(canonical(m.labels_).astype(float), 1, 0.0, 0.0)
        c.why("separated blobs: every linkage merges within a blob first, so the canonical labels are exact")
    return fix


def gen_gmm():
    fix = fx(OWED, "GaussianMixture", f"{SK} sklearn.mixture.GaussianMixture(n_components, covariance_type,"
             " means_init, tol=1e-8, max_iter=500)", "mojolearn.GaussianMixture(...).fit(X)")
    x = sep_blobs("gmm", [(0, 0), (8, 1), (2, 9)], 60, 1.0)
    means_init = np.array([[0.5, 0.5], [7.5, 1.0], [2.0, 8.5]])
    for k, cov in enumerate(("full", "tied", "diag", "spherical")):
        m = skm.GaussianMixture(n_components=3, covariance_type=cov, means_init=means_init, tol=1e-8,
                                max_iter=500).fit(x.astype(np.float64))
        c = fix.case(cov).op("GMM_FIT").word("K", 3).word("COV", k).float("TOL", 1e-8).word("MAX_ITER", 500)
        x_words(c, x)
        c.input64(means_init, 0)
        # expectations to 10 significant digits: the BLAS of the environment moves EM's last bits between runs, and
        # the tolerances below are five orders wider
        c.output(sig10(m.weights_), 1, 1e-4, 1e-5).output(sig10(m.means_), 1, 1e-4, 1e-4)
        c.output(sig10(m.covariances_), 1, 1e-3, 1e-4)
        c.output(m.predict(x.astype(np.float64)).astype(float), 1, 0.0, 0.0).output(sig10([m.lower_bound_]), 1, 1e-5,
                                                                                      0.0)
        c.why("EM from the given means to tol 1e-8: weights rtol 1e-4, means rtol 1e-4 + 1e-4, covariances rtol 1e-3 +"
              " 1e-4 (float32 data), labels exact (numbered by means_init), the lower bound rtol 1e-5")
    return fix


def gen_meanshift():
    fix = fx(OWED, "MeanShift", f"{SK} sklearn.cluster.MeanShift(bandwidth)", "mojolearn.MeanShift(bandwidth).fit(X)")
    x = sep_blobs("meanshift", [(0, 0), (10, 0), (0, 10)], 30, 0.8)
    for bw in (2.0, 3.0):
        m = skc.MeanShift(bandwidth=bw).fit(x.astype(np.float64))
        order = np.lexsort(m.cluster_centers_.T[::-1])
        c = fix.case(f"bandwidth_{bw}").op("MEANSHIFT_FIT").float("BANDWIDTH", bw)
        x_words(c, x)
        c.output(m.cluster_centers_[order], 1, 1e-4, 1e-3).output(canonical(m.labels_).astype(float), 1, 0.0, 0.0)
        c.why("the modes sorted lexicographically (rtol 1e-4 + 1e-3: the flat kernel's float32 means and the stop at"
              " 1e-3 bandwidth), labels canonical and exact")
    return fix


def gen_optics():
    fix = fx(OWED, "OPTICS", f"{SK} sklearn.cluster.OPTICS(min_samples, max_eps, cluster_method='xi', xi)",
             "mojolearn.OPTICS(min_samples, ...).fit(X)")
    x = sep_blobs("optics", [(0, 0), (6, 0), (0, 6)], 25, 0.5)
    for name, ms, xi in (("defaults", 5, 0.05), ("ms10_xi10", 10, 0.1)):
        m = skc.OPTICS(min_samples=ms, xi=xi).fit(x.astype(np.float64))
        c = fix.case(name).op("OPTICS_FIT").word("MIN_SAMPLES", ms).float("XI", xi)
        x_words(c, x)
        reach = np.where(np.isinf(m.reachability_), np.inf, m.reachability_)
        c.output(m.ordering_.astype(float), 1, 0.0, 0.0).output(reach, 1, 1e-5, 1e-6)
        c.output(m.core_distances_, 1, 1e-5, 1e-6).output(canonical(m.labels_).astype(float), 1, 0.0, 0.0)
        c.why("ordering exact (no tie among separated float32 distances), reachability and core distances rtol 1e-5"
              " (float32 distances), labels canonical exact")
    return fix


def gen_affinity():
    fix = fx(OWED, "AffinityPropagation", f"{SK} sklearn.cluster.AffinityPropagation(damping, preference,"
             " random_state=0)", "mojolearn.AffinityPropagation(damping, preference).fit(X)")
    x = sep_blobs("affinity", [(0, 0), (8, 0), (0, 8)], 12, 0.6)
    for name, damping, pref in (("median_pref", 0.5, None), ("damped_pref", 0.8, -60.0)):
        m = skc.AffinityPropagation(damping=damping, preference=pref, random_state=0).fit(x.astype(np.float64))
        c = fix.case(name).op("AFFINITY_FIT").float("DAMPING", damping).word("HAS_PREF", int(pref is not None))
        c.float("PREFERENCE", pref or 0.0)
        x_words(c, x)
        c.output(np.sort(m.cluster_centers_indices_).astype(float), 1, 0.0, 0.0)
        c.output(canonical(m.labels_).astype(float), 1, 0.0, 0.0)
        c.why("the exemplar rows (sorted) and the canonical labels, exact: separated blobs give one exemplar each")
    return fix


def gen_spectral():
    fix = fx(OWED, "SpectralClustering", f"{SK} sklearn.cluster.SpectralClustering(n_clusters, affinity='rbf', gamma,"
             " random_state=0)", "mojolearn.SpectralClustering(n_clusters, gamma=...).fit(X)")
    x = sep_blobs("spectral", [(0, 0), (6, 0), (3, 6)], 25, 0.6)
    m = skc.SpectralClustering(n_clusters=3, affinity="rbf", gamma=0.5, random_state=0).fit(x.astype(np.float64))
    c = fix.case("rbf_three_blobs").op("SPECTRAL_FIT").word("K", 3).float("GAMMA", 0.5)
    x_words(c, x)
    c.output(canonical(m.labels_).astype(float), 1, 0.0, 0.0)
    c.why("separated blobs: the embedding's k-means partition is the blobs', canonical labels exact")
    return fix


def gen_minibatch():
    fix = fx(OWED, "MiniBatchKMeans", f"{SK} sklearn.cluster.MiniBatchKMeans(n_clusters, init=<array>, batch_size,"
             " max_iter, random_state=0)", "mojolearn.MiniBatchKMeans(...).fit(X)")
    x = sep_blobs("minibatch", [(0, 0), (8, 0), (0, 8)], 50, 0.7)
    init = np.array([[0.2, 0.1], [7.8, 0.2], [0.1, 7.7]])
    m = skc.MiniBatchKMeans(n_clusters=3, init=init, n_init=1, batch_size=32, max_iter=50,
                            random_state=0).fit(x.astype(np.float64))
    c = fix.case("three_blobs").op("MINIBATCH_FIT").word("K", 3).word("BATCH", 32).word("MAX_ITER", 50)
    x_words(c, x)
    c.input64(init, 0)
    c.output(canonical(m.labels_).astype(float), 1, 0.0, 0.0).output(m.cluster_centers_, 1, 0.0, 0.15)
    c.why("labels canonical exact (separated blobs); the centers within 0.15 of scikit-learn's (mini-batch updates"
          " differ by the batches drawn; 0.15 is a fifth of the blob spread)")
    return fix


def gen_bisecting():
    fix = fx(OWED, "BisectingKMeans", f"{SK} sklearn.cluster.BisectingKMeans(n_clusters, random_state=0)",
             "mojolearn.BisectingKMeans(n_clusters).fit(X)")
    x = sep_blobs("bisecting", [(0, 0), (10, 0), (0, 10), (10, 10)], 25, 0.6)
    m = skc.BisectingKMeans(n_clusters=4, random_state=0).fit(x.astype(np.float64))
    order = np.lexsort(m.cluster_centers_.T[::-1])
    c = fix.case("four_blobs").op("BISECTING_FIT").word("K", 4)
    x_words(c, x)
    c.output(canonical(m.labels_).astype(float), 1, 0.0, 0.0).output(m.cluster_centers_[order], 1, 1e-5, 1e-4)
    c.why("separated blobs: labels canonical exact, the centers (sorted) are the blobs' means within rtol 1e-5 + 1e-4")
    return fix


def gen_bgmm():
    fix = fx(OWED, "BayesianGaussianMixture", f"{SK} sklearn.mixture.BayesianGaussianMixture(n_components,"
             " weight_concentration_prior_type, random_state=0, max_iter=1000)", "mojolearn.BayesianGaussianMixture(...)")
    x = sep_blobs("bgmm", [(0, 0), (9, 0), (0, 9)], 60, 0.8)
    m = skm.BayesianGaussianMixture(n_components=3, random_state=0, max_iter=1000, tol=1e-8).fit(x.astype(np.float64))
    c = fix.case("three_blobs").op("BGMM_FIT").word("K", 3)
    x_words(c, x)
    order = np.lexsort(m.means_.T[::-1])
    c.output(canonical(m.predict(x.astype(np.float64))).astype(float), 1, 0.0, 0.0)
    c.output(m.means_[order], 1, 1e-3, 1e-2)
    c.why("separated blobs: labels canonical exact; the posterior means (sorted) within rtol 1e-3 + 1e-2 (the prior's"
          " pull is the same formula; float32 data)")
    return fix


def gen_hdbscan():
    # lane sfix-geo: THE ONE CONVENTION THAT DIFFERS. Mojolearn's min_samples is cuML's and the hdbscan library's: the
    # core distance is the distance to the min_samples-th neighbour NOT counting the point itself (cuML runner.h:68-80
    # "min_samples + 1 ... consistent with scikit-learn-contrib", hdbscan/impl/runner.mojo `effective_min_samples`; the
    # public docstring's core_distances_, bindings/mojolearn/hdbscan.py:139-141). scikit-learn's min_samples COUNTS the
    # point itself (sklearn/cluster/_hdbscan/_reachability.pyx `farther_neighbor_idx = min_samples - 1` over a row whose
    # smallest entry is the point's own 0; the tree algorithms query k=min_samples neighbours, self included). So the
    # same model is scikit-learn's min_samples = ours + 1 (None: min_cluster_size + 1); min_cluster_size and every other
    # setting mean the same. Before, ours and scikit-learn's were given the same number: every lambda, so every
    # probability, came from a core distance one neighbour apart (75 + 60 cells outside the tolerance).
    fix = fx(OWED, "HDBSCAN", f"{SK} sklearn.cluster.HDBSCAN(min_cluster_size, min_samples=(min_samples or "
             "min_cluster_size) + 1)", "mojolearn.HDBSCAN(min_cluster_size, min_samples).fit(X)")
    r = rng("hdbscan")
    x = blobs(r, [(0, 0), (10, 0), (0, 10)], 30, 0.7)
    x = f32(np.concatenate([x, [[30.0, 30.0], [-25.0, 20.0]]]))
    for mcs, ms in ((5, None), (10, 5)):
        m = skc.HDBSCAN(min_cluster_size=mcs, min_samples=(ms or mcs) + 1).fit(x.astype(np.float64))
        c = fix.case(f"mcs{mcs}_ms{ms}").op("HDBSCAN_FIT").word("MIN_CLUSTER_SIZE", mcs).word("MIN_SAMPLES", ms or -1)
        x_words(c, x)
        c.output(canonical(m.labels_).astype(float), 1, 0.0, 0.0).output(m.probabilities_, 1, 1e-4, 1e-5)
        c.why("labels canonical exact (two far outliers are noise), probabilities rtol 1e-4 (float32 core distances)")
    return fix


def gen_louvain():
    fix = fx(OWED, "Louvain", f"networkx {nx.__version__} networkx.community.louvain_communities(G, weight, resolution,"
             " seed=0) and modularity", "mojolearn.Louvain(resolution).fit(adjacency)")
    rows = [("two_cliques", 2, 8, 0.05, 1.0), ("four_groups", 4, 10, 0.08, 1.0), ("resolution_low", 4, 10, 0.08, 0.3)]
    for name, groups, size, p_out, res in rows:
        r = rng("louvain" + name)
        n = groups * size
        a = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                same = i // size == j // size
                if r.random() < (0.9 if same else p_out):
                    a[i, j] = a[j, i] = 1.0
        g = nx.from_numpy_array(a)
        comms = nx.community.louvain_communities(g, weight="weight", resolution=res, seed=0)
        labels = np.zeros(n)
        for k, cm in enumerate(comms):
            for v in cm:
                labels[v] = k
        mod = nx.community.modularity(g, comms, weight="weight", resolution=res)
        c = fix.case(name).op("LOUVAIN_FIT").word("N", n).float("RESOLUTION", res).input(a, 0)
        c.output(canonical(labels).astype(float), 1, 0.0, 0.0).output([mod], 1, 1e-5, 1e-6)
        c.why("planted groups far denser inside than between: the partition is unique, canonical labels exact;"
              " modularity rtol 1e-5 (Mojolearn sums it in float32)")
    return fix


BUILDERS = [gen_kmeans, gen_dbscan, gen_agglomerative, gen_gmm, gen_meanshift, gen_optics, gen_affinity,
            gen_spectral, gen_minibatch, gen_bisecting, gen_bgmm, gen_hdbscan, gen_louvain]


def build(unit):
    # one BLAS thread per unit: a threaded BLAS reduction moves the last bit of EM's sums between runs, and the
    # pinned file must not move (the units themselves run across the cores)
    from threadpoolctl import threadpool_limits
    with warnings.catch_warnings(), threadpool_limits(1):
        warnings.simplefilter("ignore")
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
    differ = 0
    differ += write_family("cluster", fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
