#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the trees family (lane oracle-G2b, 2026-12-04): `DecisionTreeClassifier`,
`DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor` against scikit-learn.

    python3 -I tools/oracle/gen_trees.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/trees/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

What can be compared exactly. Mojolearn's trees are cuML's builder: split candidates are per-feature quantiles of at
most `n_bins` (128) values, a row goes left when x <= the candidate (a data value). scikit-learn's CART tries every
midpoint between consecutive distinct values. On fewer than 128 rows every distinct value is a candidate, so both
search the same partitions; where the best partition of every node is unique by a clear margin, both grow the same
tree and give the same leaf values (class fractions, weighted; or means). The generator grows each tree a second
time with a float64 CART written here (`_cart`), asserts it agrees with scikit-learn, and redraws the data until
every node's best gain beats the second best partition by 0.1 % (the float32 gains then pick the same split).
Predictions are compared at the training rows and at rows whose every coordinate is some training value of that
feature and falls, at every node of its path, outside the open gap between the node's two sides (there a midpoint
and a data-value threshold put the point on the same side). A forest with
bootstrap=False and every feature (scikit-learn max_features=None) grows the same tree n_estimators times, so it
is compared to scikit-learn's RandomForest* with the same settings (its trees are the same CART).

The fixture's words (checks/native_tests/oracle_trees.mojo):
- op TREE_FIT: CLASSIFIER, N, D, K (classes; 0 for a regressor), DEPTH (0: None), CRIT (RF_* codes: 0 gini,
  1 entropy, 2 squared_error), TREES (n_estimators; 1 with FOREST 0 is a DecisionTree*), FOREST, WEIGHTED, GROVES
  (predict on the RESIDENT route), NT; inputs X (N x D), y (class codes or targets), sample weights (one zero word
  when unweighted), the query rows (NT x D); output predict_proba (NT x K) or predict (NT).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "trees"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_trees.py --write"


def _impurity(y, w, crit, k):
    W = w.sum()
    if crit == 2:
        m = (w * y).sum() / W
        return (w * (y - m) ** 2).sum() / W
    p = np.array([w[y == c].sum() for c in range(k)]) / W
    if crit == 0:
        return 1.0 - (p * p).sum()
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def _leaf(y, w, crit, k):
    if crit == 2:
        return np.array([(w * y).sum() / w.sum()])
    return np.array([w[y == c].sum() for c in range(k)]) / w.sum()


def _cart(X, y, w, crit, k, depth, max_depth, margins):
    """A float64 CART over every distinct-value partition; returns a nested node and records each split's margin."""
    imp = _impurity(y, w, crit, k)
    if len(y) < 2 or imp <= 1e-15 or (max_depth and depth >= max_depth):
        return ("leaf", _leaf(y, w, crit, k))
    W = w.sum()
    gains = []
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        for v in vals[:-1]:
            left = X[:, j] <= v
            g = imp - (w[left].sum() / W) * _impurity(y[left], w[left], crit, k) \
                - (w[~left].sum() / W) * _impurity(y[~left], w[~left], crit, k)
            gains.append((g, j, v))
    if not gains:
        return ("leaf", _leaf(y, w, crit, k))
    gains.sort(key=lambda t: -t[0])
    g, j, v = gains[0]
    if g <= 0:
        return ("leaf", _leaf(y, w, crit, k))
    second = gains[1][0] if len(gains) > 1 else -np.inf
    margins.append((g - second) / g)
    margins.append(g / imp)
    left = X[:, j] <= v
    hi = X[~left, j].min()
    return ("split", j, v, hi, _cart(X[left], y[left], w[left], crit, k, depth + 1, max_depth, margins),
            _cart(X[~left], y[~left], w[~left], crit, k, depth + 1, max_depth, margins))


def _walk(node, x):
    """The leaf of x, or None when a coordinate falls strictly between a node's two sides' values (a midpoint and
    a data-value threshold may then disagree)."""
    while node[0] == "split":
        v = x[node[1]]
        if node[2] < v < node[3]:
            return None
        node = node[4] if v <= node[2] else node[5]
    return node[1]


CASES = {
    "DecisionTreeClassifier": [("gini_depth3", 3, 0, 0), ("entropy_depth2", 2, 1, 0), ("gini_weighted_depth3", 3, 0, 1)],
    "DecisionTreeRegressor": [("squared_depth3", 3, 2, 0), ("squared_weighted_depth3", 3, 2, 1)],
    "RandomForestClassifier": [("three_trees_no_bootstrap_depth3", 3, 0, 0), ("groves_route_depth3", 3, 0, 0)],
    "RandomForestRegressor": [("three_trees_no_bootstrap_depth3", 3, 2, 0), ("groves_route_depth3", 3, 2, 0)],
}


def gen(cls):
    import sklearn
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    classifier = cls.endswith("Classifier")
    forest = cls.startswith("RandomForest")
    fix = Fixture(FAMILY, "mojolearn." + cls,
                  "scikit-learn %s sklearn.%s.%s (%s), cross-checked against a float64 CART over every distinct-value"
                  " partition" % (sklearn.__version__, "ensemble" if forest else "tree", cls,
                                  "bootstrap=False, max_features=None, n_estimators=3" if forest else
                                  "splitter='best', max_features=None"),
                  "mojolearn.%s(%s).fit(X, y[, sample_weight]).%s(Xq)" % (
                      cls, "n_estimators=3, bootstrap=False, max_features=None, max_depth=..." if forest else
                      "criterion=..., max_depth=...", "predict_proba" if classifier else "predict"), REGEN)
    r = np.random.default_rng([SEED, sum(map(ord, cls))])
    for name, depth, crit, weighted in CASES[cls]:
        n, d, k, nq = 48, 4, (3 if classifier else 0), 16
        for attempt in range(500):
            X = f32(r.uniform(0, 10, (n, d)))
            if any(len(np.unique(X[:, j])) < n for j in range(d)):
                continue
            if classifier:
                score = X[:, 0] - 0.7 * X[:, 1] + 0.4 * X[:, 2] + r.normal(0, 1.5, n)
                y = np.digitize(score, np.quantile(score, [1 / 3, 2 / 3])).astype(np.float64)
            else:
                y = f32(np.sin(X[:, 0]) * 3 + X[:, 1] - 0.5 * X[:, 2] + r.normal(0, 0.3, n))
            w = f32(r.integers(1, 4, n)) if weighted else np.ones(n)
            margins = []
            tree = _cart(X, y, w, crit, k, 0, depth, margins)
            if margins and min(margins) < 1e-3:
                continue
            break
        else:
            raise RuntimeError(f"{cls} {name}: no draw with a clear margin")
        mixed = []
        while len(mixed) < nq // 2:
            q = np.array([X[r.integers(0, n), j] for j in range(d)])
            if _walk(tree, q) is not None:
                mixed.append(q)
        Q = np.vstack([X[r.choice(n, nq // 2, replace=False)], np.array(mixed)])
        crit_name = ["gini", "entropy", "squared_error"][crit]
        if forest:
            Est = RandomForestClassifier if classifier else RandomForestRegressor
            est = Est(n_estimators=3, criterion=crit_name, max_depth=depth or None, bootstrap=False, max_features=None,
                      random_state=0)
        else:
            Est = DecisionTreeClassifier if classifier else DecisionTreeRegressor
            est = Est(criterion=crit_name, max_depth=depth or None, random_state=0)
        est.fit(X, y.astype(int) if classifier else y, sample_weight=w if weighted else None)
        want = est.predict_proba(Q) if classifier else est.predict(Q)
        ours = np.array([_walk(tree, q) for q in Q])
        ours = ours if classifier else ours[:, 0]
        assert np.allclose(ours, want, rtol=1e-12, atol=1e-12), (cls, name)
        c = fix.case(name).op("TREE_FIT").word("CLASSIFIER", int(classifier)).word("N", n).word("D", d).word("K", k)
        c.word("DEPTH", depth).word("CRIT", crit).word("TREES", 3 if forest else 1).word("FOREST", int(forest))
        c.word("WEIGHTED", weighted).word("GROVES", int(name.startswith("groves"))).word("NT", nq)
        c.items(nq).input(X, 0).input(y, 0).input(w if weighted else np.zeros(1), 0).input(Q, 0)
        if classifier:
            c.output(want, k, 2e-6, 2e-7)
            c.why("the same tree (every node's best partition clear by %.1e relative of its gain); a leaf's class"
                  " fractions are float32 quotients (and a forest's mean of equal vectors): within 2e-6" %
                  min(margins))
        else:
            c.output(want, 1, 2e-6, 2e-6 * float(np.max(np.abs(y))))
            c.why("the same tree (every node's best partition clear by %.1e relative of its gain); a leaf's mean is a"
                  " float32 sum and quotient: within 2e-6 relative plus 2e-6 max|y|" % min(margins))
    return fix


def build(cls):
    return gen(cls)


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
        fixtures = list(pool.map(build, list(CASES)))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
