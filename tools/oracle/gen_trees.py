#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the trees family (lane oracle-G2b, 2026-12-04): `DecisionTreeClassifier`,
`DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`,
`ExtraTreesRegressor` and `IsolationForest` against scikit-learn.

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
- op MULTI_FIT (lane trees-multioutput, 2026-12-09; DecisionTreeClassifier and RandomForestClassifier): a y of two
  outputs (two and three classes), the tree cross-checked with `_cart_multi` (the node's impurity the mean over the
  outputs, scikit-learn's multi-output criterion); words CLASSIFIER, N, D, NO, DEPTH, CRIT, TREES, FOREST, WEIGHTED,
  NT; inputs X, Y (N x NO codes), sample weights, the class counts (NO), the query rows; output predict_proba, every
  output's array side by side (`gen_multi`).
- op MULTI_REG_FIT (lane trees-multi2, 2026-12-09; DecisionTreeRegressor and RandomForestRegressor): a y of two
  targets of very different scales, the tree cross-checked with `_cart_multi_reg` (the mean of the outputs'
  variances); words N, D, NO, DEPTH, TREES, FOREST, WEIGHTED, NT; inputs X, Y (N x NO targets), sample weights, the
  query rows; output predict (NT x NO) (`gen_multi_reg`).

ExtraTrees and IsolationForest draw their thresholds at random, so only data whose every random choice leads to the
same partition is compared: one feature takes exactly two values (two clusters) and the other features are
constant (sklearn's splitter, and Mojolearn's rescue loop, redraw a constant feature). Any threshold strictly
between the two values separates the clusters and the clusters cannot be split further, so every tree is the same
whatever the seed: ExtraTrees* predict each cluster's class fractions or mean (queries at the two values and outside
them), and IsolationForest (max_samples = n, every row) gives a cluster of size m the path 1 + c(m), the score
-2^(-(1 + c(m)) / c(n)) (one point at the far value: c(1) = 0; constant data: one leaf, -0.5).
- op ET_FIT: CLASSIFIER, N, D, K, TREES, NT; inputs X, y (float32 class codes or targets), query rows; output
  predict_proba or predict.
- op IF_RUN: N, D, TREES, WANT (0 score_samples, 1 decision_function, 2 predict), NT; inputs X, query rows; output.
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


def _impurity_multi(Y, w, crit, ks):
    """A multi-output node's impurity: the mean over the outputs of each output's (scikit-learn's
    ClassificationCriterion.node_impurity, which sums over n_outputs and divides by it)."""
    return float(np.mean([_impurity(Y[:, o], w, crit, ks[o]) for o in range(Y.shape[1])]))


def _cart_multi(X, Y, w, crit, ks, depth, max_depth, margins):
    """`_cart` for a y of several outputs: the mean impurity, a leaf of every output's class fractions in turn."""
    imp = _impurity_multi(Y, w, crit, ks)
    leaf = ("leaf", np.concatenate([_leaf(Y[:, o], w, crit, ks[o]) for o in range(Y.shape[1])]))
    if len(Y) < 2 or imp <= 1e-15 or (max_depth and depth >= max_depth):
        return leaf
    W = w.sum()
    gains = []
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        for v in vals[:-1]:
            left = X[:, j] <= v
            g = imp - (w[left].sum() / W) * _impurity_multi(Y[left], w[left], crit, ks) \
                - (w[~left].sum() / W) * _impurity_multi(Y[~left], w[~left], crit, ks)
            gains.append((g, j, v))
    if not gains:
        return leaf
    gains.sort(key=lambda t: -t[0])
    g, j, v = gains[0]
    if g <= 0:
        return leaf
    second = gains[1][0] if len(gains) > 1 else -np.inf
    margins.append((g - second) / g)
    margins.append(g / imp)
    left = X[:, j] <= v
    hi = X[~left, j].min()
    return ("split", j, v, hi, _cart_multi(X[left], Y[left], w[left], crit, ks, depth + 1, max_depth, margins),
            _cart_multi(X[~left], Y[~left], w[~left], crit, ks, depth + 1, max_depth, margins))


#: lane trees-multioutput (2026-12-09): the multi-output classifier cases (op MULTI_FIT): y of two outputs, output 0
#: two classes and output 1 three (different class sets), each fixture's tree cross-checked with `_cart_multi`.
#: (name, depth, crit, weighted)
MULTI_CASES = {
    "DecisionTreeClassifier": [("two_outputs_gini_depth3", 3, 0, 0), ("two_outputs_entropy_depth2", 2, 1, 0),
                               ("two_outputs_gini_weighted_depth3", 3, 0, 1)],
    "RandomForestClassifier": [("two_outputs_three_trees_no_bootstrap_depth3", 3, 0, 0)],
}


def gen_multi(cls, fix, r):
    """The MULTI_FIT cases of `cls` (lane trees-multioutput), added to its endpoint's fixture. Words: CLASSIFIER 1, N,
    D, NO (outputs), DEPTH, CRIT, TREES, FOREST, WEIGHTED, NT; inputs X (N x D), Y (N x NO codes, row-major), the
    sample weights (one zero word when unweighted), the class counts (NO), the query rows (NT x D); output
    predict_proba, every output's (NT x k_o) array side by side (scikit-learn's list, hstacked: the core's
    multi-output layout)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    forest = cls.startswith("RandomForest")
    ks = [2, 3]
    for name, depth, crit, weighted in MULTI_CASES.get(cls, []):
        n, d, nq = 48, 4, 16
        for attempt in range(500):
            X = f32(r.uniform(0, 10, (n, d)))
            if any(len(np.unique(X[:, j])) < n for j in range(d)):
                continue
            s0 = X[:, 0] - 0.6 * X[:, 1] + r.normal(0, 1.0, n)
            s1 = X[:, 2] + 0.5 * X[:, 3] + r.normal(0, 1.0, n)
            y0 = (s0 > np.median(s0)).astype(np.float64)
            y1 = np.digitize(s1, np.quantile(s1, [1 / 3, 2 / 3])).astype(np.float64)
            Y = np.column_stack([y0, y1])
            if any(len(np.unique(Y[:, o])) != ks[o] for o in range(2)):
                continue
            w = f32(r.integers(1, 4, n)) if weighted else np.ones(n)
            margins = []
            tree = _cart_multi(X, Y, w, crit, ks, 0, depth, margins)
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
        crit_name = ["gini", "entropy"][crit]
        if forest:
            est = RandomForestClassifier(n_estimators=3, criterion=crit_name, max_depth=depth or None, bootstrap=False,
                                         max_features=None, random_state=0)
        else:
            est = DecisionTreeClassifier(criterion=crit_name, max_depth=depth or None, random_state=0)
        est.fit(X, Y.astype(int), sample_weight=w if weighted else None)
        want = np.hstack(est.predict_proba(Q))
        ours = np.array([_walk(tree, q) for q in Q])
        assert np.allclose(ours, want, rtol=1e-12, atol=1e-12), (cls, name)
        c = fix.case(name).op("MULTI_FIT").word("CLASSIFIER", 1).word("N", n).word("D", d).word("NO", 2)
        c.word("DEPTH", depth).word("CRIT", crit).word("TREES", 3 if forest else 1).word("FOREST", int(forest))
        c.word("WEIGHTED", weighted).word("NT", nq)
        c.items(nq).input(X, 0).input(Y, 0).input(w if weighted else np.zeros(1), 0)
        c.input(np.array(ks, dtype=np.float64), 0).input(Q, 0)
        c.output(want, sum(ks), 2e-6, 2e-7)
        c.why("the same tree (every node's best partition by the mean of the two outputs' impurity decrease clear by"
              " %.1e relative of its gain); each output's leaf class fractions are float32 quotients: within 2e-6"
              % min(margins))


#: lane trees-multi2 (2026-12-09): the multi-output REGRESSOR cases (op MULTI_REG_FIT): y of two targets of very
#: different scales (output 1 about a thousand times output 0: each output's own fixed-point scale is what keeps
#: output 0's resolution), each fixture's tree cross-checked with `_cart_multi_reg`. (name, depth, weighted)
MULTI_REG_CASES = {
    "DecisionTreeRegressor": [("two_targets_squared_depth3", 3, 0), ("two_targets_squared_weighted_depth3", 3, 1)],
    "RandomForestRegressor": [("two_targets_three_trees_no_bootstrap_depth3", 3, 0)],
}


def _impurity_multi_reg(Y, w):
    """A multi-output regression node's impurity: the mean over the outputs of each output's weighted variance
    (scikit-learn's MSE.node_impurity: the sum over n_outputs divided by it)."""
    return float(np.mean([_impurity(Y[:, o], w, 2, 0) for o in range(Y.shape[1])]))


def _cart_multi_reg(X, Y, w, depth, max_depth, margins):
    """`_cart` for a y of several targets: the mean variance, a leaf of every output's weighted mean in turn."""
    imp = _impurity_multi_reg(Y, w)
    leaf = ("leaf", np.array([(w * Y[:, o]).sum() / w.sum() for o in range(Y.shape[1])]))
    if len(Y) < 2 or imp <= 1e-15 or (max_depth and depth >= max_depth):
        return leaf
    W = w.sum()
    gains = []
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        for v in vals[:-1]:
            left = X[:, j] <= v
            g = imp - (w[left].sum() / W) * _impurity_multi_reg(Y[left], w[left]) \
                - (w[~left].sum() / W) * _impurity_multi_reg(Y[~left], w[~left])
            gains.append((g, j, v))
    if not gains:
        return leaf
    gains.sort(key=lambda t: -t[0])
    g, j, v = gains[0]
    if g <= 0:
        return leaf
    second = gains[1][0] if len(gains) > 1 else -np.inf
    margins.append((g - second) / g)
    margins.append(g / imp)
    left = X[:, j] <= v
    hi = X[~left, j].min()
    return ("split", j, v, hi, _cart_multi_reg(X[left], Y[left], w[left], depth + 1, max_depth, margins),
            _cart_multi_reg(X[~left], Y[~left], w[~left], depth + 1, max_depth, margins))


def gen_multi_reg(cls, fix, r):
    """The MULTI_REG_FIT cases of `cls` (lane trees-multi2), added to its endpoint's fixture. Words: N, D, NO
    (targets), DEPTH, TREES, FOREST, WEIGHTED, NT; inputs X (N x D), Y (N x NO targets, row-major), the sample
    weights (one zero word when unweighted), the query rows (NT x D); output predict (NT x NO)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor
    forest = cls.startswith("RandomForest")
    for name, depth, weighted in MULTI_REG_CASES.get(cls, []):
        n, d, nq = 48, 4, 16
        for attempt in range(500):
            X = f32(r.uniform(0, 10, (n, d)))
            if any(len(np.unique(X[:, j])) < n for j in range(d)):
                continue
            y0 = f32(0.1 * np.sin(X[:, 0]) + 0.05 * X[:, 1] + r.normal(0, 0.02, n))
            y1 = f32(300.0 * X[:, 2] - 120.0 * X[:, 3] + r.normal(0, 40.0, n))
            Y = np.column_stack([y0, y1])
            w = f32(r.integers(1, 4, n)) if weighted else np.ones(n)
            margins = []
            tree = _cart_multi_reg(X, Y, w, 0, depth, margins)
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
        if forest:
            est = RandomForestRegressor(n_estimators=3, criterion="squared_error", max_depth=depth or None,
                                        bootstrap=False, max_features=None, random_state=0)
        else:
            est = DecisionTreeRegressor(criterion="squared_error", max_depth=depth or None, random_state=0)
        est.fit(X, Y, sample_weight=w if weighted else None)
        want = est.predict(Q)
        ours = np.array([_walk(tree, q) for q in Q])
        assert np.allclose(ours, want, rtol=1e-12, atol=1e-9), (cls, name)
        c = fix.case(name).op("MULTI_REG_FIT").word("N", n).word("D", d).word("NO", 2)
        c.word("DEPTH", depth).word("TREES", 3 if forest else 1).word("FOREST", int(forest))
        c.word("WEIGHTED", weighted).word("NT", nq)
        c.items(nq).input(X, 0).input(Y, 0).input(w if weighted else np.zeros(1), 0).input(Q, 0)
        c.output(want, 2, 2e-6, 2e-6 * float(np.max(np.abs(Y))))
        c.why("the same tree (every node's best partition by the mean of the two targets' variance decrease clear by"
              " %.1e relative of its gain); each output's leaf mean is a float32 fixed-point sum over its own scale"
              " and a quotient: within 2e-6 relative plus 2e-6 max|y|" % min(margins))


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
    gen_multi(cls, fix, np.random.default_rng([SEED, sum(map(ord, cls)), 2]))
    gen_multi_reg(cls, fix, np.random.default_rng([SEED, sum(map(ord, cls)), 3]))
    return fix


def _clusters(r, n, d, lo_count):
    x0 = np.where(np.arange(n) < lo_count, 0.0, 10.0)
    X = np.column_stack([x0] + [np.full(n, 1.0 + 2.0 * j) for j in range(1, d)])
    return f32(X[r.permutation(n)])


def gen_extratrees(cls):
    import sklearn
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    classifier = cls.endswith("Classifier")
    fix = Fixture(FAMILY, "mojolearn." + cls,
                  "scikit-learn %s sklearn.ensemble.%s(n_estimators=5, random_state=0) on two-cluster data whose every"
                  " random threshold gives the same partition (see the generator's docstring)" % (sklearn.__version__,
                                                                                                   cls),
                  "mojolearn.%s(n_estimators=5).fit(X, y).%s(Xq)" % (cls, "predict_proba" if classifier else
                                                                     "predict"), REGEN)
    r = np.random.default_rng([SEED, sum(map(ord, cls))])
    for name, n, d, lo_count in [("two_clusters_one_feature", 20, 1, 12), ("two_clusters_constant_features", 30, 3, 9)]:
        X = _clusters(r, n, d, lo_count)
        if classifier:
            y = f32(r.integers(0, 3, n))
            est = ExtraTreesClassifier(n_estimators=5, random_state=0).fit(X, y.astype(int))
            k = len(np.unique(y))
        else:
            y = f32(np.where(X[:, 0] > 5, 4.0, -1.0) + r.normal(0, 0.5, n))
            est = ExtraTreesRegressor(n_estimators=5, random_state=0).fit(X, y)
            k = 0
        Q = f32(np.array([X[0], X[1], X[-1]] + [np.concatenate([[v], X[0, 1:]]) for v in (-3.0, 20.0, 0.0, 10.0)]))
        want = est.predict_proba(Q) if classifier else est.predict(Q)
        c = fix.case(name).op("ET_FIT").word("CLASSIFIER", int(classifier)).word("N", n).word("D", d).word("K", k)
        c.word("TREES", 5).word("NT", len(Q)).items(len(Q)).input(X, 0).input(y, 0).input(Q, 0)
        c.output(want, max(k, 1), 2e-6, 2e-6 * float(np.max(np.abs(y))) if not classifier else 2e-7)
        c.why("every tree is the same two-leaf tree whatever its draws: float32 class fractions or means, and the"
              " mean of five equal trees: within 2e-6 relative")
    return fix


def gen_iforest():
    import sklearn
    from sklearn.ensemble import IsolationForest
    fix = Fixture(FAMILY, "mojolearn.IsolationForest",
                  "scikit-learn %s sklearn.ensemble.IsolationForest(n_estimators=8, max_samples=n, random_state=0) on"
                  " data whose every random split gives the same tree (see the generator's docstring)" %
                  sklearn.__version__,
                  "mojolearn.IsolationForest(n_estimators=8, max_samples=n).fit(X).score_samples / decision_function"
                  " / predict(Xq)", REGEN)
    r = np.random.default_rng([SEED, 7])
    for name, n, d, lo_count in [("two_clusters", 16, 1, 10), ("two_clusters_constant_feature", 16, 2, 5),
                                 ("one_far_point", 12, 1, 11), ("constant_data", 8, 2, 8)]:
        X = _clusters(r, n, d, lo_count)
        Q = f32(np.array([X[0]] + [np.concatenate([[v], X[0, 1:]]) for v in (0.0, 10.0, -3.0, 20.0)]))
        est = IsolationForest(n_estimators=8, max_samples=n, random_state=0).fit(X)
        for want_code, label, fn in [(0, "score_samples", est.score_samples), (1, "decision_function",
                                                                               est.decision_function),
                                     (2, "predict", est.predict)]:
            want = fn(Q).astype(np.float64)
            if label == "predict":
                # scikit-learn's rule: decision_function < 0 is an outlier (-1), else an inlier (1). A query whose
                # decision is zero up to float64 rounding is a tie the rule decides as an inlier: on constant data
                # every tree is one leaf, the expected depth is c(n) exactly and the decision exactly 0, but
                # scikit-learn sums the n_estimators equal path lengths (26.370013023309532) against their product
                # (26.37001302330954) and reads -1.1e-16, so its predict says -1 (oracle-1, 2026-12-05). The tie
                # takes the rule's answer at the exact value; every other query keeps scikit-learn's own predict.
                dec = est.decision_function(Q)
                want = np.where(np.abs(dec) <= 1e-12, 1.0, want)
            c = fix.case(name + "_" + label).op("IF_RUN").word("N", n).word("D", d).word("TREES", 8)
            c.word("WANT", want_code).word("NT", len(Q)).items(len(Q)).input(X, 0).input(Q, 0)
            c.output(want, 1, 1e-6, 1e-6)
            c.why("every tree is the same: path 1 + c(m) at a cluster of m points (c(n) = 2 (ln(n - 1) + gamma) -"
                  " 2 (n - 1) / n, c(2) = 1, c(1) = 0), score 2^(-E h / c(n)) in float32 against float64, offset_ -0.5"
                  " ('auto'): within 1e-6; predict exact")
    return fix


def build(cls):
    if cls == "IsolationForest":
        return gen_iforest()
    if cls.startswith("ExtraTrees"):
        return gen_extratrees(cls)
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
        fixtures = list(pool.map(build, list(CASES) + ["ExtraTreesClassifier", "ExtraTreesRegressor",
                                                                "IsolationForest"]))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
