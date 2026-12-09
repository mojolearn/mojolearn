# SPDX-License-Identifier: Apache-2.0
"""rank_genes_groups at the Python API boundary (audit parity-tests E, chunk 1, 2026-12-09; from e8b04101e1^
bindings/mojolearn/tests/test_rank_genes_groups.py): the input forms (dense, CSR buffers on a plain object; no SciPy),
the refusals, the result layout and dtypes, the default method, label order, Scanpy's groups / n_genes / rankby_abs /
pts, 't-test_overestim_var' and the logreg path.

The statistics against Scanpy's formulas (Wilcoxon with average ranks and the tie correction, Welch's t-test,
Benjamini-Hochberg and Bonferroni, the log fold change) are the native hand-worked cases of
checks/native_tests/x_prep_markers_check.mojo; the old file's NumPy oracles are not repeated here. Every expectation
below is an invariant (an order, equal words, equal results of two routes, a refusal) or a literal worked by hand.

PARALLEL PLAN: every test is independent; pytest -n <cores> spreads them.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

STAT_KEYS = ("names", "scores", "pvals", "pvals_adj", "logfoldchanges")


def _data(n=240, d=7, k=3, seed=0):
    """The old test's input draw (an input, never an expected value)."""
    rng = np.random.default_rng(seed)
    g = np.arange(n) % k
    lam = 0.5 + 0.8 * (g[:, None] == (np.arange(d)[None, :] % k))
    x = np.log1p(rng.poisson(lam * 2.0)).astype(np.float32)
    return x, g


def _by_gene(res, key):
    """A result block back in the input's gene order (rows are sorted by score, `names` beside): indexing only."""
    names = np.asarray(res["names"])
    vals = np.asarray(res[key])
    out = np.empty_like(vals)
    for j in range(vals.shape[0]):
        out[j, names[j]] = vals[j]
    return out


def _sorted_by(names_row, key_row):
    """True when names_row lists every gene once, by key descending, a tie by the lower gene index."""
    names_row = [int(v) for v in names_row]
    if sorted(names_row) != list(range(len(key_row))):
        return False
    for a, b in zip(names_row, names_row[1:]):
        if key_row[a] < key_row[b] or (key_row[a] == key_row[b] and a > b):
            return False
    return True


class _Csr:
    """CSR buffers as plain attributes (what the call reads), built by indexing."""

    def __init__(self, x, fmt="csr"):
        nz = x != 0
        self.indptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32)
        self.indices = np.nonzero(nz)[1].astype(np.int32)
        self.data = x[nz].astype(np.float32)
        self.shape = x.shape
        self.format = fmt


def test_result_layout_and_groups():
    x, g = _data()
    res = ml.rank_genes_groups(x, g)
    assert set(res) == {"groups", "names", "scores", "pvals", "pvals_adj", "logfoldchanges"}
    names = np.asarray(res["names"])
    assert names.dtype == np.int32 and names.shape == (3, 7)
    by_gene = _by_gene(res, "scores")
    for j in range(3):
        assert _sorted_by(names[j], by_gene[j])
    assert list(res["groups"]) == [0, 1, 2]
    for key in ("scores", "pvals", "pvals_adj", "logfoldchanges"):
        assert np.asarray(res[key]).shape == (3, 7)
        assert np.asarray(res[key]).dtype == (np.float64 if key.startswith("pvals") else np.float32)
    ref = ml.rank_genes_groups(x, g, reference=1)
    assert list(ref["groups"]) == [0, 2]
    assert np.asarray(ref["scores"]).shape == (2, 7)


def test_default_method_is_scanpys_t_test():
    x, g = _data()
    default = ml.rank_genes_groups(x, g)
    tt = ml.rank_genes_groups(x, g, method="t-test")
    for key in STAT_KEYS:
        assert np.asarray(default[key]).tobytes() == np.asarray(tt[key]).tobytes()


def test_string_labels_are_sorted_groups():
    x, g = _data()
    labels = np.array(["b", "c", "a"])[g]
    assert list(ml.rank_genes_groups(x, labels)["groups"]) == ["a", "b", "c"]


def test_csr_equals_dense():
    x, g = _data()
    x[x < 0.8] = 0
    dense = ml.rank_genes_groups(x, g)
    csr = ml.rank_genes_groups(_Csr(x), g)
    for key in STAT_KEYS:
        assert np.asarray(dense[key]).tobytes() == np.asarray(csr[key]).tobytes()


def test_other_sparse_format_refused():
    x, g = _data()
    with pytest.raises(ValueError, match="CSR"):
        ml.rank_genes_groups(_Csr(x, "csc"), g)


def test_refusals():
    x, g = _data()
    for kwargs in (dict(method="logistic"), dict(corr_method="holm"), dict(reference=7)):
        with pytest.raises(ValueError):
            ml.rank_genes_groups(x, g, **kwargs)
    with pytest.raises(ValueError):
        ml.rank_genes_groups(x, g[:-1])
    with pytest.raises(ValueError):
        ml.rank_genes_groups(x, np.zeros(len(g), int))
    lone = g.copy()
    lone[0] = 9
    with pytest.raises(ValueError, match="fewer than two cells"):
        ml.rank_genes_groups(x, lone)
    # as Scanpy's, a one-cell group outside the tested groups only joins the rest
    assert list(ml.rank_genes_groups(x, lone, groups=[0, 1])["groups"]) == [0, 1]
    with pytest.raises(ValueError, match="fewer than two cells"):
        ml.rank_genes_groups(x, lone, groups=[0], reference=9)


def test_t_test_overestim_var():
    rng = np.random.default_rng(3)
    x = np.round(rng.gamma(1.0, 1.0, (40, 6)), 1).astype(np.float32)
    even = np.repeat([0, 1], 20)
    a = ml.rank_genes_groups(x, even, method="t-test")
    b = ml.rank_genes_groups(x, even, method="t-test_overestim_var")
    for key in STAT_KEYS:
        np.testing.assert_array_equal(_by_gene(a, key), _by_gene(b, key))
    uneven = np.repeat([0, 1, 2], [6, 14, 20])
    t = ml.rank_genes_groups(x, uneven, method="t-test")
    o = ml.rank_genes_groups(x, uneven, method="t-test_overestim_var")
    st, so = _by_gene(t, "scores"), _by_gene(o, "scores")
    assert so.shape == st.shape
    # the smaller group's standard error grows: gene by gene its |score| is no larger
    for gene in range(st.shape[1]):
        assert abs(float(so[0, gene])) <= abs(float(st[0, gene])) + 1e-6


def test_logreg_scores_are_logistic_regression_coefficients():
    # Scanpy's logreg is LogisticRegression(**kwds).fit(X, codes); each group's scores are its coef_ row: the same
    # estimator fitted directly gives the same words (two routes)
    x, g = _data()
    res = ml.rank_genes_groups(x, g, method="logreg", C=0.5)
    assert set(res) == {"groups", "names", "scores"}
    coef = np.asarray(ml.LogisticRegression(C=0.5).fit(x, g).coef_, dtype=np.float32)
    names = np.asarray(res["names"])
    assert names.dtype == np.int32 and names.shape == coef.shape
    for j in range(coef.shape[0]):
        assert _sorted_by(names[j], coef[j])
    np.testing.assert_array_equal(np.asarray(res["scores"]), np.take_along_axis(coef, names, axis=1))
    assert list(res["groups"]) == [0, 1, 2]


def test_logreg_binary_is_one_row_of_coef0():
    x, g = _data(k=2)
    res = ml.rank_genes_groups(x, g, method="logreg")
    coef = np.asarray(ml.LogisticRegression().fit(x, g).coef_, dtype=np.float32)
    names = np.asarray(res["names"])
    assert names.shape == (1, x.shape[1]) and list(res["groups"]) == [0]
    assert _sorted_by(names[0], coef[0])


def test_logreg_subset_fits_the_tested_cells_and_csr_equals_dense():
    x, g = _data(k=4)
    keep = (g == 1) | (g == 3)
    sub = ml.rank_genes_groups(x, g, method="logreg", groups=[1, 3], rankby_abs=True, n_genes=4)
    coef = np.asarray(ml.LogisticRegression().fit(x[keep], g[keep]).coef_, dtype=np.float32)
    full_order = [int(v) for v in np.asarray(ml.rank_genes_groups(x[keep], g[keep], method="logreg",
                                                                   rankby_abs=True)["names"])[0]]
    assert _sorted_by(full_order, np.abs(coef[0]))
    assert [int(v) for v in np.asarray(sub["names"])[0]] == full_order[:4]
    assert list(sub["groups"]) == [1]
    dense = ml.rank_genes_groups(x, g, method="logreg")
    sparse = ml.rank_genes_groups(_Csr(x), g, method="logreg")
    for key in ("names", "scores"):
        np.testing.assert_array_equal(np.asarray(dense[key]), np.asarray(sparse[key]))


def test_logreg_rows_follow_the_groups_order_and_a_tested_singleton_is_refused():
    x, g = _data(k=4)
    ordered = ml.rank_genes_groups(x, g, method="logreg", groups=[0, 1, 3])
    given = ml.rank_genes_groups(x, g, method="logreg", groups=[3, 0, 1, 3])
    assert list(given["groups"]) == [3, 0, 1]
    for key in ("names", "scores"):
        np.testing.assert_array_equal(np.asarray(given[key]), np.asarray(ordered[key])[[2, 0, 1]])
    g1 = g.copy()
    g1[0] = 5  # group 5 holds one cell
    ml.rank_genes_groups(x, g1, method="logreg", groups=[1, 2])
    with pytest.raises(ValueError, match="fewer than two cells"):
        ml.rank_genes_groups(x, g1, method="logreg", groups=[1, 5])


@pytest.mark.parametrize("kwargs, error, match", [
    (dict(method="logreg", reference=0), ValueError, "reference"),
    (dict(method="logreg", pts=True), ValueError, "pts"),
    (dict(method="logreg", groups=[0]), ValueError, "single cluster"),
    (dict(method="wilcoxon", C=0.5), TypeError, "only with method='logreg'"),
    (dict(method="logreg", n_jobs=2), Exception, "n_jobs"),
])
def test_logreg_refusals(kwargs, error, match):
    x, g = _data()
    with pytest.raises(error, match=match):
        ml.rank_genes_groups(x, g, **kwargs)


@pytest.mark.parametrize("method", ["wilcoxon", "t-test"])
def test_n_genes_and_subset_select_rows_of_the_full_result(method):
    x, g = _data(d=9, k=4)
    full = ml.rank_genes_groups(x, g, method=method)
    part = ml.rank_genes_groups(x, g, method=method, n_genes=3, groups=[3, 1])
    assert list(part["groups"]) == [3, 1]
    for key in STAT_KEYS:
        assert np.array_equal(np.asarray(part[key]), np.asarray(full[key])[[3, 1], :3]), key
    same = ml.rank_genes_groups(x, g, method=method, groups=[3, 2, 1, 0, 3])
    assert list(same["groups"]) == [3, 2, 1, 0]
    for key in STAT_KEYS:
        assert np.array_equal(np.asarray(same[key]), np.asarray(full[key])[[3, 2, 1, 0]]), key
    every = ml.rank_genes_groups(x, g, method=method, n_genes=100)
    assert np.array_equal(np.asarray(every["scores"]), np.asarray(full["scores"]))
    ref = ml.rank_genes_groups(x, g, method=method, reference=0, groups=[0, 2])
    assert list(ref["groups"]) == [2]


def test_rankby_abs_orders_by_absolute_score():
    x, g = _data(d=9, k=3)
    plain = ml.rank_genes_groups(x, g, method="t-test")
    res = ml.rank_genes_groups(x, g, method="t-test", rankby_abs=True)
    s = np.asarray(res["scores"])
    for row in s:
        assert all(abs(float(a)) >= abs(float(b)) for a, b in zip(row, row[1:]))
    np.testing.assert_array_equal(_by_gene(res, "scores"), _by_gene(plain, "scores"))  # the scores keep their sign


# six cells, three genes, two cells a group: the fractions of nonzero cells worked by hand
_PX = np.array([[1, 0, 2], [0, 0, 3], [4, 5, 0], [0, 6, 0], [0, 0, 7], [8, 0, 9]], np.float32)
_PG = np.array([0, 0, 1, 1, 2, 2])
_PTS = [[0.5, 0.0, 1.0], [0.5, 1.0, 0.0], [0.5, 0.0, 1.0]]
_PTS_REST = [[0.5, 0.5, 0.5], [0.5, 0.0, 1.0], [0.5, 0.5, 0.5]]


def test_pts_by_hand():
    # pts does not depend on the test; Wilcoxon keeps a two-cell group with a zero-variance gene well defined
    res = ml.rank_genes_groups(_PX, _PG, pts=True, method="wilcoxon")
    np.testing.assert_allclose(np.asarray(res["pts"]), _PTS, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(res["pts_rest"]), _PTS_REST, rtol=1e-6)
    assert list(res["pts_groups"]) == [0, 1, 2]
    # with a reference, Scanpy's pts frame holds every group of groups_order, the reference too, and no pts_rest
    ref = ml.rank_genes_groups(_PX, _PG, pts=True, reference=1, method="wilcoxon")
    np.testing.assert_allclose(np.asarray(ref["pts"]), _PTS, rtol=1e-6)
    assert list(ref["pts_groups"]) == [0, 1, 2]
    assert "pts_rest" not in ref
    sub = ml.rank_genes_groups(_PX, _PG, pts=True, reference=1, groups=[2], method="wilcoxon")
    assert list(sub["groups"]) == [2] and list(sub["pts_groups"]) == [2, 1]
    np.testing.assert_allclose(np.asarray(sub["pts"]), [_PTS[2], _PTS[1]], rtol=1e-6)


@pytest.mark.parametrize("kwargs, match", [
    (dict(n_genes=0), "n_genes"), (dict(n_genes=2.5), "n_genes"),
    (dict(groups=[7]), "not a group"), (dict(groups="some"), "groups must be"),
    (dict(reference=0, groups=[0]), "no group"),
])
def test_new_parameter_refusals(kwargs, match):
    x, g = _data()
    with pytest.raises(ValueError, match=match):
        ml.rank_genes_groups(x, g, **kwargs)
