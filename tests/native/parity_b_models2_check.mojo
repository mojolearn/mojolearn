# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_models2_suite.mojo and its wrapper
# parity_b_models2_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""NMF, PCA, ANN INDEXES, IVF EXTEND, KERNEL RIDGE, PHENOGRAPH AND RANDOM PROJECTION AT THE CORE'S BOUNDARY (lane
checks-b, 2026-12-09): old rows with no successor check (ids of checks-b-work/missing.tsv in brackets), driven by name
(checks/native_tests/parity_b_common.mojo). References are the old tests' values or definitions:

NMF (old test_nmf_native_boundary.py; X the old 6 x 3 fixture, n_components 2, init 'random', solver 'cd', max_iter
3, random_state 7, identical):
  check_nmf_refused_fit_publishes_nothing  [157] a NaN and a negative cell are refused ("NaN" / "finite" /
                                           "Negative") and n_iter_, components_, reconstruction_err_ stay unpublished
  check_nmf_transform_keeps_fit            [158] transform leaves n_iter_, reconstruction_err_ and components_ as fitted
  check_nmf_method_shapes                  [160] every init (random, nndsvd, nndsvda, nndsvdar, custom with W = H =
                                           ones) x solver (cd, mu): fit_transform 6 x 2, transform 6 x 2,
                                           inverse_transform 6 x 3, one n_iter_ and one reconstruction_err_
  check_nmf_ignored_w_h                    [162] W and H given to a non-custom init are ignored: the same
                                           components_ bytes as the fit without them
PCA:
  check_pca_full_wide_fast                 [280] PCA(2, svd_solver='full', numeric_mode='fast') on a 3 x 8 X: refused
                                           "at least as many samples", or, where the fast request runs identical, the
                                           identical outcome (the same words, or the same components_ bytes)
ANN / IVF / KernelRidge (old test_peer1_provider_boundary.py; X 12 x 5 spread values):
  check_ann_search_stable                  [298] IVFPQIndex (pq_dim 2, pq_bits 1), IVFSQIndex, IVFRaBitQIndex,
                                           CagraIndex: a repeated search of rows 0, 3, 6, 9 answers the same bytes,
                                           four rows of two neighbours; n_candidates_ 12 each (2 lists, 2 probes:
                                           every row; the old 6 was after the filtered search; not Cagra); IVFPQ's
                                           codes_ 12 x 2 and a search after reading them the same
  check_ivf_extend_appends                 [300] IVFIndex (n_lists 2, n_probes 2, n_neighbors 2) on the old six points:
                                           extend with (9, 1) and (11, 4): n_rows_ 8, the rows found as ids 6 and 7
                                           at distance 0 (1e-6), n_candidates_ [8, 8]
  check_ivf_extend_refused_unchanged       [301] extend with a 3-column row refused; n_rows_ and a search answer as
                                           before
  check_kernel_ridge_column_target         [303] KernelRidge(rbf, gamma 0.5) fitted on a one-column y predicts one
                                           value per row (2 rows)
PhenoGraph (old test_phenograph.py):
  check_phenograph_graph                   [322] the kNN graph (60 points, k 8) as a CSR record: graph_ equals the
                                           Jaccard oracle (s / (2k - s), then (W + W^T) / 2, or W .* W^T with prune) to
                                           2e-7 relative, and is symmetric
  check_phenograph_labels_and_cut          [321] two blobs of 40: fit_predict == labels_, the blobs share no label,
                                           n_communities_ = max + 1, communities numbered by size; min_cluster_size
                                           1000 gives every label -1 and n_communities_ 0
  check_phenograph_leiden_forms            [323] leiden with partition_type None, RBConfiguration, CPM (0.05), and
                                           use_weights False: labels >= 0, 60 of them
  check_phenograph_refusals                [325] ten refusals in their words
  check_phenograph_non_finite              [324] a NaN in X refused
Random projection (old test_random_projection_inverse.py):
  check_rp_inverse_gaussian                [428] GaussianRandomProjection(5, random_state 7): inverse_transform without
                                           compute_inverse_components equals the stored-inverse model's bits, twice;
                                           inverse_components_ not published; a saved and loaded model the same bits;
                                           a refit the same bits
  check_rp_inverse_sparse                  [429] the same for SparseRandomProjection(density 0.5)

Not written: [161] a non-array object as X (a Python object; no Mojo form); [283] a mutated fitted whitening state
(no caller writes fitted state at the core: there is no attribute write entry); [298] the strided bool filter half
(an ARRAY-BLOCK input the helper does not build: owed with the array-block form); [301] the hooked fitted fields
(Python objects); [303] the "column-vector y" warning (a notice; the helper reads no notices); [322] the
(indptr, indices, n) tuple form (a Python container); [428] the components_ assignment (no attribute write).

Light: at most 80 rows; serial.
"""
from std.math import isfinite, isnan, nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, Sparse, ResultArray, pb_new, pb_new0, pb_free, pb_fit, pb_fit_kw, pb_fit_y2, pb_fit_codes,
    pb_fit_predict, pb_fit_sparse, pb_fit_transform, pb_fit_transform_kw, pb_fit_refusal, pb_made_fit_refusal, pb_call,
    pb_call_kw, pb_call_refusal, pb_attr, pb_attr_refusal, pb_container, pb_field, pb_state_save, pb_state_load,
    pb_used, pb_partial_fit_codes, pb_partial_fit_x, f64s, det, det_x, fl, same_values, all_close, has_words, shown,
    count_of,
)


# ---- NMF [157] [158] [160] [162]

def _nmf_x() -> List[Float32]:
    var x: List[Float32] = [1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 4.0, 2.0, 3.0, 1.0, 1.0, 2.0, 2.0, 4.0, 1.0, 1.0]
    return x^


def _nmf_kw(init: String, solver: String) -> Kw:
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    kw.put_text(String("init"), init)
    kw.put_text(String("solver"), solver)
    kw.put_int(String("max_iter"), 3)
    kw.put_int(String("random_state"), 7)
    kw.put_text(String("numeric_mode"), String("identical"))
    return kw^


def _unpublished(h: Int, name: String) raises -> Bool:
    var said = pb_attr_refusal(h, name)
    if said.byte_length() > 0:
        return True
    return len(pb_attr(h, name)) == 0


def check_nmf_refused_fit_publishes_nothing() raises:
    var bad: List[Float32] = [nan[DType.float32](), -1.0]
    for b in range(2):  # small-loop(two invalid cells)
        var h = pb_new(String("NMF"), _nmf_kw(String("random"), String("cd")))
        try:
            var x = _nmf_x()
            x[0] = bad[b]
            var said = pb_fit_refusal(h, x, 6, 3, List[Float32]())
            require(has_words(said, "NaN") or has_words(said, "finite") or has_words(said, "Negative"),
                    "an invalid cell: '" + said + "'")
            var names: List[String] = ["components_", "n_iter_", "reconstruction_err_"]
            for k in range(3):  # small-loop(three attributes)
                require(_unpublished(h, names[k]), names[k] + " published by a refused fit")
        finally:
            pb_free(h)


def check_nmf_transform_keeps_fit() raises:
    var h = pb_new(String("NMF"), _nmf_kw(String("random"), String("cd")))
    try:
        pb_fit(h, _nmf_x(), 6, 3, List[Float32]())
        var it = pb_attr(h, String("n_iter_"))
        var err = pb_attr(h, String("reconstruction_err_"))
        var comp = pb_attr(h, String("components_"))
        _ = pb_call(h, String("transform"), _nmf_x(), 6, 3)
        require(same_values(pb_attr(h, String("n_iter_")), it), "transform changed n_iter_")
        require(same_values(pb_attr(h, String("reconstruction_err_")), err), "transform changed reconstruction_err_")
        require(same_values(pb_attr(h, String("components_")), comp), "transform changed components_")
    finally:
        pb_free(h)


def _fit_transform_kw(h: Int, x: List[Float32], kw: Kw) raises -> List[Float64]:
    """fit_transform with the fit's keywords (W, H): a TRANSFORM fit output into a float32 6 x 2 dst."""
    return pb_fit_transform_kw(h, x, 6, 3, 2, kw)


def check_nmf_method_shapes() raises:
    var inits: List[String] = ["random", "nndsvd", "nndsvda", "nndsvdar", "custom"]
    var solvers: List[String] = ["cd", "mu"]
    var failures = Failures()
    failures.ran = 10
    for i in range(5):  # small-loop(five inits)
        for s in range(2):  # small-loop(two solvers)
            var h = pb_new(String("NMF"), _nmf_kw(inits[i], solvers[s]))
            try:
                var kw = Kw()
                if i == 4:
                    kw.put_array(String("W"), List[Float64](length=12, fill=1.0), 2)
                    kw.put_array(String("H"), List[Float64](length=6, fill=1.0), 3)
                var scores = _fit_transform_kw(h, _nmf_x(), kw)
                require(len(scores) == 12, "fit_transform is not 6 x 2")
                require(count_of(pb_call(h, String("transform"), _nmf_x(), 6, 3)[0]) == 12, "transform is not 6 x 2")
                var s32 = List[Float32](capacity=12)
                for k in range(12):  # small-loop(12 values)
                    s32.append(Float32(scores[k]))
                require(count_of(pb_call(h, String("inverse_transform"), s32, 6, 2)[0]) == 18,
                        "inverse_transform is not 6 x 3")
                require(len(pb_attr(h, String("n_iter_"))) == 1, "n_iter_ is not one value")
                require(len(pb_attr(h, String("reconstruction_err_"))) == 1, "reconstruction_err_ is not one value")
            except error:
                failures.note(inits[i] + " x " + solvers[s], error)
            pb_free(h)
    failures.raise_if_any(String("NMF method shapes"))


def check_nmf_ignored_w_h() raises:
    var a = pb_new(String("NMF"), _nmf_kw(String("random"), String("cd")))
    var b = pb_new(String("NMF"), _nmf_kw(String("random"), String("cd")))
    try:
        pb_fit(a, _nmf_x(), 6, 3, List[Float32]())
        var kw = Kw()
        kw.put_array(String("W"), List[Float64](length=12, fill=5.0), 2)
        kw.put_array(String("H"), List[Float64](length=6, fill=5.0), 3)
        pb_fit_kw(b, _nmf_x(), 6, 3, List[Float32](), kw)
        require(same_values(pb_attr(b, String("components_")), pb_attr(a, String("components_"))),
                "W and H changed a non-custom fit")
    finally:
        pb_free(a)
        pb_free(b)


# ---- PCA [280]

def check_pca_full_wide_fast() raises:
    var wide = List[Float32](length=24, fill=Float32(1.0))
    for i in range(24):  # small-loop(3 x 8)
        wide[i] = Float32(det(i, 5))
    var outcomes = List[String]()
    var modes: List[String] = ["fast", "identical"]
    var fast_runs_identical = False
    for m in range(2):  # small-loop(two modes)
        var kw = Kw()
        kw.put_int(String("n_components"), 2)
        kw.put_text(String("svd_solver"), String("full"))
        kw.put_text(String("numeric_mode"), modes[m])
        var h = pb_new(String("PCA"), kw)
        try:
            if m == 0:
                fast_runs_identical = pb_used(h)[2] == 1
            var said = pb_fit_refusal(h, wide, 3, 8, List[Float32]())
            if said.byte_length() > 0:
                outcomes.append(said)
            else:
                outcomes.append(shown(pb_attr(h, String("components_"))))
        finally:
            pb_free(h)
    if fast_runs_identical:
        require(outcomes[0] == outcomes[1], "fast answering identical: '" + outcomes[0] + "' vs '" + outcomes[1] + "'")
    else:
        require(has_words(outcomes[0], "at least as many samples"), "fast full PCA of 3 x 8: '" + outcomes[0] + "'")


# ---- ANN indexes, IVF extend, KernelRidge [298] [300] [301] [303]

def _ann_kw(which: Int) -> Kw:
    var kw = Kw()
    kw.put_text(String("numeric_mode"), String("identical"))
    if which == 3:
        kw.put_int(String("graph_degree"), 2)
        kw.put_int(String("intermediate_graph_degree"), 4)
        kw.put_int(String("n_neighbors"), 2)
        kw.put_int(String("itopk_size"), 4)
        kw.put_int(String("search_width"), 1)
        kw.put_int(String("random_state"), 0)
        return kw^
    kw.put_int(String("n_lists"), 2)
    kw.put_int(String("n_probes"), 2)
    kw.put_int(String("n_neighbors"), 2)
    kw.put_int(String("kmeans_n_iters"), 2)
    kw.put_int(String("random_state"), 0)
    if which == 0:
        kw.put_int(String("pq_dim"), 2)
        kw.put_int(String("pq_bits"), 1)
        kw.put_int(String("pq_kmeans_n_iters"), 2)
    return kw^


def _same_results(a: List[ResultArray], b: List[ResultArray]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few fields)
        if not same_values(f64s(a[i]), f64s(b[i])):
            return False
    return True


def check_ann_search_stable() raises:
    var names: List[String] = ["IVFPQIndex", "IVFSQIndex", "IVFRaBitQIndex", "CagraIndex"]
    var x = det_x(12, 5, 108)
    var q = List[Float32](capacity=20)
    for r in range(0, 12, 3):  # small-loop(four query rows)
        for j in range(5):
            q.append(x[r * 5 + j])
    var failures = Failures()
    failures.ran = 4
    for k in range(4):  # small-loop(four indexes)
        try:
            var h = pb_new(names[k], _ann_kw(k))
            try:
                pb_fit(h, x, 12, 5, List[Float32]())
                var first = pb_call(h, String("search"), q, 4, 5)
                var again = pb_call(h, String("search"), q, 4, 5)
                require(_same_results(first, again), "a repeated search differs")
                for f in range(len(first)):  # small-loop(two fields)
                    require(count_of(first[f]) == 8, "a search field is not 4 x 2")
                if k != 3:
                    # Every query probes both of the 2 lists, so it scans all 12 rows. The old test's 6 was read
                    # after its filtered search (6 of the 12 rows admitted), which is not written here.
                    require(same_values(pb_attr(h, String("n_candidates_")), fl(12.0, 12.0, 12.0, 12.0)),
                            "n_candidates_ " + shown(pb_attr(h, String("n_candidates_"))))
                if k == 0:
                    require(len(pb_attr(h, String("codes_"))) == 24, "codes_ is not 12 x 2")
                    require(_same_results(pb_call(h, String("search"), q, 4, 5), first),
                            "a search after reading codes_ differs")
            finally:
                pb_free(h)
        except error:
            failures.note(names[k], error)
    failures.raise_if_any(String("ANN searches"))


def _six() -> List[Float32]:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0, 1.0, 4.0, 3.0, 6.0, 2.0]
    return x^


def _ivf() raises -> Int:
    var kw = Kw()
    kw.put_text(String("numeric_mode"), String("identical"))
    kw.put_int(String("n_lists"), 2)
    kw.put_int(String("n_probes"), 2)
    kw.put_int(String("n_neighbors"), 2)
    kw.put_int(String("kmeans_n_iters"), 2)
    return pb_new(String("IVFIndex"), kw)


def _extend(h: Int, x: List[Float32], rows: Int, cols: Int) raises:
    """IVFIndex.extend (its schema op PARTIAL_FIT) on rows x cols float32 rows."""
    pb_partial_fit_x(h, x, rows, cols, Kw())


def check_ivf_extend_appends() raises:
    var h = _ivf()
    try:
        pb_fit(h, _six(), 6, 2, List[Float32]())
        var added: List[Float32] = [9.0, 1.0, 11.0, 4.0]
        _extend(h, added, 2, 2)
        require(pb_attr(h, String("n_rows_"))[0] == 8.0, "n_rows_ is not 8")
        var got = pb_call(h, String("search"), added, 2, 2)
        var d = pb_field(got, String("distances"))
        var ids = pb_field(got, String("indices"))
        require(ids[0] == 6.0 and ids[2] == 7.0, "the appended rows are not ids 6 and 7: " + shown(ids))
        require(abs(d[0]) <= 1e-6 and abs(d[2]) <= 1e-6, "the appended rows are not at distance 0: " + shown(d))
        require(same_values(pb_attr(h, String("n_candidates_")), fl(8.0, 8.0)), "n_candidates_ is not [8, 8]")
    finally:
        pb_free(h)


def check_ivf_extend_refused_unchanged() raises:
    var h = _ivf()
    try:
        pb_fit(h, _six(), 6, 2, List[Float32]())
        var q: List[Float32] = [0.0, 0.0]
        var before = pb_call(h, String("search"), q, 1, 2)
        var wide: List[Float32] = [1.0, 1.0, 1.0]
        var refused = False
        try:
            _extend(h, wide, 1, 3)
        except:
            refused = True
        require(refused, "a 3-column extend of a 2-column index was taken")
        require(pb_attr(h, String("n_rows_"))[0] == 6.0, "a refused extend changed n_rows_")
        require(_same_results(pb_call(h, String("search"), q, 1, 2), before), "a refused extend changed a search")
    finally:
        pb_free(h)


def check_kernel_ridge_column_target() raises:
    var kw = Kw()
    kw.put_float(String("alpha"), 1.0)
    kw.put_text(String("kernel"), String("rbf"))
    kw.put_float(String("gamma"), 0.5)
    var h = pb_new(String("KernelRidge"), kw)
    try:
        var y: List[Float32] = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
        pb_fit_y2(h, _six(), 6, 2, y, 1)
        var head: List[Float32] = [0.0, 0.0, 1.0, 0.0]
        var p = pb_call(h, String("predict"), head, 2, 2)
        require(count_of(p[0]) == 2, "predict holds " + String(count_of(p[0])) + " values, want 2")
    finally:
        pb_free(h)


# ---- PhenoGraph [321] [322] [323] [324] [325]

def _knn(n: Int, k: Int) -> List[Int]:
    """Each point's k nearest others (stable order: by distance, then index), of n fixed spread points in 4-D."""
    var pts = det_x(n, 4, 17)
    var out = List[Int](capacity=n * k)
    for i in range(n):  # small-loop(n points)
        var d = List[Float64](capacity=n)
        for j in range(n):
            var s = 0.0
            for f in range(4):
                s += (Float64(pts[i * 4 + f]) - Float64(pts[j * 4 + f])) ** 2
            d.append(1e300 if j == i else s)
        var taken = List[Bool](length=n, fill=False)
        for _ in range(k):  # small-loop(k neighbours)
            var best = -1
            for j in range(n):
                if not taken[j] and (best < 0 or d[j] < d[best]):
                    best = j
            taken[best] = True
            out.append(best)
    return out^


def _knn_graph(knn: List[Int], n: Int, k: Int) -> List[Float32]:
    var a = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):  # small-loop(n points)
        for m in range(k):
            a[i * n + knn[i * k + m]] = 1.0
    return a^


def _oracle(knn: List[Int], n: Int, k: Int, prune: Bool) -> List[Float64]:
    """phenograph's jaccard_kernel s / (2k - s), then (W + W^T) / 2, or W .* W^T with prune."""
    var w = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(n points)
        for m in range(k):
            var j = knn[i * k + m]
            var s = 0
            for p in range(k):
                for q in range(k):
                    if knn[i * k + p] == knn[j * k + q]:
                        s += 1
            w[i * n + j] = Float64(s) / Float64(2 * k - s)
    var out = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(n x n)
        for j in range(n):
            out[i * n + j] = w[i * n + j] * w[j * n + i] if prune else (w[i * n + j] + w[j * n + i]) / 2.0
    return out^


def _dense_of(g: List[ResultArray], n: Int) raises -> List[Float64]:
    var indptr = pb_field(g, String("indptr"))
    var indices = pb_field(g, String("indices"))
    var data = pb_field(g, String("data"))
    var out = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(n rows)
        for e in range(Int(indptr[i]), Int(indptr[i + 1])):
            out[i * n + Int(indices[e])] = data[e]
    return out^


def _pheno(kw: Kw) raises -> Int:
    return pb_new(String("PhenoGraph"), kw)


def check_phenograph_graph() raises:
    var knn = _knn(60, 8)
    for pr in range(2):  # small-loop(prune off, on)
        var kw = Kw()
        kw.put_bool(String("prune"), pr == 1)
        kw.put_int(String("min_cluster_size"), 0)
        var h = _pheno(kw)
        try:
            var rec = Sparse(_knn_graph(knn, 60, 8), 60, 60, False)
            pb_fit_sparse(h, rec, List[Float32](), List[Int32](), 0)
            var got = _dense_of(pb_container(h, String("graph_")), 60)
            var want = _oracle(knn, 60, 8, pr == 1)
            for i in range(3600):  # small-loop(60 x 60)
                require((got[i] != 0.0) == (want[i] != 0.0), "the graph's pattern differs at " + String(i))
                require(abs(got[i] - want[i]) <= 2e-7 * abs(want[i]), "graph_ " + String(got[i]) + " vs the oracle "
                        + String(want[i]) + " at " + String(i))
                require(got[i] == got[(i % 60) * 60 + i // 60], "graph_ is not symmetric")
        finally:
            pb_free(h)


def _two_blobs() -> List[Float32]:
    var x = List[Float32](capacity=240)
    for i in range(80):  # small-loop(80 rows)
        var c = 0.0 if i < 40 else 10.0
        for j in range(3):  # small-loop(three features)
            x.append(Float32(c + 0.3 * det(i * 3 + j, 1)))
    return x^


def check_phenograph_labels_and_cut() raises:
    var kw = Kw()
    kw.put_int(String("k"), 8)
    kw.put_int(String("min_cluster_size"), 0)
    var h = _pheno(kw)
    try:
        var labels = pb_fit_predict(h, _two_blobs(), 80, 3, List[Float32]())
        require(len(labels) == 80, "fit_predict holds " + String(len(labels)))
        require(same_values(labels, pb_attr(h, String("labels_"))), "fit_predict != labels_")
        var top = 0.0
        for i in range(80):  # small-loop(80 rows)
            top = max(top, labels[i])
            for j in range(40, 80):
                if i < 40:
                    require(labels[i] != labels[j], "the two blobs share a label")
        var count = pb_attr(h, String("n_communities_"))[0]
        require(count == top + 1.0, "n_communities_ " + String(count) + " is not max + 1")
        _ = pb_attr(h, String("Q_"))
        var sizes = List[Int](length=Int(count), fill=0)
        for i in range(80):  # small-loop(80 rows)
            sizes[Int(labels[i])] += 1
        for c in range(1, Int(count)):  # small-loop(communities)
            require(sizes[c] <= sizes[c - 1], "communities are not numbered by size")
    finally:
        pb_free(h)
    var cut_kw = Kw()
    cut_kw.put_int(String("k"), 8)
    cut_kw.put_int(String("min_cluster_size"), 1000)
    var c = _pheno(cut_kw)
    try:
        pb_fit(c, _two_blobs(), 80, 3, List[Float32]())
        var labels = pb_attr(c, String("labels_"))
        for i in range(80):  # small-loop(80 rows)
            require(labels[i] == -1.0, "a label survived min_cluster_size 1000")
        require(pb_attr(c, String("n_communities_"))[0] == 0.0, "n_communities_ is not 0 after the cut")
    finally:
        pb_free(c)


def check_phenograph_leiden_forms() raises:
    var knn = _knn(60, 8)
    var failures = Failures()
    failures.ran = 4
    for form in range(4):  # small-loop(four forms)
        var kw = Kw()
        kw.put_text(String("clustering_algo"), String("leiden"))
        kw.put_int(String("min_cluster_size"), 0)
        if form == 0:
            kw.put_none(String("partition_type"))
            kw.put_int(String("seed"), 3)
        elif form == 1:
            kw.put_text(String("partition_type"), String("RBConfigurationVertexPartition"))
            kw.put_int(String("seed"), 3)
        elif form == 2:
            kw.put_text(String("partition_type"), String("CPMVertexPartition"))
            kw.put_float(String("resolution_parameter"), 0.05)
            kw.put_int(String("seed"), 3)
        else:
            kw.put_bool(String("use_weights"), False)
        try:
            var h = _pheno(kw)
            try:
                var rec = Sparse(_knn_graph(knn, 60, 8), 60, 60, False)
                pb_fit_sparse(h, rec, List[Float32](), List[Int32](), 0)
                var labels = pb_attr(h, String("labels_"))
                require(len(labels) == 60, "labels_ holds " + String(len(labels)))
                for i in range(60):  # small-loop(60 rows)
                    require(labels[i] >= 0.0, "a negative label")
            finally:
                pb_free(h)
        except error:
            failures.note(String("form ") + String(form), error)
    failures.raise_if_any(String("PhenoGraph leiden forms"))


def check_phenograph_refusals() raises:
    var x = det_x(50, 3, 2)
    var failures = Failures()
    failures.ran = 10
    for which in range(10):  # small-loop(ten refusals)
        var kw = Kw()
        var word = String("")
        if which == 5:
            kw.put_int(String("k"), 200)
            word = "smaller than the number of samples"
        else:
            kw.put_int(String("k"), 5)
        if which == 0:
            kw.put_bool(String("directed"), True)
            word = "directed"
        elif which == 1:
            kw.put_bool(String("jaccard"), False)
            word = "jaccard"
        elif which == 2:
            kw.put_text(String("primary_metric"), String("cosine"))
            word = "NearestNeighbors"
        elif which == 3:
            kw.put_text(String("clustering_algo"), String("spectral"))
            word = "clustering_algo"
        elif which == 4:
            kw.put_text(String("nn_method"), String("annoy"))
            word = "nn_method"
        elif which == 6:
            kw.put_int(String("min_cluster_size"), -1)
            word = "min_cluster_size"
        elif which == 7:
            kw.put_text(String("clustering_algo"), String("leiden"))
            kw.put_int(String("n_iterations"), 0)
            word = "n_iterations"
        elif which == 8:
            kw.put_text(String("clustering_algo"), String("leiden"))
            kw.put_text(String("partition_type"), String("SignificanceVertexPartition"))
            word = "unweighted"
        elif which == 9:
            kw.put_text(String("clustering_algo"), String("leiden"))
            kw.put_text(String("partition_type"), String("SurpriseVertexPartition"))
            kw.put_float(String("resolution_parameter"), 0.5)
            word = "no resolution"
        try:
            var said = pb_made_fit_refusal(String("PhenoGraph"), kw, x, 50, 3, List[Float32]())
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(word, error)
    failures.raise_if_any(String("PhenoGraph refusals"))


def check_phenograph_non_finite() raises:
    var x = det_x(30, 3, 3)
    x[4 * 3 + 1] = nan[DType.float32]()
    var kw = Kw()
    kw.put_int(String("k"), 5)
    var said = pb_made_fit_refusal(String("PhenoGraph"), kw, x, 30, 3, List[Float32]())
    require(has_words(said, "ValueError"), "a NaN in X: '" + said + "'")


# ---- random projection inverse [428] [429]

def _rp_kw(sparse: Bool, seed: Int, stored: Bool) -> Kw:
    var kw = Kw()
    kw.put_int(String("n_components"), 5)
    kw.put_int(String("random_state"), seed)
    if stored:
        kw.put_bool(String("compute_inverse_components"), True)
    if sparse:
        kw.put_float(String("density"), 0.5)
    return kw^


def _rp_check(name: String, sparse: Bool) raises:
    var x = List[Float32](capacity=480)
    for i in range(480):  # small-loop(40 x 12)
        x.append(Float32((det(i, 3) + 1.0) / 2.0))
    var plain = pb_new(name, _rp_kw(sparse, 7, False))
    var stored = pb_new(name, _rp_kw(sparse, 7, True))
    var loaded = 0
    try:
        pb_fit(plain, x, 40, 12, List[Float32]())
        pb_fit(stored, x, 40, 12, List[Float32]())
        require(_unpublished(plain, String("inverse_components_")), "inverse_components_ published without the flag")
        var head = List[Float32](capacity=72)
        for i in range(72):  # small-loop(six rows)
            head.append(x[i])
        var y64 = f64s(pb_call(plain, String("transform"), head, 6, 12)[0])
        var y = List[Float32](capacity=30)
        for i in range(30):  # small-loop(6 x 5)
            y.append(Float32(y64[i]))
        var want = f64s(pb_call(stored, String("inverse_transform"), y, 6, 5)[0])
        require(len(want) == 72, "inverse_transform is not 6 x 12")
        var first = f64s(pb_call(plain, String("inverse_transform"), y, 6, 5)[0])
        var second = f64s(pb_call(plain, String("inverse_transform"), y, 6, 5)[0])
        require(same_values(first, want), "the computed inverse is not the stored inverse's bits")
        require(same_values(second, want), "a second inverse_transform differs")
        require(_unpublished(plain, String("inverse_components_")), "inverse_transform published inverse_components_")
        loaded = pb_state_load(pb_state_save(plain))  # the old test's pickle: the state blob
        require(same_values(f64s(pb_call(loaded, String("inverse_transform"), y, 6, 5)[0]), want),
                "the loaded model's inverse differs")
        pb_fit(plain, x, 40, 12, List[Float32]())
        require(same_values(f64s(pb_call(plain, String("inverse_transform"), y, 6, 5)[0]), want),
                "a refit's inverse differs")
    finally:
        pb_free(plain)
        pb_free(stored)
        if loaded != 0:
            pb_free(loaded)


def check_rp_inverse_gaussian() raises:
    _rp_check(String("GaussianRandomProjection"), False)


def check_rp_inverse_sparse() raises:
    _rp_check(String("SparseRandomProjection"), True)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 16
    try:
        check_nmf_refused_fit_publishes_nothing()
    except error:
        failures.note(String("nmf_refused_fit_publishes_nothing"), error)
    try:
        check_nmf_transform_keeps_fit()
    except error:
        failures.note(String("nmf_transform_keeps_fit"), error)
    try:
        check_nmf_method_shapes()
    except error:
        failures.note(String("nmf_method_shapes"), error)
    try:
        check_nmf_ignored_w_h()
    except error:
        failures.note(String("nmf_ignored_w_h"), error)
    try:
        check_pca_full_wide_fast()
    except error:
        failures.note(String("pca_full_wide_fast"), error)
    try:
        check_ann_search_stable()
    except error:
        failures.note(String("ann_search_stable"), error)
    try:
        check_ivf_extend_appends()
    except error:
        failures.note(String("ivf_extend_appends"), error)
    try:
        check_ivf_extend_refused_unchanged()
    except error:
        failures.note(String("ivf_extend_refused_unchanged"), error)
    try:
        check_kernel_ridge_column_target()
    except error:
        failures.note(String("kernel_ridge_column_target"), error)
    try:
        check_phenograph_graph()
    except error:
        failures.note(String("phenograph_graph"), error)
    try:
        check_phenograph_labels_and_cut()
    except error:
        failures.note(String("phenograph_labels_and_cut"), error)
    try:
        check_phenograph_leiden_forms()
    except error:
        failures.note(String("phenograph_leiden_forms"), error)
    try:
        check_phenograph_refusals()
    except error:
        failures.note(String("phenograph_refusals"), error)
    try:
        check_phenograph_non_finite()
    except error:
        failures.note(String("phenograph_non_finite"), error)
    try:
        check_rp_inverse_gaussian()
    except error:
        failures.note(String("rp_inverse_gaussian"), error)
    try:
        check_rp_inverse_sparse()
    except error:
        failures.note(String("rp_inverse_sparse"), error)
    failures.raise_if_any(String("parity_b models2"))


def test_nmf_refused_fit_publishes_nothing() raises:
    check_nmf_refused_fit_publishes_nothing()


def test_nmf_transform_keeps_fit() raises:
    check_nmf_transform_keeps_fit()


def test_nmf_method_shapes() raises:
    check_nmf_method_shapes()


def test_nmf_ignored_w_h() raises:
    check_nmf_ignored_w_h()


def test_pca_full_wide_fast() raises:
    check_pca_full_wide_fast()


def test_ann_search_stable() raises:
    check_ann_search_stable()


def test_ivf_extend_appends() raises:
    check_ivf_extend_appends()


def test_ivf_extend_refused_unchanged() raises:
    check_ivf_extend_refused_unchanged()


def test_kernel_ridge_column_target() raises:
    check_kernel_ridge_column_target()


def test_phenograph_graph() raises:
    check_phenograph_graph()


def test_phenograph_labels_and_cut() raises:
    check_phenograph_labels_and_cut()


def test_phenograph_leiden_forms() raises:
    check_phenograph_leiden_forms()


def test_phenograph_refusals() raises:
    check_phenograph_refusals()


def test_phenograph_non_finite() raises:
    check_phenograph_non_finite()


def test_rp_inverse_gaussian() raises:
    check_rp_inverse_gaussian()


def test_rp_inverse_sparse() raises:
    check_rp_inverse_sparse()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
