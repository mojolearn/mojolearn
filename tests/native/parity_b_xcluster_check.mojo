# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_xcluster_suite.mojo and its wrapper
# parity_b_xcluster_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""SELF-ORGANIZING MAP, FLOWSOM AND HARMONY AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_flowsom.py
(ids 46-52) and test_harmony.py (63-70) rows, driven by name. The kernels' exact values are
checks/native_tests/x_cluster_flowsom_check.mojo and x_cluster_harmony_check.mojo; these are the estimators' defaults,
attributes, options, refusals and planted-structure outcomes. Fixtures are the old tests' shapes with fixed centres and
a fixed spread for the noise (parity_b_common `det`):

  blobs       n rows of d = 4, cell i % 3, centres (6, 0, -6, 3), (-6, 6, 0, -3), (0, -6, 6, 0), noise 0.3
  embedding   600 x 8, cell i % 3, batch (i / 3) % 2, centres 3 * (+-1 pattern), noise 0.4, batch 1 shifted +1.5

SOM / FlowSOM:
  check_som_defaults          [46] xdim 10, ydim 10, rlen 10, mst 1, alpha (0.05, 0.01), radius None, distf 2,
                              init False, initf None, map True, seed None; FlowSOM n_clusters 10, K None, H 100,
                              resample_proportion 0.9, linkage 'average'
  check_som_attributes        [49] xdim 4, ydim 3: codes_ 12 x 4; cluster_labels_ == labels_ (600); a row whose two
                              nearest codes differ by > 1e-3 in squared distance has the nearest code's label;
                              distances_ = sqrt(min d2) (1e-4 relative); predict(X[:50]) == labels_[:50];
                              fit_predict == labels_
  check_som_options           [50] online / gaussian / manhattan / mst 2; init 'pca' + distf 3 + radius (2, 0);
                              init True + initf 'pca' + cosine; given codes and importance: codes_ 12 x 4 finite;
                              map=False leaves cluster_labels_ and labels_ unset
  check_som_seed              [52] seed=5 and random_state=5 give the same codes_ bytes
  check_som_refusals          [51] xdim, distf, neighborhood, training, initf, alpha, importance, codes, "seed or
                              random_state" (the callable initf is a Python object: no Mojo form)
  check_flowsom_planted       [47] three planted populations: each population one metacluster, three distinct;
                              metaclustering_ (16) maps cluster_labels_ to metacluster_labels_ == labels_;
                              consensus_matrix_ 16 x 16 symmetric, diagonal 1, in [0, 1]; mst_edges_ 15 x 2 with
                              every code but the root joining once; mst_lengths_ 15; n_clusters_ 3; predict and
                              fit_predict == labels
  check_flowsom_options       [48] K=4, H=8, resample 0.75, ward, online: metaclusters in {0, 1}; refusals
                              n_clusters 20 of 9 codes, linkage 'median', resample_proportion 0, K 9
Harmony:
  check_harmony_defaults      [64] n_clusters None, theta 2, sigma 0.1, lamb None, alpha 0.2, epsilon_cluster 1e-3,
                              epsilon_harmony 1e-2, max_iter_harmony 10, max_iter_kmeans 4, block_size 0.05,
                              random_state 0
  check_harmony_attributes    [65] embedding_ 600 x 8; n_clusters_ 20 (round(600 / 30)); R_ 600 x 20 rows summing to
                              1 (1e-4); cluster_centers_ 20 x 8 of unit norm (1e-4); 1 <= n_iter_ <= 10; objective_
                              n_iter_ + 1 values; n_features_in_ 8; fit_transform == embedding_ bytes
  check_harmony_correction    [63] the mean per-cell batch shift falls below half, the closest cell centres stay above
                              half their distance
  check_harmony_covariates    [70] two numeric covariates (batch, i % 4) with theta (2, 1), lamb (1, 0.5), tau 5:
                              embedding_ 600 x 8, R_ 600 x 10 (the text-label covariate is a Python object: not here)
  check_harmony_seed          [69] random_state 4 twice: the same bytes
  check_harmony_refusals      [68] sigma 0, lamb 0, theta -1, block_size 0 and 1.5, max_iter_harmony 0, n_clusters 0
                              and 10000, theta of two values for one covariate, tau -1, alpha 0
  check_harmony_input_refusals [66] a batch one row short; a NaN in X
  check_harmony_reference     [67] reference_values=0 keeps batch 0's rows, moves batch 1's; [0] the same bytes; 7
                              refused "reference_values"; the default None

Moderate: 600-row fixtures; serial.
"""
from std.math import isfinite, nan
from checks.libm_ref import sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from std.memory import bitcast
from mojo_api.capi_extern import SCHEMA_VALUE_NONE, CAPI_DTYPE_TEXT, MEMBER_F32
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_y_rows_refusal, pb_fit_y2, pb_fit_y2_as, pb_fit_predict, pb_fit_transform, pb_call, pb_attr,
    pb_param, pb_made_fit_refusal, f64s, det, fl, same_values, all_close, has_words, shown, normals,
)


def _blobs(n: Int) -> List[Float32]:
    var centres: List[Float64] = [6.0, 0.0, -6.0, 3.0, -6.0, 6.0, 0.0, -3.0, 0.0, -6.0, 6.0, 0.0]
    var x = List[Float32](capacity=n * 4)
    for i in range(n):  # small-loop(a fixture's rows)
        var c = i % 3
        for j in range(4):  # small-loop(four features)
            x.append(Float32(centres[c * 4 + j] + 0.3 * det(i * 4 + j, 11)))
    return x^


def _som_kw(xdim: Int, ydim: Int, rlen: Int) -> Kw:
    var kw = Kw()
    kw.put_int(String("xdim"), xdim)
    kw.put_int(String("ydim"), ydim)
    kw.put_int(String("rlen"), rlen)
    return kw^


def _none(h: Int, key: String) raises -> Bool:
    return pb_param(h, key).kind == SCHEMA_VALUE_NONE


def check_som_defaults() raises:
    var h = pb_new0(String("SelfOrganizingMap"))
    try:
        require(pb_param(h, String("xdim")).number == 10.0, "xdim")
        require(pb_param(h, String("ydim")).number == 10.0, "ydim")
        require(pb_param(h, String("rlen")).number == 10.0, "rlen")
        require(pb_param(h, String("mst")).number == 1.0, "mst")
        var alpha = pb_param(h, String("alpha")).numbers.copy()
        require(same_values(alpha, fl(0.05, 0.01)), "alpha " + shown(alpha))
        require(_none(h, String("radius")), "radius is not None")
        require(pb_param(h, String("distf")).number == 2.0, "distf")
        require(pb_param(h, String("init")).number == 0.0, "init is not False")
        require(_none(h, String("initf")), "initf is not None")
        require(pb_param(h, String("map")).number == 1.0, "map is not True")
        require(_none(h, String("seed")), "seed is not None")
    finally:
        pb_free(h)
    var f = pb_new0(String("FlowSOM"))
    try:
        require(pb_param(f, String("n_clusters")).number == 10.0, "n_clusters")
        require(_none(f, String("K")), "K is not None")
        require(pb_param(f, String("H")).number == 100.0, "H")
        require(pb_param(f, String("resample_proportion")).number == 0.9, "resample_proportion")
        require(pb_param(f, String("linkage")).text == "average", "linkage")
    finally:
        pb_free(f)


def check_som_attributes() raises:
    var x = _blobs(600)
    var kw = _som_kw(4, 3, 5)
    kw.put_int(String("seed"), 1)
    var h = pb_new(String("SelfOrganizingMap"), kw)
    try:
        pb_fit(h, x, 600, 4, List[Float32]())
        var codes = pb_attr(h, String("codes_"))
        require(len(codes) == 48, "codes_ holds " + String(len(codes)) + " values, want 12 x 4")
        var labels = pb_attr(h, String("cluster_labels_"))
        require(len(labels) == 600, "cluster_labels_ holds " + String(len(labels)))
        require(same_values(pb_attr(h, String("labels_")), labels), "labels_ != cluster_labels_")
        var dist = pb_attr(h, String("distances_"))
        for i in range(600):  # small-loop(600 rows x 12 codes)
            var best = 1e300
            var second = 1e300
            var arg = -1
            for k in range(12):
                var d2 = 0.0
                for j in range(4):
                    d2 += (Float64(x[i * 4 + j]) - codes[k * 4 + j]) ** 2
                if d2 < best:
                    second = best
                    best = d2
                    arg = k
                elif d2 < second:
                    second = d2
            if second - best > 1e-3:
                require(labels[i] == Float64(arg), "row " + String(i) + " label " + String(labels[i])
                        + ", nearest code " + String(arg))
            require(abs(dist[i] - sqrt(best)) <= 1e-4 * sqrt(best) + 1e-5, "distances_[" + String(i) + "] "
                    + String(dist[i]) + ", want " + String(sqrt(best)))
        var head = List[Float32](capacity=200)
        for i in range(200):  # small-loop(50 rows)
            head.append(x[i])
        var pred = f64s(pb_call(h, String("predict"), head, 50, 4)[0])
        for i in range(50):  # small-loop(50 rows)
            require(pred[i] == labels[i], "predict row " + String(i))
        var again = pb_fit_predict(h, x, 600, 4, List[Float32]())
        require(same_values(again, labels), "fit_predict != labels_")
    finally:
        pb_free(h)


def check_som_options() raises:
    var x = _blobs(300)
    var failures = Failures()
    failures.ran = 5
    for which in range(4):  # small-loop(four option sets)
        var kw = _som_kw(4, 3, 2)
        kw.put_int(String("seed"), 2)
        if which == 0:
            kw.put_text(String("training"), String("online"))
            kw.put_text(String("neighborhood"), String("gaussian"))
            kw.put_text(String("distf"), String("manhattan"))
            kw.put_int(String("mst"), 2)
        elif which == 1:
            kw.put_text(String("init"), String("pca"))
            kw.put_int(String("distf"), 3)
            kw.put_numbers(String("radius"), fl(2.0, 0.0))
        elif which == 2:
            kw.put_bool(String("init"), True)
            kw.put_text(String("initf"), String("pca"))
            kw.put_text(String("distf"), String("cosine"))
        else:
            var given = List[Float64](capacity=48)
            for i in range(48):  # small-loop(12 rows of X)
                given.append(Float64(x[i]))
            kw.put_array(String("codes"), given^, 4)
            kw.put_array(String("importance"), fl(1.0, 2.0, 1.0, 0.5), 0)
        try:
            var h = pb_new(String("SelfOrganizingMap"), kw)
            try:
                pb_fit(h, x, 300, 4, List[Float32]())
                var codes = pb_attr(h, String("codes_"))
                require(len(codes) == 48, "codes_ holds " + String(len(codes)))
                for i in range(48):  # small-loop(48 values)
                    require(isfinite(codes[i]), "a non-finite code")
            finally:
                pb_free(h)
        except error:
            failures.note(String("option set ") + String(which), error)
    try:
        var kw = _som_kw(4, 3, 2)
        kw.put_bool(String("map"), False)
        var h = pb_new(String("SelfOrganizingMap"), kw)
        try:
            pb_fit(h, x, 300, 4, List[Float32]())
            var names: List[String] = ["cluster_labels_", "labels_"]
            for k in range(2):  # small-loop(two attributes)
                var unset = False
                try:
                    unset = len(pb_attr(h, names[k])) == 0
                except:
                    unset = True
                require(unset, names[k] + " is set with map=False")
        finally:
            pb_free(h)
    except error:
        failures.note(String("map=False"), error)
    failures.raise_if_any(String("SOM options"))


def check_som_seed() raises:
    var x = _blobs(300)
    var a_kw = _som_kw(3, 3, 3)
    a_kw.put_text(String("training"), String("online"))
    a_kw.put_int(String("seed"), 5)
    var b_kw = _som_kw(3, 3, 3)
    b_kw.put_text(String("training"), String("online"))
    b_kw.put_int(String("random_state"), 5)
    var a = pb_new(String("SelfOrganizingMap"), a_kw)
    var b = pb_new(String("SelfOrganizingMap"), b_kw)
    try:
        pb_fit(a, x, 300, 4, List[Float32]())
        pb_fit(b, x, 300, 4, List[Float32]())
        require(same_values(pb_attr(a, String("codes_")), pb_attr(b, String("codes_"))),
                "seed=5 and random_state=5 differ")
    finally:
        pb_free(a)
        pb_free(b)


def check_som_refusals() raises:
    var x = _blobs(50)
    var failures = Failures()
    failures.ran = 9
    for which in range(9):  # small-loop(nine refusals)
        var kw = Kw()
        var word = String("")
        if which == 0:
            kw = _som_kw(10, 10, 10)
            word = "xdim"
        else:
            kw = _som_kw(2, 2, 10)
            if which == 1:
                kw.put_int(String("distf"), 7)
                word = "distf"
            elif which == 2:
                kw.put_text(String("neighborhood"), String("mexican"))
                word = "neighborhood"
            elif which == 3:
                kw.put_text(String("training"), String("stochastic"))
                word = "training"
            elif which == 4:
                kw.put_bool(String("init"), True)
                word = "initf"
            elif which == 5:
                kw.put_float(String("alpha"), 0.05)
                word = "alpha"
            elif which == 6:
                kw.put_array(String("importance"), fl(1.0, 0.0, 1.0, 1.0), 0)
                word = "importance"
            elif which == 7:
                kw.put_array(String("codes"), List[Float64](length=12, fill=0.0), 4)
                word = "codes"
            else:
                kw.put_int(String("seed"), 1)
                kw.put_int(String("random_state"), 1)
                word = "seed or random_state"
        try:
            var said = pb_made_fit_refusal(String("SelfOrganizingMap"), kw, x, 50, 4, List[Float32]())
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(word, error)
    failures.raise_if_any(String("SOM refusals"))


def check_flowsom_planted() raises:
    var x = _blobs(600)
    var kw = _som_kw(4, 4, 5)
    kw.put_int(String("n_clusters"), 3)
    kw.put_int(String("H"), 30)
    kw.put_int(String("seed"), 3)
    var h = pb_new(String("FlowSOM"), kw)
    try:
        pb_fit(h, x, 600, 4, List[Float32]())
        var meta = pb_attr(h, String("metacluster_labels_"))
        require(len(meta) == 600, "metacluster_labels_ holds " + String(len(meta)))
        require(same_values(pb_attr(h, String("labels_")), meta), "labels_ != metacluster_labels_")
        var owner = List[Float64]()
        for c in range(3):  # small-loop(three populations)
            owner.append(meta[c])
            for i in range(c, 600, 3):  # small-loop(200 rows)
                require(meta[i] == meta[c], "population " + String(c) + " split across metaclusters")
        require(owner[0] != owner[1] and owner[0] != owner[2] and owner[1] != owner[2], "two populations share one")
        var per_code = pb_attr(h, String("metaclustering_"))
        require(len(per_code) == 16, "metaclustering_ holds " + String(len(per_code)))
        var cl = pb_attr(h, String("cluster_labels_"))
        for i in range(600):  # small-loop(600 rows)
            require(per_code[Int(cl[i])] == meta[i], "metaclustering_[cluster_labels_] != labels at " + String(i))
        var cons = pb_attr(h, String("consensus_matrix_"))
        require(len(cons) == 256, "consensus_matrix_ holds " + String(len(cons)))
        for i in range(16):  # small-loop(16 x 16)
            require(cons[i * 17] == 1.0, "consensus diagonal is not 1")
            for j in range(16):
                require(cons[i * 16 + j] == cons[j * 16 + i], "consensus_matrix_ is not symmetric")
                require(cons[i * 16 + j] >= 0.0 and cons[i * 16 + j] <= 1.0, "consensus outside [0, 1]")
        var edges = pb_attr(h, String("mst_edges_"))
        require(len(edges) == 30, "mst_edges_ holds " + String(len(edges)) + ", want 15 x 2")
        require(len(pb_attr(h, String("mst_lengths_"))) == 15, "mst_lengths_ is not 15 long")
        var joined = List[Int](length=16, fill=0)
        for e in range(15):  # small-loop(15 edges)
            joined[Int(edges[e * 2 + 1])] += 1
        for k in range(1, 16):  # small-loop(15 codes)
            require(joined[k] == 1, "code " + String(k) + " joins " + String(joined[k]) + " times")
        require(pb_attr(h, String("n_clusters_"))[0] == 3.0, "n_clusters_ is not 3")
        var head = List[Float32](capacity=160)
        for i in range(160):  # small-loop(40 rows)
            head.append(x[i])
        var pred = f64s(pb_call(h, String("predict"), head, 40, 4)[0])
        for i in range(40):  # small-loop(40 rows)
            require(pred[i] == meta[i], "predict row " + String(i))
        require(same_values(pb_fit_predict(h, x, 600, 4, List[Float32]()), meta), "fit_predict != labels_")
    finally:
        pb_free(h)


def check_flowsom_options() raises:
    var x = _blobs(300)
    var kw = _som_kw(3, 3, 2)
    kw.put_int(String("n_clusters"), 2)
    kw.put_int(String("K"), 4)
    kw.put_int(String("H"), 8)
    kw.put_float(String("resample_proportion"), 0.75)
    kw.put_text(String("linkage"), String("ward"))
    kw.put_text(String("training"), String("online"))
    kw.put_int(String("seed"), 1)
    var h = pb_new(String("FlowSOM"), kw)
    try:
        pb_fit(h, x, 300, 4, List[Float32]())
        var per_code = pb_attr(h, String("metaclustering_"))
        for i in range(len(per_code)):  # small-loop(nine codes)
            require(per_code[i] == 0.0 or per_code[i] == 1.0, "a metacluster outside {0, 1}")
    finally:
        pb_free(h)
    var failures = Failures()
    failures.ran = 4
    for which in range(4):  # small-loop(four refusals)
        var r = _som_kw(3, 3, 10)
        var word = String("")
        if which == 0:
            r.put_int(String("n_clusters"), 20)
            word = "n_clusters"
        elif which == 1:
            r.put_int(String("n_clusters"), 2)
            r.put_text(String("linkage"), String("median"))
            word = "linkage"
        elif which == 2:
            r.put_int(String("n_clusters"), 2)
            r.put_float(String("resample_proportion"), 0.0)
            word = "resample_proportion"
        else:
            r.put_int(String("n_clusters"), 2)
            r.put_int(String("K"), 9)
            word = "K"
        try:
            var said = pb_made_fit_refusal(String("FlowSOM"), r, x, 300, 4, List[Float32]())
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(word, error)
    failures.raise_if_any(String("FlowSOM refusals"))


# ---- Harmony

def _embedding() -> List[Float32]:
    """The old test's fixture (test_harmony.py `_embedding`): three cell types with centres drawn N(0, 3^2), noise
    N(0, 0.4^2), batch 1 shifted by 1.5 along every dimension; the draws from the shared fixed generator.
    Lane w31-bc (box job cpc1-0098, shift 2.19 of 4.24): the `det` lattice drew each centre's eight features as one
    value minus a constant step (the hash is linear in the index), so the three centres differed mostly along the
    all-ones direction, the very direction of the batch shift, and the cell types and the batch could not be told
    apart; its uniform spread was also smaller (centres 1.73, noise 0.23) than the old test's."""
    var draws = normals(24 + 600 * 8, 21)
    var z = List[Float32](capacity=600 * 8)
    for i in range(600):  # small-loop(600 rows)
        var c = i % 3
        var b = Float64((i // 3) % 2)
        for j in range(8):  # small-loop(eight features)
            z.append(Float32(3.0 * draws[c * 8 + j] + 0.4 * draws[24 + i * 8 + j] + 1.5 * b))
    return z^


def _batch() -> List[Float32]:
    var b = List[Float32](capacity=600)
    for i in range(600):  # small-loop(600 rows)
        b.append(Float32((i // 3) % 2))
    return b^


def _harmony(seed: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("random_state"), seed)
    return pb_new(String("Harmony"), kw)


def check_harmony_defaults() raises:
    var h = pb_new0(String("Harmony"))
    try:
        require(_none(h, String("n_clusters")), "n_clusters is not None")
        require(pb_param(h, String("theta")).number == 2.0, "theta")
        require(pb_param(h, String("sigma")).number == 0.1, "sigma")
        require(_none(h, String("lamb")), "lamb is not None")
        require(pb_param(h, String("alpha")).number == 0.2, "alpha")
        require(pb_param(h, String("epsilon_cluster")).number == 1e-3, "epsilon_cluster")
        require(pb_param(h, String("epsilon_harmony")).number == 1e-2, "epsilon_harmony")
        require(pb_param(h, String("max_iter_harmony")).number == 10.0, "max_iter_harmony")
        require(pb_param(h, String("max_iter_kmeans")).number == 4.0, "max_iter_kmeans")
        require(pb_param(h, String("block_size")).number == 0.05, "block_size")
        require(pb_param(h, String("random_state")).number == 0.0, "random_state")
        require(_none(h, String("reference_values")), "reference_values is not None")
    finally:
        pb_free(h)


def check_harmony_attributes() raises:
    var z = _embedding()
    var h = _harmony(0)
    var t = _harmony(0)
    try:
        pb_fit(h, z, 600, 8, _batch())
        var emb = pb_attr(h, String("embedding_"))
        require(len(emb) == 4800, "embedding_ holds " + String(len(emb)))
        require(pb_attr(h, String("n_clusters_"))[0] == 20.0, "n_clusters_ is not round(600 / 30)")
        var r = pb_attr(h, String("R_"))
        require(len(r) == 12000, "R_ holds " + String(len(r)) + ", want 600 x 20")
        for i in range(600):  # small-loop(600 rows)
            var s = 0.0
            for k in range(20):
                s += r[i * 20 + k]
            require(abs(s - 1.0) <= 1e-4, "R_ row " + String(i) + " sums to " + String(s))
        var centres = pb_attr(h, String("cluster_centers_"))
        require(len(centres) == 160, "cluster_centers_ holds " + String(len(centres)))
        for k in range(20):  # small-loop(20 centres)
            var nrm = 0.0
            for j in range(8):
                nrm += centres[k * 8 + j] ** 2
            require(abs(sqrt(nrm) - 1.0) <= 1e-4, "centre " + String(k) + " norm " + String(sqrt(nrm)))
        var it = pb_attr(h, String("n_iter_"))[0]
        require(it >= 1.0 and it <= 10.0, "n_iter_ " + String(it))
        require(len(pb_attr(h, String("objective_"))) == Int(it) + 1, "objective_ is not n_iter_ + 1 long")
        require(pb_attr(h, String("n_features_in_"))[0] == 8.0, "n_features_in_ is not 8")
        var out = pb_fit_transform(t, z, 600, 8, _batch(), 8)
        require(same_values(out, emb), "fit_transform is not embedding_'s bytes")
    finally:
        pb_free(h)
        pb_free(t)


def _shift(x: List[Float64]) -> Float64:
    """The mean over cells of |mean(batch 1) - mean(batch 0)| (the old test's shift)."""
    var total = 0.0
    for c in range(3):  # small-loop(three cells)
        var m0 = List[Float64](length=8, fill=0.0)
        var m1 = List[Float64](length=8, fill=0.0)
        var n0 = 0
        var n1 = 0
        for i in range(c, 600, 3):  # small-loop(200 rows)
            if (i // 3) % 2 == 1:
                n1 += 1
                for j in range(8):
                    m1[j] += x[i * 8 + j]
            else:
                n0 += 1
                for j in range(8):
                    m0[j] += x[i * 8 + j]
        var d = 0.0
        for j in range(8):  # small-loop(eight features)
            d += (m1[j] / Float64(n1) - m0[j] / Float64(n0)) ** 2
        total += sqrt(d)
    return total / 3.0


def _spread(x: List[Float64]) -> Float64:
    """The smallest distance between two cells' means."""
    var means = List[Float64](length=24, fill=0.0)
    for i in range(600):  # small-loop(600 rows)
        for j in range(8):
            means[(i % 3) * 8 + j] += x[i * 8 + j] / 200.0
    var best = 1e300
    for a in range(3):  # small-loop(three pairs)
        for b in range(a + 1, 3):
            var d = 0.0
            for j in range(8):
                d += (means[a * 8 + j] - means[b * 8 + j]) ** 2
            best = min(best, sqrt(d))
    return best


def check_harmony_correction() raises:
    var z = _embedding()
    var h = _harmony(0)
    try:
        var emb = pb_fit_transform(h, z, 600, 8, _batch(), 8)
        var before = List[Float64](capacity=4800)
        for i in range(4800):  # small-loop(4800 cells)
            before.append(Float64(z[i]))
        if not (_shift(emb) < 0.5 * _shift(before)):
            # the run's own convergence beside the shift (what settles a fixture from a quality loss)
            raise Error("the batch shift " + String(_shift(emb)) + " is not below half of " + String(_shift(before))
                        + " (n_iter_ " + shown(pb_attr(h, String("n_iter_"))) + ", objective_ "
                        + shown(pb_attr(h, String("objective_"))) + ")")
        require(_spread(emb) > 0.5 * _spread(before), "the cells merged: " + String(_spread(emb)))
    finally:
        pb_free(h)


def check_harmony_covariates() raises:
    var z = _embedding()
    var two = List[Float32](capacity=1200)
    for i in range(600):  # small-loop(600 rows)
        two.append(Float32((i // 3) % 2))
        two.append(Float32(i % 4))
    var kw = Kw()
    kw.put_int(String("n_clusters"), 10)
    kw.put_numbers(String("theta"), fl(2.0, 1.0))
    kw.put_numbers(String("lamb"), fl(1.0, 0.5))
    kw.put_float(String("tau"), 5.0)
    kw.put_int(String("max_iter_harmony"), 2)
    kw.put_int(String("random_state"), 3)
    var h = pb_new(String("Harmony"), kw)
    try:
        pb_fit_y2(h, z, 600, 8, two, 2)
        require(len(pb_attr(h, String("embedding_"))) == 4800, "embedding_ is not 600 x 8")
        require(len(pb_attr(h, String("R_"))) == 6000, "R_ is not 600 x 10")
        # the same two covariates column by column (R's, Julia's and MATLAB's matrices), as float32 and as texts whose
        # code-point order is the numbers' ("0" .. "3"): the same codes, so the same embedding
        var want = pb_attr(h, String("embedding_"))
        var numbers = List[UInt8](capacity=4800)
        var texts = List[UInt8](capacity=2400)
        for c in range(2):  # small-loop(two covariates)
            for i in range(600):  # small-loop(600 rows)
                var bits = bitcast[DType.uint32](two[i * 2 + c])
                for k in range(4):  # small-loop(one little-endian float32)
                    numbers.append(UInt8((bits >> UInt32(8 * k)) & UInt32(255)))
                texts.append(UInt8(48 + Int(two[i * 2 + c])))
                texts.append(UInt8(0))
        pb_fit_y2_as(h, z, 600, 8, numbers, 2, MEMBER_F32 | 256)
        require(same_values(pb_attr(h, String("embedding_")), want), "a column-major batch of numbers differs")
        pb_fit_y2_as(h, z, 600, 8, texts, 2, CAPI_DTYPE_TEXT | 256)
        require(same_values(pb_attr(h, String("embedding_")), want), "a column-major batch of texts differs")
    finally:
        pb_free(h)


def check_harmony_seed() raises:
    var z = _embedding()
    var a = _harmony(4)
    var b = _harmony(4)
    try:
        var ea = pb_fit_transform(a, z, 600, 8, _batch(), 8)
        var eb = pb_fit_transform(b, z, 600, 8, _batch(), 8)
        require(same_values(ea, eb), "random_state 4 twice differs")
    finally:
        pb_free(a)
        pb_free(b)


def check_harmony_refusals() raises:
    var z = _embedding()
    var failures = Failures()
    failures.ran = 11
    for which in range(11):  # small-loop(eleven refusals)
        var kw = Kw()
        if which == 0:
            kw.put_float(String("sigma"), 0.0)
        elif which == 1:
            kw.put_float(String("lamb"), 0.0)
        elif which == 2:
            kw.put_float(String("theta"), -1.0)
        elif which == 3:
            kw.put_float(String("block_size"), 0.0)
        elif which == 4:
            kw.put_float(String("block_size"), 1.5)
        elif which == 5:
            kw.put_int(String("max_iter_harmony"), 0)
        elif which == 6:
            kw.put_int(String("n_clusters"), 0)
        elif which == 7:
            kw.put_int(String("n_clusters"), 10000)
        elif which == 8:
            kw.put_numbers(String("theta"), fl(1.0, 2.0))
        elif which == 9:
            kw.put_float(String("tau"), -1.0)
        else:
            kw.put_float(String("alpha"), 0.0)
        try:
            var said = pb_made_fit_refusal(String("Harmony"), kw, z, 600, 8, _batch())
            require(has_words(said, "ValueError"), "'" + said + "'")
        except error:
            failures.note(kw.keys[0], error)
    failures.raise_if_any(String("Harmony refusals"))


def check_harmony_input_refusals() raises:
    var z = _embedding()
    var h = pb_new0(String("Harmony"))
    try:
        var short = _batch()
        _ = short.pop()
        # y of ITS OWN 599 rows (pb_fit gives y X's 600 rows, so the core read one value past the list and fitted)
        var said_short = pb_fit_y_rows_refusal(h, z, 600, 8, short)
        require(said_short.byte_length() > 0, "a batch one row short was fitted")
        var bad = _embedding()
        bad[0] = nan[DType.float32]()
        var said = String("")
        try:
            pb_fit(h, bad, 600, 8, _batch())
        except error:
            said = String(error)
        require(has_words(said, "ValueError"), "a NaN in X: '" + said + "'")
    finally:
        pb_free(h)


def check_harmony_reference() raises:
    var z = _embedding()
    var kw = Kw()
    kw.put_int(String("reference_values"), 0)
    kw.put_int(String("random_state"), 0)
    var h = pb_new(String("Harmony"), kw)
    var kw2 = Kw()
    kw2.put_numbers(String("reference_values"), fl(0.0))
    kw2.put_int(String("random_state"), 0)
    var h2 = pb_new(String("Harmony"), kw2)
    try:
        pb_fit(h, z, 600, 8, _batch())
        var emb = pb_attr(h, String("embedding_"))
        var moved = False
        for i in range(600):  # small-loop(600 rows)
            for j in range(8):
                if (i // 3) % 2 == 0:
                    require(emb[i * 8 + j] == Float64(z[i * 8 + j]), "a reference row moved at " + String(i))
                elif emb[i * 8 + j] != Float64(z[i * 8 + j]):
                    moved = True
        require(moved, "batch 1 was not corrected")
        pb_fit(h2, z, 600, 8, _batch())
        require(same_values(pb_attr(h2, String("embedding_")), emb), "reference_values=[0] differs from 0")
    finally:
        pb_free(h)
        pb_free(h2)
    var bad = Kw()
    bad.put_int(String("reference_values"), 7)
    bad.put_int(String("random_state"), 0)
    var said = pb_made_fit_refusal(String("Harmony"), bad, z, 600, 8, _batch())
    require(has_words(said, "reference_values"), "reference_values=7: '" + said + "'")


def run_checks() raises:
    var failures = Failures()
    failures.ran = 15
    try:
        check_som_defaults()
    except error:
        failures.note(String("som_defaults"), error)
    try:
        check_som_attributes()
    except error:
        failures.note(String("som_attributes"), error)
    try:
        check_som_options()
    except error:
        failures.note(String("som_options"), error)
    try:
        check_som_seed()
    except error:
        failures.note(String("som_seed"), error)
    try:
        check_som_refusals()
    except error:
        failures.note(String("som_refusals"), error)
    try:
        check_flowsom_planted()
    except error:
        failures.note(String("flowsom_planted"), error)
    try:
        check_flowsom_options()
    except error:
        failures.note(String("flowsom_options"), error)
    try:
        check_harmony_defaults()
    except error:
        failures.note(String("harmony_defaults"), error)
    try:
        check_harmony_attributes()
    except error:
        failures.note(String("harmony_attributes"), error)
    try:
        check_harmony_correction()
    except error:
        failures.note(String("harmony_correction"), error)
    try:
        check_harmony_covariates()
    except error:
        failures.note(String("harmony_covariates"), error)
    try:
        check_harmony_seed()
    except error:
        failures.note(String("harmony_seed"), error)
    try:
        check_harmony_refusals()
    except error:
        failures.note(String("harmony_refusals"), error)
    try:
        check_harmony_input_refusals()
    except error:
        failures.note(String("harmony_input_refusals"), error)
    try:
        check_harmony_reference()
    except error:
        failures.note(String("harmony_reference"), error)
    failures.raise_if_any(String("parity_b xcluster"))


def test_som_defaults() raises:
    check_som_defaults()


def test_som_attributes() raises:
    check_som_attributes()


def test_som_options() raises:
    check_som_options()


def test_som_seed() raises:
    check_som_seed()


def test_som_refusals() raises:
    check_som_refusals()


def test_flowsom_planted() raises:
    check_flowsom_planted()


def test_flowsom_options() raises:
    check_flowsom_options()


def test_harmony_defaults() raises:
    check_harmony_defaults()


def test_harmony_attributes() raises:
    check_harmony_attributes()


def test_harmony_correction() raises:
    check_harmony_correction()


def test_harmony_covariates() raises:
    check_harmony_covariates()


def test_harmony_seed() raises:
    check_harmony_seed()


def test_harmony_refusals() raises:
    check_harmony_refusals()


def test_harmony_input_refusals() raises:
    check_harmony_input_refusals()


def test_harmony_reference() raises:
    check_harmony_reference()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
