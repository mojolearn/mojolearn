# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_leiden_suite.mojo and its wrapper
# parity_b_leiden_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""LEIDEN AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_leiden tests with no successor check
(parity-audit-E chunk 8), on a dense adjacency X, driven by name (checks/native_tests/parity_b_common.mojo). The
kernels' numerics are checks/native_tests/x_neighbors_leiden_check.mojo; these are the estimator's parameters,
attributes and refusals. References are the old test's hand values:

  check_defaults                 get_params: resolution 1.0, objective_function 'modularity', n_iterations -1,
                                 random_state 0
  check_two_triangles            two triangles joined by one edge: labels_ [0, 0, 0, 1, 1, 1], n_communities_ 2,
                                 quality_ 2 (3/7 - 1/4) to 1e-5, n_iterations_ >= 1
  check_kl_partition_types       resolution None; Significance (unweighted) 6 ln(15/7) = 4.5728403144 and Surprise
                                 7 [(6/7) ln(15/7) + (1/7) ln(5/21)] = 3.1377557897 (rel 1e-4) under each of leidenalg's
                                 spellings, the triangles split in two
  check_refusals                 an asymmetric X is served: a directed graph by default, and with directed=False the
                                 graph of A + A^T; refused: objective_function='potts', n_iterations=0, an all-zero X ("no edges"), a 3 x 4 X, Significance / Surprise /
                                 ModularityVertexPartition with a resolution ("has no resolution"), weighted
                                 Significance ("unweighted graphs"), directed='yes'
  check_names_and_resolution     leidenalg's partition-type names give their word's labels and quality (at resolution
                                 0.5; ModularityVertexPartition, which takes none, at None against 1.0); resolution
                                 None == 1.0; the same random_state twice gives the same labels; CPM at resolution
                                 2.0 has at least as many communities as at 0.05; directed None / True / False the
                                 same labels; use_weights=False on a weighted X == the fit of its 0 / 1 pattern

Fixtures: the two triangles (6 nodes) and three blocks of four (12 nodes, weights 1..3 inside, one edge of weight 1
between consecutive blocks). Light; serial.
"""
from checks.libm_ref import log
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_refusal, pb_attr, pb_param, pb_made_fit_refusal,
    same_values, has_words, shown,
)
from mojo_api.capi_extern import SCHEMA_VALUE_TEXT


def _two_triangles() -> List[Float32]:
    var a = List[Float32](length=36, fill=Float32(0.0))
    var edges: List[Int] = [0, 1, 0, 2, 1, 2, 3, 4, 3, 5, 4, 5, 2, 3]
    for e in range(7):  # small-loop(seven edges)
        var i = edges[2 * e]
        var j = edges[2 * e + 1]
        a[i * 6 + j] = 1.0
        a[j * 6 + i] = 1.0
    return a^


def _blocks(weighted: Bool) -> List[Float32]:
    var n = 12
    var a = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):  # small-loop(fixture)
        for j in range(i + 1, n):  # small-loop(fixture)
            var w = Float32(0.0)
            if i // 4 == j // 4:
                w = Float32(1 + (i + j) % 3) if weighted else Float32(1.0)
            elif j == i + 1:
                w = Float32(1.0)  # 3-4 and 7-8: one edge between consecutive blocks
            a[i * n + j] = w
            a[j * n + i] = w
    return a^


struct _Fit(Movable):
    var labels: List[Float64]
    var quality: Float64
    var count: Int

    def __init__(out self):
        self.labels = List[Float64]()
        self.quality = 0.0
        self.count = 0


def _fit_leiden(kw: Kw, a: List[Float32], n: Int) raises -> _Fit:
    """labels_, quality_ and n_communities_ of a Leiden fit."""
    var h = pb_new(String("Leiden"), kw)
    var out = _Fit()
    try:
        pb_fit(h, a, n, n, List[Float32]())
        out.labels = pb_attr(h, String("labels_"))
        out.quality = pb_attr(h, String("quality_"))[0]
        out.count = Int(pb_attr(h, String("n_communities_"))[0])
    finally:
        pb_free(h)
    return out^


def check_defaults() raises:
    var h = pb_new0(String("Leiden"))
    try:
        require(pb_param(h, String("resolution")).number == 1.0, "resolution is not 1.0")
        var obj = pb_param(h, String("objective_function"))
        require(obj.kind == SCHEMA_VALUE_TEXT and obj.text == "modularity", "objective_function is '" + obj.text + "'")
        require(pb_param(h, String("n_iterations")).integer == -1, "n_iterations is not -1")
        require(pb_param(h, String("random_state")).integer == 0, "random_state is not 0")
    finally:
        pb_free(h)


def check_two_triangles() raises:
    var h = pb_new0(String("Leiden"))
    try:
        pb_fit(h, _two_triangles(), 6, 6, List[Float32]())
        var labels = pb_attr(h, String("labels_"))
        var want: List[Float64] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        require(same_values(labels, want), "labels_ " + shown(labels))
        require(pb_attr(h, String("n_communities_"))[0] == 2.0, "n_communities_ is not 2")
        var q = pb_attr(h, String("quality_"))[0]
        require(abs(q - 2.0 * (3.0 / 7.0 - 0.25)) < 1e-5, "quality_ " + String(q) + ", want 2 (3/7 - 1/4)")
        require(pb_attr(h, String("n_iterations_"))[0] >= 1.0, "n_iterations_ below 1")
    finally:
        pb_free(h)


def check_kl_partition_types() raises:
    var names: List[String] = [String("SignificanceVertexPartition"), String("significance"), String("Significance"),
                               String("SurpriseVertexPartition"), String("surprise"), String("Surprise")]
    var weights: List[Bool] = [False, False, False, True, True, False]
    var significance = 6.0 * log(15.0 / 7.0)
    var surprise = 7.0 * ((6.0 / 7.0) * log(15.0 / 7.0) + (1.0 / 7.0) * log(5.0 / 21.0))
    var want_labels: List[Float64] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var failures = Failures()
    for k in range(len(names)):  # small-loop(six spellings)
        failures.ran += 1
        try:
            var kw = Kw()
            kw.put_none(String("resolution"))
            kw.put_text(String("objective_function"), names[k])
            kw.put_bool(String("use_weights"), weights[k])
            var got = _fit_leiden(kw, _two_triangles(), 6)
            require(got.count == 2, "n_communities_ " + String(got.count))
            require(same_values(got.labels, want_labels), "labels_ " + shown(got.labels))
            var expected = significance if k < 3 else surprise
            require(abs(got.quality - expected) < 1e-4 * expected, "quality_ " + String(got.quality) + ", want "
                    + String(expected))
        except error:
            failures.note(names[k], error)
    failures.raise_if_any(String("Significance / Surprise on two triangles"))


def _refused(kw: Kw, a: List[Float32], rows: Int, cols: Int) raises -> String:
    return pb_made_fit_refusal(String("Leiden"), kw, a, rows, cols, List[Float32]())


def check_refusals() raises:
    var failures = Failures()
    var t = _two_triangles()
    failures.ran = 10
    try:
        # leidenalg's ModularityVertexPartition takes no resolution_parameter (7397f0671d)
        var kw = Kw()
        kw.put_text(String("objective_function"), String("ModularityVertexPartition"))
        kw.put_float(String("resolution"), 0.5)
        var said = _refused(kw, t, 6, 6)
        require(has_words(said, "ModularityVertexPartition has no resolution"), "'" + said + "'")
    except error:
        failures.note(String("ModularityVertexPartition with resolution 0.5"), error)
    try:
        var kw = Kw()
        kw.put_text(String("objective_function"), String("potts"))
        var said = _refused(kw, t, 6, 6)
        require(has_words(said, "objective_function must be 'modularity', 'CPM', 'RBER'"), "'" + said + "'")
    except error:
        failures.note(String("objective_function='potts'"), error)
    try:
        var kw = Kw()
        kw.put_int(String("n_iterations"), 0)
        var said = _refused(kw, t, 6, 6)
        require(has_words(said, "n_iterations must be a positive integer"), "'" + said + "'")
    except error:
        failures.note(String("n_iterations=0"), error)
    try:
        var bad = t.copy()
        bad[1] = 2.0
        var both = List[Float32](length=36, fill=Float32(0.0))
        for i in range(6):  # small-loop(six nodes)
            for j in range(6):  # small-loop(six nodes)
                both[i * 6 + j] = bad[i * 6 + j] + bad[j * 6 + i]
        var directed = Kw()
        directed.put_bool(String("directed"), True)
        var undirected = Kw()
        undirected.put_bool(String("directed"), False)
        var unsaid = _fit_leiden(Kw(), bad, 6)
        var told = _fit_leiden(directed, bad, 6)
        var added = _fit_leiden(undirected, bad, 6)
        var summed = _fit_leiden(Kw(), both, 6)
        var want: List[Float64] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        require(same_values(unsaid.labels, want) and same_values(added.labels, want),
                "labels_ " + shown(unsaid.labels) + " and with directed=False " + shown(added.labels))
        require(unsaid.quality == told.quality and same_values(told.labels, want),
                "directed None is not directed=True on an asymmetric X")
        require(abs(added.quality - summed.quality) < 1e-6, "directed=False " + String(added.quality)
                + ", the fit of A + A^T " + String(summed.quality))
    except error:
        failures.note(String("an asymmetric X"), error)
    try:
        var zeros = List[Float32](length=16, fill=Float32(0.0))
        var said = _refused(Kw(), zeros, 4, 4)
        require(has_words(said, "no edges"), "'" + said + "'")
    except error:
        failures.note(String("an all-zero X"), error)
    try:
        var rect = List[Float32](length=12, fill=Float32(0.0))
        var said = _refused(Kw(), rect, 3, 4)
        require(said.byte_length() > 0, "a 3 x 4 X was fitted")
    except error:
        failures.note(String("a 3 x 4 X"), error)
    try:
        var kw = Kw()
        kw.put_text(String("objective_function"), String("Significance"))
        kw.put_bool(String("use_weights"), False)
        kw.put_float(String("resolution"), 0.5)
        var said = _refused(kw, t, 6, 6)
        require(has_words(said, "has no resolution"), "'" + said + "'")
    except error:
        failures.note(String("Significance with resolution 0.5"), error)
    try:
        var kw = Kw()
        kw.put_text(String("objective_function"), String("Surprise"))
        kw.put_float(String("resolution"), 2.0)
        var said = _refused(kw, t, 6, 6)
        require(has_words(said, "has no resolution"), "'" + said + "'")
    except error:
        failures.note(String("Surprise with resolution 2.0"), error)
    try:
        var kw = Kw()
        kw.put_text(String("objective_function"), String("SignificanceVertexPartition"))
        var said = _refused(kw, t, 6, 6)
        require(has_words(said, "unweighted graphs"), "'" + said + "'")
    except error:
        failures.note(String("weighted Significance"), error)
    try:
        var kw = Kw()
        kw.put_text(String("directed"), String("yes"))
        var said = _refused(kw, t, 6, 6)
        require(said.byte_length() > 0, "directed='yes' was fitted")
    except error:
        failures.note(String("directed='yes'"), error)
    failures.raise_if_any(String("Leiden refusals"))


def check_names_and_resolution() raises:
    var a = _blocks(True)
    var failures = Failures()
    var spellings: List[String] = [String("RBConfigurationVertexPartition"), String("rbconfiguration"),
                                   String("ModularityVertexPartition"), String("CPMVertexPartition")]
    var words: List[String] = [String("modularity"), String("modularity"), String("modularity"), String("CPM")]
    for k in range(4):  # small-loop(four partition-type names)
        failures.ran += 1
        try:
            # ModularityVertexPartition has no resolution: None there, 1.0 for the word it is compared with
            var fixed = spellings[k] == "ModularityVertexPartition"
            var named = Kw()
            if fixed:
                named.put_none(String("resolution"))
            else:
                named.put_float(String("resolution"), 0.5)
            named.put_text(String("objective_function"), spellings[k])
            var plain = Kw()
            plain.put_float(String("resolution"), 1.0 if fixed else 0.5)
            plain.put_text(String("objective_function"), words[k])
            var x = _fit_leiden(named, a, 12)
            var y = _fit_leiden(plain, a, 12)
            require(same_values(x.labels, y.labels) and x.quality == y.quality,
                    "labels / quality differ from '" + words[k] + "'")
        except error:
            failures.note(spellings[k], error)
    failures.ran += 1
    try:
        var none = Kw()
        none.put_none(String("resolution"))
        var one = Kw()
        one.put_float(String("resolution"), 1.0)
        var x = _fit_leiden(none, a, 12)
        var y = _fit_leiden(one, a, 12)
        require(same_values(x.labels, y.labels) and x.quality == y.quality, "resolution None differs from 1.0")
    except error:
        failures.note(String("resolution None"), error)
    failures.ran += 1
    try:
        var s1 = Kw()
        s1.put_int(String("random_state"), 11)
        var s2 = Kw()
        s2.put_int(String("random_state"), 11)
        var r1 = _fit_leiden(s1, a, 12)
        var r2 = _fit_leiden(s2, a, 12)
        require(same_values(r1.labels, r2.labels), "random_state 11 twice differs")
    except error:
        failures.note(String("random_state"), error)
    failures.ran += 1
    try:
        var coarse = Kw()
        coarse.put_float(String("resolution"), 0.05)
        coarse.put_text(String("objective_function"), String("CPM"))
        var fine = Kw()
        fine.put_float(String("resolution"), 2.0)
        fine.put_text(String("objective_function"), String("CPM"))
        var c = _fit_leiden(coarse, a, 12).count
        var f = _fit_leiden(fine, a, 12).count
        require(f >= c, "CPM at 2.0 has " + String(f) + " communities, at 0.05 " + String(c))
    except error:
        failures.note(String("CPM resolution"), error)
    failures.ran += 1
    try:
        var base_fit = _fit_leiden(Kw(), a, 12)
        for d in range(3):  # small-loop(None, True, False)
            var kw = Kw()
            if d == 0:
                kw.put_none(String("directed"))
            else:
                kw.put_bool(String("directed"), d == 1)
            var each = _fit_leiden(kw, a, 12)
            require(same_values(each.labels, base_fit.labels), "directed form " + String(d) + " differs")
    except error:
        failures.note(String("directed"), error)
    failures.ran += 1
    try:
        var unw = Kw()
        unw.put_bool(String("use_weights"), False)
        var pattern = _blocks(False)
        var u = _fit_leiden(unw, a, 12)
        var p = _fit_leiden(Kw(), pattern, 12)
        require(same_values(u.labels, p.labels),
                "use_weights=False differs from the fit of the 0 / 1 pattern")
    except error:
        failures.note(String("use_weights=False"), error)
    failures.raise_if_any(String("Leiden names and resolution"))


def run_checks() raises:
    var failures = Failures()
    var labels: List[String] = [String("defaults"), String("two_triangles"), String("kl_partition_types"),
                                String("refusals"), String("names_and_resolution")]
    for i in range(len(labels)):  # small-loop(the family's checks)
        failures.ran += 1
        try:
            if i == 0:
                check_defaults()
            elif i == 1:
                check_two_triangles()
            elif i == 2:
                check_kl_partition_types()
            elif i == 3:
                check_refusals()
            else:
                check_names_and_resolution()
        except error:
            failures.note(labels[i], error)
    failures.raise_if_any(String("parity_b leiden"))


def test_defaults() raises:
    check_defaults()


def test_two_triangles() raises:
    check_two_triangles()


def test_kl_partition_types() raises:
    check_kl_partition_types()


def test_refusals() raises:
    check_refusals()


def test_names_and_resolution() raises:
    check_names_and_resolution()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
