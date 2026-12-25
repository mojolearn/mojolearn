# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""KMeans, IsolationForest, IncrementalPCA and IVFIndex at the public boundary (lane checks-a, 2026-12-09; suite
module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Rows the parity audit marked MISSING in
the old tests test_kmeans_native_boundary, test_host_model_kmeans, test_host_iforest_native, test_ipca_native_boundary
and test_ivf_boundary (archive/python-tests-disaster-20261209 python_capi/tests/test_parity_*.py). Through the typed
Mojo API (mojo_api/estimators_generated.mojo).

    0  KMeans(2) on two groups of three rows: predict, fit_predict and the labels split the groups (rows 0-2 one
       label, 3-5 the other); fit_transform is (6, 2); a NaN query is refused and the centres are unchanged; a
       callable init is accepted by name and refused at fit, "init is a name or an int code"
    1  KMeans save: the same fit saves to the same bytes (twice, and from a second fit of the same seed); load keeps
       the centres' bits, n_clusters, init and metric; a file cut in half is refused
    2  IsolationForest: 4 trees grown to 10 by warm_start score as a fit of 10, fewer trees are refused in
       scikit-learn's words, verbose=1 changes nothing; fit_predict equals
       fit then predict; an unfitted predict, a 3-wide query and an empty query are refused
    3  IncrementalPCA: partial_fit of 3 rows then 3 more gives n_components_ 3 (min(rows, features)) and
       n_samples_seen_ 3 then 6; a 4-wide query after a 3-feature fit is refused
    4  IVFIndex: search of 8 queries at k=5 answers distances and indices of (8, 5) and n_candidates_ of 8;
       metric='euclidean' and metric=1 are accepted; a 16-row index searched at k=20 answers (8, 20); search before
       fit, a 3-wide query and n_probes above n_lists are refused; numeric_mode_used is the library's mode
"""
from std.collections import Optional
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, same_bytes, same_f32, same_i32, is_text, linked_mode_name,
)
from mojo_api.member import Member, Value, NamedOutputs, named_int
from mojo_api.estimators_generated import KMeans, IsolationForest, IncrementalPCA, IVFIndex
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, SCHEMA_VALUE_CALLABLE

comptime PARITY_MODELS_CASES = 5


def _six() -> List[Float32]:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 10.0, 10.0, 11.0, 10.0, 10.0, 11.0]
    return x^


def _split(labels: List[Int32]) -> Bool:
    return (len(labels) == 6 and labels[0] == labels[1] and labels[1] == labels[2] and labels[3] == labels[4]
            and labels[4] == labels[5] and labels[0] != labels[3])


def _kmeans() raises:
    var km = KMeans(2, random_state=0)
    km.fit(_six(), 6, 2)
    require(_split(km.predict(_six(), 6, 2)), "KMeans predict does not split the two groups")
    var other = KMeans(2, random_state=0)
    require(_split(other.fit_predict(_six(), 6, 2)), "KMeans fit_predict does not split the two groups")
    var third = KMeans(2, random_state=0)
    require(len(third.fit_transform(_six(), 6, 2)) == 12, "KMeans fit_transform is not (6, 2)")
    var centers = km.cluster_centers_()
    var q: List[Float32] = [1.0, 2.0]
    q[1] = nan[DType.float32]()
    var problem = String("")
    try:
        _ = km.predict(q, 1, 2)
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "KMeans admitted a NaN query")
    require(same_f32(km.cluster_centers_(), centers), "a refused query changed the centres")
    # a callable init is accepted by name and refused at its stage, fit (the schema's kmeans.json init, as
    # scikit-learn validates at fit), in the parameter's words naming what it takes (AGENTS.md "Parameters are what
    # people expect"); the old Python door's construction words were Python's own, not the core's
    var cb = SchemaValue(SCHEMA_VALUE_CALLABLE, 0.0, String("<function init>"))
    var with_cb = Member(String("KMeans"), one_key("init"), one_value(cb^))
    var data = _six()
    var refused = String("")
    try:
        with_cb.fit(MemberMatrix(Int(data.unsafe_ptr()), 6, 2, MEMBER_F32), MemberMatrix(), MemberMatrix(), 0)
    except error:
        refused = String(error)
    _ = len(data)
    expect_words(refused, "init is a name or an int code", "KMeans(init=<callable>).fit")


def _kmeans_files() raises:
    var a = KMeans(2, random_state=0)
    a.fit(_six(), 6, 2)
    var b = KMeans(2, random_state=0)
    b.fit(_six(), 6, 2)
    var bytes = a.save_bytes()
    require(same_bytes(bytes, a.save_bytes()), "saving the same model twice gives other bytes")
    require(same_bytes(bytes, b.save_bytes()), "two fits of the same seed save other bytes")
    var back = KMeans.load(bytes)
    require(same_f32(back.cluster_centers_(), a.cluster_centers_()), "load changed the centres' bits")
    require(Int(back.member.get_param("n_clusters").number) == 2, "load lost n_clusters")
    require(is_text(back.member.get_param("init"), String("k-means++")), "load lost init")
    require(is_text(back.member.get_param("metric"), String("euclidean")), "load lost metric")
    var half = List[UInt8]()
    for i in range(len(bytes) // 2):  # small-loop(half a small file)
        half.append(bytes[i])
    var cut = String("")
    try:
        _ = Member.load(half)
    except error:
        cut = String(error)
    require(cut.byte_length() > 0, "a KMeans file cut in half was loaded")


def _same_scores(a: List[Float64], b: List[Float64], what: String) raises:
    require(len(a) == 6 and len(b) == 6, what + ": not six scores")
    for i in range(6):  # small-loop(six rows)
        require(a[i] == b[i], what + ": row " + String(i) + " scores " + String(a[i]) + " against " + String(b[i]))


def _iforest() raises:
    # scikit-learn's warm_start (fa3e5ab330; it was refused): 4 trees, then a fit at n_estimators=10 grows six more,
    # and the forest is the one a single fit of 10 trees grows; verbose is accepted and changes nothing
    var cold = IsolationForest(n_estimators=10, random_state=Optional[Int](0))
    cold.fit(_six(), 6, 2)
    var want = cold.score_samples(_six(), 6, 2)
    var warm = IsolationForest(n_estimators=4, random_state=Optional[Int](0), warm_start=True)
    warm.fit(_six(), 6, 2)
    warm.member.set_params(one_key("n_estimators"), one_value(named_int(10)))
    warm.fit(_six(), 6, 2)
    _same_scores(warm.score_samples(_six(), 6, 2), want, "IsolationForest grown by warm_start")
    warm.member.set_params(one_key("n_estimators"), one_value(named_int(3)))
    var fewer = String("")
    try:
        warm.fit(_six(), 6, 2)
    except error:
        fewer = String(error)
    expect_words(fewer, "must be larger or equal to len(estimators_)=10", "a warm fit of fewer trees")
    var loud = IsolationForest(n_estimators=10, random_state=Optional[Int](0), verbose=1)
    loud.fit(_six(), 6, 2)
    _same_scores(loud.score_samples(_six(), 6, 2), want, "IsolationForest(verbose=1)")
    var a = IsolationForest(n_estimators=10, random_state=Optional[Int](0))
    var joined = a.fit_predict(_six(), 6, 2)
    var b = IsolationForest(n_estimators=10, random_state=Optional[Int](0))
    b.fit(_six(), 6, 2)
    require(same_i32(joined, b.predict(_six(), 6, 2)), "fit_predict differs from fit then predict")
    var unfitted = String("")
    try:
        var c = IsolationForest(n_estimators=10)
        _ = c.predict(_six(), 6, 2)
    except error:
        unfitted = String(error)
    require(unfitted.byte_length() > 0, "an unfitted IsolationForest predicted")
    var wide = List[Float32](length=6, fill=0.0)
    var wrong = String("")
    try:
        _ = b.predict(wide, 2, 3)
    except error:
        wrong = String(error)
    require(wrong.byte_length() > 0, "a 3-wide query of a 2-feature forest was admitted")
    var empty = List[Float32]()
    var none = String("")
    try:
        _ = b.predict(empty, 0, 2)
    except error:
        none = String(error)
    require(none.byte_length() > 0, "an empty query was admitted")


def _ipca() raises:
    var x: List[Float32] = [1.0, 2.0, 3.0, 2.0, 0.0, 1.0, 4.0, 1.0, 2.0, 0.0, 3.0, 5.0, 1.0, 1.0, 1.0, 2.0, 5.0, 0.0]
    var first = List[Float32](length=9, fill=0.0)
    var second = List[Float32](length=9, fill=0.0)
    for i in range(9):  # small-loop(fixture values)
        first[i] = x[i]
        second[i] = x[9 + i]
    var ipca = IncrementalPCA()
    ipca.partial_fit(first, 3, 3)
    require(ipca.n_components_() == 3, "n_components_ is not min(3 rows, 3 features)")
    require(ipca.n_samples_seen_() == 3, "n_samples_seen_ is not 3 after the first batch")
    ipca.partial_fit(second, 3, 3)
    require(ipca.n_samples_seen_() == 6, "n_samples_seen_ is not 6 after the second batch")
    var wide = List[Float32](length=8, fill=1.0)
    var problem = String("")
    try:
        _ = ipca.transform(wide, 2, 4)
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "a 4-wide query of a 3-feature IncrementalPCA was admitted")


def _rows(n: Int) -> List[Float32]:
    var x = List[Float32](length=n * 4, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(4):  # small-loop(fixture columns)
            x[i * 4 + j] = Float32((i % 4) * 10) + Float32((i * 7 + j * 3) % 5) * Float32(0.1)
    return x^


def _shape_of(outs: NamedOutputs, name: String) raises -> Tuple[Int, Int]:
    """(rows, cols) of field `name` by its extents (a rank-1 field: cols 0), (-1, -1) when absent."""
    if outs.index(name) < 0:
        return (-1, -1)
    var s = outs.shape_of(name)
    return (s[0] if len(s) > 0 else 1, s[1] if len(s) > 1 else 0)


def _ivf() raises:
    var index = IVFIndex(Optional[Value](Value.integer(4)), Optional[Value](Value.integer(2)), 5)
    var before = String("")
    try:
        _ = index.search(_rows(8), 8, 4)
    except error:
        before = String(error)
    require(before.byte_length() > 0, "IVFIndex searched before fit")
    index.fit(_rows(40), 40, 4)
    var res = index.search(_rows(8), 8, 4)
    var d = _shape_of(res, String("distances"))
    var i = _shape_of(res, String("indices"))
    require(d[0] == 8 and d[1] == 5 and i[0] == 8 and i[1] == 5, "search at k=5 is not (8, 5)")
    require(len(index.n_candidates_()) == 8, "n_candidates_ is not one per query")
    require(index.runtime_numeric_mode() == linked_mode_name(), "numeric_mode_used is not the mode")
    var named = IVFIndex(Optional[Value](Value.integer(4)), Optional[Value](Value.integer(2)), 5,
                         metric=Optional[Value](Value.text(String("euclidean"))))
    named.fit(_rows(40), 40, 4)
    var coded = IVFIndex(Optional[Value](Value.integer(4)), Optional[Value](Value.integer(2)), 5,
                         metric=Optional[Value](Value.integer(1)))
    coded.fit(_rows(40), 40, 4)
    var small = IVFIndex(Optional[Value](Value.integer(2)), Optional[Value](Value.integer(2)), 20)
    small.fit(_rows(16), 16, 4)
    var short = _shape_of(small.search(_rows(8), 8, 4), String("indices"))
    require(short[0] == 8 and short[1] == 20, "a 16-row index searched at k=20 is not (8, 20)")
    var wide = List[Float32](length=6, fill=0.0)
    var problem = String("")
    try:
        _ = index.search(wide, 2, 3)
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "a 3-wide query of a 4-feature index was admitted")
    var probes = String("")
    try:
        var over = IVFIndex(Optional[Value](Value.integer(2)), Optional[Value](Value.integer(5)), 5)
        over.fit(_rows(40), 40, 4)
        _ = over.search(_rows(8), 8, 4)
    except error:
        probes = String(error)
    require(probes.byte_length() > 0, "n_probes above n_lists was admitted")


def models_case(unit: Int) raises:
    if unit == 0:
        _kmeans()
    elif unit == 1:
        _kmeans_files()
    elif unit == 2:
        _iforest()
    elif unit == 3:
        _ipca()
    else:
        _ivf()


def run_checks() raises:
    check_cases_serial("parity_a models", PARITY_MODELS_CASES, models_case)


def test_models_boundary() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
