# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KMeans.load's schema refusals in the core reader (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_kmeans_archive_check.mojo runs it). From the old package's
bindings/mojolearn/tests/test_host_model_kmeans.py at e8b04101e1^ (`test_a_meta_of_the_wrong_length_refuses`,
`test_an_unknown_metric_name_refuses_by_name`, `test_a_metric_name_that_disagrees_with_its_code_refuses`,
`test_a_centroid_count_that_disagrees_with_the_dimensionality_refuses`,
`test_a_labels_count_that_disagrees_with_the_fit_refuses`, `test_a_cast_is_refused_rather_than_performed`,
`test_a_file_saved_by_another_estimator_refuses_by_name`): no current check loads a KMeans file.

The entry is core/native_archive_reader.mojo `native_archive_kmeans_plan`, the reader cluster/archive_member_cluster.mojo
`archive_load_kmeans` runs for every language, over decoded members built here as checks/native_tests/archive_linear.mojo
builds them. The model: k 2 centers of d 3 features fitted on n 4 rows; meta [k, d, n, n_iter 5, metric code 0,
init code 1, max_iter 300, n_init 1, random_state 0]; five reals; metric 'L2Expanded' (code 0), init 'random'
(code 1) against the tables given (the connected tables' role); estimator 'KMeans' under the class ancestry
['KMeans', 'object']; numeric_mode 'identical'; centers <f4 (2, 3); labels <i4 (4,).

    0  the file reads: nine meta words (k 2, d 3, n 4), five reals, two blocks
    1  meta of 8 fields: "holds 8 meta fields and 5 reals, 9 and 5 are needed"
    2  metric 'cosine': "is not one KMeans serves"
    3  metric 'L2SqrtExpanded' with meta code 0: "(code 1) but its meta holds code 0"
    4  centers (3, 2): "the centroid count and the dimensionality disagree"
    5  labels of 3 values: "labels hold 3 values, the fit had 4 rows"
    6  centers saved <f8: "has dtype <f8, the format stores <f4; refusing to cast a model file"
    7  saved by 'PCA': "model archive estimator does not match its connected class"
    8  k 0: "holds an empty model (0 centers of 3 features)"
    9  init 'k-means++x': "is not one KMeans serves"

Each case builds its own members: independent units across the host cores (`check_cases`).
"""
from checks.native_tests.testsuite_cases import check_cases, require
from core.native_archive_span import ArchiveSpan
from core.native_archive_read import NativeArchiveDecoded, NativeArchiveText
from core.native_archive_reader import native_archive_kmeans_plan, ArchiveClass

comptime PARITY_KMEANS_ARCHIVE_CASES = 10


def _text(name: String, value: String) -> NativeArchiveDecoded:
    var member = NativeArchiveDecoded()
    member.name = name
    member.layout.kind = 1
    member.layout.count = 1
    var cell = NativeArchiveText()
    for point in value.codepoints():  # small-loop(one short text's code points)
        cell.points.append(UInt32(Int(point)))
    member.texts.append(cell^)
    return member^


def _numeric(name: String, dtype: String, width: Int, var shape: List[Int], words: List[UInt64]) -> NativeArchiveDecoded:
    var member = NativeArchiveDecoded()
    member.name = name
    member.layout.dtype = dtype
    member.layout.shape = shape^
    member.layout.width = width
    member.layout.count = len(words)
    for value in words:  # small-loop(a light fixture's words)
        for i in range(width):  # small-loop(one word's bytes)
            member.owned.append(UInt8((value >> UInt64(8 * i)) & 255))
    member.layout.payload = ArchiveSpan(Int(member.owned.unsafe_ptr()), len(member.owned))
    return member^


def _members(unit: Int) -> List[NativeArchiveDecoded]:
    var members = List[NativeArchiveDecoded]()
    members.append(_text("format", "mojolearn-kmeans-1"))
    members.append(_text("estimator", "PCA" if unit == 7 else "KMeans"))
    var k = 0 if unit == 8 else 2
    var meta: List[UInt64] = [UInt64(k), 3, 4, 5, 0, 1, 300, 1, 0]
    if unit == 1:
        _ = meta.pop()
    var meta_shape: List[Int] = [len(meta)]
    members.append(_numeric("meta", "<i8", 8, meta_shape^, meta))
    var reals = List[UInt64](length=5, fill=UInt64(0))
    var five: List[Int] = [5]
    members.append(_numeric("reals", "<f8", 8, five^, reals))
    var metric = String("L2Expanded")
    if unit == 2:
        metric = String("cosine")
    elif unit == 3:
        metric = String("L2SqrtExpanded")
    members.append(_text("metric", metric))
    members.append(_text("init", "k-means++x" if unit == 9 else "random"))
    members.append(_text("numeric_mode", "identical"))
    var centers = List[UInt64](length=6, fill=UInt64(0x3F800000))
    var centers_shape: List[Int] = [2, 3]
    if unit == 4:
        centers_shape = [3, 2]
    if unit == 6:
        var wide = List[UInt64](length=6, fill=UInt64(0x3FF0000000000000))
        members.append(_numeric("centers", "<f8", 8, centers_shape^, wide))
    else:
        members.append(_numeric("centers", "<f4", 4, centers_shape^, centers))
    var labels: List[UInt64] = [0, 1, 1, 0]
    if unit == 5:
        _ = labels.pop()
    var labels_shape: List[Int] = [len(labels)]
    members.append(_numeric("labels", "<i4", 4, labels_shape^, labels))
    return members^


def _want(unit: Int) -> String:
    if unit == 1:
        return String("holds 8 meta fields and 5 reals, 9 and 5 are needed")
    if unit == 2 or unit == 9:
        return String("is not one KMeans serves")
    if unit == 3:
        return String("(code 1) but its meta holds code 0")
    if unit == 4:
        return String("the centroid count and the dimensionality disagree")
    if unit == 5:
        return String("labels hold 3 values, the fit had 4 rows")
    if unit == 6:
        return String("mojolearn: model field 'centers' has dtype <f8, the format stores <f4; refusing to cast a model "
                      + "file")
    if unit == 7:
        return String("model archive estimator does not match its connected class")
    return String("holds an empty model (0 centers of 3 features)")


def archive_case(unit: Int) raises:
    var members = _members(unit)
    var metric_names: List[String] = ["L2Expanded", "L2SqrtExpanded"]
    var metric_codes: List[Int] = [0, 1]
    var start_names: List[String] = ["k-means||", "random"]
    var start_codes: List[Int] = [0, 1]
    var ancestry: List[String] = ["KMeans", "object"]
    var said = String("")
    try:
        var plan = native_archive_kmeans_plan(members, False, 0, metric_names, metric_codes, start_names, start_codes,
                                              ArchiveClass(ancestry^, String("")))
        if unit == 0:
            require(len(plan.ints) == 9 and plan.ints[0] == 2 and plan.ints[1] == 3 and plan.ints[2] == 4,
                    "the meta words read back")
            require(len(plan.reals) == 5 and len(plan.blocks) == 2, "the reals and the two blocks")
    except problem:
        said = String(problem)
    if unit == 0:
        require(said.byte_length() == 0, "the well-formed file was refused: " + said)
    else:
        var want = _want(unit)
        require(want in said, "case " + String(unit) + ": expected '" + want + "', got '" + said + "'")
    _ = members^  # the members' payload spans point into their own bytes


def check_kmeans_archive_refusals() raises:
    check_cases("parity_a_kmeans_archive", PARITY_KMEANS_ARCHIVE_CASES, archive_case)


def run_checks() raises:
    check_kmeans_archive_refusals()
