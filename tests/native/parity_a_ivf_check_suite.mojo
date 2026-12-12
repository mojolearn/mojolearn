# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""IVFIndex save / load / extend at the public boundary (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). From the old test test_ivf_embedding_cpu_inference
(python_capi/tests/test_parity_ivf_embedding.py, archive/python-tests-disaster-20261209) rows the parity audit marked
MISSING (checks/native_tests/ivf_host_brute_force.mojo builds and searches only). The typed IVFIndex of
mojo_api/estimators_generated.mojo over the core's state.

Data: 40 rows x 4 in four separated groups (fixed values); queries the first 5 rows; extension rows 6 more.

    0  save / load round trips every fitted array and parameter: centers_, center_norms_, list_offsets_,
       list_indices_, list_data_, n_rows_, n_lists_, metric_code_ and the constructor's n_lists / n_neighbors
    1  a saved index searches the same bytes as the fitted one (distances, indices, n_candidates_)
    2  extend: one extend of 6 rows equals two of 3 (the same lists, offsets, data and row count); within each list
       the row indices ascend; the extended rows are numbered after the fitted ones (n_rows_ 46)
"""
from std.collections import Optional
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from checks.native_tests.parity_a_public import same_f32
from mojo_api.member import Value
from mojo_api.estimators_generated import IVFIndex

comptime PARITY_IVF_CASES = 3


def _rows(n: Int, offset: Int) -> List[Float32]:
    var x = List[Float32](length=n * 4, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        var g = Float32(((i + offset) % 4) * 10)
        for j in range(4):  # small-loop(fixture columns)
            x[i * 4 + j] = g + Float32(((i + offset) * 7 + j * 3) % 5) * Float32(0.1)
    return x^


def _same64(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small attribute)
        if a[i] != b[i]:
            return False
    return True


def _index() raises -> IVFIndex:
    var index = IVFIndex(Optional[Value](Value.integer(4)), Optional[Value](Value.integer(2)), 3)
    index.fit(_rows(40, 0), 40, 4)
    return index^


def _round_trip() raises:
    var index = _index()
    var back = IVFIndex.load(index.save())
    require(same_f32(back.centers_(), index.centers_()), "centers_ differ after load")
    require(same_f32(back.center_norms_(), index.center_norms_()), "center_norms_ differ after load")
    require(_same64(back.list_offsets_(), index.list_offsets_()), "list_offsets_ differ after load")
    require(_same64(back.list_indices_(), index.list_indices_()), "list_indices_ differ after load")
    require(same_f32(back.list_data_(), index.list_data_()), "list_data_ differ after load")
    require(back.n_rows_() == index.n_rows_() and back.n_lists_() == index.n_lists_(), "counts differ after load")
    require(back.metric_code_() == index.metric_code_(), "metric_code_ differs after load")
    var n_lists = back.member.get_param("n_lists")
    require(Int(n_lists.number) == 4, "n_lists is not kept by load")
    require(Int(back.member.get_param("n_neighbors").number) == 3, "n_neighbors is not kept by load")


def _saved_search() raises:
    var index = _index()
    var back = IVFIndex.load(index.save())
    var q = _rows(5, 0)
    var a = index.search(q, 5, 4)
    var b = back.search(q, 5, 4)
    require(_same64(a.f64("distances"), b.f64("distances")), "a loaded index answers other distances")
    require(_same64(a.f64("indices"), b.f64("indices")), "a loaded index answers other indices")
    require(_same64(index.n_candidates_(), back.n_candidates_()), "a loaded index answers other n_candidates_")


def _extend() raises:
    var more = _rows(6, 40)
    var one = _index()
    one.extend(more, 6, 4)
    var two = _index()
    var first = List[Float32](length=12, fill=0.0)
    var second = List[Float32](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture values)
        first[i] = more[i]
        second[i] = more[12 + i]
    two.extend(first, 3, 4)
    two.extend(second, 3, 4)
    require(one.n_rows_() == 46 and two.n_rows_() == 46, "extend of 6 rows does not give 46 rows")
    require(_same64(one.list_offsets_(), two.list_offsets_()), "one extend and two give other list offsets")
    require(_same64(one.list_indices_(), two.list_indices_()), "one extend and two give other list indices")
    require(same_f32(one.list_data_(), two.list_data_()), "one extend and two give other list data")
    var offsets = one.list_offsets_()
    var indices = one.list_indices_()
    for l in range(len(offsets) - 1):  # small-loop(the lists)
        for k in range(Int(offsets[l]) + 1, Int(offsets[l + 1])):  # small-loop(one list's rows)
            require(indices[k - 1] < indices[k], "list " + String(l) + "'s row indices do not ascend")


def ivf_case(unit: Int) raises:
    if unit == 0:
        _round_trip()
    elif unit == 1:
        _saved_search()
    else:
        _extend()


def run_checks() raises:
    check_cases_serial("parity_a ivf", PARITY_IVF_CASES, ivf_case)


def test_ivf_index() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
