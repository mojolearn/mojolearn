# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""A DISTRIBUTED IVF INDEX FREED BEFORE THE INDEX IT WAS MADE FROM, through the C functions (tests/native/
parity_b_common.mojo): the old python_capi/tests/test_parallel_ivf.py test_a_closed_index_refuses_every_later_search's
last assertion, read in git history ("the index it was made from is not closed with it"). An IVFIndex (2 lists, 2
probes, 3 neighbours, 3 k-means iterations) over 12 rows; DistributedIVFIndex.from_index(index, devices=(0,)) searches
once; the distributed index is freed; the index still answers its own search with the same bytes. And the core sizes
the distributed search with no dsts (5 queries: two 5 x 3 fields), as it sizes IVFIndex.search.

The search of the distributed index against the plain one, bit for bit, is the C program's member cases
py_distributed_ivf_answers_as_the_plain_index and _euclidean_index (src/capi/tests/member_cases_old_python.json); a
freed state's refusal in the closed words is every adapter's (the forms tests). GPU column only: IVFIndex builds its
index on a GPU (the CPU library refuses it by design). Light: one 12-row fit; serial (one process, one device).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, pb_new, pb_free, pb_fit, pb_call, f64s, same_values, ResultArray


def _rows() -> List[Float32]:
    """The member cases' 12 x 3 rows (rows 0 and 1 equal: a tie)."""
    var x: List[Float32] = [0.5, -1, 2, 0.5, -1, 2, 1.5, 0, -0.5, -2, 1, 0.25, 3, 2.5, -1, 0, 0.75, 1.25, -1.5, -0.5,
                            2, 2, 1, 0, -0.25, 3, 1.5, 1, -2, 0.5, 2.5, 0.5, -1, -3, 1.5, 0.75]
    return x^


def _values(got: List[ResultArray]) -> List[Float64]:
    var joined = List[Float64]()
    for f in range(len(got)):  # small-loop(the search's two fields)
        var v = f64s(got[f])
        for i in range(len(v)):  # small-loop(the field's values)
            joined.append(v[i])
    return joined^


def _shaped(got: List[ResultArray], rows: Int, k: Int) -> Bool:
    """The search's RESULT, sized by the core (no dsts given): distances float32 and indices, each rows x k."""
    if len(got) != 2:
        return False
    for f in range(2):  # small-loop(the search's two fields)
        if got[f].rank != 2 or got[f].rows != rows or got[f].cols != k:
            return False
    return True


def test_the_core_sizes_the_distributed_search() raises:
    """DistributedIVFIndex.search with no dsts (the RESULT form every adapter's search takes): the core sizes it from
    the queries' rows and the index's n_neighbors that the member answers, as IVFIndex.search's. Was refused
    "DistributedIVFIndex.search's output is not sized by the core" (the member answered only the width; AMD core
    verify 2026-12-17, DistributedIVFIndex.from_index and identity.ivf-distributed)."""
    var kw = Kw()
    kw.put_int(String("n_lists"), 2)
    kw.put_int(String("n_probes"), 2)
    kw.put_int(String("n_neighbors"), 3)
    kw.put_int(String("kmeans_n_iters"), 3)
    var index = pb_new(String("IVFIndex"), kw)
    var made = 0
    try:
        var x = _rows()
        pb_fit(index, x, 12, 3, List[Float32]())
        var dkw = Kw()
        dkw.put_estimator(String("index"), index)
        var devices: List[Float64] = [0.0]
        dkw.put_numbers(String("devices"), devices^)
        made = pb_new(String("DistributedIVFIndex.from_index"), dkw)
        require(_shaped(pb_call(made, String("search"), x, 5, 3), 5, 3),
                "the distributed search of 5 queries is not two 5 x 3 fields")
        _ = len(x)
    finally:
        if made != 0:
            pb_free(made)
        pb_free(index)


def test_freeing_the_distributed_index_leaves_the_index_it_was_made_from() raises:
    var kw = Kw()
    kw.put_int(String("n_lists"), 2)
    kw.put_int(String("n_probes"), 2)
    kw.put_int(String("n_neighbors"), 3)
    kw.put_int(String("kmeans_n_iters"), 3)
    var index = pb_new(String("IVFIndex"), kw)
    var made = 0
    try:
        var x = _rows()
        pb_fit(index, x, 12, 3, List[Float32]())
        var want = _values(pb_call(index, String("search"), x, 4, 3))
        var dkw = Kw()
        dkw.put_estimator(String("index"), index)
        var devices: List[Float64] = [0.0]
        dkw.put_numbers(String("devices"), devices^)
        made = pb_new(String("DistributedIVFIndex.from_index"), dkw)
        require(same_values(_values(pb_call(made, String("search"), x, 4, 3)), want),
                "the distributed index answers other bytes than the index")
        pb_free(made)
        made = 0
        require(same_values(_values(pb_call(index, String("search"), x, 4, 3)), want),
                "the index answers other bytes once the distributed index made from it is freed")
        _ = len(x)
    finally:
        if made != 0:
            pb_free(made)
        pb_free(index)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
