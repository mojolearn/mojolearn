# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""IVFIndex WITH `devices`: ITS PARTS ARE MADE ONCE PER FIT AND FOLLOW A REFIT, through the C functions (tests/native/
parity_b_common.mojo). Lane w540-p4 (NO_DUPLICATES P4): the class the retired distributed IVF holder.from_index(index, devices) is the
index's own `devices` now; the index cuts its stored rows into parts, prepares each part on its device at the first
search after a fit and reuses them for every later search of that fit (parallel/parallel_devices_kept.mojo THE IVF
PARTS, kept in the twin cache by the fit epoch). This check is what replaced distributed_ivf_close_check.mojo (its two
cases were the holder's: its own output sizing and its free leaving the source index; both went with the class).

The cases run with two LOGICAL RANKS on the one GPU (core/device_plan.mojo THE MULTI-DRIVER CHECK'S LOGICAL RANKS: the
thread's admissions take device 0 twice, each rank its own context), as the core verify's multi-driver check does, so
the two-part path runs on one GPU:
  1  IVFIndex(devices=[0, 0]) fitted on the 12 rows answers the plain index's search, bit for bit, twice (the second
     search reuses the parts), and its search with no dsts is sized by the core (two 5 x 3 fields)
  2  after a refit on other rows its search answers the plain index refitted on those rows (the parts of the first fit
     are stale: never reused)
The bit-for-bit search against the plain index on one device is also the C program's member cases
py_distributed_ivf_answers_as_the_plain_index and _euclidean_index (src/capi/tests/member_cases_old_python.json), and
the two-rank search of a fit is the verify's identity.ivf-devices.search. GPU column only: IVFIndex builds its index on
a GPU (the CPU library refuses it by design). Light: 12-row fits; serial (one process, one device, two ranks).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.device_plan import device_plan_logical_set
from native.parity_b_common import Kw, pb_new, pb_free, pb_fit, pb_call, f64s, same_values, ResultArray


def _rows() -> List[Float32]:
    """The member cases' 12 x 3 rows (rows 0 and 1 equal: a tie)."""
    var x: List[Float32] = [0.5, -1, 2, 0.5, -1, 2, 1.5, 0, -0.5, -2, 1, 0.25, 3, 2.5, -1, 0, 0.75, 1.25, -1.5, -0.5,
                            2, 2, 1, 0, -0.25, 3, 1.5, 1, -2, 0.5, 2.5, 0.5, -1, -3, 1.5, 0.75]
    return x^


def _other_rows() -> List[Float32]:
    """Twelve other rows (the first rows negated, then shifted): a refit's data."""
    var x: List[Float32] = [-0.5, 1, -2, 1.25, -0.75, 0.5, -1.5, 0, 0.5, 2, -1, -0.25, -3, -2.5, 1, 0, -0.75, -1.25,
                            1.5, 0.5, -2, -2, -1, 0, 0.25, -3, -1.5, -1, 2, -0.5, -2.5, -0.5, 1, 3, -1.5, -0.75]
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


def _index(devices: Bool) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_lists"), 2)
    kw.put_int(String("n_probes"), 2)
    kw.put_int(String("n_neighbors"), 3)
    kw.put_int(String("kmeans_n_iters"), 3)
    if devices:
        var two: List[Float64] = [0.0, 0.0]
        kw.put_numbers(String("devices"), two^)
    return pb_new(String("IVFIndex"), kw)


def test_the_parts_answer_the_plain_index_and_are_reused() raises:
    """Case 1 (module note)."""
    var plain = _index(False)
    var spread = 0
    device_plan_logical_set(2)
    try:
        spread = _index(True)
        var x = _rows()
        pb_fit(plain, x, 12, 3, List[Float32]())
        pb_fit(spread, x, 12, 3, List[Float32]())
        var want = _values(pb_call(plain, String("search"), x, 4, 3))
        require(same_values(_values(pb_call(spread, String("search"), x, 4, 3)), want),
                "IVFIndex(devices=[0, 0]) answers other bytes than the plain index")
        require(same_values(_values(pb_call(spread, String("search"), x, 4, 3)), want),
                "IVFIndex(devices=[0, 0])'s second search (its kept parts) answers other bytes than the plain index")
        require(_shaped(pb_call(spread, String("search"), x, 5, 3), 5, 3),
                "the search over the devices of 5 queries is not two 5 x 3 fields")
        _ = len(x)
    finally:
        device_plan_logical_set(0)
        if spread != 0:
            pb_free(spread)
        pb_free(plain)


def test_a_refit_makes_new_parts() raises:
    """Case 2 (module note)."""
    var plain = _index(False)
    var spread = 0
    device_plan_logical_set(2)
    try:
        spread = _index(True)
        var x = _rows()
        var y = _other_rows()
        pb_fit(spread, x, 12, 3, List[Float32]())
        _ = pb_call(spread, String("search"), x, 4, 3)  # the first fit's parts made and kept
        pb_fit(spread, y, 12, 3, List[Float32]())
        pb_fit(plain, y, 12, 3, List[Float32]())
        require(same_values(_values(pb_call(spread, String("search"), y, 4, 3)),
                            _values(pb_call(plain, String("search"), y, 4, 3))),
                "after a refit IVFIndex(devices=[0, 0]) answers other bytes than the plain index refitted")
        _ = len(x)
        _ = len(y)
    finally:
        device_plan_logical_set(0)
        if spread != 0:
            pb_free(spread)
        pb_free(plain)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
