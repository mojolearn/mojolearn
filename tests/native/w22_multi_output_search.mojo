# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/w22_multi_output_search.mojo over the in-place
# checks/native_tests/parity_b_common.mojo, which compiled the whole member route in (job 0101: 1,940 s, 19.7 GB alone);
# the steps are native.parity_b_common's over the built C library (the grid by mojolearn_estimator_grid), same cases
# and assertions; the cases run each on its own pthread (testsuite_base.mojo `check_cases_threads`).
"""MULTI-OUTPUT TARGETS IN A SEARCH (lane w22-meta, 2026-12-12): a GridSearchCV over an estimator that takes a 2-D y
standalone, fitted on a two-column labelled y (was refused: "a GridSearchCV member fits one target column", the one-
column encode of model_selection/meta_admit_search.mojo `_fit_labels`; each output is now encoded on its own and the
member fits and scores every output). The cases run in parallel (one per host task), each on its own states.

    test_multi_output_search
      case 0  GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [1, 3]}, cv=2) on two groups far apart, y columns
              (group, 5 + 2 * group): the nearest neighbours of a row are its group's, so predict answers both columns
              on every row: (0, 5) for group 0, (1, 7) for group 1.
      case 1  the same search with cv=StratifiedKFold(2): refused before any fit in scikit-learn 1.9's words
              ("Supported target types are: ('binary', 'multiclass'). Got 'multiclass-multioutput' instead.": the
              second column holds 5 and 7, so the target is no indicator).
    Fail-proof: restore the one-column encode in `_fit_labels` (case 0 refused in the old words; case 1 refused in
    them before the splitter's).

Expected values are derived by hand from the fixture (two perfectly separated groups; scikit-learn's type_of_target
rule for a 2-D integer target), not read from the product.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require, check_cases_threads
from native.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_grid, pb_fit_labels, pb_call, f64s,
)
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import SCHEMA_VALUE_INT

comptime _ROWS = 12
comptime _COLS = 3


def _x() -> List[Float32]:
    """Two groups of six rows (around 0 and around 10), columns spread by quarters: exact float32 values."""
    var x = List[Float32](capacity=_ROWS * _COLS)
    for g in range(2):  # small-loop(the two groups)
        for i in range(6):  # small-loop(six rows a group)
            for j in range(_COLS):  # small-loop(three columns)
                x.append(Float32(Float64(g * 10) + Float64(((i * (j + 1) + j) % 5) - 2) * 0.25))
    return x^


def _y2() -> List[Float32]:
    """Row-major rows x 2 labels: (group, 5 + 2 * group)."""
    var y = List[Float32](capacity=2 * _ROWS)
    for r in range(_ROWS):  # small-loop(the rows)
        var g = r // 6
        y.append(Float32(g))
        y.append(Float32(5 + 2 * g))
    return y^


def _search(cv: Int) raises -> Int:
    """GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [1, 3]}) with cv=2, or the splitter state `cv`."""
    var knn = pb_new0(String("KNeighborsClassifier"))
    var kw = Kw()
    kw.put_estimator(String("estimator"), knn)
    if cv == 0:
        kw.put_int(String("cv"), 2)
    else:
        kw.put_estimator(String("cv"), cv)
    var gs = pb_new(String("GridSearchCV"), kw)
    pb_free(knn)
    var ks = List[SchemaValue]()
    ks.append(SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")))
    ks.append(SchemaValue(SCHEMA_VALUE_INT, 3.0, Int64(3), String("")))
    pb_grid(gs, 0, String("n_neighbors"), ks)
    return gs


def _case_predicts_both_outputs() raises -> Bool:
    var x = _x()
    var y = _y2()
    var gs = _search(0)
    var ok = True
    try:
        pb_fit_labels(gs, x, _ROWS, _COLS, y, 2)
        var pred = f64s(pb_call(gs, String("predict"), x, _ROWS, _COLS)[0])
        ok = len(pred) == 2 * _ROWS
        for i in range(min(len(pred), 2 * _ROWS)):  # small-loop(the rows x outputs)
            ok = ok and pred[i] == Float64(y[i])
    finally:
        pb_free(gs)
    return ok


def _case_stratified_refused() raises -> Bool:
    var x = _x()
    var y = _y2()
    var skf_kw = Kw()
    skf_kw.put_int(String("n_splits"), 2)
    var skf = pb_new(String("StratifiedKFold"), skf_kw)
    var gs = 0
    var words = String("")
    try:
        gs = _search(skf)
        try:
            pb_fit_labels(gs, x, _ROWS, _COLS, y, 2)
        except error:
            words = String(error)
    finally:
        if gs != 0:
            pb_free(gs)
        pb_free(skf)
    return words.find("Supported target types are: ('binary', 'multiclass'). Got 'multiclass-multioutput' instead.") >= 0


def _one_case(c: Int, failed_at: Int) raises:  # (never raises: every outcome is the case's verdict; a file-scope
    # ThreadBody: checks/native_tests/testsuite_base.mojo; `failed_at` is the verdict list's address)
    var verdict = UInt8(0)
    try:
        var ok = _case_predicts_both_outputs() if c == 0 else _case_stratified_refused()
        if not ok:
            verdict = UInt8(1)
    except:
        verdict = UInt8(2)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict


def test_multi_output_search() raises:
    comptime cases = 2
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())

    check_cases_threads("multi-output search cases", cases, _one_case, failed_at)
    require(failed[0] == UInt8(0), "a search over KNeighborsClassifier fits a two-column y and predicts both columns "
            + "(verdict " + String(Int(failed[0])) + ")")
    require(failed[1] == UInt8(0), "a StratifiedKFold search over a two-column y refuses in scikit-learn's words "
            + "(verdict " + String(Int(failed[1])) + ")")
    _ = len(failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
