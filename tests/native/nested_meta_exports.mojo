# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/nested_meta_exports.mojo, which made, fitted and
# read its states through the core's member code in place (core/member_state_ops.mojo, `meta_admit_result`), so the
# program compiled the whole member route (trees_44 of job 0101: 3,633 s, 21.8 GB); every step is now the C entry
# (native.parity_b_common: made by name, fit, mojolearn_estimator_result for the exports, an export's fitted state
# read as its n_features_in_, which an unfitted state refuses). Same two cases and assertions; the cases run on the
# own pthreads (testsuite_base.mojo `check_cases_threads`; w51-native: on the runtime's pool they hung, job 0105).
"""THE NESTED EXPORTS nested-meta AUDIT I served (2026-12-09), each read through the core's RESULT reader
(mojolearn_estimator_result: ensemble/meta_admit_named.mojo `meta_admit_result`, the body it runs) on a fitted
meta-estimator made by name, then the meta-estimator FREED while the export lives: the export owns its storage (a
model-file walk into a new state with its own plan store entry and nested states; an IMPORT copy of the initial
imputer's blocks), so it is still fitted and readable after the free, and freeing it after is safe. The cases run in
parallel (one per task), each on its own states.

    test_exports_outlive_their_meta
      case 0  OneVsRestClassifier(BaggingClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=2,
              random_state=0, bootstrap_features=True)).estimators_: each unit a fitted BaggingClassifier STATE (was refused: "a fitted nested
              meta-estimator is not handed out as a state yet"); after the OvR is freed, the export's own estimators_
              read (its nested trees are its own). Fail-proof: restore the refusal in core/meta_admit_result.mojo
              `meta_fitted_clone`.
      case 1  IterativeImputer(missing_values=0.0, max_iter=2).initial_imputer_: a fitted SimpleImputer state (was
              refused in words); after the imputer is freed the export is still fitted. Fail-proof: restore the
              refusal in `_iterimp_result`.

The fixture: the conformance X (12 rows x 3, two groups around 0 and 10; its exact zeros are the imputer's holes),
codes y the group.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require, check_cases_threads
from native.parity_b_common import (
    Kw, ResultArray, pb_new, pb_free, pb_fit, pb_fit_codes, pb_result, pb_attr_refusal, pb_fitted,
)

comptime _ROWS = 12
comptime _COLS = 3


def _x() -> List[Float32]:
    var x = List[Float32](capacity=_ROWS * _COLS)
    for g in range(2):  # small-loop(the two groups)
        for i in range(6):  # small-loop(six rows a group)
            for j in range(_COLS):  # small-loop(three columns)
                x.append(Float32(Float64(g * 10) + Float64(((i + j) % 3) - 1) * 0.25))
    return x^


def _handles(fields: List[ResultArray], name: String) raises -> List[Int]:
    """The int64 handles of RESULT field `name` (little-endian words)."""
    for f in range(len(fields)):  # small-loop(the RESULT's fields)
        if fields[f].name == name:
            var out = List[Int]()
            var n = len(fields[f].data) // 8
            for k in range(n):  # small-loop(the handles)
                var h = 0
                for b in range(8):  # small-loop(one int64's bytes)
                    h |= Int(fields[f].data[8 * k + b]) << (8 * b)
                out.append(h)
            return out^
    raise Error("the RESULT holds no field " + name)


def _fitted(handle: Int) raises -> Bool:
    """The state is fitted: its record's fitted flag (the fitted word of its state blob, `pb_fitted`: what the in-place
    check read as `record.fitted`; lane w41-audit) and its n_features_in_ reads (an unfitted state refuses it)."""
    return pb_fitted(handle) and pb_attr_refusal(handle, String("n_features_in_")).byte_length() == 0


def _case_nested_meta() raises -> Bool:
    var x = _x()
    var codes = List[Int32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' group codes)
        codes.append(Int32(r // 6))
    var dt_kw = Kw()
    dt_kw.put_int(String("max_depth"), 2)
    var dt = pb_new(String("DecisionTreeClassifier"), dt_kw)
    # bootstrap_features=True: the members fitted one by one (THE BATCHED ROUTE's estimators_ is still refused)
    var bag_kw = Kw()
    bag_kw.put_estimator(String("estimator"), dt)
    bag_kw.put_int(String("n_estimators"), 2)
    bag_kw.put_int(String("random_state"), 0)
    bag_kw.put_bool(String("bootstrap_features"), True)
    var bag = pb_new(String("BaggingClassifier"), bag_kw)
    var ovr_kw = Kw()
    ovr_kw.put_estimator(String("estimator"), bag)
    var ovr = pb_new(String("OneVsRestClassifier"), ovr_kw)
    var exported = List[Int]()
    var ok = False
    try:
        pb_fit_codes(ovr, x, _ROWS, _COLS, codes, 2)
        exported = _handles(pb_result(ovr, String("estimators_")), String("estimators_"))
        pb_free(ovr)  # the META freed while its exports live
        ovr = 0
        ok = len(exported) > 0
        for u in range(len(exported)):  # small-loop(the exported units)
            ok = ok and _fitted(exported[u])
            # the export's OWN nested trees: read through its own plan store entry and nested states
            var trees = _handles(pb_result(exported[u], String("estimators_")), String("estimators_"))
            ok = ok and len(trees) == 2
            for t in range(len(trees)):  # small-loop(its trees)
                pb_free(trees[t])
    finally:
        for u in range(len(exported)):  # small-loop(the exported units)
            pb_free(exported[u])
        if ovr != 0:
            pb_free(ovr)
        pb_free(bag)
        pb_free(dt)
    return ok


def _case_initial_imputer() raises -> Bool:
    var x = _x()
    var kw = Kw()
    kw.put_float(String("missing_values"), 0.0)
    kw.put_int(String("max_iter"), 2)
    var imputer = pb_new(String("IterativeImputer"), kw)
    var exported = List[Int]()
    var ok = False
    try:
        pb_fit(imputer, x, _ROWS, _COLS, List[Float32]())
        exported = _handles(pb_result(imputer, String("initial_imputer_")), String("initial_imputer_"))
        pb_free(imputer)  # freed while its export lives
        imputer = 0
        ok = len(exported) == 1 and _fitted(exported[0])
    finally:
        for u in range(len(exported)):  # small-loop(the one export)
            pb_free(exported[u])
        if imputer != 0:
            pb_free(imputer)
    return ok


def _one_case(c: Int, failed_at: Int) raises:  # (never raises: every outcome is the case's verdict; a file-scope
    # ThreadBody: checks/native_tests/testsuite_base.mojo; `failed_at` is the verdict list's address)
    var verdict = UInt8(0)
    try:
        var ok = _case_nested_meta() if c == 0 else _case_initial_imputer()
        if not ok:
            verdict = UInt8(1)
    except:
        verdict = UInt8(2)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict


def test_exports_outlive_their_meta() raises:
    comptime cases = 2
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())

    check_cases_threads("nested exports", cases, _one_case, failed_at)
    require(failed[0] == UInt8(0), "a fitted nested META export outlives its meta-estimator (verdict "
            + String(Int(failed[0])) + ")")
    require(failed[1] == UInt8(0), "initial_imputer_ outlives its IterativeImputer (verdict " + String(Int(failed[1]))
            + ")")
    _ = len(failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
