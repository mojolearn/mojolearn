# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/w22_nested_search.mojo over the in-place
# checks/native_tests/parity_b_common.mojo, which compiled the whole member route in (trees_5 of job 0101: 4,645 s,
# 21.7 GB); the steps are native.parity_b_common's over the built C library (the grid by mojolearn_estimator_grid),
# same cases, same assertions and tolerance; the cases run each on its own pthread (testsuite_base.mojo
# `check_cases_threads`).
"""THE NESTED SEARCH RENEW (lane w22-meta, 2026-12-12): a GridSearchCV nested in a meta-estimator other than an RFE
(was refused at construction: "a search is taken as the nested estimator of an RFE; this meta-estimator admits
nothing at its fit"), made by name and fitted through the C entries (mojolearn_member_call_named's fit runs the core's
fit body, core/member_state_ops.mojo `member_state_fit`, which runs the carrier's fit-time admission:
ensemble/meta_admit_named.mojo `meta_carrier_renew` -> model_selection/meta_admit_search.mojo
`meta_search_fresh_plan`). The cases run in parallel (one per task), each on its own states.

    test_search_nested_in_carriers
      case 0  VotingClassifier(estimators=[("gs", GridSearchCV(RidgeClassifier(), {"alpha": [0.5, 1.0]}, cv=2)),
              ("dt", DecisionTreeClassifier(max_depth=2))], voting="hard") on two groups far apart (labels 0.0 / 1.0,
              the group): both members classify every row, so predict is the group on every row.
      case 1  BaggingClassifier(GridSearchCV(RidgeClassifier(), {"alpha": [0.5, 1.0]}, cv=2), n_estimators=2,
              bootstrap=False, random_state=0) on the same fixture: predict is the group on every row.
      case 2  MultiOutputRegressor(GridSearchCV(LinearRegression(), {"fit_intercept": [True]}, cv=2)) on two exact
              planes (y0 = 1 + 2 x0 - x1 + 0.5 x2, y1 = -3 + x1): every output's search fits its plane on every fold,
              so predict is both planes (tolerance 1e-2, chosen before any run).
      case 3  (lane w24-audit) VotingClassifier([("bag", BaggingClassifier(GridSearchCV(RidgeClassifier(), ...),
              n_estimators=2, bootstrap=False)), ("dt", DecisionTreeClassifier(max_depth=2))], voting="hard"), the
              Bagging and the search freed by the caller right after the Voting's construction: predict is the group
              on every row. Fail-proof: restore the carrier-of-a-search refusal (`carrier_ok` ignored): construction
              is refused; or drop the holds: the fit reads a freed search.
    Fail-proof: restore the refusal in ensemble/meta_admit.mojo `meta_nested_of_state` (search_ok False): every case's
    construction is refused.

Expected values are derived by hand from the fixture (two perfectly separated groups; exact planes), not read from
the product.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require, check_cases_threads
from native.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_grid, pb_fit_labels, pb_fit_y2, pb_call, f64s,
)
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL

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


def _groups() -> List[Float32]:
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' groups)
        y.append(Float32(r // 6))
    return y^


def _ridge_search() raises -> Int:
    """GridSearchCV(RidgeClassifier(), {"alpha": [0.5, 1.0]}, cv=2); the ridge freed (the search holds its clone)."""
    var ridge = pb_new0(String("RidgeClassifier"))
    var kw = Kw()
    kw.put_estimator(String("estimator"), ridge)
    kw.put_int(String("cv"), 2)
    var gs = pb_new(String("GridSearchCV"), kw)
    pb_free(ridge)
    var alphas = List[SchemaValue]()
    alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, String("")))
    alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
    pb_grid(gs, 0, String("alpha"), alphas)
    return gs


def _predicts_groups(handle: Int, x: List[Float32]) raises -> Bool:
    var pred = f64s(pb_call(handle, String("predict"), x, _ROWS, _COLS)[0])
    if len(pred) != _ROWS:
        return False
    for r in range(_ROWS):  # small-loop(the fixture's rows)
        if pred[r] != Float64(r // 6):
            return False
    return True


def _case_voting() raises -> Bool:
    var x = _x()
    var gs = _ridge_search()
    var dt_kw = Kw()
    dt_kw.put_int(String("max_depth"), 2)
    var dt = pb_new(String("DecisionTreeClassifier"), dt_kw)
    var vote = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("gs"), String("dt")]
        var handles: List[Int] = [gs, dt]
        kw.put_estimators(String("estimators"), names, handles)
        kw.put_text(String("voting"), String("hard"))
        vote = pb_new(String("VotingClassifier"), kw)
        pb_fit_labels(vote, x, _ROWS, _COLS, _groups(), 1)
        ok = _predicts_groups(vote, x)
    finally:
        if vote != 0:
            pb_free(vote)
        pb_free(dt)
        pb_free(gs)
    return ok


def _case_bagging() raises -> Bool:
    var x = _x()
    var gs = _ridge_search()
    var bag = 0
    var ok = False
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), gs)
        kw.put_int(String("n_estimators"), 2)
        kw.put_bool(String("bootstrap"), False)
        kw.put_int(String("random_state"), 0)
        bag = pb_new(String("BaggingClassifier"), kw)
        pb_fit_labels(bag, x, _ROWS, _COLS, _groups(), 1)
        ok = _predicts_groups(bag, x)
    finally:
        if bag != 0:
            pb_free(bag)
        pb_free(gs)
    return ok


def _case_multioutput() raises -> Bool:
    var x = _x()
    var y = List[Float32](capacity=2 * _ROWS)
    for r in range(_ROWS):  # small-loop(the rows: two exact planes, row-major)
        var x0 = Float64(x[3 * r])
        var x1 = Float64(x[3 * r + 1])
        var x2 = Float64(x[3 * r + 2])
        y.append(Float32(1.0 + 2.0 * x0 - x1 + 0.5 * x2))
        y.append(Float32(-3.0 + x1))
    var lr = pb_new0(String("LinearRegression"))
    var gs_kw = Kw()
    gs_kw.put_estimator(String("estimator"), lr)
    gs_kw.put_int(String("cv"), 2)
    var gs = pb_new(String("GridSearchCV"), gs_kw)
    pb_free(lr)
    var flags = List[SchemaValue]()
    flags.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
    pb_grid(gs, 0, String("fit_intercept"), flags)
    var multi = 0
    var ok = True
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), gs)
        multi = pb_new(String("MultiOutputRegressor"), kw)
        pb_fit_y2(multi, x, _ROWS, _COLS, y, 2)
        var pred = f64s(pb_call(multi, String("predict"), x, _ROWS, _COLS)[0])
        ok = len(pred) == 2 * _ROWS
        for i in range(min(len(pred), 2 * _ROWS)):  # small-loop(the rows x outputs)
            ok = ok and abs(pred[i] - Float64(y[i])) < 1.0e-2
    finally:
        if multi != 0:
            pb_free(multi)
        pb_free(gs)
    return ok


def _case_two_deep() raises -> Bool:
    """Lane w24-audit: VotingClassifier([("bag", BaggingClassifier(GridSearchCV(...))), ("dt", tree)]): the search
    TWO carriers deep, renewed by the Voting's fit through the carrier walk. The caller frees the Bagging and the
    search right after the Voting's construction (each is held: the Voting holds the Bagging, which holds its search),
    so the fit also proves the chain of holds."""
    var x = _x()
    var gs = _ridge_search()
    var bag = 0
    var dt = 0
    var vote = 0
    var ok = False
    try:
        var bag_kw = Kw()
        bag_kw.put_estimator(String("estimator"), gs)
        bag_kw.put_int(String("n_estimators"), 2)
        bag_kw.put_bool(String("bootstrap"), False)
        bag_kw.put_int(String("random_state"), 0)
        bag = pb_new(String("BaggingClassifier"), bag_kw)
        var dt_kw = Kw()
        dt_kw.put_int(String("max_depth"), 2)
        dt = pb_new(String("DecisionTreeClassifier"), dt_kw)
        var kw = Kw()
        var names: List[String] = [String("bag"), String("dt")]
        var handles: List[Int] = [bag, dt]
        kw.put_estimators(String("estimators"), names, handles)
        kw.put_text(String("voting"), String("hard"))
        vote = pb_new(String("VotingClassifier"), kw)
        pb_free(bag)
        bag = 0
        pb_free(gs)
        gs = 0
        pb_fit_labels(vote, x, _ROWS, _COLS, _groups(), 1)
        ok = _predicts_groups(vote, x)
    finally:
        if vote != 0:
            pb_free(vote)
        if dt != 0:
            pb_free(dt)
        if bag != 0:
            pb_free(bag)
        if gs != 0:
            pb_free(gs)
    return ok


def _one_case(c: Int, failed_at: Int) raises:  # (never raises: every outcome is the case's verdict; a file-scope
    # ThreadBody: checks/native_tests/testsuite_base.mojo; `failed_at` is the verdict list's address)
    var verdict = UInt8(0)
    try:
        var ok = False
        if c == 0:
            ok = _case_voting()
        elif c == 1:
            ok = _case_bagging()
        elif c == 2:
            ok = _case_multioutput()
        else:
            ok = _case_two_deep()
        if not ok:
            verdict = UInt8(1)
    except:
        verdict = UInt8(2)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict


def test_search_nested_in_carriers() raises:
    comptime cases = 4
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())

    check_cases_threads("nested search cases", cases, _one_case, failed_at)
    require(failed[0] == UInt8(0), "VotingClassifier over a GridSearchCV fits and predicts the groups (verdict "
            + String(Int(failed[0])) + ")")
    require(failed[1] == UInt8(0), "BaggingClassifier over a GridSearchCV fits and predicts the groups (verdict "
            + String(Int(failed[1])) + ")")
    require(failed[2] == UInt8(0), "MultiOutputRegressor over a GridSearchCV fits both planes (verdict "
            + String(Int(failed[2])) + ")")
    require(failed[3] == UInt8(0), "a GridSearchCV two carriers deep (Voting over Bagging over it), its Bagging and "
            + "search freed before the fit, fits and predicts the groups (verdict " + String(Int(failed[3])) + ")")
    _ = len(failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
