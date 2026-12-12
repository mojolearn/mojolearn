# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE GENERAL BAGGING ROUTE (lane w22-meta, 2026-12-12): a BaggingClassifier / BaggingRegressor over an estimator
that is not a tree, forest or extra-trees member (scikit-learn bags any estimator; the C admission refused every
other base: ensemble/meta_admit_boost.mojo `_require_tree`), made by name, fitted and asked through the member, with
`estimators_samples_` (the new export, ensemble/ensemble_member.mojo META_BLOCK_BAG_SAMPLES). The cases run in
parallel (one per host task), each on its own states.

    test_general_bagging
      case 0  BaggingRegressor(LinearRegression(), n_estimators=3, bootstrap=False, random_state=0) on y = 1 + 2 x0 -
              x1 + 0.5 x2 (exact in float32 on the fixture below): every member fits every row, so each recovers the
              plane and the bag's predict is y on every row (tolerance 1e-2, chosen before any run: a float32 solve of
              a plane whose columns carry a common offset of 10);
              estimators_samples_ item u is 0 .. 11 (every row, no bootstrap) for each of the 3 members. Fail-proof:
              restore `_require_tree` in `_admit_bagging` (construction refused) or drop the item's row list.
      case 1  BaggingClassifier(RidgeClassifier(), n_estimators=3, bootstrap=False, random_state=0) on two groups far
              apart (around 0 and around 10, the code the group): RidgeClassifier has no predict_proba, so each member
              VOTES with its predictions (scikit-learn's `_parallel_predict_proba` else-branch); every member predicts
              the group of every row, so predict_proba is exactly one-hot of the group (1.0 / 0.0: a vote fraction of
              3 / 3). Fail-proof: ask the voters' predict_proba (`_bag_voter` False): the member refuses, the bag raises.
      case 2  BaggingRegressor(LinearRegression(), n_estimators=4, random_state=7) with its default bootstrap: each
              estimators_samples_ item holds 12 row numbers in [0, 12) (a bootstrap of every row, repeats kept), and
              the members' draws are not all the same list (each member draws its own streams 2u, 2u + 1). Fail-proof:
              give every member stream 0.
      case 3  (lane w24-audit) BaggingRegressor(DecisionTreeRegressor(), n_estimators=3, random_state=5), bootstrap:
              THE BATCHED ROUTE (one forest); each estimators_samples_ item holds 12 rows in [0, 12) (max_samples
              1.0 of 12 rows), a second read answers the same list, and the trees' draws are not all alike (tree ids
              0, 1, 2 seed different draws). Fail-proof: refuse the batched read again, or replay tree 0 for every u.
      case 4  the same bag with bootstrap=False: every item is 0 .. 11 (the forest takes every row in order).
      case 5  (lane w24-audit) BaggingClassifier(RidgeClassifier(), n_estimators=3, bootstrap=False)
              .decision_function: every member fits every row of two groups 10 apart, so each member's ridge
              regression of the targets -1 / +1 is near them and so is the mean (|value| in (0.5, 1.5), the sign the
              group). Fail-proof: keep decision_function unsupported for Bagging.

Expected values are derived by hand from the fixture (a plane fitted exactly by least squares; a perfectly separated
pair of groups; the definition of a bootstrap of n rows), not read from the product.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.host_parallel import host_parallelize
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_EXPORT, MEMBER_OP_DECISION,
)
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL
from core.member_state_ops import member_state_new_named, member_state_free, member_state_nested_of, member_state_fit
from core.member_state_table import member_state_find
from ensemble.ensemble_member import META_BLOCK_BAG_SAMPLES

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


def _plane(x: List[Float32]) -> List[Float32]:
    """y = 1 + 2 x0 - x1 + 0.5 x2, exact in float32 for the quarter-grid fixture."""
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the fixture's rows)
        y.append(Float32(1.0 + 2.0 * Float64(x[3 * r]) - Float64(x[3 * r + 1]) + 0.5 * Float64(x[3 * r + 2])))
    return y^


def _made(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    var index = schema_find(name)
    if index < 0:
        raise Error("no estimator named " + name + " in the core schema")
    return member_state_new_named(index, keys, values)


def _family(name: String) raises -> Int:
    return schema_estimator_ref(schema_find(name))[].family


def _int(v: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(v), Int64(v), String(""))


def _estimator(handle: Int) raises -> SchemaValue:
    var handles: List[Int64] = [Int64(handle)]
    var given = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    given.nested.append(member_state_nested_of(Int64(handle)))
    return given^


def _bag(name: String, base: Int, count: Int, seed: Int, bootstrap: Bool) raises -> Int:
    var keys: List[String] = [String("estimator"), String("n_estimators"), String("random_state"), String("bootstrap")]
    var values = List[SchemaValue]()
    values.append(_estimator(base))
    values.append(_int(count))
    values.append(_int(seed))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if bootstrap else 0.0, String("")))
    return _made(name, keys, values)


def _fit(state: Int, x: List[Float32], y_f32: List[Float32], codes: List[Int32], classes: Int) raises:
    var entry = member_state_find(state)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _COLS, MEMBER_F32)
    if classes > 0:
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), _ROWS, 1, MEMBER_I32)
    else:
        call.y = MemberMatrix(Int(y_f32.unsafe_ptr()), _ROWS, 1, MEMBER_F32)
    call.weights = MemberMatrix()
    call.classes = classes
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, 0, _ROWS, _COLS, List[String](), List[SchemaValue]())
    _ = len(x)  # read through the fit's views
    _ = len(y_f32)
    _ = len(codes)


def _ask(state: Int, x: List[Float32], operation: Int, width: Int) raises -> List[Float64]:
    var entry = member_state_find(state)
    var out = List[Float64](length=_ROWS * width, fill=0.0)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _COLS, MEMBER_F32)
    call.dst = MemberMatrix(Int(out.unsafe_ptr()), _ROWS, width, MEMBER_F64)
    _ = member_call(entry[].plan.member, operation, call)
    _ = len(x)
    return out^


def _samples(state: Int, u: Int) raises -> List[Int]:
    """`estimators_samples_` item u (its int32 view copied)."""
    var entry = member_state_find(state)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = META_BLOCK_BAG_SAMPLES + u
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var out = List[Int]()
    for i in range(call.dst.rows * call.dst.cols):  # small-loop(one member's in-bag rows)
        out.append(Int(p[i]))
    return out^


def _case_regressor_every_row() raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var lr = _made(String("LinearRegression"), List[String](), List[SchemaValue]())
    var bag = 0
    var ok = True
    try:
        bag = _bag(String("BaggingRegressor"), lr, 3, 0, False)
        _fit(bag, x, y, List[Int32](), 0)
        var pred = _ask(bag, x, MEMBER_OP_PREDICT, 1)
        for r in range(_ROWS):  # small-loop(the fixture's rows)
            ok = ok and abs(pred[r] - Float64(y[r])) < 1.0e-2
        for u in range(3):  # small-loop(the members)
            var rows = _samples(bag, u)
            ok = ok and len(rows) == _ROWS
            for i in range(len(rows)):  # small-loop(one member's rows)
                ok = ok and rows[i] == i
    finally:
        if bag != 0:
            member_state_free(_family(String("BaggingRegressor")), bag)
        member_state_free(_family(String("LinearRegression")), lr)
    return ok


def _case_classifier_votes() raises -> Bool:
    var x = _x()
    var codes = List[Int32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' group codes)
        codes.append(Int32(r // 6))
    var ridge = _made(String("RidgeClassifier"), List[String](), List[SchemaValue]())
    var bag = 0
    var ok = True
    try:
        bag = _bag(String("BaggingClassifier"), ridge, 3, 0, False)
        _fit(bag, x, List[Float32](), codes, 2)
        var proba = _ask(bag, x, MEMBER_OP_PREDICT_PROBA, 2)
        for r in range(_ROWS):  # small-loop(the fixture's rows)
            var group = r // 6
            ok = ok and proba[2 * r + group] == 1.0 and proba[2 * r + 1 - group] == 0.0
    finally:
        if bag != 0:
            member_state_free(_family(String("BaggingClassifier")), bag)
        member_state_free(_family(String("RidgeClassifier")), ridge)
    return ok


def _case_bootstrap_samples() raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var lr = _made(String("LinearRegression"), List[String](), List[SchemaValue]())
    var bag = 0
    var ok = True
    try:
        bag = _bag(String("BaggingRegressor"), lr, 4, 7, True)
        _fit(bag, x, y, List[Int32](), 0)
        var first = _samples(bag, 0)
        var differs = False
        for u in range(4):  # small-loop(the members)
            var rows = _samples(bag, u)
            ok = ok and len(rows) == _ROWS
            for i in range(len(rows)):  # small-loop(one member's rows)
                ok = ok and rows[i] >= 0 and rows[i] < _ROWS
                if len(first) == len(rows) and rows[i] != first[i]:
                    differs = True
        ok = ok and differs
    finally:
        if bag != 0:
            member_state_free(_family(String("BaggingRegressor")), bag)
        member_state_free(_family(String("LinearRegression")), lr)
    return ok


def _case_batched_samples(bootstrap: Bool) raises -> Bool:
    """Lane w24-audit: a bag of best-splitter decision trees over every feature takes THE BATCHED ROUTE (one forest);
    its `estimators_samples_` are that forest's own row draws (were refused)."""
    var x = _x()
    var y = _plane(x)
    var tree = _made(String("DecisionTreeRegressor"), List[String](), List[SchemaValue]())
    var bag = 0
    var ok = True
    try:
        bag = _bag(String("BaggingRegressor"), tree, 3, 5, bootstrap)
        _fit(bag, x, y, List[Int32](), 0)
        var first = _samples(bag, 0)
        var differs = False
        for u in range(3):  # small-loop(the members)
            var rows = _samples(bag, u)
            var again = _samples(bag, u)
            ok = ok and len(rows) == _ROWS and len(again) == _ROWS
            for i in range(len(rows)):  # small-loop(one member's rows)
                ok = ok and rows[i] >= 0 and rows[i] < _ROWS and i < len(again) and again[i] == rows[i]
                if not bootstrap:
                    ok = ok and rows[i] == i
                if len(first) == len(rows) and rows[i] != first[i]:
                    differs = True
        ok = ok and (differs == bootstrap)
    finally:
        if bag != 0:
            member_state_free(_family(String("BaggingRegressor")), bag)
        member_state_free(_family(String("DecisionTreeRegressor")), tree)
    return ok


def _case_decision() raises -> Bool:
    """Lane w24-audit: BaggingClassifier(RidgeClassifier(), bootstrap=False).decision_function is the mean of its
    members' decision functions; on two separated groups its sign is the group (negative for 0, positive for 1)."""
    var x = _x()
    var codes = List[Int32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' group codes)
        codes.append(Int32(r // 6))
    var ridge = _made(String("RidgeClassifier"), List[String](), List[SchemaValue]())
    var bag = 0
    var ok = True
    try:
        bag = _bag(String("BaggingClassifier"), ridge, 3, 0, False)
        _fit(bag, x, List[Float32](), codes, 2)
        var mean = _ask(bag, x, MEMBER_OP_DECISION, 1)
        for r in range(_ROWS):  # small-loop(the fixture's rows)
            # a ridge fit of the codes 0 / 1 on groups 10 apart: its decision is near -1 on group 0, +1 on group 1
            ok = ok and ((mean[r] > 0.0) == (r >= 6)) and abs(mean[r]) > 0.5 and abs(mean[r]) < 1.5
    finally:
        if bag != 0:
            member_state_free(_family(String("BaggingClassifier")), bag)
        member_state_free(_family(String("RidgeClassifier")), ridge)
    return ok


def test_general_bagging() raises:
    comptime cases = 6
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())

    def one_case(c: Int) {imm failed_at}:
        var verdict = UInt8(0)
        try:
            var ok = False
            if c == 0:
                ok = _case_regressor_every_row()
            elif c == 1:
                ok = _case_classifier_votes()
            elif c == 2:
                ok = _case_bootstrap_samples()
            elif c == 5:
                ok = _case_decision()
            else:
                ok = _case_batched_samples(c == 3)
            if not ok:
                verdict = UInt8(1)
        except:
            verdict = UInt8(2)
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict

    host_parallelize(one_case, cases)
    require(failed[0] == UInt8(0), "BaggingRegressor(LinearRegression) predicts the plane and keeps every row (verdict "
            + String(Int(failed[0])) + ")")
    require(failed[1] == UInt8(0), "BaggingClassifier(RidgeClassifier) votes one-hot on separated groups (verdict "
            + String(Int(failed[1])) + ")")
    require(failed[2] == UInt8(0), "a bootstrap bag's estimators_samples_ are in range and differ by member (verdict "
            + String(Int(failed[2])) + ")")
    require(failed[3] == UInt8(0), "a batched (one forest) bootstrap bag's estimators_samples_ are its trees' draws: "
            + "12 rows in range, the same on a second read, not all members alike (verdict " + String(Int(failed[3]))
            + ")")
    require(failed[4] == UInt8(0), "a batched bag without bootstrap answers every row 0 .. 11 for each member (verdict "
            + String(Int(failed[4])) + ")")
    require(failed[5] == UInt8(0), "BaggingClassifier(RidgeClassifier).decision_function is its members' mean, the "
            + "group's sign (verdict " + String(Int(failed[5])) + ")")
    _ = len(failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
