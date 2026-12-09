# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE NESTED EXPORTS nested-meta AUDIT I served (2026-12-09), each read through the core's RESULT reader
(ensemble/meta_admit_named.mojo `meta_admit_result`, the body mojolearn_estimator_result runs) on a fitted
meta-estimator made by name, then the meta-estimator FREED while the export lives: the export owns its storage (a
model-file walk into a new state with its own plan store entry and nested states; an IMPORT copy of the initial
imputer's blocks), so it is still fitted and readable after the free, and freeing it after is safe. The cases run in
parallel (one per host task), each on its own states.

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
from checks.native_tests.testsuite_cases import require
from core.host_parallel import host_parallelize
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I32
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from core.member_schema_types import SCHEMA_VALUE_BOOL
from core.member_state_ops import member_state_new_named, member_state_free, member_state_nested_of, member_state_fit
from core.member_state_table import member_state_find
from core.result_store import ResultArray
from ensemble.meta_admit_named import meta_admit_result

comptime _ROWS = 12
comptime _COLS = 3


def _x() -> List[Float32]:
    var x = List[Float32](capacity=_ROWS * _COLS)
    for g in range(2):  # small-loop(the two groups)
        for i in range(6):  # small-loop(six rows a group)
            for j in range(_COLS):  # small-loop(three columns)
                x.append(Float32(Float64(g * 10) + Float64(((i + j) % 3) - 1) * 0.25))
    return x^


def _made(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    var index = schema_find(name)
    if index < 0:
        raise Error("no estimator named " + name + " in the core schema")
    return member_state_new_named(index, keys, values)


def _family(name: String) raises -> Int:
    return schema_estimator_ref(schema_find(name))[].family


def _int(v: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(v), String(""))


def _estimator(handle: Int) raises -> SchemaValue:
    var handles: List[Int64] = [Int64(handle)]
    var given = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    given.nested.append(member_state_nested_of(Int64(handle)))
    return given^


def _fit(state: Int, x: List[Float32], codes: List[Int32], classes: Int) raises:
    var entry = member_state_find(state)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _COLS, MEMBER_F32)
    if classes > 0:
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), _ROWS, 1, MEMBER_I32)
    else:
        call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.classes = classes
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, 0, _ROWS, _COLS, List[String](), List[SchemaValue]())
    _ = len(x)  # read through the fit's views
    _ = len(codes)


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


def _case_nested_meta() raises -> Bool:
    var x = _x()
    var codes = List[Int32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' group codes)
        codes.append(Int32(r // 6))
    var dt_keys: List[String] = [String("max_depth")]
    var dt_values = List[SchemaValue]()
    dt_values.append(_int(2))
    var dt = _made(String("DecisionTreeClassifier"), dt_keys, dt_values)
    # bootstrap_features=True: the members fitted one by one (THE BATCHED ROUTE's estimators_ is still refused)
    var bag_keys: List[String] = [String("estimator"), String("n_estimators"), String("random_state"),
                                  String("bootstrap_features")]
    var bag_values = List[SchemaValue]()
    bag_values.append(_estimator(dt))
    bag_values.append(_int(2))
    bag_values.append(_int(0))
    bag_values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
    var bag = _made(String("BaggingClassifier"), bag_keys, bag_values)
    var ovr_keys: List[String] = [String("estimator")]
    var ovr_values = List[SchemaValue]()
    ovr_values.append(_estimator(bag))
    var ovr = _made(String("OneVsRestClassifier"), ovr_keys, ovr_values)
    var exported = List[Int]()
    var ok = False
    try:
        _fit(ovr, x, codes, 2)
        exported = _handles(meta_admit_result(member_state_find(ovr), String("estimators_")), String("estimators_"))
        member_state_free(_family(String("OneVsRestClassifier")), ovr)  # the META freed while its exports live
        ovr = 0
        ok = len(exported) > 0
        for u in range(len(exported)):  # small-loop(the exported units)
            var entry = member_state_find(exported[u])
            ok = ok and entry[].record.fitted
            # the export's OWN nested trees: read through its own plan store entry and nested states
            var trees = _handles(meta_admit_result(entry, String("estimators_")), String("estimators_"))
            ok = ok and len(trees) == 2
            for t in range(len(trees)):  # small-loop(its trees)
                member_state_free(_family(String("DecisionTreeClassifier")), trees[t])
    finally:
        for u in range(len(exported)):  # small-loop(the exported units)
            try:
                member_state_free(_family(String("BaggingClassifier")), exported[u])
            except:
                pass
        if ovr != 0:
            member_state_free(_family(String("OneVsRestClassifier")), ovr)
        member_state_free(_family(String("BaggingClassifier")), bag)
        member_state_free(_family(String("DecisionTreeClassifier")), dt)
    return ok


def _case_initial_imputer() raises -> Bool:
    var x = _x()
    var keys: List[String] = [String("missing_values"), String("max_iter")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.0, String("")))
    values.append(_int(2))
    var imputer = _made(String("IterativeImputer"), keys, values)
    var exported = List[Int]()
    var ok = False
    try:
        _fit(imputer, x, List[Int32](), 0)
        exported = _handles(meta_admit_result(member_state_find(imputer), String("initial_imputer_")),
                            String("initial_imputer_"))
        member_state_free(_family(String("IterativeImputer")), imputer)  # freed while its export lives
        imputer = 0
        ok = len(exported) == 1 and member_state_find(exported[0])[].record.fitted
    finally:
        for u in range(len(exported)):  # small-loop(the one export)
            try:
                member_state_free(_family(String("SimpleImputer")), exported[u])
            except:
                pass
        if imputer != 0:
            member_state_free(_family(String("IterativeImputer")), imputer)
    return ok


def test_exports_outlive_their_meta() raises:
    comptime cases = 2
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())

    def one_case(c: Int) {imm failed_at}:
        var verdict = UInt8(0)
        try:
            var ok = _case_nested_meta() if c == 0 else _case_initial_imputer()
            if not ok:
                verdict = UInt8(1)
        except:
            verdict = UInt8(2)
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict

    host_parallelize(one_case, cases)
    require(failed[0] == UInt8(0), "a fitted nested META export outlives its meta-estimator (verdict "
            + String(Int(failed[0])) + ")")
    require(failed[1] == UInt8(0), "initial_imputer_ outlives its IterativeImputer (verdict " + String(Int(failed[1]))
            + ")")
    _ = len(failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
