# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A model-selection fold of the C library's GPU LogisticRegression is gathered ON THE DEVICE (lane
w81-logistic-fold, 2026-12-14; glm/logistic_member.mojo `_fold_op`, core/member_fold_x.mojo).

Audit w80a-misc read `logistic_route_row` (glm/member_route_rows_fam2a.mojo, 'no resident fold': `route.second` never
set) and concluded that every search fold of a GPU LogisticRegression is gathered on the host, the loss lane
w76-route-sweep repaired for PCA / TruncatedSVD. Reading the member settles it the other way: `route.second` served
only THE RESIDENT FOLD (`_resident`: a device-home X store and a device-home int64 index store, which only the deleted
Python model selection built; removed as dead by audit w90a-seq, recoverable at 8a1969680c), and a C search's fold (the whole host X, a host row index, the search's scope and pin:
ensemble/ensemble_member.mojo `_fit_search`, core/resident_scope.mojo `resident_offer`) goes through `_fold_op`: X
found or put once in the scope's x_prep cache (`xp_store_ref`, which the GPU column publishes on its first miss,
core/store_entry_table.mojo), the fold's rows taken on the device, the QN entry reading THE FOLD X WORD at its upload
(glm/estimator.mojo `qn_fit_host` / the query bodies, `fold_x_fill`). No check took the C library's own plan through
that path; this one does, and fails if the capability answer, the store publication or the device take is lost.

    case 0  binary (QN logistic loss), no sample weights
    case 1  three classes (QN softmax loss), sample weights
            on the C library's GPU plan (core/member_route_resolve.mojo `member_route`, the column's own words): the
            member answers MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE; the route's image publishes the x_prep store;
            the fit of the train fold (rows 0..63 of 96 x 3 as int32 row numbers over the whole X, y and weights)
            then the test fold's decision_function give the same bytes (a) with no scope (the member's own slot),
            (b) inside a resident scope with X pinned, as (c) the same calls over the rows gathered by the check
            (the host-input route of the same entry, whose device and CPU columns the release's one verification
            compares); the scoped fit keeps the pin, only the scope's X stays in the store, the scope's close frees
            it

Fail-proof edits (each must fail both cases): drop `fold = MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE` from the
capability answer of glm/logistic_member.mojo; drop `seam_store_publish()` from core/store_entry_table.mojo
`xp_store_ref` (the store is not published: the capability answer and the fold refuse); take `fold.index` rows of
the wrong base in core/member_fold_x.mojo `member_fold_x_open` (the bytes differ).
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_DECISION,
    MEMBER_OP_CAPABILITIES, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
)
from core.member_dtypes import MEMBER_I32
from core.member_families import MEMBER_FAMILY_LOGISTIC
from core.member_route_resolve import member_route, MEMBER_ROUTE_KIND_NONE
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.entry_table import EntryRef, entry_ref_mode, entry_ref_vendor
from core.store_entry_table import xp_store_ref
from core.arena_cache_run import arena_scope_new, arena_scope_close, arena_cache_live

comptime CASES = 2
comptime _ROWS = 96
comptime _D = 3
comptime _TRAIN = 64
comptime _TEST = _ROWS - _TRAIN


def _next(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _uniform4(seed: Int) -> List[Float32]:
    var state = UInt64(seed)
    var out = List[Float32](capacity=_ROWS * _D)
    for _ in range(_ROWS * _D):  # driver-loop: over the fixture's words (small)
        out.append(Float32(Float64(_next(state) >> 11) * (1.0 / 9007199254740992.0) * 4.0))
    return out^


def _classes(which: Int) -> Int:
    return 2 if which == 0 else 3


def _targets(which: Int) -> Int:
    """Decision columns: one for two classes, one per class for more (glm/logistic_member.mojo `_decision`)."""
    return 1 if which == 0 else 3


def _codes(x: List[Float32], which: Int) -> List[Int32]:
    """Class codes 0..classes-1 from the first two features (every class in the train fold)."""
    var out = List[Int32](capacity=_ROWS)
    for r in range(_ROWS):  # driver-loop: over the fixture's rows (small)
        var s = Int(x[r * _D]) + Int(x[r * _D + 1])
        if which == 0:
            out.append(Int32(1) if s >= 4 else Int32(0))
        else:
            out.append(Int32((s + r) % 3))
    return out^


def _weights() -> List[Float32]:
    var out = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # driver-loop: over the fixture's rows (small)
        out.append(Float32(0.5) + Float32(r % 4) * Float32(0.25))
    return out^


def _new(plan: MemberPlan) raises -> Int:
    # kind 0, fit_intercept, l1 0, l2 1, max_iter 100, linesearch_max_iter 20, lbfgs_memory 5, penalty_normalized,
    # tol 1e-4, the change tolerance 1e-6 (glm/logistic_member.mojo's ten words; member_class_weight.mojo's fixture)
    var words: List[Float64] = [0.0, 1.0, 0.0, 1.0, 100.0, 20.0, 5.0, 1.0, 1e-4, 1e-6]
    var call = MemberCall(plan.route)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(words)
    return call.state


def _free(plan: MemberPlan, state: Int) raises:
    var call = MemberCall(plan.route)
    call.state = state
    _ = member_call(plan.member, MEMBER_OP_FREE, call)


struct _Arm(Movable):
    var words: List[UInt32]
    var pin_kept: List[Int]

    def __init__(out self):
        self.words = List[UInt32]()
        self.pin_kept = List[Int]()


def _rows(src: List[Float32], lo: Int, hi: Int, width: Int) -> List[Float32]:
    var out = List[Float32](capacity=(hi - lo) * width)
    for i in range(lo * width, hi * width):  # driver-loop: over the fixture's words (small)
        out.append(src[i])
    return out^


def _arm(plan: MemberPlan, which: Int, x: List[Float32], y: List[Int32], w: List[Float32], indexed: Bool,
         scope: Int, pin: Int) raises -> _Arm:
    """The fit of the train fold, then the test fold's decision_function: with `indexed` the whole X, y and weights
    plus int32 row numbers; without it the rows gathered here (the host-input route)."""
    var arm = _Arm()
    var weighted = which == 1
    var train_index = List[Int32](capacity=_TRAIN)
    for i in range(_TRAIN):  # driver-loop: over the fixture's train rows (small)
        train_index.append(Int32(i))
    var test_index = List[Int32](capacity=_TEST)
    for i in range(_TRAIN, _ROWS):  # driver-loop: over the fixture's test rows (small)
        test_index.append(Int32(i))
    var x_train = _rows(x, 0, _TRAIN, _D)
    var x_test = _rows(x, _TRAIN, _ROWS, _D)
    var y_train = List[Int32](capacity=_TRAIN)
    for i in range(_TRAIN):  # driver-loop: over the fixture's train rows (small)
        y_train.append(y[i])
    var w_train = _rows(w, 0, _TRAIN, 1)
    var scores = List[Float32](length=_TEST * _targets(which), fill=0.0)
    var state = _new(plan)
    try:
        var fit = MemberCall(plan.route)
        fit.state = state
        fit.scope = scope
        fit.pin = pin
        fit.classes = _classes(which)
        if indexed:
            fit.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
            fit.y = MemberMatrix(Int(y.unsafe_ptr()), _ROWS, 1, MEMBER_I32)
            if weighted:
                fit.weights = MemberMatrix(Int(w.unsafe_ptr()), _ROWS, 1)
            fit.row_index = MemberMatrix(Int(train_index.unsafe_ptr()), _TRAIN, 1, MEMBER_I32)
        else:
            fit.x = MemberMatrix(Int(x_train.unsafe_ptr()), _TRAIN, _D)
            fit.y = MemberMatrix(Int(y_train.unsafe_ptr()), _TRAIN, 1, MEMBER_I32)
            if weighted:
                fit.weights = MemberMatrix(Int(w_train.unsafe_ptr()), _TRAIN, 1)
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        arm.pin_kept.append(fit.pin_kept)
        var query = MemberCall(plan.route)
        query.state = state
        query.scope = scope
        query.pin = pin
        if indexed:
            query.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
            query.row_index = MemberMatrix(Int(test_index.unsafe_ptr()), _TEST, 1, MEMBER_I32)
        else:
            query.x = MemberMatrix(Int(x_test.unsafe_ptr()), _TEST, _D)
        query.dst = MemberMatrix(Int(scores.unsafe_ptr()), _TEST, _targets(which))
        _ = member_call(plan.member, MEMBER_OP_DECISION, query)
        arm.pin_kept.append(query.pin_kept)
    finally:
        _free(plan, state)
    for i in range(len(scores)):  # driver-loop: over the test fold's scores (small)
        arm.words.append(bitcast[DType.uint32](scores[i]))
    _ = len(train_index) + len(test_index) + len(x_train) + len(x_test) + len(y_train) + len(w_train)
    _ = len(x) + len(y) + len(w)
    return arm^


def _same(name: String, got: _Arm, want: _Arm) raises:
    require(len(got.words) == len(want.words) and len(got.words) > 0, name + ": output sizes")
    for i in range(len(got.words)):  # driver-loop: over the arm's output words (small)
        require(got.words[i] == want.words[i], name + ": word " + String(i))


def _route_case(which: Int) raises:
    """Cases 0 and 1 (module note)."""
    var plan = member_route(MEMBER_FAMILY_LOGISTIC, MEMBER_ROUTE_KIND_NONE, MEMBER_ROUTE_DEVICE_DEFAULT,
                            MEMBER_ROUTE_MODE_DEFAULT, -1)
    var name = String("LogisticRegression (") + String(_classes(which)) + " classes)"
    var probe = MemberCall(plan.route)
    var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    require((mask & MEMBER_CAN_ROW_INDEX) != 0 and (mask & MEMBER_CAN_SCOPE) != 0,
            name + ": the C library's GPU plan answers MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE")
    var store = xp_store_ref(entry_ref_mode(plan.route.entry), entry_ref_vendor(plan.route.entry))
    var x = _uniform4(20261214)
    var y = _codes(x, which)
    var w = _weights()
    var gathered = _arm(plan, which, x, y, w, False, -1, 0)
    var own_slot = _arm(plan, which, x, y, w, True, -1, 0)
    _same(name + ": device fold (own slot) vs host-gathered rows", own_slot, gathered)
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var scoped = _arm(plan, which, x, y, w, True, scope, 1)
        _same(name + ": device fold (resident scope) vs host-gathered rows", scoped, gathered)
        require(scoped.pin_kept[0] == 1, name + ": the scoped fit keeps X with the caller's pin")
        require(arena_cache_live(store) == live_before + 1, name + ": only the scope's X stays in the store")
    finally:
        _ = arena_scope_close(scope)
    require(arena_cache_live(store) == live_before, name + ": the scope's close frees X from the store")
    _ = len(x) + len(y) + len(w)


def test_logistic_route_fold() raises:
    check_cases_serial("logistic_route_fold", CASES, _route_case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_logistic_route_fold]()
    suite^.run()
