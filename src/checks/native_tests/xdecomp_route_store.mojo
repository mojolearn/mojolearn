# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT STORE of the IncrementalPCA and NMF members in the C library (lane w76a-route-sweep, 2026-12-14;
decomposition/member_route_rows_fam2e.mojo `xdecomp_route_row`, `xdecomp_store_row`).

The XDecomp member reads IncrementalPCA's and NMF's X through `_rows` (decomposition/xdecomp_member.mojo) and their
providers take a fold's pool id (lane vdf-scope-neural4, checked at kernel level by vdf_scope_neural4_rows), but no
route ever gave these two kinds the x_decomp pool's store: on a GPU column they answered no row index, so a C
search's folds were gathered on the host by the caller. This check takes the plans the C library builds
(core/member_route_resolve.mojo `member_route`, the column's own words) and fails on that loss. Device column only
(the host column's rows carry no store and the kinds answer no row index, as before).

    case 0..1  IncrementalPCA (32, kind 0), NMF (32, kind 3): the route carries the pool's store in `fifth` with
               SEQ_ROUTE_STORE; a live state answers MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE; a fit_transform of
               the train fold (rows 0..63 of 96 x 3 as int32 row numbers) then a transform of the test fold, inside
               a resident scope with X pinned, gives the same bytes as the same calls with the host row index and
               no scope (the member's host gather); the scoped fit keeps the pin, only the scope's X stays in the
               store, the scope's close frees it
    case 2     IncrementalPCA.partial_fit on the store route inside the scope (its provider reads host rows only,
               decomposition/xdecomp_member.mojo `_partial_rows`): served, with the bytes of the same partial_fit
               without a scope, and it puts nothing in the store

Fail-proof edits (each must fail its case): drop `xdecomp_store_row` from the IncrementalPCA branch of
`xdecomp_route_row` (case 0), from the NMF branch (case 1); make `_partial_ipca` read `_rows` again (case 2: the
provider refuses the pool id).
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_TRANSFORM, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_CAPABILITIES, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
)
from core.member_dtypes import MEMBER_I32
from core.member_families import MEMBER_FAMILY_XDECOMP
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.seq_route_words import SEQ_ROUTE_STORE
from core.arena_cache_run import arena_scope_new, arena_scope_close, arena_cache_live

comptime CASES = 3
comptime _ROWS = 96
comptime _D = 3
comptime _NC = 2
comptime _TRAIN = 64
comptime _TEST = _ROWS - _TRAIN
#: The XDecomp kinds (decomposition/xdecomp_member.mojo XDECOMP_KIND_IPCA / XDECOMP_KIND_NMF).
comptime _IPCA = 0
comptime _NMF = 3


def _next(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _uniform4(seed: Int) -> List[Float32]:
    """Non-negative words in [0, 4) (NMF reads a non-negative X)."""
    var state = UInt64(seed)
    var values = List[Float32](capacity=_ROWS * _D)
    for _ in range(_ROWS * _D):  # driver-loop: over the fixture's words (small)
        values.append(Float32(Float64(_next(state) >> 11) * (1.0 / 9007199254740992.0) * 4.0))
    return values^


def _kind(which: Int) -> Int:
    return _NMF if which == 1 else _IPCA


def _name(which: Int) -> String:
    return String("NMF") if which == 1 else String("IncrementalPCA")


def _words(which: Int) -> List[Float64]:
    """The NEW words (core/schema/xdecomp.json packs)."""
    if which == 1:
        # NMF: kind 3, n_components 2, init None (-1), solver 'mu' (1), beta_loss 'frobenius' (2), max_iter 50,
        # tol 1e-4, alpha_W 0, alpha_H 0, l1_ratio 0, shuffle False, random_state None (0), store_history False (word 12,
        # lane w530-t11b)
        var nmf: List[Float64] = [3.0, Float64(_NC), -1.0, 1.0, 2.0, 50.0, 1e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        return nmf^
    # IncrementalPCA: kind 0, n_components 2, whiten False, batch_size 5
    var ipca: List[Float64] = [0.0, Float64(_NC), 0.0, 5.0]
    return ipca^


def _new(plan: MemberPlan, which: Int) raises -> Int:
    var words = _words(which)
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


def _arm(plan: MemberPlan, which: Int, x: List[Float32], scope: Int, pin: Int) raises -> _Arm:
    """fit_transform of the train fold, then transform of the test fold, both as the whole X plus int32 rows."""
    var arm = _Arm()
    var train_index = List[Int32](capacity=_TRAIN)
    for i in range(_TRAIN):  # driver-loop: over the fixture's train rows (small)
        train_index.append(Int32(i))
    var test_index = List[Int32](capacity=_TEST)
    for i in range(_TRAIN, _ROWS):  # driver-loop: over the fixture's test rows (small)
        test_index.append(Int32(i))
    var fitted = List[Float32](length=_TRAIN * _NC, fill=0.0)
    var projected = List[Float32](length=_TEST * _NC, fill=0.0)
    var state = _new(plan, which)
    try:
        var fit = MemberCall(plan.route)
        fit.state = state
        fit.scope = scope
        fit.pin = pin
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        fit.row_index = MemberMatrix(Int(train_index.unsafe_ptr()), _TRAIN, 1, MEMBER_I32)
        fit.fit_output = MEMBER_OP_TRANSFORM
        fit.dst = MemberMatrix(Int(fitted.unsafe_ptr()), _TRAIN, _NC)
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        arm.pin_kept.append(fit.pin_kept)
        var query = MemberCall(plan.route)
        query.state = state
        query.scope = scope
        query.pin = pin
        query.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        query.row_index = MemberMatrix(Int(test_index.unsafe_ptr()), _TEST, 1, MEMBER_I32)
        query.dst = MemberMatrix(Int(projected.unsafe_ptr()), _TEST, _NC)
        _ = member_call(plan.member, MEMBER_OP_TRANSFORM, query)
        arm.pin_kept.append(query.pin_kept)
    finally:
        _free(plan, state)
    for i in range(_TRAIN * _NC):  # driver-loop: over the fit's output words (small)
        arm.words.append(bitcast[DType.uint32](fitted[i]))
    for i in range(_TEST * _NC):  # driver-loop: over the test fold's output words (small)
        arm.words.append(bitcast[DType.uint32](projected[i]))
    _ = len(train_index) + len(test_index) + len(fitted) + len(projected) + len(x)
    return arm^


def _same(a: _Arm, b: _Arm, what: String) raises:
    require(len(a.words) == len(b.words) and len(a.words) > 0, what + ": output sizes")
    for i in range(len(a.words)):  # driver-loop: over the arm's output words (small)
        require(a.words[i] == b.words[i], what + ", word " + String(i))


def _plan(which: Int) raises -> MemberPlan:
    """The C library's plan of the kind on this column."""
    return member_route(MEMBER_FAMILY_XDECOMP, _kind(which), MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)


def _route_case(which: Int) raises:
    """Cases 0..1 (module note)."""
    var plan = _plan(which)
    var name = _name(which)
    require((plan.route.flags & SEQ_ROUTE_STORE) != 0 and plan.route.has_fifth,
            name + ": the C library's GPU row carries the x_decomp pool's store in `fifth`")
    var probe = MemberCall(plan.route)
    probe.state = _new(plan, which)
    var mask = 0
    try:
        mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    finally:
        _free(plan, probe.state)
    require((mask & MEMBER_CAN_ROW_INDEX) != 0 and (mask & MEMBER_CAN_SCOPE) != 0,
            name + ": a live state answers MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE on the C library's GPU row")
    var x = _uniform4(20261214)
    var host_index = _arm(plan, which, x, -1, 0)
    var store = plan.route.fifth
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var scoped = _arm(plan, which, x, scope, 1)
        _same(scoped, host_index, name + ": scoped device fold vs host row index")
        require(scoped.pin_kept[0] == 1, name + ": the scoped fit keeps X with the caller's pin")
        require(scoped.pin_kept[1] == 0, name + ": the test fold finds X resident")
        require(arena_cache_live(store) == live_before + 1, name + ": only the scope's X stays in the store")
    finally:
        _ = arena_scope_close(scope)
    require(arena_cache_live(store) == live_before, name + ": the scope's close frees X from the store")
    _ = len(x)


def _partial(plan: MemberPlan, x: List[Float32], scope: Int, pin: Int) raises -> _Arm:
    """IncrementalPCA.partial_fit of the train fold (the state's own words), then transform of the test fold
    without a scope (the transform is case 0's; only the partial_fit is under test here)."""
    var arm = _Arm()
    var train_index = List[Int32](capacity=_TRAIN)
    for i in range(_TRAIN):  # driver-loop: over the fixture's train rows (small)
        train_index.append(Int32(i))
    var test_index = List[Int32](capacity=_TEST)
    for i in range(_TRAIN, _ROWS):  # driver-loop: over the fixture's test rows (small)
        test_index.append(Int32(i))
    var projected = List[Float32](length=_TEST * _NC, fill=0.0)
    var state = _new(plan, 0)
    try:
        var part = MemberCall(plan.route)
        part.state = state
        part.scope = scope
        part.pin = pin
        part.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        part.row_index = MemberMatrix(Int(train_index.unsafe_ptr()), _TRAIN, 1, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_PARTIAL_FIT, part)
        arm.pin_kept.append(part.pin_kept)
        var query = MemberCall(plan.route)
        query.state = state
        query.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        query.row_index = MemberMatrix(Int(test_index.unsafe_ptr()), _TEST, 1, MEMBER_I32)
        query.dst = MemberMatrix(Int(projected.unsafe_ptr()), _TEST, _NC)
        _ = member_call(plan.member, MEMBER_OP_TRANSFORM, query)
    finally:
        _free(plan, state)
    for i in range(_TEST * _NC):  # driver-loop: over the test fold's output words (small)
        arm.words.append(bitcast[DType.uint32](projected[i]))
    _ = len(train_index) + len(test_index) + len(projected) + len(x)
    return arm^


def _partial_case() raises:
    """Case 2 (module note)."""
    var plan = _plan(0)
    var x = _uniform4(20261215)
    var plain = _partial(plan, x, -1, 0)
    var store = plan.route.fifth
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var scoped = _partial(plan, x, scope, 1)
        _same(scoped, plain, "IncrementalPCA.partial_fit inside a scope vs without one")
        require(scoped.pin_kept[0] == 0, "IncrementalPCA.partial_fit keeps no X in the store")
        require(arena_cache_live(store) == live_before, "IncrementalPCA.partial_fit puts nothing in the store")
    finally:
        _ = arena_scope_close(scope)
    _ = len(x)


def _case(which: Int) raises:
    if which < 2:
        _route_case(which)
    else:
        _partial_case()


def test_xdecomp_route_store() raises:
    check_cases_serial("xdecomp_route_store", CASES, _case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_xdecomp_route_store]()
    suite^.run()
