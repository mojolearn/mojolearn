# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""THE RESIDENT ROUTE of the MLP, Sequence and CNN members in the C library (lane w75-seq-rows, 2026-12-14;
sequence/member_route_rows_fam2g.mojo `seq_route_store_row`, core/seq_member_rows.mojo `member_rows_open`).

Deleting bindings/ (e8b04101e1) lost the step that put the x_sequence member device store into these members' routes
(the Python doors' `seq_rows_admit`), and no check failed: the members answered no row index on a GPU column, so a
model-selection fold was gathered ON THE HOST by the caller and a resident scope kept nothing. This check takes the
plans the C library builds (core/member_route_resolve.mojo `member_route`, the column's own words) and fails if a
fold under a resident scope is not taken on the device. Device column only (the store lives on the device; the CPU
column's rows carry no store and its members answer no row index, as before).

    case 0..2  MLP (19), Sequence (20), CNN (21): the route holds the store (`seq_rows_route`), the member answers
               MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE, and the fold of a row index inside a resident scope with X
               pinned (`seq_rows_open`, the first step of every fit / predict of the three members) is a slot of the
               store (X word < 0, a taken slot), the pin is kept, only the scope's X stays in the store after the
               fold slot is freed, and the scope's close frees it
    case 3     an MLPRegressor fit on that fold (a repeat and out-of-order rows): scoped (device take) == host row
               index without a scope (the member's host gather) == the fold's rows handed as plain host words: the
               trained parameter block and the loss curve, bit for bit; the scoped fit keeps the pin and leaves only
               the scope's X in the store

Fail-proof edits (each must fail its case): drop the `seq_route_store_row` call of the MLP row in
sequence/member_route_rows_fam2g.mojo (cases 0 and 3), of the CNN row (case 2); in core/seq_member_rows.mojo
`member_rows_open` take the host-gather branch under a scope (cases 0..3: X word >= 0, no pin kept).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_call_of, member_new, member_free,
    MEMBER_I32, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_BLOCK_FAMILY, MEMBER_SCOPE_NONE,
)
from core.member_families import MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN
from core.member_route_resolve import member_route, MEMBER_ROUTE_KIND_NONE
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.seq_member_rows import seq_rows_route, seq_rows_open, seq_rows_close
from core.arena_cache_run import arena_scope_new, arena_scope_close, arena_cache_live

comptime CASES = 4
comptime _ROWS = 64
comptime _D = 4
#: The fold: rows 38 .. 0 (out of order), then row 5 again (a repeat).
comptime _FOLD = 40
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _next(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _uniform(seed: Int, count: Int) -> List[Float32]:
    var state = UInt64(seed)
    var out = List[Float32](capacity=count)
    for _ in range(count):  # driver-loop: over the fixture's words (small)
        out.append(Float32(Float64(_next(state) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0))
    return out^


def _fold() -> List[Int32]:
    var index = List[Int32](capacity=_FOLD)
    for i in range(_FOLD - 1):  # driver-loop: over the fixture's fold rows (small)
        index.append(Int32(_FOLD - 2 - i))
    index.append(Int32(5))
    return index^


def _plan(family: Int) raises -> MemberPlan:
    """The C library's plan of `family` on this column (the words a C caller's state is built from)."""
    return member_route(family, MEMBER_ROUTE_KIND_NONE, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)


def _name(family: Int) -> String:
    return String("MLP") if family == MEMBER_FAMILY_MLP else (
        String("Sequence") if family == MEMBER_FAMILY_SEQUENCE else String("CNN"))


def _route_case(family: Int) raises:
    """Cases 0..2 (module note)."""
    var plan = _plan(family)
    var name = _name(family)
    require(seq_rows_route(plan.route), name + ": the GPU column's route holds the x_sequence member store")
    var probe = member_call_of(plan)
    var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    require((mask & MEMBER_CAN_ROW_INDEX) != 0 and (mask & MEMBER_CAN_SCOPE) != 0,
        name + ": the member answers MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE on the GPU column")
    var x = _uniform(20261214 + family, _ROWS * _D)
    var index = _fold()
    var store = plan.route.fifth
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var call = member_call_of(plan)
        call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        call.row_index = MemberMatrix(Int(index.unsafe_ptr()), _FOLD, 1, MEMBER_I32)
        call.scope = scope
        call.pin = 1
        var at = _CallP(unsafe_from_address=Int(UnsafePointer(to=call)))
        var rows = seq_rows_open(at, 0, name)
        var device_x = rows.x < 0 and rows.taken >= 0
        var live_open = arena_cache_live(store)
        seq_rows_close(at, rows)
        require(device_x, name + ": a fold under a resident scope is taken on the device (a store slot), not gathered "
            + "on the host")
        require(rows.n == _FOLD and rows.d == _D, name + ": the fold's shape")
        require(call.pin_kept == 1, name + ": the scope's cache keeps X with the caller's pin")
        require(live_open == live_before + 2, name + ": the scope's X and the fold's slot are in the store")
        require(arena_cache_live(store) == live_before + 1, name + ": only the scope's X stays after the fold's free")
    finally:
        _ = arena_scope_close(scope)
    require(arena_cache_live(store) == live_before, name + ": the scope's close frees X from the store")
    _ = len(x) + len(index)


def _mlp_words() -> List[Float64]:
    """MLPRegressor NEW words (training/mlp_member.mojo): relu, adam, constant rate 1e-3, betas 0.9 / 0.999,
    epsilon 1e-8, momentum 0.9, power_t 0.5, alpha 1e-4, tol 1e-4, nesterov, no shuffle, batch auto (the whole fold),
    5 iterations, n_iter_no_change 10, seed 7, one hidden layer of 8."""
    var words: List[Float64] = [
        0.0, 3.0, 0.0, 0.0, 1e-3, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 1e-4, 1.0, 0.0, 0.0, 5.0, 10.0, 7.0, 0.0, 1.0,
        0.0, 8.0,
    ]
    return words^


struct _Arm(Movable):
    var params: List[UInt32]
    var curve: List[UInt32]
    var pin_kept: Int

    def __init__(out self):
        self.params = List[UInt32]()
        self.curve = List[UInt32]()
        self.pin_kept = 0


def _export(plan: MemberPlan, state: Int, block: Int) raises -> List[UInt32]:
    var call = member_call_of(plan, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var out = List[UInt32](capacity=call.dst.rows * call.dst.cols)
    for i in range(call.dst.rows * call.dst.cols):  # driver-loop: over the exported block's words (small)
        out.append(words[i])
    return out^


def _mlp_arm(plan: MemberPlan, x: List[Float32], y: List[Float32], indexed: Bool, scope: Int,
             pin: Int) raises -> _Arm:
    """One MLPRegressor fit of the fold: `indexed` the whole X and y plus the fold's int32 row numbers, else the
    fold's rows as plain host words (gathered here)."""
    var index = _fold()
    var x_plain = List[Float32](capacity=_FOLD * _D)
    var y_plain = List[Float32](capacity=_FOLD)
    for r in range(_FOLD):  # driver-loop: over the fixture's fold rows (small)
        var row = Int(index[r])
        for c in range(_D):  # driver-loop: over one row's words (small)
            x_plain.append(x[row * _D + c])
        y_plain.append(y[row])
    var arm = _Arm()
    var call = member_new(plan)
    try:
        if indexed:
            call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
            call.y = MemberMatrix(Int(y.unsafe_ptr()), _ROWS, 1)
            call.row_index = MemberMatrix(Int(index.unsafe_ptr()), _FOLD, 1, MEMBER_I32)
        else:
            call.x = MemberMatrix(Int(x_plain.unsafe_ptr()), _FOLD, _D)
            call.y = MemberMatrix(Int(y_plain.unsafe_ptr()), _FOLD, 1)
        call.scope = scope
        call.pin = pin
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
        arm.pin_kept = call.pin_kept
        arm.params = _export(plan, call.state, MEMBER_BLOCK_FAMILY)
        arm.curve = _export(plan, call.state, MEMBER_BLOCK_FAMILY + 2)
    finally:
        member_free(plan, call)
    _ = len(index) + len(x_plain) + len(y_plain) + len(x) + len(y)
    return arm^


def _same(a: _Arm, b: _Arm, what: String) raises:
    require(len(a.params) == len(b.params) and len(a.params) > 0, what + ": parameter block size")
    for i in range(len(a.params)):  # driver-loop: over the parameter block's words (small)
        require(a.params[i] == b.params[i], what + ": parameter bits")
    require(len(a.curve) == len(b.curve) and len(a.curve) > 0, what + ": loss curve length")
    for i in range(len(a.curve)):  # driver-loop: over the loss curve (small)
        require(a.curve[i] == b.curve[i], what + ": loss curve bits")


def _mlp_case() raises:
    """Case 3 (module note)."""
    var plan = _plan(MEMBER_FAMILY_MLP)
    plan.params = _mlp_words()
    var x = _uniform(20261214, _ROWS * _D)
    var y = _uniform(20261215, _ROWS)
    var plain = _mlp_arm(plan, x, y, False, MEMBER_SCOPE_NONE, 0)
    var host_index = _mlp_arm(plan, x, y, True, MEMBER_SCOPE_NONE, 0)
    _same(host_index, plain, "MLP: host row index vs plain fold rows")
    var store = plan.route.fifth
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var scoped = _mlp_arm(plan, x, y, True, scope, 1)
        _same(scoped, host_index, "MLP: device fold under a resident scope vs host row index")
        require(scoped.pin_kept == 1, "MLP: the scoped fit keeps X with the caller's pin")
        require(arena_cache_live(store) == live_before + 1, "MLP: only the scope's X stays in the store")
    finally:
        _ = arena_scope_close(scope)
    require(arena_cache_live(store) == live_before, "MLP: the scope's close frees X from the store")
    _ = len(x) + len(y)


def _case(which: Int) raises:
    if which == 0:
        _route_case(MEMBER_FAMILY_MLP)
    elif which == 1:
        _route_case(MEMBER_FAMILY_SEQUENCE)
    elif which == 2:
        _route_case(MEMBER_FAMILY_CNN)
    else:
        _mlp_case()


def test_seq_member_scope() raises:
    check_cases_serial("seq_member_scope", CASES, _case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_seq_member_scope]()
    suite^.run()
