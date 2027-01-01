# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT STORES of the GaussianMixture, DBSCAN and KernelDensity members in the C library (lane
w76-route-sweep, 2026-12-14; cluster/member_route_rows_fam2d.mojo `_device_slots`).

Deleting bindings/ (e8b04101e1) lost the step that put each family's device store into these members' routes (the
Python doors' `family_store_route`: the mixture store, the estimators store) and no check failed, because the scope
checks (mixture_member_scope, dbscan_member_scope, kde_member_scope) build their device routes by hand: on a GPU
column the members answered no MEMBER_CAN_SCOPE, so a C search's folds were gathered on the host cores inside the GPU
fit and nothing stayed resident. This check takes the plans the C library builds (core/member_route_resolve.mojo
`member_route`, the column's own words) and fails on that loss. Device column only (the host column's rows carry no
store and its members answer no MEMBER_CAN_SCOPE, as before).

    case 0..2  GaussianMixture (26), DBSCAN (27, kind 1), KernelDensity (27, kind 0): the route carries the family's
               store in `second` with the entry's DEV_STORE bit; a live state answers MEMBER_CAN_ROW_INDEX and
               MEMBER_CAN_SCOPE; a fit of the train fold (rows 0..63 of 96 x 3 as int32 row numbers, then a query of
               the test fold) inside a resident scope with X pinned gives the same bytes as the same calls with the
               host row index and no scope (the member's host gather): the fit's labels (GaussianMixture,
               DBSCAN), the test fold's score_samples (GaussianMixture, KernelDensity) or predicted labels
               (DBSCAN); the scoped fit keeps the pin, only the scope's X stays in the store, the scope's close
               frees it

Fail-proof edits (each must fail its case): drop the `route.second` of the Mixture branch of `_device_slots` (case
0), of the Density branch (cases 1, 2).

The fixtures (NEW words, data) are those of the three hand-route scope checks, so a failure here and a pass there
points at the row, not the member.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_CAPABILITIES, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
)
from core.member_dtypes import MEMBER_I32
from core.member_families import MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_DENSITY
from core.member_route_resolve import member_route, MEMBER_ROUTE_KIND_NONE
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from mixture.mixture_native_api import MIXTURE_CAP_DEV_STORE
from dbscan.dbscan_native_api import DBSCAN_CAP_DEV_STORE
from kde.kde_native_api import KDE_CAP_DEV_STORE
from core.arena_cache_run import arena_scope_new, arena_scope_close, arena_cache_live

comptime CASES = 3
comptime _ROWS = 96
comptime _D = 3
comptime _TRAIN = 64
comptime _TEST = _ROWS - _TRAIN
#: The Density kinds (cluster/member_route_rows_fam2d.mojo `_DENSITY_KIND_*`).
comptime _KDE = 0
comptime _DBSCAN = 1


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


def _plan(which: Int) raises -> MemberPlan:
    """The C library's plan of case `which` on this column."""
    if which == 0:
        return member_route(MEMBER_FAMILY_MIXTURE, MEMBER_ROUTE_KIND_NONE, MEMBER_ROUTE_DEVICE_DEFAULT,
                            MEMBER_ROUTE_MODE_DEFAULT, -1)
    return member_route(MEMBER_FAMILY_DENSITY, _DBSCAN if which == 1 else _KDE, MEMBER_ROUTE_DEVICE_DEFAULT,
                        MEMBER_ROUTE_MODE_DEFAULT, -1)


def _name(which: Int) -> String:
    return String("GaussianMixture") if which == 0 else (String("DBSCAN") if which == 1 else String("KernelDensity"))


def _words(which: Int) -> List[Float64]:
    """The NEW words of the hand-route scope checks (mixture / dbscan / kde_member_scope.mojo)."""
    if which == 0:
        # n_components 3, max_iter 100, tol 1e-3, reg_covar 1e-6, random_state 7, init_params 'kmeans'
        var mixture: List[Float64] = [3.0, 100.0, 1e-3, 1e-6, bitcast[DType.float64](Int64(7)), 0.0]
        return mixture^
    if which == 1:
        # DBSCAN: eps 0.6, min_samples 3, euclidean, brute force, max_iterations None, the provider's budget,
        # prediction_data True
        var dbscan: List[Float64] = [1.0, 0.6, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        return dbscan^
    # KernelDensity: bandwidth 0.75, kernel 'gaussian', metric euclidean
    var kde: List[Float64] = [0.0, 0.75, 0.0, 0.0]
    return kde^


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
    """The fit of the train fold, then the test fold's query, both as the whole X plus int32 row numbers."""
    var arm = _Arm()
    var train_index = List[Int32](capacity=_TRAIN)
    for i in range(_TRAIN):  # driver-loop: over the fixture's train rows (small)
        train_index.append(Int32(i))
    var test_index = List[Int32](capacity=_TEST)
    for i in range(_TRAIN, _ROWS):  # driver-loop: over the fixture's test rows (small)
        test_index.append(Int32(i))
    var labels = List[Int32](length=_TRAIN, fill=0)
    var predicted = List[Int32](length=_TEST, fill=0)
    var samples = List[Float32](length=_TEST, fill=0.0)
    var state = _new(plan, which)
    try:
        var fit = MemberCall(plan.route)
        fit.state = state
        fit.scope = scope
        fit.pin = pin
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        fit.row_index = MemberMatrix(Int(train_index.unsafe_ptr()), _TRAIN, 1, MEMBER_I32)
        if which != 2:
            fit.fit_output = MEMBER_OP_PREDICT
            fit.dst = MemberMatrix(Int(labels.unsafe_ptr()), _TRAIN, 1, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        arm.pin_kept.append(fit.pin_kept)
        var query = MemberCall(plan.route)
        query.state = state
        query.scope = scope
        query.pin = pin
        query.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        query.row_index = MemberMatrix(Int(test_index.unsafe_ptr()), _TEST, 1, MEMBER_I32)
        if which == 1:
            query.dst = MemberMatrix(Int(predicted.unsafe_ptr()), _TEST, 1, MEMBER_I32)
            _ = member_call(plan.member, MEMBER_OP_PREDICT, query)
        else:
            query.dst = MemberMatrix(Int(samples.unsafe_ptr()), _TEST, 1)
            _ = member_call(plan.member, MEMBER_OP_SCORE_SAMPLES, query)
        arm.pin_kept.append(query.pin_kept)
    finally:
        _free(plan, state)
    if which != 2:
        for i in range(_TRAIN):  # driver-loop: over the fit's labels (small)
            arm.words.append(UInt32(Int(labels[i]) & 0xFFFFFFFF))
    if which == 1:
        for i in range(_TEST):  # driver-loop: over the predicted labels (small)
            arm.words.append(UInt32(Int(predicted[i]) & 0xFFFFFFFF))
    else:
        for i in range(_TEST):  # driver-loop: over the test fold's scores (small)
            arm.words.append(bitcast[DType.uint32](samples[i]))
    _ = len(train_index) + len(test_index) + len(labels) + len(predicted) + len(samples) + len(x)
    return arm^


def _route_case(which: Int) raises:
    """Cases 0..2 (module note)."""
    var plan = _plan(which)
    var name = _name(which)
    var store_bit = MIXTURE_CAP_DEV_STORE if which == 0 else (DBSCAN_CAP_DEV_STORE if which == 1 else KDE_CAP_DEV_STORE)
    require((plan.route.flags & store_bit) != 0, name + ": the GPU column's entry answers its DEV_STORE bit")
    require(plan.route.has_second, name + ": the C library's GPU row carries the family's store in `second`")
    var probe = MemberCall(plan.route)
    probe.state = _new(plan, which)
    var mask = 0
    try:
        mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    finally:
        _free(plan, probe.state)
    require((mask & MEMBER_CAN_ROW_INDEX) != 0 and (mask & MEMBER_CAN_SCOPE) != 0,
            name + ": a live state answers MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE on the C library's GPU row")
    var x = _uniform4(20261124)
    var host_index = _arm(plan, which, x, -1, 0)
    var store = plan.route.second
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var scoped = _arm(plan, which, x, scope, 1)
        require(len(scoped.words) == len(host_index.words) and len(scoped.words) > 0, name + ": output sizes")
        for i in range(len(scoped.words)):  # driver-loop: over the arm's output words (small)
            require(scoped.words[i] == host_index.words[i],
                    name + ": scoped device fold vs host row index, word " + String(i))
        require(scoped.pin_kept[0] == 1, name + ": the scoped fit keeps X with the caller's pin")
        require(arena_cache_live(store) == live_before + 1, name + ": only the scope's X stays in the store")
    finally:
        _ = arena_scope_close(scope)
    require(arena_cache_live(store) == live_before, name + ": the scope's close frees X from the store")
    _ = len(x)


def test_cluster_route_stores() raises:
    check_cases_serial("cluster_route_stores", CASES, _route_case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_cluster_route_stores]()
    suite^.run()
