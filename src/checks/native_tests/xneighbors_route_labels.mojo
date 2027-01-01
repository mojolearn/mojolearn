# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEIGHTED SUPPORT MAP of the C library's GPU OneClassSVM (lane w81-logistic-fold, 2026-12-14;
cluster/member_route_rows_fam2d.mojo `_device_slots`, the XNeighbors OneClassSVM branch).

A weighted OneClassSVM fit whose solve dropped rows (a zero sample weight) maps its support prefix through the kept
rows by the labels gather on `route.third` (cluster/xneighbors_member.mojo `_oc_fit`), else on the host kernels. The
Python public door put the GPU estimator's labels image there (bindings/xneighbors_public_door.mojo:1097-1103 at
e8b04101e1^); deleting bindings/ (e8b04101e1) lost it and no check failed, because the member checks build their
routes by hand on the host column (mf_nbr6_xneighbors.mojo). This check takes the plan the C library builds
(core/member_route_resolve.mojo `member_route`, the column's own words). Device column only.

    case 0  the GPU plan of OneClassSVM (XNeighbors 12, kind OCSVM) carries the labels gather in `third`; a weighted
            precomputed fit (24 x 24 linear Gram, rows 3, 10 and 17 weighted 0) gives the same support indices and
            dual coefficients as the same fit on the same plan with `third` taken away (the host kernels' gather), and
            no support index names a dropped row

Fail-proof edit (must fail the case): drop `route.third` / `route.has_third` from the OneClassSVM branch of
`_device_slots`.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_EXPORT,
)
from core.member_families import MEMBER_FAMILY_XNEIGHBORS
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from cluster.xneighbors_member import XNEIGHBORS_KIND_OCSVM, OC_BLOCK_DUAL, OC_BLOCK_SUPPORT, OC_GAMMA_VALUE
from svm.svc_ocsvm_native_run import OC_SOLVE_GRAM

comptime CASES = 1
comptime _D = 3
comptime _N = 24


def _rows(count: Int, width: Int, seed: Int) -> List[Float32]:
    """`count` x `width` float32 words in [0, 1) (mf_nbr6_xneighbors.mojo's generator)."""
    var values = List[Float32](length=count * width, fill=Float32(0.0))
    var s = UInt64(seed)
    for i in range(count * width):  # small-loop: the fixed test rows (at most a few hundred words)
        s = s * 6364136223846793005 + 1442695040888963407
        values[i] = Float32(Float64(Int(s >> 40)) / 16777216.0)
    return values^


def _gram(a: List[Float32], n: Int) -> List[Float32]:
    """The linear kernel a a^T (n x n float32), the caller's precomputed matrix."""
    var k = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):  # small-loop: the fixed test Gram (24 x 24)
        for j in range(n):  # small-loop: one Gram row
            var acc = Float32(0.0)
            for f in range(_D):  # small-loop: three features
                acc += a[i * _D + f] * a[j * _D + f]
            k[i * n + j] = acc
    return k^


def _words() -> List[Float64]:
    """OneClassSVM NEW words: nu 0.5, gamma by value, max_iter -1 (cap 10000000), tol 1e-3, the Gram solve,
    weighted fits (word [12]), a precomputed kernel (word [13])."""
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_OCSVM), 0.0, 0.5, 0.0, 0.0, Float64(OC_GAMMA_VALUE), 0.0,
        10000000.0, 0.001, Float64(OC_SOLVE_GRAM), 0.0, 0.0, 1.0, 1.0]
    return words^


struct _Fit(Movable):
    var support: List[Int32]
    var dual: List[Float32]

    def __init__(out self):
        self.support = List[Int32]()
        self.dual = List[Float32]()


def _fit(plan: MemberPlan, k: List[Float32], w: List[Float32]) raises -> _Fit:
    var out = _Fit()
    var words = _words()
    var made = MemberCall(plan.route)
    made.params = Int(words.unsafe_ptr())
    made.param_count = len(words)
    _ = member_call(plan.member, MEMBER_OP_NEW, made)
    _ = len(words)
    var state = made.state
    try:
        var fit = MemberCall(plan.route, state)
        fit.x = MemberMatrix(Int(k.unsafe_ptr()), _N, _N)
        fit.weights = MemberMatrix(Int(w.unsafe_ptr()), _N, 1)
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        var ask = MemberCall(plan.route, state)
        ask.block = OC_BLOCK_SUPPORT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
        var support = ask.dst
        var at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=support.data)
        for i in range(support.rows * support.cols):  # small-loop: the exported support words
            out.support.append(at[i])
        var dual_ask = MemberCall(plan.route, state)
        dual_ask.block = OC_BLOCK_DUAL
        _ = member_call(plan.member, MEMBER_OP_EXPORT, dual_ask)
        var dual = dual_ask.dst
        var dp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dual.data)
        for i in range(dual.rows * dual.cols):  # small-loop: the exported dual words
            out.dual.append(dp[i])
    finally:
        var gone = MemberCall(plan.route, state)
        _ = member_call(plan.member, MEMBER_OP_FREE, gone)
    _ = len(k) + len(w)
    return out^


def _route_case(which: Int) raises:
    """Case 0 (module note)."""
    _ = which
    var plan = member_route(MEMBER_FAMILY_XNEIGHBORS, XNEIGHBORS_KIND_OCSVM, MEMBER_ROUTE_DEVICE_DEFAULT,
                            MEMBER_ROUTE_MODE_DEFAULT, -1)
    require(plan.route.has_third, "OneClassSVM: the C library's GPU row carries the labels gather in `third`")
    var x = _rows(_N, _D, 11)
    var k = _gram(x, _N)
    var w = List[Float32](length=_N, fill=Float32(1.0))
    w[3] = 0.0
    w[10] = 0.0
    w[17] = 0.0
    var device = _fit(plan, k, w)
    var host_plan = plan.copy()
    host_plan.route.has_third = False
    var host = _fit(host_plan, k, w)
    require(len(device.support) == len(host.support) and len(device.support) > 0, "OneClassSVM: support count")
    require(len(device.dual) == len(host.dual), "OneClassSVM: dual count")
    for i in range(len(device.support)):  # small-loop: the support words
        require(device.support[i] == host.support[i], "OneClassSVM: support index " + String(i))
        var row = Int(device.support[i])
        require(row != 3 and row != 10 and row != 17, "OneClassSVM: a support names a dropped row")
    for i in range(len(device.dual)):  # small-loop: the dual words
        require(device.dual[i] == host.dual[i], "OneClassSVM: dual coefficient " + String(i))
    _ = len(x) + len(k) + len(w)


def test_xneighbors_route_labels() raises:
    check_cases_serial("xneighbors_route_labels", CASES, _route_case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_xneighbors_route_labels]()
    suite^.run()
