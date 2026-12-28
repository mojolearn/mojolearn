# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KernelExplainer over the resident linear block (lane vdf-explain, 2026-11-24): the device route
`agnostic_device.kshap_solve_linear` (masks, synthetic rows, the linear decision, means, link and solve without
leaving the device) against

  * the HOST COLUMN: `agnostic_host.kshap_synth`, x_linear's `decision_one` (the linear member's predict word) on
    every synthetic row and on the explained rows, `agnostic_host.kshap_solve`;
  * the DEVICE MEMBER ROUTE it replaces on a GPU build: `agnostic_device.kshap_synth` (downloaded), the same host
    decision, `agnostic_device.kshap_solve` (uploaded again).

phi is asserted bit for bit (binary64 words) under IDENTICAL, over four cells: (link identity, no logit), (link
exp, no logit), (link sigmoid, logit) and LinearRegression's and Ridge's own predict (AGN_LINK_PINNED, no logit); two
chunkings of the same rows (one chunk of 3, chunks of 2 + 1) must also agree, since the route's chunk budget differs
from the member route's.

`check_outputs`: every cell and every head of the route (xtrees/glue_abi.mojo AGN_LINK_*, AGN_HEAD_*) on the device
against the HOST COLUMN'S OWN PREDICT of the models that use it, bit for bit, at 4 features and at 300 (more than one
leaf of the float32 product's contract, whose fold tree Lasso's and ElasticNet's predict runs).

Under FAST the route is not built (PSHAP_IDN_RESIDENT is IDENTICAL only): the check says so and passes.

    tools/with_identical_mode.sh pixi run mojo run -I . checks/native_tests/xtrees_agnostic_linear_check.mojo
"""
from std.math import min, max
from std.memory import bitcast
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from core.classical_host_predict import (
    host_ols_predict_targets_into, host_qn_decision, host_qn_decision_multi, host_qn_sigmoid, host_qn_softmax,
)
from core.host_predict_threads import HostF32Ptr
from gemm.contract import OP_TN
from gemm.host.gemm_host_rows import gemm_host_rows
from glm.py2mojo_rows import ROWS_LRCV_PROBA, ROWS_SGD_PROBA, rows_one
from x_linear.dispatch import decision_code_row, decision_one
from x_decomp.ops import FP
from xtrees.glue_abi import (
    AGN_LINK_PINNED, AGN_LINK_QN, AGN_LINK_CONTRACT, AGN_HEAD_NONE, AGN_HEAD_SGD_PROBA, AGN_HEAD_LRCV_PROBA,
    AGN_HEAD_QN_PROBA, AGN_HEAD_CLASS, AGN_HEAD_SIDE,
)
from xtrees import agnostic_device as agn_dev
from xtrees import agnostic_host as agn_host
from xtrees.api_kernels import kshap_schedule


comptime _R = 3
comptime _D = 4
comptime _NB = 5
comptime _K = 2
comptime _SEED = 7


struct _Sched(Movable):
    var off: List[Int64]
    var sw: List[Float64]
    var cdf: List[Float64]
    var res: List[Int64]

    def __init__(out self, M: Int, ns: Int):
        var h = max(1, M // 2)
        self.off = List[Int64](length=h + 1, fill=Int64(0))
        self.sw = List[Float64](length=h, fill=0.0)
        self.cdf = List[Float64](length=h, fill=0.0)
        self.res = List[Int64](length=6, fill=Int64(0))
        _ = kshap_schedule(M, ns, self.off.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                           self.sw.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                           self.cdf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                           self.res.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]())

    def m(self) -> Int:
        return Int(self.res[0])

    def nfixed(self) -> Int:
        return Int(self.res[1])

    def nfull(self) -> Int:
        return Int(self.res[2])

    def npaired(self) -> Int:
        return Int(self.res[3])

    def L(self) -> Int:
        return Int(self.res[4])

    def wrand(self) -> UInt64:
        return UInt64(self.res[5])


def _fixture(n: Int, salt: Int) -> List[Float32]:
    var v = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture values)
        v[i] = Float32(((i * 37 + salt * 11) % 23) - 11) / Float32(8.0)
    return v^


def _decide(rows: Int, x: Int, wb: Int, model_link: Int) -> List[Float32]:
    """The linear member's predict word on `rows` float32 rows of _D features: x_linear `decision_one`, or under
    AGN_LINK_PINNED the host column's LinearRegression / Ridge predict (core/classical_host_predict.mojo)."""
    var y = List[Float32](length=max(rows * _K, 1), fill=Float32(0))
    var xp = FP(unsafe_from_address=x)
    var wp = FP(unsafe_from_address=wb)
    if model_link == AGN_LINK_PINNED:
        var coef = List[Float32](capacity=_K * _D)
        var bias = List[Float64](capacity=_K)
        for c in range(_K):  # small-loop(fixture outputs)
            for j in range(_D):  # small-loop(fixture features)
                coef.append(wp[unsafe_offset=c * (_D + 1) + j])
            bias.append(Float64(wp[unsafe_offset=c * (_D + 1) + _D]))
        host_ols_predict_targets_into(
            HostF32Ptr(unsafe_from_address=x), HostF32Ptr(unsafe_from_address=Int(coef.unsafe_ptr())),
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bias.unsafe_ptr())),
            HostF32Ptr(unsafe_from_address=Int(y.unsafe_ptr())), rows, _D, _K, 1)
        _ = len(coef)  # read through their addresses above
        _ = len(bias)
        return y^
    for i in range(rows):  # small-loop(fixture rows)
        for c in range(_K):  # small-loop(fixture outputs)
            y[i * _K + c] = decision_one(xp, i, _D, wp, c, model_link)
    return y^


def _member_route(device: Bool, x: List[Float32], bg: List[Float32], wb: List[Float32], fnull: List[Float64],
                  s: _Sched, model_link: Int, logit: Bool) raises -> List[Float64]:
    """The member route of one chunk of _R rows: synth, the host decision, solve (host or device glue)."""
    var m = s.m()
    var phi = List[Float64](length=_R * _D * _K, fill=0.0)
    var syn = List[Float32](length=max(_R * m * _NB * _D, 1), fill=Float32(0))
    var so = Int(s.off.unsafe_ptr())
    var sw = Int(s.sw.unsafe_ptr())
    var cd = Int(s.cdf.unsafe_ptr())
    if device:
        agn_dev.kshap_synth(Int(x.unsafe_ptr()), Int(bg.unsafe_ptr()), so, sw, cd, Int(syn.unsafe_ptr()), _R, _NB,
                            _D, m, s.nfixed(), s.nfull(), s.npaired(), s.L(), _SEED, 0, s.wrand())
    else:
        agn_host.kshap_synth(Int(x.unsafe_ptr()), Int(bg.unsafe_ptr()), so, sw, cd, Int(syn.unsafe_ptr()), _R, _NB,
                             _D, m, s.nfixed(), s.nfull(), s.npaired(), s.L(), _SEED, 0, s.wrand())
    var out = _decide(_R * m * _NB, Int(syn.unsafe_ptr()), Int(wb.unsafe_ptr()), model_link)
    var fx = _decide(_R, Int(x.unsafe_ptr()), Int(wb.unsafe_ptr()), model_link)
    if device:
        agn_dev.kshap_solve(Int(out.unsafe_ptr()), Int(fx.unsafe_ptr()), Int(fnull.unsafe_ptr()), so, sw, cd,
                            Int(phi.unsafe_ptr()), _R, _NB, _D, _K, m, s.nfixed(), s.nfull(), s.npaired(), s.L(),
                            _SEED, 0, s.wrand(), logit)
    else:
        agn_host.kshap_solve(Int(out.unsafe_ptr()), Int(fx.unsafe_ptr()), Int(fnull.unsafe_ptr()), so, sw, cd,
                             Int(phi.unsafe_ptr()), _R, _NB, _D, _K, m, s.nfixed(), s.nfull(), s.npaired(), s.L(),
                             _SEED, 0, s.wrand(), logit)
    _ = syn^
    _ = out^
    _ = fx^
    return phi^


def _resident(x: List[Float32], bg: List[Float32], wb: List[Float32], fnull: List[Float64], s: _Sched,
              model_link: Int, logit: Bool, first: Int) raises -> List[Float64]:
    """The resident linear route over the _R rows in two calls (rows 0 .. first-1, then the rest; first == _R:
    one call), as `agn_kernel_values_run` chunks them."""
    var m = s.m()
    var phi = List[Float64](length=_R * _D * _K, fill=0.0)
    var so = Int(s.off.unsafe_ptr())
    var sw = Int(s.sw.unsafe_ptr())
    var cd = Int(s.cdf.unsafe_ptr())
    var r0 = 0
    while r0 < _R:  # driver-loop: over the fixture's row chunks
        var rows = first if r0 == 0 else _R - r0
        agn_dev.kshap_solve_linear(Int(x.unsafe_ptr()) + 4 * r0 * _D, Int(bg.unsafe_ptr()), Int(wb.unsafe_ptr()),
                                   Int(fnull.unsafe_ptr()), so, sw, cd, Int(phi.unsafe_ptr()) + 8 * r0 * _D * _K,
                                   rows, _NB, _D, _K, m, s.nfixed(), s.nfull(), s.npaired(), s.L(), _SEED, r0,
                                   s.wrand(), logit, model_link, _K, AGN_HEAD_NONE, 0, 0)
        r0 += rows
    return phi^


def _same(a: List[Float64], b: List[Float64], what: String) raises:
    if len(a) != len(b):
        raise Error("FAIL " + what + ": lengths differ")
    for i in range(len(a)):  # small-loop(fixture words)
        if bitcast[DType.uint64](a[i]) != bitcast[DType.uint64](b[i]):
            raise Error("FAIL " + what + ": phi word " + String(i) + " differs: " + String(a[i]) + " vs "
                        + String(b[i]))


def check_cell(model_link: Int, logit: Bool) raises:
    var x = _fixture(_R * _D, 1)
    var bg = _fixture(_NB * _D, 2)
    var wb = _fixture(_K * (_D + 1), 3)
    if model_link == AGN_LINK_PINNED:
        wb[_K * (_D + 1) - 1] = Float32(0)  # the last output has no intercept: its step is skipped
    var fnull: List[Float64] = [0.125, -0.25]
    var s = _Sched(_D, min(2 * _D + 2048, (1 << _D) - 2))
    var cell = String("link ") + String(model_link)
    if logit:
        cell += " logit"
    var host = _member_route(False, x, bg, wb, fnull, s, model_link, logit)
    var member = _member_route(True, x, bg, wb, fnull, s, model_link, logit)
    var one = _resident(x, bg, wb, fnull, s, model_link, logit, _R)
    var two = _resident(x, bg, wb, fnull, s, model_link, logit, 2)
    _same(member, host, cell + ": device member route vs host column")
    _same(one, host, cell + ": resident linear vs host column")
    _same(two, one, cell + ": resident linear, chunks 2 + 1 vs one chunk")
    print("PASS kshap_solve_linear", cell, ": resident == member route == host column (", len(host), "words )")


comptime _ROWS = 37


def _host_scores(link: Int, x: List[Float32], wb: List[Float32], d: Int, fits: Int) raises -> List[Float32]:
    """The scores (_ROWS x fits) the host column's predict of the models of `link` writes."""
    if link == AGN_LINK_QN:
        # QN's weights: coefficient j of score c at c + fits j, then the intercepts
        var w = List[Float32](length=fits * (d + 1), fill=Float32(0))
        for c in range(fits):  # small-loop(fixture scores)
            for j in range(d + 1):  # small-loop(fixture features)
                w[c + fits * j] = wb[c * (d + 1) + j]
        if fits == 1:
            return host_qn_decision(x, w, _ROWS, d, True)
        return host_qn_decision_multi(x, w, _ROWS, d, fits, True)
    var y = List[Float32](length=_ROWS * fits, fill=Float32(0))
    if link == AGN_LINK_CONTRACT:
        # solver/mojolearn_solver_host_impl.mojo `cd_predict_host_into`: the design by columns, one target
        var by_columns = List[Float32](length=_ROWS * d, fill=Float32(0))
        for i in range(_ROWS):  # small-loop(fixture rows)
            for j in range(d):  # small-loop(fixture features)
                by_columns[j * _ROWS + i] = x[i * d + j]
        for c in range(fits):  # small-loop(fixture scores)
            var coef = List[Float32](capacity=d)
            for j in range(d):  # small-loop(fixture features)
                coef.append(wb[c * (d + 1) + j])
            var pred = gemm_host_rows(by_columns, coef, OP_TN, _ROWS, 1, d)
            var b = wb[c * (d + 1) + d]
            for i in range(_ROWS):  # small-loop(fixture rows)
                y[i * fits + c] = ftz(pred[i] + b) if b != Float32(0.0) else pred[i]
        return y^
    if link == AGN_LINK_PINNED:
        var coef = List[Float32](capacity=fits * d)
        var bias = List[Float64](capacity=fits)
        for c in range(fits):  # small-loop(fixture scores)
            for j in range(d):  # small-loop(fixture features)
                coef.append(wb[c * (d + 1) + j])
            bias.append(Float64(wb[c * (d + 1) + d]))
        host_ols_predict_targets_into(
            HostF32Ptr(unsafe_from_address=Int(x.unsafe_ptr())), HostF32Ptr(unsafe_from_address=Int(coef.unsafe_ptr())),
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bias.unsafe_ptr())),
            HostF32Ptr(unsafe_from_address=Int(y.unsafe_ptr())), _ROWS, d, fits, 1)
        _ = len(coef)  # read through their addresses above
        _ = len(bias)
        return y^
    var xp = FP(unsafe_from_address=Int(x.unsafe_ptr()))
    var wp = FP(unsafe_from_address=Int(wb.unsafe_ptr()))
    for i in range(_ROWS):  # small-loop(fixture rows)
        for c in range(fits):  # small-loop(fixture scores)
            y[i * fits + c] = decision_one(xp, i, d, wp, c, link)
    return y^


def _host_head(head: Int, scores: List[Float32], fits: Int, k: Int, labels: List[Float32]) raises -> List[Float32]:
    """The outputs (_ROWS x k) the host column's predict_proba or predict makes of the scores."""
    if head == AGN_HEAD_NONE:
        return scores.copy()
    var y = List[Float32](length=_ROWS * k, fill=Float32(0))
    var sp = FP(unsafe_from_address=Int(scores.unsafe_ptr()))
    if head == AGN_HEAD_QN_PROBA:
        var p: List[Float64]
        if fits == 1:
            p = host_qn_sigmoid(scores, _ROWS)
        else:
            p = host_qn_softmax(scores, _ROWS, fits)
        for i in range(_ROWS * k):  # small-loop(fixture outputs)
            y[i] = Float32(p[i])
    elif head == AGN_HEAD_CLASS or head == AGN_HEAD_SIDE:
        for i in range(_ROWS):  # small-loop(fixture rows)
            y[i] = labels[Int(decision_code_row(sp, i, fits, 0 if head == AGN_HEAD_SIDE else 1, 0, 1))]
    else:
        var mode = ROWS_SGD_PROBA if head == AGN_HEAD_SGD_PROBA else ROWS_LRCV_PROBA
        var none64 = List[UInt64](length=2, fill=UInt64(0))  # (the two float64 blocks of the other modes)
        var none32 = List[Float32](length=1, fill=Float32(0))
        var none8 = List[UInt8](length=1, fill=UInt8(0))
        var words = none64.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var yp = FP(unsafe_from_address=Int(y.unsafe_ptr()))
        for i in range(_ROWS):  # small-loop(fixture rows)
            rows_one(mode, sp, words, fits, i, yp, words.unsafe_offset(1),
                     none32.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), UInt64(0),
                     none8.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        _ = len(none64)  # named in the calls above
        _ = len(none32)
        _ = len(none8)
    return y^


def check_outputs(link: Int, head: Int, fits: Int, d: Int) raises:
    """`_lin_outputs` on the device against the host column's own predict, every word."""
    var k = fits
    if head == AGN_HEAD_CLASS or head == AGN_HEAD_SIDE:
        k = 1
    elif head != AGN_HEAD_NONE and fits == 1:
        k = 2
    var labels: List[Float32] = [-1.0, 1.0, 7.0]
    var x = _fixture(_ROWS * d, 1)
    var wb = _fixture(fits * (d + 1), 3)
    wb[d] = Float32(0)  # the first score has no intercept
    var want = _host_head(head, _host_scores(link, x, wb, d, fits), fits, k, labels)
    var got = List[Float32](length=_ROWS * k, fill=Float32(0))
    var ctx = agn_dev._ctx()
    var dx = agn_dev._up_f32(ctx, Int(x.unsafe_ptr()), _ROWS * d)
    var dwb = agn_dev._up_f32(ctx, Int(wb.unsafe_ptr()), fits * (d + 1))
    var res = ctx.enqueue_create_buffer[DType.float32](_ROWS * k)
    var held = agn_dev._lin_outputs(ctx, dx, dwb, _ROWS, d, k, link, fits, head, Int(labels.unsafe_ptr()), len(labels),
                                    res)
    ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=res)
    ctx.synchronize()
    _ = held^
    _ = dx^
    _ = dwb^
    _ = res^
    _ = len(x)  # uploaded by address above
    _ = len(wb)
    _ = len(labels)
    var name = String("link ") + String(link) + " head " + String(head) + ", " + String(fits) + " scores, d " + String(d)
    for i in range(_ROWS * k):  # small-loop(fixture outputs)
        if bitcast[DType.uint32](got[i]) != bitcast[DType.uint32](want[i]):
            raise Error("FAIL linear outputs, " + name + ": word " + String(i) + " differs: " + String(got[i]) + " vs "
                        + String(want[i]))
    print("PASS linear outputs", name, ": device == host column's own predict (", len(got), "words )")


def run_checks() raises:
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and agn_dev.PSHAP_IDN_RESIDENT:
        check_cell(0, False)
        check_cell(1, False)
        check_cell(2, True)
        check_cell(AGN_LINK_PINNED, False)
        var sizes: List[Int] = [_D, 300]
        for at in range(len(sizes)):  # small-loop(the two feature counts)
            var d = sizes[at]
            check_outputs(0, AGN_HEAD_NONE, 2, d)
            check_outputs(AGN_LINK_PINNED, AGN_HEAD_NONE, 2, d)
            check_outputs(AGN_LINK_QN, AGN_HEAD_NONE, 1, d)
            check_outputs(AGN_LINK_CONTRACT, AGN_HEAD_NONE, 2, d)
            check_outputs(2, AGN_HEAD_SGD_PROBA, 1, d)
            check_outputs(2, AGN_HEAD_SGD_PROBA, 3, d)
            check_outputs(0, AGN_HEAD_LRCV_PROBA, 1, d)
            check_outputs(0, AGN_HEAD_LRCV_PROBA, 3, d)
            check_outputs(AGN_LINK_QN, AGN_HEAD_QN_PROBA, 1, d)
            check_outputs(AGN_LINK_QN, AGN_HEAD_QN_PROBA, 3, d)
            check_outputs(0, AGN_HEAD_CLASS, 1, d)
            check_outputs(AGN_LINK_QN, AGN_HEAD_CLASS, 3, d)
            check_outputs(0, AGN_HEAD_SIDE, 1, d)
    else:
        print("SKIP kshap_solve_linear: the resident linear route is built in IDENTICAL only")
