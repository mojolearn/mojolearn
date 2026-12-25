# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Session options torch serves that the Session refused before (2026-12-16), through the call the C function
makes (`OpsSession.op(code, handles, ints, floats)` with the admission's words), each against torch's formula
written out here in float64, forward and gradient:

  0 nll_loss, class weights (0.5, 1, 2), the ignored id -100 in row 1, mean: -(w0 p00 + w2 p22) / (w0 + w2);
    dp00 = -w0 / (w0 + w2), dp22 = -w2 / (w0 + w2), every other word 0; then 'none' (3,) = (-w0 p00, 0, -w2 p22)
    and 'sum'; an id outside [0, 3) that is not -100 refused by value and position.
  1 cross_entropy over float codes (0, 2, -100), ignore_index -100, label_smoothing 0.3, class weights (1, 2, 3):
    T = 0.7 W + 0.1 R w, loss_i = -sum_c T[i, c] log_softmax(z)[i, c], mean = sum / (w0 + w2); the gradient of z
    is (sum_c T[i, c]) softmax(z)[i] - T[i] over the denominator.
  2 kl_div(log_target=True), batchmean: sum exp(t) (t - p) / rows; dp = -exp(t) / rows, dt = exp(t) (t - p + 1) / rows.
  3 binary_cross_entropy_with_logits, weight (1, 2) a class, pos_weight (3, 0.5) a class, mean:
    w ((1 - y) x + (1 + (pw - 1) y) softplus(-x)) / elements; dx = w (sigmoid(x) (1 + (pw - 1) y) - pw y) / n.
  4 mse reduction='none': (p - t)^2 in p's (2, 3) shape.
  5 scatter_reduce(include_self=False): x (1, 4) = (10, 20, 30, 40), index (1, 1, 3), src (1, 2, 3): 'sum' ->
    (10, 3, 30, 3), 'amax' -> (10, 2, 30, 3), 'mean' -> (10, 1.5, 30, 3); the gradient of sum(sum-form) w.r.t. x is
    (1, 0, 1, 0) and w.r.t. src (1, 1, 1).
  6 max pool winners (return_indices): x (1, 1, 2, 4) = (1 5 2 0 / 3 4 9 8), 2 x 2 windows: indices (1, 6).
  7 attention with causal=True and a boolean mask together: q (1, 3, 1) = 1, k = (0, 1, 2), v = (1, 2, 3), the
    mask leaving out (2, 1): rows (1, (1 + 2e) / (1 + e), (1 + 3 e^2) / (1 + e^2)).
  8 interpolate antialias, 'bilinear' (1, 1, 1, 4) = (1, 2, 3, 4) to (1, 2): torch's triangle weights
    (3/7, 3/7, 1/7) and (1/7, 3/7, 3/7): (12/7, 23/7).
  9 pad 'circular' of (1, 3) = (1, 2, 3) by one before and two after the last axis: (3, 1, 2, 3, 1, 2).
 10 cross_entropy without ignore_index (code 28) and its weighted form (95): the code -100 refused, named with its
    position; then codes (0, 2, 1) with reduction='none' and the caller's own mean of the three losses:
    loss_i = -log_softmax(z)[i, c_i], dz = (softmax(z) - onehot(c)) / 3.
 11 multihead_attention with a value that is not the key (self-attention, one head, E = 2, no bias):
    Q = q Wq, K = q Wk, V = value Wv (the rows of in_proj_weight, transposed), P = softmax(Q K^T / sqrt(2)), y = P V Wo;
    the gradient of sum(y) with respect to value is P^T (1 Wo^T) Wv^T. Planted fault
    MOJOLEARN_NN_ATTENTION_SABOTAGE_MHA_VALUE[_HOST] (the key projected in place of the value) moves both.

The device column runs every case on DeviceExec and HostExec and requires the same words. A planted fault
(MOJOLEARN_SLO_SABOTAGE_SMOOTH_WEIGHT[_HOST], autograd/ce_classes_body.mojo: the class weight dropped from the
smoothing part) moves case 1's value and gradient, which this check refuses.
Serial by nature: the cases share the process-wide session table and the one device context.
"""
from std.math import exp, log, log1p, sqrt
from std.memory import bitcast
from std.testing import TestSuite
from autograd.ops_api import (
    OpsSession, ops_session, ops_session_open, ops_session_close, OPS_HOST, OPS_DEVICE, OPS_CROSS_ENTROPY, OPS_MEAN_N,
)
from autograd.per_step_ops import OPS_WEIGHTED_LOSS
from autograd.rankn import ShapeN
from autograd.session_ops_rest import SOR_NLL, SOR_CE_CLASSES, SOR_KL_DIV, SOR_BCE_POS_WEIGHT, SOR_MHA
from autograd.session_ops_pool import OPS_POOL_INDICES, OPS_POOL_MAX2D
from autograd.session_ops_resize import OPS_PAD_MODE, RSZ_PAD_CIRCULAR
from autograd.session_resample import OPS_RESAMPLE, RS_LINEAR_AA
from autograd.nn_qkv import OPS_ATTENTION_QKV
from autograd.tensor_ops import tns_scatter, TNS_SCATTER_ADD, TNS_SCATTER_MAX, TNS_SCATTER_MEAN
from core.cast_in import CastIn, CAST_KIND_SIGNED
from sequence.ops import FP
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.ops_higher_common import tensor, total, values, gradient
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, check_cases_serial, require

comptime CASES = 12
comptime _OPS_MSE = 24


def _ids[E: Exec & Movable & Deinitable](mut s: OpsSession[E], v: List[Int], dims: List[Int]) raises -> Int:
    var words = List[Int32](length=len(v), fill=0)
    for i in range(len(v)):  # small-loop(fixture)
        words[i] = Int32(v[i])
    var cols = dims[len(dims) - 1]
    var src = CastIn(Int(words.unsafe_ptr()), CAST_KIND_SIGNED, 4, len(words) // cols, cols, cols * 4, 4)
    var h = s.upload_ids(src, ShapeN.of(dims))
    _ = len(words)  # keep-alive past the upload
    return h


def _close(got: List[Float32], want: List[Float64], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " words, want " + String(len(want)))
    for i in range(len(got)):  # small-loop(compared words)
        var g = Float64(got[i])
        var w = want[i]
        require(abs(g - w) <= 2e-6 * (1.0 + abs(w)), what + ": word " + String(i) + " is " + String(g) + ", want "
                + String(w))


def _scalar[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int) raises -> Float32:
    var d: List[Int] = [1, 1]
    return values(s, h, d)[0]


def _lsm(z: List[Float64], r: Int, c: Int, C: Int) -> Float64:
    var m = z[r * C]
    for k in range(C):  # small-loop(fixture)
        m = max(m, z[r * C + k])
    var t = 0.0
    for k in range(C):  # small-loop(fixture)
        t += exp(z[r * C + k] - m)
    return z[r * C + c] - m - log(t)


def _wide(v: List[Float32]) -> List[Float64]:
    var out = List[Float64](capacity=len(v))
    for x in v:  # small-loop(fixture)
        out.append(Float64(x))
    return out^


def _case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises -> List[Float32]:
    """Case `which` on session s; returns every word it compared (the device column compares them with the host's)."""
    var out = List[Float32]()
    var no_f = List[Float32]()
    if which == 0:
        var p: List[Float32] = [-1.2, -0.5, -2.0, -0.3, -1.7, -0.9, -2.2, -0.4, -1.1]
        var d33: List[Int] = [3, 3]
        var hp = tensor(s, p, d33, True)
        var d3: List[Int] = [3]
        var ht = _ids(s, [0, -100, 2], d3)
        var hw = tensor(s, [Float32(0.5), Float32(1.0), Float32(2.0)], d3)
        var hs: List[Int] = [hp, ht, hw]
        var ints: List[Int] = [0, -100, 1]  # mean, ignore_index, weight given
        var y = s.op(SOR_NLL, hs, ints, no_f)
        s.backward(y, False)
        var w0 = 0.5
        var w2 = 2.0
        var den = w0 + w2
        var want = -(w0 * Float64(p[0]) + w2 * Float64(p[8])) / den
        var got = _scalar(s, y)
        _close([got], [want], "nll_loss weighted mean with an ignored row")
        var g = gradient(s, hp, d33)
        var gw = List[Float64](length=9, fill=0.0)
        gw[0] = -w0 / den
        gw[8] = -w2 / den
        _close(g, gw, "nll_loss weighted gradient")
        out.append(got)
        out.extend(g.copy())
        var nints: List[Int] = [3, -100, 1]  # 'none'
        var yn = s.op(SOR_NLL, hs, nints, no_f)
        var rows = values(s, yn, d3)
        _close(rows, [-w0 * Float64(p[0]), 0.0, -w2 * Float64(p[8])], "nll_loss reduction='none'")
        out.extend(rows.copy())
        var sints: List[Int] = [1, -100, 1]  # 'sum'
        var ys = s.op(SOR_NLL, hs, sints, no_f)
        _close([_scalar(s, ys)], [-(w0 * Float64(p[0]) + w2 * Float64(p[8]))], "nll_loss weighted sum")
        var hb = _ids(s, [0, 7, 2], d3)
        var bh: List[Int] = [hp, hb, hw]
        var refused = False
        # the deferred code check: the call itself launches no search and waits for nothing; the session's next
        # read-back (here the loss value) refuses the id
        var yb = s.op(SOR_NLL, bh, ints, no_f)
        try:
            _ = _scalar(s, yb)
        except e:
            refused = True
            require("7" in String(e) and "position 1" in String(e), "nll_loss: the refusal names the id, got "
                    + String(e))
        require(refused, "nll_loss: an id outside the classes that is not ignore_index must raise")
    elif which == 1:
        var z: List[Float32] = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75, -2.0, 1.0, 0.0]
        var d33: List[Int] = [3, 3]
        var hz = tensor(s, z, d33, True)
        var d31: List[Int] = [3, 1]
        var hc = tensor(s, [Float32(0), Float32(2), Float32(-100)], d31)
        var d3: List[Int] = [3]
        var hw = tensor(s, [Float32(1), Float32(2), Float32(3)], d3)
        var hs: List[Int] = [hz, hc, hw]
        var ints: List[Int] = [0, 1, -100, 1, 0]  # mean, ignore given, -100, class weight given, no position weight
        var fs: List[Float32] = [Float32(0.3)]
        var y = s.op(SOR_CE_CLASSES, hs, ints, fs)
        s.backward(y, False)
        var zw = _wide(z)
        var w: List[Float64] = [1.0, 2.0, 3.0]
        var eps = Float64(Float32(0.3))
        var codes: List[Int] = [0, 2, -1]
        var total_loss = 0.0
        var den = w[0] + w[2]
        var gz = List[Float64](length=9, fill=0.0)
        for r in range(2):  # small-loop(fixture: the two kept rows)
            var T = List[Float64](length=3, fill=0.0)
            var tsum = 0.0
            for c in range(3):  # small-loop(fixture)
                T[c] = (1.0 - eps) * (w[c] if c == codes[r] else 0.0) + eps / 3.0 * w[c]
                tsum += T[c]
                total_loss -= T[c] * _lsm(zw, r, c, 3)
            for c in range(3):  # small-loop(fixture)
                gz[r * 3 + c] = (tsum * exp(_lsm(zw, r, c, 3)) - T[c]) / den
        var got = _scalar(s, y)
        _close([got], [total_loss / den], "cross_entropy with ignore_index, label_smoothing and class weights")
        var g = gradient(s, hz, d33)
        _close(g, gz, "cross_entropy options gradient")
        out.append(got)
        out.extend(g.copy())
    elif which == 2:
        var p: List[Float32] = [-0.4, -1.3, -2.0, -0.2]
        var t: List[Float32] = [-0.9, -0.6, -1.5, -0.3]
        var d22: List[Int] = [2, 2]
        var hp = tensor(s, p, d22, True)
        var ht = tensor(s, t, d22, True)
        var hs: List[Int] = [hp, ht]
        var ints: List[Int] = [2, 1]  # batchmean, log_target
        var y = s.op(SOR_KL_DIV, hs, ints, no_f)
        s.backward(y, False)
        var want = 0.0
        var gp = List[Float64](length=4, fill=0.0)
        var gt = List[Float64](length=4, fill=0.0)
        for i in range(4):  # small-loop(fixture)
            var e = exp(Float64(t[i]))
            want += e * (Float64(t[i]) - Float64(p[i])) / 2.0
            gp[i] = -e / 2.0
            gt[i] = e * (Float64(t[i]) - Float64(p[i]) + 1.0) / 2.0
        var got = _scalar(s, y)
        _close([got], [want], "kl_div log_target batchmean")
        var g1 = gradient(s, hp, d22)
        var g2 = gradient(s, ht, d22)
        _close(g1, gp, "kl_div log_target input gradient")
        _close(g2, gt, "kl_div log_target target gradient")
        out.append(got)
        out.extend(g1.copy())
        out.extend(g2.copy())
    elif which == 3:
        var x: List[Float32] = [0.7, -1.2, 2.0, 0.1]
        var yv: List[Float32] = [1.0, 0.0, 0.25, 1.0]
        var d22: List[Int] = [2, 2]
        var hx = tensor(s, x, d22, True)
        var hy = tensor(s, yv, d22)
        var d2: List[Int] = [2]
        var hw = tensor(s, [Float32(1), Float32(2)], d2)
        var hpw = tensor(s, [Float32(3), Float32(0.5)], d2)
        var hs: List[Int] = [hx, hy, hw, hpw]
        var ints: List[Int] = [0, 1, 1]  # mean, weight given, pos_weight a tensor
        var fs: List[Float32] = [Float32(1)]
        var y = s.op(SOR_BCE_POS_WEIGHT, hs, ints, fs)
        s.backward(y, False)
        var want = 0.0
        var gx = List[Float64](length=4, fill=0.0)
        for i in range(4):  # small-loop(fixture)
            var c = i % 2
            var w = 1.0 if c == 0 else 2.0
            var pw = 3.0 if c == 0 else 0.5
            var xi = Float64(x[i])
            var yi = Float64(yv[i])
            var sp = log1p(exp(-abs(xi))) + max(-xi, 0.0)  # softplus(-x)
            want += w * ((1.0 - yi) * xi + (1.0 + (pw - 1.0) * yi) * sp) / 4.0
            var sig = 1.0 / (1.0 + exp(-xi))
            gx[i] = w * (sig * (1.0 + (pw - 1.0) * yi) - pw * yi) / 4.0
        var got = _scalar(s, y)
        _close([got], [want], "binary_cross_entropy_with_logits weight and pos_weight tensor")
        var g = gradient(s, hx, d22)
        _close(g, gx, "binary_cross_entropy_with_logits options gradient")
        out.append(got)
        out.extend(g.copy())
    elif which == 4:
        var p: List[Float32] = [1.0, 2.0, -1.0, 0.5, 0.0, 3.0]
        var t: List[Float32] = [0.5, 2.5, -1.0, 1.5, -2.0, 1.0]
        var d23: List[Int] = [2, 3]
        var hp = tensor(s, p, d23)
        var ht = tensor(s, t, d23)
        var hs: List[Int] = [hp, ht]
        var ints: List[Int] = [3]  # 'none'
        var y = s.op(_OPS_MSE, hs, ints, no_f)
        var got = values(s, y, d23)
        var want = List[Float64]()
        for i in range(6):  # small-loop(fixture)
            want.append((Float64(p[i]) - Float64(t[i])) ** 2)
        _close(got, want, "mse reduction='none'")
        out.extend(got.copy())
    elif which == 5:
        var d14: List[Int] = [1, 4]
        var d13: List[Int] = [1, 3]
        var hx = tensor(s, [Float32(10), Float32(20), Float32(30), Float32(40)], d14, True)
        var hi = _ids(s, [1, 1, 3], d13)
        var hsrc = tensor(s, [Float32(1), Float32(2), Float32(3)], d13, True)
        var ys = tns_scatter(s, hx, 1, hi, hsrc, TNS_SCATTER_ADD, False)
        var ym = tns_scatter(s, hx, 1, hi, hsrc, TNS_SCATTER_MEAN, False)
        var hx2 = tensor(s, [Float32(10), Float32(20), Float32(30), Float32(40)], d14)
        var hs2 = tensor(s, [Float32(1), Float32(2), Float32(3)], d13)
        var ya = tns_scatter(s, hx2, 1, hi, hs2, TNS_SCATTER_MAX, False)
        var vs = values(s, ys, d14)
        var vm = values(s, ym, d14)
        var va = values(s, ya, d14)
        _close(vs, [10.0, 3.0, 30.0, 3.0], "scatter_reduce sum include_self=False")
        _close(vm, [10.0, 1.5, 30.0, 3.0], "scatter_reduce mean include_self=False")
        _close(va, [10.0, 2.0, 30.0, 3.0], "scatter_reduce amax include_self=False")
        var root = total(s, ys)
        s.backward(root, False)
        _close(gradient(s, hx, d14), [1.0, 0.0, 1.0, 0.0], "scatter_reduce sum: x's gradient")
        _close(gradient(s, hsrc, d13), [1.0, 1.0, 1.0], "scatter_reduce sum: src's gradient")
        out.extend(vs.copy())
        out.extend(vm.copy())
        out.extend(va.copy())
    elif which == 6:
        var d4: List[Int] = [1, 1, 2, 4]
        var hx = tensor(s, [Float32(1), Float32(5), Float32(2), Float32(0), Float32(3), Float32(4), Float32(9),
                            Float32(8)], d4)
        var hs: List[Int] = [hx]
        var ints: List[Int] = [OPS_POOL_MAX2D, 2, 2, 2, 2, 0, 0, 1, 1, 0]
        var idx = s.op(OPS_POOL_INDICES, hs, ints, no_f)
        var od: List[Int] = [1, 1, 1, 2]
        var words = values(s, idx, od)
        var got = List[Float64]()
        for w in words:  # small-loop(two winners)
            got.append(Float64(Int(bitcast[DType.int32](w))))
        _close(_narrow(got), [1.0, 6.0], "max_pool2d return_indices")
        out.extend(words.copy())
    elif which == 7:
        var d3: List[Int] = [1, 3, 1]
        var hq = tensor(s, [Float32(1), Float32(1), Float32(1)], d3)
        var hk = tensor(s, [Float32(0), Float32(1), Float32(2)], d3)
        var hv = tensor(s, [Float32(1), Float32(2), Float32(3)], d3)
        var dm: List[Int] = [3, 3]
        var hm = _ids(s, [1, 1, 1, 1, 1, 1, 1, 0, 1], dm)
        var hs: List[Int] = [hq, hk, hv, hm]
        var ints: List[Int] = [1, 0, 1]  # causal, scale not given, a boolean mask
        var fs: List[Float32] = [Float32(0)]
        var y = s.op(OPS_ATTENTION_QKV, hs, ints, fs)
        var got = values(s, y, d3)
        var e = exp(1.0)
        var e2 = exp(2.0)
        _close(got, [1.0, (1.0 + 2.0 * e) / (1.0 + e), (1.0 + 3.0 * e2) / (1.0 + e2)],
               "attention causal and a boolean mask together")
        out.extend(got.copy())
    elif which == 8:
        var d4: List[Int] = [1, 1, 1, 4]
        var hx = tensor(s, [Float32(1), Float32(2), Float32(3), Float32(4)], d4)
        var hs: List[Int] = [hx]
        var ints: List[Int] = [RS_LINEAR_AA, 0, 0, 2, 1, 2, 0, 0]  # sizes (1, 2)
        var fs: List[Float32] = [Float32(0), Float32(0), Float32(0)]
        var y = s.op(OPS_RESAMPLE, hs, ints, fs)
        var od: List[Int] = [1, 1, 1, 2]
        var got = values(s, y, od)
        _close(got, [12.0 / 7.0, 23.0 / 7.0], "interpolate bilinear antialias")
        out.extend(got.copy())
    elif which == 9:
        var d13: List[Int] = [1, 3]
        var hx = tensor(s, [Float32(1), Float32(2), Float32(3)], d13)
        var hs: List[Int] = [hx]
        var ints: List[Int] = [RSZ_PAD_CIRCULAR, 0, 1, 0, 2]
        var y = s.op(OPS_PAD_MODE, hs, ints, no_f)
        var od: List[Int] = [1, 6]
        var got = values(s, y, od)
        _close(got, [3.0, 1.0, 2.0, 3.0, 1.0, 2.0], "pad circular")
        out.extend(got.copy())
    elif which == 10:
        var z: List[Float32] = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75, -2.0, 1.0, 0.0]
        var d33: List[Int] = [3, 3]
        var d31: List[Int] = [3, 1]
        var d3: List[Int] = [3]
        var hz = tensor(s, z, d33, True)
        var hbad = tensor(s, [Float32(0), Float32(-100), Float32(2)], d31)
        var hw = tensor(s, [Float32(1), Float32(1), Float32(1)], d3)
        var mean: List[Int] = [0]
        var wints: List[Int] = [OPS_CROSS_ENTROPY, 0]
        var wfs: List[Float32] = [Float32(1)]
        for form in range(2):  # small-loop(the plain form and the weighted one)
            var refused = False
            # the deferred code check: the call launches what it did before; the next read-back refuses the code
            var yb: Int
            if form == 0:
                var hb: List[Int] = [hz, hbad]
                yb = s.op(OPS_CROSS_ENTROPY, hb, mean, no_f)
            else:
                var hbw: List[Int] = [hz, hbad, hw]
                yb = s.op(OPS_WEIGHTED_LOSS, hbw, wints, wfs)
            try:
                _ = _scalar(s, yb)
            except e:
                refused = True
                var said = String(e)
                require("-100" in said and "position 1" in said and "ignore_index is None" in said,
                        "cross_entropy: the refusal must name the code, its position and ignore_index, got " + said)
            require(refused, "cross_entropy without ignore_index: the code -100 must be refused (form " + String(form)
                    + ")")
        var hc = tensor(s, [Float32(0), Float32(2), Float32(1)], d31)
        var hs: List[Int] = [hz, hc]
        var none: List[Int] = [3]
        var rows = s.op(OPS_CROSS_ENTROPY, hs, none, no_f)
        var mh: List[Int] = [rows]
        var all_axes: List[Int] = [-1]
        var m = s.op(OPS_MEAN_N, mh, all_axes, no_f)
        s.backward(m, False)
        var zw = _wide(z)
        var codes: List[Int] = [0, 2, 1]
        var want_rows = List[Float64]()
        var gz = List[Float64](length=9, fill=0.0)
        for r in range(3):  # small-loop(fixture)
            want_rows.append(-_lsm(zw, r, codes[r], 3))
            for c in range(3):  # small-loop(fixture)
                gz[r * 3 + c] = (exp(_lsm(zw, r, c, 3)) - (1.0 if c == codes[r] else 0.0)) / 3.0
        var rv = values(s, rows, d3)
        _close(rv, want_rows, "cross_entropy reduction='none'")
        var g = gradient(s, hz, d33)
        _close(g, gz, "cross_entropy 'none' then the caller's own mean: the gradient of z")
        out.extend(rv.copy())
        out.extend(g.copy())
    else:
        var d122: List[Int] = [1, 2, 2]
        var qv: List[Float32] = [1.0, 0.5, -0.5, 1.0]
        var vv: List[Float32] = [2.0, 1.0, -1.0, 3.0]
        var Wq: List[Float64] = [1.0, 0.5, 0.0, 1.0]
        var Wk: List[Float64] = [0.25, -0.25, 0.75, 1.0]
        var Wv: List[Float64] = [1.0, 2.0, -0.5, 0.25]
        var Wo: List[Float64] = [1.0, 0.0, 0.5, 1.0]
        # in_proj_weight (3E, E) and out_proj_weight (E, E) in PyTorch's (out, in) layout: the rows [query; key;
        # value], each the transpose of the (in, out) matrices above
        var win = List[Float32](length=12, fill=Float32(0))
        var wo32 = List[Float32](length=4, fill=Float32(0))
        for i in range(2):  # small-loop(fixture)
            for j in range(2):  # small-loop(fixture)
                win[j * 2 + i] = Float32(Wq[i * 2 + j])
                win[(2 + j) * 2 + i] = Float32(Wk[i * 2 + j])
                win[(4 + j) * 2 + i] = Float32(Wv[i * 2 + j])
                wo32[j * 2 + i] = Float32(Wo[i * 2 + j])
        var d62: List[Int] = [6, 2]
        var d22: List[Int] = [2, 2]
        var hq = tensor(s, qv, d122)
        var hv = tensor(s, vv, d122, True)
        var hw = tensor(s, win, d62)
        var hwo = tensor(s, wo32, d22)
        var hs: List[Int] = [hq, hq, hw, hwo, hv]
        # heads 1, self-attention, no bias, not causal, no key lengths, not training, seed (0, 0), counter 0, no
        # mask, a separate value (the last operand)
        var ints: List[Int] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        var fs: List[Float32] = [Float32(0)]
        var y = s.op(SOR_MHA, hs, ints, fs)
        var root = total(s, y)
        s.backward(root, False)
        var Q = List[Float64](length=4, fill=0.0)
        var K = List[Float64](length=4, fill=0.0)
        var V = List[Float64](length=4, fill=0.0)
        for t in range(2):  # small-loop(fixture)
            for j in range(2):  # small-loop(fixture)
                for i in range(2):  # small-loop(fixture)
                    Q[t * 2 + j] += Float64(qv[t * 2 + i]) * Wq[i * 2 + j]
                    K[t * 2 + j] += Float64(qv[t * 2 + i]) * Wk[i * 2 + j]
                    V[t * 2 + j] += Float64(vv[t * 2 + i]) * Wv[i * 2 + j]
        var P = List[Float64](length=4, fill=0.0)
        var inv = 1.0 / sqrt(2.0)
        for t in range(2):  # small-loop(fixture)
            var s0 = (Q[t * 2] * K[0] + Q[t * 2 + 1] * K[1]) * inv
            var s1 = (Q[t * 2] * K[2] + Q[t * 2 + 1] * K[3]) * inv
            var mx = max(s0, s1)
            var e0 = exp(s0 - mx)
            var e1 = exp(s1 - mx)
            P[t * 2] = e0 / (e0 + e1)
            P[t * 2 + 1] = e1 / (e0 + e1)
        var want = List[Float64](length=4, fill=0.0)
        var dvalue = List[Float64](length=4, fill=0.0)
        for t in range(2):  # small-loop(fixture)
            for k in range(2):  # small-loop(fixture)
                for j in range(2):  # small-loop(fixture)
                    var ctx = P[t * 2] * V[j] + P[t * 2 + 1] * V[2 + j]
                    want[t * 2 + k] += ctx * Wo[j * 2 + k]
        # sum(y)'s gradient: d ctx[t, j] = sum_k Wo[j, k]; dV[u, j] = sum_t P[t, u] d ctx[t, j];
        # d value[u, i] = sum_j dV[u, j] Wv[i, j]
        for u in range(2):  # small-loop(fixture)
            for i in range(2):  # small-loop(fixture)
                for j in range(2):  # small-loop(fixture)
                    var dctx = Wo[j * 2] + Wo[j * 2 + 1]
                    var dv = (P[u] + P[2 + u]) * dctx
                    dvalue[u * 2 + i] += dv * Wv[i * 2 + j]
        var got = values(s, y, d122)
        _close(got, want, "multihead_attention with a separate value")
        var gv = gradient(s, hv, d122)
        _close(gv, dvalue, "multihead_attention: the gradient of the value")
        out.extend(got.copy())
        out.extend(gv.copy())
    return out^


def _narrow(v: List[Float64]) -> List[Float32]:
    var out = List[Float32](capacity=len(v))
    for x in v:  # small-loop(fixture)
        out.append(Float32(x))
    return out^


def _run[E: Exec & Movable & Deinitable, KIND: Int](var ex: E, which: Int) raises -> List[Float32]:
    var rid = ops_session_open[E, KIND](ex^, True)
    var got = List[Float32]()
    try:
        var s = ops_session[E, KIND](rid)
        got = _case(s[], which)
    except error:
        ops_session_close[E, KIND](rid)
        raise error
    ops_session_close[E, KIND](rid)
    return got^


def test_session_nn_options() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            _ = _run[HostExec, OPS_HOST](HostExec(), which)
        check_cases_serial("session_nn_options", CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var dev = _run[DeviceExec, OPS_DEVICE](DeviceExec(), which)
            var host = _run[HostExec, OPS_HOST](HostExec(), which)
            require(len(dev) == len(host), "session_nn_options case " + String(which) + ": word counts differ")
            for i in range(len(dev)):  # small-loop(compared words)
                require(bitcast[DType.uint32](dev[i]) == bitcast[DType.uint32](host[i]),
                        "session_nn_options case " + String(which) + ": word " + String(i)
                        + " differs between the device and the host")
        check_cases_serial("session_nn_options", CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
