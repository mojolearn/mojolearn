# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The 3-D decoder ops of Sequential (lane nn-layers-3d, 2026-11-29).

Ops on the tape (autograd/nn_conv.mojo nn_conv_transpose3d, nn_upsample3d), each case:
  - the forward against a float64 oracle written here elementwise from PyTorch's definitions (the transposed
    convolution as the scatter of every input voxel through the kernel; nearest and trilinear upsampling by
    PyTorch's source-index rules with the kernels' float32 scales);
  - every gradient (x, and weight and bias for the transposed convolution) against central finite differences of
    the op's own forward loss sum(seed * y), every element probed. The transposed convolution's fixtures are
    dyadic (multiples of 1/16 and 1/8, h = 1/64), so it is exact in binary32 (tolerance 1e-9); the upsampling
    multiplies by its weights (1e-5 forward, 1e-4 gradients);
  - one `NN_LAYERS3D <case> digest` line over every compared word.
Columns: the CPU column runs every case on HostExec, the independent cases across host cores. The device column
runs every case on DeviceExec AND HostExec and requires the same words.
Sabotage arms (autograd/nn_conv_ops.mojo): MOJOLEARN_NN_LAYERS3D_SABOTAGE_CT3 (a biased case fails) and
MOJOLEARN_NN_LAYERS3D_SABOTAGE_UP3 (a trilinear case with unequal depth weights fails).
"""
# Oracle row (lane oracle-G6): ConvTranspose3d by the float64 scatter oracle and central differences.
# oracle-invariant: mojolearn.ConvTranspose3d

from std.memory import bitcast
from std.testing import TestSuite
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN, RN_MAX_RANK
from autograd.model_blocks import ModelRules
from autograd.nn_conv import nn_conv_transpose3d, nn_upsample3d, up_scale
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from core.host_parallel import host_parallelize

comptime _H = Float64(1.0) / Float64(64)
comptime OP_CT3 = 0
comptime OP_UP3 = 1


def _fail(message: String) raises:
    print("FAIL NN_LAYERS3D", message)
    raise Error(message)


def _sh(dims: List[Int]) -> ShapeN:
    var d = Array[Int, RN_MAX_RANK](fill=1)
    for k in range(len(dims)):  # small-loop(len(dims): a tensor rank)
        d[k] = dims[k]
    return ShapeN(len(dims), d)


def _dyadic(n: Int, step: Int, modulus: Int, denom: Int) -> List[Float32]:
    var v = List[Float32](length=n, fill=0)
    for i in range(n):  # small-loop(n: check data)
        v[i] = Float32((i * step) % modulus - modulus // 2) / Float32(denom)
    return v^


def _mix(mut digest: UInt64, values: List[Float32]):
    for i in range(len(values)):  # small-loop(len(values): check digest)
        digest = (digest ^ UInt64(bitcast[DType.uint32](values[i]))) * UInt64(1099511628211)


def _close(name: String, got: List[Float32], want: List[Float64], tol: Float64) raises:
    if len(got) != len(want):
        _fail(name + ": " + String(len(got)) + " values, " + String(len(want)) + " expected")
    for i in range(len(got)):  # small-loop(len(got): check comparison)
        var d = abs(Float64(got[i]) - want[i])
        if d > tol * (1.0 + abs(want[i])):
            _fail(name + ": index " + String(i) + " got " + String(got[i]) + " want " + String(want[i]))


def _same_words(name: String, a: List[Float32], b: List[Float32]) raises:
    if len(a) != len(b):
        _fail(name + ": host and device lengths differ")
    for i in range(len(a)):  # small-loop(len(a): check comparison)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            _fail(name + ": host and device words differ at " + String(i))


# x (N, C, D, H, W). g by op:
#   ct3  [OC, kd, kh, kw, sd, sh, sw, pd, ph, pw, opd, oph, opw, dd, dh, dw, groups, bias]
#   up3  [od, oh, ow (0: from the scale), trilinear, align, scale numerator, scale denominator]
struct _Case(Copyable, Movable):
    var name: String
    var op: Int
    var x: List[Int]
    var g: List[Int]

    def __init__(out self, name: String, op: Int, x: List[Int], g: List[Int]):
        self.name = name
        self.op = op
        self.x = x.copy()
        self.g = g.copy()


def _cases() -> List[_Case]:
    var out = List[_Case]()
    out.append(_Case("ct3 k2 s2 bias", OP_CT3, [2, 2, 2, 2, 2], [3, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]))
    out.append(_Case("ct3 k(1,3,2) s(1,2,2) p(0,1,0) op(0,1,1) d(1,1,2)", OP_CT3, [1, 2, 2, 3, 2],
                     [2, 1, 3, 2, 1, 2, 2, 0, 1, 0, 0, 1, 1, 1, 1, 2, 1, 0]))
    out.append(_Case("ct3 groups2 k3 p1 bias", OP_CT3, [1, 4, 2, 2, 3], [4, 3, 3, 3, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 2, 1]))
    out.append(_Case("up3 nearest x2", OP_UP3, [1, 2, 2, 3, 2], [0, 0, 0, 0, 0, 2, 1]))
    out.append(_Case("up3 nearest to (3,5,4)", OP_UP3, [2, 1, 2, 3, 2], [3, 5, 4, 0, 0, 0, 1]))
    out.append(_Case("up3 trilinear to (3,4,5) align", OP_UP3, [1, 2, 2, 3, 3], [3, 4, 5, 1, 1, 0, 1]))
    out.append(_Case("up3 trilinear x1.5", OP_UP3, [1, 1, 2, 2, 4], [0, 0, 0, 1, 0, 3, 2]))
    return out^


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(rank)
        n *= dims[k]
    return n


def _in_counts(c: _Case) -> List[Int]:
    var out = List[Int]()
    out.append(_count(c.x))
    if c.op == OP_CT3:
        out.append(c.x[1] * (c.g[0] // c.g[16]) * c.g[1] * c.g[2] * c.g[3])
        if c.g[17] == 1:
            out.append(c.g[0])
    return out^


def _inputs(c: _Case) -> List[List[Float32]]:
    var counts = _in_counts(c)
    var out = List[List[Float32]]()
    out.append(_dyadic(counts[0], 5, 17, 16))
    for k in range(1, len(counts)):  # small-loop(at most 3 inputs)
        out.append(_dyadic(counts[k], 7 + 2 * k, 13, 8))
    return out^


def _ct_out(i: Int, k: Int, s: Int, p: Int, op: Int, d: Int) -> Int:
    return (i - 1) * s - 2 * p + d * (k - 1) + op + 1


def _up_size(c: _Case, axis: Int) -> Int:
    if c.g[axis] > 0:
        return c.g[axis]
    return (c.x[2 + axis] * c.g[5]) // c.g[6]


def _up_factor(c: _Case) -> Float64:
    if c.g[0] > 0:
        return Float64(0)
    return Float64(c.g[5]) / Float64(c.g[6])


def _forward[E: Exec](mut ex: E, mut tape: Tape, c: _Case, vals: List[List[Float32]], grad: Bool,
                      mut ins: List[Tensor]) raises -> Tensor:
    ins = List[Tensor]()
    var x = tape.tensor_nd(ex, vals[0], _sh(c.x), grad)
    ins.append(x)
    var g = c.g.copy()
    if c.op == OP_CT3:
        var w = tape.tensor_nd(ex, vals[1], _sh([c.x[1], g[0] // g[16], g[1], g[2], g[3]]), grad)
        ins.append(w)
        var bias = Optional[Tensor]()
        if g[17] == 1:
            var b = tape.tensor_nd(ex, vals[2], _sh([g[0]]), grad)
            ins.append(b)
            bias = Optional[Tensor](b)
        return nn_conv_transpose3d(tape, ex, x, w, bias, g[4], g[5], g[6], g[7], g[8], g[9], g[10], g[11], g[12],
                                   g[13], g[14], g[15], g[16])
    var OD = _up_size(c, 0)
    var OH = _up_size(c, 1)
    var OW = _up_size(c, 2)
    var tri = g[3] == 1
    var align = g[4] == 1
    var sf = _up_factor(c)
    return nn_upsample3d(tape, ex, x, OD, OH, OW, up_scale(c.x[2], OD, sf, align, not tri),
                         up_scale(c.x[3], OH, sf, align, not tri), up_scale(c.x[4], OW, sf, align, not tri), tri, align)


def _src_nearest(o: Int, isize: Int, scale: Float32) -> Int:
    var s = Int(Float32(o) * scale)  # the kernel's one float32 product (up_nearest_index)
    return s if s < isize - 1 else isize - 1


def _src_linear(o: Int, isize: Int, scale: Float32, align: Bool, mut i0: Int, mut i1: Int) -> Float64:
    """PyTorch's area_pixel_compute_source_index (linear) in float64: lambda1, with i0 and i1."""
    var src: Float64
    if align:
        src = Float64(scale) * Float64(o)
    else:
        src = Float64(scale) * (Float64(o) + 0.5) - 0.5
        if src < 0:
            src = 0
    i0 = Int(src)
    i1 = i0 + 1 if i0 < isize - 1 else i0
    return src - Float64(i0)


def _oracle(c: _Case, vals: List[List[Float32]]) -> List[Float64]:
    var N = c.x[0]
    var C = c.x[1]
    var D = c.x[2]
    var H = c.x[3]
    var W = c.x[4]
    var g = c.g.copy()
    var out = List[Float64]()
    if c.op == OP_CT3:
        var OC = g[0]
        var G = g[16]
        var Cg = C // G
        var OCg = OC // G
        var OD = _ct_out(D, g[1], g[4], g[7], g[10], g[13])
        var OH = _ct_out(H, g[2], g[5], g[8], g[11], g[14])
        var OW = _ct_out(W, g[3], g[6], g[9], g[12], g[15])
        out = List[Float64](length=N * OC * OD * OH * OW, fill=0)
        for n in range(N):  # small-loop(check oracle: the scatter)
            for ci in range(C):
                var grp = ci // Cg
                for z in range(D):
                    for h in range(H):
                        for w in range(W):
                            var xv = Float64(vals[0][(((n * C + ci) * D + z) * H + h) * W + w])
                            for col in range(OCg):
                                var oc = grp * OCg + col
                                for kd in range(g[1]):
                                    var od = z * g[4] - g[7] + kd * g[13]
                                    for kh in range(g[2]):
                                        var oh = h * g[5] - g[8] + kh * g[14]
                                        for kw in range(g[3]):
                                            var ow = w * g[6] - g[9] + kw * g[15]
                                            if od < 0 or od >= OD or oh < 0 or oh >= OH or ow < 0 or ow >= OW:
                                                continue
                                            var wi = (((ci * OCg + col) * g[1] + kd) * g[2] + kh) * g[3] + kw
                                            out[(((n * OC + oc) * OD + od) * OH + oh) * OW + ow] += xv * Float64(vals[1][wi])
        if g[17] == 1:
            for i in range(len(out)):  # small-loop(check oracle: the bias)
                var oc = (i // (OD * OH * OW)) % OC
                out[i] += Float64(vals[2][oc])
        return out^
    var OD = _up_size(c, 0)
    var OH = _up_size(c, 1)
    var OW = _up_size(c, 2)
    var tri = g[3] == 1
    var align = g[4] == 1
    var sf = _up_factor(c)
    var sd = up_scale(D, OD, sf, align, not tri)
    var sh = up_scale(H, OH, sf, align, not tri)
    var sw = up_scale(W, OW, sf, align, not tri)
    for r in range(N * C):  # small-loop(check oracle)
        for od in range(OD):
            for oh in range(OH):
                for ow in range(OW):
                    if not tri:
                        var z = _src_nearest(od, D, sd)
                        var h = _src_nearest(oh, H, sh)
                        var w = _src_nearest(ow, W, sw)
                        out.append(Float64(vals[0][((r * D + z) * H + h) * W + w]))
                        continue
                    var z0 = 0; var z1 = 0; var h0 = 0; var h1 = 0; var w0 = 0; var w1 = 0
                    var ld = _src_linear(od, D, sd, align, z0, z1)
                    var lh = _src_linear(oh, H, sh, align, h0, h1)
                    var lw = _src_linear(ow, W, sw, align, w0, w1)
                    var acc = Float64(0)
                    for a in range(2):
                        var zz = z1 if a == 1 else z0
                        var wa = ld if a == 1 else 1.0 - ld
                        for b in range(2):
                            var hh = h1 if b == 1 else h0
                            var wb = lh if b == 1 else 1.0 - lh
                            for e in range(2):
                                var ww = w1 if e == 1 else w0
                                var we = lw if e == 1 else 1.0 - lw
                                acc += wa * wb * we * Float64(vals[0][((r * D + zz) * H + hh) * W + ww])
                    out.append(acc)
    return out^


def _seed(count: Int) -> List[Float32]:
    return _dyadic(count, 3, 11, 16)


def _loss[E: Exec](mut ex: E, c: _Case, vals: List[List[Float32]], seed: List[Float32]) raises -> Float64:
    var tape = Tape()
    var ins = List[Tensor]()
    var y = _forward(ex, tape, c, vals, False, ins)
    var yv = tape.values(ex, y)
    var s = Float64(0)
    for i in range(len(yv)):  # small-loop(check loss)
        s += Float64(seed[i]) * Float64(yv[i])
    return s


def run_op_case[E: Exec](mut ex: E, c: _Case) raises -> List[Float32]:
    """Forward and every gradient checked; returns the words compared (values, then gradients)."""
    var vals = _inputs(c)
    var tape = Tape()
    var ins = List[Tensor]()
    var y = _forward(ex, tape, c, vals, True, ins)
    var yv = tape.values(ex, y)
    var weighs = c.op == OP_UP3
    _close(c.name + " forward", yv, _oracle(c, vals), Float64(1e-5) if weighs else Float64(1e-9))
    var seed = _seed(len(yv))
    var st = tape.tensor(ex, seed, tape.rows(y), tape.cols(y))
    tape.backward_with_rules(ex, y, st, ModelRules())
    var words = yv.copy()
    for a in range(len(ins)):  # small-loop(at most 3 inputs)
        var gr = tape.gradients(ex, ins[a])
        var fd = List[Float64](length=len(gr), fill=0)
        for i in range(len(gr)):  # small-loop(len(gr): every element probed)
            var up = vals.copy()
            up[a][i] = Float32(Float64(vals[a][i]) + _H)
            var down = vals.copy()
            down[a][i] = Float32(Float64(vals[a][i]) - _H)
            fd[i] = (_loss(ex, c, up, seed) - _loss(ex, c, down, seed)) / (2.0 * _H)
        _close(c.name + " gradient " + String(a), gr, fd, Float64(1e-4) if weighs else Float64(1e-9))
        for i in range(len(gr)):  # small-loop(len(gr))
            words.append(gr[i])
    var digest = UInt64(1469598103934665603)
    _mix(digest, words)
    print("NN_LAYERS3D", c.name, "digest", digest)
    return words^


def test_nn_layers3d_ops() raises:
    # Independent cases: the host column spreads them across host cores (one HostExec each).
    var cases = _cases()
    var n = len(cases)
    var failed = List[Int](length=n, fill=0)
    var host_words = List[List[Float32]](length=n, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    var cp = cases.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp, imm cp}:
        try:
            var host = HostExec()
            wp[unit] = run_op_case(host, cp[unit])
        except error:
            print("FAIL NN_LAYERS3D op", unit, error)
            fp[unit] = 1
    host_parallelize(task, n)
    for u in range(n):  # small-loop(n: failure flags)
        if failed[u] != 0:
            _fail("op case " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for k in range(n):  # driver-loop: over the op cases on the one device
            var dev = DeviceExec()
            var dw = run_op_case(dev, cases[k])
            _same_words(cases[k].name, host_words[k], dw)
    _ = failed^
    _ = host_words^
    _ = cases^
    print("PASS NN_LAYERS3D ops", n)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
