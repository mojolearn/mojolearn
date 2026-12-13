# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The direct (column-free) 3-D convolution and transposed convolution (lane conv3d-direct-1, 2026-11-29).

autograd/rankn_conv_direct.mojo records the column-free nodes; autograd/rankn_conv_ops.mojo's header states that
they give the column path's words. Each case runs one op twice on one executor, the route forced to the column
path (CONV_ROUTE_IM2COL) and to the direct path (CONV_ROUTE_DIRECT), forward and backward (seed dyadic, every
input requiring a gradient), and requires the SAME WORDS: the output, then the gradients of x, weight and bias.
The cases cover anisotropic kernels ((1, 3, 3), (3, 5, 5)), stride (1, 2, 2), dilation, padding, groups and
depthwise, bias on and off, and the three shapes where the tape GEMM's split order applies to the column path's
product (forward: OC < 8 with C KK > 64; dW: OC < 8 over more than 64 rows; dcols: OC > 64 with C KK < 8), so the
direct bodies are shown to follow the split order where the GEMM takes it and the one chain elsewhere.
One `CONV3D_DIRECT <case> digest` line a case. The rule's bound is checked at its edge (2^26 columns: column
path; one more: direct).
Columns: the CPU column runs every case on HostExec (the cases across host cores); the device column runs every
case on DeviceExec AND requires the host's words.
Sabotage arm: MOJOLEARN_CONV3D_DIRECT_SABOTAGE (autograd/rankn_conv_ops.mojo) fails every case here.
"""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN, RN_MAX_RANK
from autograd.model_blocks import ModelRules  # RankNRules plus the transposed convolutions' rules (the cases 7 to 11)
from autograd.nn_conv3d import Dhw, rankn_conv3d
from autograd.nn_conv import nn_conv_transpose3d
from autograd.rankn_conv_direct import (
    CONV_ROUTE_AUTO, CONV_ROUTE_IM2COL, CONV_ROUTE_DIRECT, CONV_DIRECT_COLUMN_WORDS, conv_direct_chosen,
)
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from core.host_parallel import host_parallelize


def _fail(message: String) raises:
    print("FAIL CONV3D_DIRECT", message)
    raise Error(message)


def _sh(dims: List[Int]) -> ShapeN:
    var d = Array[Int, RN_MAX_RANK](fill=1)
    for k in range(len(dims)):  # small-loop(len(dims): a tensor rank)
        d[k] = dims[k]
    return ShapeN(len(dims), d)


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(len(dims): a tensor rank)
        n *= dims[k]
    return n


def _data(n: Int, step: Int, modulus: Int, denom: Int) -> List[Float32]:
    """Dyadic values (multiples of 1 / denom), so neither path rounds differently by accident of the data."""
    var v = List[Float32](length=n, fill=0)
    for i in range(n):  # small-loop(n: check data)
        v[i] = Float32((i * step) % modulus - modulus // 2) / Float32(denom)
    return v^


def _mix(mut digest: UInt64, values: List[Float32]):
    for i in range(len(values)):  # small-loop(len(values): check digest)
        digest = (digest ^ UInt64(bitcast[DType.uint32](values[i]))) * UInt64(1099511628211)


def _same_words(name: String, a: List[Float32], b: List[Float32]) raises:
    if len(a) != len(b):
        _fail(name + ": lengths differ (" + String(len(a)) + " vs " + String(len(b)) + ")")
    for i in range(len(a)):  # small-loop(len(a): check comparison)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            _fail(name + ": words differ at " + String(i) + " (" + String(a[i]) + " vs " + String(b[i]) + ")")


# ---------------------------------------------------------------- cases
# x (N, C, D, H, W); g = [OC, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw, groups, bias, out_pad d h w].
# transposed: x (N, C_in, D, H, W), weight (C_in, OC // groups, kd, kh, kw), OC the output channels.
struct _Case(Copyable, Movable):
    var name: String
    var transposed: Bool
    var x: List[Int]
    var g: List[Int]

    def __init__(out self, name: String, transposed: Bool, x: List[Int], g: List[Int]):
        self.name = name
        self.transposed = transposed
        self.x = x.copy()
        self.g = g.copy()


def _cases() -> List[_Case]:
    var c = List[_Case]()
    c.append(_Case("conv_k333_pad", False, [2, 3, 5, 6, 5], [4, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]))
    c.append(_Case("conv_k133_s122", False, [1, 2, 3, 8, 7], [5, 1, 3, 3, 1, 2, 2, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]))
    c.append(_Case("conv_k355_dil", False, [1, 2, 7, 9, 9], [3, 3, 5, 5, 1, 1, 2, 1, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0]))
    c.append(_Case("conv_groups2", False, [2, 4, 4, 5, 5], [6, 2, 3, 3, 2, 1, 1, 1, 1, 0, 1, 1, 1, 2, 1, 0, 0, 0]))
    c.append(_Case("conv_depthwise", False, [1, 3, 4, 4, 6], [3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 0, 0, 0]))
    # forward split (OC 2 < 8, C KK = 8 x 27 = 216 > 64, few cells) and dW split (OC 2, rows 2 x 4 x 4 x 4 > 64)
    c.append(_Case("conv_split_fwd_dw", False, [2, 8, 4, 4, 4], [2, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]))
    # dcols split (OC 72 > 64, C KK = 1 x 3 < 8, rows x 3 under 2^15)
    c.append(_Case("conv_split_dcols", False, [1, 1, 2, 3, 8], [72, 1, 1, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0]))
    c.append(_Case("ct_k222_s222", True, [2, 3, 3, 3, 4], [4, 2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]))
    c.append(_Case("ct_k333_pad_outpad", True, [1, 2, 3, 4, 3], [3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1]))
    c.append(_Case("ct_k133_s122_groups", True, [1, 4, 2, 3, 3], [6, 1, 3, 3, 1, 2, 2, 0, 1, 1, 1, 1, 1, 2, 0, 0, 1, 1]))
    # transposed dW split (C_in 2 < 8 over 2 x 4 x 4 x 4 rows) and forward dcols split (C_in 72, C_out KK = 2)
    c.append(_Case("ct_split_dw", True, [2, 2, 4, 4, 4], [3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]))
    c.append(_Case("ct_split_dcols", True, [1, 72, 2, 2, 3], [2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]))
    return c^


def _w_dims(c: _Case) -> List[Int]:
    var groups = c.g[13]
    if c.transposed:
        return [c.x[1], c.g[0] // groups, c.g[1], c.g[2], c.g[3]]
    return [c.g[0], c.x[1] // groups, c.g[1], c.g[2], c.g[3]]


def run_case[E: Exec](mut ex: E, c: _Case, route: Int) raises -> List[Float32]:
    """The op of case c on the forced route: its output, then the gradients of x, weight and bias."""
    var tape = Tape()
    var wd = _w_dims(c)
    var x = tape.tensor_nd(ex, _data(_count(c.x), 5, 17, 16), _sh(c.x), True)
    var w = tape.tensor_nd(ex, _data(_count(wd), 3, 13, 8), _sh(wd), True)
    var ins: List[Tensor] = [x, w]
    var bias = Optional[Tensor]()
    if c.g[14] != 0:
        var b = tape.tensor_nd(ex, _data(c.g[0], 7, 9, 4), _sh([c.g[0]]), True)
        bias = Optional[Tensor](b)
        ins.append(b)
    var y: Tensor
    if c.transposed:
        y = nn_conv_transpose3d(tape, ex, x, w, bias, c.g[4], c.g[5], c.g[6], c.g[7], c.g[8], c.g[9], c.g[15],
                                c.g[16], c.g[17], c.g[10], c.g[11], c.g[12], c.g[13], route)
    else:
        y = rankn_conv3d(tape, ex, x, w, bias, Dhw(c.g[4], c.g[5], c.g[6]), Dhw(c.g[7], c.g[8], c.g[9]),
                         Dhw(c.g[10], c.g[11], c.g[12]), c.g[13], route)
    var words = tape.values(ex, y)
    var seed = _data(len(words), 3, 11, 16)
    var st = tape.tensor(ex, seed, tape.rows(y), tape.cols(y))
    tape.backward_with_rules(ex, y, st, ModelRules())
    for a in range(len(ins)):  # small-loop(at most 3 inputs)
        var gr = tape.gradients(ex, ins[a])
        for i in range(len(gr)):  # small-loop(len(gr): check words)
            words.append(gr[i])
    return words^


def check_case[E: Exec](mut ex: E, c: _Case) raises -> List[Float32]:
    """Both routes on one executor; the words must be the same. Returns them."""
    var cols = run_case(ex, c, CONV_ROUTE_IM2COL)
    var direct = run_case(ex, c, CONV_ROUTE_DIRECT)
    _same_words(c.name + " direct against the column path", cols, direct)
    var digest = UInt64(1469598103934665603)
    _mix(digest, direct)
    print("CONV3D_DIRECT", c.name, "digest", digest)
    return direct^


# ---------------------------------------------------------------- tests
def test_conv3d_direct_rule() raises:
    if conv_direct_chosen(CONV_ROUTE_AUTO, CONV_DIRECT_COLUMN_WORDS):
        _fail("rule: a sample of exactly the bound takes the column path")
    if not conv_direct_chosen(CONV_ROUTE_AUTO, CONV_DIRECT_COLUMN_WORDS + 1):
        _fail("rule: a sample above the bound takes the direct path")
    if not conv_direct_chosen(CONV_ROUTE_DIRECT, 1) or conv_direct_chosen(CONV_ROUTE_IM2COL, 1 << 40):
        _fail("rule: a forced route wins")
    print("PASS CONV3D_DIRECT rule")


def test_conv3d_direct_cases() raises:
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
            wp[unit] = check_case(host, cp[unit])
        except error:
            print("FAIL CONV3D_DIRECT case", unit, error)
            fp[unit] = 1
    host_parallelize(task, n)
    for u in range(n):  # small-loop(n: failure flags)
        if failed[u] != 0:
            _fail("case " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for k in range(n):  # driver-loop: over the cases on the one device
            var dev = DeviceExec()
            var dw = check_case(dev, cases[k])
            _same_words(cases[k].name + " host against device", host_words[k], dw)
    _ = failed^
    _ = host_words^
    _ = cases^
    print("PASS CONV3D_DIRECT cases", n)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
