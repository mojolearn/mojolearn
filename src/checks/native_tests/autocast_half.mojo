# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""fp16 autocast inference (lane fp16-infer-1, 2026-11-29): the rounding point and the half instantiation of
model_predict, against exact binary16 results worked by hand.

  - half_round_bits (core/half_round.mojo) on a table of float32 bit patterns whose nearest binary16 values are
    worked out by hand (ties to even at 1 + 2^-11 and at the subnormal halves 1.5 and 2.5 x 2^-24, the overflow
    edge 65520, the underflow edge 2^-25, NaN, signed zeros, float32 subnormals);
  - OP_AGM_ROUND_HALF over the same table on the executor (in place), every word as the table says;
  - model_predict(OUT_RAW + OUT_AUTOCAST_F16) of one-layer Linear models with hand-chosen weights: the input cast
    (0.0004 and 0.0006 become their nearest halves, so 1 + x rounds down to 1 and up to 1 + 2^-10), the weight
    rounding (0.1 becomes 0.0999755859375), the output overflow (300 x 300 = 90000 becomes +inf) and a sigmoid on
    a half input (sigmoid(half(0.3)) = 0.574454... becomes 0.57421875); the float32 predict of the same models
    gives the unrounded values, so the half instantiation is the one that ran.
Columns: the CPU column runs every case on HostExec. The device column runs them on DeviceExec AND HostExec and
requires the same words. One `AUTOCAST_HALF digest` line over every compared word.
  - (lane fp16-infer-2) the kept float16 weight block: model_half_params_build on an executor copy, then
    model_predict(resident=True) reading it in place, gives the per-call words; the bce probabilities of a half p
    are both rounded: p = sigmoid(half(-0.3)) = 1743 x 2^-12, 1 - p = 2353 x 2^-12 is a tie between halves and
    becomes 1176 x 2^-11 (ties to even), where the float32 difference would keep 2353 x 2^-12.
Fault arms: coverage-autograd-autocast_round_toward_zero_cpu / _gpu (the table's round-up cases fail).
Fault arm coverage-autograd-autocast_resident_unrounded_gpu: the kept block's case fails (unrounded 0.1).
  - (lane fp16-storage-1) the kept float32 block: model_predict(resident=True) of the float32 instantiation reads
    the block in place and gives the per-call words (0.1, unrounded); the host store of the float16 block
    (sequence/model_resident_host.mojo) finds a kept block at its address under its token and frees it for a new
    token. Fault arm coverage-autograd-autocast_resident_unrounded_cpu: the kept block's case fails on the CPU column.
"""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.half_round import half_round_bits
from core.cast_in import CastIn
from autograd.model import model_half_params_build, model_predict  # lane fp16-infer-2
from autograd.model_description import OUT_RAW, OUT_AUTOCAST_F16, OUT_PROBA2, parse_model
from autograd.model_ops import OP_AGM_ROUND_HALF
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from sequence.model_resident_host import _lookup as _host_lookup, _adopt as _host_adopt  # lane fp16-storage-1
from sequence.model_resident_host import model_resident_host_unpin
from sequence.perf3_seq_resident_words import SEQ_RESIDENT_HALF_KEY, seq_resident_owner_died


def _fail(message: String) raises:
    print("FAIL AUTOCAST_HALF", message)
    raise Error(message)


def _table_in() -> List[UInt32]:
    # float32 bit patterns; _table_out holds each one's nearest binary16 value, worked by hand
    var v: List[UInt32] = [
        UInt32(0x3F800000),  # 1.0
        UInt32(0x3F801000),  # 1 + 2^-11: the tie between 1 and 1 + 2^-10, to even (1)
        UInt32(0x3F803000),  # 1 + 3 x 2^-11: the tie between 1 + 2^-10 and 1 + 2^-9, to even (1 + 2^-9)
        UInt32(0x40490FDB),  # pi: 3.140625
        UInt32(0x3DCCCCCD),  # 0.1: 0.0999755859375
        UInt32(0x477FE000),  # 65504, the largest half
        UInt32(0x477FEFFF),  # just under 65520: 65504
        UInt32(0x477FF000),  # 65520: the tie between 65504 and 65536, to even (65536): +inf
        UInt32(0xC788B800),  # -70000: -inf
        UInt32(0x33800000),  # 2^-24, the smallest half
        UInt32(0x33000000),  # 2^-25: the tie between 0 and 2^-24, to even (+0)
        UInt32(0x33000001),  # just over 2^-25: 2^-24
        UInt32(0x33C00000),  # 1.5 x 2^-24: to even, 2 x 2^-24
        UInt32(0x34200000),  # 2.5 x 2^-24: to even, 2 x 2^-24
        UInt32(0x387FFFFF),  # just under 2^-14: 2^-14 (the subnormal halves' carry into the normals)
        UInt32(0x7FC12345),  # a NaN: the quiet NaN
        UInt32(0x80000000),  # -0: -0
        UInt32(0x00000001),  # the smallest float32 subnormal: +0
        UInt32(0x7F800000),  # +inf: +inf
    ]
    return v^


def _table_out() -> List[UInt32]:
    var v: List[UInt32] = [
        UInt32(0x3F800000), UInt32(0x3F800000), UInt32(0x3F804000), UInt32(0x40490000), UInt32(0x3DCCC000),
        UInt32(0x477FE000), UInt32(0x477FE000), UInt32(0x7F800000), UInt32(0xFF800000), UInt32(0x33800000),
        UInt32(0x00000000), UInt32(0x33800000), UInt32(0x34000000), UInt32(0x34000000), UInt32(0x38800000),
        UInt32(0x7FC00000), UInt32(0x80000000), UInt32(0x00000000), UInt32(0x7F800000),
    ]
    return v^


def _mix(mut digest: UInt64, w: UInt32):
    digest = (digest ^ UInt64(w)) * UInt64(1099511628211)


def test_half_round_bits_table() raises:
    var src = _table_in()
    var want = _table_out()
    var digest = UInt64(14695981039346656037)
    for i in range(len(src)):  # small-loop(len(src): the check table)
        var got = half_round_bits(src[i])
        if got != want[i]:
            _fail("half_round_bits(" + hex(src[i]) + ") = " + hex(got) + ", want " + hex(want[i]))
        _mix(digest, got)
    print("AUTOCAST_HALF table digest", digest)


def _round_op[E: Exec](mut ex: E) raises -> List[UInt32]:
    var src = _table_in()
    var n = len(src)
    var host = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(n: the check table)
        host[i] = bitcast[DType.float32](src[i])
    var buf = ex.alloc(n)
    ex.upload(buf, FP(unsafe_from_address=Int(host.unsafe_ptr())), n)
    var a = Args()
    a.p0 = buf
    a.p1 = buf
    ex.launch[OP_AGM_ROUND_HALF](a, n)
    ex.sync()
    var back = List[Float32](length=n, fill=Float32(-7))
    ex.download(FP(unsafe_from_address=Int(back.unsafe_ptr())), buf, n)
    ex.sync()
    var words = List[UInt32](length=n, fill=UInt32(0))
    for i in range(n):  # small-loop(n: the check table)
        words[i] = bitcast[DType.uint32](back[i])
    _ = host^
    return words^


def _check_round_op(words: List[UInt32], column: String) raises:
    var want = _table_out()
    for i in range(len(want)):  # small-loop(len(want): the check table)
        if words[i] != want[i]:
            _fail("OP_AGM_ROUND_HALF on " + column + ": word " + String(i) + " = " + hex(words[i]) + ", want "
                  + hex(want[i]))


def test_round_op_columns() raises:
    var host = HostExec()
    var hw = _round_op(host)
    _check_round_op(hw, "the host")
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        _check_round_op(_round_op(dev), "the device")
    print("PASS AUTOCAST_HALF round op", len(hw))


# One-layer models: program v1 [1, features, layers, per layer (code, arg0, arg1, 0)], one float a layer.
comptime _L_LINEAR = 1
comptime _L_SIGMOID = 3


def _predict[E: Exec](mut ex: E, prog: List[Int], params: List[Float32], x0: Float32, x1: Float32,
                      half: Bool) raises -> UInt32:
    var ptab = List[Float32](length=prog[2], fill=Float32(0))
    var spec = parse_model(prog, ptab)
    var x: List[Float32] = [x0, x1]
    var out = List[Float32](length=1, fill=Float32(-7))
    var transform = OUT_RAW + OUT_AUTOCAST_F16 if half else OUT_RAW
    _ = model_predict(ex, spec, CastIn.f32_c(Int(x.unsafe_ptr()), 1, 2), 1,
                      FP(unsafe_from_address=Int(params.unsafe_ptr())), FP(unsafe_from_address=Int(out.unsafe_ptr())),
                      4096, transform)
    ex.sync()
    _ = x^
    return bitcast[DType.uint32](out[0])


def _linear_prog() -> List[Int]:
    var p: List[Int] = [1, 2, 1, _L_LINEAR, 1, 1, 0]
    return p^


def _linear_sigmoid_prog() -> List[Int]:
    var p: List[Int] = [1, 2, 2, _L_LINEAR, 1, 1, 0, _L_SIGMOID, 0, 0, 0]
    return p^


def _model_cases[E: Exec](mut ex: E) raises -> List[UInt32]:
    """The half words of the five models, each checked against its hand result; the float32 words checked to
    differ (the half instantiation ran)."""
    var words = List[UInt32]()
    # weight (2, 1) row-major, then the bias
    var ones: List[Float32] = [Float32(1.0), Float32(1.0), Float32(0.0)]
    var tenth: List[Float32] = [Float32(1.0), Float32(0.1), Float32(0.0)]
    var big: List[Float32] = [Float32(300.0), Float32(0.0), Float32(0.0)]
    var bias: List[Float32] = [Float32(0.0), Float32(0.0), Float32(0.3)]
    # 1 + half(0.0004) = 1.000400066...: under 1 + 2^-11, so 1.0
    var w = _predict(ex, _linear_prog(), ones, Float32(1.0), Float32(0.0004), True)
    if w != UInt32(0x3F800000):
        _fail("1 + 0.0004 under autocast = " + hex(w) + ", want 0x3f800000 (1.0)")
    if _predict(ex, _linear_prog(), ones, Float32(1.0), Float32(0.0004), False) == UInt32(0x3F800000):
        _fail("the float32 predict of 1 + 0.0004 rounded to 1.0: the half path ran in float32")
    words.append(w)
    # 1 + half(0.0006) = 1.000599861...: over 1 + 2^-11, so 1 + 2^-10
    w = _predict(ex, _linear_prog(), ones, Float32(1.0), Float32(0.0006), True)
    if w != UInt32(0x3F802000):
        _fail("1 + 0.0006 under autocast = " + hex(w) + ", want 0x3f802000 (1 + 2^-10)")
    words.append(w)
    # the weight 0.1 is rounded once: 1 x 0 + half(0.1) x 1 = 0.0999755859375
    w = _predict(ex, _linear_prog(), tenth, Float32(0.0), Float32(1.0), True)
    if w != UInt32(0x3DCCC000):
        _fail("0.1 x 1 under autocast = " + hex(w) + ", want 0x3dccc000 (0.0999755859375)")
    if _predict(ex, _linear_prog(), tenth, Float32(0.0), Float32(1.0), False) != UInt32(0x3DCCCCCD):
        _fail("the float32 predict of 0.1 x 1 is not 0.1")
    words.append(w)
    # 300 x 300 = 90000 > 65504: +inf
    w = _predict(ex, _linear_prog(), big, Float32(300.0), Float32(0.0), True)
    if w != UInt32(0x7F800000):
        _fail("300 x 300 under autocast = " + hex(w) + ", want 0x7f800000 (+inf)")
    words.append(w)
    # sigmoid(half(0.3)) = sigmoid(0.300048828125) = 0.5744543...: 1176.48 x 2^-11, so 1176 x 2^-11 = 0.57421875
    w = _predict(ex, _linear_sigmoid_prog(), bias, Float32(0.0), Float32(0.0), True)
    if w != UInt32(0x3F130000):
        _fail("sigmoid(0.3) under autocast = " + hex(w) + ", want 0x3f130000 (0.57421875)")
    words.append(w)
    _ = ones^
    _ = tenth^
    _ = big^
    _ = bias^
    return words^


def test_model_predict_half() raises:
    var host = HostExec()
    var hw = _model_cases(host)
    var digest = UInt64(14695981039346656037)
    for i in range(len(hw)):  # small-loop(len(hw): five words)
        _mix(digest, hw[i])
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        var dw = _model_cases(dev)
        for i in range(len(hw)):  # small-loop(len(hw): five words)
            if dw[i] != hw[i]:
                _fail("model case " + String(i) + ": the device word " + hex(dw[i]) + " differs from the host's "
                      + hex(hw[i]))
    print("AUTOCAST_HALF digest", digest)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()


# lane fp16-infer-2: the kept float16 weight block and the binary probabilities
def _predict_words[E: Exec](mut ex: E, prog: List[Int], params: List[Float32], x0: Float32, x1: Float32,
                            transform: Int, outputs: Int, kept: Bool) raises -> List[UInt32]:
    """model_predict's `outputs` words. `kept`: the parameters as the device keeps them for a float16 model (an
    executor copy rounded once by model_half_params_build), read in place with resident=True."""
    var ptab = List[Float32](length=prog[2], fill=Float32(0))
    var spec = parse_model(prog, ptab)
    var x: List[Float32] = [x0, x1]
    var out = List[Float32](length=outputs, fill=Float32(-7))
    var host_params = FP(unsafe_from_address=Int(params.unsafe_ptr()))
    if kept:
        var block = ex.alloc(spec.n_params)
        ex.upload(block, host_params, spec.n_params)
        if transform >= OUT_AUTOCAST_F16:
            # lane fp16-storage-1: only the float16 block is rounded; the float32 block is the parameters as they are
            model_half_params_build(ex, spec, block)
        _ = model_predict(ex, spec, CastIn.f32_c(Int(x.unsafe_ptr()), 1, 2), 1, block,
                          FP(unsafe_from_address=Int(out.unsafe_ptr())), 4096, transform, resident=True)
    else:
        _ = model_predict(ex, spec, CastIn.f32_c(Int(x.unsafe_ptr()), 1, 2), 1, host_params,
                          FP(unsafe_from_address=Int(out.unsafe_ptr())), 4096, transform)
    ex.sync()
    _ = x^
    _ = len(params)  # the host parameters stay alive past the upload
    var words = List[UInt32]()
    for i in range(outputs):  # small-loop(outputs: at most two words)
        words.append(bitcast[DType.uint32](out[i]))
    return words^


def _kept_cases[E: Exec](mut ex: E) raises -> List[UInt32]:
    var words = List[UInt32]()
    var tenth: List[Float32] = [Float32(1.0), Float32(0.1), Float32(0.0)]
    var negative: List[Float32] = [Float32(0.0), Float32(0.0), Float32(-0.3)]
    # the kept block: half(0.1) x 1 = 0.0999755859375, as the per-call rounding gives
    var kept = _predict_words(ex, _linear_prog(), tenth, Float32(0.0), Float32(1.0), OUT_RAW + OUT_AUTOCAST_F16, 1, True)
    if kept[0] != UInt32(0x3DCCC000):
        _fail("0.1 x 1 from the kept float16 block = " + hex(kept[0]) + ", want 0x3dccc000 (0.0999755859375)")
    var per_call = _predict_words(ex, _linear_prog(), tenth, Float32(0.0), Float32(1.0), OUT_RAW + OUT_AUTOCAST_F16,
                                  1, False)
    if per_call[0] != kept[0]:
        _fail("the kept float16 block gives " + hex(kept[0]) + ", the per-call rounding " + hex(per_call[0]))
    words.append(kept[0])
    # bce probabilities [1 - p, p] of p = sigmoid(half(-0.3)): p = 1743 x 2^-12 (0x3ed9e000); 1 - p = 2353 x 2^-12,
    # a tie, rounds to even 1176 x 2^-11 = 0.57421875 (0x3f130000), not the float32 0.574462890625 (0x3f131000)
    var pair = _predict_words(ex, _linear_prog(), negative, Float32(0.0), Float32(0.0), OUT_PROBA2 + OUT_AUTOCAST_F16,
                              2, False)
    if pair[1] != UInt32(0x3ED9E000):
        _fail("p = sigmoid(-0.3) under autocast = " + hex(pair[1]) + ", want 0x3ed9e000 (0.425537109375)")
    if pair[0] != UInt32(0x3F130000):
        _fail("1 - p under autocast = " + hex(pair[0]) + ", want 0x3f130000 (0.57421875, rounded to half)")
    words.append(pair[0])
    words.append(pair[1])
    _ = tenth^
    _ = negative^
    return words^


def test_kept_block_and_binary_probabilities() raises:
    var host = HostExec()
    var hw = _kept_cases(host)
    var digest = UInt64(14695981039346656037)
    for i in range(len(hw)):  # small-loop(len(hw): three words)
        _mix(digest, hw[i])
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        var dw = _kept_cases(dev)
        for i in range(len(hw)):  # small-loop(len(hw): three words)
            if dw[i] != hw[i]:
                _fail("kept case " + String(i) + ": the device word " + hex(dw[i]) + " differs from the host's "
                      + hex(hw[i]))
    print("AUTOCAST_HALF kept digest", digest)


# lane fp16-storage-1: the kept float32 block (read in place, resident=True, by the float32 instantiation) and the
# host store of the float16 block (sequence/model_resident_host.mojo)
def _f32_kept_cases[E: Exec](mut ex: E) raises -> List[UInt32]:
    var words = List[UInt32]()
    var tenth: List[Float32] = [Float32(1.0), Float32(0.1), Float32(0.0)]
    # the float32 block read in place: 0.1 x 1 = 0.1 exactly as the per-call copy gives (no rounding on this path)
    var kept = _predict_words(ex, _linear_prog(), tenth, Float32(0.0), Float32(1.0), OUT_RAW, 1, True)
    var per_call = _predict_words(ex, _linear_prog(), tenth, Float32(0.0), Float32(1.0), OUT_RAW, 1, False)
    if kept[0] != UInt32(0x3DCCCCCD) or per_call[0] != kept[0]:
        _fail("the kept float32 block gives " + hex(kept[0]) + ", the per-call copy " + hex(per_call[0])
              + ", want 0x3dcccccd (0.1)")
    words.append(kept[0])
    _ = tenth^
    return words^


def test_kept_float32_block_and_host_store() raises:
    var host = HostExec()
    var hw = _f32_kept_cases(host)
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        var dw = _f32_kept_cases(dev)
        if dw[0] != hw[0]:
            _fail("kept float32 case: the device word " + hex(dw[0]) + " differs from the host's " + hex(hw[0]))
    # the host store: a block kept under (key, token) is found pinned at the same address; a new token frees it
    var key = 0x5000 + SEQ_RESIDENT_HALF_KEY  # an aligned owner word (no live model has it in this process)
    var block: List[Float32] = [Float32(0.5), Float32(0.25)]
    var address = _host_adopt(key, 7, 2, block^)
    if address == 0:
        _fail("the host store kept nothing")
    model_resident_host_unpin(key)
    var again = _host_lookup(key, 7, 2)
    if again != address:
        _fail("the host store lookup gave " + String(again) + ", the kept block is at " + String(address))
    var kept_value = FP(unsafe_from_address=again)[1]
    model_resident_host_unpin(key)
    if kept_value != Float32(0.25):
        _fail("the host store block holds " + String(kept_value) + ", want 0.25")
    if _host_lookup(key, 8, 2) != 0:
        _fail("a new token found the old host block")
    # a freed model's block leaves the host store at its next call (a member's FREE posts the owner's death)
    var second: List[Float32] = [Float32(1.0), Float32(2.0)]
    if _host_adopt(key, 9, 2, second^) == 0:
        _fail("the host store kept nothing under the third token")
    model_resident_host_unpin(key)
    seq_resident_owner_died(key - SEQ_RESIDENT_HALF_KEY)
    if _host_lookup(key, 9, 2) != 0:
        _fail("a freed model's host block was still kept")
    print("AUTOCAST_HALF kept float32", hex(hw[0]))
