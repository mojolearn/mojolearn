# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Light conformance of mixed-precision training's element bodies (lane mixed-precision, autograd/amp_ops.mojo), on
the host column, every expected value derived by hand from the reference's rule (torch.amp, c10::BFloat16, IEEE
binary16), never from this code:

  round bf16   1 + 2^-8 (0x3F808000) is the tie between 1.0 (0x3F80) and 1 + 2^-7 (0x3F81): even, 1.0;
               1 + 3 * 2^-8 (0x3F818000) is the tie between 0x3F81 (odd) and 0x3F82: 0x3F82 = 1.015625;
               0x7F7FFFFF (float32's largest) rounds up into +inf (0x7F800000); the signalling NaN 0x7FA00000 is the
               quiet 0x7FC00000; the smallest subnormal 0x00000001 is +0.0 (no flush: bfloat16 keeps the range).
  round fp16   1 + 2^-11 is the tie between 1.0 and 1 + 2^-10: even, 1.0; 65519 rounds to 65504 (the largest
               half); 65520 is +inf.
  unscale      scale 4: [4, 8, -2] -> [1, 2, -0.5], flag 0; [+inf, 8] sets the flag (the inf times 1/4 stays +inf).
  update       interval 2, tracker 1, no flag: successful = 2 == interval: scale 1024 -> 2048, tracker 0;
               with the flag: 1024 -> 512 (backoff 0.5), tracker 0, skipped + 1, flag cleared.
  step (sgd)   p = 1, g = 0.5, lr 0.1, no momentum: p = 1 - 0.1 * 0.5 = 0.95 (the float32 of 0.95, fma), the taken
               counter 0 -> 1; with the flag set nothing moves (p 1, counter 0).
  prepare      adam (0.9, 0.999), lr 0.001, first taken step: beta1^1 = 0.9f, beta2^1 = 0.999f (the products of 1),
               f5 = lr / (1 - 0.9) ~ 0.01 and f6 = sqrt(1 - 0.999) ~ 0.0316228 (to 1e-6: the float32 quotients).
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from sequence.ops import FP, Args, OPT_SGD, OPT_ADAM
from autograd.amp_ops import (
    op_amp_round, op_amp_unscale, op_amp_update, op_amp_prepare, op_amp_step, AMP_FLOAT16, AMP_BFLOAT16,
    AMP_CELL_SCALE, AMP_CELL_FOUND, AMP_CELL_TRACKER, AMP_CELL_SKIPPED, AMP_CELL_TAKEN, AMP_CELL_PW1, AMP_CELL_PW2,
    AMP_CELL_F5, AMP_CELL_F6, AMP_CELL_WORDS,
)


def _fp(mut values: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


def _w(bits: UInt32) -> Float32:
    return bitcast[DType.float32](bits)


def _bits(x: Float32) -> UInt32:
    return bitcast[DType.uint32](x)


def _int_word(x: Float32) -> Int:
    return Int(bitcast[DType.int32](x))


def _round_all(mut src: List[Float32], kind: Int) -> List[Float32]:
    var dst = List[Float32](length=len(src), fill=Float32(0.0))
    var a = Args()
    a.p0 = _fp(src)
    a.p1 = _fp(dst)
    a.i0 = kind
    for t in range(len(src)):  # small-loop(a handful of hand-derived words)
        op_amp_round(t, a)
    return dst^


def test_round_bf16() raises:
    var src: List[Float32] = [_w(0x3F808000), _w(0x3F818000), _w(0x7F7FFFFF), _w(0x7FA00000), _w(0x00000001)]
    var want: List[UInt32] = [0x3F800000, 0x3F820000, 0x7F800000, 0x7FC00000, 0x00000000]
    var got = _round_all(src, AMP_BFLOAT16)
    for t in range(len(want)):  # small-loop(5 words)
        require(_bits(got[t]) == want[t], "bf16 round word " + String(t) + ": " + String(_bits(got[t])))
    _ = src^


def test_round_fp16() raises:
    var src: List[Float32] = [Float32(1.0) + Float32(4.8828125e-04), Float32(65519.0), Float32(65520.0)]
    var got = _round_all(src, AMP_FLOAT16)
    require(got[0] == Float32(1.0), "fp16 tie to even: " + String(got[0]))
    require(got[1] == Float32(65504.0), "fp16 65519 -> 65504: " + String(got[1]))
    require(_bits(got[2]) == UInt32(0x7F800000), "fp16 65520 -> +inf")
    _ = src^


def _cell(scale: Float32) -> List[Float32]:
    var c = List[Float32](length=AMP_CELL_WORDS, fill=Float32(0.0))
    c[AMP_CELL_SCALE] = scale
    c[AMP_CELL_PW1] = Float32(1.0)
    c[AMP_CELL_PW2] = Float32(1.0)
    return c^


def test_unscale() raises:
    var g: List[Float32] = [Float32(4.0), Float32(8.0), Float32(-2.0)]
    var c = _cell(Float32(4.0))
    var a = Args()
    a.p0 = _fp(g)
    a.p1 = _fp(c)
    for t in range(3):  # small-loop(3 words)
        op_amp_unscale(t, a)
    require(g[0] == Float32(1.0) and g[1] == Float32(2.0) and g[2] == Float32(-0.5), "unscale by 1/4")
    require(c[AMP_CELL_FOUND] == Float32(0.0), "finite gradients leave the flag clear")
    var h: List[Float32] = [_w(0x7F800000), Float32(8.0)]
    a.p0 = _fp(h)
    for t in range(2):  # small-loop(2 words)
        op_amp_unscale(t, a)
    require(c[AMP_CELL_FOUND] == Float32(1.0), "an infinite gradient sets the flag")
    require(_bits(h[0]) == UInt32(0x7F800000) and h[1] == Float32(2.0), "the words are still unscaled")
    _ = g^
    _ = h^
    _ = c^


def test_update() raises:
    var c = _cell(Float32(1024.0))
    c[AMP_CELL_TRACKER] = bitcast[DType.float32](Int32(1))
    var a = Args()
    a.p0 = _fp(c)
    a.f0 = Float32(2.0)
    a.f1 = Float32(0.5)
    a.i0 = 2
    op_amp_update(0, a)
    require(c[AMP_CELL_SCALE] == Float32(2048.0), "growth at the interval: " + String(c[AMP_CELL_SCALE]))
    require(_int_word(c[AMP_CELL_TRACKER]) == 0, "tracker reset after growth")
    c[AMP_CELL_SCALE] = Float32(1024.0)
    c[AMP_CELL_FOUND] = Float32(1.0)
    op_amp_update(0, a)
    require(c[AMP_CELL_SCALE] == Float32(512.0), "backoff on a non-finite step: " + String(c[AMP_CELL_SCALE]))
    require(_int_word(c[AMP_CELL_SKIPPED]) == 1, "the skipped step is counted")
    require(c[AMP_CELL_FOUND] == Float32(0.0), "the flag is cleared for the next step")
    _ = c^


def test_sgd_step_and_skip() raises:
    var p: List[Float32] = [Float32(1.0)]
    var g: List[Float32] = [Float32(0.5)]
    var s: List[Float32] = [Float32(0.0)]
    var c = _cell(Float32(1.0))
    c[AMP_CELL_FOUND] = Float32(1.0)
    var prep = Args()
    prep.p0 = _fp(c)
    prep.i0 = OPT_SGD
    prep.f0 = Float32(0.1)
    var a = Args()
    a.p0 = _fp(p)
    a.p1 = _fp(g)
    a.p2 = _fp(s)
    a.p3 = _fp(s)
    a.p4 = _fp(s)
    a.p5 = _fp(c)
    a.i0 = OPT_SGD
    a.f0 = Float32(0.1)
    op_amp_prepare(0, prep)
    op_amp_step(0, a)
    require(p[0] == Float32(1.0) and _int_word(c[AMP_CELL_TAKEN]) == 0, "a flagged step moves nothing")
    c[AMP_CELL_FOUND] = Float32(0.0)
    op_amp_prepare(0, prep)
    op_amp_step(0, a)
    require(p[0] == Float32(0.95), "sgd step: " + String(p[0]))
    require(_int_word(c[AMP_CELL_TAKEN]) == 1, "the taken counter advances")
    _ = p^
    _ = g^
    _ = s^
    _ = c^


def test_adam_prepare() raises:
    var c = _cell(Float32(1.0))
    var prep = Args()
    prep.p0 = _fp(c)
    prep.i0 = OPT_ADAM
    prep.f0 = Float32(0.001)
    prep.f1 = Float32(0.9)
    prep.f2 = Float32(0.999)
    op_amp_prepare(0, prep)
    require(c[AMP_CELL_PW1] == Float32(0.9) and c[AMP_CELL_PW2] == Float32(0.999), "first products")
    require(abs(c[AMP_CELL_F5] - Float32(0.01)) < Float32(1e-6), "f5: " + String(c[AMP_CELL_F5]))
    require(abs(c[AMP_CELL_F6] - Float32(0.0316227766)) < Float32(1e-6), "f6: " + String(c[AMP_CELL_F6]))
    _ = c^


def main() raises:
    var suite = TestSuite()
    suite.test[test_round_bf16]()
    suite.test[test_round_fp16]()
    suite.test[test_unscale]()
    suite.test[test_update]()
    suite.test[test_sgd_step_and_skip]()
    suite.test[test_adam_prepare]()
    suite^.run()
