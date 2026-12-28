# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    return Int(x)  # a counter word is a float32 value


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
    c[AMP_CELL_TRACKER] = Float32(1.0)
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


# ---------------------------------------------------------------- lane mixed-precision2 (hand-derived as above)
#   encodings    bfloat16 of 1.0 is 0x3F80, of -2.0 0xC000; float16 of 1.0 is 0x3C00, of 65520 +inf 0x7C00; the
#                tie 1 + 2^-8 encodes as bfloat16 1.0 (even); the values back are exact.
#   lamb         bias_correction, (0.9, 0.999), first taken step: F5 = 1 - 0.9f ~ 0.1, F6 = sqrt(1 - 0.999f) ~ 0.0316228.
#   radam        (0.9, 0.999), t = 1: rho_inf = 2 / 0.001 - 1 ~ 1999, rho_1 = rho_inf - 2 * 0.999 / 0.001 ~ 1 <= 5:
#                unrectified, A = lr / (1 - 0.9) = 0.01 for lr 0.001, F6 = 0.
#   adafactor    beta2_decay -0.8, lr 0.01: t = 1: w = 1, rho = min(0.01, 1) = 0.01; t = 2: w = 2^-0.8 ~ 0.5743492,
#                rho 0.01.
#   nadam        (0.9, 0.999), momentum_decay 0.004, lr 0.002, t = 1: mu = 0.9 (1 - 0.5 * 0.96^0.004) ~ 0.4500735, the
#                mu product mu; f6 = -lr (1 - mu) / (1 - mu) = -0.002; f5 = 1 - 0.999 = 0.001.
#   radam gated  the flag set: p stays 1; clear, A 0.01 unrectified, g 0.5: m = 0.1 * 0.5 = 0.05, p = 1 - 0.0005.
#   GradScaler   init 4, growth 2, backoff 0.5, interval 1: scale([0.5, -1]) = [2, -4]; unscale [4, 8] -> [1, 2];
#                a second unscale_ refused in torch's words; update grows 4 -> 8; an update with no check refused;
#                unscale [inf] -> the step is skipped, update backs off 8 -> 4.
from autograd.amp_half_words import amp_half_bits, amp_half_value
from autograd.amp_ops import AMP_CELL_MU, AMP_CELL_F7, AMP_PREP_LAMB, AMP_PREP_RADAM, AMP_PREP_ADAFACTOR, op_amp_prepare64
from autograd.nn_optim_ops import op_amp_nno_step
from autograd.amp_scaler import (
    AmpScaler, amp_scaler_open, amp_scaler_scale_into, amp_scaler_unscale, amp_scaler_step_begin, amp_scaler_step_end,
    amp_scaler_update, amp_scaler_scale_value,
)
from sequence.ops import OPT_NADAM


def test_half_encodings() raises:
    require(amp_half_bits(Float32(1.0), AMP_BFLOAT16) == UInt16(0x3F80), "bf16 1.0")
    require(amp_half_bits(Float32(-2.0), AMP_BFLOAT16) == UInt16(0xC000), "bf16 -2.0")
    require(amp_half_bits(_w(0x3F808000), AMP_BFLOAT16) == UInt16(0x3F80), "bf16 tie to even")
    require(amp_half_bits(Float32(1.0), AMP_FLOAT16) == UInt16(0x3C00), "fp16 1.0")
    require(amp_half_bits(Float32(65520.0), AMP_FLOAT16) == UInt16(0x7C00), "fp16 65520 -> +inf")
    require(amp_half_value(UInt16(0xC000), AMP_BFLOAT16) == Float32(-2.0), "bf16 value -2.0")
    require(amp_half_value(UInt16(0x3C00), AMP_FLOAT16) == Float32(1.0), "fp16 value 1.0")


def _cell2(scale: Float32) -> List[Float32]:
    var c = _cell(scale)
    c[AMP_CELL_MU] = Float32(1.0)
    return c^


def test_prepare_lamb_radam_adafactor_nadam() raises:
    var c = _cell2(Float32(1.0))
    var p = Args()
    p.p0 = _fp(c)
    p.i1 = AMP_PREP_LAMB
    p.i2 = 1
    p.f0 = Float32(0.001)
    p.f1 = Float32(0.9)
    p.f2 = Float32(0.999)
    op_amp_prepare(0, p)
    require(abs(c[AMP_CELL_F5] - Float32(0.1)) < Float32(1e-6), "lamb bc1: " + String(c[AMP_CELL_F5]))
    require(abs(c[AMP_CELL_F6] - Float32(0.0316227766)) < Float32(1e-6), "lamb sqrt(bc2): " + String(c[AMP_CELL_F6]))
    var r = _cell2(Float32(1.0))
    p.p0 = _fp(r)
    p.i1 = AMP_PREP_RADAM
    op_amp_prepare64(0, p)
    require(abs(r[AMP_CELL_F5] - Float32(0.01)) < Float32(1e-6), "radam A: " + String(r[AMP_CELL_F5]))
    require(r[AMP_CELL_F6] == Float32(0.0), "radam step 1 is not rectified")
    var f = _cell2(Float32(1.0))
    p.p0 = _fp(f)
    p.i1 = AMP_PREP_ADAFACTOR
    p.f0 = Float32(0.01)
    p.i3 = Int(bitcast[DType.int64](Float64(-0.8)))  # audit-amp: beta2_decay's float64 bits
    op_amp_prepare64(0, p)
    require(f[AMP_CELL_F5] == Float32(1.0) and abs(f[AMP_CELL_F6] - Float32(0.01)) < Float32(1e-9), "adafactor t=1")
    op_amp_prepare64(0, p)
    require(abs(f[AMP_CELL_F5] - Float32(0.5743492)) < Float32(1e-6), "adafactor w(2): " + String(f[AMP_CELL_F5]))
    var nd = _cell2(Float32(1.0))
    var q = Args()
    q.p0 = _fp(nd)
    q.i0 = OPT_NADAM
    q.f0 = Float32(0.002)
    q.f1 = Float32(0.9)
    q.f2 = Float32(0.999)
    q.f7 = Float32(0.004)
    op_amp_prepare64(0, q)
    require(abs(nd[AMP_CELL_MU] - Float32(0.4500735)) < Float32(1e-6), "nadam mu: " + String(nd[AMP_CELL_MU]))
    require(abs(nd[AMP_CELL_F6] - Float32(-0.002)) < Float32(1e-7), "nadam f6: " + String(nd[AMP_CELL_F6]))
    require(abs(nd[AMP_CELL_F5] - Float32(0.001)) < Float32(1e-6), "nadam f5: " + String(nd[AMP_CELL_F5]))
    _ = c^
    _ = r^
    _ = f^
    _ = nd^


def test_radam_gated() raises:
    var pp: List[Float32] = [Float32(1.0)]
    var g: List[Float32] = [Float32(0.5)]
    var m: List[Float32] = [Float32(0.0)]
    var v: List[Float32] = [Float32(0.0)]
    var c = _cell2(Float32(1.0))
    c[AMP_CELL_F5] = Float32(0.01)
    c[AMP_CELL_F6] = Float32(0.0)
    c[AMP_CELL_FOUND] = Float32(1.0)
    var a = Args()
    a.p0 = _fp(pp)
    a.p1 = _fp(g)
    a.p2 = _fp(m)
    a.p3 = _fp(v)
    a.p6 = _fp(c)
    a.i3 = 0
    a.f0 = Float32(0.001)
    a.f1 = Float32(0.9)
    a.f2 = Float32(0.999)
    a.f3 = Float32(1e-8)
    op_amp_nno_step(0, a)
    require(pp[0] == Float32(1.0) and m[0] == Float32(0.0), "a flagged radam step moves nothing")
    c[AMP_CELL_FOUND] = Float32(0.0)
    op_amp_nno_step(0, a)
    require(abs(m[0] - Float32(0.05)) < Float32(1e-7), "radam m: " + String(m[0]))
    require(abs(pp[0] - Float32(0.9995)) < Float32(1e-6), "radam p: " + String(pp[0]))
    _ = pp^
    _ = g^
    _ = m^
    _ = v^
    _ = c^


def test_grad_scaler_protocol() raises:
    var s = AmpScaler()
    amp_scaler_open(s, 4.0, 2.0, 0.5, 1.0, True)
    var src: List[Float32] = [Float32(0.5), Float32(-1.0)]
    var dst = List[Float32](length=2, fill=Float32(0.0))
    amp_scaler_scale_into(s, Int(src.unsafe_ptr()), Int(dst.unsafe_ptr()), 2)
    require(dst[0] == Float32(2.0) and dst[1] == Float32(-4.0), "scale by 4")
    var g: List[Float32] = [Float32(4.0), Float32(8.0)]
    var grads: List[Int] = [Int(g.unsafe_ptr())]
    var counts: List[Int] = [2]
    amp_scaler_unscale(s, 7, grads, counts)
    require(g[0] == Float32(1.0) and g[1] == Float32(2.0), "unscale by 1/4")
    var refused = False
    try:
        amp_scaler_unscale(s, 7, grads, counts)
    except e:
        refused = String(e) == "RuntimeError: unscale_() has already been called on this optimizer since the last update()."
    require(refused, "a second unscale_ is refused in torch's words")
    require(amp_scaler_step_begin(s, 7, grads, counts), "finite gradients: the optimizer steps")
    amp_scaler_step_end(s, 7)
    amp_scaler_update(s, False, 0.0)
    require(amp_scaler_scale_value(s) == 8.0, "growth at interval 1: " + String(amp_scaler_scale_value(s)))
    var unchecked = False
    try:
        amp_scaler_update(s, False, 0.0)
    except e:
        unchecked = String(e) == "AssertionError: No inf checks were recorded prior to update."
    require(unchecked, "an update without an inf check is refused in torch's words")
    var h: List[Float32] = [_w(0x7F800000)]
    var hg: List[Int] = [Int(h.unsafe_ptr())]
    var hc: List[Int] = [1]
    require(not amp_scaler_step_begin(s, 7, hg, hc), "an infinite gradient skips the step")
    amp_scaler_step_end(s, 7)
    amp_scaler_update(s, False, 0.0)
    require(amp_scaler_scale_value(s) == 4.0, "backoff: " + String(amp_scaler_scale_value(s)))
    _ = src^
    _ = dst^
    _ = g^
    _ = h^


# ---------------------------------------------------------------- amp-fix (2026-12-08): the scaler over parameter groups
#   groups       two groups after the cell (autograd/amp_ops.mojo amp_group_at): group 0 adam (0.9, 0.999) lr 0.001,
#                group 1 sgd lr 0.1, every product 1. The head (AMP_PREP_TAKE) takes step 1; group 0's prepare writes
#                ITS products 0.9f / 0.999f and f5 = 0.001 / (1 - 0.9) ~ 0.01, f6 = sqrt(1 - 0.999) ~ 0.0316228 into
#                its block, the cell's own products stay 1; group 1's run steps p = 1 - 0.1 * 0.5 = 0.95 from its
#                block (Args.i7). With the flag set the head takes nothing and no block moves.
from autograd.amp_ops import (
    AMP_PREP_OPT, AMP_PREP_TAKE, AMP_PREP_GROUP, AMP_GROUP_PW1, AMP_GROUP_PW2, AMP_GROUP_F5, AMP_GROUP_WORDS,
    amp_group_at, AMP_GROUP_TAKEN,
)


def test_groups_prepare_and_step() raises:
    var c = List[Float32](length=AMP_CELL_WORDS + 2 * AMP_GROUP_WORDS, fill=Float32(0.0))
    c[AMP_CELL_SCALE] = Float32(1.0)
    c[AMP_CELL_PW1] = Float32(1.0)
    c[AMP_CELL_PW2] = Float32(1.0)
    for g in range(2):  # small-loop(2 groups)
        c[amp_group_at(g) + AMP_GROUP_PW1] = Float32(1.0)
        c[amp_group_at(g) + AMP_GROUP_PW2] = Float32(1.0)
    var head = Args()
    head.p0 = _fp(c)
    head.i1 = AMP_PREP_TAKE
    var g0 = Args()
    g0.p0 = _fp(c)
    g0.i0 = OPT_ADAM
    g0.i1 = AMP_PREP_GROUP
    g0.i3 = amp_group_at(0)
    g0.i4 = AMP_PREP_OPT
    g0.f0 = Float32(0.001)
    g0.f1 = Float32(0.9)
    g0.f2 = Float32(0.999)
    var g1 = Args()
    g1.p0 = _fp(c)
    g1.i0 = OPT_SGD
    g1.i1 = AMP_PREP_GROUP
    g1.i3 = amp_group_at(1)
    g1.i4 = AMP_PREP_OPT
    g1.f0 = Float32(0.1)
    var p: List[Float32] = [Float32(1.0)]
    var g: List[Float32] = [Float32(0.5)]
    var s: List[Float32] = [Float32(0.0)]
    var step = Args()
    step.p0 = _fp(p)
    step.p1 = _fp(g)
    step.p2 = _fp(s)
    step.p3 = _fp(s)
    step.p4 = _fp(s)
    step.p5 = _fp(c)
    step.i0 = OPT_SGD
    step.i7 = amp_group_at(1) + AMP_GROUP_F5
    step.f0 = Float32(0.1)
    # a flagged step: nothing taken, no block moves, p stays
    c[AMP_CELL_FOUND] = Float32(1.0)
    op_amp_prepare(0, head)
    op_amp_prepare(0, g0)
    op_amp_prepare(0, g1)
    op_amp_step(0, step)
    require(_int_word(c[AMP_CELL_TAKEN]) == 0 and c[amp_group_at(0) + AMP_GROUP_PW1] == Float32(1.0)
            and p[0] == Float32(1.0), "a flagged grouped step moves nothing")
    c[AMP_CELL_FOUND] = Float32(0.0)
    op_amp_prepare(0, head)
    require(_int_word(c[AMP_CELL_TAKEN]) == 1, "the head takes the step once for every group")
    op_amp_prepare(0, g0)
    op_amp_prepare(0, g1)
    require(_int_word(c[AMP_CELL_TAKEN]) == 1, "a group's prepare does not move the count")
    var b0 = amp_group_at(0)
    require(c[b0 + AMP_GROUP_PW1] == Float32(0.9) and c[b0 + AMP_GROUP_PW2] == Float32(0.999),
            "group 0's own products")
    require(c[AMP_CELL_PW1] == Float32(1.0) and c[AMP_CELL_PW2] == Float32(1.0), "the cell's own products stay")
    require(abs(c[b0 + AMP_GROUP_F5] - Float32(0.01)) < Float32(1e-6), "group 0 f5: " + String(c[b0 + AMP_GROUP_F5]))
    require(abs(c[b0 + AMP_GROUP_F5 + 1] - Float32(0.0316227766)) < Float32(1e-6),
            "group 0 f6: " + String(c[b0 + AMP_GROUP_F5 + 1]))
    op_amp_step(0, step)
    require(p[0] == Float32(0.95), "group 1's sgd step from its block: " + String(p[0]))
    # lane w1065: a block counts its own steps. Group 0 at 7 taken steps takes its 8th while the cell takes its 2nd;
    # Adam's f5 = 0.001 / (1 - 0.9^8) = 0.001 / 0.56953279 = 0.00175582516
    c[b0 + AMP_GROUP_TAKEN] = Float32(7.0)
    op_amp_prepare(0, head)
    op_amp_prepare(0, g0)
    require(_int_word(c[AMP_CELL_TAKEN]) == 2 and _int_word(c[b0 + AMP_GROUP_TAKEN]) == 8, "the counts of two blocks")
    require(abs(c[b0 + AMP_GROUP_F5] - Float32(0.00175582516)) < Float32(1e-8),
            "group 0's f5 at its own count: " + String(c[b0 + AMP_GROUP_F5]))
    _ = p^
    _ = g^
    _ = s^
    _ = c^


def main() raises:
    var suite = TestSuite()
    suite.test[test_round_bf16]()
    suite.test[test_round_fp16]()
    suite.test[test_unscale]()
    suite.test[test_update]()
    suite.test[test_sgd_step_and_skip]()
    suite.test[test_adam_prepare]()
    suite.test[test_half_encodings]()
    suite.test[test_prepare_lamb_radam_adafactor_nadam]()
    suite.test[test_radam_gated]()
    suite.test[test_grad_scaler_protocol]()
    suite.test[test_groups_prepare_and_step]()
    suite^.run()
