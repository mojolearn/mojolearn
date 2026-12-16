# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Element bodies of the model-description trainer (autograd/model.mojo),
# shared by HostExec and DeviceExec through sequence/dispatch.mojo.
#
# Codes OP_AGM_FIRST..OP_AGM_LAST (1040..1048) are this family. They sit
# above the autograd tape range (autograd/ops.mojo, 1000..1010) with room for
# that family to grow; sequence/dispatch.mojo asserts the two ranges and the
# recurrent scan codes do not collide.
from std.memory import bitcast
from sequence.lengths import recurrent_length_valid
from sequence.ops import Args, FP, ld, st, mul, recurrent_step_padded
from core.philox import philox4x32_10
from autograd.half_round import half_round_bits  # lane fp16-infer-1

comptime OP_AGM_INIT_UNIFORM = 1040
comptime OP_AGM_ROW_ARGMAX = 1041
comptime OP_AGM_THRESHOLD = 1042
comptime OP_AGM_LENGTH_INVALID = 1043
comptime OP_AGM_PAD_MASK = 1044
comptime OP_AGM_PAD_MASK_BT = 1045
# lane small-fixes-1 (2026-11-28): a segmentation model's per-pixel labels (model_predict OUT_SEG_ARGMAX)
comptime OP_AGM_SEG_ARGMAX = 1046
# lane fp16-infer-1 (2026-11-29): fp16 autocast inference's rounding point (model_predict's half instantiation):
# p1[t] = p0[t] rounded to the nearest binary16 value (core/half_round.mojo), in place when p1 == p0
comptime OP_AGM_ROUND_HALF = 1047
# lane p090n-bytelm (2026-12-01): a language model's greedy next token (model_predict OUT_NEXT_TOKEN): p1[t] = the int32
# id of the largest logit at row t's last (or given) position
comptime OP_AGM_NEXT_TOKEN = 1048
comptime OP_AGM_FIRST = OP_AGM_INIT_UNIFORM
comptime OP_AGM_LAST = OP_AGM_NEXT_TOKEN

# Third counter word of every parameter-initialisation draw ("MODE"), so the
# initialisation stream never shares a counter with another Philox user that
# keys on the same seed (shuffle uses its own Feistel key, dropout its own
# counters).
comptime AGM_INIT_STREAM: UInt32 = 0x4D4F4445


@always_inline
def agm_seed_word(a: Args, w: Int) -> UInt32:
    """16-bit word w (0 = lowest) of the 64-bit seed, carried in i3..i6 so
    every integer slot fits Int32 on the device."""
    if w == 0:
        return UInt32(a.i3)
    if w == 1:
        return UInt32(a.i4)
    if w == 2:
        return UInt32(a.i5)
    return UInt32(a.i6)


@always_inline
def op_agm_init_uniform(t: Int, a: Args):
    """p0[t] = f0 * (2 u - 1), u = (word >> 8) / 2^24, word = Philox4x32-10
    word 0 at counter (i2 + t, 0, AGM_INIT_STREAM, 0) under the 64-bit seed
    (16-bit words i3..i6). i2 is the element's index in the flat parameter
    vector, so every parameter's draw depends on the seed and its position
    alone, never on the launch shape or the vendor. 2 u - 1 is exact in
    float32 (a 24-bit integer times 2^-24); the one rounding is the product
    with the bound. Thread t = element t."""
    var key = SIMD[DType.uint32, 2](
        agm_seed_word(a, 0) | (agm_seed_word(a, 1) << 16),
        agm_seed_word(a, 2) | (agm_seed_word(a, 3) << 16),
    )
    var ctr = SIMD[DType.uint32, 4](UInt32(a.i2 + t), 0, AGM_INIT_STREAM, 0)
    var word = philox4x32_10(ctr, key)[0]
    var k = Int(word >> 8)
    var centred = Float32(2 * k - 16777216) * Float32(5.9604644775390625e-08)
    st(a.p0, t, mul(centred, a.f0))


@always_inline
def agm_first_max(p: FP, base: Int, count: Int, stride: Int) -> Int:
    """The one argmax body of this family: the position k < count of the largest of p[base + k * stride], first
    max wins (strict >, from k = 0), so ties keep the lowest position and a NaN never replaces. O(count)."""
    var best = ld(p, base)
    var at = 0
    for k in range(1, count):
        var v = ld(p, base + k * stride)
        if v > best:
            best = v
            at = k
    return at


@always_inline
def op_agm_row_argmax(t: Int, a: Args):
    """p1[t] = the column of row t's largest score in p0 (rows of i0
    columns) as a float32 code: first max wins (strict >, from column 0),
    so ties keep the lowest column and a NaN never replaces. Thread t =
    row t, O(cols) each."""
    var cols = a.i0
    st(a.p1, t, Float32(agm_first_max(a.p0, t * cols, cols, 1)))


@always_inline
def op_agm_seg_argmax(t: Int, a: Args):
    """p1[t] = the int32 label of pixel t (sample n = t // i1, pixel s = t % i1) of (n, i0 channels, i1 pixels)
    logits in p0: the channel of its largest logit, by the row argmax's body (first max wins, ties keep the lowest
    channel). Stored as the int32 bit pattern (not through `st`, whose flush to zero would erase small patterns),
    so the host buffer is int32 labels. Thread t = pixel t of the batch, O(channels) each."""
    var pixels = a.i1
    var n = t // pixels
    var at = agm_first_max(a.p0, n * a.i0 * pixels + (t - n * pixels), a.i0, pixels)
    a.p1.unsafe_store(t, bitcast[DType.float32](Int32(at)))


@always_inline
def op_agm_threshold(t: Int, a: Args):
    """p1[t] = 1.0 when p0[t] > f0 else 0.0 (a NaN takes 0). Thread t =
    element t."""
    var v = Float32(0)
    if ld(a.p0, t) > a.f0:
        v = Float32(1)
    st(a.p1, t, v)


@always_inline
def op_agm_round_half(t: Int, a: Args):
    """p1[t] = p0[t] rounded to the nearest binary16 value, ties to even, held in float32 (lane fp16-infer-1).
    Integer statements only (core/half_round.mojo half_round_bits): the words go through as bit patterns, never
    through `ld` / `st` (whose flush to zero is never needed: every half is a normal float32 or a zero), so the
    host and every GPU write the same words. Thread t = element t; p1 may be p0 (in place)."""
    var w = bitcast[DType.uint32](a.p0.unsafe_load(t))
    a.p1.unsafe_store(t, bitcast[DType.float32](half_round_bits(w)))


@always_inline
def op_agm_next_token(t: Int, a: Args):
    """p1[t] = the int32 id of the largest logit of row t at its position: rows of i0 positions by i1 vocabulary
    logits in p0 ((length, vocab) row-major a row, lm_head's output); the position is the row's last (i2 == 0) or
    p2[t] - 1 (i2 != 0: p2 holds N float32 lengths from 1 to i0, admitted on the host). The row argmax's body
    (agm_first_max: first max wins, so ties keep the lowest id and a NaN never replaces), stored as the int32 bit
    pattern as op_agm_seg_argmax stores it, so the host buffer is int32 ids. Thread t = row t, O(vocab) each."""
    var pos = a.i0 - 1
    if a.i2 != 0:
        pos = Int(ld(a.p2, t)) - 1
    var at = agm_first_max(a.p0, (t * a.i0 + pos) * a.i1, a.i1, 1)
    a.p1.unsafe_store(t, bitcast[DType.float32](Int32(at)))


@always_inline
def apply_model_ops[OP: Int](t: Int, a: Args):
    comptime if OP == OP_AGM_INIT_UNIFORM:
        op_agm_init_uniform(t, a)
    elif OP == OP_AGM_ROW_ARGMAX:
        op_agm_row_argmax(t, a)
    elif OP == OP_AGM_THRESHOLD:
        op_agm_threshold(t, a)
    elif OP == OP_AGM_LENGTH_INVALID:
        st(a.p1, t, Float32(0 if recurrent_length_valid(ld(a.p0, t), a.i0) else 1))
    elif OP == OP_AGM_PAD_MASK or OP == OP_AGM_PAD_MASK_BT:
        var outer = t // a.i0
        var inner = t % a.i0
        var step = outer if OP == OP_AGM_PAD_MASK else inner
        var row = inner if OP == OP_AGM_PAD_MASK else outer
        st(a.p1, t, Float32(1 if recurrent_step_padded(step, ld(a.p0, row)) else 0))
    elif OP == OP_AGM_SEG_ARGMAX:
        op_agm_seg_argmax(t, a)
    elif OP == OP_AGM_ROUND_HALF:
        op_agm_round_half(t, a)
    elif OP == OP_AGM_NEXT_TOKEN:
        op_agm_next_token(t, a)
