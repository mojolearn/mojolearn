# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITS' ARRAYS WHERE THEY LIE (lane w1178): what a causal fit whose X, outcome or weights lie in hand-off slots needs
beside the family's other requests, whose every array may be a slot's word (core/fold_x_word.mojo): the treatment's arms as the
integers a classifier's fit reads, an S-learner's design, the sample weights scaled to sum to n, and `answer_down`, an answer's
end on the host or in its slot. One row a thread; the counts by blocks of rows, then one thread over the blocks.

No module state (the context is causal/device.mojo's: the session's, on whose queue the slots live)."""
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext
from core.array_copy_device import array_down
from core.d64_words import ddiv, deq, dfrom_f32, dfrom_int, dmul
from core.device_lent import handed_answer, handed_words, is_lent_word
from core.launch_words import launch_tid as _tid
from causal.bodies import WP64, WPF, WPI
from causal.device_fold import CF_TPB, cf_grid, dev_sums
from causal.request import WordReader

comptime WPN = MutPointer[Int32, MutAnyOrigin]
#: the rows one thread counts
comptime _BLOCK = 1024


def answer_down[dt: DType, //](ctx: DeviceContext, buf: DeviceBuffer[dt], offset: Int, n: Int, addr: Int, first: Int = 0) raises:
    """core/array_copy_device.mojo `array_down` into the answer at `addr` from its element `first` on, or where `addr` names a
    slot one copy on the device into it; waits."""
    if n <= 0:
        return
    if not is_lent_word(addr):
        array_down(ctx, buf, offset, n, addr + first * size_of[Scalar[dt]]())
        return
    var there = handed_answer[dt](ctx, addr, first + n)
    ctx.enqueue_copy(dst_buf=there.create_sub_buffer[dt](first, n), src_buf=buf.create_sub_buffer[dt](offset, n))
    ctx.synchronize()
    _ = there^


def k_arm_codes(t: WP64, n: Int32, arms: Int32, codes: WPN):
    """Row i's arm as an integer: the a below `arms` that t[i] equals, -1 for any other number."""
    var i = _tid()
    if i >= Int(n):
        return
    var code = -1
    for a in range(Int(arms)):  # the arms
        if deq(t[unsafe_offset=i], dfrom_int(a)):
            code = a
    codes[unsafe_offset=i] = Int32(code)


def k_arm_part(codes: WPN, n: Int32, blocks: Int32, parts: WPI):
    """A block's rows of no arm, and its rows of arm 1."""
    var b = _tid()
    if b >= Int(blocks):
        return
    var stray = 0
    var treated = 0
    for i in range(b * _BLOCK, min((b + 1) * _BLOCK, Int(n))):
        if codes[unsafe_offset=i] < Int32(0):
            stray += 1
        elif codes[unsafe_offset=i] == Int32(1):
            treated += 1
    parts[unsafe_offset=2 * b] = Int64(stray)
    parts[unsafe_offset=2 * b + 1] = Int64(treated)


def k_arm_total(parts: WPI, blocks: Int32, said: WPI):
    if _tid() != 0:
        return
    var stray = Int64(0)
    var treated = Int64(0)
    for b in range(Int(blocks)):
        stray += parts[unsafe_offset=2 * b]
        treated += parts[unsafe_offset=2 * b + 1]
    said[unsafe_offset=0] = stray
    said[unsafe_offset=1] = treated


def op_arm_codes(ctx: DeviceContext, mut r: WordReader) raises:
    """[t (n float64), n, arms, out codes (a slot of n int32), out (2 int64: the rows of no arm, the rows of arm 1)]."""
    var t_addr = r.int()
    var n = r.int()
    var arms = r.int()
    var out_codes = r.int()
    var out_said = r.int()
    var t = handed_words[DType.uint64](ctx, t_addr, n)
    var codes = handed_answer[DType.int32](ctx, out_codes, n)
    var blocks = max((n + _BLOCK - 1) // _BLOCK, 1)
    var parts = ctx.enqueue_create_buffer[DType.int64](2 * blocks)
    var said = ctx.enqueue_create_buffer[DType.int64](2)
    var p_codes = codes.unsafe_ptr()
    var p_parts = parts.unsafe_ptr()
    ctx.enqueue_function[k_arm_codes](t.unsafe_ptr(), Int32(n), Int32(arms), p_codes, grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.enqueue_function[k_arm_part](p_codes, Int32(n), Int32(blocks), p_parts, grid_dim=cf_grid(blocks), block_dim=CF_TPB)
    ctx.enqueue_function[k_arm_total](p_parts, Int32(blocks), said.unsafe_ptr(), grid_dim=1, block_dim=1)
    array_down(ctx, said, 0, 2, out_said)
    _ = t^
    _ = codes^
    _ = parts^
    _ = said^


def k_arms_design(x: WPF, codes: WP64, n: Int32, d: Int32, arms: Int32, dst: WPF):
    """Row i of an S-learner's features (causal/meta.mojo `arms_design`): its X, then 1(T = 0), .., 1(T = K - 1)."""
    var i = _tid()
    if i >= Int(n):
        return
    var width = Int(d) + Int(arms)
    for j in range(Int(d)):
        dst[unsafe_offset=i * width + j] = x[unsafe_offset=i * Int(d) + j]
    for a in range(Int(arms)):
        dst[unsafe_offset=i * width + Int(d) + a] = Float32(1.0) if deq(codes[unsafe_offset=i], dfrom_int(a)) else Float32(0.0)


def op_arms_design(ctx: DeviceContext, mut r: WordReader) raises:
    """[x (n x d float32), codes (n float64), n, d, arms, out (a slot of n x (d + arms) float32)]."""
    var x_addr = r.int()
    var c_addr = r.int()
    var n = r.int()
    var d = r.int()
    var arms = r.int()
    var dst_addr = r.int()
    var x = handed_words[DType.float32](ctx, x_addr, n * d)
    var codes = handed_words[DType.uint64](ctx, c_addr, n)
    var dst = handed_answer[DType.float32](ctx, dst_addr, n * (d + arms))
    ctx.enqueue_function[k_arms_design](x.unsafe_ptr(), codes.unsafe_ptr(), Int32(n), Int32(d), Int32(arms), dst.unsafe_ptr(),
                                        grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.synchronize()
    _ = x^
    _ = codes^
    _ = dst^


def k_widen(w: WPF, n: Int32, dst: WP64):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = dfrom_f32(w[unsafe_offset=i])


def k_scaled(wide: WP64, sum: WP64, n: Int32, dst: WP64):
    """Row i's weight times n over their sum, one pinned product (causal/common.mojo `scale64`)."""
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = dmul(wide[unsafe_offset=i], ddiv(dfrom_int(Int(n)), sum[unsafe_offset=0]))


def op_weights(ctx: DeviceContext, mut r: WordReader) raises:
    """[weights (n float32), n, out scaled (a slot of n float64), out their sum (float64)]: the sum is THE FIXED FOLD's; the
    scaled words of a sum that is not above 0 mean nothing."""
    var w_addr = r.int()
    var n = r.int()
    var out_scaled = r.int()
    var out_sum = r.int()
    var w = handed_words[DType.float32](ctx, w_addr, n)
    var wide = ctx.enqueue_create_buffer[DType.uint64](n)
    var sum = ctx.enqueue_create_buffer[DType.uint64](1)
    var scaled = handed_answer[DType.uint64](ctx, out_scaled, n)
    var said = List[Int64](length=8, fill=Int64(0))
    said[0] = Int64(n)
    var lens = handed_words[DType.int64](ctx, Int(said.unsafe_ptr()), 8)
    ctx.enqueue_function[k_widen](w.unsafe_ptr(), Int32(n), wide.unsafe_ptr(), grid_dim=cf_grid(n), block_dim=CF_TPB)
    dev_sums(ctx, wide, n, 1, lens, 0, n, sum, 0)
    ctx.enqueue_function[k_scaled](wide.unsafe_ptr(), sum.unsafe_ptr(), Int32(n), scaled.unsafe_ptr(), grid_dim=cf_grid(n),
                                   block_dim=CF_TPB)
    array_down(ctx, sum, 0, 1, out_sum)
    _ = len(said)
    _ = w^
    _ = wide^
    _ = sum^
    _ = scaled^
    _ = lens^


def k_mask_words(mask: MutPointer[UInt8, MutAnyOrigin], n: Int32, dst: WPN):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = Int32(Int(mask[unsafe_offset=i]))


def mask_down(ctx: DeviceContext, mut mask: DeviceBuffer[DType.uint8], n: Int, word: Int) raises:
    """The n bytes of a trimming's mask into the slot `word` names, an int32 a row; queued."""
    var dst = handed_answer[DType.int32](ctx, word, n)
    ctx.enqueue_function[k_mask_words](mask.unsafe_ptr(), Int32(n), dst.unsafe_ptr(), grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.synchronize()
    _ = dst^
