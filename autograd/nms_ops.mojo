# SPDX-License-Identifier: Apache-2.0
# THE KERNEL BODIES OF NON-MAXIMUM SUPPRESSION (lane onnx-ops-4, 2026-11-29).
#
# One `@always_inline` body per code, shared by HostExec and DeviceExec through sequence/dispatch.mojo, so the host
# column and every GPU run the same words. Codes OP_NMS_FIRST..OP_NMS_LAST (7460..7469). The driver is
# autograd/nms.mojo (nms_select, nms_count); the order of the boxes is session-ops-extra's top-k over the whole box
# axis (ties to the lower box index).
#
# THE ARITHMETIC (ONNX's reference, onnx/reference/ops/op_non_max_suppression.py suppress_by_iou, in float32): a
# box's extents are (x_min, x_max, y_min, y_max): with center_point_box 0 the corners [y1, x1, y2, x2] in either
# diagonal order (max_min), with 1 [x_center, y_center, width, height] and the half sizes ftz(w * 0.5). Two boxes'
# intersection is empty unless x_max > x_min and y_max > y_min on both clipped axes; area = ftz(dx * dy) with the
# product pinned against contraction; union = ftz(ftz(area1 + area2) - inter); iou = identical_div(inter, union);
# the later box is suppressed when iou > iou_threshold. Every intermediate is flushed (ftz), as every identical
# kernel does: the same words on the host and every vendor.
#
# Ids and counts: box indices and the block's rows are int32 words (bit patterns, read with bitcast, never ld);
# the per-line counts are float values (exact integers below 2^24) so the import family's scan sums them.
from std.memory import bitcast
from sequence.ops import FP, Args
from checks.numerics import ftz, identical_div, identical_mul

comptime OP_NMS_SWEEP = 7460
comptime OP_NMS_WRITE = 7461
comptime OP_NMS_COUNT = 7462
comptime OP_NMS_FIRST = 7460
comptime OP_NMS_LAST = 7469

#: Words of one selected box's cached extents in the sweep's scratch: x_min, x_max, y_min, y_max, area.
comptime NMS_EXT_WORDS = 5


@always_inline
def _nms_ld_i(p: FP, i: Int) -> Int:
    return Int(bitcast[DType.int32](p.unsafe_load(i)))


@always_inline
def _nms_st_i(p: FP, i: Int, v: Int):
    p.unsafe_store(i, bitcast[DType.float32](Int32(v)))


@always_inline
def _nms_lo(a: Float32, b: Float32) -> Float32:
    """max_min's low side: rhs when lhs >= rhs, else lhs."""
    return b if a >= b else a


@always_inline
def _nms_hi(a: Float32, b: Float32) -> Float32:
    """max_min's high side: lhs when lhs >= rhs, else rhs."""
    return a if a >= b else b


@always_inline
def _nms_max(a: Float32, b: Float32) -> Float32:
    """Python's max(a, b): b only when b > a."""
    return b if b > a else a


@always_inline
def _nms_min(a: Float32, b: Float32) -> Float32:
    """Python's min(a, b): b only when b < a."""
    return b if b < a else a


@always_inline
def nms_extents(boxes: FP, base: Int, center: Int) -> SIMD[DType.float32, 4]:
    """(x_min, x_max, y_min, y_max) of the box whose four words start at boxes[base]."""
    var b0 = ftz(boxes.unsafe_load(base))
    var b1 = ftz(boxes.unsafe_load(base + 1))
    var b2 = ftz(boxes.unsafe_load(base + 2))
    var b3 = ftz(boxes.unsafe_load(base + 3))
    if center == 0:
        # [y1, x1, y2, x2]
        return SIMD[DType.float32, 4](_nms_lo(b1, b3), _nms_hi(b1, b3), _nms_lo(b0, b2), _nms_hi(b0, b2))
    # [x_center, y_center, width, height]
    var hw = ftz(identical_mul(b2, Float32(0.5)))
    var hh = ftz(identical_mul(b3, Float32(0.5)))
    return SIMD[DType.float32, 4](ftz(b0 - hw), ftz(b0 + hw), ftz(b1 - hh), ftz(b1 + hh))


@always_inline
def nms_area(e: SIMD[DType.float32, 4]) -> Float32:
    return ftz(identical_mul(ftz(e[1] - e[0]), ftz(e[3] - e[2])))


@always_inline
def nms_suppress(e1: SIMD[DType.float32, 4], area1: Float32, e2: SIMD[DType.float32, 4], area2: Float32,
                 iou_threshold: Float32) -> Bool:
    """suppress_by_iou of the reference, its tests in its order: True when the IoU of the two boxes exceeds the
    threshold."""
    var ix_min = _nms_max(e1[0], e2[0])
    var ix_max = _nms_min(e1[1], e2[1])
    if ix_max <= ix_min:
        return False
    var iy_min = _nms_max(e1[2], e2[2])
    var iy_max = _nms_min(e1[3], e2[3])
    if iy_max <= iy_min:
        return False
    var inter = ftz(identical_mul(ftz(ix_max - ix_min), ftz(iy_max - iy_min)))
    if inter <= Float32(0.0):
        return False
    var uni = ftz(ftz(area1 + area2) - inter)
    if area1 <= Float32(0.0) or area2 <= Float32(0.0) or uni <= Float32(0.0):
        return False
    return ftz(identical_div(inter, uni)) > iou_threshold


@always_inline
def op_nms_sweep(t: Int, a: Args):
    """The greedy selection of line t = (b, c) (batch b, class c): the boxes in the line's score order (order: the
    top-k of scores over the whole box axis, descending, ties to the lower index), each kept unless its IoU with a
    box kept before it exceeds the threshold, until `rows` are kept or the order ends. With a score threshold, a box
    whose score is not above it is never kept (the order is descending, so the first such number ends the line; a
    NaN score, which the order puts first, is skipped). The chain is serial within a line by its definition (each
    decision reads the earlier ones); the lines run in parallel, one thread each. The kept boxes' extents and areas
    are cached in `ext`, so each is computed once.
    p0 boxes (B, N, 4), p1 scores (B, C, N), p2 order (B C, N int32 words), p3 sel (B C, rows int32 words), p4 the
    counts (B C float values), p5 ext (B C, rows, NMS_EXT_WORDS); i0 N, i1 C, i2 rows (min(max_output, N), >= 1),
    i3 center_point_box, i4 1 when a score threshold is given; f0 iou_threshold, f1 score_threshold."""
    var n = a.i0
    var rows = a.i2
    var center = a.i3
    var b = t // a.i1
    var line_scores = t * n
    var line_sel = t * rows
    var count = 0
    var r = 0
    while r < n and count < rows:  # the line's greedy chain (serial by definition)
        var i = _nms_ld_i(a.p2, line_scores + r)
        r += 1
        if a.i4 != 0:
            var s = ftz(a.p1.unsafe_load(line_scores + i))
            if s != s:
                continue
            if not (s > a.f1):
                break
        var e = nms_extents(a.p0, (b * n + i) * 4, center)
        var area = nms_area(e)
        var keep = True
        for q in range(count):
            var xb = (line_sel + q) * NMS_EXT_WORDS
            var ek = SIMD[DType.float32, 4](a.p5.unsafe_load(xb), a.p5.unsafe_load(xb + 1), a.p5.unsafe_load(xb + 2),
                                            a.p5.unsafe_load(xb + 3))
            if nms_suppress(e, area, ek, a.p5.unsafe_load(xb + 4), a.f0):
                keep = False
                break
        if keep:
            _nms_st_i(a.p3, line_sel + count, i)
            var xw = (line_sel + count) * NMS_EXT_WORDS
            a.p5.unsafe_store(xw, e[0])
            a.p5.unsafe_store(xw + 1, e[1])
            a.p5.unsafe_store(xw + 2, e[2])
            a.p5.unsafe_store(xw + 3, e[3])
            a.p5.unsafe_store(xw + 4, area)
            count += 1
    a.p4.unsafe_store(t, Float32(count))


@always_inline
def op_nms_write(t: Int, a: Args):
    """Row t of the (R, 3) result (int32 words): slot t = (line, s) of the per-line blocks writes its kept box
    [b, c, box] at row offs[line] + s when s < count[line] (offs the exclusive scan of the counts: ONNX's row order,
    batch then class then score order), and row t is [-1, -1, -1] when t >= the total. Every row is written once:
    the kept rows are 0 .. total - 1 and the padding rows the rest. R = B C rows (rows >= 1), or 1 with rows = 0
    (no box selected: one padding row). p0 sel, p1 counts, p2 offs (float values), p3 the result; i0 rows,
    i1 C, i2 B C."""
    var rows = a.i0
    var total = 0
    if rows > 0:
        var last = a.i2 - 1
        total = Int(a.p2.unsafe_load(last)) + Int(a.p1.unsafe_load(last))
        var line = t // rows
        var s = t - line * rows
        if s < Int(a.p1.unsafe_load(line)):
            var row = Int(a.p2.unsafe_load(line)) + s
            _nms_st_i(a.p3, row * 3, line // a.i1)
            _nms_st_i(a.p3, row * 3 + 1, line - (line // a.i1) * a.i1)
            _nms_st_i(a.p3, row * 3 + 2, _nms_ld_i(a.p0, t))
    if t >= total:
        _nms_st_i(a.p3, t * 3, -1)
        _nms_st_i(a.p3, t * 3 + 1, -1)
        _nms_st_i(a.p3, t * 3 + 2, -1)


@always_inline
def op_nms_count(t: Int, a: Args):
    """The number of selected rows of an (R, 3) result: its kept rows lead (first word >= 0), the padding follows
    (-1). Row t writes t + 1 when it is kept and the next row is padding or absent; row 0 writes 0 when it is
    padding. Exactly one row writes. p0 the result (int32 words), p1 the count (one int32 word); i0 R."""
    var kept = _nms_ld_i(a.p0, t * 3) >= 0
    if kept:
        if t + 1 == a.i0 or _nms_ld_i(a.p0, (t + 1) * 3) < 0:
            _nms_st_i(a.p1, 0, t + 1)
    elif t == 0:
        _nms_st_i(a.p1, 0, 0)


@always_inline
def apply_nms[OP: Int](t: Int, a: Args):
    comptime if OP == OP_NMS_SWEEP:
        op_nms_sweep(t, a)
    elif OP == OP_NMS_WRITE:
        op_nms_write(t, a)
    elif OP == OP_NMS_COUNT:
        op_nms_count(t, a)
