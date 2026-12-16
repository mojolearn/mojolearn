# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
# lane onnx-ops-5 (2026-11-29): the result as float values (the importer's form for a block other nodes read), and
# the parallel suppression (THE BITMASK FORM, below)
comptime OP_NMS_WRITE_F = 7463
comptime OP_NMS_EXTENTS = 7464
comptime OP_NMS_MASK = 7465
comptime OP_NMS_SCAN = 7466
comptime OP_NMS_FIRST = 7460
comptime OP_NMS_LAST = 7469

#: Words of one selected box's cached extents in the sweep's scratch: x_min, x_max, y_min, y_max, area.
comptime NMS_EXT_WORDS = 5
#: Boxes per word of a suppression mask row (lane onnx-ops-5).
comptime NMS_MASK_BITS = 32

# THE BITMASK FORM (lane onnx-ops-5, the standard parallel NMS): for each line (b, c) and each pair of positions
# r < j of the line's score order, bit j of row r says that the box at position j is suppressed by the box at
# position r (nms_suppress(candidate j, kept r), the sweep's own test with the same operands in the same order).
# Every pair of every line is tested at once: one thread per (line, r, word) writes one 32-bit word of row r
# (OP_NMS_MASK), from the extents of every box computed once (OP_NMS_EXTENTS, one thread per (b, box)). Then one
# thread per line scans its order once, in order (OP_NMS_SCAN): a position whose bit is set in the OR of the kept
# rows is skipped, else it is kept and its row is OR-ed in. A box is kept exactly when no box kept before it in the
# order suppresses it: the sweep's greedy rule, so the same boxes in the same order, the same words.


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
def _nms_st_out[FLOAT: Bool](p: FP, i: Int, v: Int):
    """Word i of the result holds integer v: an int32 word, or (lane onnx-ops-5, FLOAT) the float value v (exact:
    every value here is below 2^24 in magnitude)."""
    comptime if FLOAT:
        p.unsafe_store(i, Float32(v))
    else:
        _nms_st_i(p, i, v)


@always_inline
def op_nms_write[FLOAT: Bool](t: Int, a: Args):
    """Row t of the (R, 3) result (int32 words; float values when FLOAT, code OP_NMS_WRITE_F): slot t = (line, s)
    of the per-line blocks writes its kept box [b, c, box] at row offs[line] + s when s < count[line] (offs the
    exclusive scan of the counts: ONNX's row order, batch then class then score order), and row t is [-1, -1, -1]
    when t >= the total. Every row is written once: the kept rows are 0 .. total - 1 and the padding rows the rest.
    R = B C rows (rows >= 1), or 1 with rows = 0 (no box selected: one padding row). p0 sel, p1 counts, p2 offs
    (float values), p3 the result; i0 rows, i1 C, i2 B C."""
    var rows = a.i0
    var total = 0
    if rows > 0:
        var last = a.i2 - 1
        total = Int(a.p2.unsafe_load(last)) + Int(a.p1.unsafe_load(last))
        var line = t // rows
        var s = t - line * rows
        if s < Int(a.p1.unsafe_load(line)):
            var row = Int(a.p2.unsafe_load(line)) + s
            _nms_st_out[FLOAT](a.p3, row * 3, line // a.i1)
            _nms_st_out[FLOAT](a.p3, row * 3 + 1, line - (line // a.i1) * a.i1)
            _nms_st_out[FLOAT](a.p3, row * 3 + 2, _nms_ld_i(a.p0, t))
    if t >= total:
        _nms_st_out[FLOAT](a.p3, t * 3, -1)
        _nms_st_out[FLOAT](a.p3, t * 3 + 1, -1)
        _nms_st_out[FLOAT](a.p3, t * 3 + 2, -1)


@always_inline
def _nms_ld_u(p: FP, i: Int) -> UInt32:
    return bitcast[DType.uint32](p.unsafe_load(i))


@always_inline
def _nms_st_u(p: FP, i: Int, v: UInt32):
    p.unsafe_store(i, bitcast[DType.float32](v))


@always_inline
def op_nms_extents(t: Int, a: Args):
    """Box t = (b, box) of boxes (B, N, 4): its (x_min, x_max, y_min, y_max) and area, the sweep's nms_extents and
    nms_area, once for every line that ranks it. p0 boxes, p1 ext (B N, NMS_EXT_WORDS); i0 center_point_box."""
    var e = nms_extents(a.p0, t * 4, a.i0)
    var xw = t * NMS_EXT_WORDS
    a.p1.unsafe_store(xw, e[0])
    a.p1.unsafe_store(xw + 1, e[1])
    a.p1.unsafe_store(xw + 2, e[2])
    a.p1.unsafe_store(xw + 3, e[3])
    a.p1.unsafe_store(xw + 4, nms_area(e))


@always_inline
def _nms_ext_at(ext: FP, box: Int) -> SIMD[DType.float32, 4]:
    var xb = box * NMS_EXT_WORDS
    return SIMD[DType.float32, 4](ext.unsafe_load(xb), ext.unsafe_load(xb + 1), ext.unsafe_load(xb + 2),
                                  ext.unsafe_load(xb + 3))


@always_inline
def op_nms_mask(t: Int, a: Args):
    """Word w of mask row r of line l (t = (l N + r) W + w, W = ceil(N / 32)): bit k is set when position
    j = 32 w + k of the line's order comes after r and nms_suppress(the box at j, the box at r) holds (the sweep's
    test, candidate first). Every word is written. p0 order (B C, N int32 words), p1 ext (B N, NMS_EXT_WORDS), p2
    the mask (B C N, W words); i0 N, i1 C, i2 W; f0 iou_threshold."""
    var n = a.i0
    var words = a.i2
    var row = t // words
    var w = t - row * words
    var line = row // n
    var r = row - line * n
    var b = line // a.i1
    var order = line * n
    var bits = UInt32(0)
    var j0 = w * NMS_MASK_BITS
    if j0 + NMS_MASK_BITS > r + 1:  # a word wholly at or before r holds no bit
        var kept = b * n + _nms_ld_i(a.p0, order + r)
        var ek = _nms_ext_at(a.p1, kept)
        var ak = a.p1.unsafe_load(kept * NMS_EXT_WORDS + 4)
        for k in range(NMS_MASK_BITS):
            var j = j0 + k
            if j > r and j < n:
                var cand = b * n + _nms_ld_i(a.p0, order + j)
                if nms_suppress(_nms_ext_at(a.p1, cand), a.p1.unsafe_load(cand * NMS_EXT_WORDS + 4), ek, ak, a.f0):
                    bits |= UInt32(1) << UInt32(k)
    _nms_st_u(a.p2, t, bits)


@always_inline
def op_nms_scan(t: Int, a: Args):
    """The selection of line t = (b, c) from its mask (the bitmask form): the positions of the line's score order in
    order; with a score threshold a NaN score is skipped and the first score not above it ends the line (the
    sweep's tests, in its order); a position whose bit is set in `removed` (the OR of the kept positions' rows) is
    skipped; otherwise its box is kept and its row OR-ed into `removed`, until `rows` are kept. Serial within the
    line by definition (each decision reads the earlier ones); every pairwise test was made by OP_NMS_MASK, so the
    chain only reads words. p0 order, p1 scores (B, C, N), p2 the mask, p3 sel (B C, rows int32 words), p4 the
    counts (float values), p5 removed (B C, W words, written here); i0 N, i1 W, i2 rows (>= 1), i4 1 when a
    score threshold is given; f1 score_threshold."""
    var n = a.i0
    var words = a.i1
    var rows = a.i2
    var line = t * n
    var rm = t * words
    for w in range(words):
        _nms_st_u(a.p5, rm + w, UInt32(0))
    var count = 0
    var r = 0
    while r < n and count < rows:  # the line's chain (serial by definition): reads only
        var i = _nms_ld_i(a.p0, line + r)
        if a.i4 != 0:
            var s = ftz(a.p1.unsafe_load(line + i))
            if s != s:
                r += 1
                continue
            if not (s > a.f1):
                break
        var hit = (_nms_ld_u(a.p5, rm + r // NMS_MASK_BITS) >> UInt32(r % NMS_MASK_BITS)) & UInt32(1)
        if hit == UInt32(0):
            _nms_st_i(a.p3, t * rows + count, i)
            count += 1
            var mrow = (line + r) * words
            for w in range(r // NMS_MASK_BITS, words):
                _nms_st_u(a.p5, rm + w, _nms_ld_u(a.p5, rm + w) | _nms_ld_u(a.p2, mrow + w))
        r += 1
    a.p4.unsafe_store(t, Float32(count))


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
        op_nms_write[False](t, a)
    elif OP == OP_NMS_COUNT:
        op_nms_count(t, a)
    # lane onnx-ops-5 (after the older codes)
    elif OP == OP_NMS_WRITE_F:
        op_nms_write[True](t, a)
    elif OP == OP_NMS_EXTENTS:
        op_nms_extents(t, a)
    elif OP == OP_NMS_MASK:
        op_nms_mask(t, a)
    elif OP == OP_NMS_SCAN:
        op_nms_scan(t, a)
