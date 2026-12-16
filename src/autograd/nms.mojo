# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# NON-MAXIMUM SUPPRESSION ON THE TAPE (lane onnx-ops-4, 2026-11-29): ONNX NonMaxSuppression in a fixed shape.
#
# Session codes (autograd/ops_api.mojo, tested after every older code; bindings/mojolearn/ops.py
# Session.non_max_suppression, the ONNX importer's NonMaxSuppression node):
#   250 [boxes (B, N, 4), scores (B, C, N)], ints [max_output_boxes_per_class, center_point_box, 1 when a
#       score_threshold is given], floats [iou_threshold, score_threshold]: the selected indices, an (R, 3) tensor
#       of int32 words, R = B C min(max_output_boxes_per_class, N) (at least 1)
#   251 [selected indices]: their count, a (1,) tensor of int32 words
#
# OUR FIXED-SHAPE FORM. ONNX returns a (num_selected, 3) int64 tensor whose length depends on the data. A captured
# program holds static shapes, so the result here has R rows: the selected [batch, class, box] rows LEAD, in
# ONNX's order (batch, then class, then descending score with ties to the lower box index) and are the same rows
# ONNX returns; every row after them is [-1, -1, -1]. A line (b, c) can keep at most min(max_output, N) boxes, so
# R is the most rows ONNX could return. max_output_boxes_per_class 0 (ONNX: nothing selected) gives one padding
# row and a count of 0.
#
# THE ORDER (the same words on the host and every vendor): each line's boxes are put in score order by
# session-ops-extra's top-k over the whole box axis (sox_topk_indices: the order key pack, the embedding's bitonic
# network over every line at once, ties to the lowest index; -0.0 and +0.0 one key; a NaN first). Then the
# suppression (lane onnx-ops-5: autograd/nms_ops.mojo THE BITMASK FORM): every box's extents once, every pairwise
# IoU test of every line in parallel into a mask (one thread per 32 pairs), and one thread per line (b, c) scans
# its order reading mask words only (OP_NMS_SCAN; the greedy chain is serial by definition, its tests are not).
# A problem whose mask would exceed _NMS_MASK_MAX_WORDS keeps the per-line sweep (OP_NMS_SWEEP, which tests each
# candidate against the boxes kept so far); both keep the same boxes in the same order. The counts' exclusive scan
# (the import family's blocked scan, exact on integers below 2^24) gives each line its first row, and one thread
# per row writes the result (OP_NMS_WRITE; OP_NMS_WRITE_F for float values, the importer's form for a block that
# other nodes read).
#
# LAUNCHES: the top-k (1 + log2(Np)(log2(Np) + 1) / 2 + 1, Np the padded box axis), 3 for the bitmask form (1 for
# the sweep), the scan (1 for at most one leaf of lines), 1 write; the count 1. Nothing is launched per box, per
# line or per class. No gradient (the result holds integers).
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, dummy_ptr
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape
from autograd.session_ops_extra import sox_topk_indices
from autograd.import_api import _scan_into, _scan_scratch
from autograd.nms_ops import OP_NMS_SWEEP, OP_NMS_WRITE, OP_NMS_COUNT, NMS_EXT_WORDS
# lane onnx-ops-5: the float-value result and the parallel suppression (autograd/nms_ops.mojo THE BITMASK FORM)
from autograd.nms_ops import OP_NMS_WRITE_F, OP_NMS_EXTENTS, OP_NMS_MASK, OP_NMS_SCAN, NMS_MASK_BITS

comptime OPS_NMS = 250
comptime OPS_NMS_COUNT = 251

# R and every line count are exact float values below 2^24 (the scan sums them), and every Args integer stays in
# the device executor's Int32 range.
comptime _NMS_MAX_ROWS = 1 << 24
# lane onnx-ops-5: the largest suppression mask the bitmask form builds (B C N ceil(N / 32) words, 256 MiB of tape
# storage). A larger problem (for example 80 classes of 20000 boxes) keeps the per-line sweep, whose scratch is
# B C rows words: the same selection, a memory bound rather than a size target.
comptime _NMS_MASK_MAX_WORDS = 1 << 26


def nms_rows(boxes: Int, max_output: Int) -> Int:
    """Rows of a line's block: min(max_output_boxes_per_class, number of boxes), 0 when max_output <= 0."""
    if max_output <= 0:
        return 0
    return max_output if max_output < boxes else boxes


def nms_select[E: Exec](
    mut tape: Tape, mut ex: E, boxes: Tensor, scores: Tensor, max_output: Int, iou_threshold: Float32,
    score_threshold: Float32, has_score_threshold: Bool, center_point_box: Int, as_float: Bool = False,
    sweep: Bool = False,
) raises -> Tensor:
    """ONNX NonMaxSuppression's selected indices in our fixed-shape form (this module's header): an (R, 3) tensor
    of int32 words [batch, class, box] (float values when `as_float`, lane onnx-ops-5), the selected rows first in
    ONNX's order, then [-1, -1, -1] rows. `sweep` (the native check's only use) takes the per-line sweep at any
    size, so the check can compare the two forms word for word."""
    var bs = tape.shape_of(boxes)
    var ss = tape.shape_of(scores)
    if bs.ndim != 3 or bs.d[2] != 4:
        raise Error("ValueError: non_max_suppression: boxes must have the shape (num_batches, num_boxes, 4)")
    if ss.ndim != 3 or ss.d[0] != bs.d[0] or ss.d[2] != bs.d[1]:
        raise Error("ValueError: non_max_suppression: scores must have the shape (num_batches, num_classes, "
                    + "num_boxes) with the boxes' num_batches and num_boxes")
    if center_point_box != 0 and center_point_box != 1:
        raise Error("ValueError: non_max_suppression: center_point_box must be 0 or 1, got "
                    + String(center_point_box))
    if max_output < 0:
        raise Error("ValueError: non_max_suppression: max_output_boxes_per_class must be >= 0, got "
                    + String(max_output))
    var B = bs.d[0]
    var N = bs.d[1]
    var C = ss.d[1]
    var lines = B * C
    var rows = nms_rows(N, max_output)
    if lines >= _NMS_MAX_ROWS or lines * rows >= _NMS_MAX_ROWS:
        raise Error("ValueError: non_max_suppression: num_batches * num_classes * min(max_output_boxes_per_class, "
                    + "num_boxes) must be below 2^24")
    var R = lines * rows if rows > 0 else 1
    var out = tape.reserve(ex, R * 3)
    var w = Args()
    w.p3 = out
    w.i0 = rows
    w.i1 = C
    w.i2 = lines
    if rows == 0:
        # ONNX selects nothing: one padding row
        w.p0 = dummy_ptr()
        w.p1 = dummy_ptr()
        w.p2 = dummy_ptr()
        if as_float:
            ex.launch[OP_NMS_WRITE_F](w, 1)
        else:
            ex.launch[OP_NMS_WRITE](w, 1)
        return tape.variable_nd(ex, out, ShapeN.matrix(1, 3), False)
    var order = sox_topk_indices(tape, ex, scores, N, 2, True)
    var sel = tape.reserve(ex, lines * rows)
    var counts = tape.reserve(ex, lines)
    var W = (N + NMS_MASK_BITS - 1) // NMS_MASK_BITS
    if not sweep and lines * N * W <= _NMS_MASK_MAX_WORDS:
        # lane onnx-ops-5, THE BITMASK FORM (autograd/nms_ops.mojo): every box's extents once (B N threads), every
        # pairwise test of every line at once (B C N W threads, one mask word each), then one thread per line
        # scans its order reading words only. The same kept boxes in the same order as the sweep.
        var ext = tape.reserve(ex, B * N * NMS_EXT_WORDS)
        var e = Args()
        e.p0 = tape.value_of(ex, boxes)
        e.p1 = ext
        e.i0 = center_point_box
        ex.launch[OP_NMS_EXTENTS](e, B * N)
        var mask = tape.reserve(ex, lines * N * W)
        var m = Args()
        m.p0 = tape.value_of(ex, order)
        m.p1 = ext
        m.p2 = mask
        m.i0 = N
        m.i1 = C
        m.i2 = W
        m.f0 = iou_threshold
        ex.launch[OP_NMS_MASK](m, lines * N * W)
        var removed = tape.reserve(ex, lines * W)
        var q = Args()
        q.p0 = tape.value_of(ex, order)
        q.p1 = tape.value_of(ex, scores)
        q.p2 = mask
        q.p3 = sel
        q.p4 = counts
        q.p5 = removed
        q.i0 = N
        q.i1 = W
        q.i2 = rows
        q.i4 = 1 if has_score_threshold else 0
        q.f1 = score_threshold
        ex.launch[OP_NMS_SCAN](q, lines)
    else:
        # the per-line sweep (one thread per line tests each candidate against the boxes it kept): a mask above
        # _NMS_MASK_MAX_WORDS would not fit the tape's storage
        var ext = tape.reserve(ex, lines * rows * NMS_EXT_WORDS)
        var s = Args()
        s.p0 = tape.value_of(ex, boxes)
        s.p1 = tape.value_of(ex, scores)
        s.p2 = tape.value_of(ex, order)
        s.p3 = sel
        s.p4 = counts
        s.p5 = ext
        s.i0 = N
        s.i1 = C
        s.i2 = rows
        s.i3 = center_point_box
        s.i4 = 1 if has_score_threshold else 0
        s.f0 = iou_threshold
        s.f1 = score_threshold
        ex.launch[OP_NMS_SWEEP](s, lines)
    # each line's first row: the exclusive scan of the counts (exact: integers below 2^24)
    var offs = tape.reserve(ex, lines)
    var sw = _scan_scratch(1, lines, 1)
    var scratch = tape.reserve(ex, sw) if sw > 0 else dummy_ptr()
    _scan_into(ex, counts, offs, scratch, 1, lines, 1, 0, 1)
    w.p0 = sel
    w.p1 = counts
    w.p2 = offs
    if as_float:
        ex.launch[OP_NMS_WRITE_F](w, R)
    else:
        ex.launch[OP_NMS_WRITE](w, R)
    return tape.variable_nd(ex, out, ShapeN.matrix(R, 3), False)


def nms_count[E: Exec](mut tape: Tape, mut ex: E, selected: Tensor) raises -> Tensor:
    """The number of selected rows of a non_max_suppression result (its leading rows whose first word is not -1):
    a (1,) tensor of one int32 word."""
    var s = tape.shape_of(selected)
    if s.ndim != 2 or s.d[1] != 3:
        raise Error("ValueError: non_max_suppression count: the selected indices must have the shape (rows, 3)")
    var R = s.d[0]
    var out = tape.reserve(ex, 1)
    var a = Args()
    a.p0 = tape.value_of(ex, selected)
    a.p1 = out
    a.i0 = R
    ex.launch[OP_NMS_COUNT](a, R)
    var dims: List[Int] = [1]
    return tape.variable_nd(ex, out, rn_shape(dims, "non_max_suppression"), False)
