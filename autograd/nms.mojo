# SPDX-License-Identifier: Apache-2.0
# NON-MAXIMUM SUPPRESSION ON THE TAPE (lane onnx-ops-4, 2026-11-29): ONNX NonMaxSuppression in a fixed shape.
#
# Session codes (autograd/ops_api.mojo, tested after every older code; python/mojolearn/ops.py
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
# network over every line at once, ties to the lowest index; -0.0 and +0.0 one key; a NaN first). Then one thread
# per line (b, c) runs the greedy chain (autograd/nms_ops.mojo OP_NMS_SWEEP; serial within a line by its
# definition, the lines in parallel), the counts' exclusive scan (the import family's blocked scan, exact on
# integers below 2^24) gives each line its first row, and one thread per row writes the result (OP_NMS_WRITE).
#
# LAUNCHES: the top-k (1 + log2(Np)(log2(Np) + 1) / 2 + 1, Np the padded box axis), 1 sweep, the scan (1 for at
# most one leaf of lines), 1 write; the count 1. Nothing is launched per box, per line or per class. No gradient
# (the result holds integers).
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, dummy_ptr
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape
from autograd.session_ops_extra import sox_topk_indices
from autograd.import_api import _scan_into, _scan_scratch
from autograd.nms_ops import OP_NMS_SWEEP, OP_NMS_WRITE, OP_NMS_COUNT, NMS_EXT_WORDS

comptime OPS_NMS = 250
comptime OPS_NMS_COUNT = 251

# R and every line count are exact float values below 2^24 (the scan sums them), and every Args integer stays in
# the device executor's Int32 range.
comptime _NMS_MAX_ROWS = 1 << 24


def nms_rows(boxes: Int, max_output: Int) -> Int:
    """Rows of a line's block: min(max_output_boxes_per_class, number of boxes), 0 when max_output <= 0."""
    if max_output <= 0:
        return 0
    return max_output if max_output < boxes else boxes


def nms_select[E: Exec](
    mut tape: Tape, mut ex: E, boxes: Tensor, scores: Tensor, max_output: Int, iou_threshold: Float32,
    score_threshold: Float32, has_score_threshold: Bool, center_point_box: Int,
) raises -> Tensor:
    """ONNX NonMaxSuppression's selected indices in our fixed-shape form (this module's header): an (R, 3) tensor
    of int32 words [batch, class, box], the selected rows first in ONNX's order, then [-1, -1, -1] rows."""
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
        ex.launch[OP_NMS_WRITE](w, 1)
        return tape.variable_nd(ex, out, ShapeN.matrix(1, 3), False)
    var order = sox_topk_indices(tape, ex, scores, N, 2, True)
    var sel = tape.reserve(ex, lines * rows)
    var counts = tape.reserve(ex, lines)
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
