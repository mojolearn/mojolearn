# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE onnx-ops-4's SESSION IDENTITY LANE (2026-11-29): ops.Session.scatter_nd (every reduction) and
# ops.Session.non_max_suppression with its count (autograd/nn_scatter.mojo, autograd/nms.mojo). The imported forms
# are parts of sequence-onnx-import-ops (tools/identity_lanes/onnx_import_ops.py).
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lane is device-agnostic, it opens its session
# with no `device=` and the harness's view gives the side. Loaded by tools/identity_break.py `_load_lane_fragments`
# in the harness namespace: np, _h, _fit, _hw, _batch_decl and `lane` are the harness's; helpers here are prefixed
# `_scatter_nd_nms_`. Inputs from the hashed stream (`_hw`) and fixed integer tables. Reference OWED (recorded at the
# release's one verification). LIGHT: one session, a few hundred values.


def _scatter_nd_nms_i32(a):
    a = np.asarray(a)
    return a if a.dtype == np.int32 else a.view(np.int32)


@lane("ops-scatter-nd-nms")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session.scatter_nd on data (6, 3, 4) from the hashed stream: k = 1 rows (5, 0, 5, 2, -1: a repeated row and
    a negative position) for none, add, mul, min and max; k = 2 cells (a repeated cell) for none and add. Then
    non_max_suppression of 24 boxes in three batches whose corners come from the hashed stream (so they overlap at
    many ratios) under four classes' scores: with score_threshold 0.0 and iou_threshold 0.3 (corner boxes), and with
    no threshold on the same values read as center-point boxes; each result's count. Parts: the five k = 1
    reductions, the two k = 2 results, each NMS result and its count. Sabotage arms coverage-autograd-scatter_nd_first_wins_ops
    (none keeps the first update: sn1_none moves) and coverage-autograd-nms_order_reversed_ops (the sweep walks the
    lowest score first: both nms parts move), each on both columns."""
    d0 = _hw((6, 3, 4), "sct-nd:data", -2.0, 2.0)
    rows = np.asarray([[5], [0], [5], [2], [-1]], dtype=np.float32)
    u1 = _hw((5, 3, 4), "sct-nd:u1", -2.0, 2.0)
    cells = np.asarray([[1, 2], [4, 0], [1, 2]], dtype=np.float32)
    u2 = _hw((3, 4), "sct-nd:u2", -2.0, 2.0)
    raw = _hw((3, 8, 4), "nms:boxes", 0.0, 4.0)
    boxes = np.ascontiguousarray(raw.astype(np.float32))
    scores = _hw((3, 4, 8), "nms:scores", -1.0, 1.0)
    parts = {}
    with ml.ops.Session(numeric_mode="identical") as s:
        data = s.tensor(d0)
        idx1 = s.tensor(rows)
        upd1 = s.tensor(u1)
        for red in ("none", "add", "mul", "min", "max"):  # driver-loop: over the five reductions
            parts["sn1_" + red] = _h(np.asarray(s.numpy(s.scatter_nd(data, idx1, upd1, red))))
        idx2 = s.tensor(cells)
        upd2 = s.tensor(u2)
        for red in ("none", "add"):  # driver-loop: over two reductions of the cell writes
            parts["sn2_" + red] = _h(np.asarray(s.numpy(s.scatter_nd(data, idx2, upd2, red))))
        b = s.tensor(boxes)
        sc = s.tensor(scores)
        sel, cnt = s.non_max_suppression(b, sc, 5, iou_threshold=0.3, score_threshold=0.0)
        parts["nms"] = _h(_scatter_nd_nms_i32(s.numpy(sel)), _scatter_nd_nms_i32(s.numpy(cnt)))
        sel, cnt = s.non_max_suppression(b, sc, 3, iou_threshold=0.3, center_point_box=1)
        parts["nms_center"] = _h(_scatter_nd_nms_i32(s.numpy(sel)), _scatter_nd_nms_i32(s.numpy(cnt)))
    return _fit(parts)


_batch_decl("n/a:fixed-shape (each operation runs once on fixed hashed-stream arrays; its outputs are parts, "
            "digested whole)", "ops-scatter-nd-nms")
