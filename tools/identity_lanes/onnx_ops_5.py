# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE onnx-ops-5's IDENTITY LANES (2026-11-29). sequence-onnx-import-readers: `mojolearn.import_model` on two small
# ONNX files the lane writes itself (no onnx package): the readers of a NonMaxSuppression output (a column Gather,
# the boxes and scores gathered by the selected indices, the selected count as data and as a ConstantOfShape size,
# a Slice of the leading rows; autograd/import_padded.mojo), a Gather by computed indices after a float-to-int64 Cast,
# a Cast to bool, the dilated AveragePool (count_include_pad 0 and 1), ceil_mode's dropped last window under unequal
# end pads (MaxPool and AveragePool) and a seeded Bernoulli. ops-scatter-nd-grad: ops.Session.scatter_nd's gradient
# (reductions none and add) through a recording session.
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lanes are device-agnostic. Loaded by
# tools/identity_break.py `_load_lane_fragments` in the harness namespace: np, _h, _fit, _hw, _batch_decl, `lane`,
# os, tempfile, coverage.py's _coverage_field / _coverage_varint and onnx_import_ops.py's _onnx_import_ops_tensor /
# _onnx_import_ops_model / _onnx_import_ops_outputs are the harness's or an earlier fragment's (this file sorts after
# onnx_import_ops.py); helpers here are prefixed `_onnx_ops_5_`. Inputs from the hashed stream (`_hw`). Reference
# OWED (recorded at the release's one verification). Light: two imports, one session, a few thousand values.


def _onnx_ops_5_attr(name, v):
    """An AttributeProto: name 1, f 2 (fixed32), i 3, s 4, t 5 (a TensorProto given as its bytes), ints 8 (packed),
    type 20 (1 FLOAT, 2 INT, 3 STRING, 4 TENSOR, 7 INTS)."""
    F = _coverage_field
    if isinstance(v, bytes):
        return F(1, 2, name) + F(5, 2, v) + F(20, 0, 4)
    if isinstance(v, float):
        return F(1, 2, name) + _coverage_varint((2 << 3) | 5) + np.float32(v).tobytes() + F(20, 0, 1)
    if isinstance(v, str):
        return F(1, 2, name) + F(4, 2, v) + F(20, 0, 3)
    if isinstance(v, int):
        return F(1, 2, name) + F(3, 0, v) + F(20, 0, 2)
    packed = b"".join(_coverage_varint(int(x) & ((1 << 64) - 1)) for x in v)  # glue: packed ints
    return F(1, 2, name) + F(8, 2, packed) + F(20, 0, 7)


def _onnx_ops_5_node(op, ins, outs, name, **attrs):
    F = _coverage_field
    out = b"".join(F(1, 2, i) for i in ins) + b"".join(F(2, 2, o) for o in outs)  # glue: names
    out += F(3, 2, name) + F(4, 2, op)
    out += b"".join(F(5, 2, _onnx_ops_5_attr(k, v)) for k, v in attrs.items())  # glue: attributes
    return out


def _onnx_ops_5_readers(path):
    """scores x (2, 12) (two classes over twelve boxes, as (1, 2, 12)): NonMaxSuppression of twelve hashed-stream
    corner boxes (max 5, iou 0.4, score threshold 0.0: a fixed (10, 3) block) and its readers: picked (the boxes by
    the box column), psc (the scores by GatherND), count (Shape's leading entry, as data), ones (ConstantOfShape of
    [count, 1]) and top (the first three rows)."""
    N = _onnx_ops_5_node
    raw = np.asarray(_hw((1, 12, 4), "onnx-ops-5:boxes", 0.0, 4.0), dtype=np.float32)
    corners = np.concatenate([raw[..., :2], raw[..., :2] + np.float32(0.5) + raw[..., 2:] * np.float32(0.5)],
                             axis=-1)
    one = _onnx_import_ops_tensor("v", 1, (1,), [1.0])
    inits = [("boxes", 1, (1, 12, 4), corners.ravel().tolist()), ("mo", 7, (1,), [5]), ("iou", 1, (1,), [0.4]),
             ("st", 1, (1,), [0.0]), ("two_s", 7, (), [2]), ("zero_s", 7, (), [0]), ("ax0", 7, (1,), [0]),
             ("one1", 7, (1,), [1]), ("z0", 7, (1,), [0]), ("e3", 7, (1,), [3])]
    nodes = [N("Unsqueeze", ["x", "ax0"], ["scores"], "batch_axis"),
             N("NonMaxSuppression", ["boxes", "scores", "mo", "iou", "st"], ["sel"], "nms"),
             N("Gather", ["sel", "two_s"], ["bidx"], "box_column", axis=1),
             N("Squeeze", ["boxes", "ax0"], ["b2"], "boxes_2d"),
             N("Gather", ["b2", "bidx"], ["picked"], "boxes_by_index", axis=0),
             N("GatherND", ["scores", "sel"], ["psc"], "scores_by_index"),
             N("Shape", ["sel"], ["shp"], "shape_sel"),
             N("Gather", ["shp", "zero_s"], ["count"], "count", axis=0),
             N("Unsqueeze", ["count", "ax0"], ["c1"], "count_1d"),
             N("Concat", ["c1", "one1"], ["cs"], "count_shape", axis=0),
             N("ConstantOfShape", ["cs"], ["ones"], "ones", value=one),
             N("Slice", ["sel", "z0", "e3", "ax0"], ["top"], "top_three")]
    outs = [("picked", (10, 4)), ("psc", (10,)), ("count", (), 7), ("ones", (10, 1)), ("top", (3, 3), 7)]
    names = ["picked", "psc", "count", "ones", "top"]
    return _onnx_import_ops_model(path, nodes, [("x", (2, 12))], outs, inits, 19), names


def _onnx_ops_5_values(path):
    """x (2, 1, 9): emb (a (7, 3) table gathered by Cast(3 x, int64), negative ids counting from the end), nz
    (Cast(x, bool)), ad0 and ad1 (AveragePool kernel 3 dilations 2: strides 2, pads (1, 2), ceil_mode,
    count_include_pad 0; pads (2, 2), count_include_pad 1), mc and ac (MaxPool and AveragePool kernel 2 strides 2
    pads (0, 1) ceil_mode over x[..., :8]: ONNX drops the last window), bern (Bernoulli(sigmoid(x)) seed 11)."""
    N = _onnx_ops_5_node
    inits = [("table", 1, (7, 3), _hw((7, 3), "onnx-ops-5:table", -1.0, 1.0)), ("three", 1, (), [3.0]),
             ("z0", 7, (1,), [0]), ("e8", 7, (1,), [8]), ("ax2", 7, (1,), [2])]
    nodes = [N("Mul", ["x", "three"], ["x3"], "scale"), N("Cast", ["x3"], ["ids"], "to_int64", to=7),
             N("Gather", ["table", "ids"], ["emb"], "lookup", axis=0), N("Cast", ["x"], ["nz"], "to_bool", to=9),
             N("AveragePool", ["x"], ["ad0"], "avg_dil_excl", kernel_shape=(3,), dilations=(2,), strides=(2,),
               pads=(1, 2), ceil_mode=1),
             N("AveragePool", ["x"], ["ad1"], "avg_dil_incl", kernel_shape=(3,), dilations=(2,), pads=(2, 2),
               count_include_pad=1),
             N("Slice", ["x", "z0", "e8", "ax2"], ["x8"], "first8"),
             N("MaxPool", ["x8"], ["mc"], "max_ceil", kernel_shape=(2,), strides=(2,), pads=(0, 1), ceil_mode=1),
             N("AveragePool", ["x8"], ["ac"], "avg_ceil", kernel_shape=(2,), strides=(2,), pads=(0, 1), ceil_mode=1),
             N("Sigmoid", ["x"], ["p"], "prob"), N("Bernoulli", ["p"], ["bern"], "sample", seed=11.0)]
    outs = [("emb", (2, 1, 9, 3)), ("nz", (2, 1, 9), 9), ("ad0", (2, 1, 5)), ("ad1", (2, 1, 9)), ("mc", (2, 1, 4)),
            ("ac", (2, 1, 4)), ("bern", (2, 1, 9))]
    names = ["emb", "nz", "ad0", "ad1", "mc", "ac", "bern"]
    return _onnx_import_ops_model(path, nodes, [("x", (2, 1, 9))], outs, inits, 19), names


@lane("sequence-onnx-import-readers")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.import_model on the two ONNX files of this file's header, each run once on hashed-stream inputs.
    Parts, one per output: picked, psc, count, ones and top (NonMaxSuppression's readers), emb, nz, ad0, ad1, mc, ac
    and bern. Sabotage arms coverage-autograd-nms_mask_no_or (the bitmask scan never ORs a kept row: no box is
    suppressed; picked, psc, count, ones and top move), coverage-autograd-nms_order_reversed (the scan reads the
    lowest score first), coverage-autograd-import_pad_out_unmasked (the rows past the count returned as computed: picked, psc and
    ones move), coverage-autograd-import_cast_floor (floor instead of truncation: emb moves),
    coverage-autograd-import_avg_dilated_cip (count_include_pad=1 counts no pad: ad1 moves),
    coverage-autograd-import_pool_trim_tail (the first window dropped instead of ONNX's last: mc and ac move) and
    coverage-autograd-bernoulli_seed_ignored (the seed's low word dropped: bern moves), each on both columns."""
    parts = {}
    with tempfile.TemporaryDirectory(prefix="ib-onnx-ops-5-") as tmp:
        jobs = ((_onnx_ops_5_readers, "readers.onnx", (2, 12), 0.0, 1.0),
                (_onnx_ops_5_values, "values.onnx", (2, 1, 9), -1.0, 1.0))
        for build, fname, shape, lo, hi in jobs:  # driver-loop: over the lane's two model files
            path, names = build(os.path.join(tmp, fname))
            x = _hw(shape, "onnx-ops-5:x:" + fname, lo, hi)
            prog = ml.import_model(path, shapes={"x": shape}, numeric_mode="identical")
            outs = _onnx_import_ops_outputs(prog.run(x), len(names))
            if len(outs) != len(names):
                raise AssertionError(f"{fname}: {len(outs)} outputs, expected {len(names)}")
            for name, a in zip(names, outs):  # glue: one part per output
                parts[name] = _h(a)
    return _fit(parts)


@lane("ops-scatter-nd-grad")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session.scatter_nd's gradient in a recording session: data (6, 3, 4) and updates (5, 3, 4) from the hashed
    stream, rows (5, 0, 5, 2, -1) (row 5 named three times, the last by a negative position), loss mse(y, target).
    Parts: d data and d updates for reductions none (the replaced rows and the overwritten updates take 0) and add.
    Sabotage arm coverage-autograd-scatter_nd_vjp_first (the first update of a row takes the gradient: gu_none
    moves), on both columns."""
    d0 = _hw((6, 3, 4), "onnx-ops-5:grad:data", -2.0, 2.0)
    u0 = _hw((5, 3, 4), "onnx-ops-5:grad:upd", -2.0, 2.0)
    t0 = _hw((6, 3, 4), "onnx-ops-5:grad:target", -1.0, 1.0)
    rows = np.asarray([[5], [0], [5], [2], [-1]], dtype=np.float32)
    parts = {}
    for red in ("none", "add"):  # driver-loop: over the two reductions with a gradient
        with ml.ops.Session(record=True, numeric_mode="identical") as s:
            data = s.tensor(d0, requires_grad=True)
            upd = s.tensor(u0, requires_grad=True)
            y = s.scatter_nd(data, s.tensor(rows), upd, red)
            s.backward(s.mse(y, s.tensor(t0)))
            parts["gd_" + red] = _h(np.asarray(s.grad(data)))
            parts["gu_" + red] = _h(np.asarray(s.grad(upd)))
    return _fit(parts)


_batch_decl("n/a:fixed-import-shape (each model is imported with its input shape fixed by `shapes`; the "
            "NonMaxSuppression block's length is fixed by the boxes and max_output_boxes_per_class)",
            "sequence-onnx-import-readers")
_batch_decl("n/a:fixed-shape (one recording session per reduction on fixed hashed-stream arrays; its gradients are "
            "parts, digested whole)", "ops-scatter-nd-grad")
