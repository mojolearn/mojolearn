# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE ONNX IMPORTER'S OPERATORS (lanes onnx-ops-2, onnx-ops-3 and onnx-ops-4, 2026-11-29): `mojolearn.import_model` on
# four small ONNX files the lane writes itself (no onnx package): the wider windows and new operators of lane onnx-ops-2
# (rectangular, dilated and ceil_mode pools, dilated Conv, ConvTranspose, stepped Slice, Tile, TopK) and of lane
# onnx-ops-3 (Resize 1-D to 3-D, ConvTranspose 3-D, a float Range, IsNaN, Bernoulli of zero probabilities and the
# boolean-mask idiom NonZero -> GatherND -> ScatterND imported as a select) and of lane onnx-ops-4 (the general
# ScatterND, every reduction, and NonMaxSuppression in its fixed shape).
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lane is device-agnostic, `import_model` takes
# the harness's side. Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace: np, _h,
# _fit, _hw, _batch_decl, `lane`, os, tempfile and coverage.py's _coverage_field / _coverage_varint are the
# harness's or an earlier fragment's; helpers here are prefixed `_onnx_import_ops_`. Inputs come from the hashed
# stream (`_hw`), nothing shared with another lane. Reference OWED (recorded at the release's one verification).
# Light: four imports and one run each of a few thousand values.


def _onnx_import_ops_tensor(name, dtype, shape, values):
    """A TensorProto: dims 1 (packed), data_type 2 (1 float32, 7 int64), name 8, raw_data 9."""
    F = _coverage_field
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float32 if dtype == 1 else np.int64).reshape(shape))
    dims = F(1, 2, b"".join(_coverage_varint(int(s)) for s in shape)) if len(shape) else b""  # glue: packed dims
    return dims + F(2, 0, dtype) + F(8, 2, name) + F(9, 2, arr.tobytes())


def _onnx_import_ops_attr(name, v):
    """An AttributeProto: name 1, i 3, s 4, ints 8 (packed), type 20 (2 INT, 3 STRING, 7 INTS)."""
    F = _coverage_field
    if isinstance(v, str):
        return F(1, 2, name) + F(4, 2, v) + F(20, 0, 3)
    if isinstance(v, int):
        return F(1, 2, name) + F(3, 0, v) + F(20, 0, 2)
    packed = b"".join(_coverage_varint(int(x) & ((1 << 64) - 1)) for x in v)  # glue: packed ints
    return F(1, 2, name) + F(8, 2, packed) + F(20, 0, 7)


def _onnx_import_ops_node(op, ins, outs, name, **attrs):
    F = _coverage_field
    out = b"".join(F(1, 2, i) for i in ins) + b"".join(F(2, 2, o) for o in outs)  # glue: names
    out += F(3, 2, name) + F(4, 2, op)
    out += b"".join(F(5, 2, _onnx_import_ops_attr(k, v)) for k, v in attrs.items())  # glue: attributes
    return out


def _onnx_import_ops_model(path, nodes, inputs, outputs, inits, opset):
    """A ModelProto (ir_version 1, opset_import 8, graph 7); value infos float32 (elem_type 1) except int64 (7)."""
    F = _coverage_field

    def value_info(name, dims, elem=1):
        shape = b"".join(F(1, 2, F(1, 0, d)) for d in dims)  # glue: dims
        return F(1, 2, name) + F(2, 2, F(1, 2, F(1, 0, elem) + F(2, 2, shape)))

    graph = b"".join(F(1, 2, n) for n in nodes) + F(2, 2, "onnx-import-ops")  # glue: nodes
    graph += b"".join(F(5, 2, _onnx_import_ops_tensor(*t)) for t in inits)  # glue: initializers
    graph += b"".join(F(11, 2, value_info(*i)) for i in inputs)  # glue: inputs
    graph += b"".join(F(12, 2, value_info(*o)) for o in outputs)  # glue: outputs
    model = F(1, 0, 8) + F(2, 2, "mojolearn-verify") + F(8, 2, F(1, 2, "") + F(2, 0, opset)) + F(7, 2, graph)
    with open(path, "wb") as fh:
        fh.write(model)
    return path


def _onnx_import_ops_outputs(r, n):
    if isinstance(r, (list, tuple)):
        return [np.asarray(a) for a in r]  # glue: one array per output
    return [np.asarray(r)]


def _onnx_import_ops_windows(path):
    """x (2, 2, 7, 8): MaxPool (2, 3) strides (1, 2) dilations (2, 1) pads (1, 0, 0, 1); AveragePool (3, 2) strides
    (2, 1) pads (1, 1, 1, 0) count_include_pad 0; AveragePool 3 strides 2 pads 1 ceil_mode count_include_pad 1;
    Conv (3, 2) strides (2, 1) dilations (1, 2); ConvTranspose 3 strides 2 pads 1 output_padding (1, 0) with a bias;
    Slice steps -2; Tile (1, 2, 1, 1); TopK 3 (values and int32 indices); Resize nearest asymmetric floor to
    (2, 2, 14, 12) and linear align_corners by scales (1, 1, 1.5, 2); Einsum "...ij,...kj->...ik" (x x^T per
    plane, an ellipsis), "bchw->hc" (sums and a permutation) and "bcii->bci" (a diagonal)."""
    N = _onnx_import_ops_node
    inits = [("cw", 1, (3, 2, 3, 2), _hw((3, 2, 3, 2), "onnx-ops:cw", -0.5, 0.5)),
             ("ct", 1, (2, 3, 3, 3), _hw((2, 3, 3, 3), "onnx-ops:ct", -0.5, 0.5)),
             ("ctb", 1, (3,), _hw((3,), "onnx-ops:ctb", -0.1, 0.1)),
             ("st", 7, (1,), [-1]), ("en", 7, (1,), [-9]), ("ax", 7, (1,), [3]), ("sp", 7, (1,), [-2]),
             ("reps", 7, (4,), [1, 2, 1, 1]), ("k", 7, (1,), [3]),
             ("sz", 7, (4,), [2, 2, 14, 12]), ("sc", 1, (4,), [1.0, 1.0, 1.5, 2.0])]
    nodes = [N("MaxPool", ["x"], ["m"], "max_rect", kernel_shape=(2, 3), strides=(1, 2), dilations=(2, 1),
               pads=(1, 0, 0, 1)),
             N("AveragePool", ["x"], ["a0"], "avg_rect", kernel_shape=(3, 2), strides=(2, 1), pads=(1, 1, 1, 0)),
             N("AveragePool", ["x"], ["a1"], "avg_ceil", kernel_shape=(3, 3), strides=(2, 2), pads=(1, 1, 1, 1),
               ceil_mode=1, count_include_pad=1),
             N("Conv", ["x", "cw"], ["c"], "conv_dil", kernel_shape=(3, 2), strides=(2, 1), dilations=(1, 2),
               pads=(1, 0, 1, 1)),
             N("ConvTranspose", ["x", "ct", "ctb"], ["t"], "convt", kernel_shape=(3, 3), strides=(2, 2),
               pads=(1, 1, 1, 1), output_padding=(1, 0)),
             N("Slice", ["x", "st", "en", "ax", "sp"], ["s"], "slice_rev"),
             N("Tile", ["x", "reps"], ["r"], "tile"),
             N("TopK", ["x", "k"], ["v", "i"], "topk", axis=-1, largest=1, sorted=1),
             N("Resize", ["x", "", "", "sz"], ["rn"], "nearest", mode="nearest",
               coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
             N("Resize", ["x", "", "sc"], ["rl"], "bilinear", mode="linear",
               coordinate_transformation_mode="align_corners"),
             N("Einsum", ["x", "x"], ["e1"], "batched_gram", equation="...ij,...kj->...ik"),
             N("Einsum", ["x"], ["e2"], "sum_permute", equation="bchw->hc"),
             N("Einsum", ["e1"], ["e3"], "diagonal", equation="bcii->bci")]
    shapes = (("m", (2, 2, 6, 4)), ("a0", (2, 2, 4, 8)), ("a1", (2, 2, 4, 5)), ("c", (2, 3, 4, 7)),
              ("t", (2, 3, 14, 15)), ("s", (2, 2, 7, 4)), ("r", (2, 4, 7, 8)), ("v", (2, 2, 7, 3)),
              ("i", (2, 2, 7, 3)), ("rn", (2, 2, 14, 12)), ("rl", (2, 2, 10, 16)), ("e1", (2, 2, 7, 7)),
              ("e2", (7, 2)), ("e3", (2, 2, 7)))
    outs = [(o, d, 7 if o == "i" else 1) for o, d in shapes]  # glue: output value infos
    return _onnx_import_ops_model(path, nodes, [("x", (2, 2, 7, 8))], outs, inits, 19), [o for o, _ in shapes]


def _onnx_import_ops_masked(path):
    """x (4, 6): TorchXRayVision's op_norm tail (thresholds with one NaN; the masked fill and the masked scatter,
    every GatherND over Transpose(NonZero(mask))); x[:, :4] * Range(0.5, 3.0, 0.75) (a float Range); x +
    Bernoulli(kept * 0) (zero probabilities)."""
    N = _onnx_import_ops_node
    nan = float("nan")
    p = dict(perm=(1, 0))
    inits = [("thr", 1, (6,), [0.3, nan, 0.6, 0.45, 0.7, 0.55]), ("base", 1, (1, 6), [0.25] * 6),
             ("two", 1, (), [2.0]), ("one", 1, (), [1.0]), ("flat", 7, (1,), [-1]), ("scalar", 7, (0,), []),
             ("zero1", 7, (1,), [0]), ("zero_s", 7, (), [0]), ("ax0", 7, (1,), [0]), ("ax1", 7, (1,), [1]),
             ("four", 7, (1,), [4]), ("start", 1, (), [0.5]), ("limit", 1, (), [3.0]), ("delta", 1, (), [0.75]),
             ("kept", 1, (6,), [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]), ("zero_f", 1, (), [0.0])]
    nodes = [N("Shape", ["x"], ["shp"], "shape_x"), N("Expand", ["thr", "shp"], ["E"], "expand_thr"),
             N("Sigmoid", ["x"], ["S"], "sigmoid"), N("Less", ["S", "E"], ["L"], "less"),
             N("IsNaN", ["E"], ["isn"], "isnan"), N("Not", ["isn"], ["nn"], "not_nan"),
             N("And", ["L", "nn"], ["A"], "and_a"), N("Not", ["L"], ["nl"], "not_less"),
             N("And", ["nl", "nn"], ["A1"], "and_a1"),
             N("NonZero", ["A"], ["nz0"], "nz0"), N("Transpose", ["nz0"], ["t0"], "t0", **p),
             N("GatherND", ["S", "t0"], ["g0"], "g0"),
             N("NonZero", ["A"], ["nz1"], "nz1"), N("Transpose", ["nz1"], ["t1"], "t1", **p),
             N("GatherND", ["E", "t1"], ["g1"], "g1"),
             N("Mul", ["g1", "two"], ["m1"], "m1"), N("Div", ["g0", "m1"], ["d0"], "d0"),
             N("Reshape", ["d0", "scalar"], ["r1"], "r1"),
             N("NonZero", ["A1"], ["nz2"], "nz2"), N("Transpose", ["nz2"], ["t2"], "t2", **p),
             N("GatherND", ["S", "t2"], ["g2"], "g2"), N("Sub", ["one", "g2"], ["s0"], "s0"),
             N("NonZero", ["A1"], ["nz3"], "nz3"), N("Transpose", ["nz3"], ["t3"], "t3", **p),
             N("GatherND", ["E", "t3"], ["g3"], "g3"), N("Sub", ["one", "g3"], ["s1"], "s1"),
             N("Mul", ["s1", "two"], ["m2"], "m2"), N("Div", ["s0", "m2"], ["d1"], "d1"),
             N("Sub", ["one", "d1"], ["s2"], "s2"),
             N("Cast", ["A"], ["cA"], "cast_a", to=9), N("Where", ["cA", "r1", "base"], ["w1"], "masked_fill"),
             N("Shape", ["w1"], ["shw"], "shape_w1"), N("Expand", ["A1", "shw"], ["ex1"], "expand_a1"),
             N("NonZero", ["ex1"], ["nz4"], "nz4"), N("Transpose", ["nz4"], ["t4"], "t4", **p),
             N("Reshape", ["s2", "flat"], ["r2"], "r2"), N("Shape", ["t4"], ["sh4"], "shape_t4"),
             N("Gather", ["sh4", "zero_s"], ["gq"], "count", axis=0),
             N("Unsqueeze", ["gq", "ax0"], ["uq"], "count_1d"),
             N("Slice", ["r2", "zero1", "uq", "ax0"], ["sl"], "values"),
             N("ScatterND", ["w1", "t4", "sl"], ["y"], "masked_scatter"),
             N("Range", ["start", "limit", "delta"], ["rg"], "range_f"),
             N("Slice", ["x", "zero1", "four", "ax1"], ["xs"], "first4"), N("Mul", ["xs", "rg"], ["y2"], "scaled"),
             N("Mul", ["kept", "zero_f"], ["p0"], "prob"), N("Bernoulli", ["p0"], ["bm"], "sample"),
             N("Add", ["x", "bm"], ["y3"], "plus_sample")]
    outs = [("y", (4, 6)), ("y2", (4, 4)), ("y3", (4, 6))]
    return _onnx_import_ops_model(path, nodes, [("x", (4, 6))], outs, inits, 17), ["masked", "range", "bernoulli"]


def _onnx_import_ops_volume(path):
    """x (2, 2, 3, 4, 4): ConvTranspose 3-D (2, 3, 3) strides (1, 2, 2) pads (0, 1, 1) output_padding (0, 1, 0)
    with a bias; Resize linear half_pixel by scales (1, 1, 2, 2, 2) (trilinear)."""
    N = _onnx_import_ops_node
    inits = [("w3", 1, (2, 3, 2, 3, 3), _hw((2, 3, 2, 3, 3), "onnx-ops:w3", -0.5, 0.5)),
             ("b3", 1, (3,), _hw((3,), "onnx-ops:b3", -0.1, 0.1)), ("sc3", 1, (5,), [1.0, 1.0, 2.0, 2.0, 2.0])]
    nodes = [N("ConvTranspose", ["x", "w3", "b3"], ["t3"], "convt3", kernel_shape=(2, 3, 3), strides=(1, 2, 2),
               pads=(0, 1, 1, 0, 1, 1), output_padding=(0, 1, 0)),
             N("Resize", ["x", "", "sc3"], ["r3"], "trilinear", mode="linear",
               coordinate_transformation_mode="half_pixel")]
    outs = [("t3", (2, 3, 4, 8, 7)), ("r3", (2, 2, 6, 8, 8))]
    return _onnx_import_ops_model(path, nodes, [("x", (2, 2, 3, 4, 4))], outs, inits, 19), ["convt3d", "trilinear"]


def _onnx_import_ops_scatter_nms(path):
    """x (6, 4) (lane onnx-ops-4): ScatterND none with a repeated row (the last update wins), add with k = 2 (a
    repeated cell and a negative position), mul, min and max (a repeated row); NonMaxSuppression of two classes'
    FIXED scores `scf` over six corner boxes in three overlapping clusters (score_threshold 0.5, iou_threshold 0.4,
    max 4: the fixed-shape (8, 3) result), and of x's first two columns as the scores over center-point boxes with
    no score threshold (max 2: (4, 3)).
    The corner scores are fixed (lane audit-verify, 2026-11-29) so both nms arms MUST move the nms part: with the
    threshold class 0 keeps boxes 0 and 5 (its second cluster's best is 0.45) and class 1 keeps boxes 3 and 1 (its
    isolated box 5 scores 0.4); without it (coverage-autograd-import_nms_threshold) each class keeps a third box
    (class 0 box 3, class 1 box 5); walking the lowest score first (coverage-autograd-nms_order_reversed) the sweep
    meets a score at or below the threshold first (0.3, 0.2) and stops (autograd/nms_ops.mojo), so both classes keep
    nothing (and nms_center, with no threshold, keeps other boxes). No score sits on 0.5 and every in-cluster IoU is above 0.4 (0.67 and
    0.68 in the first cluster, 0.75 in the second; the clusters do not touch)."""
    N = _onnx_import_ops_node
    corners = [0, 0, 1, 1, 0, 0.2, 1, 1.2, 0.1, 0.1, 1.1, 1.1, 0, 5, 2, 7, 0.2, 5.1, 2.2, 7.1, 9, 9, 10, 10]
    centers = [0.5, 0.5, 1, 1, 0.7, 0.5, 1, 1, 0.6, 0.6, 1, 1, 6, 1, 2, 2, 6.1, 1.2, 2, 2, 9.5, 9.5, 1, 1]
    inits = [("ixn", 7, (3, 1), [1, 4, 1]), ("ixa", 7, (4, 2), [0, 1, 5, 3, 0, 1, 2, -1]),
             ("ua", 1, (4,), _hw((4,), "onnx-ops:ua", -2.0, 2.0)), ("ixm", 7, (3, 1), [2, 2, 0]),
             ("z0", 7, (1,), [0]), ("z3", 7, (1,), [3]), ("z6", 7, (1,), [6]), ("z2", 7, (1,), [2]),
             ("z1", 7, (1,), [1]), ("bx", 1, (1, 6, 4), corners), ("bc", 1, (1, 6, 4), centers),
             ("mo4", 7, (1,), [4]), ("mo2", 7, (1,), [2]), ("iou", 1, (1,), [0.4]), ("st", 1, (1,), [0.5]),
             ("scf", 1, (1, 2, 6), [0.9, 0.7, 0.6, 0.45, 0.3, 0.8, 0.2, 0.55, 0.35, 0.95, 0.65, 0.4])]
    nodes = [N("Slice", ["x", "z0", "z3", "z0"], ["top"], "top_rows"), N("Neg", ["top"], ["un"], "neg_top"),
             N("ScatterND", ["x", "ixn", "un"], ["sn_none"], "scatter_none"),
             N("ScatterND", ["x", "ixa", "ua"], ["sn_add"], "scatter_add", reduction="add"),
             N("Slice", ["x", "z3", "z6", "z0"], ["low"], "low_rows"),
             N("ScatterND", ["x", "ixm", "low"], ["sn_mul"], "scatter_mul", reduction="mul"),
             N("ScatterND", ["x", "ixm", "low"], ["sn_min"], "scatter_min", reduction="min"),
             N("ScatterND", ["x", "ixm", "low"], ["sn_max"], "scatter_max", reduction="max"),
             N("Slice", ["x", "z0", "z2", "z1"], ["two"], "two_cols"),
             N("Transpose", ["two"], ["tt"], "classes_first", perm=(1, 0)),
             N("Unsqueeze", ["tt", "z0"], ["sc"], "batch_axis"),
             N("NonMaxSuppression", ["bx", "scf", "mo4", "iou", "st"], ["nms"], "nms_corners"),
             N("NonMaxSuppression", ["bc", "sc", "mo2", "iou"], ["nms_c"], "nms_center", center_point_box=1)]
    shapes = (("sn_none", (6, 4), 1), ("sn_add", (6, 4), 1), ("sn_mul", (6, 4), 1), ("sn_min", (6, 4), 1),
              ("sn_max", (6, 4), 1), ("nms", (8, 3), 7), ("nms_c", (4, 3), 7))
    names = ["sn_none", "sn_add", "sn_mul", "sn_min", "sn_max", "nms", "nms_center"]
    return _onnx_import_ops_model(path, nodes, [("x", (6, 4))], list(shapes), inits, 19), names


@lane("sequence-onnx-import-ops")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.import_model on four ONNX files written by the lane (this file's header), each run once on
    hashed-stream inputs. Parts, one per output, so a fault names its operator: m, a0, a1 (pools), c (dilated
    Conv), t (ConvTranspose), s (stepped Slice), r (Tile), v and i (TopK values and int32 indices), rn and rl
    (Resize nearest and linear), e1, e2 and e3 (Einsum), masked (the boolean-mask tail as a select), range (a float Range), bernoulli
    (zero probabilities), convt3d and trilinear (the 3-D ConvTranspose and Resize), sn_none, sn_add, sn_mul, sn_min
    and sn_max (ScatterND), nms and nms_center (NonMaxSuppression's fixed-shape result). Sabotage arms
    coverage-autograd-import_masked_select (the select's value and base swapped: masked moves),
    coverage-autograd-import_topk_smallest (TopK's largest flag flipped: v and i move) and
    coverage-autograd-import_resize_align (Resize's align_corners dropped: rl moves),
    coverage-autograd-scatter_nd_first_wins (ScatterND none keeps the first update: sn_none moves),
    coverage-autograd-import_scatter_nd_none (every reduction imported as none: sn_add .. sn_max move),
    coverage-autograd-nms_order_reversed (the sweep walks the lowest score first: nms and nms_center move) and
    coverage-autograd-import_nms_threshold (the imported score_threshold dropped: nms moves), each on both columns."""
    parts = {}
    with tempfile.TemporaryDirectory(prefix="ib-onnx-import-ops-") as tmp:
        jobs = ((_onnx_import_ops_windows, "windows.onnx", (2, 2, 7, 8)),
                (_onnx_import_ops_masked, "masked.onnx", (4, 6)),
                (_onnx_import_ops_volume, "volume.onnx", (2, 2, 3, 4, 4)),
                (_onnx_import_ops_scatter_nms, "scatter_nms.onnx", (6, 4)))
        for build, fname, shape in jobs:  # driver-loop: over the lane's four model files
            path, names = build(os.path.join(tmp, fname))
            x = _hw(shape, "onnx-ops:x:" + fname, -1.0, 1.0)
            prog = ml.import_model(path, shapes={"x": shape}, numeric_mode="identical")
            outs = _onnx_import_ops_outputs(prog.run(x), len(names))
            if len(outs) != len(names):
                raise AssertionError(f"{fname}: {len(outs)} outputs, expected {len(names)}")
            for name, a in zip(names, outs):  # glue: one part per output
                parts[name] = _h(a)
    return _fit(parts)


_batch_decl("n/a:fixed-import-shape (each model is imported with its input shape fixed by `shapes`, and a Resize's "
            "sizes name the batch)", "sequence-onnx-import-ops")
