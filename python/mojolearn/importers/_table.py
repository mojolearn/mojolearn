# SPDX-License-Identifier: Apache-2.0
"""The operations a model import supports (``mojolearn.importers.supported_ops``)
and the session shape of a model value. The lowering itself is
autograd/import_lower.mojo; its table of ops and checks is the one listed here."""
from __future__ import annotations

# (op, the subset the import supports): the table mojolearn.importers.supported_ops() returns
SUPPORTED_OPS = (
    ("Abs", "any input"),
    ("Add", "inputs that broadcast"),
    ("And", "inputs that broadcast; nonzero is true"),
    ("ArgMax", "select_last_index=0; the positions come back as int32"),
    ("AveragePool", "1-D, 2-D and 3-D; any kernel_shape and strides, pads smaller than the kernel or auto_pad, "
                    "any dilations, ceil_mode, count_include_pad 0 or 1"),
    ("BatchNormalization", "inference (training_mode=0) with constant scale, bias, mean and variance"),
    ("Bernoulli", "probabilities that are constants of all zeros or all ones (a constant output); with a seed "
                  "attribute, any probabilities: a draw from Mojolearn's counter-based stream (not ONNX Runtime's), "
                  "the same on every device and run; without a seed, random sampling is not imported"),
    ("Cast", "to any float type; between integer and bool types; from float to an integer type (truncated "
             "toward zero) or to bool (nonzero is true); not from integer to bool"),
    ("Ceil", "any input"),
    ("Clip", "constant or computed min and max"),
    ("Concat", "any axis"),
    ("ConstantOfShape", "a static shape"),
    ("Conv", "1-D, 2-D and 3-D; any group, strides and dilations; any pads or auto_pad"),
    ("ConvTranspose", "1-D, 2-D and 3-D; any group, strides and dilations; the same pad at both ends of an axis, "
                      "output_padding below the stride, output_shape or auto_pad"),
    ("Cos", "any input"),
    ("CumSum", "a static axis; exclusive and reverse"),
    ("Div", "inputs that broadcast; floating-point values"),
    ("Dropout", "inference: the input passes through; the mask output unused"),
    ("Elu", "any alpha"),
    ("Equal", "inputs that broadcast"),
    ("Erf", "any input"),
    ("Exp", "any input"),
    ("Expand", "a static shape"),
    ("Flatten", "any axis"),
    ("Floor", "any input"),
    ("Gather", "constant or computed indices, each in range (a negative one counts from the end)"),
    ("GatherND", "batch_dims=0; constant or computed indices, each in range"),
    ("Gelu", "approximate 'none' or 'tanh'"),
    ("Gemm", "any transA, transB, alpha and beta; a bias that broadcasts"),
    ("GlobalAveragePool", "rank 3 or more"),
    ("GlobalMaxPool", "rank 3 or more"),
    ("Greater", "inputs that broadcast"),
    ("GreaterOrEqual", "inputs that broadcast"),
    ("GroupNormalization", "rank 3 or more; scale and bias per channel or per group"),
    ("HardSigmoid", "any alpha and beta"),
    ("HardSwish", "any input"),
    ("Identity", "any input"),
    ("InstanceNormalization", "rank 3 or more"),
    ("IsNaN", "any input"),
    ("LayerNormalization", "the last axis; the Mean and InvStdDev outputs unused"),
    ("LeakyRelu", "any alpha"),
    ("Less", "inputs that broadcast"),
    ("LessOrEqual", "inputs that broadcast"),
    ("Log", "any input"),
    ("LogSoftmax", "any axis"),
    ("MatMul", "any ranks that broadcast as NumPy's matmul"),
    ("Max", "inputs that broadcast"),
    ("MaxPool", "1-D, 2-D and 3-D; any kernel_shape, strides and dilations, pads smaller than the kernel or "
                "auto_pad, ceil_mode; the Indices output unused"),
    ("Min", "inputs that broadcast"),
    ("Mul", "inputs that broadcast"),
    ("Neg", "any input"),
    ("NonMaxSuppression", "static max_output_boxes_per_class, iou_threshold and score_threshold; "
                          "center_point_box 0 or 1; selected_indices in a fixed shape: num_batches * num_classes "
                          "* min(max_output_boxes_per_class, num_boxes) rows (one when that is 0), the selected "
                          "rows first in ONNX's order, then [-1, -1, -1] rows (int32 as a graph output that no "
                          "node reads, else float32); its readers keep ONNX's leading rows exactly: elementwise "
                          "ops, Cast, column picks (Gather, Slice, Squeeze, Unsqueeze, Reshape, Transpose), "
                          "Concat of selected columns, the Gather / GatherND of boxes or scores by the selected "
                          "indices, a Slice of the leading rows, and Shape (the selected count, exact as data, "
                          "or sizing ConstantOfShape, Expand, Reshape, Range or a Slice end); an output that "
                          "follows the selection has its rows past the count set to -1 (integers) or 0"),
    ("NonZero", "only in the boolean-mask assignment idiom (NonZero, Transpose, GatherND reads, elementwise ops, "
                "ScatterND or a masked fill), imported as a select over the full tensor; a masked fill whose "
                "values are reshaped to a scalar while more than one position is true, which ONNX leaves "
                "undefined, follows PyTorch's result (each true position gets its own value)"),
    ("Not", "any input"),
    ("Or", "inputs that broadcast; nonzero is true"),
    ("Pad", "mode 'constant'; static pads and axes"),
    ("Pow", "a tensor or constant exponent"),
    ("Range", "static bounds (integer bounds are folded; float bounds as constants)"),
    ("Reciprocal", "any input"),
    ("ReduceL2", "static axes"),
    ("ReduceMax", "static axes; on bool values, any"),
    ("ReduceMean", "static axes"),
    ("ReduceMin", "static axes; on bool values, all"),
    ("ReduceSum", "static axes"),
    ("Relu", "any input"),
    ("Reshape", "a static target shape"),
    ("Resize", "1-D, 2-D and 3-D, static scales or sizes; mode nearest with asymmetric coordinates and floor, mode "
               "linear with half_pixel, pytorch_half_pixel or align_corners"),
    ("RMSNormalization", "the last axis"),
    ("Round", "any input; a half rounds to the even integer"),
    ("ScatterND", "reduction none, add, mul, min or max; constant or computed indices, each in range; repeated "
                  "indices are applied in index order (with none the last wins)"),
    ("Shape", "folded at import"),
    ("Sigmoid", "any input"),
    ("Sign", "any input"),
    ("Sin", "any input"),
    ("Size", "folded at import"),
    ("Slice", "static starts, ends, axes and steps (negative steps included)"),
    ("Softmax", "any axis"),
    ("Softplus", "any input"),
    ("Split", "static sizes; no empty piece"),
    ("Sqrt", "any input"),
    ("Squeeze", "static axes"),
    ("Sub", "inputs that broadcast"),
    ("Tanh", "any input"),
    ("Tile", "static repeats"),
    ("TopK", "a static K; any axis, largest and sorted (the values come back sorted, ties to the lower index); "
             "the Indices output as a graph output (int32)"),
    ("Transpose", "any permutation"),
    ("Trilu", "rank 2 or more; a static k"),
    ("Unsqueeze", "static axes"),
    ("Upsample", "mode nearest, static scales"),
    ("Where", "inputs that broadcast; a nonzero condition selects the first value"),
)


def session_shape(shape):
    """The shape a session holds for a model value: a session tensor has at
    least two axes, so a scalar is ``(1, 1)`` and a ``[n]`` vector ``(1, n)``
    (NumPy broadcasting pads on the left the same way)."""
    return _READER_NATIVE("session_shape", shape, None, _READER_CONTEXT)
