# SPDX-License-Identifier: Apache-2.0
"""The UNPACK of `mojolearn.UNet(...)` (lane nn-unet-2, 2026-11-28): the U-Net of Ronneberger, Fischer and Brox
(2015), as the PyTorch reference implementations build it (milesial/Pytorch-UNet; MONAI's BasicUNet for the
normalization choice), appended to a new Sequential as the model's existing public layers.

    encoder  level 0: double(base)                     the skip of level 0
             level l = 1 .. depth: max_pool2d(2), double(base * 2^l)   (levels < depth are skips)
    decoder  level l = depth - 1 .. 0: up -> concat([skip l, up]) -> double(base * 2^l)
             up: conv_transpose2d(base * 2^l, 2, stride=2) ('transposed'), or
                 upsample(scale_factor=2, mode='bilinear', align_corners=True) ('bilinear')
    output   conv2d(out_channels, 1): the (out_channels, height, width) logits, the dice losses' input
    double(c) = [conv2d(c, 3, padding=1, bias=norm is None), norm(c), relu] twice
    norm(c)   = batch_norm2d(c) | group_norm(num_groups, c) | instance_norm2d(c, affine=True) | none

Every layer is appended by `sequential_add`, the body `Sequential.add` runs (its admission, its refusals, its
record): no second copy of any layer. This is construction only (one call per model, before any fit); it runs no
kernel and reads no data. The shapes are checked here once (the height and width halve `depth` times), so a fit
never meets a concat of unequal shapes.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_item, py_setitem
from bindings.sequential_description_unpack import sequential_fields, _positive
from bindings.sequential_description_pack import sequential_add, _nnc_pair, SEQUENTIAL_UNET_OUTPUT_MARK
from bindings.sequential_keys_unpack import sequential_keys

# UNet's argument tuple, as python/mojolearn/_x_sequence_unet.py passes it
comptime UNET_ARG_IN = 0
comptime UNET_ARG_OUT = 1
comptime UNET_ARG_SIZE = 2
comptime UNET_ARG_DEPTH = 3
comptime UNET_ARG_BASE = 4
comptime UNET_ARG_UPSAMPLING = 5
comptime UNET_ARG_NORM = 6
comptime UNET_ARG_GROUPS = 7
comptime UNET_ARG_MODE = 8
comptime UNET_ARG_DEVICE = 9
comptime UNET_ARGS = 10
# a sample has at most 2^24 values per channel (MODEL_MAX_ROWS): depth 12 already needs 4096 x 4096 images
comptime UNET_MAX_DEPTH = 12

comptime UNET_NORM_NONE = 0
comptime UNET_NORM_BATCH = 1
comptime UNET_NORM_GROUP = 2
comptime UNET_NORM_INSTANCE = 3


struct UNetPlan(Copyable, Movable):
    """The admitted UNet arguments."""
    var in_channels: Int
    var out_channels: Int
    var height: Int
    var width: Int
    var depth: Int
    var base: Int
    var transposed: Bool
    var norm: Int
    var groups: Int

    def __init__(out self):
        self.in_channels = 0
        self.out_channels = 0
        self.height = 0
        self.width = 0
        self.depth = 0
        self.base = 0
        self.transposed = True
        self.norm = UNET_NORM_BATCH
        self.groups = 8


def unet_plan(mut mods: NativeModules, args: PythonObject, context: PythonObject) raises -> UNetPlan:
    """Admit UNet's arguments (the refusals a user meets before any layer is appended)."""
    if len(args) != UNET_ARGS:
        raise Error("TypeError: UNet takes in_channels, out_channels, size and its keyword options")
    var b = mods.module("builtins")
    var plan = UNetPlan()
    plan.in_channels = _positive(args[UNET_ARG_IN], "in_channels", 1, context)
    plan.out_channels = _positive(args[UNET_ARG_OUT], "out_channels", 1, context)
    var hw = _nnc_pair(mods, args[UNET_ARG_SIZE], "size", False, context)
    if hw[0] < 1:
        raise Error("size must be an integer or a (height, width) pair of integers")
    plan.height = hw[0]
    plan.width = hw[1]
    plan.depth = _positive(args[UNET_ARG_DEPTH], "depth", 1, context)
    if plan.depth > UNET_MAX_DEPTH:
        raise Error("depth must be at most " + String(UNET_MAX_DEPTH))
    plan.base = _positive(args[UNET_ARG_BASE], "base_channels", 1, context)
    var step = 1 << plan.depth
    if plan.height % step != 0 or plan.width % step != 0:
        raise Error("UNet: the height and width must be multiples of 2**depth = " + String(step)
                    + " (each of the " + String(plan.depth) + " poolings halves them); got " + String(plan.height)
                    + " x " + String(plan.width))
    var up = args[UNET_ARG_UPSAMPLING]
    if not Bool(py=py_call(b.isinstance, up, b.str)):
        raise Error("upsampling must be 'transposed' or 'bilinear'")
    var up_name = String(py=up)
    if up_name == "transposed":
        plan.transposed = True
    elif up_name == "bilinear":
        plan.transposed = False
    else:
        raise Error("upsampling must be 'transposed' or 'bilinear'")
    var norm = args[UNET_ARG_NORM]
    if norm is None:
        plan.norm = UNET_NORM_NONE
    else:
        if not Bool(py=py_call(b.isinstance, norm, b.str)):
            raise Error("norm must be 'batch', 'group', 'instance' or None")
        var norm_name = String(py=norm)
        if norm_name == "batch":
            plan.norm = UNET_NORM_BATCH
        elif norm_name == "group":
            plan.norm = UNET_NORM_GROUP
        elif norm_name == "instance":
            plan.norm = UNET_NORM_INSTANCE
        else:
            raise Error("norm must be 'batch', 'group', 'instance' or None")
    plan.groups = _positive(args[UNET_ARG_GROUPS], "num_groups", 1, context)
    # every level's channels are base * 2^l, so base divisible by num_groups is every group_norm's rule
    if plan.norm == UNET_NORM_GROUP and plan.base % plan.groups != 0:
        raise Error("base_channels must be divisible by num_groups")
    return plan^


def unet_input_shape(plan: UNetPlan) raises -> PythonObject:
    """The model's input_shape, (in_channels, height, width)."""
    return Python.tuple(plan.in_channels, plan.height, plan.width)


def _unet_add(mut mods: NativeModules, model: PythonObject, kind: String, layer_args: PythonObject,
              keywords: PythonObject, context: PythonObject) raises -> Int:
    """Append one layer through `sequential_add` (as `model.add(kind, *layer_args)`); its index in the model."""
    var nk = sequential_keys()
    _ = sequential_add(mods, model, PythonObject(kind), layer_args, keywords, context)
    return len(py_item(sequential_fields(model), nk[].k__layers)) - 1


def _unet_double(mut mods: NativeModules, model: PythonObject, plan: UNetPlan, channels: Int,
                 keywords: PythonObject, context: PythonObject) raises -> Int:
    """[conv2d(c, 3, padding=1), norm(c), relu] twice; the index of the last relu."""
    var last = -1
    var bias = plan.norm == UNET_NORM_NONE
    for _ in range(2):  # driver-loop: over the two convolutions of a level (model structure, no data)
        _ = _unet_add(mods, model, "conv2d", Python.tuple(channels, 3, 1, 1, bias, 1), keywords, context)
        if plan.norm == UNET_NORM_BATCH:
            _ = _unet_add(mods, model, "batch_norm2d", Python.tuple(channels, 1e-5, 0.1), keywords, context)
        elif plan.norm == UNET_NORM_GROUP:
            _ = _unet_add(mods, model, "group_norm", Python.tuple(plan.groups, channels, 1e-5, True), keywords,
                          context)
        elif plan.norm == UNET_NORM_INSTANCE:
            _ = _unet_add(mods, model, "instance_norm2d", Python.tuple(channels, 1e-5, 0.1, True, False), keywords,
                          context)
        last = _unet_add(mods, model, "relu", Python.tuple(), keywords, context)
    return last


def sequential_unet_layers(mut mods: NativeModules, model: PythonObject, plan: UNetPlan,
                           context: PythonObject) raises:
    """Append the U-Net of `plan` to `model` (a Sequential just constructed with unet_input_shape(plan))."""
    var keywords = Python.dict()
    var skips = List[Int]()
    for level in range(plan.depth + 1):  # driver-loop: over the encoder levels (model structure, no data)
        if level > 0:
            _ = _unet_add(mods, model, "max_pool2d", Python.tuple(2, PythonObject(None)), keywords, context)
        var skip = _unet_double(mods, model, plan, plan.base << level, keywords, context)
        if level < plan.depth:
            skips.append(skip)
    for step in range(plan.depth):  # driver-loop: over the decoder levels (model structure, no data)
        var level = plan.depth - 1 - step
        var channels = plan.base << level
        var up: Int
        if plan.transposed:
            up = _unet_add(mods, model, "conv_transpose2d", Python.tuple(channels, 2, 2, 0, 0, 1, True, 1), keywords,
                           context)
        else:
            up = _unet_add(mods, model, "upsample", Python.tuple(PythonObject(None), 2, "bilinear", True), keywords,
                           context)
        _ = _unet_add(mods, model, "concat", Python.tuple(Python.list(skips[level], up), 0), keywords, context)
        _ = _unet_double(mods, model, plan, channels, keywords, context)
    var output = _unet_add(mods, model, "conv2d", Python.tuple(plan.out_channels, 1, 1, 0, True, 1), keywords, context)
    # decisions-fix-1: the final convolution's scalar (unused by a convolution) marks the builder's model, so its
    # description admits the (C, *spatial) output before compile (SEQUENTIAL_UNET_OUTPUT_MARK; once compiled, the
    # loss decides: dice or dice_ce). The layer record is (code, a0, a1, scalar, arguments), as sequential_append
    # stores it.
    var nk = sequential_keys()
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var record = py_item(layers, PythonObject(output))
    py_setitem(layers, PythonObject(output), Python.tuple(record[0], record[1], record[2],
                                                         PythonObject(SEQUENTIAL_UNET_OUTPUT_MARK), record[4]))
