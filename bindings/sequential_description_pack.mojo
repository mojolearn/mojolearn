# SPDX-License-Identifier: Apache-2.0
"""Native Sequential model-description and option metadata."""
# The PACK half of the former `bindings/sequential_description.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/sequential_description_unpack.mojo`.
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from std.memory import bitcast
from std.math import isfinite  # nn-activations
from std.python import Python, PythonObject
from bindings.sequential_admission_door import sequential_integer, sequential_admit_value
from bindings.py_balanced import py_call, py_contains, py_fields, py_setitem, py_type
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put


from bindings.sequential_description_unpack import (
    SequentialDescription,
    _integer,
    _positive,
    sequential_append,
    sequential_fields,
)
from bindings.sequential_keys_unpack import sequential_keys
from bindings.nn_optim_compile_pack import nn_optim_compile_words
from bindings.nn_optim_compile_pack import NN_X_FULL, NN_X_LOG_INPUT, NN_X_MARGIN  # lane p090n-optim
from autograd.nn_optim import NN_SCHED_LINEAR  # lane p090n-optim
from bindings.py_balanced import py_item
# nn-blocks-pgseq begin
from bindings.nn_pgseq_compile_pack import pgseq_compile_groups
# nn-blocks-pgseq end
# decisions-fix-1: the segmentation output word of a description ending in a convolution (_segmentation_output).
# autograd/model.mojo is already in this module's closure (nn_pgseq_compile_pack imports parse_model).
from bindings.py_balanced import py_get
from autograd.model import LAYER_CONV1D, LAYER_CONV2D, SPEC2_HEADER, SPEC2_RECORD, SPEC2_SEG_OUTPUT
from autograd.model import parse_model_v2  # lane nn-layers-3d: _sample_shape_here
from autograd.nn_conv3d_layers import LAYER_CONV3D  # lane nn-layers-3d: a 3-D segmentation output

# decisions-fix-1: the scalar of a UNet builder's final convolution (a convolution's scalar is otherwise 0.0 and
# read by nothing): the model is a segmentation model before it is compiled (bindings/sequential_unet_unpack.mojo).
comptime SEQUENTIAL_UNET_OUTPUT_MARK: Float64 = 1.0


def _shape(mut mods: NativeModules, value: PythonObject, name: String, infer: Bool, context: PythonObject) raises -> PythonObject:
    var b = mods.module("builtins")
    var source = py_call(b.tuple, value)
    sequential_admit_value(mods, source, context)
    if len(source) < 1 or len(source) > 6:
        raise Error(name + " must list 1 to 6 dimensions")
    var out = Python.list()
    for k in range(len(source)):  # driver-loop: over at most six shape arguments
        if not _integer(source[k], context) or not (
            Bool(py=source[k] >= PythonObject(1)) or (infer and Bool(py=source[k] == PythonObject(-1)))):
            raise Error(name + " must hold positive integers" + (" or -1" if infer else ""))
        _ = py_call(out.append, py_call(b.int, source[k]))
    return out


# nn-conv3d begin
def _triple(mut mods: NativeModules, value: PythonObject, name: String, low: Int, context: PythonObject) raises -> Int:
    """A 3-D layer's window, step, padding or dilation: an integer, or a tuple or list of three (depth,
    height, width), each >= low and at most 1023, packed as autograd/nn_conv3d.mojo dhw_pack."""
    var b = mods.module("builtins")
    var d: Int
    var h: Int
    var w: Int
    if _integer(value, context):
        d = _positive(value, name, low, context)
        h = d
        w = d
    else:
        if not (Bool(py=py_call(b.isinstance, value, b.tuple)) or Bool(py=py_call(b.isinstance, value, b.list))):
            raise Error(name + " must be an integer or a tuple of three integers")
        var source = py_call(b.tuple, value)
        sequential_admit_value(mods, source, context)
        if len(source) != 3:
            raise Error(name + " must be an integer or a tuple of three integers")
        d = _positive(source[0], name, low, context)
        h = _positive(source[1], name, low, context)
        w = _positive(source[2], name, low, context)
    if d > 1023 or h > 1023 or w > 1023:
        raise Error(name + " must be at most 1023")
    return d | (h << 10) | (w << 20)


# nn-3d-infer begin
def _flip_dims_mask(mut mods: NativeModules, value: PythonObject, context: PythonObject) raises -> Int:
    """flip's `dims` (an integer or a tuple or list of integers, torch.flip's, counted with the batch axis) as one
    word: bit d - 1 for a dim d >= 1 (sample axis d - 1), bit 8 + (-d - 1) for a dim d <= -1 (counted from the
    last axis); autograd/model_blocks.mojo flip_sample_mask resolves it against the sample's rank."""
    var b = mods.module("builtins")
    var items: PythonObject
    if _integer(value, context):
        items = Python.tuple(value)
    else:
        if not (Bool(py=py_call(b.isinstance, value, b.tuple)) or Bool(py=py_call(b.isinstance, value, b.list))):
            raise Error("dims must be an integer or a tuple of integers")
        items = py_call(b.tuple, value)
        sequential_admit_value(mods, items, context)
    if len(items) < 1:
        raise Error("dims must name at least one axis")
    var mask = 0
    for k in range(len(items)):  # driver-loop: over at most eight flip axes (model structure)
        if not _integer(items[k], context):
            raise Error("dims must hold integers")
        var d = Int(py=py_call(b.int, items[k]))
        if d == 0:
            raise Error("dims: 0 is the batch axis; flip the sample axes (1 for the first)")
        if d > 8 or d < -8:
            raise Error("dims must lie in [-8, 8]")
        var bit = (d - 1) if d > 0 else (8 - d - 1)
        if (mask >> bit) & 1 == 1:
            raise Error("dims: an axis is given twice")
        mask |= 1 << bit
    return mask
# nn-3d-infer end


comptime _UNIT_DILATION = 1 + (1 << 10) + (1 << 20)  # a packed triple (1, 1, 1): avg_pool3d's windows


def _half_of_window(kernel: Int, padding: Int, dilation: Int) -> Bool:
    """True when every axis's padding is at most half of the effective window, PyTorch's pooling rule
    pad <= ((kernel_size - 1) * dilation + 1) // 2 (torch/_meta_registrations.py:5170-5177); `dilation` is a
    packed triple like the others."""
    for k in range(3):  # small-loop(3: depth, height, width)
        var shift = 10 * k
        var kk = (kernel >> shift) & 1023
        var dd = (dilation >> shift) & 1023
        if ((padding >> shift) & 1023) > ((kk - 1) * dd + 1) // 2:
            return False
    return True
# nn-conv3d end


# nn-layers-3d begin (2026-11-29) ---------------------------------------------------------------------------------
def _ct3_small(packed: Int, name: String) raises -> Int:
    """A conv_transpose3d's output_padding or dilation: _triple's 10-bit triple repacked as 7-bit
    (autograd/nn_layers3d.mojo ct3_pack), each value at most 127."""
    var out = 0
    for k in range(3):  # small-loop(3: depth, height, width)
        var v = (packed >> (10 * k)) & 1023
        if v > 127:
            raise Error(name + " must be at most 127")
        out |= v << (7 * k)
    return out


def _bn_layer(mut mods: NativeModules, kind: String, supplied: PythonObject, keywords: PythonObject, dims: Int,
              b: PythonObject, context: PythonObject, mut a0: PythonObject, mut a1: PythonObject,
              mut f: PythonObject, mut args: PythonObject) raises:
    """batch_norm1d / 2d / 3d's admission (lane seq-blocks-3's branch, moved here whole): a1 carries the
    momentum's float32 bits, a2 the public name's dims."""
    # torch.nn.BatchNorm1d / 2d / 3d's arguments (torch/nn/modules/batchnorm.py:41-44): affine and
    # track_running_stats accepted by name, only their defaults (True) built (lane api-gaps-nn)
    var options = _arguments(mods, kind, supplied, keywords,
                             Python.tuple("num_features", "eps", "momentum", "affine", "track_running_stats"),
                             Python.tuple(None, 1e-5, 0.1, True, True), 1)
    var channels = _positive(options[0], "num_features", 1, context)
    if not Bool(py=options[1] > PythonObject(0)):
        raise Error("eps must be positive")
    if not Bool(py=options[3]):
        raise Error("affine=False is not supported: the layer learns a scale and shift (weight and bias)")
    if not Bool(py=options[4]):
        raise Error("track_running_stats=False is not supported: predict normalizes with the running statistics")
    if options[2] is None:
        raise Error("momentum=None (a cumulative average) is not supported; give a momentum in [0, 1]")
    if not (Bool(py=options[2] >= PythonObject(0)) and Bool(py=options[2] <= PythonObject(1))):
        raise Error("momentum must be in [0, 1]")
    f = py_call(b.float, options[1])
    var bits = Int(bitcast[DType.int32](Float32(Float64(py=py_call(b.float, options[2])))))
    a0 = PythonObject(channels)
    a1 = PythonObject(bits)
    args = Python.list(channels, bits, dims, 0, 0, 0)


def _in_layer(mut mods: NativeModules, kind: String, supplied: PythonObject, keywords: PythonObject, dims: Int,
              b: PythonObject, context: PythonObject, mut a0: PythonObject, mut a1: PythonObject,
              mut f: PythonObject, mut args: PythonObject) raises:
    """instance_norm1d / 2d / 3d's admission (lane nn-norms' branch, moved here whole; PyTorch's arguments and
    defaults)."""
    var options = _arguments(mods, kind, supplied, keywords,
                             Python.tuple("num_features", "eps", "momentum", "affine", "track_running_stats"),
                             Python.tuple(None, 1e-5, 0.1, False, False), 1)
    var ichannels = _positive(options[0], "num_features", 1, context)
    if not Bool(py=options[1] > PythonObject(0)):
        raise Error("eps must be positive")
    if options[2] is None:
        raise Error("momentum=None (a cumulative average) is not supported; give a momentum in [0, 1]")
    if not (Bool(py=options[2] >= PythonObject(0)) and Bool(py=options[2] <= PythonObject(1))):
        raise Error("momentum must be in [0, 1]")
    f = py_call(b.float, options[1])
    var ibits = Int(bitcast[DType.int32](Float32(Float64(py=py_call(b.float, options[2])))))
    a0 = PythonObject(ichannels)
    a1 = PythonObject(ibits)
    args = Python.list(ichannels, ibits, dims, 1 if Bool(py=options[3]) else 0, 1 if Bool(py=options[4]) else 0, 0)


def _up3_layer(mut mods: NativeModules, options: PythonObject, mode: Int, b: PythonObject, context: PythonObject,
               mut a0: PythonObject, mut a1: PythonObject, mut f: PythonObject, mut args: PythonObject) raises:
    """upsample3d's words (autograd/nn_layers3d.mojo LAYER_UPSAMPLE3D) from (size, scale_factor, mode,
    align_corners): size an integer (every axis) or a (depth, height, width) triple; scale_factor one positive
    number, the same on every axis."""
    if (options[0] is None) == (options[1] is None):
        raise Error("upsample3d takes either size or scale_factor")
    var align = 0
    if options[3] is not None:
        if mode == 0:
            raise Error("align_corners can only be set with mode 'trilinear'")
        align = 1 if Bool(py=options[3]) else 0
    var od = 0
    var oh = 0
    var ow = 0
    if options[0] is not None:
        if _integer(options[0], context):
            od = _positive(options[0], "size", 1, context)
            oh = od
            ow = od
        else:
            if not Bool(py=py_call(b.isinstance, options[0], Python.tuple(b.tuple, b.list))):
                raise Error("size must be an integer or a (depth, height, width) triple of integers")
            var items = py_call(b.tuple, options[0])
            sequential_admit_value(mods, items, context)
            if len(items) != 3:
                raise Error("size must be an integer or a (depth, height, width) triple of integers")
            od = _positive(items[0], "size", 1, context)
            oh = _positive(items[1], "size", 1, context)
            ow = _positive(items[2], "size", 1, context)
    else:
        if not Bool(py=py_call(b.isinstance, options[1], Python.tuple(b.int, b.float))) or Bool(
                py=py_call(b.isinstance, options[1], b.bool)) or not Bool(py=options[1] > PythonObject(0)):
            raise Error("scale_factor must be one positive number (the same on every axis; give size for "
                        + "different output sizes per axis)")
        f = py_call(b.float, options[1])
    a0 = PythonObject(od)
    a1 = PythonObject(oh)
    args = Python.list(od, oh, ow, mode, align, 0)


def _afno_layer(mut mods: NativeModules, kind: String, supplied: PythonObject, keywords: PythonObject,
                b: PythonObject, context: PythonObject, mut a0: PythonObject, mut a1: PythonObject,
                mut f: PythonObject, mut args: PythonObject) raises:
    """afno2d's admission (lane fft-3): FourCastNet's AFNO2D arguments, its names and defaults. a0 hidden_size,
    a1 num_blocks; the words (hidden_size, num_blocks, hidden_size_factor, hard_thresholding_fraction's float32
    bits, 0, 0); f sparsity_threshold (autograd/nn_afno.mojo LAYER_AFNO2D checks them against the input)."""
    var options = _arguments(mods, kind, supplied, keywords,
                             Python.tuple("hidden_size", "num_blocks", "sparsity_threshold",
                                          "hard_thresholding_fraction", "hidden_size_factor"),
                             Python.tuple(None, 8, 0.01, 1, 1), 1)
    var hidden = _positive(options[0], "hidden_size", 1, context)
    var blocks = _positive(options[1], "num_blocks", 1, context)
    var factor = _positive(options[4], "hidden_size_factor", 1, context)
    if hidden % blocks != 0:
        raise Error("hidden_size " + String(hidden) + " should be divisible by num_blocks " + String(blocks))
    if not Bool(py=options[2] >= PythonObject(0)):
        raise Error("sparsity_threshold must be non-negative")
    if not (Bool(py=options[3] >= PythonObject(0)) and Bool(py=options[3] <= PythonObject(1))):
        raise Error("hard_thresholding_fraction must be in [0, 1]")
    f = py_call(b.float, options[2])
    var bits = Int(bitcast[DType.int32](Float32(Float64(py=py_call(b.float, options[3])))))
    a0 = PythonObject(hidden)
    a1 = PythonObject(blocks)
    args = Python.list(hidden, blocks, factor, bits, 0, 0)


def _sample_shape_here(mut mods: NativeModules, model: PythonObject, b: PythonObject) raises -> PythonObject:
    """The per-sample shape the model's layers so far give, or None when the model has no input_shape: its
    description with a flatten and a linear(1) appended (so a partial model parses) through parse_model_v2, the
    parse every fit runs. Only the layer-object path of Sequential.add calls it, once per added object."""
    var nk = sequential_keys()
    var fields = sequential_fields(model)
    var shape = py_item(fields, nk[].k_input_shape)
    if shape is None:
        return PythonObject(None)
    var layers = py_item(fields, nk[].k__layers)
    var count = len(layers)
    if count == 0:
        return py_call(b.tuple, shape)
    var probe = py_call(b.list, layers)
    _ = py_call(probe.append, Python.tuple(_CODE_FLATTEN, 0, 0, 0.0, Python.tuple(0, 0, 0, 0, 0, 0)))
    _ = py_call(probe.append, Python.tuple(_CODE_LINEAR, 1, 1, 0.0, Python.tuple(1, 1, 0, 0, 0, 0)))
    var description = SequentialDescription(mods, probe, 0, py_call(b.tuple, shape))
    var ptab = List[Float32]()
    for v in description.scalars:  # driver-loop: over the layers' scalars (description metadata)
        ptab.append(Float32(v))
    var spec = parse_model_v2(description.program, ptab)
    var o = spec.out_shape[count - 1]
    var out = Python.list()
    for k in range(o.ndim):  # small-loop(the sample rank, at most 7)
        _ = py_call(out.append, PythonObject(o.d[k]))
    return py_call(b.tuple, out)


def _add_layer_object(mut mods: NativeModules, model: PythonObject, layer: PythonObject, supplied: PythonObject,
                      keywords: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    """Sequential.add(layer) for a layer object (python/mojolearn/_x_sequence_layers.py): its recorded kind and
    arguments are added through Sequential.add's own body (_sequential_add_named), after its in_channels is checked
    against the channels its input has (_sample_shape_here). An Upsample takes the 3-D kind when its input is a
    (channels, depth, height, width) sample. The record, written at the object's construction, is
    (kind, in_channels or None, arguments, keywords, rank-chosen, class name, 3-D kind)."""
    var nk = sequential_keys()
    var classes = py_get(context, nk[].k_layer_spec_classes)
    if classes is None or not py_contains(classes, py_type(layer)):
        raise Error("kind must name a supported Sequential layer")
    var spec = py_get(py_fields(layer), nk[].k__sequential_layer)
    if spec is None:
        raise Error("kind must name a supported Sequential layer")
    var name = String(py=spec[5])
    if len(supplied) != 0 or len(keywords) != 0:
        raise Error("TypeError: Sequential.add(" + name + "(...)) takes the layer alone; its arguments are the "
                    + "layer's own")
    var kind = String(py=spec[0])
    var in_channels = spec[1]
    var by_rank = Bool(py=spec[4])
    var shape = PythonObject(None)
    if in_channels is not None or by_rank:
        try:
            shape = _sample_shape_here(mods, model, b)
        except error:
            # lane conv3d-direct-1: the layers so far do not parse as a model of their own (a container whose
            # sources come later, a reference the parse refuses): refused in words that name the cause and the way
            # round it, never the bare parse error
            raise Error(name + ": the layer's input is read when it is added, and the layers so far do not form a "
                        + "model on their own (" + String(error) + "); add the layer by its method (Sequential."
                        + kind + "), which takes its input when the whole model is built")
    if in_channels is not None:
        if shape is None:
            raise Error(name + ": in_channels is checked against the layer's input when it is added: give the "
                        + "Sequential an input_shape, or add the layer by its method (Sequential." + kind
                        + "), which takes the channels from its input")
        var channels = Int(py=shape[0])
        if channels != Int(py=in_channels):
            raise Error(name + ": in_channels=" + String(Int(py=in_channels)) + " but its input has "
                        + String(channels) + " channels")
    if by_rank and shape is not None and len(shape) == 4:
        kind = String(py=spec[6])
    return _sequential_add_named(mods, model, kind, spec[2], spec[3], b, context)
# nn-layers-3d end


def _arguments(mut mods: NativeModules, kind: String, supplied: PythonObject, keywords: PythonObject,
               names: PythonObject, defaults: PythonObject, required: Int) raises -> PythonObject:
    var b = mods.module("builtins")
    if len(supplied) > len(names):
        raise Error("TypeError: " + kind + " received too many positional arguments")
    var result = py_call(b.list, defaults)
    for k in range(len(supplied)):  # driver-loop: over the layer's bounded positional options
        py_setitem(result, k, supplied[k])
    var keys = py_call(b.tuple, keywords)
    for k in range(len(keys)):  # driver-loop: over the layer's bounded keyword options
        var found = False
        for j in range(len(names)):  # driver-loop: over the layer's option names
            if Bool(py=keys[k] == names[j]):
                if j < len(supplied):
                    raise Error("TypeError: " + kind + " received an argument twice")
                py_setitem(result, j, keywords[keys[k]])
                found = True
        if not found:
            raise Error("TypeError: " + kind + " received an unknown keyword")
    for k in range(required):  # driver-loop: over required layer options
        if k >= len(supplied) and not py_contains(keywords, names[k]):
            raise Error("TypeError: " + kind + " is missing " + String(names[k]))
    return result


def sequential_add(mut mods: NativeModules, model: PythonObject, kind_arg: PythonObject, supplied: PythonObject,
                   keywords: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = mods.module("builtins")
    if not Bool(py=py_call(b.isinstance, kind_arg, b.str)):
        # lane nn-layers-3d: a layer object (mojolearn.Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample), on
        # this refusal path only; anything else is refused with the words of before
        return _add_layer_object(mods, model, kind_arg, supplied, keywords, b, context)
    return _sequential_add_named(mods, model, String(kind_arg.lower()), supplied, keywords, b, context)


@always_inline
def _sequential_add_named(mut mods: NativeModules, model: PythonObject, kind: String, supplied: PythonObject,
                          keywords: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    """Sequential.add's body for a layer named `kind` (lower case). Split from sequential_add by lane nn-layers-3d
    so the layer-object path calls it without recursion; the same checks and records in the same order. Inlined
    (lane conv3d-direct-1) so a named add makes no call the body of before did not make."""
    var nk = sequential_keys()
    var codes = py_item(context, nk[].k_layer_codes)
    if not py_contains(codes, kind):
        raise Error("kind must name a supported Sequential layer")
    var code = codes[kind]
    var a0 = PythonObject(0)
    var a1 = PythonObject(0)
    var f = PythonObject(0.0)
    var args = PythonObject(None)
    if kind == "linear":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("units", "bias"), Python.tuple(None, True), 1)
        if not _integer(options[0], context) or Bool(py=options[0] < PythonObject(1)):
            raise Error("units must be a positive integer")
        a0 = py_call(b.int, options[0])
        a1 = PythonObject(1 if Bool(py=options[1]) else 0)
    elif kind == "layer_norm":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("eps"), Python.tuple(1e-5), 0)
        if not Bool(py=options[0] > PythonObject(0)):
            raise Error("eps must be positive")
        f = py_call(b.float, options[0])
    elif kind == "dropout":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("p"), Python.tuple(None), 1)
        if not (Bool(py=options[0] >= PythonObject(0)) and Bool(py=options[0] < PythonObject(1))):
            raise Error("p must be in [0, 1)")
        f = py_call(b.float, options[0])
    elif kind == "residual":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("source"), Python.tuple(-1), 0)
        if not _integer(options[0], context):
            raise Error("source must be -1 or the index of an earlier layer")
        a0 = py_call(b.int, options[0])
    elif kind == "reshape" or kind == "permute":
        var name = "shape" if kind == "reshape" else "axes"
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple(name), Python.tuple(None), 1)
        if kind == "reshape":
            args = _shape(mods, options[0], name, True, context)
        else:
            var source = py_call(b.tuple, options[0])
            if len(source) < 1 or len(source) > 6:
                raise Error("axes must list 1 to 6 axes")
            args = Python.list()
            for k in range(len(source)):  # driver-loop: over a sample's axis permutation
                _ = py_call(args.append, _positive(source[k], "axes", 0, context))
        while len(args) < 6:  # driver-loop: over unused description argument slots
            _ = py_call(args.append, 0 if kind == "reshape" else -1)
    elif kind == "conv2d":
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("out_channels", "kernel_size", "stride", "padding", "bias", "groups"),
            Python.tuple(None, None, 1, 0, True, 1), 2)
        var oc = _positive(options[0], "out_channels", 1, context)
        var kernel = _positive(options[1], "kernel_size", 1, context)
        var stride = _positive(options[2], "stride", 1, context)
        var padding = _positive(options[3], "padding", 0, context)
        var groups = _positive(options[5], "groups", 1, context)
        a0 = PythonObject(oc)
        a1 = PythonObject(kernel)
        args = Python.list(oc, kernel, stride, padding, 1 if Bool(py=options[4]) else 0, groups)
    elif kind == "max_pool2d" or kind == "avg_pool2d":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("kernel_size", "stride"), Python.tuple(None, None), 1)
        var kernel = _positive(options[0], "kernel_size", 1, context)
        var stride = kernel if options[1] is None else _positive(options[1], "stride", 1, context)
        a0 = PythonObject(kernel)
        a1 = PythonObject(stride)
    elif kind == "conv1d":
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("out_channels", "kernel_size", "stride", "padding", "bias", "groups"),
            Python.tuple(None, None, 1, 0, True, 1), 2)
        var oc = _positive(options[0], "out_channels", 1, context)
        var kernel = _positive(options[1], "kernel_size", 1, context)
        var stride = _positive(options[2], "stride", 1, context)
        var padding = _positive(options[3], "padding", 0, context)
        var groups = _positive(options[5], "groups", 1, context)
        a0 = PythonObject(oc)
        a1 = PythonObject(kernel)
        args = Python.list(oc, kernel, stride, padding, 1 if Bool(py=options[4]) else 0, groups)
    elif kind == "max_pool1d" or kind == "avg_pool1d":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("kernel_size", "stride", "padding"),
                                 Python.tuple(None, None, 0), 1)
        var kernel = _positive(options[0], "kernel_size", 1, context)
        var stride = kernel if options[1] is None else _positive(options[1], "stride", 1, context)
        var padding = _positive(options[2], "padding", 0, context)
        if 2 * padding > kernel:
            raise Error("padding must be at most half of kernel_size")
        a0 = PythonObject(kernel)
        a1 = PythonObject(stride)
        args = Python.list(kernel, stride, padding, 0, 0, 0)
    elif kind == "adaptive_avg_pool1d":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("output_size"), Python.tuple(1), 0)
        a0 = PythonObject(_positive(options[0], "output_size", 1, context))
        args = Python.list(a0, 0, 0, 0, 0, 0)
    elif kind == "branch":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("source"), Python.tuple(-1), 0)
        if not _integer(options[0], context):
            raise Error("source must be -1 or the index of an earlier layer")
        a0 = py_call(b.int, options[0])
        args = Python.list(a0, 0, 0, 0, 0, 0)
    elif kind == "concat":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("sources", "axis"),
                                 Python.tuple(None, 0), 1)
        var sources = py_call(b.tuple, options[0])
        f = py_call(b.float, PythonObject(_positive(options[1], "axis", 0, context)))
        if len(sources) < 1 or len(sources) > 6:
            raise Error("sources must list 1 to 6 layers")
        args = Python.list()
        for k in range(len(sources)):  # driver-loop: over at most six concat sources
            if not _integer(sources[k], context) or Bool(py=sources[k] < PythonObject(-1)):
                raise Error("sources must hold -1 or indices of earlier layers")
            _ = py_call(args.append, py_call(b.int, sources[k]))
        while len(args) < 6:  # driver-loop: over unused description argument slots
            _ = py_call(args.append, -2)
        a0 = args[0]
        a1 = args[1]
    elif kind == "silu" or kind == "softplus":
        if len(supplied) != 0 or len(keywords) != 0:
            raise Error("TypeError: " + kind + " takes no arguments")
        args = Python.list(0, 0, 0, 0, 0, 0)
    elif kind == "gelu":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("approximate"), Python.tuple("none"), 0)
        var form = String(py_call(b.str, options[0]))
        if form != "none" and form != "tanh":
            raise Error("approximate must be 'none' or 'tanh'")
        a0 = PythonObject(1 if form == "tanh" else 0)
        args = Python.list(a0, 0, 0, 0, 0, 0)
    elif kind == "rms_norm":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("eps"), Python.tuple(1e-6), 0)
        if not Bool(py=options[0] > PythonObject(0)):
            raise Error("eps must be positive")
        f = py_call(b.float, options[0])
        args = Python.list(0, 0, 0, 0, 0, 0)
    elif kind == "rotary":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("head_dim", "theta"),
                                 Python.tuple(None, 10000.0), 1)
        a0 = PythonObject(_positive(options[0], "head_dim", 2, context))
        if not Bool(py=options[1] > PythonObject(0)):
            raise Error("theta must be positive")
        f = py_call(b.float, options[1])
        args = Python.list(a0, 0, 0, 0, 0, 0)
    elif kind == "multiply":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("source"), Python.tuple(-1), 0)
        if not _integer(options[0], context):
            raise Error("TypeError: source must be -1 or the index of an earlier layer")
        a0 = py_call(b.int, options[0])
        # refused at add, as the other neural-block layers refuse their arguments (lane nn-fix-3, 2026-11-23:
        # multiply(5) on a model of fewer layers was admitted, since f44fd18ab2); the layer being added is
        # layer len(_layers), so an earlier layer's index is below it
        var here = len(py_item(sequential_fields(model), nk[].k__layers))
        if Int(py=a0) < -1 or Int(py=a0) >= here:
            raise Error("ValueError: source must be -1 or the index of an earlier layer (this layer is "
                        + String(here) + ")")
        args = Python.list(a0, 0, 0, 0, 0, 0)
    elif kind == "narrow":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("axis", "start", "length"),
                                 Python.tuple(None, None, None), 3)
        var axis = _positive(options[0], "axis", 0, context)
        var start = _positive(options[1], "start", 0, context)
        var length = _positive(options[2], "length", 1, context)
        a0 = PythonObject(axis)
        a1 = PythonObject(start)
        args = Python.list(axis, start, length, 0, 0, 0)
    elif kind == "embedding":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("num_embeddings", "embedding_dim"),
                                 Python.tuple(None, None), 2)
        var num = _positive(options[0], "num_embeddings", 1, context)
        var dim = _positive(options[1], "embedding_dim", 1, context)
        a0 = PythonObject(num)
        a1 = PythonObject(dim)
        args = Python.list(num, dim, 0, 0, 0, 0)
    elif kind == "attention":
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("heads", "kv_heads", "rotary", "theta", "window", "causal"),
            Python.tuple(None, None, True, 10000.0, 0, True), 1)
        var heads = _positive(options[0], "heads", 1, context)
        var kv = heads if options[1] is None else _positive(options[1], "kv_heads", 1, context)
        var window = _positive(options[4], "window", 0, context)
        if not Bool(py=options[3] > PythonObject(0)):
            raise Error("theta must be positive")
        f = py_call(b.float, options[3])
        a0 = PythonObject(heads)
        a1 = PythonObject(kv)
        args = Python.list(heads, kv, 1 if Bool(py=options[2]) else 0, window, 1 if Bool(py=options[5]) else 0, 0)
    elif kind == "selective_scan":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("d_state"), Python.tuple(16), 0)
        var states = _positive(options[0], "d_state", 1, context)
        if states != 4 and states != 8 and states != 16:
            raise Error("d_state must be 4, 8 or 16")
        a0 = PythonObject(states)
        args = Python.list(states, 0, 0, 0, 0, 0)
    elif kind == "ssd_scan":
        # Mamba-2 (lane neural-blocks-3): the SSD core, one argument (the heads)
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("heads"), Python.tuple(None), 1)
        var heads = _positive(options[0], "heads", 1, context)
        a0 = PythonObject(heads)
        args = Python.list(heads, 0, 0, 0, 0, 0)
    # Mamba-3 (lane neural-blocks-3-m3)
    elif kind == "trapezoid_scan":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("heads", "d_state"),
                                 Python.tuple(None, None), 2)
        var t_heads = _positive(options[0], "heads", 1, context)
        var t_states = _positive(options[1], "d_state", 1, context)
        a0 = PythonObject(t_heads)
        a1 = PythonObject(t_states)
        args = Python.list(t_heads, t_states, 0, 0, 0, 0)
    # lm_head (lane neural-blocks-3-lm)
    elif kind == "lm_head":
        # p090n-blocks: `tie` names an earlier embedding layer whose table the head reads (words (vocab, tie, 1, 0,
        # 0, 0); an untied head's words are those of before); vocab then defaults to the embedding's
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("vocab", "tie"),
                                 Python.tuple(None, None), 0)
        if options[1] is None:
            if options[0] is None:
                raise Error("TypeError: lm_head is missing vocab")
            var vocab = _positive(options[0], "vocab", 2, context)
            a0 = PythonObject(vocab)
            args = Python.list(vocab, 0, 0, 0, 0, 0)
        else:
            var tlayers = py_item(sequential_fields(model), nk[].k__layers)
            if not _integer(options[1], context) or Bool(py=options[1] < PythonObject(0)) or Bool(
                    py=options[1] >= PythonObject(len(tlayers))):
                raise Error("tie must be the index of an earlier layer")
            var tie = Int(py=options[1])
            var tied = tlayers[tie]
            if Int(py=tied[0]) != Int(py=codes["embedding"]):
                raise Error("tie must name an embedding layer")
            var table_rows = Int(py=tied[4][0])
            if options[0] is not None and _positive(options[0], "vocab", 2, context) != table_rows:
                raise Error("vocab must equal the tied embedding's num_embeddings")
            a0 = PythonObject(table_rows)
            a1 = PythonObject(tie)
            args = Python.list(table_rows, tie, 1, 0, 0, 0)
    # end lm_head
    elif kind == "rnn" or kind == "lstm" or kind == "gru" or kind == "projected_lstm":
        # nn-recurrent begin: PyTorch's num_layers, dropout, bidirectional, and the output (every step's state or
        # the final state); the defaults write the one layer they always wrote (the same description words)
        var names = Python.tuple("hidden_size", "num_layers", "bidirectional", "dropout", "output")
        var defaults = Python.tuple(None, 1, False, 0.0, "sequence")
        var lstm = kind == "lstm" or kind == "projected_lstm"
        if lstm:
            names = Python.tuple("hidden_size", "num_layers", "bidirectional", "dropout", "output", "proj_size")
            defaults = Python.tuple(None, 1, False, 0.0, "sequence", 0)
        var options = _arguments(mods, kind, supplied, keywords, names, defaults, 1)
        var hidden = _positive(options[0], "hidden_size", 1, context)
        var projection = _positive(options[5], "proj_size", 0, context) if lstm else 0
        if projection >= hidden or (kind == "projected_lstm" and projection == 0):
            raise Error("projected LSTM needs 0 < proj_size < hidden_size")
        if projection > 0:
            code = codes["projected_lstm"]
        var cell = 0 if kind == "rnn" else (1 if lstm else 2)
        var stack = _positive(options[1], "num_layers", 1, context)
        if not Bool(py=py_call(b.isinstance, options[2], b.bool)):
            raise Error("bidirectional must be True or False")
        var both = Bool(py=options[2])
        if not (Bool(py=options[3] >= PythonObject(0)) and Bool(py=options[3] < PythonObject(1))):
            raise Error("dropout must be in [0, 1)")
        var form = String(py_call(b.str, options[4])) if Bool(py=py_call(b.isinstance, options[4], b.str)) else String("")
        if form != "sequence" and form != "final":
            raise Error("output must be 'sequence' or 'final'")
        var final = form == "final"
        if stack > 1 or both or final:
            _recurrent_stack(mods, model, code, hidden, cell, stack, both, options[3], final, projection)
            return model
        # nn-recurrent end
        a0 = PythonObject(hidden)
        a1 = PythonObject(cell)
        args = Python.list(hidden, cell, 0, 0, projection, 0)
    elif kind == "batch_norm1d" or kind == "batch_norm2d":
        # lane seq-blocks-3 (autograd/model_blocks.mojo LAYER_BATCH_NORM): a1 carries the momentum's float32 bits
        # (lane nn-layers-3d: the admission moved whole into _bn_layer, shared with batch_norm3d)
        _bn_layer(mods, kind, supplied, keywords, 1 if kind == "batch_norm1d" else 2, b, context, a0, a1, f, args)
    # nn-activations begin: leaky_relu (f negative_slope), elu (f alpha), prelu (a0 num_parameters, a1 the init's
    # float32 bits); identity, mish, hardswish and hardsigmoid take no arguments (the last branch below)
    elif kind == "leaky_relu" or kind == "elu":
        var label = "negative_slope" if kind == "leaky_relu" else "alpha"
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple(label),
                                 Python.tuple(0.01 if kind == "leaky_relu" else 1.0), 0)
        var value = Float64(py=py_call(b.float, options[0]))
        if not isfinite(value) or not isfinite(Float32(value)):
            raise Error(label + " must be a finite number")
        f = PythonObject(value)
        args = Python.list(0, 0, 0, 0, 0, 0)
    elif kind == "prelu":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("num_parameters", "init"),
                                 Python.tuple(1, 0.25), 0)
        var count = _positive(options[0], "num_parameters", 1, context)
        var init = Float32(Float64(py=py_call(b.float, options[1])))
        if not isfinite(init) or not (init > Float32(-1)):
            raise Error("init must be a finite number greater than -1")
        var init_bits = Int(bitcast[DType.int32](init))
        a0 = PythonObject(count)
        a1 = PythonObject(init_bits)
        args = Python.list(count, init_bits, 0, 0, 0, 0)
    # nn-activations end
    # nn-conv3d begin
    elif kind == "conv3d":
        # autograd/nn_conv3d_layers.mojo LAYER_CONV3D: a4 = bias + 2 groups, the triples packed
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "bias"),
            Python.tuple(None, None, 1, 0, 1, 1, True), 2)
        var oc = _positive(options[0], "out_channels", 1, context)
        var kernel = _triple(mods, options[1], "kernel_size", 1, context)
        var stride = _triple(mods, options[2], "stride", 1, context)
        var pad_arg = options[3]
        var same = False
        if Bool(py=py_call(b.isinstance, pad_arg, b.str)):
            var word = String(py_call(b.str, pad_arg))
            if word == "same":
                same = True
            elif word != "valid":
                raise Error("padding must be an integer, a tuple of three integers, 'valid' or 'same'")
            pad_arg = PythonObject(0)
        var padding = _triple(mods, pad_arg, "padding", 0, context)
        var dilation = _triple(mods, options[4], "dilation", 1, context)
        if same:
            # torch.nn.Conv3d padding='same' (torch/nn/modules/conv.py:117,143; F.conv's _pad_same): stride 1, and
            # each axis padded by dilation * (kernel - 1) in total, half on each side; an odd total (torch pads
            # the extra position at the end) is refused, the padding here being symmetric (lane api-gaps-nn)
            if stride != (1 | (1 << 10) | (1 << 20)):
                raise Error("padding='same' is not supported for strided convolutions")
            padding = 0
            for k in range(3):  # small-loop(3: depth, height, width)
                var shift = 10 * k
                var total = ((dilation >> shift) & 1023) * (((kernel >> shift) & 1023) - 1)
                if total % 2 != 0:
                    raise Error("padding='same' needs dilation * (kernel_size - 1) even on every axis (symmetric "
                                + "padding); give the padding as integers")
                padding |= (total // 2) << shift
        var groups = _positive(options[5], "groups", 1, context)
        var with_bias = 1 if Bool(py=options[6]) else 0
        a0 = PythonObject(oc)
        a1 = PythonObject(kernel)
        args = Python.list(oc, kernel, stride, padding, with_bias + 2 * groups, dilation)
    elif kind == "max_pool3d":
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"),
            Python.tuple(None, None, 0, 1, False, False), 1)
        # torch.nn.MaxPool3d's order: return_indices before ceil_mode (torch/nn/modules/pooling.py:56-63)
        if Bool(py=options[4]):
            raise Error("return_indices is not supported: max_pool3d returns the pooled values only")
        var kernel = _triple(mods, options[0], "kernel_size", 1, context)
        var stride = kernel if options[1] is None else _triple(mods, options[1], "stride", 1, context)
        var padding = _triple(mods, options[2], "padding", 0, context)
        var dilation = _triple(mods, options[3], "dilation", 1, context)
        if not _half_of_window(kernel, padding, dilation):
            raise Error("padding must be at most half of kernel_size")
        a0 = PythonObject(kernel)
        a1 = PythonObject(stride)
        args = Python.list(kernel, stride, padding, dilation, 1 if Bool(py=options[5]) else 0, 0)
    elif kind == "avg_pool3d":
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"),
            Python.tuple(None, None, 0, False, True, None), 1)
        var kernel = _triple(mods, options[0], "kernel_size", 1, context)
        var stride = kernel if options[1] is None else _triple(mods, options[1], "stride", 1, context)
        var padding = _triple(mods, options[2], "padding", 0, context)
        if not _half_of_window(kernel, padding, _UNIT_DILATION):
            raise Error("padding must be at most half of kernel_size")
        var divisor = 0 if options[5] is None else _positive(options[5], "divisor_override", 1, context)
        a0 = PythonObject(kernel)
        a1 = PythonObject(stride)
        args = Python.list(kernel, stride, padding, 1 if Bool(py=options[4]) else 0,
                           1 if Bool(py=options[3]) else 0, divisor)
    elif kind == "adaptive_avg_pool3d":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("output_size"), Python.tuple(None), 1)
        var size = _triple(mods, options[0], "output_size", 1, context)
        a0 = PythonObject(size)
        args = Python.list(size, 0, 0, 0, 0, 0)
    # nn-conv3d end
    elif kind == "gated":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("gate", "up"),
                                 Python.tuple(None, None), 2)
        _gated(mods, model, options[0], options[1], context)
        return model
    elif kind == "residual_block":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("body", "shortcut"),
                                 Python.tuple(None, None), 1)
        _residual_block(mods, model, options[0], options[1], context)
        return model
    elif kind == "parallel":
        if len(keywords) != 0:
            raise Error("TypeError: parallel takes its branches as positional arguments")
        _parallel(mods, model, supplied, context)
        return model
    # nn-attention begin
    elif kind == "multihead_attention" or kind == "positional_encoding":
        var layer = _nn_attention_layer(mods, kind, supplied, keywords, context)
        a0 = layer[0]
        a1 = layer[1]
        f = layer[2]
        args = layer[3]
    elif (kind == "transformer_encoder_layer" or kind == "transformer_decoder_layer"
          or kind == "transformer_encoder" or kind == "transformer_decoder"):
        _nn_attention_container(mods, model, kind, supplied, keywords, context)
        return model
    # nn-attention end
    # nn-conv begin
    # lane nn-conv (2026-11-23): layer codes 56..66 (autograd/nn_conv_blocks.mojo has the argument words)
    elif kind == "conv_transpose1d" or kind == "conv_transpose2d":
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("out_channels", "kernel_size", "stride", "padding", "output_padding", "groups", "bias",
                         "dilation"),
            Python.tuple(None, None, 1, 0, 0, 1, True, 1), 2)
        var oc = _positive(options[0], "out_channels", 1, context)
        var kernel = _positive(options[1], "kernel_size", 1, context)
        var stride = _positive(options[2], "stride", 1, context)
        var padding = _positive(options[3], "padding", 0, context)
        var out_pad = _positive(options[4], "output_padding", 0, context)
        var groups = _positive(options[5], "groups", 1, context)
        var dilation = _positive(options[7], "dilation", 1, context)
        if out_pad >= stride:
            raise Error("output_padding must be smaller than stride")
        if oc % groups != 0:
            raise Error("groups must divide out_channels")
        a0 = PythonObject(oc)
        a1 = PythonObject(kernel)
        f = PythonObject(Float64(dilation))
        args = Python.list(oc, kernel, stride, padding, out_pad, 2 * groups + (1 if Bool(py=options[6]) else 0))
    elif kind == "adaptive_avg_pool2d" or kind == "adaptive_max_pool2d":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("output_size"), Python.tuple(None), 1)
        var hw = _nnc_pair(mods, options[0], "output_size", True, context)
        a0 = PythonObject(hw[0])
        a1 = PythonObject(hw[1])
        args = Python.list(hw[0], hw[1], 0, 0, 0, 0)
    elif kind == "adaptive_max_pool1d":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("output_size"), Python.tuple(None), 1)
        a0 = PythonObject(_positive(options[0], "output_size", 1, context))
        args = Python.list(a0, 0, 0, 0, 0, 0)
    elif kind == "global_max_pool":
        if len(supplied) != 0 or len(keywords) != 0:
            raise Error("TypeError: global_max_pool takes no arguments")
        args = Python.list(0, 0, 0, 0, 0, 0)
    elif (kind == "zero_pad1d" or kind == "zero_pad2d" or kind == "constant_pad1d" or kind == "constant_pad2d"
          or kind == "reflection_pad1d" or kind == "reflection_pad2d" or kind == "replication_pad1d"
          or kind == "replication_pad2d"):
        var constant = kind.startswith("constant")
        var value_default = PythonObject(None) if constant else PythonObject(0.0)
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("padding", "value"),
                                 Python.tuple(None, value_default), 2 if constant else 1)
        if not constant and (len(supplied) > 1 or py_contains(keywords, "value")):
            raise Error("TypeError: " + kind + " takes one argument, padding")
        var two = kind.endswith("2d")
        var pads = _nnc_pads(mods, options[0], two, kind.startswith("zero") or constant, context)
        if constant:
            var vb = mods.module("builtins")
            if not Bool(py=py_call(vb.isinstance, options[1], Python.tuple(vb.int, vb.float))) or Bool(
                    py=py_call(vb.isinstance, options[1], vb.bool)):
                raise Error("value must be a number")
            f = py_call(vb.float, options[1])
        a0 = PythonObject(pads[0])
        a1 = PythonObject(pads[1])
        args = Python.list(pads[0], pads[1], pads[2], pads[3], 2 if two else 1, 0)
    elif kind == "upsample":
        var options = _arguments(mods, kind, supplied, keywords,
                                 Python.tuple("size", "scale_factor", "mode", "align_corners"),
                                 Python.tuple(None, None, "nearest", None), 0)
        if (options[0] is None) == (options[1] is None):
            raise Error("upsample takes either size or scale_factor")
        var mode_name = String(py_call(b.str, options[2]))
        var mode = 0 if mode_name == "nearest" else (1 if mode_name == "linear" else (2 if mode_name == "bilinear" else -1))
        if mode < 0:
            if mode_name != "trilinear":
                raise Error("mode must be 'nearest', 'linear', 'bilinear' or 'trilinear'")
            # lane nn-layers-3d: mode 'trilinear' is the 3-D upsampling (upsample3d, layer code 80), admitted on
            # this refusal path only
            _up3_layer(mods, options, 1, b, context, a0, a1, f, args)
            sequential_append(mods, model, codes["upsample3d"], a0, a1, py_call(b.float, f), args)
            return model
        var align = 0
        if options[3] is not None:
            if mode == 0:
                raise Error("align_corners can only be set with mode 'linear' or 'bilinear'")
            align = 1 if Bool(py=options[3]) else 0
        var oh = 0
        var ow = 0
        if options[0] is not None:
            var hw = _nnc_pair(mods, options[0], "size", False, context)
            oh = hw[0]
            ow = hw[1]
        else:
            var sb = mods.module("builtins")
            if not Bool(py=py_call(sb.isinstance, options[1], Python.tuple(sb.int, sb.float))) or Bool(
                    py=py_call(sb.isinstance, options[1], sb.bool)) or not Bool(py=options[1] > PythonObject(0)):
                raise Error("scale_factor must be a positive number")
            f = py_call(sb.float, options[1])
        a0 = PythonObject(oh)
        a1 = PythonObject(ow)
        args = Python.list(oh, ow, mode, align, 0, 0)
    elif kind == "pixel_shuffle" or kind == "pixel_unshuffle":
        var name = "upscale_factor" if kind == "pixel_shuffle" else "downscale_factor"
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple(name), Python.tuple(None), 1)
        a0 = PythonObject(_positive(options[0], name, 1, context))
        a1 = PythonObject(0 if kind == "pixel_shuffle" else 1)
        args = Python.list(a0, a1, 0, 0, 0, 0)
    # nn-conv end
    # nn-norms begin (autograd/model_blocks.mojo LAYER_GROUP_NORM, LAYER_INSTANCE_NORM; PyTorch's arguments and defaults)
    elif kind == "group_norm":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("num_groups", "num_channels", "eps", "affine"),
                                 Python.tuple(None, None, 1e-5, True), 2)
        var groups = _positive(options[0], "num_groups", 1, context)
        var gchannels = _positive(options[1], "num_channels", 1, context)
        if gchannels % groups != 0:
            raise Error("num_channels must be divisible by num_groups")
        if not Bool(py=options[2] > PythonObject(0)):
            raise Error("eps must be positive")
        f = py_call(b.float, options[2])
        a0 = PythonObject(groups)
        a1 = PythonObject(gchannels)
        args = Python.list(groups, gchannels, 1 if Bool(py=options[3]) else 0, 0, 0, 0)
    elif kind == "instance_norm1d" or kind == "instance_norm2d":
        # (lane nn-layers-3d: the admission moved whole into _in_layer, shared with instance_norm3d)
        _in_layer(mods, kind, supplied, keywords, 1 if kind == "instance_norm1d" else 2, b, context, a0, a1, f, args)
    # nn-norms end
    # nn-losses-2 begin: log_softmax (a0 PyTorch's dim, counted with the batch axis; autograd/nn_log_softmax.mojo
    # checks it against the sample's axes when the model is parsed)
    elif kind == "log_softmax":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("dim"), Python.tuple(-1), 0)
        if not _integer(options[0], context):
            raise Error("dim must be an integer axis")
        a0 = py_call(b.int, options[0])
        args = Python.list(a0, 0, 0, 0, 0, 0)
    # nn-losses-2 end
    elif len(supplied) != 0 or len(keywords) != 0:
        # lane conv3d-direct-1: the kinds added after 0.9.0 are tested inside the refusal of before, after every
        # older kind, so an older layer's add makes exactly the compares it made (an argument-less layer: the one
        # length test). Every one of them takes arguments: a bare add of one is appended with zero words and
        # refused when the description is parsed (autograd/nn_layers3d.mojo nn_layers3d_shape, model_blocks
        # BatchNorm / InstanceNorm "dims must be 1, 2 or 3").
        _added_kind(mods, kind, supplied, keywords, b, context, a0, a1, f, args)
    # The description holds the float argument as passed (eps, p, theta, axis), so `layers` and the table read
    # back the user's value; the native model reads it as a Float32 (autograd/model_execution.mojo
    # model_float_words rounds it once, as before), and the saved file keeps both, the float32 word the kernels
    # read and the float64 the user passed (autograd/model_checkpoint.mojo record version 3), so a model saved
    # and loaded has the same layer list and digest_ (lane nn-fix-3, 2026-11-23: before, add rounded it here and
    # layer_norm(0.002) read back 0.0020000000949949026)
    f = py_call(b.float, f)
    sequential_append(mods, model, code, a0, a1, f, args)
    return model


def _added_kind(mut mods: NativeModules, kind: String, supplied: PythonObject, keywords: PythonObject,
                b: PythonObject, context: PythonObject, mut a0: PythonObject, mut a1: PythonObject,
                mut f: PythonObject, mut args: PythonObject) raises:
    """The admission of the kinds added after 0.9.0 (nn-layers-3d, nn-3d-infer, fft-3's afno2d), reached from
    _sequential_add_named's refusal branch only (a kind called with arguments that no older branch matched); an
    unknown kind is refused with the words of before."""
    # nn-layers-3d begin (2026-11-29) (autograd/nn_layers3d.mojo LAYER_CONV_TRANSPOSE3D, LAYER_UPSAMPLE3D;
    # batch_norm3d and instance_norm3d are codes 46 and 55 with dims 3)
    if kind == "conv_transpose3d":
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("out_channels", "kernel_size", "stride", "padding", "output_padding", "groups", "bias",
                         "dilation"),
            Python.tuple(None, None, 1, 0, 0, 1, True, 1), 2)
        var oc = _positive(options[0], "out_channels", 1, context)
        var kernel = _triple(mods, options[1], "kernel_size", 1, context)
        var stride = _triple(mods, options[2], "stride", 1, context)
        var padding = _triple(mods, options[3], "padding", 0, context)
        var out_pad = _ct3_small(_triple(mods, options[4], "output_padding", 0, context), "output_padding")
        var dilation = _ct3_small(_triple(mods, options[7], "dilation", 1, context), "dilation")
        var groups = _positive(options[5], "groups", 1, context)
        if groups > 1023:
            raise Error("groups must be at most 1023")
        if oc % groups != 0:
            raise Error("groups must divide out_channels")
        for k in range(3):  # small-loop(3: depth, height, width)
            if ((out_pad >> (7 * k)) & 127) >= ((stride >> (10 * k)) & 1023):
                raise Error("output_padding must be smaller than stride")
        a0 = PythonObject(oc)
        a1 = PythonObject(kernel)
        args = Python.list(oc, kernel, stride, padding, out_pad | ((1 if Bool(py=options[6]) else 0) << 21),
                           dilation | (groups << 21))
    elif kind == "upsample3d":
        var options = _arguments(mods, kind, supplied, keywords,
                                 Python.tuple("size", "scale_factor", "mode", "align_corners"),
                                 Python.tuple(None, None, "nearest", None), 0)
        var mode_name = String(py_call(b.str, options[2]))
        if mode_name != "nearest" and mode_name != "trilinear":
            raise Error("mode must be 'nearest' or 'trilinear'")
        _up3_layer(mods, options, 0 if mode_name == "nearest" else 1, b, context, a0, a1, f, args)
    elif kind == "batch_norm3d":
        _bn_layer(mods, kind, supplied, keywords, 3, b, context, a0, a1, f, args)
    elif kind == "instance_norm3d":
        _in_layer(mods, kind, supplied, keywords, 3, b, context, a0, a1, f, args)
    # nn-layers-3d end
    # nn-3d-infer begin: flip always takes its dims (the layers without arguments never reach this function)
    elif kind == "flip":
        # torch.flip's dims, counted with the batch axis (dim 0 is the batch and is refused; -1 the last axis):
        # a0 the bit mask of the sample axes, checked against the sample's rank when the model is parsed
        # (autograd/model_blocks.mojo LAYER_FLIP)
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("dims"), Python.tuple(None), 1)
        a0 = PythonObject(_flip_dims_mask(mods, options[0], context))
        args = Python.list(a0, 0, 0, 0, 0, 0)
    # nn-3d-infer end
    # fft-3: afno2d always takes its hidden_size, so it is tested here too, after flip (autograd/nn_afno.mojo)
    elif kind == "afno2d":
        _afno_layer(mods, kind, supplied, keywords, b, context, a0, a1, f, args)
    # nn-extra begin (lane post090-neural-1; autograd/nn_extra.mojo codes 84, 86, 90 .. 94): a0 = 1 marks given
    # arguments (a1 = 1 a given dim), so a bare add, whose words are all zero, takes PyTorch's defaults when the
    # description is parsed; relu6, selu, softsign, tanhshrink and logsigmoid take no arguments (the last branch)
    elif kind == "hardtanh" or kind == "threshold":
        var hard = kind == "hardtanh"
        var options = _arguments(mods, kind, supplied, keywords,
                                 Python.tuple("min_val", "max_val") if hard else Python.tuple("threshold", "value"),
                                 Python.tuple(-1.0, 1.0) if hard else Python.tuple(None, None), 0 if hard else 2)
        var first = Float32(Float64(py=py_call(b.float, options[0])))
        var second = Float32(Float64(py=py_call(b.float, options[1])))
        var pair = "min_val and max_val" if hard else "threshold and value"
        if not isfinite(first) or not isfinite(second):
            raise Error(pair + " must be finite numbers")
        if hard and not (second > first):
            raise Error("max_val must be greater than min_val")
        var second_bits = Int(bitcast[DType.int32](second))
        a0 = PythonObject(1)
        a1 = PythonObject(second_bits)
        f = py_call(b.float, options[0])
        args = Python.list(1, second_bits, 0, 0, 0, 0)
    elif kind == "celu" or kind == "hardshrink" or kind == "softshrink":
        var label = "alpha" if kind == "celu" else "lambd"
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple(label),
                                 Python.tuple(1.0 if kind == "celu" else 0.5), 0)
        var value = Float32(Float64(py=py_call(b.float, options[0])))
        if not isfinite(value):
            raise Error(label + " must be a finite number")
        if kind == "celu" and value == Float32(0):
            raise Error("alpha must not be 0")
        if kind == "softshrink" and value < Float32(0):
            raise Error("lambd must be 0 or greater")
        a0 = PythonObject(1)
        f = py_call(b.float, options[0])
        args = Python.list(1, 0, 0, 0, 0, 0)
    elif kind == "softmin" or kind == "glu":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("dim"), Python.tuple(-1), 0)
        if not _integer(options[0], context):
            raise Error("dim must be an integer axis")
        a0 = py_call(b.int, options[0])
        a1 = PythonObject(1)
        args = Python.list(a0, 1, 0, 0, 0, 0)
    # nn-extra end
    # p090n-blocks begin (autograd/nn_block_kinds.mojo codes 96, 98): mamba1_block and mamba3_block take no
    # arguments (a bare add's zero words are their description)
    elif kind == "mamba2_block":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("dt_limit"),
                                 Python.tuple(Python.tuple(0.0, py_call(b.float, PythonObject("inf")))), 0)
        var lim = options[0]
        if not Bool(py=py_call(b.isinstance, lim, Python.tuple(b.tuple, b.list))) or len(lim) != 2:
            raise Error("dt_limit must be a (lo, hi) pair of floats")
        var lo = Float32(Float64(py=py_call(b.float, lim[0])))
        var hi = Float32(Float64(py=py_call(b.float, lim[1])))
        if not isfinite(lo) or not (lo >= Float32(0)) or not (hi > lo):
            raise Error("dt_limit must be (lo, hi) with 0 <= lo < hi (hi may be inf)")
        var hi_bits = Int(bitcast[DType.int32](hi))
        a1 = PythonObject(hi_bits)
        f = py_call(b.float, lim[0])
        args = Python.list(0, hi_bits, 0, 0, 0, 0)
    elif kind == "transformer_block":
        # TransformerBlock's options under its names and defaults (head_dim is d_model // n_heads; rope_scaling
        # and attn_softcap are refused by name: mojolearn.TransformerBlock takes them)
        var options = _arguments(mods, kind, supplied, keywords,
            Python.tuple("n_heads", "intermediate_size", "n_kv_heads", "window", "rope_theta", "rope_dim",
                         "rope_scaling", "qkv_bias", "o_bias", "norm", "norm_eps", "norm_bias", "mlp", "mlp_bias",
                         "qk_norm", "attn_softcap"),
            Python.tuple(None, None, None, 0, 10000.0, None, None, False, False, "rmsnorm", 1e-6, False, "swiglu",
                         False, False, None), 2)
        var heads = _positive(options[0], "n_heads", 1, context)
        var inter = _positive(options[1], "intermediate_size", 1, context)
        var kv = heads
        if options[2] is not None:
            kv = _positive(options[2], "n_kv_heads", 1, context)
        if heads % kv != 0:
            raise Error("n_heads must be a multiple of n_kv_heads")
        if not _integer(options[3], context) or Bool(py=options[3] < PythonObject(0)):
            raise Error("window must be an integer >= 0")
        var window = Int(py=options[3])
        var theta = Float32(Float64(py=py_call(b.float, options[4])))
        if not isfinite(theta) or not (theta > Float32(0)):
            raise Error("rope_theta must be a finite positive number")
        var rope_dim = 0
        if options[5] is not None:
            rope_dim = _positive(options[5], "rope_dim", 2, context)
            if rope_dim > 0xFFFF:
                raise Error("rope_dim must be at most 65535")
        if options[6] is not None:
            raise Error("ValueError: transformer_block does not take rope_scaling; mojolearn.TransformerBlock does")
        if options[15] is not None:
            raise Error("ValueError: transformer_block does not take attn_softcap; mojolearn.TransformerBlock does")
        var flags = 0
        var bit_names = Python.tuple("qkv_bias", "o_bias", "norm_bias", "mlp_bias", "qk_norm")
        var bit_slots: List[Int] = [7, 8, 11, 13, 14]
        for k in range(5):  # small-loop(5 boolean options): admission, no data
            var v = options[bit_slots[k]]
            if not Bool(py=py_call(b.isinstance, v, b.bool)):
                raise Error(String(bit_names[k]) + " must be True or False")
            if Bool(py=v):
                flags |= 1 << k
        var norm = String(py_call(b.str, options[9])) if Bool(py=py_call(b.isinstance, options[9], b.str)) else String("")
        var nk_kind = 0 if norm == "rmsnorm" else (1 if norm == "layernorm" else (2 if norm == "rmsnorm_offset" else -1))
        if nk_kind < 0:
            raise Error("norm must be 'rmsnorm', 'layernorm' or 'rmsnorm_offset'")
        var mlp = String(py_call(b.str, options[12])) if Bool(py=py_call(b.isinstance, options[12], b.str)) else String("")
        var mk_kind = -1
        if mlp == "swiglu":
            mk_kind = 0
        elif mlp == "gelu":
            mk_kind = 1
        elif mlp == "gelu_tanh":
            mk_kind = 2
        elif mlp == "geglu":
            mk_kind = 3
        elif mlp == "geglu_tanh":
            mk_kind = 4
        if mk_kind < 0:
            raise Error("mlp must be 'swiglu', 'gelu', 'gelu_tanh', 'geglu' or 'geglu_tanh'")
        var eps = Float32(Float64(py=py_call(b.float, options[10])))
        if not isfinite(eps) or not (eps > Float32(0)):
            raise Error("norm_eps must be a finite positive number")
        # autograd/nn_block_kinds.mojo _TF_*: the five flags, the norm (2 bits at 5), the MLP (3 bits at 7),
        # rope_dim (16 bits at 10)
        flags |= (nk_kind << 5) | (mk_kind << 7) | (rope_dim << 10)
        var eps_bits = Int(bitcast[DType.int32](eps))
        a0 = PythonObject(heads)
        a1 = PythonObject(kv)
        f = py_call(b.float, options[4])
        args = Python.list(heads, kv, inter, window, flags, eps_bits)
    # p090n-blocks end
    # p090n-kinds2 begin (autograd/nn_moe.mojo code 99): MoEBlock's arguments under its names and defaults; hidden_size
    # is the input's last axis
    elif kind == "moe":
        var options = _arguments(mods, kind, supplied, keywords,
                                 Python.tuple("intermediate_size", "num_experts", "top_k", "norm_topk_prob",
                                              "hidden_act"),
                                 Python.tuple(None, 8, 2, True, "silu"), 1)
        var inter = _positive(options[0], "intermediate_size", 1, context)
        var experts = _positive(options[1], "num_experts", 1, context)
        var top_k = _positive(options[2], "top_k", 1, context)
        if top_k > experts:
            raise Error("ValueError: top_k must be between 1 and num_experts")
        if not Bool(py=py_call(b.isinstance, options[3], b.bool)):
            raise Error("norm_topk_prob must be True or False")
        if not Bool(py=py_call(b.isinstance, options[4], b.str)) or String(py_call(b.str, options[4])) != "silu":
            raise Error("NotImplementedError: moe supports hidden_act='silu' only (MoEBlock's activation)")
        var renorm = 1 if Bool(py=options[3]) else 0
        a0 = PythonObject(inter)
        a1 = PythonObject(experts)
        args = Python.list(inter, experts, top_k, renorm, 0, 0)
    # p090n-kinds2 end
    # nf-leftovers-2 begin (autograd/nn_graph_kinds.mojo codes 100..104): PyG's GCNConv, SAGEConv, GATConv, GINConv
    # and the FNO's 1-D spectral convolution under their arguments and defaults; in_channels is the input's
    elif kind == "gcn_conv":
        var options = _arguments(mods, kind, supplied, keywords,
                                 Python.tuple("out_channels", "improved", "add_self_loops", "normalize", "bias"),
                                 Python.tuple(None, False, True, True, True), 1)
        var oc = _positive(options[0], "out_channels", 1, context)
        var flags = List[Int]()
        for k in range(1, 5):  # small-loop(4 flags)
            if not Bool(py=py_call(b.isinstance, options[k], b.bool)):
                raise Error("TypeError: gcn_conv's flags must be True or False")
            flags.append(1 if Bool(py=options[k]) else 0)
        a0 = PythonObject(oc)
        a1 = PythonObject(flags[3])
        args = Python.list(oc, flags[3], flags[0], flags[1], flags[2], 0)
    elif kind == "sage_conv":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("out_channels", "bias"),
                                 Python.tuple(None, True), 1)
        var oc = _positive(options[0], "out_channels", 1, context)
        if not Bool(py=py_call(b.isinstance, options[1], b.bool)):
            raise Error("TypeError: bias must be True or False")
        var bias = 1 if Bool(py=options[1]) else 0
        a0 = PythonObject(oc)
        a1 = PythonObject(bias)
        args = Python.list(oc, bias, 0, 0, 0, 0)
    elif kind == "gat_conv":
        var options = _arguments(mods, kind, supplied, keywords,
                                 Python.tuple("out_channels", "heads", "concat", "negative_slope", "add_self_loops",
                                              "bias"),
                                 Python.tuple(None, 1, True, 0.2, True, True), 1)
        var oc = _positive(options[0], "out_channels", 1, context)
        var heads = _positive(options[1], "heads", 1, context)
        if (not Bool(py=py_call(b.isinstance, options[2], b.bool)) or not Bool(py=py_call(b.isinstance, options[4], b.bool))
                or not Bool(py=py_call(b.isinstance, options[5], b.bool))):
            raise Error("TypeError: gat_conv's concat, add_self_loops and bias must be True or False")
        var slope = Float64(py=py_call(b.float, options[3]))
        if not isfinite(slope) or slope < 0.0:
            raise Error("ValueError: negative_slope must be a finite number, 0 or greater")
        var concat = 1 if Bool(py=options[2]) else 0
        var loops = 1 if Bool(py=options[4]) else 0
        var bias = 1 if Bool(py=options[5]) else 0
        a0 = PythonObject(oc)
        a1 = PythonObject(heads)
        f = PythonObject(slope)
        args = Python.list(oc, heads, concat, bias, loops, 0)
    elif kind == "gin_conv":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("hidden_channels", "out_channels", "eps"),
                                 Python.tuple(None, None, 0.0), 2)
        var hidden = _positive(options[0], "hidden_channels", 1, context)
        var oc = _positive(options[1], "out_channels", 1, context)
        var eps = Float64(py=py_call(b.float, options[2]))
        if not isfinite(eps):
            raise Error("ValueError: eps must be a finite number")
        a0 = PythonObject(hidden)
        a1 = PythonObject(oc)
        # the (1 + eps) word: one rounding of the float64 sum, the word mojolearn.neuralops.gin_conv reads
        f = PythonObject(Float64(Float32(1.0 + eps)))
        args = Python.list(hidden, oc, 0, 0, 0, 0)
    elif kind == "spectral_conv1d":
        var options = _arguments(mods, kind, supplied, keywords, Python.tuple("out_channels", "modes"),
                                 Python.tuple(None, None), 2)
        var oc = _positive(options[0], "out_channels", 1, context)
        var modes = _positive(options[1], "modes", 1, context)
        a0 = PythonObject(oc)
        a1 = PythonObject(modes)
        args = Python.list(oc, modes, 0, 0, 0, 0)
    # nf-leftovers-2 end
    else:
        raise Error("TypeError: " + kind + " takes no arguments")


# nn-conv begin
def _nnc_pair(mut mods: NativeModules, value: PythonObject, name: String, keep: Bool,
              context: PythonObject) raises -> Tuple[Int, Int]:
    """(height, width) of an int or a pair (a 1-length tuple: the length); with `keep`, None entries are 0
    (the input's size is kept)."""
    var b = mods.module("builtins")
    if Bool(py=py_call(b.isinstance, value, Python.tuple(b.tuple, b.list))):
        var items = py_call(b.tuple, value)
        if len(items) == 1:
            return (0, _nnc_size(items[0], name, keep, context))
        if len(items) != 2:
            raise Error(name + " must be an integer or a pair of integers")
        return (_nnc_size(items[0], name, keep, context), _nnc_size(items[1], name, keep, context))
    var v = _nnc_size(value, name, keep, context)
    return (v, v)


def _nnc_size(value: PythonObject, name: String, keep: Bool, context: PythonObject) raises -> Int:
    if keep and value is None:
        return 0
    return _positive(value, name, 1, context)


def _nnc_pads(mut mods: NativeModules, value: PythonObject, two: Bool, negative: Bool,
              context: PythonObject) raises -> List[Int]:
    """[left, right, top, bottom] of a padding argument: an int (every side) or PyTorch's tuple
    (left, right) / (left, right, top, bottom). Negative pads crop (constant padding only)."""
    var b = mods.module("builtins")
    var out = List[Int](length=4, fill=0)
    var n = 4 if two else 2
    if Bool(py=py_call(b.isinstance, value, Python.tuple(b.tuple, b.list))):
        var items = py_call(b.tuple, value)
        if len(items) != n:
            raise Error("padding must be an integer or a tuple of " + String(n) + " integers")
        for k in range(n):  # driver-loop: over at most four pad sides
            out[k] = _nnc_pad(items[k], negative, context)
    else:
        var v = _nnc_pad(value, negative, context)
        for k in range(n):  # driver-loop: over at most four pad sides
            out[k] = v
    return out^


def _nnc_pad(value: PythonObject, negative: Bool, context: PythonObject) raises -> Int:
    if not _integer(value, context):
        raise Error("padding must hold integers")
    var v = Int(py=value)
    if v < 0 and not negative:
        raise Error("padding must be non-negative")
    return v
# nn-conv end


# ---------------------------------------------------------------- containers (lane seq-blocks, 2026-11-22)
# A container is written into the model's flat description at add time: its sub-models' layers are
# copied in, with every layer reference renumbered (an index inside a sub-model moves by the copy's
# base; -1, the sub-model's input, becomes the block's input), and joined with branch, residual and
# concat layers (autograd/model.mojo LAYER_BRANCH, LAYER_RESIDUAL, LAYER_CONCAT). Nothing of the
# sub-models runs: they are descriptions only. Codes: 8 residual, 19 branch, 20 concat.
comptime _CODE_RESIDUAL = 8
comptime _CODE_BRANCH = 19
comptime _CODE_CONCAT = 20
# lane neural-blocks: the multiply layer (autograd/model_blocks.mojo LAYER_MULTIPLY) reads an earlier output
comptime _CODE_MULTIPLY = 37
comptime _CODE_LM_HEAD = 45  # p090n-blocks: the tied head's reference is renumbered (autograd/model_blocks.mojo)
# lane nn-layers-3d: the two layers _sample_shape_here appends to a partial model so it parses
comptime _CODE_FLATTEN = 11
comptime _CODE_LINEAR = 1


def _model_layers(mut mods: NativeModules, model: PythonObject, part: PythonObject, what: String) raises -> PythonObject:
    if part is None or py_type(part) is not py_type(model):
        raise Error("TypeError: " + what + " must be a Sequential")
    var nk = sequential_keys()
    return py_item(sequential_fields(part), nk[].k__layers)


def _remap(r: Int, base: Int, entry: Int) -> Int:
    if r == -1:
        return entry
    return r + base


def _emit(mut mods: NativeModules, model: PythonObject, sub: PythonObject, entry: Int) raises -> Int:
    """Copy the sub-model layers `sub` onto the model, reading `entry` (-1 the model input) as their
    input. Returns the index of the last copied layer, `entry` when `sub` is empty."""
    var nk = sequential_keys()
    var b = mods.module("builtins")
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var base = len(layers)
    var count = len(sub)
    for k in range(count):  # driver-loop: over a container's sub-model layers (description only)
        var layer = sub[k]
        var code = Int(py=layer[0])
        var args = py_call(b.list, layer[4])
        var a0 = layer[1]
        var a1 = layer[2]
        if code == _CODE_RESIDUAL or code == _CODE_BRANCH or code == _CODE_MULTIPLY:
            var r = _remap(Int(py=layer[1]), base, entry)
            a0 = PythonObject(r)
            py_setitem(args, 0, r)
        elif code == _CODE_CONCAT:
            for j in range(6):  # driver-loop: over the six concat source slots
                var v = Int(py=args[j])
                if v != -2:
                    py_setitem(args, j, _remap(v, base, entry))
            a0 = args[0]
            a1 = args[1]
        # nn-attention begin: multihead_attention's key/value source (a2; -2 self and -3 an unset memory stay)
        elif code == _NN_CODE_MHA:
            var src = Int(py=args[2])
            if src >= -1:
                py_setitem(args, 2, _remap(src, base, entry))
        # nn-attention end
        # p090n-blocks: a tied lm_head's embedding (a1, when a2 is 1) is a layer of the sub-model
        elif code == _CODE_LM_HEAD and Int(py=args[2]) == 1:
            var tied = _remap(Int(py=args[1]), base, entry)
            py_setitem(args, 1, tied)
            a1 = PythonObject(tied)
        _ = py_call(layers.append, Python.tuple(layer[0], a0, a1, layer[3], py_call(b.tuple, args)))
    return entry if count == 0 else base + count - 1


def _append_code(mut mods: NativeModules, model: PythonObject, code: Int, args: PythonObject) raises -> Int:
    var nk = sequential_keys()
    var b = mods.module("builtins")
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var at = len(layers)
    _ = py_call(layers.append, Python.tuple(PythonObject(code), args[0], args[1], PythonObject(0.0), py_call(b.tuple, args)))
    return at


def _block_entry(mut mods: NativeModules, model: PythonObject) raises -> Int:
    var nk = sequential_keys()
    return len(py_item(sequential_fields(model), nk[].k__layers)) - 1


def _residual_block(mut mods: NativeModules, model: PythonObject, body: PythonObject, shortcut: PythonObject,
                    context: PythonObject) raises:
    var body_layers = _model_layers(mods, model, body, "body")
    if len(body_layers) == 0:
        raise Error("body must hold at least one layer")
    var shortcut_layers = PythonObject(None)
    if shortcut is not None:
        shortcut_layers = _model_layers(mods, model, shortcut, "shortcut")
    var entry = _block_entry(mods, model)
    var body_end = _emit(mods, model, body_layers, entry)
    if shortcut is None:
        _ = _append_code(mods, model, _CODE_RESIDUAL, Python.list(entry, 0, 0, 0, 0, 0))
        return
    _ = _append_code(mods, model, _CODE_BRANCH, Python.list(entry, 0, 0, 0, 0, 0))
    _ = _emit(mods, model, shortcut_layers, entry)
    _ = _append_code(mods, model, _CODE_RESIDUAL, Python.list(body_end, 0, 0, 0, 0, 0))


def _parallel(mut mods: NativeModules, model: PythonObject, branches: PythonObject, context: PythonObject) raises:
    if len(branches) < 1 or len(branches) > 6:
        raise Error("parallel takes 1 to 6 branches")
    var parts = Python.list()
    for k in range(len(branches)):  # driver-loop: over at most six branches (admission before any copy)
        _ = py_call(parts.append, _model_layers(mods, model, branches[k], "each branch"))
    var entry = _block_entry(mods, model)
    var ends = Python.list()
    for k in range(len(parts)):  # driver-loop: over at most six branches
        if len(parts[k]) == 0:
            _ = py_call(ends.append, entry)
            continue
        if k > 0:
            _ = _append_code(mods, model, _CODE_BRANCH, Python.list(entry, 0, 0, 0, 0, 0))
        _ = py_call(ends.append, _emit(mods, model, parts[k], entry))
    while len(ends) < 6:  # driver-loop: over unused concat source slots
        _ = py_call(ends.append, -2)
    _ = _append_code(mods, model, _CODE_CONCAT, ends)


# nn-recurrent begin
comptime _CODE_DROPOUT = 7


def _append_layer(mut mods: NativeModules, model: PythonObject, code: PythonObject, args: PythonObject,
                  f: Float64) raises -> Int:
    """Append one description layer (code, args[0], args[1], f as passed, args); its index."""
    var nk = sequential_keys()
    var b = mods.module("builtins")
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var at = len(layers)
    _ = py_call(layers.append, Python.tuple(code, args[0], args[1], PythonObject(f),
                                            py_call(b.tuple, args)))
    return at


def _recurrent_stack(mut mods: NativeModules, model: PythonObject, code: PythonObject, hidden: Int, cell: Int,
                     stack: Int, both: Bool, dropout: PythonObject, final: Bool, projection: Int) raises:
    """PyTorch's multi-layer, bidirectional recurrent module as description layers (lane nn-recurrent): per layer
    a forward recurrent layer and, when bidirectional, a branch back to the layer's input, a reverse recurrent
    layer (a2 = 1) and a concat of the two on the features; a dropout layer after every layer but the last when
    dropout > 0. With output 'final' the last layer's recurrent layers output their final state (a3 = 1) and
    the concat joins them on the first axis: PyTorch's h_n of that layer, (directions, hidden)."""
    var b = mods.module("builtins")
    var p = Float64(py=py_call(b.float, dropout))
    var entry = _block_entry(mods, model)
    for l in range(stack):  # driver-loop: over the stacked layers (description only)
        var top = l == stack - 1
        var fin = 1 if (final and top) else 0
        var fwd = _append_layer(mods, model, code, Python.list(hidden, cell, 0, fin, projection, 0), 0.0)
        var last = fwd
        if both:
            _ = _append_code(mods, model, _CODE_BRANCH, Python.list(entry, 0, 0, 0, 0, 0))
            var rev = _append_layer(mods, model, code, Python.list(hidden, cell, 1, fin, projection, 0), 0.0)
            last = _append_layer(mods, model, PythonObject(_CODE_CONCAT), Python.list(fwd, rev, -2, -2, -2, -2),
                                 0.0 if fin == 1 else 1.0)
        if not top and p > 0.0:
            last = _append_layer(mods, model, PythonObject(_CODE_DROPOUT), Python.list(0, 0, 0, 0, 0, 0), p)
        entry = last
# nn-recurrent end


def _gated(mut mods: NativeModules, model: PythonObject, gate: PythonObject, up: PythonObject,
           context: PythonObject) raises:
    """gate(h) * up(h) (lane neural-blocks, 2026-11-22): the gate's layers from the block input, a branch
    back to it, the up path's layers, then a multiply by the gate's output (a SwiGLU MLP is
    gated(Sequential().linear(F).silu(), Sequential().linear(F)) then linear(D))."""
    var gate_layers = _model_layers(mods, model, gate, "gate")
    var up_layers = _model_layers(mods, model, up, "up")
    if len(gate_layers) == 0:
        raise Error("gate must hold at least one layer")
    var entry = _block_entry(mods, model)
    var gate_end = _emit(mods, model, gate_layers, entry)
    _ = _append_code(mods, model, _CODE_BRANCH, Python.list(entry, 0, 0, 0, 0, 0))
    _ = _emit(mods, model, up_layers, entry)
    _ = _append_code(mods, model, _CODE_MULTIPLY, Python.list(gate_end, 0, 0, 0, 0, 0))


def sequential_compile(mut mods: NativeModules, model: PythonObject, parts: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = sequential_keys()
    var b = mods.module("builtins")
    # compile's 45 options arrive as two tuples (bindings/mojolearn/_x_sequence_model.py: options 0..19, 20..44;
    # a literal tuple of more than 30 values is built through a list in the wrapper), joined once here
    # (nn-blocks-pgseq: a third tuple holds param_groups and no_decay)
    # lane p090n-optim: a fourth tuple holds this lane's optimizer, schedule, training and loss arguments
    # (bindings/nn_optim_compile_pack.mojo NN_COMPILE_EXTRA)
    if len(parts) != 2 and len(parts) != 3 and len(parts) != 4:
        raise Error("TypeError: compile takes its options as two tuples")
    var options = parts[0] + parts[1]
    var extra = parts[3] if len(parts) == 4 else PythonObject(None)
    var loss = options[0]
    var optimizer = options[1]
    var schedule = options[9]
    if not py_contains(py_item(context, nk[].k_loss_codes), loss):
        raise Error("loss must name a supported Sequential loss")
    if not py_contains(py_item(context, nk[].k_optimizer_codes), optimizer):
        raise Error("optimizer must name a supported Sequential optimizer")
    if not py_contains(py_item(context, nk[].k_schedule_codes), schedule):
        raise Error("schedule must name a supported Sequential schedule")
    var out = Python.dict()
    py_setitem(out, nk[].k_loss, loss)
    py_setitem(out, nk[].k_opt, py_item(context, nk[].k_optimizer_codes)[optimizer])
    py_setitem(out, nk[].k_lr, py_call(b.float, options[2]))
    py_setitem(out, nk[].k_sched, py_item(context, nk[].k_schedule_codes)[schedule])
    # lane nn-optim: every optimizer's words (flags, f1, f2, eps, weight_decay, f7) and the schedule's arguments,
    # with each optimizer's defaults, admitted by the fit's own admission body
    nn_optim_compile_words(out, options, String(optimizer), Int(py=py_item(out, nk[].k_sched)), b, extra)
    py_setitem(out, nk[].k_step_size, py_call(b.int, options[10]))
    # lane p090n-optim: gamma defaults to None, 0.1 here (StepLR, MultiStepLR, ExponentialLR); cyclic's exp_range
    # reads its own default 1.0 into the schedule's words
    py_setitem(out, nk[].k_gamma, PythonObject(0.1) if options[11] is None else py_call(b.float, options[11]))
    # nn-losses begin: one loss scalar word, the Huber delta, the smooth_l1 beta or the bce_with_logits
    # pos_weight (autograd/model.mojo FitConfig.huber_delta); the reduction's code rides in the loss word
    var reduction = options[15]
    if not py_contains(py_item(context, nk[].k_reduction_codes), reduction):
        raise Error("reduction must be 'mean', 'sum' or 'batchmean'")
    var loss_name = String(loss)
    var scalar = options[12]
    if loss_name == "smooth_l1":
        scalar = options[17]
    elif loss_name == "bce_with_logits":
        scalar = options[16]
    # nn-losses-2 begin: ctc's scalar word is the blank index, or -1 - blank with zero_infinity
    # (autograd/nn_ctc.mojo ctc_blank_word); blank is checked against the output's classes at fit
    elif loss_name == "ctc":
        var blank = options[18] if len(options) > 18 else PythonObject(0)
        if not _integer(blank, context) or Bool(py=blank < PythonObject(0)) or Bool(py=blank > PythonObject(16777215)):
            raise Error("blank must be a non-negative integer class index")
        if String(reduction) == "batchmean":
            raise Error("ctc takes reduction='mean' or 'sum'")
        var zero_infinity = Bool(py=options[19]) if len(options) > 19 else False
        var blank_index = Int(py=py_call(b.int, blank))
        scalar = PythonObject(Float64(-1 - blank_index) if zero_infinity else Float64(blank_index))
    # nn-losses-2 end
    # lane p090n-optim: poisson_nll's variant (0 log_input, 1 not, 2 log_input and full, 3 full), hinge_embedding's
    # margin, 1 for bce, soft_margin and multilabel_soft_margin (autograd/model.mojo LOSS_BCE ..)
    elif loss_name == "poisson_nll":
        if extra is None:
            raise Error("TypeError: compile takes poisson_nll's log_input and full in its fourth options tuple")
        var variant = (0 if Bool(py=extra[NN_X_LOG_INPUT]) else 1) + (2 if Bool(py=extra[NN_X_FULL]) else 0)
        scalar = PythonObject(Float64(variant))
    elif loss_name == "hinge_embedding":
        if extra is None:
            raise Error("TypeError: compile takes hinge_embedding's margin in its fourth options tuple")
        scalar = extra[NN_X_MARGIN]
        if scalar is None or py_type(scalar) is b.bool or py_type(scalar) is b.str:
            raise Error("TypeError: margin must be a number")
    elif loss_name == "bce" or loss_name == "soft_margin" or loss_name == "multilabel_soft_margin":
        scalar = PythonObject(1.0)
    # lane p090n-loss2: multi_margin's margin (MultiMarginLoss's, default 1.0, the same `margin` keyword); its p
    # rides in compile's loss words (bindings/nn_optim_compile_pack.mojo)
    elif loss_name == "multi_margin":
        if extra is None:
            raise Error("TypeError: compile takes multi_margin's margin in its fourth options tuple")
        scalar = extra[NN_X_MARGIN]
        if scalar is None or py_type(scalar) is b.bool or py_type(scalar) is b.str:
            raise Error("TypeError: margin must be a number")
    py_setitem(out, nk[].k_huber_delta, py_call(b.float, scalar))
    py_setitem(out, nk[].k_reduction, py_item(context, nk[].k_reduction_codes)[reduction])
    # nn-losses end
    py_setitem(out, nk[].k_tol, py_call(b.float, options[13]))
    py_setitem(out, nk[].k_n_iter_no_change, py_call(b.int, options[14]))
    # nn-blocks-pgseq begin: param_groups and no_decay, admitted and stored once here (none: nothing stored)
    if len(parts) >= 3:
        # lane p090n-optim: parameter groups run the optimizers and schedules before this lane's
        var opt_name = String(optimizer)
        if (parts[2][0] is not None or parts[2][1] is not None) and (
            opt_name == "nadam" or opt_name == "adamax" or opt_name == "radam" or opt_name == "adadelta"
            or Int(py=py_item(out, nk[].k_sched)) >= NN_SCHED_LINEAR
        ):
            raise Error("ValueError: param_groups and no_decay are not available with " + opt_name
                        + " or the schedule " + String(schedule))
        pgseq_compile_groups(out, options, String(optimizer), Int(py=py_item(out, nk[].k_sched)),
                             Int(py=py_item(out, nk[].k_opt)), parts[2][0], parts[2][1], b, context)
    # nn-blocks-pgseq end
    var fields = sequential_fields(model)
    py_setitem(fields, nk[].k__options, out)
    return model


def _segmentation_admitted(model: PythonObject, last_scalar: Float64) raises -> Bool:
    """Whether a description ending in a convolution is a segmentation model: compiled with dice or dice_ce, or,
    not compiled yet, a UNet builder's (its final convolution's scalar `last_scalar` is
    SEQUENTIAL_UNET_OUTPUT_MARK, bindings/sequential_unet_unpack.mojo)."""
    var nk = sequential_keys()
    var options = py_get(sequential_fields(model), nk[].k__options)
    if options is None:
        return last_scalar == SEQUENTIAL_UNET_OUTPUT_MARK
    var loss = py_get(options, nk[].k_loss)
    if loss is not None:
        var name = String(loss)
        return name == "dice" or name == "dice_ce"
    return False


def _segmentation_output(model: PythonObject, mut description: SequentialDescription) raises:
    """A description ending in a convolution: its last word SPEC2_SEG_OUTPUT (autograd/model.mojo) when the model
    is a segmentation model (`_segmentation_admitted`); otherwise the parse refuses it with the words of before
    UNet. Only models ending in a convolution reach this. lane perf-leftovers-1 (A12): the description is cached
    like any other, with the decision it was built with (`seg_checked`, `seg_admitted`); the answer follows the
    compiled loss, which a later compile changes without touching the layers the cache is keyed by, so a cache hit
    re-derives the decision and rebuilds when it differs (before, such a description was never cached and was
    rebuilt on every fit and predict call)."""
    var admitted = _segmentation_admitted(model, description.scalars[len(description.scalars) - 1])
    description.seg_checked = True
    description.seg_admitted = admitted
    if admitted:
        description.program[len(description.program) - 1] = SPEC2_SEG_OUTPUT


def sequential_native_description(mut mods: NativeModules, model: PythonObject,
                                  n_features: PythonObject, sample: PythonObject) raises -> PythonObject:
    var nk = sequential_keys()
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    # Rank-aware programs do not consume n_features. This also preserves the
    # public description's behavior when sample is present and width is None.
    var width = 0 if sample is not None else Int(py=n_features)
    var cached = prepared_get(mods, "sequential_description_v2", model)
    if cached is not None:
        var retained = cached.downcast_value_ptr[SequentialDescription]()
        var offset = 0
        if retained[].input_width == width and retained[].identities.matches(layers, offset) and retained[].identities.complete(offset) and retained[].matches_sample(sample):
            # lane perf-leftovers-1: a segmentation description also re-derives its decision (one Bool test for
            # every other description, per call, never per batch)
            if not retained[].seg_checked or _segmentation_admitted(
                model, retained[].scalars[len(retained[].scalars) - 1]
            ) == retained[].seg_admitted:
                return cached
    var description = SequentialDescription(mods, layers, width, sample)
    # decisions-fix-1 (2026-11-28): a ranked description whose final layer is a convolution (refused at every parse
    # before UNet) carries SPEC2_SEG_OUTPUT when it is a segmentation model (_segmentation_output). On this build
    # path only (a cached description is returned above): one Bool test, one Int compare and the final code's two
    # Int compares per built description. A call that finds its description cached, and every batch, pays nothing;
    # a call that builds it (the first call after the layers change, or every call of an uncacheable description)
    # pays these four compares once.
    if description.ranked and len(description.program) > SPEC2_HEADER:
        var code = description.program[len(description.program) - SPEC2_RECORD]
        # nn-layers-3d: conv3d tested last (a 3-D segmentation network's final 1 x 1 x 1 convolution); a model
        # ending in a conv2d or conv1d does the same compares as before, any other final layer one Int compare more
        # per BUILT description (a cached description and every batch pay nothing)
        if code == LAYER_CONV2D or code == LAYER_CONV1D or code == LAYER_CONV3D:
            _segmentation_output(model, description)
    var stable = description.cacheable and not description.identities.retains(model)
    var result = PythonObject(alloc=description^)
    if stable:
        prepared_put(mods, "sequential_description_v2", model, result)
    return result


def sequential_program(mut mods: NativeModules, model: PythonObject, n_features: PythonObject, sample: PythonObject) raises -> PythonObject:
    var nk = sequential_keys()
    var b = mods.module("builtins")
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var result = Python.list()
    if sample is None:
        result = Python.list(1, py_call(b.int, n_features), len(layers))
        var extend = result.extend
        for k in range(len(layers)):  # driver-loop: over existing model-description layers
            var layer = layers[k]
            _ = py_call(extend, Python.tuple(layer[0], layer[1], layer[2], 0))
    else:
        result = Python.list(2, len(sample))
        var extend = result.extend
        var append = result.append
        _ = py_call(extend, sample)
        for k in range(len(sample), 8):  # driver-loop: over unused sample dimension slots
            _ = py_call(append, 1)
        _ = py_call(append, len(layers))
        for k in range(len(layers)):  # driver-loop: over existing rank-aware description layers
            var layer = layers[k]
            _ = py_call(append, layer[0])
            _ = py_call(extend, layer[4])
            _ = py_call(append, 0)
    return result


def sequential_table(model: PythonObject) raises -> PythonObject:
    var nk = sequential_keys()
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var result = Python.list()
    for k in range(len(layers)):  # driver-loop: over layer scalar options
        _ = py_call(result.append, layers[k][3])
    return result


def sequential_layers(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = sequential_keys()
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var result = Python.list()
    for k in range(len(layers)):  # driver-loop: over the model's public layer descriptions
        var layer = layers[k]
        var name = py_item(context, nk[].k_layer_names)[layer[0]]
        if Int(py=layer[0]) >= 9:
            _ = py_call(result.append, Python.tuple(name, layer[4], layer[3]))
        else:
            _ = py_call(result.append, Python.tuple(name, layer[1], layer[2], layer[3]))
    return result

def sequential_sample_shape(mut mods: NativeModules, model: PythonObject, dims: List[Int]) raises -> PythonObject:
    var nk = sequential_keys()
    var b = mods.module("builtins")
    var fields = sequential_fields(model)
    var shape = py_item(fields, nk[].k_input_shape)
    var nd = len(dims)
    var needed = shape is not None or nd > 2
    var layers = py_item(fields, nk[].k__layers)
    var count = len(layers)
    if not needed:
        for k in range(count):  # driver-loop: over shape-changing layer kinds until the schema is known
            if Int(py=layers[k][0]) >= 9:
                needed = True
                break
    if not needed:
        return PythonObject(None)
    # An explicit shape on a matrix input is returned directly. The old loop
    # constructed an unused Python sample list in this branch. A known ranked
    # schema also needs no layer-kind walk, while len(layers) above preserves
    # the existing metadata validation before any early return.
    if shape is not None and nd <= 2:
        return shape
    var actual = Python.list()
    for k in range(1, nd):  # driver-loop: over the input sample rank
        _ = py_call(actual.append, PythonObject(dims[k]))
    if shape is None:
        if nd - 1 > 7:
            raise Error("a sample has at most 7 dimensions")
        return py_call(b.tuple, actual)
    if nd > 2 and not Bool(py=py_call(b.tuple, actual) == shape):
        raise Error("X samples have a different shape from the model's input_shape")
    return shape


# nn-attention begin ---------------------------------------------------------------------------------------
# Classic attention (lane nn-attention, 2026-11-23): multihead_attention (67) and positional_encoding (72) are
# layers (autograd/nn_attention.mojo); the encoder and decoder layers and stacks are containers written here
# into the flat description from existing layers (PyTorch's TransformerEncoderLayer / TransformerDecoderLayer
# and TransformerEncoder / TransformerDecoder module for module): nothing of them runs here.
comptime _NN_CODE_MHA = 67
comptime _NN_CODE_POS_ENC = 72
comptime _NN_CODE_LINEAR = 1
comptime _NN_CODE_RELU = 2
comptime _NN_CODE_LAYER_NORM = 6
comptime _NN_CODE_DROPOUT = 7
comptime _NN_CODE_GELU = 33
comptime _NN_SELF = -2
comptime _NN_MEMORY_UNSET = -3


def _nn_float(mut mods: NativeModules, value: PythonObject, name: String) raises -> PythonObject:
    var b = mods.module("builtins")
    if value is None or py_type(value) is b.bool or py_type(value) is b.str:
        raise Error("TypeError: " + name + " must be a number")
    # the value as passed, as sequential_add keeps it (the native model rounds it to its Float32 once)
    return py_call(b.float, value)


def _nn_dropout(mut mods: NativeModules, value: PythonObject) raises -> PythonObject:
    var p = _nn_float(mods, value, "dropout")
    if not (Bool(py=p >= PythonObject(0)) and Bool(py=p < PythonObject(1))):
        raise Error("dropout must be in [0, 1)")
    return p


def _nn_flag(mut mods: NativeModules, value: PythonObject, name: String) raises -> Bool:
    var b = mods.module("builtins")
    if py_type(value) is not b.bool:
        raise Error("TypeError: " + name + " must be True or False")
    return Bool(py=value)


def _nn_source(value: PythonObject, absent: Int, name: String, context: PythonObject) raises -> Int:
    if value is None:
        return absent
    if not _integer(value, context) or Bool(py=value < PythonObject(-1)):
        raise Error(name + " must be -1 (the model input) or the index of an earlier layer")
    return Int(py=value)


def _nn_batch_first(mut mods: NativeModules, value: PythonObject) raises:
    if not _nn_flag(mods, value, "batch_first"):
        raise Error("batch_first must be True: Sequential samples are (length, features), the batch axis first")


def _nn_mha_args(heads: Int, flags: Int, source: Int, embed: Int, kdim: Int) raises -> PythonObject:
    return Python.list(heads, flags, source, embed, kdim, 0)


def _nn_attention_layer(mut mods: NativeModules, kind: String, supplied: PythonObject, keywords: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    """(a0, a1, f, args) of a multihead_attention or positional_encoding layer."""
    if kind == "positional_encoding":
        var po = _arguments(mods, kind, supplied, keywords, Python.tuple("d_model", "dropout", "max_len"),
                            Python.tuple(None, 0.1, 5000), 1)
        var d = _positive(po[0], "d_model", 2, context)
        if d % 2 != 0:
            raise Error("d_model must be even")
        var p = _nn_dropout(mods, po[1])
        var ml = _positive(po[2], "max_len", 1, context)
        if ml > 8192:
            raise Error("max_len must be at most 8192")
        return Python.tuple(PythonObject(ml), PythonObject(d), p, Python.list(ml, d, 0, 0, 0, 0))
    var o = _arguments(mods, kind, supplied, keywords,
        Python.tuple("embed_dim", "num_heads", "dropout", "bias", "add_bias_kv", "add_zero_attn", "kdim", "vdim",
                     "batch_first", "source", "is_causal", "attn_mask", "key_padding_mask"),
        Python.tuple(None, None, 0.0, True, False, False, None, None, True, None, False, None, False), 2)
    var embed = _positive(o[0], "embed_dim", 1, context)
    var heads = _positive(o[1], "num_heads", 1, context)
    if embed % heads != 0:
        raise Error("embed_dim must be divisible by num_heads")
    var p = _nn_dropout(mods, o[2])
    var bias = _nn_flag(mods, o[3], "bias")
    if _nn_flag(mods, o[4], "add_bias_kv") or _nn_flag(mods, o[5], "add_zero_attn"):
        raise Error("add_bias_kv and add_zero_attn are not supported; leave them False")
    var kdim = 0 if o[6] is None else _positive(o[6], "kdim", 1, context)
    var vdim = 0 if o[7] is None else _positive(o[7], "vdim", 1, context)
    if kdim != 0 and vdim != 0 and kdim != vdim:
        raise Error("kdim and vdim must be equal: the keys and values are read from one source")
    if kdim == 0:
        kdim = vdim
    _nn_batch_first(mods, o[8])
    var source = _nn_source(o[9], _NN_SELF, "source", context)
    if source == _NN_SELF and kdim != 0 and kdim != embed:
        raise Error("self-attention takes kdim = vdim = embed_dim; give source= to attend to another layer")
    var causal = _nn_flag(mods, o[10], "is_causal")
    if o[11] is not None:
        var b = mods.module("builtins")
        if not (py_type(o[11]) is b.str and String(o[11]) == "causal"):
            raise Error("attn_mask takes None or 'causal' (a mask tensor is not supported: a Sequential layer holds "
                        + "no tensor arguments; use is_causal=True for the causal mask)")
        causal = True
    var kpm = _nn_flag(mods, o[12], "key_padding_mask")
    var flags = (1 if bias else 0) + (2 if causal else 0) + (4 if kpm else 0)
    return Python.tuple(PythonObject(heads), PythonObject(flags), p,
                        _nn_mha_args(heads, flags, source, embed, 0 if kdim == embed else kdim))


def _nn_add(mut mods: NativeModules, model: PythonObject, code: Int, args: PythonObject, f: PythonObject) raises -> Int:
    var nk = sequential_keys()
    var b = mods.module("builtins")
    var layers = py_item(sequential_fields(model), nk[].k__layers)
    var at = len(layers)
    _ = py_call(layers.append, Python.tuple(PythonObject(code), args[0], args[1], f, py_call(b.tuple, args)))
    return at


def _nn_simple(mut mods: NativeModules, model: PythonObject, code: Int, a0: Int, a1: Int, f: PythonObject) raises -> Int:
    return _nn_add(mods, model, code, Python.list(a0, a1, 0, 0, 0, 0), f)


def _nn_ffn(mut mods: NativeModules, model: PythonObject, d: Int, dff: Int, gelu: Bool, p: PythonObject) raises:
    """linear1, activation, dropout, linear2, dropout2 (PyTorch's _ff_block)."""
    _ = _nn_simple(mods, model, _NN_CODE_LINEAR, dff, 1, PythonObject(0.0))
    if gelu:
        _ = _nn_simple(mods, model, _NN_CODE_GELU, 0, 0, PythonObject(0.0))
    else:
        _ = _nn_simple(mods, model, _NN_CODE_RELU, 0, 0, PythonObject(0.0))
    _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)
    _ = _nn_simple(mods, model, _NN_CODE_LINEAR, d, 1, PythonObject(0.0))
    _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)


def _nn_mha(mut mods: NativeModules, model: PythonObject, d: Int, heads: Int, flags: Int, source: Int,
            p: PythonObject) raises -> Int:
    return _nn_add(mods, model, _NN_CODE_MHA, _nn_mha_args(heads, flags, source, d, 0), p)


def _nn_attention_container(mut mods: NativeModules, model: PythonObject, kind: String, supplied: PythonObject,
                            keywords: PythonObject, context: PythonObject) raises:
    var b = mods.module("builtins")
    if kind == "transformer_encoder" or kind == "transformer_decoder":
        var decoder = kind == "transformer_decoder"
        var stack_names = Python.tuple("encoder_layer", "num_layers", "norm")
        var stack_defaults = Python.tuple(None, None, None)
        if decoder:
            stack_names = Python.tuple("decoder_layer", "num_layers", "memory", "norm")
            stack_defaults = Python.tuple(None, None, None, None)
        var so = _arguments(mods, kind, supplied, keywords, stack_names, stack_defaults, 3 if decoder else 2)
        var template = _model_layers(mods, model, so[0], "decoder_layer" if decoder else "encoder_layer")
        if len(template) == 0:
            raise Error("the layer must hold at least one layer")
        var n = _positive(so[1], "num_layers", 1, context)
        var memory = 0
        var norm_at = 2
        if decoder:
            memory = _nn_source(so[2], -1, "memory", context)
            norm_at = 3
            var unset = 0
            for k in range(len(template)):  # driver-loop: over the decoder layer's description (admission)
                var layer = template[k]
                if Int(py=layer[0]) == _NN_CODE_MHA:
                    var src = Int(py=layer[4][2])
                    if src == _NN_MEMORY_UNSET:
                        unset += 1
                    elif src != _NN_SELF:
                        raise Error("decoder_layer must be built without memory (transformer_decoder sets it)")
            if unset == 0:
                raise Error("decoder_layer must hold a transformer_decoder_layer")
        var norm_layers = PythonObject(None)
        if so[norm_at] is not None:
            norm_layers = _model_layers(mods, model, so[norm_at], "norm")
        var nk = sequential_keys()
        var layers = py_item(sequential_fields(model), nk[].k__layers)
        var entry = _block_entry(mods, model)
        for _ in range(n):  # driver-loop: over num_layers copies of the layer (description only)
            var base = len(layers)
            entry = _emit(mods, model, template, entry)
            if decoder:
                for k in range(base, len(layers)):  # driver-loop: over the copy's layers (description only)
                    var layer = layers[k]
                    if Int(py=layer[0]) == _NN_CODE_MHA and Int(py=layer[4][2]) == _NN_MEMORY_UNSET:
                        var args = py_call(b.list, layer[4])
                        py_setitem(args, 2, memory)
                        py_setitem(layers, k, Python.tuple(layer[0], layer[1], layer[2], layer[3],
                                                           py_call(b.tuple, args)))
        if norm_layers is not None:
            _ = _emit(mods, model, norm_layers, entry)
        return
    var decoder = kind == "transformer_decoder_layer"
    var names = Python.tuple("d_model", "nhead", "dim_feedforward", "dropout", "activation", "layer_norm_eps",
                             "batch_first", "norm_first", "bias", "is_causal", "key_padding_mask")
    var defaults = Python.tuple(None, None, 2048, 0.1, "relu", 1e-5, True, False, True, False, False)
    if decoder:
        names = Python.tuple("d_model", "nhead", "dim_feedforward", "dropout", "activation", "layer_norm_eps",
                             "batch_first", "norm_first", "bias", "memory", "tgt_is_causal",
                             "tgt_key_padding_mask", "memory_key_padding_mask")
        defaults = Python.tuple(None, None, 2048, 0.1, "relu", 1e-5, True, False, True, None, False, False, False)
    var o = _arguments(mods, kind, supplied, keywords, names, defaults, 2)
    var d = _positive(o[0], "d_model", 1, context)
    var heads = _positive(o[1], "nhead", 1, context)
    if d % heads != 0:
        raise Error("d_model must be divisible by nhead")
    var dff = _positive(o[2], "dim_feedforward", 1, context)
    var p = _nn_dropout(mods, o[3])
    if py_type(o[4]) is not b.str or (String(o[4]) != "relu" and String(o[4]) != "gelu"):
        raise Error("activation must be 'relu' or 'gelu'")
    var gelu = String(o[4]) == "gelu"
    var eps = _nn_float(mods, o[5], "layer_norm_eps")
    if not Bool(py=eps > PythonObject(0)):
        raise Error("layer_norm_eps must be positive")
    _nn_batch_first(mods, o[6])
    var norm_first = _nn_flag(mods, o[7], "norm_first")
    if not _nn_flag(mods, o[8], "bias"):
        raise Error("bias=False is not supported: layer_norm always has a bias")
    var self_flags = 1 + (2 if _nn_flag(mods, o[10 if decoder else 9], "tgt_is_causal" if decoder else "is_causal") else 0)
    self_flags += 4 if _nn_flag(mods, o[11 if decoder else 10],
                                "tgt_key_padding_mask" if decoder else "key_padding_mask") else 0
    var entry = _block_entry(mods, model)
    var zero = PythonObject(0.0)
    if not decoder:
        if norm_first:
            # x = x + sa(norm1(x)); x = x + ff(norm2(x))
            _ = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
            _ = _nn_mha(mods, model, d, heads, self_flags, _NN_SELF, p)
            _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)
            var r1 = _nn_simple(mods, model, _CODE_RESIDUAL, entry, 0, zero)
            _ = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
            _nn_ffn(mods, model, d, dff, gelu, p)
            _ = _nn_simple(mods, model, _CODE_RESIDUAL, r1, 0, zero)
        else:
            # x = norm1(x + sa(x)); x = norm2(x + ff(x))
            _ = _nn_mha(mods, model, d, heads, self_flags, _NN_SELF, p)
            _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)
            _ = _nn_simple(mods, model, _CODE_RESIDUAL, entry, 0, zero)
            var n1 = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
            _nn_ffn(mods, model, d, dff, gelu, p)
            _ = _nn_simple(mods, model, _CODE_RESIDUAL, n1, 0, zero)
            _ = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
        return
    var memory = _nn_source(o[9], _NN_MEMORY_UNSET, "memory", context)
    var cross_flags = 1 + (4 if _nn_flag(mods, o[12], "memory_key_padding_mask") else 0)
    if norm_first:
        # x = x + sa(norm1(x)); x = x + mha(norm2(x), memory); x = x + ff(norm3(x))
        _ = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
        _ = _nn_mha(mods, model, d, heads, self_flags, _NN_SELF, p)
        _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)
        var r1 = _nn_simple(mods, model, _CODE_RESIDUAL, entry, 0, zero)
        _ = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
        _ = _nn_mha(mods, model, d, heads, cross_flags, memory, p)
        _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)
        var r2 = _nn_simple(mods, model, _CODE_RESIDUAL, r1, 0, zero)
        _ = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
        _nn_ffn(mods, model, d, dff, gelu, p)
        _ = _nn_simple(mods, model, _CODE_RESIDUAL, r2, 0, zero)
    else:
        # x = norm1(x + sa(x)); x = norm2(x + mha(x, memory)); x = norm3(x + ff(x))
        _ = _nn_mha(mods, model, d, heads, self_flags, _NN_SELF, p)
        _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)
        _ = _nn_simple(mods, model, _CODE_RESIDUAL, entry, 0, zero)
        var n1 = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
        _ = _nn_mha(mods, model, d, heads, cross_flags, memory, p)
        _ = _nn_simple(mods, model, _NN_CODE_DROPOUT, 0, 0, p)
        _ = _nn_simple(mods, model, _CODE_RESIDUAL, n1, 0, zero)
        var n2 = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
        _nn_ffn(mods, model, d, dff, gelu, p)
        _ = _nn_simple(mods, model, _CODE_RESIDUAL, n2, 0, zero)
        _ = _nn_simple(mods, model, _NN_CODE_LAYER_NORM, 0, 0, eps)
# nn-attention end
