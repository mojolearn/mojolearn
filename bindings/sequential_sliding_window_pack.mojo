# SPDX-License-Identifier: Apache-2.0
"""`Sequential.sliding_window_inference` (lane nn-3d-infer, 2026-11-29): the UNPACK of its arguments and the PACK of
its result around ONE native predict call (MODEL_PREDICT with the options ending in SWI_MARK,
autograd/sliding_window.mojo). The door's own operation (SEQUENTIAL_OPN_SLIDING_WINDOW, the last branch of
bindings/sequential_native_pack.mojo): no other call reaches this file. Arithmetic here is on the call's
arguments only (window steps, the Gaussian's denominators: at most three axes), never on data."""
from std.memory import bitcast
from std.math import isfinite
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules, native_loaded_module
from bindings.py_balanced import py_call, py_contains, py_get, py_item
from core.cast_in import CastIn
from autograd.model_descriptor import MODEL_PREDICT, model_descriptor_words
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_execute
from bindings.sequential_description_unpack import sequential_fields, SequentialDescription, _integer
from bindings.sequential_description_pack import sequential_native_description
from bindings.sequential_arrays_door import sequential_address, sequential_input, sequential_x_snapshot
from bindings.sequential_arrays_door import sequential_array_native
from bindings.sequential_keys_unpack import sequential_keys
from bindings.sequential_execution_pack import sequential_entries
from bindings.sequential_execution_pack import sequential_half_dtype, _sequential_resident_block  # lane fp16-infer-2
from bindings.admitted_sequence_door import admit_nd_f32
from autograd.sliding_window import (
    SWI_MARK, SWI_PRECISION_F32, SWI_PRECISION_F16, SWI_OPT_N, SWI_OPT_BATCH, SWI_OPT_RANK, SWI_OPT_SIZE, SWI_OPT_STEP, SWI_OPT_BLEND,
    SWI_OPT_DEN, SWI_OPT_PAD, SWI_OPT_CVAL, SWI_OPT_MIRROR, SWI_OPT_PRECISION, SWI_OPT_WEIGHTS, SWI_OPT_WORDS,
)
from autograd.sliding_window_ops import (
    SWI_PAD_CONSTANT, SWI_PAD_REFLECT, SWI_PAD_REPLICATE, SWI_PAD_CIRCULAR, SWI_BLEND_CONSTANT, SWI_BLEND_GAUSSIAN,
)

#: positions of Sequential.sliding_window_inference's arguments in the tuple its one door call passes
comptime SWA_X = 0
comptime SWA_ROI = 1
comptime SWA_BATCH = 2
comptime SWA_OVERLAP = 3
comptime SWA_MODE = 4
comptime SWA_SIGMA = 5
comptime SWA_PADDING = 6
comptime SWA_CVAL = 7
comptime SWA_WEIGHT_MAP = 8
comptime SWA_MIRROR = 9
comptime SWA_DTYPE = 10  # lane fp16-infer-2: dtype= (was precision=, never released)
comptime SWA_PROGRESS = 11
comptime SWA_PROCESS_FN = 12
comptime SWA_BUFFER_STEPS = 13
comptime SWA_WITH_COORD = 14
comptime SWA_SW_DEVICE = 15
comptime SWA_DEVICE = 16
comptime SWA_BUFFER_DIM = 17  # lane api-gaps-nn: MONAI's buffer_dim (monai/inferers/utils.py:58), read with buffer_steps only
comptime SWA_ARGS = 18


def _per_axis(mut mods: NativeModules, value: PythonObject, r: Int, name: String) raises -> List[Float64]:
    """A float or a sequence of r floats (MONAI's per-axis overlap and sigma_scale)."""
    var b = mods.module("builtins")
    var out = List[Float64]()
    if Bool(py=py_call(b.isinstance, value, Python.tuple(b.tuple, b.list))):
        var items = py_call(b.tuple, value)
        if len(items) != r:
            raise Error("ValueError: " + name + " must be a number or one number per spatial axis (" + String(r) + ")")
        for k in range(r):  # small-loop(r: at most 3 axes): the call's arguments
            out.append(Float64(py=py_call(b.float, items[k])))
    else:
        var v = Float64(py=py_call(b.float, value))
        for _ in range(r):  # small-loop(r: at most 3 axes): the call's arguments
            out.append(v)
    for k in range(r):  # small-loop(r: at most 3 axes)
        if not isfinite(out[k]):
            raise Error("ValueError: " + name + " must be finite")
    return out^


def _word(mut mods: NativeModules, value: PythonObject, names: List[String], name: String) raises -> Int:
    var b = mods.module("builtins")
    if not Bool(py=py_call(b.isinstance, value, b.str)):
        raise Error("TypeError: " + name + " must be a string")
    var given = String(py_call(b.str, value)).lower()
    for k in range(len(names)):  # small-loop(at most 4 names)
        if given == names[k]:
            return k
    var listed = String("")
    for k in range(len(names)):  # small-loop(at most 4 names)
        listed += ("'" if k == 0 else ", '") + names[k] + "'"
    raise Error("ValueError: " + name + " must be one of " + listed)


def _f32_bits(v: Float64) -> Int:
    return Int(bitcast[DType.int32](Float32(v)))


def sequential_sliding_window(mut mods: NativeModules, model: PythonObject, args: PythonObject,
                              context: PythonObject) raises -> PythonObject:
    """Sequential.sliding_window_inference(X, ...): the (n_volumes, out_channels, *volume) float32 blend of the
    model's window predictions (autograd/sliding_window.mojo). One native call; refusals before it."""
    var nk = sequential_keys()
    var b = mods.module("builtins")
    if len(args) != SWA_ARGS:
        raise Error("TypeError: sliding_window_inference received the wrong arguments")
    var fields = sequential_fields(model)
    if not py_contains(fields, nk[].k_params_):
        raise Error("call fit before sliding_window_inference")
    var sample = py_get(fields, nk[].k__sample_shape)
    if sample is None or len(sample) < 2 or len(sample) > 4:
        raise Error("sliding_window_inference needs a model built with input_shape (channels, *window), 1 to 3 "
                    + "spatial axes")
    var r = len(sample) - 1
    var C = Int(py=sample[0])
    var window = List[Int]()
    for k in range(r):  # small-loop(r: at most 3 axes): model structure
        window.append(Int(py=sample[k + 1]))
    # MONAI arguments this native path cannot honour: refused, never ignored
    if Bool(py=args[SWA_PROGRESS]):
        raise Error("ValueError: progress=True is not supported: the windows run in one native call")
    if args[SWA_PROCESS_FN] is not None:
        raise Error("TypeError: process_fn is not supported: no Python runs inside the native call")
    if args[SWA_BUFFER_STEPS] is not None:
        raise Error("ValueError: buffer_steps is not supported: the windows are blended on the model's device")
    if not _integer(args[SWA_BUFFER_DIM], context):
        raise Error("TypeError: buffer_dim must be an integer")
    if Bool(py=args[SWA_WITH_COORD]):
        raise Error("ValueError: with_coord=True is not supported: the model takes the window only")
    if args[SWA_SW_DEVICE] is not None or args[SWA_DEVICE] is not None:
        raise Error("ValueError: sw_device and device are not supported: the model runs on its own device "
                    + "(Sequential(device=...) or model.to(...))")
    # roi_size: the model's window (its input_shape); None takes it. A None or non-positive component is the
    # volume's size on that axis (MONAI fall_back_tuple: monai/inferers/utils.py:182, monai/utils/misc.py), held
    # as -1 here and resolved against X below; the result must still be the model's window.
    var roi = args[SWA_ROI]
    var given = List[Int]()
    if roi is not None:
        if _integer(roi, context):
            var v = Int(py=roi)
            for _ in range(r):  # small-loop(r: at most 3 axes)
                given.append(v if v > 0 else -1)
        else:
            var items = py_call(b.tuple, roi)
            if len(items) != r:
                raise Error("ValueError: roi_size must give one size per spatial axis (" + String(r) + ")")
            for k in range(r):  # small-loop(r: at most 3 axes)
                if items[k] is None:
                    given.append(-1)
                    continue
                if not _integer(items[k], context):
                    raise Error("TypeError: roi_size must hold integers")
                var v = Int(py=items[k])
                given.append(v if v > 0 else -1)
    var batch = args[SWA_BATCH]
    if not _integer(batch, context) or Int(py=batch) < 1:
        raise Error("ValueError: sw_batch_size must be a positive integer")
    var overlap = _per_axis(mods, args[SWA_OVERLAP], r, "overlap")
    var sigma = _per_axis(mods, args[SWA_SIGMA], r, "sigma_scale")
    var blend_names: List[String] = ["constant", "gaussian"]
    var blend = _word(mods, args[SWA_MODE], blend_names, "mode")
    var pad_names: List[String] = ["constant", "reflect", "replicate", "circular"]
    var pad = _word(mods, args[SWA_PADDING], pad_names, "padding_mode")
    var cval = Float64(py=py_call(b.float, args[SWA_CVAL]))
    if not isfinite(Float32(cval)):
        raise Error("ValueError: cval must be a finite number")
    var half = sequential_half_dtype(args[SWA_DTYPE], b)  # lane fp16-infer-2: read once
    var mirror = 0
    var axes = args[SWA_MIRROR]
    if axes is not None:
        var items = Python.tuple(axes) if _integer(axes, context) else py_call(b.tuple, axes)
        for k in range(len(items)):  # small-loop(at most 3 mirror axes)
            if not _integer(items[k], context):
                raise Error("TypeError: mirror_axes must hold integers")
            var a = Int(py=items[k])
            if a < 0 or a >= r:
                raise Error("ValueError: mirror_axes must be spatial axes, 0 to " + String(r - 1))
            if (mirror >> a) & 1 == 1:
                raise Error("ValueError: mirror_axes: an axis is given twice")
            mirror |= 1 << a
    # X: (n_volumes, channels, *volume)
    var x_snapshot = sequential_x_snapshot(mods, args[SWA_X], "X", context)
    var x = x_snapshot.keep
    if len(x_snapshot.shape) != r + 2 or x_snapshot.shape[1] != C:
        raise Error("ValueError: X must be (n_volumes, " + String(C) + ", *volume) with " + String(r)
                    + " spatial axes")
    for k in range(len(given)):  # small-loop(r: at most 3 axes): roi_size against the window, once per call
        var want = given[k] if given[k] > 0 else x_snapshot.shape[k + 2]
        if want != window[k]:
            raise Error("ValueError: roi_size must equal the model's window (its input_shape after the "
                        + "channels); build the model with input_shape=(channels, *roi_size)")
    var options = List[Int](length=SWI_OPT_WORDS, fill=0)
    options[SWI_OPT_N] = x_snapshot.source.rows
    options[SWI_OPT_BATCH] = Int(py=batch)
    options[SWI_OPT_RANK] = r
    for k in range(3):  # small-loop(3 axis slots)
        options[SWI_OPT_SIZE + k] = 1
        options[SWI_OPT_STEP + k] = 1
    for k in range(r):  # small-loop(r: at most 3 axes): the call's geometry, no data
        if not (overlap[k] >= 0.0 and overlap[k] < 1.0):
            raise Error("ValueError: overlap must be in [0, 1)")
        if not (sigma[k] > 0.0):
            raise Error("ValueError: sigma_scale must be positive")
        options[SWI_OPT_SIZE + k] = x_snapshot.shape[k + 2]
        # MONAI's _get_scan_interval: int(roi * (1 - overlap)), at least 1
        var step = Int(Float64(window[k]) * (1.0 - overlap[k]))
        options[SWI_OPT_STEP + k] = step if step > 0 else 1
        var s = Float64(window[k]) * sigma[k]
        options[SWI_OPT_DEN + k] = _f32_bits(-2.0 * s * s)
    for k in range(r, 3):  # small-loop(unused axis slots)
        options[SWI_OPT_DEN + k] = _f32_bits(-1.0)
    options[SWI_OPT_BLEND] = SWI_BLEND_GAUSSIAN if blend == 1 else SWI_BLEND_CONSTANT
    options[SWI_OPT_PAD] = pad
    options[SWI_OPT_CVAL] = _f32_bits(cval)
    options[SWI_OPT_MIRROR] = mirror
    options[SWI_OPT_PRECISION] = SWI_PRECISION_F16 if half else SWI_PRECISION_F32
    var weight_map = PythonObject(None)
    var pr = 1
    for k in range(r):  # small-loop(r: at most 3 axes)
        pr *= window[k]
    if args[SWA_WEIGHT_MAP] is not None:
        var wm = sequential_input(args[SWA_WEIGHT_MAP], context)
        if Int(py=wm.size) != pr:
            raise Error("ValueError: roi_weight_map must hold one weight per window voxel (" + String(pr) + ")")
        weight_map = admit_nd_f32(wm, "roi_weight_map", False, context)
        options[SWI_OPT_WEIGHTS] = 1
    options.append(SWI_MARK)
    var entries = sequential_entries(model, context)
    mods.released()
    var params = py_item(fields, nk[].k_params_)
    # lane fp16-infer-2: the model's resident weight block (lane fp16-storage-1: float32 or float16, as `half`),
    # named after SWI_MARK (the descriptor takes these words off first, autograd/model_descriptor.mojo)
    options.extend(_sequential_resident_block(mods, model, fields, params, context, half))
    var description_owner = sequential_native_description(mods, model, py_item(fields, nk[].k_n_features_in_), sample)
    var description = description_owner.downcast_value_ptr[SequentialDescription]()
    ref native_program = description[].program
    ref native_table = description[].scalars
    var sources: List[CastIn] = [x_snapshot.source]
    var provider = py_item(entries, nk[].k_native_model_provider)
    var n_outputs = Int(py=py_item(fields, nk[].k_n_outputs_))
    var oc = n_outputs // pr
    if oc < 1 or oc * pr != n_outputs:
        raise Error("ValueError: sliding_window_inference needs a model whose output is (channels, *window)")
    var shape: List[Int] = [x_snapshot.source.rows, oc]
    for k in range(r):  # small-loop(r: at most 3 axes)
        shape.append(x_snapshot.shape[k + 2])
    var out = sequential_array_native(mods, shape, py_item(context, nk[].k_float32), context)
    var wm_address = 0 if weight_map is None else Int(py=sequential_address(weight_map))
    var addresses: List[Int] = [0, Int(py=sequential_address(params)), Int(py=sequential_address(out)), wm_address]
    var words = model_descriptor_words(native_program, options, sources)
    _ = neural_descriptor_execute(provider, MODEL_PREDICT, addresses, words, native_table)
    mods.released()
    _ = description_owner^
    _ = x^
    _ = params^
    _ = weight_map^
    return out
