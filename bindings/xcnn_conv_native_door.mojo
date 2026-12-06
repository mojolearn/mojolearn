# SPDX-License-Identifier: Apache-2.0
"""Whole native Conv1d/Conv2d construction, input admission, forward,
backward, weight loading, pinned state and consumed gradient conversion.
Shared tensor ownership and output allocation live in xcnn_common. Host
channel slices use native buffer copies; numerical work uses the existing
compiled convolution/padding entries. BasicBlock forward composes these
owners; its remaining public operations have a separate migration batch.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from bindings.mode_metadata_native_door import _fields
from bindings.neural_block_admission_door import neural_plain_value, neural_string_keys
from bindings.native_loaded_module_door import NativeModules
from bindings.sequential_admission_door import sequential_admit_value, _one_of
from bindings.xseq_native_common_door import XseqStream
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_fields, py_contains
from bindings.xcnn_common_door import (
    xcnn_device_word,
    XCNN_F_GROUP, XCNN_F_PAD, XCNN_F_PIN, XCNN_F_LAYER_IO, xcnn_builtins, xcnn_entries, xcnn_ref, xcnn_word, xcnn_ptr, xcnn_mixed,
    xcnn_idn, xcnn_resident, xcnn_shape, xcnn_size, xcnn_tuple, xcnn_is_t, xcnn_on_dev, xcnn_new, xcnn_out_new,
    xcnn_reshape_t, xcnn_wrap, xcnn_host_of, xcnn_host_f32, xcnn_f32, xcnn_reshape, xcnn_addr,
    xcnn_slice_f32, xcnn_put_f32, xcnn_readonly, xcnn_writable_copy,
    xcnn_device_init, xcnn_device_inherit,
)
# lane XCS (wave 7): the conv layers' and BasicBlock's resident tables and the conv device-state bits (pending dW /
# db, the pin record) are the native owners' (x_cnn/resident_table.mojo); they were Python `_Dev` objects and the
# `_gw_dev` / `_gb_dev` / `_pins` fields
from bindings.xcnn_common_door import (
    xcnn_res, xcnn_res_peek, xcnn_res_on, xcnn_res_bit, xcnn_res_mark, xcnn_res_get, xcnn_res_upload,
    xcnn_res_handle, xcnn_res_words, xcnn_res_download,
)
from bindings.xcnn_resident_owner_pack import xcnn_resident_is
from x_cnn.resident_table import XR_GW_PENDING, XR_GB_PENDING, XR_PIN_LIVE, XR_PIN_SET
from bindings.xcnn_bn_native_door import xcnn_bn_state, xcnn_bn_load_prepare, xcnn_bn_load_commit
from bindings.xcnn_bn_native_door import xcnn_bn_forward_dev, xcnn_bn_forward, xcnn_bn_layers, xcnn_bn_backward, xcnn_bn_backward_dev, _bn_admit
from x_cnn.conv_run import (
    ConvGeom, conv_run_check_config, conv_run_pad_code, conv_run_check_padding_mode, conv_run_text_pads,
    conv_run_size_pads, conv_run_explicit, conv_run_conv_pad, conv_run_fan, conv_run_bound, conv_run_same_shape,
    conv_run_words, conv_run_padded, conv_run_out, conv_run_check_rank, conv_run_check_channels, conv_run_check_grad,
    conv_run_check_weight, conv_run_pad_params, conv_run_row_width, conv_run_tail_size, conv_run_spatial,
    conv_run_check_ncl, conv_run_check_ncl_grad, conv_run_four, conv_run_three, conv_run_check_relu,
    conv_run_check_block_grad, conv_run_check_identity, conv_run_take_channels, conv_run_put_channels,
    conv_run_copy_words, conv_run_forward,
    conv_run_forward_m, conv_run_backward, conv_run_backward_m, conv_run_chan_copy_m, conv_run_map2_m,
    conv_run_relu_forward, conv_run_relu_backward, conv_run_add,
)
from x_cnn.conv_groups_run import conv_groups_take_all
from x_cnn.conv_layer_run import (
    conv_layer_forward_host_run, conv_layer_backward_host_run, conv_layer_forward_dev_run,
    conv_layer_groups_forward_dev_run, conv_layer_backward_dev_run, conv_layer_groups_backward_dev_run,
    conv_layer_block_conv_run, conv_layer_sum_relu_run, conv_layer_block_relu_grad_run,
)
from bindings.py_optional import py_present
from bindings.xcnn_keys_unpack import (
    xcnn_keys, XCNN_OPN_BN_INIT, XCNN_OPN_BN_TRAIN, XCNN_OPN_BLOCK_BACKWARD, XCNN_OPN_BLOCK_FIT, XCNN_OPN_BLOCK_FORWARD, XCNN_OPN_BLOCK_INIT,
    XCNN_OPN_BLOCK_PARAMETER_DESCRIPTORS, XCNN_OPN_BLOCK_TRAIN, XCNN_OPN_BLOCK_TRANSFORM, XCNN_OPN_CONV_BACKWARD,
    XCNN_OPN_CONV_FIT, XCNN_OPN_CONV_FORWARD, XCNN_OPN_CONV_GRAD_BIAS, XCNN_OPN_CONV_GRAD_BIAS_SET,
    XCNN_OPN_CONV_GRAD_WEIGHT, XCNN_OPN_CONV_GRAD_WEIGHT_SET, XCNN_OPN_CONV_INIT, XCNN_OPN_CONV_INIT1D,
    XCNN_OPN_CONV_PIN, XCNN_OPN_CONV_SET_WEIGHTS, XCNN_OPN_CONV_SET_WEIGHTS1D, XCNN_OPN_CONV_TRANSFORM,
    XCNN_OPN_CONV_UNPIN, XCNN_OPN_CONV_WEIGHT1D,
)
from bindings.py_balanced import py_item
from bindings.xcnn_common_door import xcnn_state_mapping
from bindings.torch_parameter_form_pack import torch_parameter_form


def _set(fields: PythonObject, name: String, value: PythonObject) raises:
    py_setitem(fields, PythonObject(name), value)


def _pair(fields: PythonObject, name: String) raises -> List[Int]:
    var v = fields[PythonObject(name)]
    neural_plain_value(v, 0, PythonObject(None))
    return [Int(py=v[0]), Int(py=v[1])]


def _truth(value: PythonObject) raises -> Bool:
    var cls = py_type(value)
    var b = xcnn_builtins()
    if value is not None and cls is not b.bool and cls is not b.int and cls is not b.float and cls is not b.str and cls is not b.tuple and cls is not b.list and cls is not b.dict:
        raise Error("TypeError: convolution state requires native truth metadata")
    return Bool(py=value)


# ---------------------------------------------------------------- public configuration and buffer preparation

def _snapshot(value: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    var admitted = xcnn_f32(value, name, context)
    # A fresh native view freezes the shape/strides for this operation while
    # retaining the admitted buffer's original storage owner.
    return xcnn_reshape(admitted, xcnn_shape(admitted), context)


def _held_copy(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """A copy of the admitted C-ordered float32 array `a`, taken here with
    the GIL held (`xcnn_slice_f32`, the copy f2ed0dbf1e made per group with
    `_host_rows` / `xcnn_slice_f32` / `_channels`): a run that then reads it
    with the GIL released sees the values of one moment, never a buffer
    another Python thread is writing (audit lane ACNN, second run: the
    grouped runs of 95d25f1fe5 read the public weight_ / bias_ and a host
    input in place inside the released window). The same words copied as
    before, once per call instead of once per group."""
    return xcnn_slice_f32(a, 0, xcnn_size(xcnn_shape(a)), context)


def _held_groups(a: PythonObject, groups: Int, count: Int, context: PythonObject) raises -> PythonObject:
    """The grouped conv's channel groups of the admitted C-ordered float32 NCHW array `a` (`count` channels per
    group), copied group-major with the GIL held (`conv_groups_take_all`): the one copy f2ed0dbf1e's `_channels`
    made per group, which the grouped host run then reads in place (`x_grouped` / `g_grouped`). Audit round 1
    R1-NN: `_held_copy` of the whole input followed by the run's own per-group take copied it twice per call."""
    var shape = xcnn_shape(a)
    var out = xcnn_host_f32([shape[0] * groups, count, shape[2], shape[3]], context)
    conv_groups_take_all(Int(py=xcnn_addr(out)), Int(py=xcnn_addr(a)), shape, groups, count)
    _ = a
    return out


def _weight_pair(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    var w = _snapshot(py_item(fields, nk[].k_weight_), "weight_", context)
    var b = _snapshot(py_item(fields, nk[].k_bias_), "bias_", context)
    var k = _pair(fields, "kernel_size")
    var groups = Int(py=py_item(fields, nk[].k_groups))
    var inc = Int(py=py_item(fields, nk[].k_in_channels))
    var outc = Int(py=py_item(fields, nk[].k_out_channels))
    if not conv_run_same_shape(xcnn_shape(w), [outc, inc // groups, k[0], k[1]]) or not conv_run_same_shape(xcnn_shape(b), [outc]):
        raise Error("mojolearn: convolution weight or bias shape differs from configured channels and kernel")
    return Python.tuple(w, b)


def _conv_admit(layer: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(layer)
    # One admission dictionary and one module view for the fifteen fields
    # (they were rebuilt per field); the checks and their order are unchanged.
    var mods = NativeModules()
    var admission = Python.dict(admission_context=context)
    # driver-loop: fixed passive convolution configuration fields
    for name in ["in_channels", "out_channels", "kernel_size", "stride", "dilation", "groups", "padding_mode",
                 "padding", "_pads", "_explicit", "_conv_pad", "bias", "random_state", "input_shape", "numeric_mode"]:
        # driver-loop: fixed passive layer configuration; no numeric/protocol hooks
        neural_plain_value(mods, py_get(fields, PythonObject(name)), 0, admission)
    return fields


def _dimension(value: PythonObject, name: String, context: PythonObject) raises -> Int:
    neural_plain_value(value, 0, Python.dict(admission_context=context))
    var b = xcnn_builtins()
    var cls = py_type(value)
    var nk = xcnn_keys()
    if cls is not b.int and cls is not b.float and cls is not b.bool and cls is not b.str and not _one_of(cls, py_item(context, nk[].k_scalar_types)):
        raise Error("TypeError: " + name + " requires a native numeric value")
    return Int(py=py_call(b.int, value))


def _size_pair(value: PythonObject, name: String, one: Bool, context: PythonObject) raises -> List[Int]:
    neural_plain_value(value, 0, Python.dict(admission_context=context))
    var b = xcnn_builtins()
    if py_type(value) is b.int or py_type(value) is b.bool:
        var n = _dimension(value, name, context)
        return [1, n] if one else [n, n]
    if py_type(value) is not b.tuple and py_type(value) is not b.list:
        raise Error("TypeError: " + name + " requires a native integer or size sequence")
    if len(value) != (1 if one else 2):
        raise Error(name + " requires " + ("one dimension" if one else "a pair"))
    return [1, _dimension(value[0], name, context)] if one else [_dimension(value[0], name, context), _dimension(value[1], name, context)]


def _zeros(shape: List[Int], context: PythonObject) raises -> PythonObject:
    # Shared output storage is a freshly zero-initialized native bytearray.
    return xcnn_host_f32(shape, context)


# Lane typed-core-L9 (wave 6): `_channels`, `_put_channels` and `_copy_words` (a new Python Array per channel group,
# its placement and the gradient pieces' copies) are deleted with the door's group loops; the grouped conv runs in
# x_cnn/conv_groups_run.mojo over whole buffers (rg: no other caller).


def _conv_init(layer: PythonObject, args: PythonObject, one: Bool, context: PythonObject) raises -> PythonObject:
    xcnn_device_word(args, 12)
    neural_plain_value(args, 0, Python.dict(admission_context=context))
    var fields = _fields(layer)
    xcnn_device_init(layer, fields, args[12], context)
    var inc = _dimension(args[0], "in_channels", context)
    var outc = _dimension(args[1], "out_channels", context)
    var k = _size_pair(args[2], "kernel_size", one, context)
    var s = _size_pair(args[3], "stride", one, context)
    var d = _size_pair(args[5], "dilation", one, context)
    var groups = _dimension(args[6], "groups", context)
    conv_run_check_config(inc, outc, groups, k, s, d)
    var b = xcnn_builtins()
    if py_type(args[8]) is not b.str:
        raise Error("TypeError: padding_mode requires a native string")
    var mode = String(args[8])
    conv_run_check_padding_mode(mode)
    var pads: List[Int] = [0, 0, 0, 0]
    var padding = args[4]
    if py_type(padding) is b.str:
        pads = conv_run_text_pads(String(padding), k, s, d)
    else:
        pads = conv_run_size_pads(_size_pair(padding, "padding", one, context), one)
        padding = xcnn_tuple([pads[0], pads[2]])
    var use_bias = Bool(py=py_call(b.bool, args[7]))
    var explicit = conv_run_explicit(mode, pads)
    var conv_pad = conv_run_conv_pad(explicit, pads)
    _set(fields, "in_channels", PythonObject(inc))
    _set(fields, "out_channels", PythonObject(outc))
    _set(fields, "kernel_size", xcnn_tuple(k))
    _set(fields, "stride", xcnn_tuple(s))
    _set(fields, "dilation", xcnn_tuple(d))
    _set(fields, "groups", PythonObject(groups))
    _set(fields, "padding_mode", args[8])
    _set(fields, "padding", padding)
    _set(fields, "_pads", xcnn_tuple(pads))
    _set(fields, "_explicit", PythonObject(explicit))
    _set(fields, "_conv_pad", Python.tuple(conv_pad[0], conv_pad[1]))
    _set(fields, "bias", PythonObject(use_bias))
    _set(fields, "random_state", PythonObject(None) if args[9] is None else py_call(b.int, args[9]))
    _set(fields, "input_shape", args[10])
    _set(fields, "numeric_mode", args[11])
    var seed = PythonObject(None) if args[9] is None else py_call(b.int, args[9])
    var stream = XseqStream(seed, context)
    var fan = conv_run_fan(inc, groups, k)
    var bound = conv_run_bound(fan)
    var w = xcnn_host_f32([outc, inc // groups, k[0], k[1]], context)
    stream.fill_uniform(context, xcnn_addr(w), outc * fan, -bound, bound)
    var bias = _zeros([outc], context)
    if use_bias:
        stream.fill_uniform(context, xcnn_addr(bias), outc, -bound, bound)
    _set(fields, "weight_", w)
    _set(fields, "bias_", bias)
    return PythonObject(None)


def _conv_set_weights(layer: PythonObject, fields: PythonObject, args: PythonObject, one: Bool,
                      context: PythonObject, prepare_only: Bool = False) raises -> PythonObject:
    # `fields`: the layer's fields, already admitted once by `xcnn_conv_layers`.
    # `prepare_only` (lane api-torch round 3, BasicBlock's all-or-nothing
    # load): admit and build the new arrays, write nothing, and return
    # `(layer, fields, weight, bias)` for `_conv_weights_commit`.
    var k = _pair(fields, "kernel_size")
    var nk = xcnn_keys()
    var outc = Int(py=py_item(fields, nk[].k_out_channels))
    var inc = Int(py=py_item(fields, nk[].k_in_channels)) // Int(py=py_item(fields, nk[].k_groups))
    var expected: List[Int] = [outc, inc, k[0], k[1]]
    var w = xcnn_f32(args[0], "weight", context)
    if one:
        w = xcnn_reshape(w, expected, context)
    if not conv_run_same_shape(xcnn_shape(w), expected):
        raise Error("mojolearn: weight shape differs from the configured convolution shape")
    var new_w = xcnn_reshape(xcnn_slice_f32(w, 0, xcnn_size(expected), context), expected, context)
    var bias = args[1]
    var new_b = py_get(fields, nk[].k_bias_)
    if bias is not None:
        var b = xcnn_f32(bias, "bias", context)
        if xcnn_size(xcnn_shape(b)) != outc:
            raise Error("mojolearn: bias must contain out_channels values")
        new_b = xcnn_slice_f32(b, 0, outc, context)
    elif not _truth(py_item(fields, nk[].k_bias)):
        new_b = _zeros([outc], context)
    if prepare_only:
        return Python.tuple(layer, fields, new_w, new_b)
    _conv_weights_commit(layer, fields, new_w, new_b, context)
    return layer


def _conv_weights_commit(layer: PythonObject, fields: PythonObject, new_w: PythonObject, new_b: PythonObject,
                         context: PythonObject) raises:
    # The write half of `_conv_set_weights`: the admitted arrays into the
    # layer's fields, then the device pins refreshed.
    var nk = xcnn_keys()
    _set(fields, "weight_", new_w)
    _set(fields, "bias_", new_b)
    if xcnn_res_bit(xcnn_res_peek(fields), XR_PIN_SET):   # was `_pins is not None` (lane XCS)
        _pin_weights(layer, fields, xcnn_entries(layer, fields, context), context)


def _conv_gradient(fields: PythonObject, weight: Bool, context: PythonObject) raises -> PythonObject:
    # `fields`: the layer's fields, already admitted once by `xcnn_conv_layers`.
    var key = "grad_weight_" if weight else "grad_bias_"
    # lane XCS: the pending gradient is the layer's native owner's bit and its "gw" / "gb" slot (was `_gw_dev` /
    # `_gb_dev`, a (dev, handle) pair)
    var bit = XR_GW_PENDING if weight else XR_GB_PENDING
    var dev = xcnn_res_peek(fields)
    if xcnn_res_bit(dev, bit):
        var nk = xcnn_keys()
        var shape = xcnn_shape(xcnn_f32(py_item(fields, nk[].k_weight_), "weight_", context)) if weight else [Int(py=py_item(fields, nk[].k_out_channels))]
        var value = xcnn_res_download(dev, xcnn_res_handle(dev, "gw" if weight else "gb"), xcnn_size(shape), context)
        if weight and _truth(py_get(fields, nk[].k__gw_1d)):
            shape = [shape[0], shape[1], shape[3]]
        value = xcnn_reshape(value, shape, context)
        _set(fields, key, value)
        xcnn_res_mark(dev, bit, False)   # was `_gw_dev` / `_gb_dev` = None
    if not py_contains(fields, PythonObject(key)):
        raise Error("AttributeError: " + key)
    return fields[PythonObject(key)]


def _save_gradients(fields: PythonObject, dw: PythonObject, db: PythonObject, context: PythonObject) raises:
    var dev = xcnn_res_peek(fields)
    _set(fields, "grad_weight_", dw)
    xcnn_res_mark(dev, XR_GW_PENDING, False)   # was `_gw_dev = None` (lane XCS)
    _set(fields, "_gw_1d", PythonObject(False))
    var nk = xcnn_keys()
    _set(fields, "grad_bias_", db if _truth(py_item(fields, nk[].k_bias)) else _zeros([Int(py=py_item(fields, nk[].k_out_channels))], context))
    xcnn_res_mark(dev, XR_GB_PENDING, False)   # was `_gb_dev = None`


# ---------------------------------------------------------------- backward, with both host and resident routes

def _conv_backward_host(layer: PythonObject, fields: PythonObject, entries: PythonObject, grad: PythonObject,
                        source: PythonObject, context: PythonObject) raises -> PythonObject:
    # `fields`: admitted once by the caller (`_conv_backward`); not re-admitted here.
    # `entries`: the caller's one `xcnn_entries(fields)` of this call (N136,
    # ne3-c-cnn: it was resolved again here).
    var x = xcnn_host_of(source, context) if xcnn_is_t(source, context) else source
    var xs = xcnn_shape(x)
    _check_x(fields, xs)
    var g = xcnn_host_of(grad, context) if xcnn_is_t(grad, context) else grad
    var expected = _conv_out(fields, xs)
    conv_run_check_grad(xcnn_shape(g), expected)
    var py = Python()
    # UNPACK: the padded copy and its pad words (the pad, the convolution and the pad's backward are one run below;
    # lane FW-CNN wave 6: three crossings before, the pad words built twice from the same shape)
    var explicit = _explicit(fields)
    var xp = x
    var pad_words = List[Int]()
    if explicit:
        xp = xcnn_host_f32(_padded(fields, xs), context)
        pad_words = _pad_params(layer, fields, xs, -1)
    var ps = xcnn_shape(xp)
    var prm = _conv_params(fields, ps)
    var nk = xcnn_keys()
    var groups = Int(py=py_item(fields, nk[].k_groups))
    var cg = Int(py=py_item(fields, nk[].k_in_channels)) // groups
    var og = Int(py=py_item(fields, nk[].k_out_channels)) // groups
    var w = _snapshot(py_item(fields, nk[].k_weight_), "weight_", context)
    var ws = xcnn_shape(w)
    var k = _pair(fields, "kernel_size")
    conv_run_check_weight(ws, og * groups, cg, k)
    var dxp = xcnn_host_f32(ps, context)
    var dw = xcnn_host_f32(ws, context)
    var db = xcnn_host_f32([og * groups], context)
    var per = xcnn_size(ws) // groups
    var dx = dxp
    if explicit:
        dx = xcnn_host_f32(xs, context)   # the pad's backward stores into it (allocated after the run before)
    var key = xcnn_ref(entries)
    # RUN, one typed call (x_cnn/conv_layer_run.mojo): the pad, every group over whole buffers
    # (x_cnn/conv_groups_run.mojo; lane typed-core-L9 wave 6: was a door loop allocating Python Arrays per group),
    # then the pad's backward
    # the weight copied with the GIL held, as f2ed0dbf1e's per-group `xcnn_slice_f32` copied it (groups 1 included);
    # a grouped conv's input and gradient channels likewise (`_channels`), unless the run's pad writes our own padded
    # copy (audit lane ACNN, second run)
    var w_held = _held_copy(w, context)
    # (the grouped held copies are group-major, read in place by the run: one copy each, as `_channels` made)
    var x_grouped = groups > 1 and not explicit
    var g_grouped = groups > 1
    var x_held = _held_groups(x, groups, cg, context) if x_grouped else x
    var g_held = _held_groups(g, groups, og, context) if g_grouped else g
    var x_addr = xcnn_ptr(x_held)
    var xp_addr = xcnn_ptr(xp) if explicit else x_addr   # xp is x without explicit padding
    var dxp_addr = xcnn_ptr(dxp)
    var dx_addr = xcnn_ptr(dx) if explicit else dxp_addr
    var addrs: List[Int] = [xcnn_ptr(w_held), xcnn_ptr(g_held), xcnn_ptr(dw), xcnn_ptr(db)]
    var gs = xcnn_shape(g)
    try:
        with DeviceWorkReleased():
            conv_layer_backward_host_run(key, x_addr, xp_addr, explicit, pad_words, addrs[0], addrs[1], dxp_addr,
                                         addrs[2], addrs[3], dx_addr, ps, gs, groups, cg, og, per, prm, x_grouped,
                                         g_grouped)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = g
        _ = dw
        _ = w
        _ = dx
        _ = x
        _ = g_held
        _ = dxp
        _ = xp
        _ = w_held
        _ = x_held
        _ = db
        raise released_error^
    # The raw addresses do not retain their buffers: their owners are named
    # again after the call (the padded input, the padded gradient).
    _ = xp
    _ = dxp
    _ = dx
    _ = w_held
    _ = x_held
    _ = g_held
    _set(fields, "_x", x)
    _set(fields, "_xp", xp)
    _save_gradients(fields, dw, db, context)
    _ = g
    _ = w
    return dx


def _conv_backward_tensor(layer: PythonObject, fields: PythonObject, entries: PythonObject, grad: PythonObject,
                          source: PythonObject, context: PythonObject) raises -> PythonObject:
    # `fields`: admitted once by the caller (`_conv_backward`); not re-admitted here.
    # `entries`: the caller's one resolution of this call (N136).
    if not (_res_ok(fields, entries, source, context) and xcnn_on_dev(entries, grad, context)):
        var dx = _conv_backward_host(layer, fields, entries, grad, source, context)
        return xcnn_wrap(entries, dx, context) if xcnn_is_t(grad, context) else dx
    var xs = xcnn_shape(source)
    _check_x(fields, xs)
    var shape = _conv_out(fields, xs)
    conv_run_check_grad(xcnn_shape(grad), shape)
    # UNPACK: the padded copy, the padded gradient and (explicit padding) the input gradient are allocated here, the
    # two pads' words built; the pad, the backward and the pad's backward are ONE run per route below
    # (x_cnn/conv_layer_run.mojo; lane FW-CNN wave 6: three crossings before)
    var explicit = _explicit(fields)
    var pad_words = List[Int]()
    var xp = _pad_t(layer, fields, entries, source, explicit, pad_words, context)
    var ps = xcnn_shape(xp)
    var prm = _conv_params(fields, ps)
    var dxp = xcnn_out_new(entries, ps, context)
    var values = _weight_pair(fields, context)
    var w = values[0]
    var ws = xcnn_shape(w)
    var nk = xcnn_keys()
    var groups = Int(py=py_item(fields, nk[].k_groups))
    var inc = Int(py=py_item(fields, nk[].k_in_channels))
    var outc = Int(py=py_item(fields, nk[].k_out_channels))
    var k = _pair(fields, "kernel_size")
    conv_run_check_weight(ws, outc, inc // groups, k)
    var dw = xcnn_host_f32(ws, context)
    var db = xcnn_host_f32([outc], context)
    var dx = dxp
    var pad_back = List[Int]()
    if explicit:
        dx = xcnn_out_new(entries, xs, context)   # the pad's backward stores every word (allocated after it before)
        pad_back = _pad_params(layer, fields, xs, 1)
    var x_word = xcnn_word(source.h)
    var xp_word = xcnn_word(xp.h) if explicit else x_word   # xp is the source without explicit padding
    var dxp_word = xcnn_word(dxp.h)
    var dx_word = xcnn_word(dx.h) if explicit else dxp_word
    var py = Python()
    if groups == 1 and xcnn_resident(entries, context):
        var pair = _res_w_values(layer, fields, entries, values, context)
        var pw = pair[0]
        var gwh = xcnn_res_get(fields, entries, "gw", xcnn_size(ws), context)   # lane XCS: the native owner
        var gbh = xcnn_res_get(fields, entries, "gb", outc, context)
        var addrs: List[Int] = [xcnn_word(pw) if pw is not None else xcnn_ptr(w),
                                xcnn_word(grad.h), xcnn_word(gwh), xcnn_word(gbh)]
        var dev_word = 63 if pw is not None else 61
        var key = xcnn_ref(entries)
        try:
            with DeviceWorkReleased():
                conv_layer_backward_dev_run(key, x_word, xp_word, explicit, pad_words, addrs[0], addrs[1], dxp_word,
                                            addrs[2], addrs[3], dev_word, prm, dx_word, pad_back)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = dw
            _ = dx
            _ = gbh
            _ = gwh
            _ = dxp
            _ = xp
            _ = db
            raise released_error^
        var dev = xcnn_res(fields, entries, context)
        xcnn_res_mark(dev, XR_GW_PENDING, True)   # was `_gw_dev = (dev, gwh)`
        _set(fields, "_gw_1d", PythonObject(False))
        xcnn_res_mark(dev, XR_GB_PENDING, _truth(py_item(fields, nk[].k_bias)))   # was `_gb_dev = (dev, gbh)` or None
        if not _truth(py_item(fields, nk[].k_bias)):
            _set(fields, "grad_bias_", _zeros([outc], context))
    elif groups == 1:
        var pw = _pinned(fields, entries, "weight_", xcnn_size(ws))
        var addrs: List[Int] = [xcnn_word(pw) if pw is not None else xcnn_ptr(w),
                                xcnn_word(grad.h), xcnn_ptr(dw), xcnn_ptr(db)]
        var dev_word = 15 if pw is not None else 13
        var key = xcnn_ref(entries)
        try:
            with DeviceWorkReleased():
                conv_layer_backward_dev_run(key, x_word, xp_word, explicit, pad_words, addrs[0], addrs[1], dxp_word,
                                            addrs[2], addrs[3], dev_word, prm, dx_word, pad_back)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = dw
            _ = dx
            _ = dxp
            _ = xp
            _ = db
            raise released_error^
        _save_gradients(fields, dw, db, context)
    else:
        var og = outc // groups
        var per = xcnn_size(ws) // groups
        var xg = xcnn_res_get(fields, entries, "xg", xcnn_size(ps) // groups, context)   # lane XCS: the native owner
        var gg = xcnn_res_get(fields, entries, "gg", xcnn_size(shape) // groups, context)
        var dxg = xcnn_res_get(fields, entries, "dxg", xcnn_size(ps) // groups, context)
        # the handle words are the same for every group
        var xgw = xcnn_word(xg)
        var gw = xcnn_word(grad.h)
        var ggw = xcnn_word(gg)
        var dxgw = xcnn_word(dxg)
        var key = xcnn_ref(entries)
        # every group in the same call (x_cnn/conv_groups_run.mojo; lane typed-core-L9 wave 6: was a door loop
        # copying each group's weight slice into a new host Array and its gradients through fresh pieces), the weight
        # read and the gradients written in place in their rows
        # the weight copied with the GIL held, as f2ed0dbf1e's per-group `xcnn_slice_f32` copied it (audit lane ACNN,
        # second run)
        var w_held = _held_copy(w, context)
        var hosts: List[Int] = [xcnn_ptr(w_held), xcnn_ptr(dw), xcnn_ptr(db)]
        try:
            with DeviceWorkReleased():
                conv_layer_groups_backward_dev_run(key, x_word, xp_word, explicit, pad_words, xgw, gw, ggw, dxgw,
                                                   dxp_word, hosts[0], hosts[1], hosts[2], ps, shape, inc, outc, groups,
                                                   og, per, prm, dx_word, pad_back)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = dw
            _ = dx
            _ = dxp
            _ = xp
            _ = w_held
            _ = db
            raise released_error^
        # the weight copy is read by address inside the call above: named again here (the old per-group loop named
        # its slice in every iteration)
        _ = w_held
        _ = w
        _save_gradients(fields, dw, db, context)
    _ = dxp  # the padded gradient the run read by handle word (dx is a new tensor when padding is explicit)
    _set(fields, "_x", source)
    _set(fields, "_xp", xp)
    _ = w
    _ = grad
    return dx


def _to_four(value: PythonObject, context: PythonObject) raises -> PythonObject:
    var v = value
    var s = xcnn_shape(v)
    conv_run_check_ncl_grad(s)
    var shape = conv_run_four(s)
    return xcnn_reshape_t(v, shape, context) if xcnn_is_t(v, context) else xcnn_reshape(v, shape, context)


def _conv_backward(layer: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Conv2d.backward` / `Conv1d.backward` for direct callers: admits, then runs."""
    return _conv_backward_fields(layer, _conv_admit(layer, context), args, context)


def _conv_backward_fields(layer: PythonObject, fields: PythonObject, args: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    # `fields`: the layer's fields, admitted exactly once by the caller; the
    # host and resident routes below reuse them (they re-admitted before).
    var source = args[1] if args[1] is not None else py_get(fields, nk[].k__x)
    if source is None:
        raise Error("RuntimeError: convolution backward needs a prior forward or an explicit x")
    var one = py_type(layer) is py_item(context, nk[].k_xcnn_conv1d_class)
    var grad = args[0] if xcnn_is_t(args[0], context) else _snapshot(args[0], "grad_out", context)
    source = source if xcnn_is_t(source, context) else _snapshot(source, "x", context)
    if one:
        grad = _to_four(grad, context)
    if one and args[1] is not None:
        source = _to_four(source, context)
    var entries = xcnn_entries(layer, fields, context)
    var out = PythonObject(None)
    if xcnn_is_t(grad, context) or xcnn_is_t(source, context):
        out = _conv_backward_tensor(layer, fields, entries, grad, source, context)
    elif _group_dev(fields, entries):
        var xs = source
        var gs = grad
        out = xcnn_host_of(_conv_backward_tensor(layer, fields, entries, xcnn_wrap(entries, gs, context),
                                                         xcnn_wrap(entries, xs, context), context), context)
        _set(fields, "_x", xs)
        _set(fields, "_xp", PythonObject(None))
    else:
        out = _conv_backward_host(layer, fields, entries, grad, source, context)
    if one:
        if xcnn_res_bit(xcnn_res_peek(fields), XR_GW_PENDING):   # was `_gw_dev is not None` (lane XCS)
            _set(fields, "_gw_1d", PythonObject(True))
        else:
            var dw = py_item(fields, nk[].k_grad_weight_)
            _set(fields, "grad_weight_", xcnn_reshape(dw, conv_run_three(xcnn_shape(dw)), context))
        var shape = conv_run_three(xcnn_shape(out))
        return xcnn_reshape_t(out, shape, context) if xcnn_is_t(out, context) else xcnn_reshape(out, shape, context)
    return out


# ---------------------------------------------------------------- conv words (UNPACK; the words are RUN's)

def _geom(fields: PythonObject) raises -> ConvGeom:
    """The fields `Conv2d._params` reads, in its read order (UNPACK)."""
    var nk = xcnn_keys()
    var groups = Int(py=py_item(fields, nk[].k_groups))
    var k = _pair(fields, "kernel_size")
    var s = _pair(fields, "stride")
    var p = _pair(fields, "_conv_pad")
    var d = _pair(fields, "dilation")
    return ConvGeom(groups, k[0], k[1], s[0], s[1], p[0], p[1], d[0], d[1], Int(py=py_item(fields, nk[].k_out_channels)),
                    _truth(py_item(fields, nk[].k_bias)))


def _conv_params(fields: PythonObject, shape: List[Int]) raises -> List[Int]:
    """`Conv2d._params(shape)`: the launch words (`conv_run_words`)."""
    return conv_run_words(_geom(fields), shape)


def _pads(fields: PythonObject) raises -> List[Int]:
    var nk = xcnn_keys()
    var v = py_item(fields, nk[].k__pads)
    return [Int(py=v[0]), Int(py=v[1]), Int(py=v[2]), Int(py=v[3])]


def _pad_params(layer: PythonObject, fields: PythonObject, shape: List[Int], last: Int) raises -> List[Int]:
    """`Conv2d._pad_params(shape) + [last]` (`last` < 0: none)."""
    var p = _pads(fields)
    var nk = xcnn_keys()
    var code = conv_run_pad_code(String(py_item(fields, nk[].k_padding_mode)))
    return conv_run_pad_params(shape, p, code, last)


def _explicit(fields: PythonObject) raises -> Bool:
    var nk = xcnn_keys()
    return _truth(py_item(fields, nk[].k__explicit))


def _padded(fields: PythonObject, shape: List[Int]) raises -> List[Int]:
    if not _explicit(fields):
        return shape.copy()
    return conv_run_padded(True, _pads(fields), shape)


def _conv_out(fields: PythonObject, shape: List[Int]) raises -> List[Int]:
    """`Conv2d._out_shape(shape)`. N149 (ne3-c-cnn, 2026-11-07): the same
    integer rule the binding's `x_cnn_conv_shape` runs (`conv_params`,
    x_cnn/shape_words.mojo, with the same refusals), in RUN
    (`conv_run_out`): no binding crossing and no Python launch-word list."""
    var padded = _padded(fields, shape)
    return conv_run_out(_geom(fields), padded, shape)


def _check_x(fields: PythonObject, shape: List[Int]) raises:
    conv_run_check_rank(shape)
    var nk = xcnn_keys()
    conv_run_check_channels(shape[1], Int(py=py_item(fields, nk[].k_in_channels)))


# Lane typed-core-L9 (wave 6): `_host_rows` (a copy of a group's weight rows into a new Array) is deleted; the grouped
# conv reads the rows in place (x_cnn/conv_groups_run.mojo; rg: no other caller).


# ---------------------------------------------------------------- pinned weights (G3)

def _pin_values(layer: PythonObject, fields: PythonObject, entries: PythonObject, values: PythonObject, context: PythonObject) raises:
    """`_pin_weights(layer, ("weight_", "bias_"))`: both uploaded once."""
    # lane XCS (wave 7): the pin record is two bits of the layer's native owner, its handles the owner's slots
    # "pin_weight_" / "pin_bias_" with their words (was `_pins` = (module, {name: (handle, size)}))
    xcnn_res_mark(xcnn_res_peek(fields), XR_PIN_LIVE | XR_PIN_SET, False)   # was `_pins = None`
    if not xcnn_idn(entries, XCNN_F_PIN):
        return
    var names = Python.tuple("weight_", "bias_")
    for i in range(2):  # driver-loop: over the two named weight arrays
        var a = values[i]
        _ = xcnn_res_upload(fields, entries, "pin_" + String(py=names[i]), a, context)
    var nk = xcnn_keys()
    xcnn_res_mark(xcnn_res(fields, entries, context), XR_PIN_LIVE | XR_PIN_SET, True)   # was `_pins = (module, ...)`
    # p3-cnn-sequence-tsa (hazard A): the host words just uploaded become the
    # layer's `weight_` / `bias_` as read-only arrays (`xcnn_readonly`), so an
    # in-place edit (`weight_ -= lr * g`, `weight_[:] = W`) raises NumPy's
    # read-only error instead of running on the stale device copy. Assigning
    # a new array (or `set_weights`) is the way to change weights; it is
    # noticed by identity below and uploaded again. No per-call host hash.
    var ro_w = xcnn_readonly(values[0], py_get(fields, nk[].k_weight_), context)
    var ro_b = xcnn_readonly(values[1], py_get(fields, nk[].k_bias_), context)
    _set(fields, "weight_", ro_w)
    _set(fields, "bias_", ro_b)
    # the arrays pinned, so a reassigned `weight_` / `bias_` is uploaded again
    _set(fields, "_pin_src", Python.tuple(ro_w, ro_b))


def _pin_weights(layer: PythonObject, fields: PythonObject, entries: PythonObject, context: PythonObject) raises:
    _pin_values(layer, fields, entries, _weight_pair(fields, context), context)


def _pin_metadata(fields: PythonObject) raises:
    # lane XCS: the pin record itself is the native owner's (bits and slots: nothing Python to admit); the pinned
    # sources stay a Python pair (the identity of the user's arrays) and are admitted as before
    var b = xcnn_builtins()
    var nk = xcnn_keys()
    var src = py_get(fields, nk[].k__pin_src)
    if src is not None and (py_type(src) is not b.tuple or len(src) != 2):
        raise Error("TypeError: pinned sources require a native pair")


def _pins_here(fields: PythonObject, entries: PythonObject) raises -> PythonObject:
    """The layer's native owner when its weights are pinned on THIS binding (`_pins[0] is entries["module"]`), else
    None (lane XCS)."""
    var dev = xcnn_res_peek(fields)
    if not xcnn_res_bit(dev, XR_PIN_LIVE) or not xcnn_res_on(dev, entries):
        return PythonObject(None)
    return dev


def _auto_pin(layer: PythonObject, fields: PythonObject, entries: PythonObject, values: PythonObject, context: PythonObject) raises -> Bool:
    """`_auto_pin(layer, b, ("weight_", "bias_"))`."""
    if not (xcnn_resident(entries, context) and xcnn_idn(entries, XCNN_F_PIN)):
        return False
    _pin_metadata(fields)
    var nk = xcnn_keys()
    var src = py_get(fields, nk[].k__pin_src)
    if _pins_here(fields, entries) is not None and src is not None and len(src) == 2:
        if src[0] is py_get(fields, nk[].k_weight_) and src[1] is py_get(fields, nk[].k_bias_):
            return True
    _pin_values(layer, fields, entries, values, context)
    return xcnn_res_bit(xcnn_res_peek(fields), XR_PIN_SET)   # was `bool(_pins)`


def _pinned(fields: PythonObject, entries: PythonObject, name: String, size: Int) raises -> PythonObject:
    """`_pinned(layer, b, name, size)`: the handle, or None."""
    _pin_metadata(fields)
    var dev = _pins_here(fields, entries)
    if dev is None:
        return PythonObject(None)
    # `_pins[1][name]` = (handle, size): the slot "pin_<name>" holds max(size, 1) words, uploaded from `size` values
    var slot = "pin_" + name
    var handle = xcnn_res_handle(dev, slot)
    if handle == 0 or xcnn_res_words(dev, slot) != max(size, 1):
        return PythonObject(None)
    return PythonObject(handle)


def _res_w_values(layer: PythonObject, fields: PythonObject, entries: PythonObject, values: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Conv2d._res_w(b)`: (weight handle, bias handle) or (None, None)."""
    var nk = xcnn_keys()
    if Int(py=py_item(fields, nk[].k_groups)) != 1 or not _auto_pin(layer, fields, entries, values, context):
        return Python.tuple(PythonObject(None), PythonObject(None))
    return Python.tuple(_pinned(fields, entries, "weight_", xcnn_size(xcnn_shape(values[0]))),
                        _pinned(fields, entries, "bias_", xcnn_size(xcnn_shape(values[1]))))


def _res_w(layer: PythonObject, fields: PythonObject, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    return _res_w_values(layer, fields, entries, _weight_pair(fields, context), context)


# ---------------------------------------------------------------- Conv2d

def _res_ok(fields: PythonObject, entries: PythonObject, x: PythonObject, context: PythonObject) raises -> Bool:
    if not xcnn_on_dev(entries, x, context):
        return False
    var nk = xcnn_keys()
    if Int(py=py_item(fields, nk[].k_groups)) != 1 and not xcnn_idn(entries, XCNN_F_GROUP):
        return False
    if _explicit(fields) and not xcnn_idn(entries, XCNN_F_PAD):
        return False
    return True


def _pad_t(layer: PythonObject, fields: PythonObject, entries: PythonObject, x: PythonObject, explicit: Bool,
           mut pad_words: List[Int], context: PythonObject) raises -> PythonObject:
    """`Conv2d._pad_t`'s UNPACK half: the explicitly padded resident copy
    (allocated here; every word is stored by the pad) and its pad words in
    `pad_words`, or x (words left empty). The pad itself is the first step
    of the caller's one run (x_cnn/conv_layer_run.mojo; lane FW-CNN wave 6:
    it was its own crossing here)."""
    if not explicit:
        return x
    var xs = xcnn_shape(x)
    var xp = xcnn_out_new(entries, _padded(fields, xs), context)   # the pad stores every word
    pad_words = _pad_params(layer, fields, xs, 0)
    return xp


def _conv_forward_t(layer: PythonObject, fields: PythonObject, entries: PythonObject, x: PythonObject,
                    context: PythonObject) raises -> PythonObject:
    """`Conv2d._forward_t(x)`: x and the output resident."""
    # `fields`: admitted once by the caller; not re-admitted here.
    # `entries`: the caller's one `xcnn_entries(fields)` of this call (N136).
    var xs = xcnn_shape(x)
    _check_x(fields, xs)
    if not _res_ok(fields, entries, x, context):
        return xcnn_wrap(entries, xcnn_conv2d_forward_fields(layer, fields, xcnn_host_of(x, context), context), context)
    var values = _weight_pair(fields, context)
    var oshape = _conv_out(fields, xs)
    var out = xcnn_out_new(entries, oshape, context)   # the conv stores every word
    var explicit = _explicit(fields)
    var pad_words = List[Int]()
    var xp = _pad_t(layer, fields, entries, x, explicit, pad_words, context)
    var ps = xcnn_shape(xp)
    var prm = _conv_params(fields, ps)
    var nk = xcnn_keys()
    var groups = Int(py=py_item(fields, nk[].k_groups))
    var py = Python()
    var x_word = xcnn_word(x.h)
    var xp_word = xcnn_word(xp.h) if explicit else x_word   # xp is x without explicit padding
    # RUN, one typed call per route (x_cnn/conv_layer_run.mojo; lane FW-CNN wave 6): the explicit pad (it was its
    # own crossing in `_pad_t`), then the convolution with the same words
    if groups == 1:
        # G3: pins on first use (a no-op with the switch off). The auto-pinned
        # pair is exactly `_pinned` of both names; only when it holds no pair
        # (an explicit `pin_weights` on a binding without the resident route)
        # are the pins read again.
        var pair = _res_w_values(layer, fields, entries, values, context)
        var pw = pair[0]
        var pb = pair[1]
        if pw is None or pb is None:
            pw = _pinned(fields, entries, "weight_", xcnn_size(xcnn_shape(values[0])))
            pb = _pinned(fields, entries, "bias_", xcnn_size(xcnn_shape(values[1])))
        if pw is not None and pb is not None:
            # the pinned weights are read where they live
            var addrs: List[Int] = [xcnn_word(pw), xcnn_word(pb), xcnn_word(out.h)]
            var key = xcnn_ref(entries)
            try:
                with DeviceWorkReleased():
                    conv_layer_forward_dev_run(key, x_word, xp_word, explicit, pad_words, addrs[0], addrs[1], addrs[2],
                                               15, prm)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = out
                _ = values
                _ = xp
                raise released_error^
        else:
            var w = values[0]
            var bias = values[1]
            var addrs: List[Int] = [xcnn_ptr(w), xcnn_ptr(bias), xcnn_word(out.h)]
            var key = xcnn_ref(entries)
            try:
                with DeviceWorkReleased():
                    conv_layer_forward_dev_run(key, x_word, xp_word, explicit, pad_words, addrs[0], addrs[1], addrs[2],
                                               9, prm)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = out
                _ = values
                _ = xp
                raise released_error^
            _ = bias  # keep the Python object alive through the native call above
            _ = w  # keep the Python object alive through the native call above
    else:
        # each group's channels sliced, convolved and placed on the device
        var og = Int(py=py_item(fields, nk[].k_out_channels)) // groups
        var xg = xcnn_res_get(fields, entries, "xg", xcnn_size(ps) // groups, context)   # lane XCS: the native owner
        var yg = xcnn_res_get(fields, entries, "yg", xcnn_size(oshape) // groups, context)
        var inc = Int(py=py_item(fields, nk[].k_in_channels))
        var outc = Int(py=py_item(fields, nk[].k_out_channels))
        # the handle words are the same for every group
        var xgw = xcnn_word(xg)
        var ygw = xcnn_word(yg)
        var ow = xcnn_word(out.h)
        var key = xcnn_ref(entries)
        # every group in the same call (x_cnn/conv_groups_run.mojo; lane typed-core-L9 wave 6: was a door loop
        # copying each group's weight rows and bias into new host Arrays), the weight rows read in place
        # copied with the GIL held, as f2ed0dbf1e's per-group `_host_rows` copied them (audit lane ACNN, second run)
        var w = _held_copy(values[0], context)
        var bias = _held_copy(values[1], context)
        var hosts: List[Int] = [xcnn_ptr(w), xcnn_ptr(bias)]
        var wrow = conv_run_row_width(xcnn_shape(values[0]))   # the copy is flat
        try:
            with DeviceWorkReleased():
                conv_layer_groups_forward_dev_run(key, x_word, xp_word, explicit, pad_words, xgw, ygw, ow, hosts[0],
                                                  hosts[1], ps, oshape, inc, outc, groups, og, wrow, prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = out
            _ = w
            _ = xp
            _ = bias
            raise released_error^
        _ = bias  # keep the Python objects alive through the native call above
        _ = w
    _set(fields, "_x", x)
    _set(fields, "_xp", xp)
    return out


def _group_dev(fields: PythonObject, entries: PythonObject) raises -> Bool:
    """`Conv2d._group_dev(b)`: a grouped conv of host arrays on the `_m` forms."""
    var nk = xcnn_keys()
    return (Int(py=py_item(fields, nk[].k_groups)) > 1 and xcnn_mixed(entries) and xcnn_idn(entries, XCNN_F_GROUP)
            and (not _explicit(fields) or xcnn_idn(entries, XCNN_F_PAD)))


def xcnn_conv2d_forward(layer: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Conv2d.forward(x)` for direct callers: admits the layer, then runs."""
    # The tensor test stays ahead of the admission, as before.
    if xcnn_is_t(x, context):
        var admitted = _conv_admit(layer, context)
        return _conv_forward_t(layer, admitted, xcnn_entries(layer, admitted, context), x, context)
    return xcnn_conv2d_forward_fields(layer, _conv_admit(layer, context), x, context)


def xcnn_conv2d_forward_fields(layer: PythonObject, fields: PythonObject, x: PythonObject,
                               context: PythonObject) raises -> PythonObject:
    """`Conv2d.forward(x)` on fields the caller admitted once."""
    if xcnn_is_t(x, context):
        return _conv_forward_t(layer, fields, xcnn_entries(layer, fields, context), x, context)
    var a = x
    var xs = xcnn_shape(a)
    _check_x(fields, xs)
    var entries = xcnn_entries(layer, fields, context)
    if _group_dev(fields, entries):
        var out = xcnn_host_of(_conv_forward_t(layer, fields, entries, xcnn_wrap(entries, a, context), context), context)
        _set(fields, "_x", a)
        _set(fields, "_xp", PythonObject(None))
        return out
    var py = Python()
    # UNPACK: the padded copy is allocated here (the pad itself is the run's first step)
    var explicit = _explicit(fields)
    var xp = a
    var pad_words = List[Int]()
    if explicit:
        xp = xcnn_host_f32(_padded(fields, xs), context)
        pad_words = _pad_params(layer, fields, xs, -1)
    var values = _weight_pair(fields, context)
    var ps = xcnn_shape(xp)
    var prm = _conv_params(fields, ps)
    var oshape = _conv_out(fields, xs)   # native shape rule (N149)
    var out = xcnn_host_f32(oshape, context)
    var nk = xcnn_keys()
    var groups = Int(py=py_item(fields, nk[].k_groups))
    var cg = Int(py=py_item(fields, nk[].k_in_channels)) // groups
    var og = Int(py=py_item(fields, nk[].k_out_channels)) // groups
    var key = xcnn_ref(entries)
    # RUN, one typed call (x_cnn/conv_layer_run.mojo; lane FW-CNN wave 6: the explicit pad was its own crossing
    # before the weight admission): the pad, then every group over whole buffers (x_cnn/conv_groups_run.mojo;
    # lane typed-core-L9 wave 6: was a door loop allocating a Python Array per group)
    # the weight rows and bias copied with the GIL held, as f2ed0dbf1e's `_host_rows` copied them (every group, groups
    # 1 included); a grouped conv's host input channels likewise (`_channels`), unless the run's pad writes our own
    # padded copy (audit lane ACNN, second run)
    var w = _held_copy(values[0], context)
    var bias = _held_copy(values[1], context)
    # (the grouped input's held copy is group-major, read in place by the run: one copy, as `_channels` made)
    var x_grouped = groups > 1 and not explicit
    var a_held = _held_groups(a, groups, cg, context) if x_grouped else a
    var a_addr = xcnn_ptr(a_held)
    var xp_addr = xcnn_ptr(xp) if explicit else a_addr   # xp is a without explicit padding: one admission, as before
    var addrs: List[Int] = [xcnn_ptr(w), xcnn_ptr(bias), xcnn_ptr(out)]
    var wrow = conv_run_row_width(xcnn_shape(values[0]))   # the copy is flat: the row width of the weight's shape
    try:
        with DeviceWorkReleased():
            conv_layer_forward_host_run(key, a_addr, xp_addr, explicit, pad_words, addrs[0], addrs[1], addrs[2], ps,
                                        oshape, groups, cg, og, wrow, prm, x_grouped)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = a_held
        _ = w
        _ = xp
        _ = bias
        _ = a
        raise released_error^
    _ = a
    _ = a_held
    _ = bias  # keep the Python objects alive through the native call above
    _ = w
    _ = xp
    _ = out
    _set(fields, "_x", a)
    _set(fields, "_xp", xp)
    return out


def xcnn_conv_forward(layer: PythonObject, fields: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Conv2d.forward` / `Conv1d.forward` (Conv2d over (N, C, 1, L))."""
    # `fields`: admitted once by `xcnn_conv_layers` before any input is read,
    # so the first error for a bad layer or bad x is the one raised before.
    var b = xcnn_builtins()
    var nk = xcnn_keys()
    if py_type(layer) is not py_item(context, nk[].k_xcnn_conv1d_class):
        var value = x if xcnn_is_t(x, context) else _snapshot(x, "x", context)
        return xcnn_conv2d_forward_fields(layer, fields, value, context)
    if xcnn_is_t(x, context):
        var s = xcnn_shape(x)
        conv_run_check_ncl(s)
        var out = xcnn_conv2d_forward_fields(layer, fields, xcnn_reshape_t(x, conv_run_four(s), context), context)
        return xcnn_reshape_t(out, conv_run_three(xcnn_shape(out)), context)
    var a = _snapshot(x, "x", context)
    var s = xcnn_shape(a)
    conv_run_check_ncl(s)
    var out = xcnn_conv2d_forward_fields(layer, fields, xcnn_reshape(a, conv_run_four(s), context), context)
    return xcnn_reshape(out, conv_run_three(xcnn_shape(out)), context)


# ---------------------------------------------------------------- ReLU and add

def xcnn_relu_forward(layer: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_ReLU.forward(x)`."""
    var fields = _fields(layer)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var entries = Optional[PythonObject]()   # resolved once per call (N136)
    var py = Python()
    if xcnn_is_t(x, context):
        var b = xcnn_entries(layer, fields, context)
        entries = py_present(b)
        var xs = xcnn_shape(x)
        if xcnn_on_dev(b, x, context) and xcnn_idn(b, XCNN_F_LAYER_IO) and xcnn_size(xs) > 0:
            var out = xcnn_new(b, xs, False, context)
            var xw = xcnn_word(x.h)
            var ow = xcnn_word(out.h)
            var key = xcnn_ref(b)
            try:
                with DeviceWorkReleased():
                    conv_run_map2_m(key, xw, xw, ow, 7, 0, xcnn_size(xs))
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = fields
                _ = out
                raise released_error^
            _set(fields, "_x", x)
            return out
    var a = xcnn_f32(x, "x", context)
    var xs = xcnn_shape(a)
    var out = xcnn_host_f32(xs, context)
    if not entries:
        entries = py_present(xcnn_entries(layer, fields, context))
    var addrs: List[Int] = [xcnn_ptr(a), xcnn_ptr(out)]
    var key = xcnn_ref(entries.value())
    try:
        with DeviceWorkReleased():
            conv_run_relu_forward(key, addrs[0], addrs[1], xcnn_size(xs))
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = out
        _ = a
        raise released_error^
    _ = out  # keep the Python object alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _set(fields, "_x", a)
    return out


def _add(entries: PythonObject, left: PythonObject, right: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_add(binding, a, b)`."""
    var a = xcnn_f32(left, "a", context)
    var c = xcnn_f32(right, "b", context)
    var s = xcnn_shape(a)
    var out = xcnn_host_f32(s, context)
    var addrs: List[Int] = [xcnn_ptr(a), xcnn_ptr(c), xcnn_ptr(out)]
    var key = xcnn_ref(entries)
    var py = Python()
    try:
        with DeviceWorkReleased():
            conv_run_add(key, addrs[0], addrs[1], addrs[2], xcnn_size(s))
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = a
        _ = c
        raise released_error^
    _ = out  # keep the Python object alive through the native call above
    _ = c  # keep the Python object alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    return out


# ---------------------------------------------------------------- BasicBlock lifecycle and backward

def _block_new(class_key: String, context: PythonObject) raises -> PythonObject:
    var b = xcnn_builtins()
    return py_call(b.object.__new__, context[PythonObject(class_key)])


def _block_conv(inc: PythonObject, outc: PythonObject, kernel: Int, stride: PythonObject,
                padding: Int, seed: PythonObject, mode: PythonObject, device: PythonObject,
                context: PythonObject) raises -> PythonObject:
    var layer = _block_new("xcnn_conv2d_class", context)
    _ = _conv_init(layer, Python.tuple(inc, outc, kernel, stride, padding, 1, 1, False, "zeros", seed,
                                      PythonObject(None), mode, device), False, context)
    return layer


def _block_bn(channels: PythonObject, mode: PythonObject, device: PythonObject,
              context: PythonObject) raises -> PythonObject:
    var layer = _block_new("xcnn_bn_class", context)
    _ = xcnn_bn_layers(layer, XCNN_OPN_BN_INIT,
                       Python.tuple(channels, 1e-5, 0.1, True, True, PythonObject(None), mode, device), context)
    return layer


def _block_init(block: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    xcnn_device_word(args, 7)
    neural_plain_value(args, 0, Python.dict(admission_context=context))
    var fields = _fields(block)
    # The block's device, checked once here; every child layer takes it
    # where it takes the block's numeric mode.
    var device = args[7]
    xcnn_device_init(block, fields, device, context)
    var inc = PythonObject(_dimension(args[0], "inplanes", context))
    var outc = PythonObject(_dimension(args[1], "planes", context))
    var stride = PythonObject(_dimension(args[2], "stride", context))
    var b = xcnn_builtins()
    var seed = PythonObject(0) if args[4] is None else py_call(b.int, args[4])
    var mode = args[6]
    _set(fields, "numeric_mode", mode)
    _set(fields, "input_shape", args[5])
    _set(fields, "conv1", _block_conv(inc, outc, 3, stride, 1, seed, mode, device, context))
    _set(fields, "bn1", _block_bn(outc, mode, device, context))
    var relu1 = _block_new("xcnn_relu_class", context)
    var relu2 = _block_new("xcnn_relu_class", context)
    _set(_fields(relu1), "numeric_mode", mode)
    _set(_fields(relu2), "numeric_mode", mode)
    xcnn_device_inherit(_fields(relu1), fields)
    xcnn_device_inherit(_fields(relu2), fields)
    _set(fields, "relu1", relu1)
    _set(fields, "conv2", _block_conv(inc=outc, outc=outc, kernel=3, stride=PythonObject(1), padding=1,
                                    seed=seed + PythonObject(1), mode=mode, device=device, context=context))
    _set(fields, "bn2", _block_bn(outc, mode, device, context))
    _set(fields, "relu2", relu2)
    var ds = args[3]
    var use_ds = (Int(py=stride) != 1 or Int(py=inc) != Int(py=outc)) if ds is None else Bool(py=py_call(b.bool, ds))
    var downsample = PythonObject(None)
    if use_ds:
        downsample = Python.list(_block_conv(inc, outc, 1, stride, 0, seed + PythonObject(2), mode, device, context),
                                 _block_bn(outc, mode, device, context))
    _set(fields, "downsample", downsample)
    _set(fields, "training", PythonObject(True))
    # The block's state is its sublayers' weights and statistics, none of them
    # a public field of the block, so it is fitted from construction (the
    # `is_fitted` rule, bindings/mode_metadata_native_door.mojo `_fitted`), as
    # the neural blocks are. Without the flag `digest_` refused on every block
    # (lane covn-digest, 2026-12-01; rows in
    # bindings/mojolearn/_digest_rows_neural.py).
    _set(fields, "_mojolearn_fitted", PythonObject(True))
    return PythonObject(None)


def _block_fields(block: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(block)
    var mods = NativeModules()
    var admission = Python.dict(admission_context=context)
    for name in ["numeric_mode", "input_shape", "training"]:  # small-loop(block configuration)
        neural_plain_value(mods, py_get(fields, PythonObject(name)), 0, admission)
    for name in ["conv1", "conv2", "bn1", "bn2", "relu1", "relu2"]:  # small-loop(fixed residual block layers)
        var expected = "xcnn_conv2d_class" if name.startswith("conv") else ("xcnn_bn_class" if name.startswith("bn") else "xcnn_relu_class")
        if py_type(fields[PythonObject(name)]) is not context[PythonObject(expected)]:
            raise Error("TypeError: BasicBlock requires native convolution, batch normalization and ReLU layers")
    var nk = xcnn_keys()
    var ds = py_item(fields, nk[].k_downsample)
    if ds is not None:
        var b = xcnn_builtins()
        if (py_type(ds) is not b.list and py_type(ds) is not b.tuple) or len(ds) != 2:
            raise Error("TypeError: BasicBlock downsample requires a native convolution/batch-normalization pair")
        if py_type(ds[0]) is not py_item(context, nk[].k_xcnn_conv2d_class) or py_type(ds[1]) is not py_item(context, nk[].k_xcnn_bn_class):
            raise Error("TypeError: BasicBlock downsample cannot invoke Python layer hooks")
    return fields


def _block_train(block: PythonObject, value: PythonObject, context: PythonObject) raises -> PythonObject:
    neural_plain_value(value, 0, Python.dict(admission_context=context))
    var fields = _block_fields(block, context)
    var mode = PythonObject(Bool(py=py_call(xcnn_builtins().bool, value)))
    _set(fields, "training", mode)
    var nk = xcnn_keys()
    _ = xcnn_bn_layers(py_item(fields, nk[].k_bn1), XCNN_OPN_BN_TRAIN, Python.tuple(mode), context)
    _ = xcnn_bn_layers(py_item(fields, nk[].k_bn2), XCNN_OPN_BN_TRAIN, Python.tuple(mode), context)
    if py_item(fields, nk[].k_downsample) is not None:
        _ = xcnn_bn_layers(py_item(fields, nk[].k_downsample)[1], XCNN_OPN_BN_TRAIN, Python.tuple(mode), context)
    return block


def _relu_backward(layer: PythonObject, gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(layer)
    var nk = xcnn_keys()
    var stored = py_get(fields, nk[].k__x)
    if stored is None:
        raise Error("RuntimeError: ReLU backward requires a prior forward")
    var entries = xcnn_entries(layer, fields, context)
    var py = Python()
    if xcnn_on_dev(entries, stored, context) and xcnn_on_dev(entries, gradient, context):
        var shape = xcnn_shape(stored)
        conv_run_check_relu(shape, xcnn_shape(gradient))
        var dx = xcnn_out_new(entries, shape, context)
        var addrs: List[Int] = [xcnn_word(stored.h), xcnn_word(gradient.h), xcnn_word(dx.h)]
        var key = xcnn_ref(entries)
        try:
            with DeviceWorkReleased():
                conv_run_map2_m(key, addrs[0], addrs[1], addrs[2], 7, 1, xcnn_size(shape))
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = dx
            _ = entries
            _ = stored
            raise released_error^
        return dx
    var x = _snapshot(stored, "x", context)
    var g = _snapshot(gradient, "grad_out", context)
    var shape = xcnn_shape(x)
    conv_run_check_relu(shape, xcnn_shape(g))
    var dx = xcnn_host_f32(shape, context)
    var addrs: List[Int] = [xcnn_ptr(x), xcnn_ptr(g), xcnn_ptr(dx)]
    var key = xcnn_ref(entries)
    try:
        with DeviceWorkReleased():
            conv_run_relu_backward(key, addrs[0], addrs[1], addrs[2], xcnn_size(shape))
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = g
        _ = dx
        _ = x
        raise released_error^
    _ = dx  # keep the Python object alive through the native call above
    _set(fields, "_x", x)
    _ = g
    return dx


def _block_conv_backward(block: PythonObject, conv: PythonObject, entries: PythonObject,
                         xh: PythonObject, shape: List[Int], gh: PythonObject, name: String,
                         context: PythonObject) raises -> PythonObject:
    var fields = _conv_admit(conv, context)
    var values = _weight_pair(fields, context)
    var w = values[0]
    var ws = xcnn_shape(w)
    var nk = xcnn_keys()
    var outc = Int(py=py_item(fields, nk[].k_out_channels))
    # lane XCS: the block's and the conv's native owners (`xcnn_dev_get(block, ...)` read the block's fields the same way)
    var dxh = xcnn_res_get(_fields(block), entries, name, xcnn_size(shape), context)
    var py = Python()
    if xcnn_resident(entries, context):
        var pin = _res_w_values(conv, fields, entries, values, context)[0]
        var gwh = xcnn_res_get(fields, entries, "gw", xcnn_size(ws), context)
        var gbh = xcnn_res_get(fields, entries, "gb", outc, context)
        var addrs: List[Int] = [xcnn_word(xh), xcnn_word(pin) if pin is not None else xcnn_ptr(w),
                                xcnn_word(gh), xcnn_word(dxh), xcnn_word(gwh), xcnn_word(gbh)]
        var dev_word = 63 if pin is not None else 61
        var prm = _conv_params(fields, shape)
        var key = xcnn_ref(entries)
        try:
            with DeviceWorkReleased():
                conv_run_backward_m(key, addrs[0], addrs[1], addrs[2], addrs[3], addrs[4], addrs[5], dev_word, prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = dxh
            _ = gbh
            _ = gwh
            raise released_error^
        var dev = xcnn_res(fields, entries, context)
        xcnn_res_mark(dev, XR_GW_PENDING, True)   # was `_gw_dev = (dev, gwh)`
        _set(fields, "_gw_1d", PythonObject(False))
        xcnn_res_mark(dev, XR_GB_PENDING, _truth(py_item(fields, nk[].k_bias)))   # was `_gb_dev = (dev, gbh)` or None
        if not _truth(py_item(fields, nk[].k_bias)):
            _set(fields, "grad_bias_", _zeros([outc], context))
    else:
        var dw = xcnn_host_f32(ws, context)
        var db = xcnn_host_f32([outc], context)
        var addrs: List[Int] = [xcnn_word(xh), xcnn_ptr(w), xcnn_word(gh), xcnn_word(dxh), xcnn_ptr(dw), xcnn_ptr(db)]
        var prm = _conv_params(fields, shape)
        var key = xcnn_ref(entries)
        try:
            with DeviceWorkReleased():
                conv_run_backward_m(key, addrs[0], addrs[1], addrs[2], addrs[3], addrs[4], addrs[5], 13, prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = dw
            _ = dxh
            _ = db
            raise released_error^
        _save_gradients(fields, dw, db, context)
    _ = w
    return dxh


def _block_backward_chain(block: PythonObject, fields: PythonObject, entries: PythonObject,
                          gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    var chain = py_item(fields, nk[].k__chain)
    neural_string_keys(chain)
    # small-loop(fixed residual chain metadata)
    for name in ["x", "s1", "s2", "xh", "c1", "b1", "r1", "c2", "s", "d1", "sd"]:
        # small-loop(fixed residual chain metadata)
        neural_plain_value(chain[PythonObject(name)], 0, PythonObject(None))
    var shape = _as_list(py_item(chain, nk[].k_x))
    var s1 = _as_list(py_item(chain, nk[].k_s1))
    var s2 = _as_list(py_item(chain, nk[].k_s2))
    var gt = xcnn_is_t(gradient, context)
    if gt and not xcnn_on_dev(entries, gradient, context):
        return xcnn_wrap(entries, _block_backward_chain(block, fields, entries, xcnn_host_of(gradient, context), context), context)
    var g = gradient if gt else _snapshot(gradient, "grad_out", context)
    conv_run_check_block_grad(xcnn_shape(g), s2)
    var n2 = xcnn_size(s2)
    var n1 = xcnn_size(s1)
    # a host gradient: the block's array "g" of its size (the one `xcnn_dev_upload` took); its upload is the first
    # step of the ReLU gradient's run (lane FW-CNN wave 6)
    var g_src = 0
    var g_count = 0
    var gh = PythonObject(None)
    if gt:
        gh = g.h
    else:
        g_count = Int(py=g.size)
        gh = xcnn_res_get(fields, entries, "g", g_count, context)   # lane XCS: the block's native owner
        g_src = xcnn_ptr(g)
    var gs = xcnn_res_get(fields, entries, "gs", n2, context)
    var py = Python()
    var s_words: List[Int] = [xcnn_word(py_item(chain, nk[].k_s)), xcnn_word(gh), xcnn_word(gs)]
    var key = xcnn_ref(entries)
    try:
        with DeviceWorkReleased():
            conv_layer_block_relu_grad_run(key, g_src, g_count, s_words[0], s_words[1], s_words[2], n2)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = gs
        _ = chain
        _ = g
        raise released_error^
    var gb2 = xcnn_res_get(fields, entries, "gb2", n2, context)
    xcnn_bn_backward_dev(py_item(fields, nk[].k_bn2), entries, py_item(chain, nk[].k_c2), gs, gb2, True, context)
    var gr1 = _block_conv_backward(block, py_item(fields, nk[].k_conv2), entries, py_item(chain, nk[].k_r1), s1, gb2, "gr1", context)
    var gc1 = xcnn_res_get(fields, entries, "gc1", n1, context)
    var gb1 = xcnn_res_get(fields, entries, "gb1", n1, context)
    var r_words: List[Int] = [xcnn_word(py_item(chain, nk[].k_b1)), xcnn_word(gr1), xcnn_word(gb1)]
    try:
        with DeviceWorkReleased():
            conv_run_map2_m(key, r_words[0], r_words[1], r_words[2], 7, 1, n1)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = gc1
        _ = gs
        _ = gb1
        _ = chain
        _ = g
        raise released_error^
    xcnn_bn_backward_dev(py_item(fields, nk[].k_bn1), entries, py_item(chain, nk[].k_c1), gb1, gc1, True, context)
    var gx1 = _block_conv_backward(block, py_item(fields, nk[].k_conv1), entries, py_item(chain, nk[].k_xh), shape, gc1, "gx1", context)
    var gi = gs
    var ds = py_item(fields, nk[].k_downsample)
    if ds is not None:
        var gd = xcnn_res_get(fields, entries, "gd", n2, context)
        xcnn_bn_backward_dev(ds[1], entries, py_item(chain, nk[].k_d1), gs, gd, True, context)
        gi = _block_conv_backward(block, ds[0], entries, py_item(chain, nk[].k_xh), shape, gd, "gdx", context)
    var dx = xcnn_out_new(entries, shape, context) if gt else xcnn_host_f32(shape, context)
    var d_words: List[Int] = [xcnn_word(gx1), xcnn_word(gi), xcnn_word(dx.h) if gt else xcnn_ptr(dx)]
    try:
        with DeviceWorkReleased():
            conv_run_map2_m(key, d_words[0], d_words[1], d_words[2], 7 if gt else 3, 2, xcnn_size(shape))
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = dx
        _ = g
        raise released_error^
    _ = dx  # keep the Python object alive through the native call above
    _ = g
    return dx


def _block_backward(block: PythonObject, gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _block_fields(block, context)
    var entries = xcnn_entries(block, fields, context)
    var nk = xcnn_keys()
    var dev = py_get(fields, nk[].k__dev)
    if py_get(fields, nk[].k__chain) is not None and dev is not None:
        # lane XCS: the block's resident table is its native owner (was a `_Dev` of the connected class)
        if not xcnn_resident_is(dev):
            raise Error("TypeError: BasicBlock requires native resident storage")
        if xcnn_res_on(dev, entries):
            return _block_backward_chain(block, fields, entries, gradient, context)
    if xcnn_is_t(gradient, context):
        return xcnn_wrap(entries, _block_backward(block, xcnn_host_of(gradient, context), context), context)
    var g = _relu_backward(py_item(fields, nk[].k_relu2), gradient, context)
    var gm = xcnn_bn_backward(py_item(fields, nk[].k_bn2), g, context)
    gm = _conv_backward(py_item(fields, nk[].k_conv2), Python.tuple(gm, PythonObject(None)), context)
    gm = _relu_backward(py_item(fields, nk[].k_relu1), gm, context)
    gm = xcnn_bn_backward(py_item(fields, nk[].k_bn1), gm, context)
    gm = _conv_backward(py_item(fields, nk[].k_conv1), Python.tuple(gm, PythonObject(None)), context)
    var gi = g
    var ds = py_item(fields, nk[].k_downsample)
    if ds is not None:
        gi = _conv_backward(ds[0], Python.tuple(xcnn_bn_backward(ds[1], g, context), PythonObject(None)), context)
    return _add(entries, gm, gi, context)


def _block_parameters(block: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _block_fields(block, context)
    var nk = xcnn_keys()
    var layers = Python.list(py_item(fields, nk[].k_conv1), py_item(fields, nk[].k_bn1), py_item(fields, nk[].k_conv2), py_item(fields, nk[].k_bn2))
    var ds = py_item(fields, nk[].k_downsample)
    var b = xcnn_builtins()
    if ds is not None:
        _ = py_call(layers.append, ds[0])
        _ = py_call(layers.append, ds[1])
    var out = Python.list()
    for i in range(len(layers)):  # driver-loop: block parameter ownership descriptors
        var layer = layers[i]
        _ = py_call(out.append, Python.tuple(layer, "weight_", "grad_weight_"))
        if py_type(layer) is py_item(context, nk[].k_xcnn_bn_class):
            _ = py_call(out.append, Python.tuple(layer, "bias_", "grad_bias_"))
    return out


# ---------------------------------------------------------------- BasicBlock forward

def _block_convs(fields: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    var convs = Python.list(py_item(fields, nk[].k_conv1), py_item(fields, nk[].k_conv2))
    var ds = py_item(fields, nk[].k_downsample)
    if ds is not None and _truth(ds):
        _ = py_call(py_call(xcnn_builtins().getattr, convs, "append"), ds[0])
    return convs


def _chain_fields(fields: PythonObject, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    """The admitted fields of the block's conv layers (conv1, conv2, then the
    downsample conv when present) when the resident chain applies, else None.
    `_forward_chain` reuses them, so each conv is admitted once per forward
    (`_conv_dev` re-admitted it). The chain path writes only `_pins`,
    `_pin_src`, `_x` and `_xp`, none of them admitted fields, so the reused
    admission is the one the re-admission would have repeated."""
    if not xcnn_mixed(entries):
        return PythonObject(None)
    var convs = _block_convs(fields)
    var admitted = Python.list()
    var nk = xcnn_keys()
    for i in range(len(convs)):  # driver-loop: over the block's conv layers
        var f = _conv_admit(convs[i], context)
        if Int(py=py_item(f, nk[].k_groups)) != 1 or _explicit(f):
            return PythonObject(None)
        _ = py_call(admitted.append, f)
    return admitted


def _conv_dev(block: PythonObject, entries: PythonObject, conv: PythonObject, cf: PythonObject, xh: PythonObject,
              xshape: List[Int], name: String, x_src: Int, x_count: Int, context: PythonObject) raises -> PythonObject:
    """`BasicBlock._conv_dev`: conv of resident `xh` into the block's
    resident array `name`; (handle, out shape). `cf`: the conv's fields as
    `_chain_fields` admitted them. `x_src`: a host block input the run
    uploads into `xh` first (0: `xh` holds it; lane FW-CNN wave 6: the
    upload was its own crossing in `_forward_chain`)."""
    # The conv's own mode check and `numeric_mode_` record stay (they were a
    # side effect of resolving its entries for the shape crossing).
    _ = xcnn_entries(conv, cf, context)
    var oshape = _conv_out(cf, xshape)
    var yh = xcnn_res_get(_fields(block), entries, name, xcnn_size(oshape), context)   # lane XCS: the block's owner
    var values = _weight_pair(cf, context)
    var pins = _res_w_values(conv, cf, entries, values, context)   # G3: the auto-pinned weights (None with the switch off)
    var py = Python()
    if pins[0] is not None and pins[1] is not None:
        var addrs: List[Int] = [xcnn_word(xh), xcnn_word(pins[0]), xcnn_word(pins[1]), xcnn_word(yh)]
        var prm = _conv_params(cf, xshape)
        var key = xcnn_ref(entries)
        try:
            with DeviceWorkReleased():
                conv_layer_block_conv_run(key, x_src, x_count, addrs[0], addrs[1], addrs[2], addrs[3], 15, prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = yh
            _ = values
            raise released_error^
    else:
        var w = values[0]
        var bias = values[1]
        var addrs: List[Int] = [xcnn_word(xh), xcnn_ptr(w), xcnn_ptr(bias), xcnn_word(yh)]
        var prm = _conv_params(cf, xshape)
        var key = xcnn_ref(entries)
        try:
            with DeviceWorkReleased():
                conv_layer_block_conv_run(key, x_src, x_count, addrs[0], addrs[1], addrs[2], addrs[3], 9, prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = yh
            raise released_error^
        _ = bias  # keep the Python object alive through the native call above
        _ = w  # keep the Python object alive through the native call above
    return Python.tuple(yh, xcnn_tuple(oshape))


def _bn_dev(block: PythonObject, entries: PythonObject, bn: PythonObject, xh: PythonObject, shape: List[Int],
            name: String, context: PythonObject) raises -> PythonObject:
    """`BasicBlock._bn_dev`: BN of resident `xh` into the block's resident
    array `name`."""
    var bf = _bn_admit(bn, context)
    var n = shape[0]
    var c = shape[1]
    var hw = conv_run_spatial(shape)
    var nk = xcnn_keys()
    conv_run_check_channels(c, Int(py=py_item(bf, nk[].k_num_features)))
    var block_fields = _fields(block)   # lane XCS: the block's native owner (`xcnn_dev_get(block, ...)` read these)
    var yh = xcnn_res_get(block_fields, entries, name, n * c * hw, context)
    _ = xcnn_bn_forward_dev(bn, bf, entries, xh, yh, n, c, hw, True, context)
    _set(bf, "_xdev", xh)
    _set(bf, "_x", PythonObject(None))
    _set(bf, "_shape", xcnn_tuple(shape))
    _set(bf, "_xdev_dev", xcnn_res(block_fields, entries, context))
    return yh


def _as_list(shape: PythonObject) raises -> List[Int]:
    neural_plain_value(shape, 0, PythonObject(None))
    var out = List[Int]()
    for i in range(len(shape)):  # driver-loop: over shape words
        out.append(Int(py=shape[i]))
    return out^


def _forward_chain(block: PythonObject, fields: PythonObject, entries: PythonObject, convf: PythonObject,
                   x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`BasicBlock._forward_chain(b, x)`: the whole block on resident arrays."""
    _ = xcnn_res(fields, entries, context)   # lane XCS: the block's native owner (made / settled first, as before)
    var xs = xcnn_shape(x)
    conv_run_check_rank(xs)
    var nk = xcnn_keys()
    var conv1 = py_item(fields, nk[].k_conv1)
    conv_run_check_channels(xs[1], Int(py=py_item(convf[0], nk[].k_in_channels)))
    var xt = xcnn_is_t(x, context)
    # a host block input: the block's array "x" of its size (the one `xcnn_dev_upload` took); its upload is the
    # first step of conv1's run (lane FW-CNN wave 6)
    var x_src = 0
    var x_count = 0
    var xh = PythonObject(None)
    if xt:
        xh = x.h
    else:
        x_count = Int(py=x.size)
        xh = xcnn_res_get(fields, entries, "x", x_count, context)
        x_src = xcnn_ptr(x)
    var c1 = _conv_dev(block, entries, conv1, convf[0], xh, xs, "c1", x_src, x_count, context)
    var s1 = _as_list(c1[1])
    var n1 = xcnn_size(s1)
    var r1 = xcnn_res_get(fields, entries, "r1", n1, context)
    var b1 = _bn_dev(block, entries, py_item(fields, nk[].k_bn1), c1[0], s1, "b1", context)
    var py = Python()
    var b1w = xcnn_word(b1)
    var r1w = xcnn_word(r1)
    var key = xcnn_ref(entries)
    try:
        with DeviceWorkReleased():
            conv_run_map2_m(key, b1w, b1w, r1w, 7, 0, n1)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = c1
        _ = xh
        _ = r1
        _ = b1
        _ = conv1
        raise released_error^
    var c2 = _conv_dev(block, entries, py_item(fields, nk[].k_conv2), convf[1], r1, s1, "c2", 0, 0, context)
    var s2 = _as_list(c2[1])
    var n2 = xcnn_size(s2)
    var b2 = _bn_dev(block, entries, py_item(fields, nk[].k_bn2), c2[0], s2, "b2", context)
    var idh = xh
    var ds = py_item(fields, nk[].k_downsample)
    var downsampled = ds is not None and _truth(ds)
    var d1 = PythonObject(None)
    var sd = PythonObject(None)
    if downsampled:
        var made = _conv_dev(block, entries, ds[0], convf[2], xh, xs, "d1", 0, 0, context)   # xh uploaded by conv1's run
        d1 = made[0]
        sd = made[1]
        idh = _bn_dev(block, entries, ds[1], d1, _as_list(sd), "d2", context)
    else:
        conv_run_check_identity(xcnn_size(xs), n2)
    var sh = xcnn_res_get(fields, entries, "s", n2, context)
    var sum_words: List[Int] = [xcnn_word(b2), xcnn_word(idh), xcnn_word(sh)]
    # the output is allocated before the tail's one call (it was allocated between the sum and the ReLU)
    var y = xcnn_out_new(entries, s2, context) if xt else xcnn_host_f32(s2, context)   # the ReLU stores every word
    var y_word = xcnn_word(y.h) if xt else xcnn_ptr(y)
    try:
        with DeviceWorkReleased():
            # RUN (x_cnn/conv_layer_run.mojo; lane FW-CNN wave 6): the residual sum, then the ReLU into y
            conv_layer_sum_relu_run(key, sum_words[0], sum_words[1], sum_words[2], y_word, 7 if xt else 3, n2)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = sd
        _ = ds
        _ = c1
        _ = sh
        _ = c2
        _ = y
        _ = xh
        _ = r1
        _ = b1
        _ = d1
        raise released_error^
    _ = y  # keep the Python object alive through the native call above
    var chain = Python.dict()
    py_setitem(chain, nk[].k_x, xcnn_tuple(xs))
    py_setitem(chain, nk[].k_xt, x if xt else PythonObject(None))
    py_setitem(chain, nk[].k_s1, c1[1])
    py_setitem(chain, nk[].k_s2, c2[1])
    py_setitem(chain, nk[].k_xh, xh)
    py_setitem(chain, nk[].k_c1, c1[0])
    py_setitem(chain, nk[].k_b1, b1)
    py_setitem(chain, nk[].k_r1, r1)
    py_setitem(chain, nk[].k_c2, c2[0])
    py_setitem(chain, nk[].k_s, sh)
    py_setitem(chain, nk[].k_d1, d1 if downsampled else ds)
    py_setitem(chain, nk[].k_sd, sd if downsampled else ds)
    _set(fields, "_chain", chain)
    var c1f = convf[0]
    _set(c1f, "_x", x)
    _set(c1f, "_xp", x)
    return y


def xcnn_block_forward(block: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`BasicBlock.forward(x)`."""
    var fields = _block_fields(block, context)
    var entries = xcnn_entries(block, fields, context)
    if xcnn_is_t(x, context):
        var tconvf = _chain_fields(fields, entries, context)
        if tconvf is not None and xcnn_on_dev(entries, x, context):
            return _forward_chain(block, fields, entries, tconvf, x, context)
        return xcnn_wrap(entries, xcnn_block_forward(block, xcnn_host_of(x, context), context), context)
    var a = xcnn_f32(x, "x", context)
    var convf = _chain_fields(fields, entries, context)
    if convf is not None:
        return _forward_chain(block, fields, entries, convf, a, context)
    _set(fields, "_chain", PythonObject(None))
    var nk = xcnn_keys()
    var out = xcnn_relu_forward(py_item(fields, nk[].k_relu1), xcnn_bn_forward(py_item(fields, nk[].k_bn1), xcnn_conv2d_forward(py_item(fields, nk[].k_conv1), a, context), context), context)
    out = xcnn_bn_forward(py_item(fields, nk[].k_bn2), xcnn_conv2d_forward(py_item(fields, nk[].k_conv2), out, context), context)
    var identity = a
    var ds = py_item(fields, nk[].k_downsample)
    if ds is not None and _truth(ds):
        identity = xcnn_bn_forward(ds[1], xcnn_conv2d_forward(ds[0], a, context), context)
    return xcnn_relu_forward(py_item(fields, nk[].k_relu2), _add(entries, out, identity, context), context)


# ---------------------------------------------------------------- dispatch

def _flat_rows(out_buf: PythonObject, context: PythonObject) raises -> PythonObject:
    var s = xcnn_shape(out_buf)
    var rest = conv_run_tail_size(s)
    if xcnn_is_t(out_buf, context):
        return xcnn_reshape_t(out_buf, [s[0], rest], context)
    return xcnn_reshape(out_buf, [s[0], rest], context)


def _rows(fields: PythonObject, source: PythonObject, required: Bool, context: PythonObject) raises -> PythonObject:
    # `fields`: the layer's `_fields` dict the dispatcher already read.
    var a = xcnn_f32(source, "X", context)
    var s = xcnn_shape(a)
    var nk = xcnn_keys()
    var declared = py_get(fields, nk[].k_input_shape)
    if len(s) == 2:
        if declared is None:
            if required:
                raise Error("mojolearn: row input needs input_shape=(C, H, W)")
            return a
        var dims = List[Int]()
        dims.append(s[0])
        neural_plain_value(declared, 0, PythonObject(None))
        var given = declared
        for i in range(len(given)):  # driver-loop: over the declared sample shape words
            dims.append(Int(py=given[i]))
        return xcnn_reshape(a, dims, context)
    return a


def xcnn_conv_layers(layer: PythonObject, operation: Int, name: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if operation == XCNN_OPN_BLOCK_INIT:
        return _block_init(layer, args, context)
    if operation == XCNN_OPN_BLOCK_TRAIN:
        return _block_train(layer, args[0], context)
    if operation == XCNN_OPN_BLOCK_BACKWARD:
        return _block_backward(layer, args[0], context)
    if operation == XCNN_OPN_BLOCK_PARAMETER_DESCRIPTORS:
        return _block_parameters(layer, context)
    if operation == XCNN_OPN_BLOCK_FIT:
        _ = _block_fields(layer, context)
        return layer
    if operation == XCNN_OPN_CONV_INIT or operation == XCNN_OPN_CONV_INIT1D:
        return _conv_init(layer, args, operation == XCNN_OPN_CONV_INIT1D, context)
    # p3-cnn-sequence-tsa: the BasicBlock operations come before the Conv2d
    # field admission (it admitted 15 conv fields of the block object, which
    # `_block_fields` then admitted again as a block)
    if operation == XCNN_OPN_BLOCK_FORWARD:
        return xcnn_block_forward(layer, args[0], context)
    if operation == XCNN_OPN_BLOCK_TRANSFORM:
        return _flat_rows(xcnn_block_forward(layer, _rows(_fields(layer), args[0], False, context), context), context)
    # One admission per call: every conv handler below takes these fields
    # (they re-admitted the same layer 2-4 times per call before). This line
    # stays first, so the first error a bad layer raises is unchanged.
    var fields = _conv_admit(layer, context)
    if operation == XCNN_OPN_CONV_BACKWARD:
        return _conv_backward_fields(layer, fields, args, context)
    if operation == XCNN_OPN_CONV_SET_WEIGHTS or operation == XCNN_OPN_CONV_SET_WEIGHTS1D:
        return _conv_set_weights(layer, fields, args, operation == XCNN_OPN_CONV_SET_WEIGHTS1D, context)
    if operation == XCNN_OPN_CONV_PIN:
        _pin_weights(layer, fields, xcnn_entries(layer, fields, context), context)
        return layer
    var nk = xcnn_keys()
    if operation == XCNN_OPN_CONV_UNPIN:
        var res = xcnn_res_peek(fields)
        if xcnn_res_bit(res, XR_PIN_SET):   # was `_pins is not None` (lane XCS)
            # p3-cnn-sequence-tsa: no resident copy any more, so the host
            # weights are handed back writeable (fresh copies of the words).
            var values = _weight_pair(fields, context)
            _set(fields, "weight_", xcnn_writable_copy(values[0], context))
            _set(fields, "bias_", xcnn_writable_copy(values[1], context))
        xcnn_res_mark(res, XR_PIN_LIVE | XR_PIN_SET, False)   # was `_pins = None`
        _set(fields, "_pin_src", PythonObject(None))
        return layer
    if operation == XCNN_OPN_CONV_GRAD_WEIGHT or operation == XCNN_OPN_CONV_GRAD_BIAS:
        return _conv_gradient(fields, operation == XCNN_OPN_CONV_GRAD_WEIGHT, context)
    if operation == XCNN_OPN_CONV_GRAD_WEIGHT_SET or operation == XCNN_OPN_CONV_GRAD_BIAS_SET:
        var weight = operation == XCNN_OPN_CONV_GRAD_WEIGHT_SET
        _set(fields, "grad_weight_" if weight else "grad_bias_", args[0])
        # was `_gw_dev` / `_gb_dev` = None (lane XCS)
        xcnn_res_mark(xcnn_res_peek(fields), XR_GW_PENDING if weight else XR_GB_PENDING, False)
        if weight:
            _set(fields, "_gw_1d", PythonObject(False))
        return PythonObject(None)
    if operation == XCNN_OPN_CONV_WEIGHT1D:
        var w = xcnn_f32(py_item(fields, nk[].k_weight_), "weight_", context)
        var s = xcnn_shape(w)
        return xcnn_reshape(w, [s[0], s[1], s[3]], context)
    if operation == XCNN_OPN_CONV_FIT:
        var a = _rows(fields, args[0], True, context)
        _set(fields, "n_features_in_", PythonObject(conv_run_tail_size(xcnn_shape(a))))
        return layer
    if operation == XCNN_OPN_CONV_FORWARD:
        return xcnn_conv_forward(layer, fields, args[0], context)
    if operation == XCNN_OPN_CONV_TRANSFORM:
        return _flat_rows(xcnn_conv_forward(layer, fields, _rows(fields, args[0], True, context), context), context)
    raise Error("RuntimeError: unknown CNN layer operation " + String(py=name))


# ---------------------------------------------------------------- state_dict (lane api-torch round 2)
# Conv2d / Conv1d / BatchNorm / BasicBlock `state_dict()` and
# `load_state_dict(sd)` with torch's names and layouts (Conv1d's weight is
# torch's (out, in // groups, k); the layer keeps it as (out, in, 1, k)).
# state_dict returns copies; load_state_dict goes through the layer's own
# set_weights admission. Cold API calls: no loop or repeated call reaches them.

def xcnn_conv_state(layer: PythonObject, load: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if load:
        _xcnn_conv_load_commit(_xcnn_conv_load_prepare(layer, args[0], context), context)
        return layer
    var nk = xcnn_keys()
    var b = xcnn_builtins()
    var one = Bool(py=py_call(b.issubclass, py_type(layer), py_item(context, nk[].k_xcnn_conv1d_class)))
    var fields = _conv_admit(layer, context)
    var has_bias = _truth(py_item(fields, nk[].k_bias))
    var result = b.dict()
    var w = xcnn_f32(py_item(fields, nk[].k_weight_), "weight_", context)
    var shape = xcnn_shape(w)
    if one:
        shape = [shape[0], shape[1], shape[3]]
    py_setitem(result, "weight", xcnn_reshape(xcnn_slice_f32(w, 0, xcnn_size(shape), context), shape, context))
    if has_bias:
        var bias = xcnn_f32(py_item(fields, nk[].k_bias_), "bias_", context)
        py_setitem(result, "bias", xcnn_slice_f32(bias, 0, xcnn_size(xcnn_shape(bias)), context))
    return result


def _xcnn_conv_load_prepare(layer: PythonObject, state: PythonObject, context: PythonObject) raises -> PythonObject:
    # The admission half of Conv `load_state_dict`: names, shapes and the new
    # arrays, nothing written (`_conv_set_weights` with `prepare_only`).
    var nk = xcnn_keys()
    var b = xcnn_builtins()
    var one = Bool(py=py_call(b.issubclass, py_type(layer), py_item(context, nk[].k_xcnn_conv1d_class)))
    var fields = _conv_admit(layer, context)
    var has_bias = _truth(py_item(fields, nk[].k_bias))
    var names: List[String] = ["weight"]
    if has_bias:
        names.append("bias")
    var sd = xcnn_state_mapping(state, names, "Conv")
    var bias_value = sd["bias"] if has_bias else PythonObject(None)
    return _conv_set_weights(layer, fields, Python.tuple(sd["weight"], bias_value), one, context, True)


def _xcnn_conv_load_commit(prepared: PythonObject, context: PythonObject) raises:
    _conv_weights_commit(prepared[0], prepared[1], prepared[2], prepared[3], context)


def xcnn_block_state(block: PythonObject, load: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    # torchvision's BasicBlock names: conv1, bn1, conv2, bn2, downsample.0, downsample.1.
    var nk = xcnn_keys()
    var b = xcnn_builtins()
    var fields = _block_fields(block, context)
    var prefixes: List[String] = ["conv1.", "bn1.", "conv2.", "bn2."]
    var layers = Python.list(py_item(fields, nk[].k_conv1), py_item(fields, nk[].k_bn1), py_item(fields, nk[].k_conv2), py_item(fields, nk[].k_bn2))
    var ds = py_item(fields, nk[].k_downsample)
    if ds is not None:
        prefixes.append("downsample.0.")
        prefixes.append("downsample.1.")
        _ = py_call(layers.append, ds[0])
        _ = py_call(layers.append, ds[1])
    if not load:
        var result = b.dict()
        for i in range(len(prefixes)):  # driver-loop: over the block's sublayers
            var part = xcnn_bn_state(layers[i], False, args, context) if i % 2 == 1 else xcnn_conv_state(layers[i], False, args, context)
            var keys = py_call(b.list, part.keys())
            for k in range(len(keys)):  # driver-loop: over one sublayer's names
                py_setitem(result, PythonObject(prefixes[i] + String(keys[k])), part[keys[k]])
        return result
    var sd = args[0]
    if py_type(sd) is not b.dict:
        raise Error("TypeError: BasicBlock.load_state_dict requires a dict of name to array")
    var keys = py_call(b.list, sd.keys())
    var parts = List[PythonObject]()
    for i in range(len(prefixes)):  # driver-loop: over the block's sublayers
        parts.append(b.dict())
    for k in range(len(keys)):  # driver-loop: over the given names, each matched to one sublayer
        if py_type(keys[k]) is not b.str:
            raise Error("TypeError: BasicBlock.load_state_dict: names must be strings")
        var name = String(keys[k])
        var matched = False
        for i in range(len(prefixes)):  # small-loop(at most 6 sublayers): name routing, no data
            if name.startswith(prefixes[i]):
                py_setitem(parts[i], PythonObject(String(name.removeprefix(prefixes[i]))), sd[keys[k]])
                matched = True
                break
        if not matched:
            raise Error("ValueError: BasicBlock.load_state_dict: unexpected key '" + name + "'")
    # All or nothing (lane api-torch round 3): every sublayer's names and
    # shapes are admitted and its new arrays built first; only then is any
    # sublayer written (before, a wrong shape in a later sublayer left the
    # earlier ones loaded).
    var prepared = List[PythonObject]()
    for i in range(len(prefixes)):  # driver-loop: over the block's sublayers (admission, no write)
        prepared.append(xcnn_bn_load_prepare(layers[i], parts[i], context) if i % 2 == 1 else _xcnn_conv_load_prepare(layers[i], parts[i], context))
    for i in range(len(prefixes)):  # driver-loop: over the block's sublayers (writes)
        if i % 2 == 1:
            xcnn_bn_load_commit(prepared[i])
        else:
            _xcnn_conv_load_commit(prepared[i], context)
    return block


def xcnn_layer_parameters(layer: PythonObject, form: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """torch's `parameters()` (form 1) / `named_parameters()` (form 2) of a
    Conv, BatchNorm or BasicBlock layer (lane api-torch round 3): the
    trainable entries of its `state_dict()` (names ending in `weight` or
    `bias`; the running statistics and `num_batches_tracked` are buffers in
    torch, not parameters), in `state_dict` order, which is torch's order.
    Copies, as `state_dict()`'s are. Cold API call."""
    var state = xcnn_layer_state(layer, False, args, context)
    var b = xcnn_builtins()
    var named = b.dict()
    var keys = py_call(b.list, state.keys())
    for k in range(len(keys)):  # driver-loop: over the layer's state names
        var name = String(keys[k])
        if name == "weight" or name == "bias" or name.endswith(".weight") or name.endswith(".bias"):
            py_setitem(named, keys[k], state[keys[k]])
    return torch_parameter_form(named, form)


def xcnn_layer_state(layer: PythonObject, load: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    var b = xcnn_builtins()
    var cls = py_type(layer)
    if Bool(py=py_call(b.issubclass, cls, py_item(context, nk[].k_xcnn_bn_class))):
        return xcnn_bn_state(layer, load, args, context)
    if Bool(py=py_call(b.issubclass, cls, py_item(context, nk[].k_xcnn_conv2d_class))):
        return xcnn_conv_state(layer, load, args, context)
    # BasicBlock (its admission refuses any other class)
    return xcnn_block_state(layer, load, args, context)
