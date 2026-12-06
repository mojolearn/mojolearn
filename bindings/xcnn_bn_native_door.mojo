# SPDX-License-Identifier: Apache-2.0
"""Native `forward`, `transform` and `fit` of BatchNorm2d / BatchNorm1d
(python/mojolearn/_expansion_cnn.py).

The batch-statistics words (`aux`: eps, the momentum factor, gamma and
beta), the running statistics (resident under G3, read back lazily by the
layer's properties), the host or `_m` entry and the fitted fields are made
here, by the Python body's rules and with its entries and residency bits,
so no bit moves. The Python `backward` reads the same fields (`_aux`,
`_mode`, `_x3shape`, `_xdev`, `_xdev_dev`, `_shape`, `_x`). The resident
arrays and the device-state bits that were `_run_dev`, `_aux_dev` and
`_g_dev` are the native owner's in `_dev` (lane XCS, wave 7).
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_fields, py_contains
from bindings.xcnn_common_door import (
    xcnn_device_word,
    XCNN_F_LAYER_IO, xcnn_builtins, xcnn_entries, xcnn_word, xcnn_ptr, xcnn_mixed, xcnn_idn, xcnn_resident, xcnn_shape,
    xcnn_size, xcnn_tuple, xcnn_is_t, xcnn_on_dev, xcnn_new, xcnn_host_f32, xcnn_f32, xcnn_reshape, xcnn_addr,
    xcnn_slice_f32,
    xcnn_put_f32, xcnn_shape_text,
)
from bindings.mode_metadata_native_door import _fields
from bindings.neural_block_admission_door import neural_plain_value
from bindings.native_loaded_module_door import NativeModules
from bindings.sequential_admission_door import sequential_admit_value
from bindings.xcnn_common_door import xcnn_out_new, xcnn_ref, xcnn_device_init
from bindings.xcnn_common_door import xcnn_state_mapping
from bindings.xcnn_common_door import xcnn_plain_scalar, xcnn_exact, XT_BOOL
# lane XCS (wave 7): the layer's resident table and its device-state bits (the running block uploaded, the aux slot
# of the last resident forward, the pending dgamma / dbeta) are the native owner's (x_cnn/resident_table.mojo)
from bindings.xcnn_common_door import (
    xcnn_res, xcnn_res_peek, xcnn_res_on, xcnn_res_bit, xcnn_res_mark, xcnn_res_get, xcnn_res_upload,
    xcnn_res_handle, xcnn_res_download, xcnn_owner_admit, xcnn_owner_on,
)
from x_cnn.resident_table import XR_RUNNING_LIVE, XR_AUX_LIVE, XR_GRAD_AUX0, XR_GRAD_AUX1
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from x_cnn.door_run import xcnn_run_fill_f32
from x_cnn.bn_run import (
    BnSettings, bn_run_prep, bn_run_aux_head, bn_run_aux_count, bn_run_untracked_running, bn_run_check_channels,
    bn_run_host_dims, bn_run_check_saved, bn_run_check_nonneg, bn_run_forward, bn_run_forward_m,
    bn_run_backward_routed, bn_run_dx_shape_check,
)
from bindings.xcnn_keys_unpack import (
    xcnn_keys, XCNN_OPN_BN_BACKWARD, XCNN_OPN_BN_FIT, XCNN_OPN_BN_FORWARD, XCNN_OPN_BN_GRAD_GET,
    XCNN_OPN_BN_GRAD_SET, XCNN_OPN_BN_INIT, XCNN_OPN_BN_RUNNING_GET, XCNN_OPN_BN_RUNNING_SET, XCNN_OPN_BN_TRAIN,
    XCNN_OPN_BN_TRANSFORM,
)
from bindings.py_balanced import py_item


def _set(fields: PythonObject, name: String, value: PythonObject) raises:
    py_setitem(fields, PythonObject(name), value)


def _truth(value: PythonObject) raises -> Bool:
    # fx-cnn-layers (2026-11-18): `bool(v)` of an exact bool is `v` (the
    # flags are stored as exact bools by `_bn_init` and the forward); the
    # `bool(...)` call stays for anything else. A forward asked five to six
    # times, each a builtins read by name and a Python call.
    if xcnn_exact(value, XT_BOOL):
        return Bool(py=value)
    return Bool(py=py_call(xcnn_builtins().bool, value))


def _bn_admit(layer: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(layer)
    var mods = NativeModules()   # one module view for the fifteen fields
    for name in ["num_features", "eps", "affine", "momentum", "track_running_stats", "num_batches_tracked_",  # driver-loop: over consumed passive settings
                 "input_shape", "numeric_mode", "training", "_run_stale", "_aux_k", "_mode", "_x3shape", "_shape", "_xdev"]:  # driver-loop: admit consumed passive settings before coercion
        var value = py_get(fields, PythonObject(name))
        # fx-cnn-layers (2026-11-18): None and exact int / float / bool / str
        # are what the scan admits at its first test; it runs for the rest
        if not xcnn_plain_scalar(value):
            neural_plain_value(mods, value, 0, context)
    # lane XCS (wave 7): `_run_dev`, `_g_dev` and `_aux_dev` are bits of the layer's native owner now
    # (x_cnn/resident_table.mojo), so there is no Python metadata of theirs to admit; the owner a forward retained for
    # its input (`_xdev_dev`: this layer's, or a BasicBlock's) is admitted as before (either owner form)
    var nk = xcnn_keys()
    var owner = py_get(fields, nk[].k__xdev_dev)
    if owner is not None:
        xcnn_owner_admit(owner, context)
    return fields


def _ones(count: Int, context: PythonObject) raises -> PythonObject:
    var result = xcnn_host_f32([count], context)
    xcnn_run_fill_f32(Int(py=xcnn_addr(result)), count, 1.0)
    _ = result
    return result


def _bn_init(layer: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    xcnn_device_word(args, 7)
    neural_plain_value(args, 0, context)
    var fields = _fields(layer)
    xcnn_device_init(layer, fields, args[7], context)
    var count = Int(py=args[0])
    if count < 0:
        raise Error("ValueError: num_features must be nonnegative")
    _set(fields, "num_features", PythonObject(count))
    _set(fields, "eps", PythonObject(Float64(py=args[1])))
    _set(fields, "momentum", PythonObject(None) if args[2] is None else PythonObject(Float64(py=args[2])))
    _set(fields, "affine", PythonObject(Bool(py=args[3])))
    var track = Bool(py=args[4])
    _set(fields, "track_running_stats", PythonObject(track))
    _set(fields, "num_batches_tracked_", PythonObject(0))
    _set(fields, "input_shape", args[5])
    _set(fields, "numeric_mode", args[6])
    _set(fields, "weight_", _ones(count, context))
    _set(fields, "bias_", xcnn_host_f32([count], context))
    _set(fields, "running_mean_", xcnn_host_f32([count], context) if track else PythonObject(None))
    _set(fields, "running_var_", _ones(count, context) if track else PythonObject(None))
    _set(fields, "training", PythonObject(True))
    # lane XCS: no `_run_dev` field (the running block's residency is a bit of the native owner, which a new layer
    # does not have yet)
    _set(fields, "_run_stale", PythonObject(False))
    return PythonObject(None)


# ---------------------------------------------------------------- the running statistics

def _sync_running(fields: PythonObject, context: PythonObject) raises:
    """`_sync_running()`: resident running statistics read back once after a
    G3 training forward left them stale."""
    var nk = xcnn_keys()
    if not _truth(py_get(fields, nk[].k__run_stale, PythonObject(False))):
        return
    _set(fields, "_run_stale", PythonObject(False))
    # lane XCS: the owner the block was uploaded to is the layer's native owner with its running bit set (was
    # `_run_dev`, the `_Dev` it was uploaded to, holding "running"); after a device move the new owner has no bit and
    # nothing is read back, as the emptied old `_Dev` had no "running"
    var dev = xcnn_res_peek(fields)
    var rh = xcnn_res_handle(dev, "running") if xcnn_res_bit(dev, XR_RUNNING_LIVE) else 0
    if rh != 0:
        var c = Int(py=py_item(fields, nk[].k_num_features))
        var r = xcnn_res_download(dev, rh, 2 * c, context)
        _set(fields, "running_mean_", xcnn_slice_f32(r, 0, c, context))
        _set(fields, "running_var_", xcnn_slice_f32(r, c, c, context))


def _running(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    """`np.concatenate([running_mean_, running_var_]).astype(np.float32)`
    through the properties' read-back."""
    _sync_running(fields, context)
    var nk = xcnn_keys()
    var c = Int(py=py_item(fields, nk[].k_num_features))
    var r = xcnn_host_f32([2 * c], context)
    xcnn_put_f32(r, 0, py_item(fields, nk[].k_running_mean_), c, "running_mean_", context)
    xcnn_put_f32(r, c, py_item(fields, nk[].k_running_var_), c, "running_var_", context)
    return r


def _set_running(fields: PythonObject, running: PythonObject, context: PythonObject) raises:
    """`_finish`: the running-statistics setters (each reads back first and
    drops the resident copy)."""
    var nk = xcnn_keys()
    var c = Int(py=py_item(fields, nk[].k_num_features))
    _sync_running(fields, context)
    _set(fields, "running_mean_", xcnn_slice_f32(running, 0, c, context))
    xcnn_res_mark(xcnn_res_peek(fields), XR_RUNNING_LIVE, False)   # was `_run_dev = None` (lane XCS)
    _sync_running(fields, context)
    _set(fields, "running_var_", xcnn_slice_f32(running, c, c, context))
    xcnn_res_mark(xcnn_res_peek(fields), XR_RUNNING_LIVE, False)   # was `_run_dev = None`


def _grads_host(fields: PythonObject, context: PythonObject) raises:
    """`_grads_host()`: the pending resident dgamma / dbeta read back."""
    var nk = xcnn_keys()
    # lane XCS: pending in slot "aux0" / "aux1" of the layer's native owner by its bit (was `_g_dev`, (dev, handle))
    var dev = xcnn_res_peek(fields)
    var slot = 0 if xcnn_res_bit(dev, XR_GRAD_AUX0) else (1 if xcnn_res_bit(dev, XR_GRAD_AUX1) else -1)
    if slot < 0:
        return
    xcnn_res_mark(dev, XR_GRAD_AUX0 | XR_GRAD_AUX1, False)   # was `_g_dev = None`, before the read-back
    var c = Int(py=py_item(fields, nk[].k_num_features))
    var aux = xcnn_res_download(dev, xcnn_res_handle(dev, "aux" + String(slot)), 2 + 7 * c, context)
    var gb = xcnn_slice_f32(aux, 2 + 3 * c, c, context)
    var gw = xcnn_slice_f32(aux, 2 + 4 * c, c, context)
    if not _truth(py_item(fields, nk[].k_affine)):
        gw = xcnn_host_f32([c], context)
        gb = xcnn_host_f32([c], context)
    _set(fields, "grad_weight_", gw)
    _set(fields, "grad_bias_", gb)


# ---------------------------------------------------------------- one forward

@fieldwise_init
struct _BnPrepared(Movable):
    """`_prep`'s answer (UNPACK): the filled aux block, the running block
    (or None) and the batch-statistics word (a typed struct, not a Python
    tuple per forward)."""
    var aux: PythonObject
    var running: PythonObject
    var batch_stats: Bool


def _prep(fields: PythonObject, need_running: Bool, context: PythonObject) raises -> _BnPrepared:
    """`_prep(n, c, hw, need_running)`: (aux, running or None, batch_stats);
    the batch counter moves here. The aux block is written here with the GIL
    held, as at f2ed0dbf1e: the head, then gamma and beta COPIED from the
    public `weight_` / `bias_` (`xcnn_put_f32`), then an untracked layer's
    unit variances (audit lane ACNN second run: FW-CNN had moved the copies
    into the forward's GIL-released run, where an in-place write to
    `weight_` from another thread could tear them; now a value is old or
    new, never torn)."""
    var nk = xcnn_keys()
    var c = Int(py=py_item(fields, nk[].k_num_features))
    var training = _truth(py_item(fields, nk[].k_training))
    var track = _truth(py_item(fields, nk[].k_track_running_stats))
    # UNPACK: the counter and momentum are read only when they move (as before)
    var tracked = 0
    var momentum = py_item(fields, nk[].k_momentum) if training and track else PythonObject(None)
    if training and track:
        tracked = Int(py=py_item(fields, nk[].k_num_batches_tracked_))
    var settings = BnSettings(c, Float64(py=py_item(fields, nk[].k_eps)), training, track, tracked,
                              momentum is not None, 0.0 if momentum is None else Float64(py=momentum))
    var prep = bn_run_prep(settings)
    if prep.counted:
        _set(fields, "num_batches_tracked_", PythonObject(prep.tracked))
    var batch_stats = prep.batch_stats
    var aux = xcnn_host_f32([bn_run_aux_count(c)], context)
    bn_run_aux_head(Int(py=xcnn_addr(aux)), settings.eps, prep.factor)
    _ = aux  # keep the Python object alive through the native writes above
    xcnn_put_f32(aux, 2 + 5 * c, py_item(fields, nk[].k_weight_), c, "weight_", context)
    xcnn_put_f32(aux, 2 + 6 * c, py_item(fields, nk[].k_bias_), c, "bias_", context)
    var running = PythonObject(None)
    if need_running:
        if track:
            running = _running(fields, context)
        else:
            running = xcnn_host_f32([2 * c], context)
            bn_run_untracked_running(Int(py=xcnn_addr(running)), c)
            _ = running  # keep the Python object alive through the native writes above
    return _BnPrepared(aux, running, batch_stats)


def _finish(fields: PythonObject, running: PythonObject, context: PythonObject) raises:
    var nk = xcnn_keys()
    if _truth(py_item(fields, nk[].k_training)) and _truth(py_item(fields, nk[].k_track_running_stats)):
        _set_running(fields, running, context)


def _forward_res(layer: PythonObject, fields: PythonObject, entries: PythonObject, xh: PythonObject, yh: PythonObject,
                 n: Int, c: Int, hw: Int, dev_y: Bool, context: PythonObject) raises -> PythonObject:
    """`_forward_res`: G3, the running statistics and aux resident."""
    # lane XCS (wave 7): the layer's native owner (was the Python `_Dev`); `_run_dev`, `_g_dev`, `_aux_dev` are its
    # bits, written where the fields were written (after the upload / the run)
    var dev = xcnn_res(fields, entries, context)
    var prepared = _prep(fields, False, context)
    var aux = prepared.aux
    var batch_stats = prepared.batch_stats
    var nk = xcnn_keys()
    var k = 1 - Int(py=py_get(fields, nk[].k__aux_k, PythonObject(1)))
    var name = "aux" + String(k)
    # `_g_dev[1] == h[name][0]`: the pending gradients sit in the aux slot this forward reuses
    var pending_here = xcnn_res_bit(dev, XR_GRAD_AUX0 if k == 0 else XR_GRAD_AUX1) and xcnn_res_handle(dev, name) != 0
    if pending_here:
        _grads_host(fields, context)   # unread gradients in the array this forward reuses
    # lane fb15-sync-counts: the resident aux array only; the forward entry
    # copies the host block into it on its own stream (was RES_UPLOAD: one
    # more entry crossing and one more wait per forward)
    var ah = xcnn_res_get(fields, entries, name, bn_run_aux_count(c), context)   # `fields` is this layer's
    # The running block's upload is its own crossing once per device, then
    # the running bit (was `_run_dev`), then the entry, as at f2ed0dbf1e (audit
    # lane ACNN second run: a failed upload or entry leaves the bit as the old
    # door left `_run_dev`; the steady state uploads nothing, one GIL window
    # per forward).
    if not xcnn_res_bit(dev, XR_RUNNING_LIVE) or xcnn_res_handle(dev, "running") == 0:
        var r = _running(fields, context)
        _ = xcnn_res_upload(fields, entries, "running", r, context)
        xcnn_res_mark(dev, XR_RUNNING_LIVE, True)   # was `_run_dev = dev`
    var rh = PythonObject(xcnn_res_handle(dev, "running"))
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_word(xh), xcnn_word(yh), xcnn_word(rh), xcnn_word(ah), xcnn_ptr(aux)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            bn_run_forward_m(key, addrs[0], addrs[1], addrs[2], addrs[3], 15 if dev_y else 13, n, c, hw, batch_stats,
                             addrs[4])
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = dev
        raise released_error^
    _ = aux  # keep the host block alive through the native call above (its copy is enqueued there)
    if _truth(py_item(fields, nk[].k_training)):
        _set(fields, "_run_stale", PythonObject(True))
    _set(fields, "_aux_k", PythonObject(k))
    _set(fields, "_aux", aux)
    xcnn_res_mark(dev, XR_AUX_LIVE, True)   # was `_aux_dev = (dev, ah)`: slot "aux<_aux_k>" of this owner
    _set(fields, "_mode", PythonObject(batch_stats))
    _set(fields, "_x3shape", Python.tuple(n, c, hw))
    return aux


def xcnn_bn_forward_dev(layer: PythonObject, fields: PythonObject, entries: PythonObject, xh: PythonObject, yh: PythonObject,
                 n: Int, c: Int, hw: Int, dev_y: Bool, context: PythonObject) raises -> PythonObject:
    """`_forward_dev`: resident x into resident y (or a host y)."""
    var nk = xcnn_keys()
    if _truth(py_item(fields, nk[].k_track_running_stats)) and xcnn_resident(entries, context):
        return _forward_res(layer, fields, entries, xh, yh, n, c, hw, dev_y, context)
    xcnn_res_mark(xcnn_res_peek(fields), XR_AUX_LIVE, False)   # was `_aux_dev = None` (lane XCS)
    var prepared = _prep(fields, True, context)
    var aux = prepared.aux
    var running = prepared.running
    var batch_stats = prepared.batch_stats
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_word(xh), xcnn_word(yh), xcnn_ptr(running), xcnn_ptr(aux)]
    var py = Python()
    with DeviceWorkReleased():
        bn_run_forward_m(key, addrs[0], addrs[1], addrs[2], addrs[3], 3 if dev_y else 1, n, c, hw, batch_stats, 0)
    _ = running  # keep the Python object alive through the native call above
    _ = aux  # keep the Python object alive through the native call above
    _finish(fields, running, context)
    _set(fields, "_aux", aux)
    _set(fields, "_mode", PythonObject(batch_stats))
    _set(fields, "_x3shape", Python.tuple(n, c, hw))
    return aux


def _host_result(y: PythonObject, shape: List[Int]) raises -> PythonObject:
    """`y.reshape(shape) if len(shape) != 2 else y[:, :, 0]`."""
    if len(shape) != 2:
        return xcnn_reshape(y, shape)
    return xcnn_reshape(y, [shape[0], shape[1]])


def xcnn_bn_forward(layer: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`BatchNorm2d.forward(x)`."""
    return _bn_forward_admitted(layer, _bn_admit(layer, context), x, context)


def _bn_forward_admitted(layer: PythonObject, fields: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`xcnn_bn_forward` on the fields this operation's `_bn_admit` returned
    (the public dispatcher admits once, not once per helper)."""
    var nk = xcnn_keys()
    var features = Int(py=py_item(fields, nk[].k_num_features))
    if xcnn_is_t(x, context):
        var b = xcnn_entries(layer, fields, context)
        var shape = xcnn_shape(x)
        if xcnn_on_dev(b, x, context) and xcnn_idn(b, XCNN_F_LAYER_IO) and len(shape) >= 2 and xcnn_size(shape) > 0:
            var n = shape[0]
            var c = shape[1]
            bn_run_check_channels(c, features)
            var hw = xcnn_size(shape) // (n * c)
            var y = xcnn_new(b, shape, True, context)   # bn_apply stores every word
            _ = xcnn_bn_forward_dev(layer, fields, b, x.h, y.h, n, c, hw, True, context)
            _set(fields, "_xdev", x.h)
            _set(fields, "_x", PythonObject(None))
            _set(fields, "_shape", xcnn_tuple(shape))
            _set(fields, "_xdev_dev", xcnn_res(fields, b, context))   # the layer's native owner (lane XCS)
            _set(fields, "_xt", x)  # keeps the resident words alive for the backward
            return y
    _set(fields, "_xt", PythonObject(None))
    # `_nchw(x)`: (N, C, -1) C-ordered, the caller's shape kept
    var a = xcnn_f32(x, "x", context)
    var shape = xcnn_shape(a)
    var dims = bn_run_host_dims(shape, features)
    var n = dims[0]
    var c = dims[1]
    var hw = dims[2]
    var x3 = xcnn_reshape(a, [n, c, hw], context)
    var b = xcnn_entries(layer, fields, context)
    var y = xcnn_host_f32([n, c, hw], context)
    if xcnn_mixed(b):
        # x uploaded first, its own crossing, BEFORE `_prep` moves the batch
        # counter (audit lane ACNN second run: FW-CNN made it the first step
        # of the forward's one run, after the counter, so a device error in
        # the upload left num_batches_tracked_ moved; at f2ed0dbf1e it did not)
        var xh = xcnn_res_upload(fields, b, "x", x3, context)   # lane XCS: the layer's native owner
        _ = xcnn_bn_forward_dev(layer, fields, b, xh, xcnn_addr(y), n, c, hw, False, context)
        _ = y  # keep the Python object alive through the native call above
        _set(fields, "_xdev", xh)
        _set(fields, "_x", PythonObject(None))
        _set(fields, "_shape", xcnn_tuple(shape))
        _set(fields, "_xdev_dev", xcnn_res(fields, b, context))
        return _host_result(y, shape)
    var prepared = _prep(fields, True, context)
    var aux = prepared.aux
    var running = prepared.running
    var batch_stats = prepared.batch_stats
    var key = xcnn_ref(b)
    var addrs: List[Int] = [xcnn_ptr(x3), xcnn_ptr(y), xcnn_ptr(running), xcnn_ptr(aux)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            bn_run_forward(key, addrs[0], addrs[1], addrs[2], addrs[3], n, c, hw, batch_stats)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = y
        _ = x3
        _ = aux
        raise released_error^
    _ = running  # keep the Python object alive through the native call above
    _ = aux  # keep the Python object alive through the native call above
    _ = y  # keep the Python object alive through the native call above
    _ = x3  # keep the Python object alive through the native call above
    _finish(fields, running, context)
    xcnn_res_mark(xcnn_res_peek(fields), XR_AUX_LIVE, False)   # was `_aux_dev = None` (lane XCS)
    _set(fields, "_x", x3)
    _set(fields, "_aux", aux)
    _set(fields, "_shape", xcnn_tuple(shape))
    _set(fields, "_mode", PythonObject(batch_stats))
    _set(fields, "_x3shape", Python.tuple(n, c, hw))
    _set(fields, "_xdev", PythonObject(None))
    return _host_result(y, shape)


def _bn_rows(fields: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`BatchNorm2d._rows(X)` on the admitted fields."""
    var a = xcnn_f32(source, "X", context)
    var s = xcnn_shape(a)
    var nk = xcnn_keys()
    var declared = py_get(fields, nk[].k_input_shape)
    if len(s) == 2 and declared is not None:
        var dims = List[Int]()
        dims.append(s[0])
        var given = py_call(xcnn_builtins().tuple, declared)
        for i in range(len(given)):  # driver-loop: over the declared sample shape words
            dims.append(Int(py=given[i]))
        return xcnn_reshape(a, dims, context)
    return a


def _shape_words(value: PythonObject, context: PythonObject) raises -> List[Int]:
    neural_plain_value(value, 0, context)
    var out = List[Int]()
    for i in range(len(value)):  # driver-loop: saved forward shape metadata
        var dim = Int(py=value[i])
        bn_run_check_nonneg(dim)
        out.append(dim)
    return out^


def _backward_grads(fields: PythonObject, aux: PythonObject, c: Int, context: PythonObject) raises:
    xcnn_res_mark(xcnn_res_peek(fields), XR_GRAD_AUX0 | XR_GRAD_AUX1, False)   # was `_g_dev = None` (lane XCS)
    var nk = xcnn_keys()
    var affine = _truth(py_item(fields, nk[].k_affine))
    _set(fields, "grad_bias_", xcnn_slice_f32(aux, 2 + 3 * c, c, context) if affine else xcnn_host_f32([c], context))
    _set(fields, "grad_weight_", xcnn_slice_f32(aux, 2 + 4 * c, c, context) if affine else xcnn_host_f32([c], context))


def _backward_execute(layer: PythonObject, fields: PythonObject, entries: PythonObject,
                      xh: PythonObject, gh: PythonObject, dxh: PythonObject,
                      dev_x: Bool, dev_g: Bool, dev_dx: Bool, context: PythonObject) raises:
    var nk = xcnn_keys()
    var shape = _shape_words(py_item(fields, nk[].k__x3shape), context)
    var c = Int(py=py_item(fields, nk[].k_num_features))
    bn_run_check_saved(shape, c)
    var stats = 1 if _truth(py_item(fields, nk[].k__mode)) else 0
    # lane XCS: the forward's resident aux is slot "aux<_aux_k>" of the layer's native owner, named by its bit (was
    # `_aux_dev`, (dev, handle)); the pending gradients are that slot's bit (was `_g_dev = _aux_dev`)
    var dev = xcnn_res_peek(fields)
    var aux_live = xcnn_res_bit(dev, XR_AUX_LIVE)
    if (dev_x and aux_live and xcnn_res_on(dev, entries)
            and _truth(py_item(fields, nk[].k_track_running_stats)) and xcnn_resident(entries, context)):
        var k = Int(py=py_get(fields, nk[].k__aux_k, PythonObject(1)))
        var slot_bit = XR_GRAD_AUX0 if k == 0 else XR_GRAD_AUX1
        xcnn_res_mark(dev, XR_GRAD_AUX0 | XR_GRAD_AUX1, False)   # was `_g_dev = None`
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_word(xh), xcnn_word(gh), xcnn_word(dxh), xcnn_res_handle(dev, "aux" + String(k))]
        var py = Python()
        try:
            with DeviceWorkReleased():
                bn_run_backward_routed(key, addrs[0], addrs[1], addrs[2], addrs[3], True, True, dev_g, dev_dx, shape, c,
                                       stats)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = dev
            raise released_error^
        xcnn_res_mark(dev, slot_bit, True)   # was `_g_dev = _aux_dev`
        return
    var original = xcnn_f32(py_item(fields, nk[].k__aux), "saved batch normalization aux", context)
    if Int(py=original.size) != bn_run_aux_count(c):
        raise Error("ValueError: batch normalization saved aux has the wrong size")
    var aux = xcnn_slice_f32(original, 0, bn_run_aux_count(c), context)
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_word(xh), xcnn_word(gh), xcnn_word(dxh), xcnn_ptr(aux)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            bn_run_backward_routed(key, addrs[0], addrs[1], addrs[2], addrs[3], False, dev_x, dev_g, dev_dx, shape, c,
                                   stats)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = aux
        raise released_error^
    _ = aux  # keep the Python object alive through the native call above
    _backward_grads(fields, aux, c, context)


def xcnn_bn_backward_dev(layer: PythonObject, entries: PythonObject, xh: PythonObject,
                          gh: PythonObject, dxh: PythonObject, dev_dx: Bool,
                          context: PythonObject) raises:
    var fields = _bn_admit(layer, context)
    var nk = xcnn_keys()
    if py_get(fields, nk[].k__x3shape) is None:
        raise Error("RuntimeError: call forward before batch normalization backward")
    _backward_execute(layer, fields, entries, xh, gh, dxh, True, True, dev_dx, context)


def xcnn_bn_backward(layer: PythonObject, gradient: PythonObject, context: PythonObject) raises -> PythonObject:
    return _bn_backward_admitted(layer, _bn_admit(layer, context), gradient, context)


def _bn_backward_admitted(layer: PythonObject, fields: PythonObject, gradient: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    var nk = xcnn_keys()
    if py_get(fields, nk[].k__x3shape) is None or py_get(fields, nk[].k__shape) is None:
        raise Error("RuntimeError: call forward before backward")
    var shape = _shape_words(py_item(fields, nk[].k__shape), context)
    var saved = _shape_words(py_item(fields, nk[].k__x3shape), context)
    var entries = xcnn_entries(layer, fields, context)
    var owner = py_get(fields, nk[].k__xdev_dev)
    var xh = py_get(fields, nk[].k__xdev)
    # lane XCS: `owner` is this layer's native owner or, under a BasicBlock chain, the block's (either form until the
    # block's door moves): `xcnn_owner_on` is the old `owner.b is module`
    var resident_x = xh is not None and owner is not None and xcnn_owner_on(owner, entries) and xcnn_mixed(entries)
    if (xcnn_on_dev(entries, gradient, context) and xcnn_idn(entries, XCNN_F_LAYER_IO)
            and resident_x and xcnn_size(xcnn_shape(gradient)) == xcnn_size(saved)):
        var result = xcnn_out_new(entries, shape, context)
        _backward_execute(layer, fields, entries, xh, gradient.h, result.h, True, True, True, context)
        return result
    var g = xcnn_f32(gradient, "grad_out", context)
    bn_run_dx_shape_check(Int(py=g.size), xcnn_size(saved))
    var result = xcnn_host_f32(shape, context)
    var original = PythonObject(None)
    if not resident_x:
        original = xcnn_f32(py_item(fields, nk[].k__x), "saved batch normalization input", context)
        if Int(py=original.size) != xcnn_size(saved):
            raise Error("ValueError: batch normalization saved input has the wrong size")
        xh = xcnn_addr(original)
    _backward_execute(layer, fields, entries, xh, xcnn_addr(g), xcnn_addr(result), resident_x, False, False, context)
    _ = original
    _ = g
    return result


def xcnn_bn_layers(layer: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if operation == XCNN_OPN_BN_INIT:
        return _bn_init(layer, args, context)
    var fields = _bn_admit(layer, context)
    if operation == XCNN_OPN_BN_TRAIN:
        neural_plain_value(args[0], 0, context)
        _set(fields, "training", PythonObject(Bool(py=args[0])))
        return layer
    if operation == XCNN_OPN_BN_RUNNING_GET or operation == XCNN_OPN_BN_RUNNING_SET:
        var name = String(args[0])
        if name != "running_mean_" and name != "running_var_":
            raise Error("ValueError: invalid batch normalization running field")
        _sync_running(fields, context)
        if operation == XCNN_OPN_BN_RUNNING_SET:
            sequential_admit_value(args[1], context)
            _set(fields, name, args[1])
            xcnn_res_mark(xcnn_res_peek(fields), XR_RUNNING_LIVE, False)   # was `_run_dev = None` (lane XCS)
            return PythonObject(None)
        return py_get(fields, PythonObject(name))
    if operation == XCNN_OPN_BN_GRAD_GET or operation == XCNN_OPN_BN_GRAD_SET:
        var name = String(args[0])
        if name != "grad_weight_" and name != "grad_bias_":
            raise Error("ValueError: invalid batch normalization gradient field")
        _grads_host(fields, context)
        if operation == XCNN_OPN_BN_GRAD_SET:
            sequential_admit_value(args[1], context)
            _set(fields, name, args[1])
            return PythonObject(None)
        if not py_contains(fields, PythonObject(name)):
            raise Error("AttributeError: " + name)
        return fields[PythonObject(name)]
    if operation == XCNN_OPN_BN_BACKWARD:
        return _bn_backward_admitted(layer, fields, args[0], context)
    if operation == XCNN_OPN_BN_FORWARD:
        return _bn_forward_admitted(layer, fields, args[0], context)
    if operation == XCNN_OPN_BN_TRANSFORM:
        var out = _bn_forward_admitted(layer, fields, _bn_rows(fields, args[0], context), context)
        var s = xcnn_shape(out)
        var rest = 1
        for i in range(1, len(s)):  # driver-loop: over shape words
            rest *= s[i]
        return xcnn_reshape(out, [s[0], rest], context)
    if operation == XCNN_OPN_BN_FIT:
        var nk = xcnn_keys()
        var was = py_item(fields, nk[].k_training)
        _set(fields, "training", PythonObject(True))
        try:
            _ = _bn_forward_admitted(layer, fields, _bn_rows(fields, args[0], context), context)
        finally:
            _set(fields, "training", was)
        return layer
    raise Error("ValueError: unknown batch normalization operation")


def xcnn_bn_state(layer: PythonObject, load: Bool, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """BatchNorm `state_dict()` / `load_state_dict(sd)` with torch's names
    (lane api-torch round 2): `weight`, `bias` (affine), `running_mean`,
    `running_var`, `num_batches_tracked` (track_running_stats). state_dict
    returns copies; load_state_dict checks every name and size before any
    field changes. Cold API call."""
    if load:
        # The load replaces the running statistics (and drops the device
        # copy), so nothing is synchronised from the device first.
        xcnn_bn_load_commit(xcnn_bn_load_prepare(layer, args[0], context))
        return layer
    var nk = xcnn_keys()
    var fields = _bn_admit(layer, context)
    _sync_running(fields, context)
    var count = Int(py=py_item(fields, nk[].k_num_features))
    var arrays = List[String]()
    if _truth(py_item(fields, nk[].k_affine)):
        arrays.append("weight")
        arrays.append("bias")
    var track = _truth(py_item(fields, nk[].k_track_running_stats))
    if track:
        arrays.append("running_mean")
        arrays.append("running_var")
    var b = xcnn_builtins()
    var result = b.dict()
    for k in range(len(arrays)):  # driver-loop: over the layer's named state arrays
        var held = xcnn_f32(py_get(fields, PythonObject(arrays[k] + "_")), arrays[k] + "_", context)
        py_setitem(result, PythonObject(arrays[k]), xcnn_slice_f32(held, 0, count, context))
    if track:
        py_setitem(result, "num_batches_tracked", PythonObject(Int(py=py_item(fields, nk[].k_num_batches_tracked_))))
    return result


def xcnn_bn_load_prepare(layer: PythonObject, state: PythonObject, context: PythonObject) raises -> PythonObject:
    """The admission half of BatchNorm `load_state_dict` (lane api-torch
    round 3): every name, size and count checked and the new arrays made,
    nothing written. Returns `(fields, {field: value})` for
    `xcnn_bn_load_commit`; BasicBlock prepares every sublayer before it
    commits any. Cold API call."""
    var nk = xcnn_keys()
    var fields = _bn_admit(layer, context)
    var count = Int(py=py_item(fields, nk[].k_num_features))
    var arrays = List[String]()
    if _truth(py_item(fields, nk[].k_affine)):
        arrays.append("weight")
        arrays.append("bias")
    var track = _truth(py_item(fields, nk[].k_track_running_stats))
    if track:
        arrays.append("running_mean")
        arrays.append("running_var")
    var names = arrays.copy()
    if track:
        names.append("num_batches_tracked")
    var sd = xcnn_state_mapping(state, names, "BatchNorm")
    var b = xcnn_builtins()
    var values = b.dict()
    for k in range(len(arrays)):  # driver-loop: over the layer's named state arrays (checked before any write)
        var given = xcnn_f32(sd[PythonObject(arrays[k])], arrays[k], context)
        if xcnn_size(xcnn_shape(given)) != count:
            raise Error("ValueError: BatchNorm.load_state_dict: '" + arrays[k] + "' must hold num_features ("
                        + String(count) + ") values")
        py_setitem(values, PythonObject(arrays[k] + "_"), xcnn_slice_f32(given, 0, count, context))
    if track:
        py_setitem(values, "num_batches_tracked_", PythonObject(Int(py=sd["num_batches_tracked"])))
        # The device copy is dropped (lane XCS: the owner's running bit, cleared by the commit when it writes
        # `_run_stale`; was the `_run_dev = None` entry here), so nothing is left to read back.
        py_setitem(values, "_run_stale", PythonObject(False))
    return Python.tuple(fields, values)


def xcnn_bn_load_commit(prepared: PythonObject) raises:
    """The write half: the prepared values into the layer's fields."""
    var fields = prepared[0]
    var values = prepared[1]
    var keys = py_call(xcnn_builtins().list, values.keys())
    for k in range(len(keys)):  # driver-loop: over the checked state fields
        _set(fields, String(keys[k]), values[keys[k]])
    # lane XCS: the running block's device copy dropped with the loaded statistics (was the `_run_dev = None` value,
    # written in this loop just before `_run_stale`)
    if py_contains(values, PythonObject("_run_stale")):
        xcnn_res_mark(xcnn_res_peek(fields), XR_RUNNING_LIVE, False)
