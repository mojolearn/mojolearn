# SPDX-License-Identifier: Apache-2.0
"""Native public operations of the CNN pooling and channel-dropout layers
(python/mojolearn/_expansion_cnn.py): MaxPool2d, AvgPool2d, MaxPool1d,
AvgPool1d constructors, forward, backward, transform and index state;
AdaptiveAvgPool2d, AdaptiveMaxPool2d and Dropout2d forward/transform;
and the convolutions' fit (the row-input shape record).

Every route the Python bodies took is taken here, by the same rule: a host
array runs the host entry (or, on a mixed binding, the `_m` entry with the
winners or mask kept resident), a resident `DeviceTensor` runs the `_m`
entry with its residency bits, and a tensor of another binding is read back
and wrapped. The same entries, argument words and residency bits, so no bit
moves. The layer state the backward reads (`_xshape`, `_idx_shape`,
`_mask_shape`, `_layer`) is written under the same names; the resident
winners and mask are the native owner's in `_dev` (lane XCS, wave 7:
x_cnn/resident_table.mojo, its "idx" / "mask" slots and their bits; they
were a Python `_Dev` and the `_idx_dev` / `_mask_dev` handle fields).
"""
from bindings.native_buffer_owner_pack import native_buffer_view
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from bindings.sequential_admission_door import _one_of, sequential_admit_value
from bindings.mode_metadata_native_door import _fields, _class_fields
from bindings.sequential_inputs_door import sequential_input
from bindings.py_balanced import py_call, py_type, py_get, py_setitem
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import NativeModules
from bindings.native_class_admission_door import class_record, class_admit
from bindings.xcnn_common_door import (
    XCNN_F_ADAPT, XCNN_F_LAYER_IO, xcnn_builtins, xcnn_entries, xcnn_ref, xcnn_word, xcnn_ptr, xcnn_mixed, xcnn_idn,
    xcnn_resident, xcnn_shape, xcnn_size, xcnn_tuple, xcnn_is_t, xcnn_on_dev, xcnn_new,
    xcnn_out_new, xcnn_reshape_t, xcnn_wrap, xcnn_host_of, xcnn_host_f32, xcnn_host_i32, xcnn_f32, xcnn_reshape,
    xcnn_addr,
)
# fx-cnn-layers (2026-11-18): the held names, the exact-type tests and the
# one-window output allocation of the resident pool paths.
from bindings.xcnn_common_door import (
    xcnn_item, xcnn_get, xcnn_put, xcnn_at, xcnn_exact, xcnn_int_pair, xcnn_dev_word,
    xcnn_adopt, XT_TUPLE, XT_INT, XT_BOOL, XK_NUMERIC_MODE,
    XK_XSHAPE, XK_IDX_HOST, XK_IDX_SHAPE, XK_LAYER, XK_POOL_CACHE, XK_OUTPUT_SIZE, XK_KERNEL_SIZE,
    XK_STRIDE, XK_PADDING, XK_DILATION, XK_COUNT_INCLUDE_PAD, XK_CEIL_MODE, XK_DIVISOR,
)
# fx-maxpool (2026-11-19): a resident input's admission hands over its dimensions.
from bindings.xcnn_common_door import xcnn_dev_word_shape, xcnn_device_init, xcnn_device_inherit
# lane XCS (wave 7): the pools' resident table and their two device-state bits (the winners / the mask resident) are
# the native owner's (x_cnn/resident_table.mojo); they were the Python `_Dev` and the `_idx_dev` / `_mask_dev` fields
from bindings.xcnn_common_door import (
    xcnn_res_peek, xcnn_res_on, xcnn_res_bit, xcnn_res_mark, xcnn_res_get, xcnn_res_handle, xcnn_res_download,
)
from x_cnn.resident_table import XR_IDX_LIVE, XR_MASK_LIVE
from bindings.xcnn_resident_owner_pack import XcnnResidentOwner
from x_cnn.door_run import xcnn_run_copy_f32
from x_cnn.pool_run import (
    PoolSettings, pool_run_words, pool_run_out_words, pool_run_flat_rest, pool_run_row_dims, pool_run_check_nchw,
    pool_run_check_ncl, pool_run_check_backward_ncl, pool_run_check_saved, pool_run_check_adaptive_saved,
    pool_run_check_shape, pool_run_check_dim, pool_run_check_divisor, pool_run_check_probability,
    pool_run_check_count, pool_run_check_output, pool_run_cache_matches, pool_run_dropout_shape,
    pool_run_dropout_words, pool_run_adaptive_divides, pool_run_adaptive_kernel, pool_run_adaptive_words,
    pool_run_cast_indices, pool_run_max_forward, pool_run_max_forward_m, pool_run_avg_forward,
    pool_run_max_backward, pool_run_max_backward_m, pool_run_avg_backward,
    pool_run_dropout, pool_run_dropout_m, pool_run_adaptive, pool_run_adaptive_m,
    pool_run_download, pool_run_mask_m, pool_run_mul, pool_run_max_forward_new, pool_run_avg_forward_new,
    pool_run_backward_new,
)
from bindings.xcnn_keys_unpack import (
    xcnn_keys, XCNN_OPN_ADAPTIVE_BACKWARD, XCNN_OPN_ADAPTIVE_DEVICE_IO, XCNN_OPN_ADAPTIVE_FORWARD,
    XCNN_OPN_ADAPTIVE_INDICES_GET, XCNN_OPN_ADAPTIVE_INIT, XCNN_OPN_ADAPTIVE_TRANSFORM, XCNN_OPN_DROPOUT_BACKWARD,
    XCNN_OPN_DROPOUT_FORWARD, XCNN_OPN_DROPOUT_INIT, XCNN_OPN_DROPOUT_MASK_GET, XCNN_OPN_DROPOUT_MASK_SET,
    XCNN_OPN_DROPOUT_TRAIN, XCNN_OPN_DROPOUT_TRANSFORM, XCNN_OPN_POOL_BACKWARD, XCNN_OPN_POOL_FIT,
    XCNN_OPN_POOL_FORWARD, XCNN_OPN_POOL_INDICES_GET, XCNN_OPN_POOL_INDICES_SET, XCNN_OPN_POOL_INIT,
    XCNN_OPN_POOL_TRANSFORM,
)
from bindings.py_balanced import py_item


def _set(fields: PythonObject, name: String, value: PythonObject) raises:
    py_setitem(fields, PythonObject(name), value)


def _is(model: PythonObject, key: String, context: PythonObject) raises -> Bool:
    """`isinstance(model, <connected layer class>)`."""
    # p3-cnn-sequence-tsa: CPython's own MRO test (PyType_IsSubtype, no
    # instance/subclass protocol), not a Python-level walk of the MRO tuple
    var target = context[PythonObject(key)]
    var cls = py_type(model)
    if cls is target:
        return True
    return cpython_table()[].PyType_IsSubtype(cls._obj_ptr, target._obj_ptr) != 0


def _class_name(model: PythonObject) raises -> String:
    var nk = xcnn_keys()
    return String(py=py_call(py_item(xcnn_builtins().type.__dict__, nk[].k___name__).__get__, py_type(model)))


# ---------------------------------------------------------------- 2-D pools

def _pool_words(fields: PythonObject, shape: List[Int], context: PythonObject) raises -> List[Int]:
    """UNPACK the pool settings, then `_Pool2d._params(shape)` as native
    words (`x_cnn/pool_run.mojo` `pool_run_words`)."""
    # fx-cnn-layers (2026-11-18): a setting stored as the constructor stores
    # it (an exact tuple of two exact ints, an exact bool) is read directly;
    # the general parse of each pair (type tests against six builtins read by
    # name, a sequence admission, two `int(...)` calls, a new tuple, two
    # subscripts) returns the same two words for it. Anything else, a setting
    # reassigned to a list, a float or an array included, takes the general
    # parse and is admitted or refused as before, in the same order. A pool
    # forward or backward ran four such parses per call (about 28k
    # instructions each in the L40S call profile of global-avgpool).
    var k0 = 0
    var k1 = 0
    var s0 = 0
    var s1 = 0
    var p0 = 0
    var p1 = 0
    var d0 = 0
    var d1 = 0
    var kv = xcnn_item(fields, XK_KERNEL_SIZE)
    if not xcnn_int_pair(kv, k0, k1):
        var k = _pool_pair(kv, "kernel_size", False, context)
        k0 = Int(py=k[0])
        k1 = Int(py=k[1])
    var sv = xcnn_item(fields, XK_STRIDE)
    if not xcnn_int_pair(sv, s0, s1):
        var s = _pool_pair(sv, "stride", False, context)
        s0 = Int(py=s[0])
        s1 = Int(py=s[1])
    var pv = xcnn_item(fields, XK_PADDING)
    if not xcnn_int_pair(pv, p0, p1):
        var p = _pool_pair(pv, "padding", False, context)
        p0 = Int(py=p[0])
        p1 = Int(py=p[1])
    var dlv = xcnn_item(fields, XK_DILATION)
    if not xcnn_int_pair(dlv, d0, d1):
        var d = _pool_pair(dlv, "dilation", False, context)
        d0 = Int(py=d[0])
        d1 = Int(py=d[1])
    var include_pad = _pool_bool(xcnn_item(fields, XK_COUNT_INCLUDE_PAD), context)
    var ceil_mode = _pool_bool(xcnn_item(fields, XK_CEIL_MODE), context)
    var divisor = xcnn_get(fields, XK_DIVISOR)
    var dv = 0
    if divisor is not None:
        dv = _pool_int(divisor, context)
    var settings = PoolSettings(k0, k1, s0, s1, p0, p1, d0, d1, include_pad, ceil_mode, dv)
    return pool_run_words(settings, shape)


def xcnn_maxpool_forward(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`MaxPool2d.forward(x)`."""
    var mods = NativeModules()
    var fields = _fields(mods, model)
    if xcnn_is_t(x, context):
        # x, the output and the winners resident
        var entries = xcnn_entries(model, fields, context)
        var xs = xcnn_shape(x)
        pool_run_check_nchw(xs, "MaxPool2d")
        var x_word = xcnn_dev_word(entries, x, context)
        if x_word == 0:
            return xcnn_wrap(entries, xcnn_maxpool_forward(model, xcnn_host_of(x, context), context), context)
        return _max_forward_res(mods, fields, entries, x_word, xs, _pool_words(fields, xs, context), xcnn_tuple(xs), False, context)
    var a = xcnn_f32(x, "x", context)
    var xs = xcnn_shape(a)
    pool_run_check_nchw(xs, "MaxPool2d")
    var entries = xcnn_entries(model, fields, context)
    var prm = _pool_words(fields, xs, context)
    var shape = pool_run_out_words(prm, xs)
    var out = xcnn_host_f32(shape, context)
    if xcnn_mixed(entries):
        var h = xcnn_res_get(fields, entries, "idx", xcnn_size(shape), context)   # `fields` is this layer's
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_ptr(a), xcnn_ptr(out), xcnn_word(h)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_max_forward_m(key, 4, addrs[0], addrs[1], addrs[2], prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = out
            _ = entries
            _ = a
            raise released_error^
        _ = out  # keep the Python object alive through the native call above
        _ = a  # keep the Python object alive through the native call above
        _set(fields, "_xshape", xcnn_tuple(xs))
        _set(fields, "_idx_host", PythonObject(None))
        xcnn_res_mark(xcnn_res_peek(fields), XR_IDX_LIVE, True)   # was `_idx_dev = h`
        _set(fields, "_idx_shape", xcnn_tuple(shape))
        return out
    var idx = xcnn_host_i32(shape, context)
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_ptr(a), xcnn_ptr(out), xcnn_ptr(idx)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            pool_run_max_forward(key, addrs[0], addrs[1], addrs[2], prm)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = out
        _ = idx
        _ = a
        raise released_error^
    _ = idx  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _set(fields, "_xshape", xcnn_tuple(xs))
    # the `indices_` setter: the host winners, no resident copy
    _set(fields, "_idx_host", idx)
    xcnn_res_mark(xcnn_res_peek(fields), XR_IDX_LIVE, False)   # was `_idx_dev = None`
    return out


def _out_dims(shape: List[Int], one_d: Bool) -> List[Int]:
    """The output tensor's dimensions: (N, C, OH, OW), or (N, C, OL) for a
    1-D pool (the 2-D pool's unit height dropped)."""
    if one_d:
        return [shape[0], shape[1], shape[3]]
    return shape.copy()


def _max_forward_res(mut mods: NativeModules, fields: PythonObject, entries: PythonObject, x_word: Int, xs: List[Int],
                     prm: List[Int], xshape: PythonObject, one_d: Bool, context: PythonObject) raises -> PythonObject:
    """MaxPool2d's resident forward of a tensor admitted on this binding:
    x, the output and the winners resident. The caller admitted `x`
    (`xcnn_dev_word`: `x_word` is its handle), read its (N, C, H, W) shape
    `xs` (`xshape` as a tuple) and built the parameter words; `fields` is
    the pool layer's instance dictionary; `one_d`: the output is made
    (N, C, OL) directly (the same words; no reshape view)."""
    # fx-cnn-layers (2026-11-18): the output array is allocated in the GIL
    # window of the entry that fills it (it was its own window before the
    # tensor object was made), the tensor object adopts the handle after the
    # entry returned, and the winners' array is read with one owner admission
    # (`xcnn_dev_get_f`). The same allocation operation, entry, words and
    # residency bits. An entry that raises frees the array it would have
    # filled (the tensor's finalizer freed it before).
    var shape = pool_run_out_words(prm, xs)
    var dims = _out_dims(shape, one_d)
    # fx-maxpool (2026-11-19): `mods` is the module connection through which
    # the caller admitted `fields` (no GIL release window since): the
    # winners' owner is admitted on it. Each of the two or three instance
    # dictionaries a max pool forward admits (the adaptive layer's, the
    # pool's, the winners' owner's) built its own connection table and ran
    # the module stamp again.
    # lane XCS: the winners' array from the layer's native owner (no second instance-dictionary admission at all)
    var h = xcnn_res_get(fields, entries, "idx", xcnn_size(shape), context)
    var h_word = xcnn_word(h)
    var key = xcnn_ref(entries)
    # the allocation `xcnn_alloc_op` chose: unfilled under the resident glue
    var nofill = xcnn_resident(entries, context)
    var count = max(xcnn_size(dims), 1)
    var out_word = 0
    var py = Python()
    try:
        with DeviceWorkReleased():
            # RUN (lane FW-CNN, wave 6): the output's allocation, the entry and the
            # free on a raise, one typed call (x_cnn/pool_run.mojo)
            out_word = pool_run_max_forward_new(key, nofill, count, x_word, h_word, prm)   # the pool stores every word
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = h
        raise released_error^
    var out = xcnn_adopt(entries, dims, out_word, context)
    xcnn_put(fields, XK_XSHAPE, xshape)
    xcnn_put(fields, XK_IDX_HOST, PythonObject(None))
    xcnn_res_mark(xcnn_res_peek(fields), XR_IDX_LIVE, True)   # was `_idx_dev = h`
    xcnn_put(fields, XK_IDX_SHAPE, xcnn_tuple(shape))
    return out


def _avg_forward_res(fields: PythonObject, entries: PythonObject, x_word: Int, xs: List[Int], prm: List[Int],
                     xshape: PythonObject, one_d: Bool, context: PythonObject) raises -> PythonObject:
    """AvgPool2d's resident forward of a tensor admitted on this binding (see
    `_max_forward_res`)."""
    var dims = _out_dims(pool_run_out_words(prm, xs), one_d)
    var key = xcnn_ref(entries)
    var nofill = xcnn_resident(entries, context)   # `xcnn_alloc_op`'s choice
    var count = max(xcnn_size(dims), 1)
    var out_word = 0
    var py = Python()
    with DeviceWorkReleased():
        out_word = pool_run_avg_forward_new(key, nofill, count, x_word, prm)   # the pool stores every word
    var out = xcnn_adopt(entries, dims, out_word, context)
    xcnn_put(fields, XK_XSHAPE, xshape)
    return out


def xcnn_avgpool_forward(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`AvgPool2d.forward(x)`."""
    var fields = _fields(model)
    if xcnn_is_t(x, context):
        # x and the output resident
        var entries = xcnn_entries(model, fields, context)
        var xs = xcnn_shape(x)
        pool_run_check_nchw(xs, "AvgPool2d")
        var x_word = xcnn_dev_word(entries, x, context)
        if x_word == 0:
            return xcnn_wrap(entries, xcnn_avgpool_forward(model, xcnn_host_of(x, context), context), context)
        return _avg_forward_res(fields, entries, x_word, xs, _pool_words(fields, xs, context), xcnn_tuple(xs), False, context)
    var a = xcnn_f32(x, "x", context)
    var xs = xcnn_shape(a)
    pool_run_check_nchw(xs, "AvgPool2d")
    var entries = xcnn_entries(model, fields, context)
    var prm = _pool_words(fields, xs, context)
    var out = xcnn_host_f32(pool_run_out_words(prm, xs), context)
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_ptr(a), xcnn_ptr(out)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            pool_run_avg_forward(key, addrs[0], addrs[1], prm)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = out
        _ = a
        raise released_error^
    _ = out  # keep the Python object alive through the native call above
    _ = a  # keep the Python object alive through the native call above
    _set(fields, "_xshape", xcnn_tuple(xs))
    return out


def _pool2d_forward(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    if _is(model, "xcnn_maxpool_class", context):
        return xcnn_maxpool_forward(model, x, context)
    return xcnn_avgpool_forward(model, x, context)


def xcnn_pool_forward(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """A pool's `forward`: the 1-D pools run the 2-D pool over (N, C, 1, L)."""
    if not _is(model, "xcnn_pool1d_class", context):
        return _pool2d_forward(model, x, context)
    if xcnn_is_t(x, context):
        var s = xcnn_shape(x)
        if len(s) != 3:   # the class name is read only for the refusal
            pool_run_check_ncl(s, _class_name(model))
        var x4: List[Int] = [s[0], s[1], 1, s[2]]
        var mods = NativeModules()
        var fields = _fields(mods, model)
        var entries = xcnn_entries(model, fields, context)
        var x_word = xcnn_dev_word(entries, x, context)
        if x_word != 0:
            # lane fb15-sync-counts (2026-11-18): x of this binding runs the
            # 2-D pool's resident forward on its own handle under the
            # (N, C, 1, L) words, and the output is made (N, C, OL) directly:
            # the input and output reshape views (two tensor objects with
            # their slot writes) and the second admission of the view are
            # gone; the same entry, words and handles.
            var prm = _pool_words(fields, x4, context)
            if _is(model, "xcnn_maxpool_class", context):
                return _max_forward_res(mods, fields, entries, x_word, x4, prm, xcnn_tuple(x4), True, context)
            return _avg_forward_res(fields, entries, x_word, x4, prm, xcnn_tuple(x4), True, context)
        var out = _pool2d_forward(model, xcnn_reshape_t(x, x4, context), context)
        var o = xcnn_shape(out)
        if xcnn_is_t(out, context):
            return xcnn_reshape_t(out, [o[0], o[1], o[3]], context)
        return xcnn_reshape(out, [o[0], o[1], o[3]], context)
    var a = xcnn_f32(x, "x", context)
    var s = xcnn_shape(a)
    if len(s) != 3:
        pool_run_check_ncl(s, _class_name(model))
    var out = _pool2d_forward(model, xcnn_reshape(a, [s[0], s[1], 1, s[2]], context), context)
    var o = xcnn_shape(out)
    return xcnn_reshape(out, [o[0], o[1], o[3]], context)


# ---------------------------------------------------------------- passive settings and backward

def _pool_scalar(value: PythonObject, context: PythonObject) raises:
    var b = xcnn_builtins()
    var cls = py_type(value)
    var nk = xcnn_keys()
    if cls is not b.int and cls is not b.float and cls is not b.bool and not _one_of(cls, py_item(context, nk[].k_scalar_types)):
        raise Error("TypeError: pool settings require native numeric scalars, not Python conversion hooks")


def _pool_bool(value: PythonObject, context: PythonObject) raises -> Bool:
    # fx-cnn-layers (2026-11-18): an exact bool (the stored form) is its own
    # truth; the general path below reaches the same `Bool(py=value)` for it
    # after eight type tests against builtins read by name.
    if xcnn_exact(value, XT_BOOL):
        return Bool(py=value)
    var b = xcnn_builtins()
    var cls = py_type(value)
    if value is None:
        return False
    if cls is b.str or cls is b.bytes or cls is b.list or cls is b.tuple or cls is b.dict:
        return len(value) != 0
    _pool_scalar(value, context)
    return Bool(py=value)


def _pool_int(value: PythonObject, context: PythonObject) raises -> Int:
    # fx-cnn-layers (2026-11-18): `int(v)` of an exact int is `v`: the word
    # is read directly (same range refusal). Any other admitted scalar takes
    # the `int(...)` call as before.
    if xcnn_exact(value, XT_INT):
        return Int(py=value)
    _pool_scalar(value, context)
    return Int(py=py_call(xcnn_builtins().int, value))


def _pool_sequence(value: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    var b = xcnn_builtins()
    var cls = py_type(value)
    if cls is b.list or cls is b.tuple:
        return value
    # Native numeric buffers remain accepted; admission refuses Python
    # iteration, conversion and buffer protocols before inspecting metadata.
    sequential_admit_value(value, context)
    var array = sequential_input(value, context)
    if Int(py=array.ndim) != 1:
        raise Error("mojolearn: " + name + " must be a sequence of dimensions")
    return array


def _pool_pair(value: PythonObject, name: String, one: Bool, context: PythonObject) raises -> PythonObject:
    var b = xcnn_builtins()
    var cls = py_type(value)
    var nk = xcnn_keys()
    if cls is b.int or cls is b.float or cls is b.bool or _one_of(cls, py_item(context, nk[].k_scalar_types)):
        var a = _pool_int(value, context)
        return Python.tuple(0 if name == "padding" else 1, a) if one else Python.tuple(a, a)
    var sequence = _pool_sequence(value, name, context)
    if (one and len(sequence) == 0) or (not one and len(sequence) != 2):
        raise Error("mojolearn: " + name + " must be an int or a matching tuple")
    var a = _pool_int(sequence[0], context)
    return Python.tuple(0 if name == "padding" else 1, a) if one else Python.tuple(a, _pool_int(sequence[1], context))


def _pool_shape_words(value: PythonObject, name: String, context: PythonObject) raises -> List[Int]:
    if xcnn_exact(value, XT_TUPLE):
        # fx-cnn-layers (2026-11-18): an exact tuple is its own sequence
        # (`_pool_sequence` returns it); its items are read as borrowed tuple
        # items, each through the same `_pool_int` and dimension check, in
        # order. The saved shapes the doors write (`_xshape`, `_idx_shape`,
        # the pool cache key) are such tuples and were parsed per call.
        var words = List[Int]()
        var count = len(value)
        for i in range(count):  # driver-loop: finite native rank metadata
            var word = _pool_int(xcnn_at(value, i), context)
            pool_run_check_dim(word)
            words.append(word)
        return words^
    var sequence = _pool_sequence(value, name, context)
    var shape = List[Int]()
    for i in range(len(sequence)):  # driver-loop: finite native rank metadata
        var word = _pool_int(sequence[i], context)
        pool_run_check_dim(word)
        shape.append(word)
    return shape^


def xcnn_pool_init(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    xcnn_device_init(model, fields, args[10], context)
    var one = Bool(py=args[9])
    var kernel = _pool_pair(args[0], "kernel_size", one, context)
    var stride = _pool_pair(args[0] if args[1] is None else args[1], "stride", one, context)
    var padding = _pool_pair(args[2], "padding", one, context)
    var dilation = _pool_pair(args[3], "dilation", one, context)
    var ceil_mode = _pool_bool(args[4], context)
    var include_pad = _pool_bool(args[5], context)
    var divisor = args[6]
    if divisor is not None:
        var d = _pool_int(divisor, context)
        pool_run_check_divisor(d)
        divisor = PythonObject(d)
    var input_shape = args[7]
    if input_shape is not None:
        input_shape = xcnn_tuple(_pool_shape_words(input_shape, "input_shape", context))
    var mode = args[8]
    if mode is not None and py_type(mode) is not xcnn_builtins().str:
        raise Error("TypeError: numeric_mode requires a native string or None")
    _set(fields, "kernel_size", kernel)
    _set(fields, "stride", stride)
    _set(fields, "padding", padding)
    _set(fields, "dilation", dilation)
    _set(fields, "ceil_mode", PythonObject(ceil_mode))
    _set(fields, "count_include_pad", PythonObject(include_pad))
    _set(fields, "divisor_override", divisor)
    _set(fields, "input_shape", input_shape)
    _set(fields, "numeric_mode", mode)
    # A pool has no learned state: its window words are its whole state, so
    # it is fitted from construction (the `is_fitted` rule,
    # bindings/mode_metadata_native_door.mojo `_fitted`), as the neural blocks
    # are. Without the flag `digest_` refused on every pool (lane covn-digest,
    # 2026-12-01; rows in bindings/mojolearn/_digest_rows_neural.py).
    _set(fields, "_mojolearn_fitted", PythonObject(True))
    return PythonObject(None)


def _pool_backward2d(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    # fx-cnn-layers (2026-11-18): the layer's fields are read through held
    # names, the resident gradient is admitted once (`xcnn_dev_word`: it was
    # admitted by `xcnn_on_dev` and its handle read again by name), and the
    # resident output is allocated in the GIL window of the entry that fills
    # it. Same checks in the same order, same entries, words and bits.
    # fx-maxpool (2026-11-19): the layer's fields and (max) the winners'
    # owner's are admitted on one module connection; no GIL release window
    # lies between them.
    var mods = NativeModules()
    var fields = _fields(mods, model)
    var saved = xcnn_get(fields, XK_XSHAPE)
    if saved is None:
        raise Error("RuntimeError: pool backward requires forward first")
    var shape = _pool_shape_words(saved, "_xshape", context)
    pool_run_check_saved(shape)
    var entries = xcnn_entries(model, fields, context)
    var prm = _pool_words(fields, shape, context)   # one read of the settings serves the shape and every launch
    var expected = pool_run_out_words(prm, shape)
    var maxed = _is(model, "xcnn_maxpool_class", context)
    # lane XCS: "winners resident" is the owner's bit (was `_idx_dev` not None with `_dev` set), the handle its "idx"
    # slot (the word `_idx_dev` repeated), the binding test the owner's module word; the same refusal at the same place
    var owner = xcnn_res_peek(fields)
    var h = PythonObject(None)
    var resident_idx = xcnn_res_bit(owner, XR_IDX_LIVE) and xcnn_mixed(entries)
    if resident_idx:
        pool_run_check_shape(_pool_shape_words(xcnn_item(fields, XK_IDX_SHAPE), "_idx_shape", context), expected)
        h = PythonObject(xcnn_res_handle(owner, "idx"))
        resident_idx = xcnn_res_on(owner, entries)
    if xcnn_is_t(source, context):
        pool_run_check_shape(xcnn_shape(source), expected)
        var g_word = xcnn_dev_word(entries, source, context)
        if g_word != 0 and (not maxed or resident_idx):
            var key = xcnn_ref(entries)
            var h_word = xcnn_word(h) if maxed else 0
            var nofill = xcnn_resident(entries, context)   # `xcnn_alloc_op`'s choice
            var count = max(xcnn_size(shape), 1)
            var out_word = 0
            var py = Python()
            try:
                with DeviceWorkReleased():
                    # the gather stores every word
                    out_word = pool_run_backward_new(key, nofill, count, maxed, g_word, h_word, prm)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = h
                _ = saved
                _ = entries
                raise released_error^
            return xcnn_adopt(entries, shape, out_word, context)
        return xcnn_wrap(entries, _pool_backward2d(model, xcnn_host_of(source, context), context), context)
    var g = xcnn_f32(source, "grad_out", context)
    pool_run_check_shape(xcnn_shape(g), expected)
    var out = xcnn_host_f32(shape, context)
    if not maxed:
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_ptr(g), xcnn_ptr(out)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_avg_backward(key, addrs[0], addrs[1], prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = g
            _ = h
            _ = out
            _ = saved
            _ = entries
            raise released_error^
    elif resident_idx:
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_ptr(g), xcnn_word(h), xcnn_ptr(out)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_max_backward_m(key, 2, addrs[0], addrs[1], addrs[2], prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = g
            _ = out
            _ = saved
            _ = entries
            raise released_error^
    else:
        var held = _layer_indices(model, context)
        if held is None:
            raise Error("RuntimeError: max pool backward requires saved indices")
        sequential_admit_value(held, context)
        var idx = sequential_input(held, context)
        if Int(py=idx.dtype.num) != 5 or not Bool(py=idx.dtype.isnative) or not Bool(py=idx.flags.c_contiguous):
            raise Error("TypeError: pool indices must be contiguous native int32")
        pool_run_check_shape(xcnn_shape(idx), expected)
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_ptr(g), xcnn_ptr(idx), xcnn_ptr(out)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_max_backward(key, addrs[0], addrs[1], addrs[2], prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = g
            _ = out
            _ = idx
            raise released_error^
        _ = idx
    _ = g
    return out


def xcnn_pool_backward(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    if not _is(model, "xcnn_pool1d_class", context):
        return _pool_backward2d(model, source, context)
    var tensor = xcnn_is_t(source, context)
    var g = source if tensor else xcnn_f32(source, "grad_out", context)
    var shape = xcnn_shape(g)
    pool_run_check_backward_ncl(shape)
    var expanded = xcnn_reshape_t(g, [shape[0], shape[1], 1, shape[2]], context) if tensor else xcnn_reshape(g, [shape[0], shape[1], 1, shape[2]], context)
    var out = _pool_backward2d(model, expanded, context)
    var result_shape = xcnn_shape(out)
    var compact: List[Int] = [result_shape[0], result_shape[1], result_shape[3]]
    return xcnn_reshape_t(out, compact, context) if tensor else xcnn_reshape(out, compact, context)


# ---------------------------------------------------------------- row inputs

def xcnn_rows(model: PythonObject, source: PythonObject, required: Bool, context: PythonObject) raises -> PythonObject:
    """`Conv2d._rows(X)` (`required`: a row input without `input_shape` is
    refused) and `BatchNorm2d._rows(X)` (it passes through)."""
    var fields = _fields(model)
    var a = xcnn_f32(source, "X", context)
    var s = xcnn_shape(a)
    if len(s) == 2:
        var nk = xcnn_keys()
        var shape = py_get(fields, nk[].k_input_shape)
        if shape is None:
            if required:
                raise Error("mojolearn: row input needs input_shape=(C, H, W)")
            return a
        var dims = pool_run_row_dims(s[0], _pool_shape_words(shape, "input_shape", context))
        return xcnn_reshape(a, dims, context)
    return a


def _flat_rows(out_buf: PythonObject, context: PythonObject) raises -> PythonObject:
    """`out.reshape(out.shape[0], -1)`."""
    var s = xcnn_shape(out_buf)
    var rest = pool_run_flat_rest(s)
    if xcnn_is_t(out_buf, context):
        return xcnn_reshape_t(out_buf, [s[0], rest], context)
    return xcnn_reshape(out_buf, [s[0], rest], context)


# ---------------------------------------------------------------- Dropout2d

def _dropout_words(fields: PythonObject, p: Float64, n: Int, c: Int, hw: Int, context: PythonObject) raises -> List[Int]:
    """The mask words of one call (the threshold of p and the seed of
    (random_state, the call count)); advances `calls_`. `p` is the
    probability the forward already admitted (`_dropout_probability`).
    UNPACK reads the seed and the call count; the words are
    `x_cnn/pool_run.mojo` `pool_run_dropout_words`."""
    var nk = xcnn_keys()
    var state = py_item(fields, nk[].k_random_state)
    _pool_scalar(state, context)
    state = py_call(xcnn_builtins().int, state)
    ref cpy = Python().cpython()
    var seed = cpy.lib.get_function[UInt64]("PyLong_AsUnsignedLongLongMask")(state._obj_ptr)
    var calls = _pool_int(py_item(fields, nk[].k_calls_), context)
    _set(fields, "calls_", PythonObject(calls + 1))
    return pool_run_dropout_words(p, seed, calls, n, c, hw)


def xcnn_dropout_forward(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Dropout2d.forward(x)`."""
    var fields = _fields(model)
    var nk = xcnn_keys()
    var training = _pool_bool(py_item(fields, nk[].k_training), context)
    var probability = _dropout_probability(py_item(fields, nk[].k_p), context)
    if xcnn_is_t(x, context):
        var bt = xcnn_entries(model, fields, context)
        var xs = xcnn_shape(x)
        # fx-maxpool (2026-11-19): x is admitted once (`xcnn_dev_word`: the
        # verdict `xcnn_on_dev` gave, with the handle word; the class test
        # and layout check `xcnn_is_t` made two lines up are not made again,
        # and the handle is not read a second time by name), and the mask's
        # array is found through the layer fields this call already admitted
        # (`xcnn_dev_get_f`; `xcnn_dev_get` admitted the layer's instance
        # dictionary a second time), before the output's allocation as in
        # the max pools. Same entry, words and residency bits.
        var x_word = xcnn_dev_word(bt, x, context)
        if x_word != 0 and xcnn_idn(bt, XCNN_F_LAYER_IO) and xcnn_size(xs) > 0:
            # x, y and the mask resident; eval mode is the same resident words
            if not training:
                _set(fields, "_mask_host", PythonObject(None))
                xcnn_res_mark(xcnn_res_peek(fields), XR_MASK_LIVE, False)   # was `_mask_dev = None`
                return xcnn_reshape_t(x, xs, context)
            var s4 = pool_run_dropout_shape(xs)
            var prm = _dropout_words(fields, probability, s4[0], s4[1], s4[2] * s4[3], context)
            var h = xcnn_res_get(fields, bt, "mask", xcnn_size(xs), context)
            var y = xcnn_new(bt, xs, True, context)   # every path stores each mask and y word
            var key = xcnn_ref(bt)
            var addrs: List[Int] = [x_word, xcnn_word(y.h), xcnn_word(h)]
            var py = Python()
            try:
                with DeviceWorkReleased():
                    pool_run_dropout_m(key, 7, addrs[0], addrs[1], addrs[2], prm, probability)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = fields
                _ = h
                raise released_error^
            _set(fields, "_mask_host", PythonObject(None))
            xcnn_res_mark(xcnn_res_peek(fields), XR_MASK_LIVE, True)   # was `_mask_dev = h`
            _set(fields, "_mask_shape", xcnn_tuple(xs))
            return y
    var a = xcnn_f32(x, "x", context)
    if not training:
        _set(fields, "_mask_host", PythonObject(None))
        xcnn_res_mark(xcnn_res_peek(fields), XR_MASK_LIVE, False)   # was `_mask_dev = None`
        return _cnn_float_copy(a, context)
    var xs = xcnn_shape(a)
    var s4 = pool_run_dropout_shape(xs)
    var prm = _dropout_words(fields, probability, s4[0], s4[1], s4[2] * s4[3], context)
    var x4 = xcnn_reshape(a, s4, context)
    var y = xcnn_host_f32(s4, context)
    var entries = xcnn_entries(model, fields, context)
    if xcnn_mixed(entries):
        var h = xcnn_res_get(fields, entries, "mask", xcnn_size(s4), context)   # `fields` is this layer's
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_ptr(x4), xcnn_ptr(y), xcnn_word(h)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_dropout_m(key, 4, addrs[0], addrs[1], addrs[2], prm, probability)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = y
            _ = x4
            _ = entries
            raise released_error^
        _ = y  # keep the Python object alive through the native call above
        _ = x4  # keep the Python object alive through the native call above
        _set(fields, "_mask_host", PythonObject(None))
        xcnn_res_mark(xcnn_res_peek(fields), XR_MASK_LIVE, True)   # was `_mask_dev = h`
        _set(fields, "_mask_shape", xcnn_tuple(xs))
        return xcnn_reshape(y, xs, context)
    var mask = xcnn_host_f32(s4, context)
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_ptr(x4), xcnn_ptr(y), xcnn_ptr(mask)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            pool_run_dropout(key, addrs[0], addrs[1], addrs[2], prm, probability)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = mask
        _ = y
        _ = x4
        raise released_error^
    _ = mask  # keep the Python object alive through the native call above
    _ = y  # keep the Python object alive through the native call above
    _ = x4  # keep the Python object alive through the native call above
    # the `mask_` setter: the host mask, no resident copy
    _set(fields, "_mask_host", xcnn_reshape(mask, xs, context))
    xcnn_res_mark(xcnn_res_peek(fields), XR_MASK_LIVE, False)   # was `_mask_dev = None`
    return xcnn_reshape(y, xs, context)


# ---------------------------------------------------------------- adaptive pools

def _pool_layer(fields: PythonObject, entries: PythonObject, k: List[Int], maxed: Bool, context: PythonObject) raises -> PythonObject:
    """`_AdaptivePool._pool_for(b, k)`: the MaxPool2d / AvgPool2d of kernel =
    stride = `k` (kept across calls under G3), built with the fields its
    constructor sets. `fields`: the adaptive layer's instance dictionary,
    read by the caller (fx-cnn-layers, 2026-11-18: it was read a second time
    here). A hit no longer rewrites the inner pool's `numeric_mode` here:
    the one caller reads the inner pool's fields next and writes it there
    (`xcnn_adaptive_forward`), so the inner dictionary is admitted once per
    forward, not twice."""
    var nk = xcnn_keys()
    # `maxed`: the caller's `_adaptive_max(model)` (the class walk runs once per call)
    var cls = py_item(context, nk[].k_xcnn_maxpool_class) if maxed else py_item(context, nk[].k_xcnn_avgpool_class)
    var hit = xcnn_get(fields, XK_POOL_CACHE)
    if xcnn_resident(entries, context) and hit is not None:
        if not xcnn_exact(hit, XT_TUPLE) or len(hit) != 2:
            raise Error("TypeError: adaptive pool cache must contain native metadata")
        var cached_shape = _pool_shape_words(xcnn_at(hit, 0), "pool cache shape", context)
        var cached = xcnn_at(hit, 1)
        if pool_run_cache_matches(cached_shape, k) and py_type(cached) is cls:
            # p3-cnn-sequence-tsa (hazard C): the inner pool resolves its
            # binding from its own numeric_mode, so a hit takes the adaptive
            # layer's current mode (a changed mode no longer runs the old
            # one): written by the caller, see above.
            return cached
    var b = xcnn_builtins()
    var layer = py_call(py_call(b.getattr, b.object, "__new__"), cls)
    var state = _fields(layer)
    var pair = Python.tuple(k[0], k[1])
    py_setitem(state, nk[].k_ceil_mode, PythonObject(False))
    py_setitem(state, nk[].k_divisor_override, PythonObject(None))
    py_setitem(state, nk[].k_kernel_size, pair)
    py_setitem(state, nk[].k_stride, pair)
    py_setitem(state, nk[].k_padding, Python.tuple(0, 0))
    py_setitem(state, nk[].k_dilation, Python.tuple(1, 1))
    py_setitem(state, nk[].k_count_include_pad, PythonObject(True))
    py_setitem(state, nk[].k_input_shape, PythonObject(None))
    py_setitem(state, nk[].k_numeric_mode, xcnn_get(fields, XK_NUMERIC_MODE))
    # ... and its device, once, here: the adaptive layer's constructor drops
    # this cache, so a cached inner pool always holds its parent's device.
    xcnn_device_inherit(state, fields)
    xcnn_put(fields, XK_POOL_CACHE, Python.tuple(pair, layer))
    return layer


def _layer_indices(layer: PythonObject, context: PythonObject) raises -> PythonObject:
    """`MaxPool2d.indices_` of a pool this call ran: the host winners, read
    back once from the resident ones when they stayed on the device."""
    var d = _fields(layer)
    var nk = xcnn_keys()
    var held = py_get(d, nk[].k__idx_host)
    var res = xcnn_res_peek(d)
    if held is None and xcnn_res_bit(res, XR_IDX_LIVE):
        var shape = _pool_shape_words(py_item(d, nk[].k__idx_shape), "_idx_shape", context)
        var idx = xcnn_host_i32(shape, context)
        # lane XCS: the winners live on the native owner's own binding (its record holds that binding's entry,
        # resolved when the owner was made; dw-neural-b read it from `_dev.b`); the handle is its "idx" slot (the
        # word `_idx_dev` repeated)
        var handle = xcnn_res_handle(res, "idx")
        var dst = xcnn_ptr(idx)
        var key = res.unchecked_downcast_value_ptr[XcnnResidentOwner]()[].table.entry
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_download(key, handle, dst, xcnn_size(shape))
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = res
            _ = d
            _ = held
            _ = idx
            raise released_error^
        _ = res
        _ = idx  # keep the Python object alive through the native call above
        py_setitem(d, nk[].k__idx_host, idx)
        return idx
    return held


def xcnn_adaptive_forward(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_AdaptivePool.forward(x)`."""
    # fx-cnn-layers (2026-11-18): the fields are read and written through
    # held names; a resident x is admitted once (`xcnn_dev_word` gives its
    # handle); the adaptive layer's fields are passed to `_pool_layer`, and
    # the inner pool's fields are admitted once (they were admitted in
    # `_pool_layer` and again here). Same checks in the same order.
    # fx-maxpool (2026-11-19): the adaptive layer's fields, the inner pool's
    # and (max) the winners' owner's are admitted on one module connection
    # (`mods`); the direct resident branch below has no GIL release window
    # before its launch, and every other branch admits as before.
    var mods = NativeModules()
    var fields = _fields(mods, model)
    var entries = xcnn_entries(model, fields, context)
    var m = xcnn_idn(entries, XCNN_F_ADAPT)
    var maxed = _adaptive_max(model, context)
    var xt = xcnn_is_t(x, context)
    var value = x
    var x_word = 0
    # fx-maxpool (2026-11-19): a resident x's dimensions come from its
    # admission (`xcnn_dev_word_shape`), which reads and checks the tuple
    # `xcnn_shape` read a second time right after it (a class record lookup,
    # an attribute read and a second parse per forward of every adaptive
    # pool). Every other input reads its shape as before.
    var xs = List[Int]()
    if xt and not m:
        value = xcnn_f32(x, "x", context)
        xt = False
        mods.released()   # the read-back released the GIL: the next admission checks the modules again
    elif xt:
        x_word = xcnn_dev_word_shape(entries, x, context, xs)
        if x_word == 0:
            return xcnn_wrap(entries, xcnn_adaptive_forward(model, xcnn_host_of(x, context), context), context)
    else:
        value = xcnn_f32(x, "x", context)
        mods.released()   # host input admission: the next admission checks the modules again, as before
    if x_word == 0:
        xs = xcnn_shape(value)
    if len(xs) != 4:   # the class name is read only for the refusal
        pool_run_check_nchw(xs, _class_name(model))
    var xshape = xcnn_tuple(xs)
    xcnn_put(fields, XK_XSHAPE, xshape)
    xcnn_put(fields, XK_IDX_HOST, PythonObject(None))
    xcnn_res_mark(xcnn_res_peek(fields), XR_IDX_LIVE, False)   # was `_idx_dev = None`
    var o = _adaptive_output(fields, context)
    if pool_run_adaptive_divides(xs, o):
        var k = pool_run_adaptive_kernel(xs, o)
        var layer = _pool_layer(fields, entries, k, maxed, context)
        # The inner pool takes the adaptive layer's current mode (a cache hit
        # may hold an older one; a fresh pool already has it).
        var lf = _fields(mods, layer)
        xcnn_put(lf, XK_NUMERIC_MODE, xcnn_get(fields, XK_NUMERIC_MODE))
        xcnn_put(fields, XK_LAYER, layer)
        if xt:
            # lane fb15-sync-counts (2026-11-18): a resident x of this binding
            # (admitted above) runs the inner pool's resident forward directly,
            # with the words `_pool_words` reads back from the fields
            # `_pool_layer` set (kernel = stride = k, no padding, dilation 1,
            # count_include_pad, no ceil, no divisor). The inner layer's second
            # binding lookup, shape read, residency admission, class test and
            # settings parse (the same answers, per call) are gone.
            var prm = pool_run_words(PoolSettings(k[0], k[1], k[0], k[1], 0, 0, 1, 1, True, False, 0), xs)
            if maxed:
                return _max_forward_res(mods, lf, entries, x_word, xs, prm, xshape, False, context)
            return _avg_forward_res(lf, entries, x_word, xs, prm, xshape, False, context)
        var out = _pool2d_forward(layer, value, context)
        if maxed and not m:
            _set(fields, "_idx_host", _layer_indices(layer, context))
        return out
    _set(fields, "_layer", PythonObject(None))
    var oshape: List[Int] = [xs[0], xs[1], o[0], o[1]]
    var prm = pool_run_adaptive_words(xs, o, maxed, False)
    if m:
        var out = xcnn_out_new(entries, oshape, context) if xt else xcnn_host_f32(oshape, context)
        var h = xcnn_res_get(fields, entries, "idx", xcnn_size(oshape), context) if maxed else PythonObject(0)
        var bits = (3 if xt else 0) | (4 if maxed else 0)
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_word(value.h) if xt else xcnn_ptr(value), xcnn_word(out.h) if xt else xcnn_ptr(out),
                                xcnn_word(h)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_adaptive_m(key, bits, addrs[0], addrs[1], addrs[2], prm)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = h
            _ = out
            _ = value
            _ = entries
            raise released_error^
        _ = out  # keep the Python object alive through the native call above
        _ = value  # keep the Python object alive through the native call above
        if maxed:
            xcnn_res_mark(xcnn_res_peek(fields), XR_IDX_LIVE, True)   # was `_idx_dev = h`
            _set(fields, "_idx_shape", xcnn_tuple(oshape))
        return out
    var out = xcnn_host_f32(oshape, context)
    var idx = xcnn_host_i32(oshape, context)
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_ptr(value), xcnn_ptr(out), xcnn_ptr(idx)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            pool_run_adaptive(key, addrs[0], addrs[1], addrs[2], prm)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = out
        _ = value
        _ = idx
        raise released_error^
    _ = idx  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = value  # keep the Python object alive through the native call above
    _set(fields, "_idx_host", idx if maxed else PythonObject(None))
    return out


# ---------------------------------------------------------------- dropout/adaptive public lifecycle and reverse operations

def _cnn_float_copy(value: PythonObject, context: PythonObject) raises -> PythonObject:
    var shape = xcnn_shape(value)
    var out = xcnn_host_f32(shape, context)
    xcnn_run_copy_f32(Int(py=xcnn_addr(out)), Int(py=xcnn_addr(value)), xcnn_size(shape))
    _ = value
    return out


def _cnn_shape_mode(fields: PythonObject, input_shape: PythonObject, mode: PythonObject, context: PythonObject) raises:
    if mode is not None and py_type(mode) is not xcnn_builtins().str:
        raise Error("TypeError: numeric_mode requires a native string or None")
    _set(fields, "input_shape", PythonObject(None) if input_shape is None else xcnn_tuple(_pool_shape_words(input_shape, "input_shape", context)))
    _set(fields, "numeric_mode", mode)


def _dropout_probability(value: PythonObject, context: PythonObject) raises -> Float64:
    _pool_scalar(value, context)
    var p = Float64(py=value)
    pool_run_check_probability(p)
    return p


def xcnn_dropout_init(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    xcnn_device_init(model, fields, args[4], context)
    var p = _dropout_probability(args[0], context)
    var state = args[1]
    if state is None:
        state = PythonObject(0)
    _pool_scalar(state, context)
    state = py_call(xcnn_builtins().int, state)
    _cnn_shape_mode(fields, args[2], args[3], context)
    _set(fields, "p", PythonObject(p))
    _set(fields, "random_state", state)
    _set(fields, "training", PythonObject(True))
    _set(fields, "calls_", PythonObject(0))
    return PythonObject(None)


def xcnn_dropout_mask(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    var nk = xcnn_keys()
    var mask = py_get(fields, nk[].k__mask_host)
    var res = xcnn_res_peek(fields)
    if mask is None and xcnn_res_bit(res, XR_MASK_LIVE):
        var shape = _pool_shape_words(py_item(fields, nk[].k__mask_shape), "_mask_shape", context)
        mask = xcnn_host_f32(shape, context)
        # lane XCS: the mask lives on the native owner's own binding (the entry its record holds); the handle is
        # its "mask" slot (the word `_mask_dev` repeated)
        var key = res.unchecked_downcast_value_ptr[XcnnResidentOwner]()[].table.entry
        var handle_word = xcnn_res_handle(res, "mask")
        var dst = xcnn_ptr(mask)
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_download(key, handle_word, dst, xcnn_size(shape))
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = res
            _ = fields
            _ = mask
            raise released_error^
        _ = res
        _ = mask  # keep the Python object alive through the native call above
        _set(fields, "_mask_host", mask)
    return mask


def xcnn_dropout_backward(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    var nk = xcnn_keys()
    var host = py_get(fields, nk[].k__mask_host)
    # lane XCS: "the mask is resident" is the native owner's bit (was `_mask_dev` not None), its handle the "mask" slot
    # (the word `_mask_dev` repeated), the binding test the owner's module word
    var res = xcnn_res_peek(fields)
    var live = xcnn_res_bit(res, XR_MASK_LIVE)
    if xcnn_is_t(source, context):
        var entries = xcnn_entries(model, fields, context)
        var shape = xcnn_shape(source)
        if xcnn_on_dev(entries, source, context) and xcnn_idn(entries, XCNN_F_LAYER_IO):
            if host is None and not live:
                return xcnn_reshape_t(source, shape, context)
            if live and xcnn_res_on(res, entries):
                pool_run_check_count(xcnn_size(shape),
                                     xcnn_size(_pool_shape_words(py_item(fields, nk[].k__mask_shape), "_mask_shape", context)))
                var out = xcnn_new(entries, shape, True, context)
                var key = xcnn_ref(entries)
                var addrs: List[Int] = [xcnn_word(source.h), xcnn_res_handle(res, "mask"), xcnn_word(out.h)]
                var py = Python()
                try:
                    with DeviceWorkReleased():
                        pool_run_mask_m(key, 7, addrs[0], addrs[1], addrs[2], xcnn_size(shape))
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = res
                    _ = fields
                    _ = out
                    _ = host
                    _ = entries
                    raise released_error^
                return out
    var g = xcnn_f32(source, "grad_out", context)
    if host is None and not live:
        return _cnn_float_copy(g, context)
    var shape = xcnn_shape(g)
    var count = xcnn_size(shape)
    var out = xcnn_host_f32(shape, context)
    var entries = xcnn_entries(model, fields, context)
    if live and xcnn_mixed(entries) and xcnn_res_on(res, entries):
        pool_run_check_count(count, xcnn_size(_pool_shape_words(py_item(fields, nk[].k__mask_shape), "_mask_shape", context)))
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_ptr(g), xcnn_res_handle(res, "mask"), xcnn_ptr(out)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_mask_m(key, 2, addrs[0], addrs[1], addrs[2], count)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = g
            _ = out
            _ = entries
            raise released_error^
    else:
        var mask = xcnn_f32(xcnn_dropout_mask(model, context), "mask_", context)
        pool_run_check_count(xcnn_size(xcnn_shape(mask)), count)
        var key = xcnn_ref(entries)
        var addrs: List[Int] = [xcnn_ptr(g), xcnn_ptr(mask), xcnn_ptr(out)]
        var py = Python()
        try:
            with DeviceWorkReleased():
                pool_run_mul(key, addrs[0], addrs[1], addrs[2], count)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = g
            _ = mask
            _ = out
            raise released_error^
        _ = mask
    _ = g
    return out


comptime _ADAPTIVE_MAX_SLOT = "xcnn_adaptive_max_v1"


def _adaptive_max(model: PythonObject, context: PythonObject) raises -> Bool:
    # p3-cnn-sequence-tsa: the class flag is kept per class under the type
    # watcher (`class_record`; an edit of the class or an ancestor misses)
    var cls = py_type(model)
    var mods = NativeModules()
    var kept = class_record(mods, _ADAPTIVE_MAX_SLOT, cls)
    if kept is not None:
        return Bool(py=kept)
    var b = xcnn_builtins()
    var nk = xcnn_keys()
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    var result = False
    for i in range(len(ancestry)):  # driver-loop: native class metadata without descriptors/metaclass hooks
        var namespace = _class_fields(ancestry[i])
        var flag = py_get(namespace, nk[].k__max)
        if flag is not None:
            _pool_scalar(flag, context)
            result = Bool(py=flag)
            break
    class_admit(mods, _ADAPTIVE_MAX_SLOT, cls, PythonObject(result))
    return result


def _adaptive_output(fields: PythonObject, context: PythonObject) raises -> List[Int]:
    # fx-cnn-layers (2026-11-18): the stored pair (`xcnn_adaptive_init`
    # writes an exact tuple of two exact ints) is read directly; anything
    # else takes the general parse (see `_pool_words`).
    var h = 0
    var w = 0
    var stored = xcnn_item(fields, XK_OUTPUT_SIZE)
    if not xcnn_int_pair(stored, h, w):
        var pair = _pool_pair(stored, "output_size", False, context)
        h = Int(py=pair[0])
        w = Int(py=pair[1])
    pool_run_check_output(h, w)
    return [h, w]


def xcnn_adaptive_init(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    xcnn_device_init(model, fields, args[3], context)
    var output = _pool_pair(args[0], "output_size", False, context)
    _cnn_shape_mode(fields, args[1], args[2], context)
    _set(fields, "output_size", output)
    # No learned state: fitted from construction, as the plain pools (lane
    # covn-digest, 2026-12-01; `xcnn_pool_init`).
    _set(fields, "_mojolearn_fitted", PythonObject(True))
    # A constructor run again on a live layer: its inner pool was built for
    # the device it had; the next forward builds one for the device it has.
    if xcnn_get(fields, XK_POOL_CACHE) is not None:
        xcnn_put(fields, XK_POOL_CACHE, PythonObject(None))
    return PythonObject(None)


def xcnn_adaptive_indices(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    var nk = xcnn_keys()
    var host = py_get(fields, nk[].k__idx_host)
    if host is not None:
        return host
    var layer = py_get(fields, nk[].k__layer)
    if layer is not None:
        return _layer_indices(layer, context) if _adaptive_max(model, context) else PythonObject(None)
    return _layer_indices(model, context)


def _adaptive_host_indices(value: PythonObject, shape: List[Int], context: PythonObject) raises -> PythonObject:
    sequential_admit_value(value, context)
    var array = sequential_input(value, context)
    pool_run_check_shape(xcnn_shape(array), shape)
    if not Bool(py=array.dtype.isnative):
        raise Error("TypeError: adaptive pool indices require native byte order")
    var code = Int(py=array.dtype.num)
    if code == 5 and Bool(py=array.flags.c_contiguous):
        return array
    if not Bool(py=array.flags.c_contiguous):
        # Native buffer packing preserves logical C order without ndarray
        # conversion/iteration hooks, including strided caller index arrays.
        var packed = py_call(native_buffer_view(array).tobytes, "C")
        var nk = xcnn_keys()
        array = py_call(py_item(context, nk[].k_ndarray), xcnn_tuple(shape), dtype=array.dtype, buffer=packed)
    var out = xcnn_host_i32(shape, context)
    var src = Int(py=xcnn_addr(array))
    var dst = Int(py=xcnn_addr(out))
    var count = xcnn_size(shape)
    var item = Int(py=array.dtype.itemsize)
    pool_run_cast_indices(code, item, src, dst, count)
    _ = array
    return out


def xcnn_adaptive_backward(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    var saved = xcnn_get(fields, XK_XSHAPE)
    if saved is None:
        raise Error("RuntimeError: adaptive pool backward requires forward first")
    var layer = xcnn_get(fields, XK_LAYER)
    if layer is not None:
        # Native composition: never invoke the Python layer.backward wrapper.
        return _pool_backward2d(layer, source, context)
    var shape = _pool_shape_words(saved, "_xshape", context)
    pool_run_check_adaptive_saved(shape)
    var output = _adaptive_output(fields, context)
    var expected: List[Int] = [shape[0], shape[1], output[0], output[1]]
    var maxed = _adaptive_max(model, context)
    var entries = xcnn_entries(model, fields, context)
    var mixed = xcnn_idn(entries, XCNN_F_ADAPT)
    var tensor = xcnn_is_t(source, context)
    if tensor and mixed and not xcnn_on_dev(entries, source, context):
        return xcnn_wrap(entries, xcnn_adaptive_backward(model, xcnn_host_of(source, context), context), context)
    tensor = tensor and mixed
    var g = source if tensor else xcnn_f32(source, "grad_out", context)
    pool_run_check_shape(xcnn_shape(g), expected)
    var prm = pool_run_adaptive_words(shape, output, maxed, True)
    var out = xcnn_out_new(entries, shape, context) if tensor else xcnn_host_f32(shape, context)
    var handle = PythonObject(0)
    var hbit = 0
    var idx = PythonObject(None)
    if maxed:
        var nk = xcnn_keys()
        # lane XCS: the winners' bit and "idx" slot of the native owner (were `_idx_dev` and `_dev.b is module`)
        var res = xcnn_res_peek(fields)
        if mixed and xcnn_res_bit(res, XR_IDX_LIVE) and xcnn_res_on(res, entries):
            pool_run_check_shape(_pool_shape_words(py_item(fields, nk[].k__idx_shape), "_idx_shape", context), expected)
            handle = PythonObject(xcnn_res_handle(res, "idx"))
            hbit = 4
        else:
            idx = _adaptive_host_indices(xcnn_adaptive_indices(model, context), expected, context)
            handle = xcnn_addr(idx)
    elif not mixed:
        idx = xcnn_host_i32(expected, context)
        handle = xcnn_addr(idx)
    var key = xcnn_ref(entries)
    var addrs: List[Int] = [xcnn_word(g.h) if tensor else xcnn_ptr(g), xcnn_word(out.h) if tensor else xcnn_ptr(out),
                            xcnn_word(handle)]
    var py = Python()
    try:
        with DeviceWorkReleased():
            if mixed:
                pool_run_adaptive_m(key, (3 if tensor else 0) | hbit, addrs[0], addrs[1], addrs[2], prm)
            else:
                pool_run_adaptive(key, addrs[0], addrs[1], addrs[2], prm)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = idx
        _ = g
        raise released_error^
    _ = out
    _ = idx
    _ = g
    return out


# ---------------------------------------------------------------- dispatch

def xcnn_pool_layers(model: PythonObject, operation: Int, name: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if operation == XCNN_OPN_DROPOUT_INIT:
        return xcnn_dropout_init(model, args, context)
    if operation == XCNN_OPN_DROPOUT_TRAIN:
        _set(_fields(model), "training", PythonObject(_pool_bool(args[0], context)))
        return model
    if operation == XCNN_OPN_DROPOUT_MASK_GET:
        return xcnn_dropout_mask(model, context)
    if operation == XCNN_OPN_DROPOUT_MASK_SET:
        var fields = _fields(model)
        _set(fields, "_mask_host", args[0])
        xcnn_res_mark(xcnn_res_peek(fields), XR_MASK_LIVE, False)   # was `_mask_dev = None`
        return PythonObject(None)
    if operation == XCNN_OPN_DROPOUT_BACKWARD:
        return xcnn_dropout_backward(model, args[0], context)
    if operation == XCNN_OPN_ADAPTIVE_INIT:
        return xcnn_adaptive_init(model, args, context)
    if operation == XCNN_OPN_ADAPTIVE_INDICES_GET:
        return xcnn_adaptive_indices(model, context)
    if operation == XCNN_OPN_ADAPTIVE_BACKWARD:
        return xcnn_adaptive_backward(model, xcnn_at(args, 0), context)
    if operation == XCNN_OPN_ADAPTIVE_DEVICE_IO:
        try:
            return PythonObject(xcnn_resident(xcnn_entries(model, _fields(model), context), context))
        except:
            return PythonObject(False)
    if operation == XCNN_OPN_POOL_INIT:
        return xcnn_pool_init(model, args, context)
    if operation == XCNN_OPN_POOL_BACKWARD:
        return xcnn_pool_backward(model, xcnn_at(args, 0), context)
    if operation == XCNN_OPN_POOL_FIT:
        return model
    if operation == XCNN_OPN_POOL_INDICES_GET:
        return _layer_indices(model, context)
    if operation == XCNN_OPN_POOL_INDICES_SET:
        var fields = _fields(model)
        _set(fields, "_idx_host", args[0])
        xcnn_res_mark(xcnn_res_peek(fields), XR_IDX_LIVE, False)   # was `_idx_dev = None`
        return PythonObject(None)
    if operation == XCNN_OPN_POOL_FORWARD:
        return xcnn_pool_forward(model, xcnn_at(args, 0), context)
    if operation == XCNN_OPN_POOL_TRANSFORM:
        return _flat_rows(xcnn_pool_forward(model, xcnn_rows(model, args[0], True, context), context), context)
    if operation == XCNN_OPN_DROPOUT_FORWARD:
        return xcnn_dropout_forward(model, args[0], context)
    if operation == XCNN_OPN_DROPOUT_TRANSFORM:
        return _flat_rows(xcnn_dropout_forward(model, xcnn_rows(model, args[0], False, context), context), context)
    if operation == XCNN_OPN_ADAPTIVE_FORWARD:
        return xcnn_adaptive_forward(model, xcnn_at(args, 0), context)
    if operation == XCNN_OPN_ADAPTIVE_TRANSFORM:
        return _flat_rows(xcnn_adaptive_forward(model, xcnn_rows(model, args[0], False, context), context), context)
    raise Error("RuntimeError: unknown CNN layer operation " + String(py=name))
