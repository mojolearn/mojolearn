# SPDX-License-Identifier: Apache-2.0
"""UNPACK and PACK of `training.clip_grad_norm_` and `training.accumulate_grads` on `TrainDeviceArray` gradients
(lane vdf-linalg3, 2026-11-24), the convention of `linear_forward` and the RMS / embedding layers
(bindings/training_layers_device_unpack.mojo): every gradient a TrainDeviceArray of the selected binding (mixed host
and device gradients refused in words), the device entry (`clip_dev` / `accumulate_dev`,
training/dev_tensors_layers.mojo) called on their handles. clip_grad_norm_ scales the device arrays in place and
returns the pre-clip total norm as a float; accumulate_grads returns new TrainDeviceArrays in the structure of one
entry. Nothing is downloaded or re-uploaded but the two clip info words. The scalar refusals are the host door's own
(bindings/optimizer_public_door.mojo `door_clip_options`, `door_clip_max_norm`, `door_accumulate_parts`,
`door_accumulate_tokens`). A TrainDeviceArray with device="cpu" is refused before this by the router
(bindings/training_function_device_unpack.mojo).
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_type, py_fields, py_item
from bindings.native_loaded_module_door import native_loaded_module
from bindings.optimizer_device_native_door import device_entries, device_new, shape_count, DeviceLayerCall
from bindings.optimizer_keys_unpack import optimizer_keys
from bindings.optimizer_container_boundary_pack import optimizer_sequence_items, optimizer_pack_list
from bindings.optimizer_public_door import (
    door_ready, door_clip_options, door_clip_max_norm, door_accumulate_parts, door_accumulate_tokens,
)
from bindings.training_layers_device_unpack import _dev_fields
from bindings.optimizer_descriptor_boundary_door import training_optimizer_call
from training.optimizer_native_api import OPT_NATIVE_CLIP_DEV, OPT_NATIVE_ACCUMULATE_DEV, OPT_NATIVE_MLP_SESSIONS_DEV


def _is_sequence(value: PythonObject, b: PythonObject) raises -> Bool:
    var cls = py_type(value)
    return cls is b.list or cls is b.tuple


def grads_device_input(value: PythonObject, nested: Bool, context: PythonObject) raises -> Bool:
    """True when the gradients `value` are TrainDeviceArrays: the value itself, or the first item of a list or tuple
    (`nested`: of the first entry, for accumulate_grads' microbatch list). Identity compares only."""
    var nk = optimizer_keys()
    var cls = py_item(context, nk[].k_device_class)
    var b = native_loaded_module("builtins")
    var first = value
    var depth = 2 if nested else 1
    for _ in range(depth):  # driver-loop: over at most two nesting levels of the argument (not data)
        if py_type(first) is cls:
            return True
        if not _is_sequence(first, b) or len(first) == 0:
            return False
        first = first[0]
    return py_type(first) is cls


def _device_items(value: PythonObject, name: String, where: PythonObject, entries: PythonObject,
                  context: PythonObject, mut handles: List[Int], mut shapes: List[List[Int]]) raises -> Bool:
    """The device arrays of one gradient argument (one array, or a list / tuple of them): their handles and shapes
    appended; True for a single array."""
    var nk = optimizer_keys()
    var b = native_loaded_module("builtins")
    if py_type(value) is py_item(context, nk[].k_device_class):
        var shape = List[Int]()
        var fields = _dev_fields(value, name, where, entries, context, shape)
        handles.append(Int(py=py_item(fields, nk[].k_h)))
        shapes.append(shape^)
        return True
    if not _is_sequence(value, b) or len(value) == 0:
        raise Error("TypeError: mojolearn." + String(py=where) + ": device and host arrays are mixed; pass every "
                    + "float32 array through train_to_device, or none")
    for i in range(len(value)):  # driver-loop: over the caller's gradient tensors (handles, not data)
        var shape = List[Int]()
        var fields = _dev_fields(value[i], name + "[" + String(i) + "]", where, entries, context, shape)
        handles.append(Int(py=py_item(fields, nk[].k_h)))
        shapes.append(shape^)
    return False


def clip_device(values: PythonObject, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    """`clip_grad_norm_(grads, max_norm, norm_type, error_if_nonfinite, **kwargs)` on TrainDeviceArrays: scaled in
    place on the device; returns the pre-clip total norm as a float."""
    door_ready()
    door_clip_options(values[2], values[3], values[4])
    var nk = optimizer_keys()
    var where = PythonObject("clip_grad_norm_")
    var handles = List[Int]()
    var shapes = List[List[Int]]()
    _ = _device_items(values[0], "grads", where, entries, context, handles, shapes)
    var mn = door_clip_max_norm(values[1])
    # lane typed-core-L8 wave 4f: OPT_NATIVE_CLIP_DEV of the optimizer table, GIL released (was the by-name
    # `clip_dev` entry with two Python lists of boxed words, read back by the entry).
    var words = List[Int](capacity=2 * len(handles))
    for k in range(len(handles)):  # driver-loop: over gradient tensors (handles, not data)
        words.append(handles[k])
    for k in range(len(handles)):  # driver-loop: over gradient tensors (float counts, not data)
        words.append(shape_count(shapes[k]))
    var info = List[Float32](length=2, fill=Float32(0.0))
    var floats: List[Float64] = [Float64(py=mn)]
    _ = training_optimizer_call(entries, OPT_NATIVE_CLIP_DEV, [Int(info.unsafe_ptr())], words, floats)
    _ = values
    var total = Float64(info[0])
    _ = info^
    return PythonObject(total)


def accumulate_device(values: PythonObject, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    """`accumulate_grads(microbatch_grads, tokens)` on TrainDeviceArrays: the combined gradient as new
    TrainDeviceArrays in the structure of one entry."""
    door_ready()
    var parts = door_accumulate_parts(values[0], values[1])
    var nk = optimizer_keys()
    var where = PythonObject("accumulate_grads")
    var native = device_entries(py_item(entries, nk[].k_module), context)
    var a = len(parts)
    var handles = List[Int]()
    var shapes = List[List[Int]]()
    var single = _device_items(parts[0], "microbatch_grads[0]", where, entries, context, handles, shapes)
    var j = len(handles)
    for i in range(1, a):  # driver-loop: over microbatches (handles and shapes, not data)
        var more = List[List[Int]]()
        var name = "microbatch_grads[" + String(i) + "]"
        _ = _device_items(parts[i], name, where, entries, context, handles, more)
        var same = len(more) == j
        if same:
            for k in range(j):  # driver-loop: over gradient tensors (shape words)
                var r = len(more[k]) == len(shapes[k])
                if r:
                    for d in range(len(more[k])):  # driver-loop: over one tensor's rank (shape words)
                        r = r and more[k][d] == shapes[k][d]
                same = same and r
        if not same:
            raise Error("ValueError: mojolearn.accumulate_grads: " + name
                        + " does not have the shapes of microbatch_grads[0]")
    var t_tokens = door_accumulate_tokens(values[1])
    # lane typed-core-L8 wave 4f: OPT_NATIVE_ACCUMULATE_DEV of the optimizer table, GIL released (was the by-name
    # `accumulate_dev` entry with three Python lists of boxed words and a params list). Words: [A, tokens, J, J result
    # handles, A x J input handles, J float counts].
    # lane typed-core-L11 wave 6 (FW-OPT2): the J results' allocations and the operation are one RUN
    # (training/optimizer_device_run.mojo `optimizer_device_layer_run`, through `DeviceLayerCall`) under one GIL
    # release; was one provider resolution, GIL release and owner publication per result (`device_allocate`), then
    # the operation's own. The results are published after it, under native leases, in the old order.
    var words = List[Int](capacity=3 + j * (2 + a))
    words.append(a)
    words.append(Int(py=t_tokens))
    words.append(j)
    var counts = List[Int](capacity=j)
    var slots = List[Int](capacity=j)
    for k in range(j):  # driver-loop: over gradient tensors: one result array each (its handle written by RUN)
        slots.append(len(words))
        words.append(-1)
        counts.append(shape_count(shapes[k]))
    for i in range(len(handles)):  # driver-loop: over the A x J input handles (not data)
        words.append(handles[i])
    for k in range(j):  # driver-loop: over gradient tensors (float counts, not data)
        words.append(counts[k])
    var layer = DeviceLayerCall(native, OPT_NATIVE_ACCUMULATE_DEV)
    var outputs = layer.run(counts, slots, List[Int](), words, List[Float64]())
    var results = List[PythonObject](capacity=j)
    for k in range(j):  # driver-loop: over gradient tensors: publish each result array
        results.append(layer.publish(outputs, k, shapes[k], context))
    _ = outputs^
    _ = layer^
    _ = parts^
    if single:
        return results[0]
    return optimizer_pack_list(results)


def mlp_sessions_device(values: PythonObject, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    """`mlp_inference_sessions(inputs, weight1, bias1, weight2, bias2)` on TrainDeviceArrays (lane vdf-linalg3,
    2026-11-24): every session input and weight read in place by the device entry `mlp_sessions_dev`
    (training/dev_tensors_layers.mojo); the logits, (sum of rows, out_width), a new TrainDeviceArray. The host door's
    shape refusals in its words (bindings/training_extra_native_door.mojo `training_mlp_sessions`)."""
    var nk = optimizer_keys()
    var where = PythonObject("mlp_inference_sessions")
    var native = device_entries(py_item(entries, nk[].k_module), context)
    var s1 = List[Int]()
    var t1 = List[Int]()
    var s2 = List[Int]()
    var t2 = List[Int]()
    var w1 = _dev_fields(values[1], "weight1", where, entries, context, s1)
    var b1 = _dev_fields(values[2], "bias1", where, entries, context, t1)
    var w2 = _dev_fields(values[3], "weight2", where, entries, context, s2)
    var b2 = _dev_fields(values[4], "bias2", where, entries, context, t2)
    if len(s1) != 2 or len(s2) != 2:
        raise Error("ValueError: MLP session weights must be matrices")
    var hidden = s1[0]
    var width = s1[1]
    var out_width = s2[0]
    if s2[1] != hidden or len(t1) != 1 or t1[0] != hidden or len(t2) != 1 or t2[0] != out_width:
        raise Error("ValueError: MLP session weight/bias shapes do not agree")
    var handles = List[Int]()
    var shapes = List[List[Int]]()
    _ = _device_items(values[0], "session input", where, entries, context, handles, shapes)
    var total = 0
    for i in range(len(handles)):  # driver-loop: over the caller's sessions (shape words, not data)
        if len(shapes[i]) != 2 or shapes[i][1] != width:
            raise Error("ValueError: MLP sessions require at least one (rows, width) input")
        total += shapes[i][0]
    # Every session empty (the host form accepts that and returns a (0, out_width) array): the entry gets a
    # one-float array to write nothing into, published as a (0, out_width) view that keeps it alive.
    var storage_shape: List[Int] = [max(1, total), out_width]
    # lane typed-core-L8 wave 4f: OPT_NATIVE_MLP_SESSIONS_DEV of the optimizer table, GIL released (was the by-name
    # `mlp_sessions_dev` entry with three Python lists of boxed words). Words: [width, hidden, out width, logits,
    # weight1, bias1, weight2, bias2 handles, S input handles, S row counts].
    # lane typed-core-L11 wave 6 (FW-OPT2): the logits' allocation and the operation are one RUN
    # (training/optimizer_device_run.mojo `optimizer_device_layer_run`, through `DeviceLayerCall`) under one GIL
    # release, the logits handle written into word 3 by RUN; was `device_allocate` (provider resolution, GIL release,
    # owner publication) before the operation. The storage (and the empty view) are published after it, then the
    # written count is checked, as before.
    var words = List[Int](capacity=8 + 2 * len(handles))
    words.append(width)
    words.append(hidden)
    words.append(out_width)
    words.append(-1)
    words.append(Int(py=py_item(w1, nk[].k_h)))
    words.append(Int(py=py_item(b1, nk[].k_h)))
    words.append(Int(py=py_item(w2, nk[].k_h)))
    words.append(Int(py=py_item(b2, nk[].k_h)))
    for i in range(len(handles)):  # driver-loop: over the caller's sessions (handles, not data)
        words.append(handles[i])
    for i in range(len(handles)):  # driver-loop: over the caller's sessions (row counts, not data)
        words.append(shapes[i][0])
    var counts: List[Int] = [shape_count(storage_shape)]
    var slots: List[Int] = [3]
    var layer = DeviceLayerCall(native, OPT_NATIVE_MLP_SESSIONS_DEV)
    var outputs = layer.run(counts, slots, List[Int](), words, List[Float64]())
    var wrote = outputs.result
    var storage = layer.publish(outputs, 0, storage_shape, context)
    _ = outputs^
    _ = layer^
    var output = storage if total > 0 else device_new(
        py_item(entries, nk[].k_module), py_item(py_fields(storage), nk[].k_h), [0, out_width], storage, context)
    if wrote != total * out_width:
        raise Error("RuntimeError: MLP sessions returned an invalid output count")
    _ = values
    return output
