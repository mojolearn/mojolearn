# SPDX-License-Identifier: Apache-2.0
"""The public door of the training Generator's draws: UNPACK, RUN, PACK.

UNPACK (this file): the public arguments, the Generator's fields and the
draw route become typed words and one `GeneratorDrawRequest`.
RUN (`core/generator_draw_run.mojo`, no Python): the initializer scalars and
one call of neural primitive operation 6 through the training image's entry
of the Samba table, resolved once per numeric mode for the process.
PACK (this file): the Array the draw wrote, and the dropout key.

The former `neural_rng` Python entry (two Python lists per draw) and the
portable-math scalar entry are not called. A Generator draws on the
installation's training image, or (lane vdf-sched: constructed with an
explicit `device="cpu"` beside a GPU set, bindings/generator_device_unpack.mojo)
on the host training image, the table's vendor-0 entry.

`dropout` / `dropout_backward` given a TrainDeviceArray (lane vdf-tail-d)
read it IN PLACE: operation OPT_NATIVE_NEURAL_RNG_DEV of the array's training
binding's optimizer native table (training/neural_rng_dev_run.mojo), the
result a new TrainDeviceArray of that binding; nothing is downloaded. A
device array with a Generator constructed with device="cpu", or of another
binding than the Generator's numeric mode, is refused here in words.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.p3_guard_records_unpack import guard_row_admitted, guard_row_admit
from std.python._cpython import PyObjectPtr, GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from bindings.py_error_raise import native_error_raise, ERR_RUNTIME, ERR_TYPE, ERR_IMPORT, ERR_OS, ERR_ZERO_DIVISION, ERR_EXCEPTION
from bindings.py_balanced import py_call, py_get, py_setitem, py_type, py_item, py_fields
from bindings.optimizer_keys_unpack import optimizer_keys
from bindings.optimizer_admission_door import opt_value, opt_scalar, opt_exact, opt_numpy
from bindings.py_cpython_table import cpython_table
from bindings.optimizer_device_native_door import device_entries, shape_count, DeviceLayerCall, DeviceOutputLeases
from bindings.training_layers_device_unpack import _dev_fields
from training.optimizer_native_api import OPT_NATIVE_NEURAL_RNG_DEV
from bindings.generator_state_native_unpack import generator_fields
from bindings.generator_state_native_pack import generator_next, generator_construct, generator_snapshot, generator_restore
from bindings.causal_checkpoint_door import checkpoint_array
from bindings.causal_lm_construct_door import _model_f32
from bindings.generation_buffers_door import generation_initialize_binding, generation_array, GENERATION_BOUNDARY
from core.shared_slot import SharedSlot
from bindings.py_optional import py_present
from core.entry_table import EntryRef, entry_ref_unresolved
from core.device_route import device_cpu_fast
from core.samba_entry_table import SambaEntryKey, samba_ref, samba_vendor_word, SAMBA_TABLE_TRAINING
from core.generator_draw_run import (
    GeneratorDrawRequest, generator_draw_run,
    generator_kaiming_uniform_bound, generator_xavier_scale, generator_kaiming_normal_std,
    generator_uniform_span, generator_dropout_scale,
    GENERATOR_UNIFORM, GENERATOR_NORMAL, GENERATOR_DROPOUT, GENERATOR_DROPOUT_BACKWARD,
)


def _generator_shape(shape: PythonObject, context: PythonObject) raises -> PythonObject:
    var bi = _builtins()
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var scalar = Optional[PythonObject]()
    # Row N202: exact types are decided without the index probe and its
    # swallowed exception: an exact tuple or list never has __index__, and an
    # exact int is its own index. Every other object keeps the probe.
    var kind = py_type(shape)
    if kind is bi.int:
        scalar = py_present(shape)
    elif kind is not bi.tuple and kind is not bi.list:
        try:
            scalar = py_present(py_call(context["generator_index"], shape))
        except:
            pass
    var source = Python.tuple(scalar.value()) if Bool(scalar) else py_call(bi.tuple, shape)
    var dims = bi.list()
    # Optional, not a PythonObject read and reassigned in a loop (modular/modular#7546 pattern; runtime-fix-save-forest sweep).
    var count = Optional[PythonObject](PythonObject(1))
    for i in range(len(source)):  # driver-loop: over caller shape metadata
        var d = py_call(bi.int, source[i])
        if Bool(py=d < 1):
            raise Error("Generator: shape must be positive")
        _ = py_call(dims.append, d)
        count = Optional[PythonObject](count.value() * d)
    return Python.tuple(py_call(bi.tuple, dims), count.value())


struct GeneratorDrawBoundary(Defaultable, Movable):
    # The builtins module (a process constant) and the draw route of each
    # numeric mode: the training image's primitive entry in the Samba table
    # (core/samba_entry_table.mojo), resolved at the mode's first draw and
    # held for the process. The table is keyed by (mode, vendor) and each
    # image publishes under its own compiled words, so a held entry IS the
    # vendor and mode admission the door used to repeat by calling the
    # binding's two read-back entries.
    # `host`: the host training image's identical entry (vendor 0), for a
    # Generator constructed with device="cpu" beside a GPU set (lane vdf-sched).
    # `optimizer_context` / `device_class`: the optimizer bridge's context and
    # its TrainDeviceArray class, read at the first dropout of the process and
    # held (lane vdf-tail-d): a host dropout pays one identity compare.
    var builtins: PythonObject
    var optimizer_context: PythonObject
    var device_class: PythonObject
    var fast: EntryRef
    var identical: EntryRef
    var host: EntryRef
    var has_fast: Bool
    var has_identical: Bool
    var has_host: Bool

    def __init__(out self):
        self.builtins = PythonObject(None)
        self.optimizer_context = PythonObject(None)
        self.device_class = PythonObject(None)
        self.fast = entry_ref_unresolved()
        self.identical = entry_ref_unresolved()
        self.host = entry_ref_unresolved()
        self.has_fast = False
        self.has_identical = False
        self.has_host = False


# V4 (lane vdf-sched): the layout gained the host entry. V5 (lane vdf-tail-d):
# the optimizer context and the device array class.
comptime GENERATOR_DRAW_BOUNDARY = SharedSlot[GeneratorDrawBoundary, "MojolearnGeneratorDrawBoundaryV5"]


def _builtins() raises -> PythonObject:
    var g = GENERATOR_DRAW_BOUNDARY.get_or_create_ptr()
    if g[].builtins is None:
        g[].builtins = native_loaded_module("builtins")
    return g[].builtins


def _generator_mode_word(text: String) -> Int:
    if text == "identical":
        return 1
    if text == "fast":
        return 0
    return -1


def _generator_mode(fields: PythonObject, context: PythonObject) raises -> Int:
    """UNPACK: the Generator's numeric mode word (1 identical, 0 fast). A
    Generator without a mode of its own follows the library default, which
    `set_numeric_mode` may change, so that one word is read here."""
    var mode = fields["numeric_mode"]
    if not Bool(py=mode):
        mode = context["generator_backend"]._DEFAULT_MODE
    var text = String(mode)
    var word = _generator_mode_word(text)
    if word < 0:
        # Another spelling (case, surrounding blanks) or an unknown word.
        text = String(mode.strip().lower())
        word = _generator_mode_word(text)
        if word < 0:
            raise Error("Generator: native RNG binding is unavailable for numeric_mode=" + text)
    return word


def _generator_route(fields: PythonObject, context: PythonObject) raises -> EntryRef:
    """UNPACK: the draw route of the Generator's numeric mode; nothing else
    is asked of the process once the mode's route is held."""
    var word = _generator_mode(fields, context)
    var text = String("identical") if word == 1 else String("fast")
    var g = GENERATOR_DRAW_BOUNDARY.get_or_create_ptr()
    # lane vdf-sched: the one field construction stored for device="cpu"
    # beside a GPU set (absent on every other Generator: one dictionary read).
    if py_get(fields, PythonObject("_host_device")) is not None:
        if word != 1:
            device_cpu_fast()
        if g[].has_host:
            return g[].host
        var host = entry_ref_unresolved()
        try:
            host = samba_ref[SAMBA_TABLE_TRAINING](SambaEntryKey(1, 0))
        except problem:
            raise Error("ImportError: Generator device='cpu' needs the CPU identical training image beside the GPU set: "
                        + String(problem))
        g[].host = host
        g[].has_host = True
        return host
    if word == 1 and g[].has_identical:
        return g[].identical
    if word == 0 and g[].has_fast:
        return g[].fast
    # First draw of this mode: the connection record says whether the mode's
    # training image is connected (a reason string or nothing when it is
    # not); the table gives its entry.
    var connected = py_get(context["generator_bindings"], PythonObject(text))
    if connected is None or py_type(connected) is _builtins().str:
        raise Error("Generator: native RNG binding is unavailable for numeric_mode=" + text)
    var selected = context["vendor"]
    var vendor = samba_vendor_word(String("cpu") if selected is None else String(selected))
    if vendor < 0:
        raise Error("ImportError: Generator native RNG vendor or numeric mode differs from the selected route")
    var entry = entry_ref_unresolved()
    try:
        entry = samba_ref[SAMBA_TABLE_TRAINING](SambaEntryKey(word, vendor))
    except problem:
        raise Error("ImportError: Generator native RNG vendor or numeric mode differs from the selected route: "
                    + String(problem))
    if word == 1:
        g[].identical = entry
        g[].has_identical = True
    else:
        g[].fast = entry
        g[].has_fast = True
    return entry


def _generator_f32(value: PythonObject) raises -> Float32:
    return Float32(Float64(py=py_call(_builtins().float, value)))


def _generator_input(value: PythonObject, context: PythonObject) raises -> PythonObject:
    # The shared native packer preserves f32 bytes and converts arbitrary
    # buffer strides/layout into C order without Array or NumPy callbacks.
    var result = _model_f32(value, "Generator input", context["neural"])
    # The former _c32/as_f32_c admission rejects empty inputs before stream
    # consumption. Nonfinite input remains the existing kernel's admission.
    if Int(py=result.size) == 0:
        raise Error("Generator input is empty; at least one element is required")
    return result


def _generator_f64(value: PythonObject) raises -> Float64:
    return Float64(py=py_call(_builtins().float, value))


def _generator_fan(value: PythonObject) raises -> Float64:
    """float(int(value)), by the builtin conversions the public call always
    used (an index-like or numeric fan, any size)."""
    var bi = _builtins()
    return Float64(py=py_call(bi.float, py_call(bi.int, value)))


def _generator_emit(entry: EntryRef, shape: PythonObject, count: PythonObject,
                    kind: Int, offset: PythonObject, seed: PythonObject,
                    stream: PythonObject, a: PythonObject, b: PythonObject,
                    input: PythonObject, context: PythonObject) raises -> PythonObject:
    """The Array of one draw. `offset`, `seed`, `stream`, `a` and `b` are the
    public values (the dropout key's own, or the door's): they become the
    request's words here, and a value the words cannot hold is the draw's
    refusal, as it was the entry's."""
    var bi = _builtins()
    var array_class = context["neural"]["array_class"]
    var target = PythonObject(None)
    var source = input
    var total = Int(py=count)
    if GENERATION_BOUNDARY.get_or_create_ptr()[].array_cls is array_class and total <= 2147483647:
        # One native zero-filled store wrapped directly (no zero bytes object
        # copied into a second store); same class, shape, dtype and strides.
        var dims = List[Int]()
        for i in range(len(shape)):  # small-loop(array shape dimension words)
            dims.append(Int(py=shape[i]))
        target = generation_array(dims, "f")
        if source is None:
            source = generation_array([1], "f")
    else:
        target = checkpoint_array(py_call(bi.bytes, count * PythonObject(4)), shape, "f", array_class)
        if source is None:
            source = checkpoint_array(py_call(bi.bytes, 4), Python.tuple(1), "f", array_class)
    # UNPACK. Python integer primitives preserve the two's-complement
    # low/high split even if a caller edited the public seed field.
    var low = py_call(bi.int, seed.__and__(PythonObject(4294967295)))
    var high = py_call(bi.int, seed.__rshift__(32).__and__(PythonObject(4294967295)))
    var first = py_call(bi.int, offset)
    var which = py_call(bi.int, stream)
    var pa = py_call(bi.float, a)
    var pb = py_call(bi.float, b)
    try:
        var request = GeneratorDrawRequest(
            entry, Int(py=target._addr), Int(py=source._addr), total, Int(py=first),
            Int(py=low), Int(py=high), Int(py=which), kind, Float64(py=pa), Float64(py=pb))
        # RUN, with the GIL released as the former entry ran it.
        with DeviceWorkReleased():
            _ = generator_draw_run(request)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = target
        _ = source
        # The former RNG entry reported its refusals through the base
        # Exception type; preserve that public failure contract.
        raise Error("Exception: " + String(error))
    # Both Arrays are read by address above: keep them past the call.
    _ = source
    _ = target
    return target


def _generator_fresh(owner: PythonObject, fields: PythonObject, shaped: PythonObject, kind: Int,
                     a: Float64, b: Float64, context: PythonObject) raises -> PythonObject:
    """A draw of the next stream with words the door already holds: the
    route refusal precedes stream consumption, allocation and kernel
    failures follow it."""
    var entry = _generator_route(fields, context)
    var seed = fields["seed"]
    var stream = generator_next(owner)
    return _generator_emit(entry, shaped[0], shaped[1], kind, PythonObject(0), seed, stream,
                           PythonObject(a), PythonObject(b), PythonObject(None), context)


def _generator_uniform(owner: PythonObject, fields: PythonObject, shaped: PythonObject,
                       low: Float32, high: Float32, context: PythonObject) raises -> PythonObject:
    var span = generator_uniform_span(low, high)
    return _generator_fresh(owner, fields, shaped, GENERATOR_UNIFORM, Float64(low), Float64(span), context)


def _generator_normal(owner: PythonObject, fields: PythonObject, shaped: PythonObject,
                      mean: Float32, deviation: Float32, context: PythonObject) raises -> PythonObject:
    if not (deviation >= 0):
        raise Error("Generator.normal: std must be >= 0")
    return _generator_fresh(owner, fields, shaped, GENERATOR_NORMAL, Float64(mean), Float64(deviation), context)


def _dropout_key_field(key: PythonObject, name: String, integer: Bool) raises -> PythonObject:
    """One field of a dropout key, refused by name when it is missing or not
    the exact builtin type `dropout` stored (an int, or a float)."""
    var bi = _builtins()
    var value = py_get(key, PythonObject(name))
    if value is None:
        raise Error("ValueError: Generator.dropout_backward: key is missing '" + name + "'; pass the key dropout returned")
    if integer and py_type(value) is not bi.int:
        raise Error("TypeError: Generator.dropout_backward: key['" + name + "'] must be an int")
    if not integer and py_type(value) is not bi.float:
        raise Error("TypeError: Generator.dropout_backward: key['" + name + "'] must be a float")
    return value


def _dropout_key(key: PythonObject) raises -> PythonObject:
    """The key `dropout` returned, checked field by field before any draw."""
    var bi = _builtins()
    if py_type(key) is not bi.dict:
        raise Error("TypeError: Generator.dropout_backward: key must be the dict dropout returned")
    _ = _dropout_key_field(key, "seed", True)
    _ = _dropout_key_field(key, "stream", True)
    _ = _dropout_key_field(key, "p", False)
    _ = _dropout_key_field(key, "scale", False)
    _ = _dropout_key_field(key, "offset", True)
    return key


def _dropout_new_key(fields: PythonObject, stream: PythonObject, probability: Float32, scale: Float32,
                     offset: PythonObject) raises -> PythonObject:
    """The key `dropout` returns, in the order the public call always built it."""
    var bi = _builtins()
    var key = bi.dict()
    py_setitem(key, "seed", fields["seed"])
    py_setitem(key, "stream", stream)
    py_setitem(key, "p", Float64(probability))
    py_setitem(key, "scale", Float64(scale))
    py_setitem(key, "offset", py_call(bi.int, offset))
    return key


def _generator_device_array(value: PythonObject, context: PythonObject) raises -> Bool:
    """True when `value` is exactly a TrainDeviceArray: one identity compare
    against the class held in the boundary slot (read once per process from
    the optimizer bridge's context, `schedule_context` of the Generator context, python/mojolearn/_native_generator_bridge.py)."""
    var g = GENERATOR_DRAW_BOUNDARY.get_or_create_ptr()
    if g[].device_class is None:
        var optimizer_context = context["schedule_context"]
        g[].device_class = py_item(optimizer_context, optimizer_keys()[].k_device_class)
        g[].optimizer_context = optimizer_context
    return py_type(value) is g[].device_class


def _generator_device_operand(value: PythonObject, fields: PythonObject, name: String, where: String,
                              mut shape: List[Int], mut entries: PythonObject) raises -> PythonObject:
    """UNPACK of a TrainDeviceArray input of `dropout` / `dropout_backward`:
    refused with a Generator constructed with device="cpu" (the array lives
    only on the device), its binding's connected entries into `entries`, its
    shape into `shape`; returns the array's fields. No byte moves."""
    if py_get(fields, PythonObject("_host_device")) is not None:
        raise Error("ValueError: mojolearn.Generator." + where + ": " + name + " is a training device array, but "
                    + "this Generator was constructed with device='cpu'; pass " + name + ".to_host(), or construct "
                    + "the Generator with device=None or device='gpu'")
    var g = GENERATOR_DRAW_BOUNDARY.get_or_create_ptr()
    var optimizer_context = g[].optimizer_context
    var nk = optimizer_keys()
    opt_value(value, optimizer_context)
    entries = device_entries(py_item(py_fields(value), nk[].k__b), optimizer_context)
    var array_fields = _dev_fields(value, name, PythonObject("Generator." + where), entries, optimizer_context, shape)
    if shape_count(shape) > 2147483647:
        raise Error("ValueError: mojolearn.Generator." + where + ": " + name + " exceeds the native element index range")
    return array_fields


def _generator_device_binding(fields: PythonObject, entries: PythonObject, where: String,
                              context: PythonObject) raises:
    """The device array's binding is the training binding of the Generator's
    numeric mode (device arrays are identical GPU builds only); refused in
    words otherwise, never drawn on another image."""
    var word = _generator_mode(fields, context)
    var g = GENERATOR_DRAW_BOUNDARY.get_or_create_ptr()
    var bindings = py_item(g[].optimizer_context, optimizer_keys()[].k_bindings)
    var own = py_get(bindings, PythonObject(String("identical") if word == 1 else String("fast")))
    if own is None or own is not entries:
        raise Error("ValueError: mojolearn.Generator." + where + ": the device array belongs to another training "
                    + "binding than this Generator's numeric mode; training device arrays are identical-mode arrays, "
                    + "use a Generator with numeric_mode='identical'")


def _generator_device_run(layer: DeviceLayerCall, counts: List[Int], slots: List[Int], mut ints: List[Int],
                          floats: List[Float64]) raises -> DeviceOutputLeases:
    """The device draw's one RUN (`DeviceLayerCall.run_phased`) with its old refusal words: an allocation failure
    raised as it is (it was `device_allocate`'s, outside the wrap), a RuntimeError as it is, any other refusal of the
    admission or the operation as the base Exception type, as the host draw's. Lane typed-core-L11 FW-OPT2."""
    var phase = 0
    try:
        var outputs = layer.run_phased(counts, slots, List[Int](), ints, floats, phase)
        return outputs^
    except error:
        if phase == 1:
            raise error^
        var message = String(error)
        if message.startswith("RuntimeError:"):
            raise error^
        # The host draw's refusals are the base Exception type; the same here.
        raise Error("Exception: " + message)


def _generator_device_emit(entries: PythonObject, shape: List[Int], array_fields: PythonObject, kind: Int,
                           offset: PythonObject, seed: PythonObject, stream: PythonObject, a: PythonObject,
                           b: PythonObject, input: PythonObject) raises -> PythonObject:
    """RUN on the device: a new TrainDeviceArray of the input's binding,
    written by OPT_NATIVE_NEURAL_RNG_DEV from the input handle in place.
    The words are the host draw's (`_generator_emit`), by the same builtin
    conversions."""
    var bi = _builtins()
    var nk = optimizer_keys()
    var g = GENERATOR_DRAW_BOUNDARY.get_or_create_ptr()
    var count = shape_count(shape)
    var low = py_call(bi.int, seed.__and__(PythonObject(4294967295)))
    var high = py_call(bi.int, seed.__rshift__(32).__and__(PythonObject(4294967295)))
    var first = py_call(bi.int, offset)
    var which = py_call(bi.int, stream)
    var pa = py_call(bi.float, a)
    var pb = py_call(bi.float, b)
    # lane typed-core-L11 wave 6 (FW-OPT2): the result's allocation and OPT_NATIVE_NEURAL_RNG_DEV are one RUN
    # (training/optimizer_device_run.mojo `optimizer_device_layer_run`, through `DeviceLayerCall`) under one GIL
    # release, the result handle written into word 6 by RUN; was `device_allocate` (provider resolution, GIL release,
    # owner publication) before the operation. An allocation failure keeps its own words and the admission's or the
    # operation's refusals are wrapped as before (`run_phased`); the result is published after it under a native
    # lease, then the written count is checked.
    var ints: List[Int] = [count, Int(py=first), Int(py=low), Int(py=high), Int(py=which), kind,
                           -1, Int(py=py_item(array_fields, nk[].k_h))]
    var floats: List[Float64] = [Float64(py=pa), Float64(py=pb)]
    var counts: List[Int] = [count]
    var slots: List[Int] = [6]
    var layer = DeviceLayerCall(entries, OPT_NATIVE_NEURAL_RNG_DEV)
    var outputs = _generator_device_run(layer, counts, slots, ints, floats)
    var written = outputs.result
    var result = layer.publish(outputs, 0, shape, g[].optimizer_context)
    _ = outputs^
    _ = layer^
    # The input array owns the handle the call read: keep it past the call.
    _ = input
    _ = array_fields
    if written != count:
        raise Error("RuntimeError: Generator dropout returned an incomplete output")
    return result


def generator_draw(operation: String, values: PythonObject, context: PythonObject) raises -> PythonObject:
    var bi = _builtins()
    _ = generation_initialize_binding(context["neural"]["generation_classes"])
    var owner = values[0]
    var fields = generator_fields(owner)
    # The initializers: UNPACK converts each public scalar by the builtin
    # conversion it always had, in the same order; the bound or deviation is
    # binary64 in RUN (core/generator_draw_run.mojo); the shape is admitted
    # after it, then the draw.
    if operation == "kaiming_uniform":
        var has_slope = values[3] is not None
        var slope = _generator_f64(values[3]) if has_slope else Float64(0.0)
        var bound = generator_kaiming_uniform_bound(has_slope, slope, _generator_fan(values[2]))
        var shaped = _generator_shape(values[1], context)
        return _generator_uniform(owner, fields, shaped, Float32(-bound), Float32(bound), context)
    if operation == "xavier_uniform" or operation == "xavier_normal":
        var gain = _generator_f64(values[4])
        var fan = Float64(py=py_call(bi.float, py_call(bi.int, values[2]) + py_call(bi.int, values[3])))
        var scale = generator_xavier_scale(operation == "xavier_uniform", gain, fan)
        var shaped = _generator_shape(values[1], context)
        if operation == "xavier_uniform":
            return _generator_uniform(owner, fields, shaped, Float32(-scale), Float32(scale), context)
        return _generator_normal(owner, fields, shaped, Float32(0.0), Float32(scale), context)
    if operation == "kaiming_normal":
        var has_gain = values[3] is not None
        var gain = _generator_f64(values[3]) if has_gain else Float64(0.0)
        var scale = generator_kaiming_normal_std(has_gain, gain, _generator_fan(values[2]))
        var shaped = _generator_shape(values[1], context)
        return _generator_normal(owner, fields, shaped, Float32(0.0), Float32(scale), context)
    if operation == "uniform":
        var shaped = _generator_shape(values[1], context)
        var lo = _generator_f32(values[2])
        var hi = _generator_f32(values[3])
        return _generator_uniform(owner, fields, shaped, lo, hi, context)
    if operation == "normal":
        var shaped = _generator_shape(values[1], context)
        var sd = _generator_f32(values[3])
        if not (sd >= 0):
            raise Error("Generator.normal: std must be >= 0")
        var entry = _generator_route(fields, context)
        var seed = fields["seed"]
        var stream = generator_next(owner)
        # The public normal consumes its stream before converting the mean.
        var mean = _generator_f32(values[2])
        return _generator_emit(entry, shaped[0], shaped[1], GENERATOR_NORMAL, PythonObject(0), seed, stream,
                               PythonObject(Float64(mean)), PythonObject(Float64(sd)), PythonObject(None), context)
    if operation == "dropout":
        var probability = _generator_f32(values[2])
        var scale = generator_dropout_scale(probability)
        var x_value = values[1]
        if _generator_device_array(x_value, context):
            # lane vdf-tail-d: a TrainDeviceArray is read in place; y is a TrainDeviceArray.
            var shape = List[Int]()
            var entries = PythonObject(None)
            var x_fields = _generator_device_operand(x_value, fields, "x", "dropout", shape, entries)
            var dev_stream = generator_next(owner) if values[4] is None else py_call(bi.int, values[4])
            var dev_key = _dropout_new_key(fields, dev_stream, probability, scale, values[3])
            _generator_device_binding(fields, entries, "dropout", context)
            var y = _generator_device_emit(entries, shape, x_fields, GENERATOR_DROPOUT, dev_key["offset"],
                                           dev_key["seed"], dev_stream, dev_key["p"], dev_key["scale"], x_value)
            _ = x_value
            return Python.tuple(y, dev_key)
        var x = _generator_input(x_value, context)
        var stream = generator_next(owner) if values[4] is None else py_call(bi.int, values[4])
        var key = _dropout_new_key(fields, stream, probability, scale, values[3])
        # Dropout consumed above before converting offset or selecting mode.
        var entry = _generator_route(fields, context)
        var result = _generator_emit(entry, x.shape, x.size, GENERATOR_DROPOUT, key["offset"], key["seed"], stream,
                                     key["p"], key["scale"], x, context)
        return Python.tuple(result, key)
    if operation == "dropout_backward":
        var dy_value = values[1]
        if _generator_device_array(dy_value, context):
            # lane vdf-tail-d: a TrainDeviceArray gradient is read in place; dx is a TrainDeviceArray.
            var shape = List[Int]()
            var entries = PythonObject(None)
            var dy_fields = _generator_device_operand(dy_value, fields, "dy", "dropout_backward", shape, entries)
            var dev_key = _dropout_key(values[2])
            _generator_device_binding(fields, entries, "dropout_backward", context)
            var dx = _generator_device_emit(entries, shape, dy_fields, GENERATOR_DROPOUT_BACKWARD, dev_key["offset"],
                                            dev_key["seed"], dev_key["stream"], dev_key["p"], dev_key["scale"],
                                            dy_value)
            _ = dy_value
            return dx
        var dy = _generator_input(dy_value, context)
        var key = _dropout_key(values[2])
        var entry = _generator_route(fields, context)
        return _generator_emit(entry, dy.shape, dy.size, GENERATOR_DROPOUT_BACKWARD, key["offset"], key["seed"],
                               key["stream"], key["p"], key["scale"], dy, context)
    raise Error("Generator: unknown native draw operation " + operation)


def _generator_raise(error: Error) -> PyObjectPtr:
    """The Python exception of a refused Generator operation, by the class word
    the error starts with (cold: the failure path only)."""
    return native_error_raise(error, ERR_RUNTIME | ERR_TYPE | ERR_IMPORT | ERR_OS | ERR_ZERO_DIVISION | ERR_EXCEPTION)


def generator_draw_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        var result = generator_draw(String(args[0]), args[1], args[2])
        return result.steal_data()
    except error:
        return _generator_raise(error)


# ---- The Generator's own state operations (lane p090n-sambarm, 2026-12-01) ----
# `Generator.__init__`, `state_dict`, `load_state_dict` and `next_stream` ran
# through the Samba model dispatcher (bindings/samba_public_native_pack.mojo,
# operations generator_init / _snapshot / _restore / _next) with the Samba
# admission walk. They are the Generator's own door now, beside the draws: the
# same native bodies (bindings/generator_state_native_pack.mojo), the same
# fields and the same bits, one binding call per method. A draw pays nothing
# for it: the state operations are a second C entry, not a branch of the draw.
# The admission keeps what the Samba walk refused for these operations: a
# replaced class descriptor or attribute hook, a subclass, and scalar or
# mapping arguments with Python conversion hooks (the optimizer admission
# rules, bindings/optimizer_admission_door.mojo, over the optimizer context).

# Class-watcher slot of the passed Generator layout guard (one row).
comptime _GENERATOR_GUARD_SLOT = "p3_generator_layout_guard_v1_"


def _generator_admit_owner(owner: PythonObject, context: PythonObject) raises:
    """UNPACK: the Generator class layout row (re-checked only after the class
    or an ancestor changed, bindings/p3_guard_records_unpack.mojo), then the
    exact native class of `owner`, before any field of it is read."""
    var row = context["generator_guard"]
    var cls = row[0]
    var mods = NativeModules()
    if not guard_row_admitted(mods, _GENERATOR_GUARD_SLOT, 0, cls, row):
        if py_call(context["type_mro"], cls) is not row[1]:
            raise Error("TypeError: Generator native owner inheritance has changed")
        var namespace = row[2]
        var pairs = row[3]
        for j in range(len(pairs)):  # driver-loop: over the descriptors the native door reads or writes
            if py_get(namespace, pairs[j][0]) is not pairs[j][1]:
                raise Error("TypeError: Generator native owner layout has a replaced Python descriptor or attribute hook")
        guard_row_admit(mods, _GENERATOR_GUARD_SLOT, 0, cls, row)
    if py_type(owner) is not cls:
        raise Error("TypeError: Generator requires native input types; Python-defined protocols and subclasses are not supported")


def _generator_admit_defaultdict(state: PythonObject, context: PythonObject) raises:
    """UNPACK of an exact `collections.defaultdict` state (dict and OrderedDict
    states take the optimizer admission, `opt_value`). Admitted as the Samba
    admission walk admitted it before the Generator had its own door: the
    default factory is None, a native builtin constructor
    (`native_factories` of the Generator context) or a NumPy scalar type, so a
    missing key never runs a Python callback; keys are exact str and every
    value takes `opt_value`. One identity compare for every other state."""
    var scalars = context["schedule_context"]
    var nk = optimizer_keys()
    var factory = state.default_factory
    if factory is not None and not opt_exact(factory, context["native_factories"]):
        if not (py_type(factory) is _builtins().type and opt_numpy(factory, scalars)):
            raise Error("TypeError: Generator state mapping defaults require native builtin constructors; Python callbacks cannot execute")
    var table = cpython_table()
    var position = List[Int](length=1, fill=0)
    var pair = List[PyObjectPtr](length=2, fill=PyObjectPtr())
    while table[].PyDict_Next(state._obj_ptr, Int(position.unsafe_ptr()),
            Int(pair.unsafe_ptr()), Int(pair.unsafe_ptr() + 1)):  # driver-loop: exact defaultdict state entries
        var key = PythonObject(from_borrowed=pair[0])
        if py_type(key) is not py_item(scalars, nk[].k_scalar_types)[5]:
            raise Error("TypeError: optimizer state requires native string keys")
        opt_value(PythonObject(from_borrowed=pair[1]), scalars, 1)


def generator_state(operation: String, values: PythonObject, context: PythonObject) raises -> PythonObject:
    var bi = _builtins()
    if py_type(values) is not bi.tuple or len(values) < 1:
        raise Error("TypeError: Generator operations require their native argument tuple")
    var owner = values[0]
    _generator_admit_owner(owner, context)
    var scalars = context["schedule_context"]
    if operation == "init":
        # (self, seed, numeric_mode, device): `device` rides fourth (lane vdf-sched)
        if len(values) != 4:
            raise Error("TypeError: Generator operations require their native argument tuple")
        var seed = values[1]
        var mode = values[2]
        var device = values[3]
        opt_scalar(seed, scalars)
        opt_scalar(mode, scalars)
        opt_scalar(device, scalars)
        return generator_construct(owner, seed, mode, device, context)
    if operation == "snapshot":
        return generator_snapshot(owner)
    if operation == "restore":
        if len(values) != 2:
            raise Error("TypeError: Generator operations require their native argument tuple")
        var state = values[1]
        if py_type(state) is context["defaultdict_class"]:
            _generator_admit_defaultdict(state, context)
        else:
            opt_value(state, scalars)
        return generator_restore(owner, state)
    if operation == "next":
        return generator_next(owner)
    raise Error("Generator: unknown native state operation " + operation)


def generator_state_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        var result = generator_state(String(args[0]), args[1], args[2])
        return result.steal_data()
    except error:
        return _generator_raise(error)
