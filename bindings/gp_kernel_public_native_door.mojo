# SPDX-License-Identifier: Apache-2.0
# Whole-operation GP kernel metadata owner. Only import-connected, exact kernel
# classes and passive native state are admitted; no kernel method, descriptor,
# numeric protocol, or sequence protocol executes in this traversal.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr
from std.ffi import c_int
from bindings.py_cpython_table import cpython_table
from std.memory import bitcast
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_contains
from bindings.mode_metadata_native_door import _fields, _class_fields
from bindings.native_instance_item_pack import native_instance_item
from bindings.gp_mapping_boundary_unpack import gp_mapping_snapshot, GPFieldUpdates
from bindings.gp_argument_pins_unpack import GPArgumentPins
from gaussian_process.gp_kernel_public_native_run import _kernel_log, GPKernelInput


struct GPKernelSnapshot(Movable):
    var values: List[Float64]
    var lows: List[Float64]
    var highs: List[Float64]
    var owners: List[PythonObject]
    var states: List[PythonObject]

    def __init__(out self) raises:
        self.values = List[Float64]()
        self.lows = List[Float64]()
        self.highs = List[Float64]()
        self.owners = List[PythonObject]()
        self.states = List[PythonObject]()


def _kernel_scalar(value: PythonObject) raises -> Float64:
    var bt = builtin_types()
    var cls = py_type(value)
    if cls is not bt[].t_float and cls is not bt[].t_int and cls is not bt[].t_bool:
        raise Error("TypeError: GP kernel state requires native numeric scalars without Python conversion hooks")
    return Float64(py=value)


def _kernel_sequence(value: PythonObject) raises:
    var b = builtin_types()
    var cls = py_type(value)
    if cls is not b[].t_list and cls is not b[].t_tuple:
        raise Error("TypeError: GP kernel state requires exact lists or tuples without Python sequence hooks")


def _kernel_class_table(kernel: PythonObject, table: PythonObject) raises -> PythonObject:
    var cls = py_type(kernel)
    # Identity comparison precedes keyed lookup: an application metaclass may
    # otherwise execute __hash__ or __eq__ through a table membership test.
    var classes = gp_mapping_snapshot[False](table)
    for i in range(len(classes.keys)):  # driver-loop: fixed import-connected kernel types
        if cls is classes.keys[i]:
            return cls
    raise Error("TypeError: native GP kernels require a connected built-in kernel without Python subclass protocols")


def _kernel_class(kernel: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = gp_keys()
    return _kernel_class_table(kernel, py_item(context, nk[].k_family_gp_kernel_nodes))


def _kernel_state(kernel: PythonObject, mut snapshot: GPKernelSnapshot) raises -> PythonObject:
    for i in range(len(snapshot.owners)):  # driver-loop: one state capture per distinct kernel owner
        if kernel is snapshot.owners[i]:
            return snapshot.states[i]
    var state = _fields(kernel)
    snapshot.owners.append(kernel)
    snapshot.states.append(state)
    return state


def _kernel_read(kernel: PythonObject, fields: PythonObject, name: PythonObject,
                 optional: Bool = False) raises -> PythonObject:
    var b = builtin_types()
    var nk = gp_keys()
    var ancestry = py_call(py_item(b[].t_type.__dict__, nk[].k___mro__).__get__, py_type(kernel))
    for i in range(len(ancestry)):  # driver-loop: reject replaced field descriptors without invoking them
        if py_contains(_class_fields(ancestry[i]), name):
            raise Error("TypeError: native GP kernel state must use instance fields, not class fields or descriptors")
    if optional and not py_contains(fields, name):
        return PythonObject(None)
    return native_instance_item(fields, name)


def _kernel_walk(kernel: PythonObject, context: PythonObject, mut active: List[PythonObject],
                 mut snapshot: GPKernelSnapshot) raises:
    var cls = _kernel_class(kernel, context)
    for i in range(len(active)):  # driver-loop: reject cycles before descending into a composite
        if kernel is active[i]:
            raise Error("ValueError: cyclic GP kernel graph")
    if len(active) >= 512:
        raise Error("ValueError: GP kernel graph exceeds native traversal depth")
    active.append(kernel)
    var fields = _kernel_state(kernel, snapshot)
    var nk = gp_keys()
    var layout = py_item(context, nk[].k_family_gp_kernel_nodes)[cls]
    var how = String(layout[0])
    if how == "pair":
        var left = _kernel_read(kernel, fields, layout[1])
        var right = _kernel_read(kernel, fields, layout[2])
        var op = _kernel_read(kernel, fields, layout[3])
        if py_type(op) is not py_type(PythonObject(0)) or (Int(py=op) != 4 and Int(py=op) != 5):
            raise Error("TypeError: native GP kernel operator must be the sum or product code")
        _kernel_walk(left, context, active, snapshot)
        _kernel_walk(right, context, active, snapshot)
    elif how == "nodes":
        var nodes = _kernel_read(kernel, fields, layout[1])
        _kernel_sequence(nodes)
        for i in range(len(nodes)):  # driver-loop: saved postfix nodes are fixed but must remain passive
            var node = nodes[i]
            _kernel_sequence(node)
            if len(node) != 3 or py_type(node[0]) is not py_type(PythonObject(0)):
                raise Error("TypeError: saved GP kernel nodes require an integer kind, parameter and scale list")
            _ = _kernel_scalar(node[1])
            _kernel_sequence(node[2])
            for j in range(len(node[2])):  # driver-loop: saved scale words
                _ = _kernel_scalar(node[2][j])
    elif how == "leaf":
        var values = List[Float64]()
        if layout[2] is not None:
            var value = _kernel_scalar(_kernel_read(kernel, fields, layout[2]))
            if layout[3] is None:
                values.append(value)
        if layout[3] is not None:
            var scales = _kernel_read(kernel, fields, layout[3])
            _kernel_sequence(scales)
            for i in range(len(scales)):  # driver-loop: one value per isotropic/ARD scale
                values.append(_kernel_scalar(scales[i]))
        var bounds = _kernel_read(kernel, fields, py_item(context, nk[].k_family_gp_kernel_bounds)[cls])
        if py_type(bounds) is py_type(PythonObject("")):
            if String(bounds) != "fixed":
                raise Error("ValueError: GP kernel bounds string must be 'fixed'")
        else:
            _kernel_sequence(bounds)
            if len(bounds) != len(values):
                raise Error("ValueError: GP kernel bounds must match the number of hyperparameters")
            for i in range(len(values)):  # driver-loop: copy each free value and its bound pair once
                var pair = bounds[i]
                _kernel_sequence(pair)
                if len(pair) != 2:
                    raise Error("ValueError: GP kernel bounds require pairs")
                snapshot.values.append(values[i])
                snapshot.lows.append(_kernel_scalar(pair[0]))
                snapshot.highs.append(_kernel_scalar(pair[1]))
    else:
        raise Error("RuntimeError: unknown connected GP kernel layout")
    _ = active.pop()


def gp_kernel_snapshot(kernel: PythonObject, context: PythonObject) raises -> GPKernelSnapshot:
    var snapshot = GPKernelSnapshot()
    var active = List[PythonObject]()
    _kernel_walk(kernel, context, active, snapshot)
    return snapshot^


def gp_admit_kernel(kernel: PythonObject, context: PythonObject) raises:
    # Estimator owners can share the same strict admission. They must keep the
    # GIL/owner references while consuming the admitted state without callbacks.
    var snapshot = gp_kernel_snapshot(kernel, context)
    _ = snapshot^

def gp_kernel_operation(kernel: PythonObject, operation: Int, args: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    if operation == GP_OPN_FAMILY_GP_KERNEL_INITIALIZE:
        var inputs = GPArgumentPins(args)
        return _kernel_construct(kernel, inputs, context)
    if operation == GP_OPN_FAMILY_GP_KERNEL_ADD or operation == GP_OPN_FAMILY_GP_KERNEL_MUL:
        # The constructor below admits both operands with one owner snapshot.
        var nk = gp_keys()
        var combined = py_item(py_item(context, nk[].k_family_gp_classes), nk[].k_combined)
        _kernel_allocation_class(combined)
        var out = native_storage_allocate(combined)
        var op = 4 if operation == GP_OPN_FAMILY_GP_KERNEL_ADD else 5
        # These four pins become the public composition fields; no private
        # Python tuple bridges the two compiled functions.
        var fields: List[PythonObject] = [kernel, args[0], PythonObject(op), PythonObject("+" if op == 4 else "*")]
        var inputs = GPArgumentPins(fields^)
        _ = _kernel_construct(out, inputs, context)
        return out
    var snapshot = gp_kernel_snapshot(kernel, context)
    if operation == GP_OPN_FAMILY_GP_KERNEL_REPR:
        return PythonObject(_kernel_name(kernel, context, snapshot))
    if operation == GP_OPN_FAMILY_GP_KERNEL_N_DIMS:
        return PythonObject(len(snapshot.values))
    var result = Python.list()
    if operation == GP_OPN_FAMILY_GP_KERNEL_THETA:
        var fitted = _kernel_read(kernel, snapshot.states[0], "_theta_fit", True)
        if fitted is not None:
            _kernel_sequence(fitted)
            for i in range(len(fitted)):  # driver-loop: fitted theta copied to a fresh finished result
                _ = py_call(result.append, PythonObject(_kernel_scalar(fitted[i])))
            return result
        for i in range(len(snapshot.values)):  # driver-loop: native logarithm for each free hyperparameter
            _ = py_call(result.append, PythonObject(_kernel_log(snapshot.values[i])))
        return result
    if operation == GP_OPN_FAMILY_GP_KERNEL_BOUNDS:
        for i in range(len(snapshot.lows)):  # driver-loop: native logarithm of each bound pair
            var pair = Python.list()
            _ = py_call(pair.append, PythonObject(_kernel_log(snapshot.lows[i])))
            _ = py_call(pair.append, PythonObject(_kernel_log(snapshot.highs[i])))
            _ = py_call(result.append, pair)
        return result
    raise Error("RuntimeError: unknown GP kernel metadata operation")


# Constructor inputs are captured through the same admitted native buffers used
# elsewhere by the public providers. Their shape, strides and scalar bytes are
# retained for this operation, never through a user's array/float protocol.
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_arrays_door import classical_is_array
from providers.python.array_metadata_pyapi_door import array_slot_once, array_owner_once
from bindings.native_buffer_owner_pack import native_buffer_view, native_storage_allocate
from bindings.native_scalar_decode_unpack import native_scalar_buffer
from bindings.native_numpy_metadata_unpack import native_numpy_dtype
from core.native_scalar_decode import native_scalar_real
from bindings.sequential_admission_door import _one_of
from bindings.native_owner_lifetime_door import native_release_admit, native_release_weakrefs
from bindings.py_balanced import py_get, py_setitem
from bindings.gp_keys_unpack import gp_keys
from bindings.operation_names_gp import (
    GP_OPN_FAMILY_GP_KERNEL_INITIALIZE, GP_OPN_FAMILY_GP_KERNEL_ADD, GP_OPN_FAMILY_GP_KERNEL_MUL,
    GP_OPN_FAMILY_GP_KERNEL_REPR, GP_OPN_FAMILY_GP_KERNEL_N_DIMS, GP_OPN_FAMILY_GP_KERNEL_THETA,
    GP_OPN_FAMILY_GP_KERNEL_BOUNDS)
from bindings.py_balanced import py_item

def _kernel_input(value: PythonObject, context: PythonObject, depth: Int = 0) raises -> GPKernelInput:
    if depth > 64:
        raise Error("TypeError: GP kernel numeric input exceeds native container nesting")
    var result = GPKernelInput()
    var b = builtin_types()
    var cls = py_type(value)
    if cls is b[].t_list or cls is b[].t_tuple:
        result.shape.append(len(value))
        for i in range(len(value)):  # driver-loop: recursively capture ordinary input containers once
            var child = _kernel_input(value[i], context, depth + 1)
            if i == 0:
                for j in range(len(child.shape)):  # driver-loop: first child defines rectangular rank
                    result.shape.append(child.shape[j])
            elif len(child.shape) + 1 != len(result.shape):
                raise Error("ValueError: GP kernel numeric inputs must be rectangular")
            else:
                for j in range(len(child.shape)):  # driver-loop: preserve shape refusals before flattening
                    if child.shape[j] != result.shape[j+1]:
                        raise Error("ValueError: GP kernel numeric inputs must be rectangular")
            for j in range(len(child.values)):  # driver-loop: append captured scalar words in logical order
                result.values.append(child.values[j])
        return result^
    if cls is b[].t_float or cls is b[].t_int or cls is b[].t_bool or cls is b[].t_str or cls is b[].t_bytes or cls is b[].t_bytearray:
        result.values.append(Float64(py=py_call(b[].t_float, value)))
        return result^
    var nk = gp_keys()
    if py_get(context, nk[].k_ndarray) is not None:
        var dtype = native_numpy_dtype(context)
        for code in ["q", "Q", "g", "U", "S"]:  # driver-loop: native long-long/long-double and text scalar aliases
            if cls is py_call(dtype, code).type:
                if code == "U" or code == "S":
                    result.values.append(Float64(py=py_call(b[].t_float, value)))
                else:
                    result.values.append(bitcast[DType.float64](native_scalar_buffer(value).real.float64_bits()))
                return result^
    classical_admit_value(value, context)
    if _one_of(cls, py_item(context, nk[].k_scalar_types)):
        var decoded = native_scalar_buffer(value)
        if decoded.complex:
            raise Error("TypeError: GP kernel input requires real numeric values")
        result.values.append(bitcast[DType.float64](decoded.real.float64_bits()))
        return result^
    var view = PythonObject(None)
    var owner = value
    var shape = Python.tuple()
    var strides = Python.tuple()
    var width = 0
    var code = String()
    var little = True
    var address = 0
    var exported = List[Int](length=10, fill=0)
    var pointer = exported.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    var acquired = False
    ref cpy = Python().cpython()
    # N393 (lane ne3-g-svc-gp-neighbors): the buffer protocol through the one
    # CPython table (bindings/py_cpython_table.mojo), not a dlsym per input.
    var cpt = cpython_table()
    if classical_is_array(value, context):
        shape = array_slot_once(value, "shape", context)
        strides = array_slot_once(value, "strides", context)
        var dtype = array_slot_once(value, "dtype", context)
        var item = array_slot_once(value, "itemsize", context)
        var addr = array_slot_once(value, "_addr", context)
        owner = array_owner_once(value, context)
        if py_type(dtype) is not b[].t_str or py_type(item) is not b[].t_int or py_type(addr) is not b[].t_int:
            raise Error("TypeError: GP kernel Array metadata must use native scalar fields")
        width = Int(py=item)
        address = Int(py=addr)
        var text = String(dtype)
        if text.byte_length() < 3:
            raise Error("TypeError: invalid GP kernel Array dtype")
        var kind = String(text[byte=1:2])
        code = String("i") if kind == "i" else String("I")
        if kind == "f":
            code = "e" if width == 2 else "f" if width == 4 else "d"
        elif kind != "i" and kind != "u":
            raise Error("TypeError: GP kernel Array requires a real numeric dtype")
        little = String(text[byte=0:1]) != ">"
    else:
        view = native_buffer_view(value)
        shape = view.shape
        strides = view.strides
        width = Int(py=view.itemsize)
        code = String(view.format)
        if code.byte_length() > 1:
            var prefix = String(code[byte=0:1])
            if prefix == "@" or prefix == "=" or prefix == "<" or prefix == ">" or prefix == "!":
                little = prefix != ">" and prefix != "!"
                var unprefixed = String(code[byte=1:])
                code = unprefixed^
        if cls is py_get(context, nk[].k_ndarray) and (code == "O" or code.endswith("w") or code.endswith("s")):
            # Read owned scalar references through native indexing; conversion
            # and flattening stay here, without ndarray.tolist/astype callbacks.
            return _kernel_boxed_array(value, shape, context, depth + 1)
        if cpt[].PyObject_GetBuffer(view._obj_ptr, pointer, c_int(0x118)) != 0:
            raise cpy.unsafe_get_error()
        acquired = True
        address = exported[0]
    try:
        if py_type(shape) is not b[].t_tuple or py_type(strides) is not b[].t_tuple or len(shape) != len(strides):
            raise Error("TypeError: GP kernel input requires native shape and stride tuples")
        var count = 1
        # The strides are read once into native words here; the element walk
        # below used to index the Python stride tuple for every axis of every
        # element.
        var steps = List[Int]()
        for i in range(len(shape)):  # driver-loop: one immutable shape/stride snapshot per input buffer
            if py_type(shape[i]) is not b[].t_int or py_type(strides[i]) is not b[].t_int or Int(py=shape[i]) < 0:
                raise Error("TypeError: GP kernel input dimensions must be nonnegative native integers")
            var dimension = Int(py=shape[i])
            if dimension != 0 and count > ((1 << 40) // dimension):
                raise Error("ValueError: GP kernel input is too large")
            count *= dimension
            result.shape.append(dimension)
            steps.append(Int(py=strides[i]))
        if count > 0 and address == 0:
            raise Error("ValueError: GP kernel input has a null buffer address")
        var data = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
        for index in range(count):  # driver-loop: native numeric decoding in logical C order, including negative strides
            var residual = index
            var offset = 0
            for reverse in range(len(result.shape)):  # driver-loop: captured rank metadata, no input callbacks
                var axis = len(result.shape) - reverse - 1
                offset += (residual % result.shape[axis]) * steps[axis]
                residual //= result.shape[axis]
            result.values.append(bitcast[DType.float64](native_scalar_real(data, offset, code, width, little).float64_bits()))
    finally:
        if acquired:
            cpt[].PyBuffer_Release(pointer)
        # Keep the Py_buffer storage alive past the release on every path
        # (ASAP destruction could free it before PyBuffer_Release reads it).
        _ = len(exported)
    _ = owner
    _ = view
    return result^


def _kernel_float_list(values: List[Float64]) raises -> PythonObject:
    var result = Python.list()
    for i in range(len(values)):  # driver-loop: finished native scalar list
        _ = py_call(result.append, PythonObject(values[i]))
    return result


def _kernel_bounds_input(value: PythonObject, count: Int, context: PythonObject) raises -> PythonObject:
    if py_type(value) is py_type(PythonObject("")):
        if String(value) != "fixed":
            raise Error("ValueError: GP kernel bounds must be a pair or 'fixed'")
        return PythonObject("fixed")
    var input = _kernel_input(value, context)
    var broadcast = len(input.shape) == 1 and input.shape[0] == 2
    if not broadcast and not (len(input.shape) == 2 and input.shape[0] == count and input.shape[1] == 2):
        raise Error("ValueError: GP kernel bounds must be a pair or one pair per hyperparameter")
    var result = Python.list()
    for i in range(count):  # driver-loop: expand bounds once for every scalar or ARD parameter
        var offset = 0 if broadcast else 2*i
        var low = input.values[offset]
        var high = input.values[offset+1]
        if not (low - low == 0.0 and high - high == 0.0 and 0.0 < low <= high):
            raise Error("ValueError: every GP kernel bound must be finite and positive with low <= high")
        _ = py_call(result.append, Python.tuple(PythonObject(low), PythonObject(high)))
    return result


def _kernel_release(value: PythonObject, context: PythonObject, mut active: List[PythonObject]) raises:
    var nk = gp_keys()
    var classes = gp_mapping_snapshot[False](py_item(context, nk[].k_family_gp_kernel_nodes))
    var connected = False
    for i in range(len(classes.keys)):  # driver-loop: exact kernel owners need recursive lifecycle admission
        connected = connected or py_type(value) is classes.keys[i]
    if not connected:
        native_release_admit(value, context)
        return
    for i in range(len(active)):  # driver-loop: avoid cycles in retained owner graphs
        if value is active[i]:
            raise Error("TypeError: native kernel replacement cannot release a cyclic owner graph")
    native_release_weakrefs(value, context)
    var ancestry = py_call(py_item(builtin_types()[].t_type.__dict__, nk[].k___mro__).__get__, py_type(value))
    for i in range(len(ancestry)):  # driver-loop: destruction cannot invoke a Python finalizer
        if py_contains(_class_fields(ancestry[i]), nk[].k___del__):
            raise Error("TypeError: native kernel replacement cannot release Python finalizers")
    active.append(value)
    var fields = _fields(value)
    var children = gp_mapping_snapshot[True, False](fields)
    for i in range(len(children.values)):  # driver-loop: every retained field can own a finalizer, not only kernel configuration
        _kernel_release(children.values[i], context, active)
    _ = active.pop()


def _kernel_publish(kernel: PythonObject, updates: GPFieldUpdates, context: PythonObject) raises:
    _ = _kernel_class(kernel, context)
    var fields = _fields(kernel)
    var active = List[PythonObject]()
    for i in range(len(updates.keys)):  # driver-loop: validate all replacement owners before mutating any field
        var previous = _kernel_read(kernel, fields, updates.keys[i], True)
        if previous is not None and previous is not updates.values[i]:
            _kernel_release(previous, context, active)
    for i in range(len(updates.keys)):  # driver-loop: publish already-admitted state through the native dictionary
        py_setitem(fields, updates.keys[i], updates.values[i])


def _kernel_construct(kernel: PythonObject, args: GPArgumentPins,
                      context: PythonObject) raises -> PythonObject:
    classical_connect_numpy(context)
    var cls = _kernel_class(kernel, context)
    var nk = gp_keys()
    var layout = py_item(context, nk[].k_family_gp_kernel_nodes)[cls]
    var how = String(layout[0])
    var updates = GPFieldUpdates()
    if how == "leaf":
        var input = _kernel_input(args[0], context)
        if layout[3] is None:
            if len(input.shape) != 0 or len(input.values) != 1:
                raise Error("TypeError: GP scalar kernel parameter must be a native scalar")
            updates.put(layout[2], PythonObject(input.values[0]))
        else:
            if len(input.values) == 0:
                raise Error("ValueError: GP kernel length_scale is an empty sequence")
            updates.put(layout[3], _kernel_float_list(input.values))
            if layout[2] is not None:
                var nu = _kernel_input(args[2], context)
                if len(nu.shape) != 0 or len(nu.values) != 1:
                    raise Error("TypeError: Matern nu must be a native scalar")
                updates.put(layout[2], PythonObject(nu.values[0]))
        updates.put(py_item(context, nk[].k_family_gp_kernel_bounds)[cls], _kernel_bounds_input(args[1], len(input.values), context))
    elif how == "pair":
        # Shared leaves retain one dictionary capture across both operands.
        var snapshot = GPKernelSnapshot()
        var active = List[PythonObject]()
        _kernel_walk(args[0], context, active, snapshot)
        _kernel_walk(args[1], context, active, snapshot)
        var op = args[2]
        var sym = args[3]
        if py_type(op) is not py_type(PythonObject(0)) or (Int(py=op) != 4 and Int(py=op) != 5) or py_type(sym) is not py_type(PythonObject("")):
            raise Error("TypeError: native GP kernel composition requires sum/product metadata")
        updates.put(PythonObject("a"), args[0])
        updates.put(PythonObject("b"), args[1])
        updates.put(PythonObject("op"), op)
        updates.put(PythonObject("sym"), sym)
    elif how == "nodes":
        var nodes = args[0]
        _kernel_sequence(nodes)
        var saved = Python.list()
        for i in range(len(nodes)):  # driver-loop: copy saved postfix node metadata without invoking an iterator
            var node = nodes[i]
            _kernel_sequence(node)
            if len(node) != 3:
                raise Error("ValueError: a saved GP kernel node requires three entries")
            var kind = _kernel_input(node[0], context)
            var parameter = _kernel_input(node[1], context)
            var scales = _kernel_input(node[2], context)
            if len(kind.shape) != 0 or len(parameter.shape) != 0:
                raise Error("TypeError: saved GP kernel kinds and parameters must be scalars")
            var k = py_call(builtin_types()[].t_int, PythonObject(kind.values[0]))
            _ = py_call(saved.append, Python.tuple(k, PythonObject(parameter.values[0]), _kernel_float_list(scales.values)))
        updates.put(layout[1], saved)
    else:
        raise Error("TypeError: this GP kernel constructor has no native public schema")
    _kernel_publish(kernel, updates, context)
    return PythonObject(None)


def _kernel_name(kernel: PythonObject, context: PythonObject, snapshot: GPKernelSnapshot) raises -> String:
    var cls = _kernel_class(kernel, context)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var captured = Optional[PythonObject]()
    for i in range(len(snapshot.owners)):  # driver-loop: reuse state captured by admission
        if kernel is snapshot.owners[i]:
            captured = snapshot.states[i]
            break
    if not captured:
        raise Error("TypeError: native GP kernel state was not captured by admission")
    var fields = captured.value()
    var nk = gp_keys()
    var layout = py_item(context, nk[].k_family_gp_kernel_nodes)[cls]
    var how = String(layout[0])
    var b = native_loaded_module("builtins")
    if how == "pair":
        var op = Int(py=_kernel_read(kernel, fields, "op"))
        return "(" + _kernel_name(_kernel_read(kernel, fields, "a"), context, snapshot) + (" + " if op == 4 else " * ") + _kernel_name(_kernel_read(kernel, fields, "b"), context, snapshot) + ")"
    if how == "nodes":
        return "_SavedKernel(" + String(len(_kernel_read(kernel, fields, layout[1]))) + " nodes)"
    var code = Int(py=layout[1])
    if code == 0 or code == 1:
        var value = PythonObject(_kernel_scalar(_kernel_read(kernel, fields, layout[2])))
        return ("ConstantKernel(" if code == 0 else "WhiteKernel(") + String(py_call(b.repr, value)) + ")"
    if code == 6 or code == 7:
        # lane chem-graph-4: TanimotoKernel / MinMaxKernel, one scalar and no scales
        var variance = PythonObject(_kernel_scalar(_kernel_read(kernel, fields, layout[2])))
        return ("TanimotoKernel(" if code == 6 else "MinMaxKernel(") + String(py_call(b.repr, variance)) + ")"
    var scales = _kernel_read(kernel, fields, layout[3])
    # Admission established exact list/tuple and exact numeric leaf types.
    var name = ("RBF(" if code == 2 else "Matern(") + String(py_call(b.repr, scales))
    if code == 3:
        name += ", nu=" + String(py_call(b.repr, PythonObject(_kernel_scalar(_kernel_read(kernel, fields, "nu")))))
    return name + ")"


def _kernel_allocation_class(cls: PythonObject) raises:
    var b = builtin_types()
    if py_type(cls) is not b[].t_type:
        raise Error("TypeError: native GP kernel allocation refuses Python metaclass protocols")
    var nk = gp_keys()
    var ancestry = py_call(py_item(b[].t_type.__dict__, nk[].k___mro__).__get__, cls)
    for i in range(len(ancestry)):  # driver-loop: an owned construction failure must not invoke a finalizer
        if py_contains(_class_fields(ancestry[i]), nk[].k___del__):
            raise Error("TypeError: native GP kernel allocation refuses Python finalizers")


struct GPKernelNode(Movable):
    # The exact integer kind remains an UNPACK pin until every node is admitted.
    # Its later Int32 conversion must not overtake a later node's refusal.
    var kind: PythonObject
    var parameter: Float64
    var scales: List[Float64]

    def __init__(out self, kind: PythonObject, parameter: Float64,
                 var scales: List[Float64]):
        self.kind = kind
        self.parameter = parameter
        self.scales = scales^


def _kernel_node_scales(source: PythonObject) raises -> List[Float64]:
    _kernel_sequence(source)
    var result = List[Float64]()
    for i in range(len(source)):  # driver-loop: admitted scale metadata in the finished node
        result.append(_kernel_scalar(source[i]))
    return result^


def _kernel_nodes_walk(kernel: PythonObject, table: PythonObject,
                       mut active: List[PythonObject], mut snapshot: GPKernelSnapshot,
                       mut nodes: List[GPKernelNode]) raises:
    var cls = _kernel_class_table(kernel, table)
    for i in range(len(active)):  # driver-loop: refuse cyclic postfix graph construction
        if kernel is active[i]:
            raise Error("ValueError: cyclic GP kernel graph")
    if len(active) >= 512:
        raise Error("ValueError: GP kernel graph exceeds native traversal depth")
    active.append(kernel)
    var fields = _kernel_state(kernel, snapshot)
    var layout = table[cls]
    var how = String(layout[0])
    if how == "pair":
        var left = _kernel_read(kernel, fields, layout[1])
        var right = _kernel_read(kernel, fields, layout[2])
        var op = _kernel_read(kernel, fields, layout[3])
        if py_type(op) is not py_type(PythonObject(0)) or (Int(py=op) != 4 and Int(py=op) != 5):
            raise Error("TypeError: native GP kernel operator must be the sum or product code")
        _kernel_nodes_walk(left, table, active, snapshot, nodes)
        _kernel_nodes_walk(right, table, active, snapshot, nodes)
        nodes.append(GPKernelNode(op, Float64(0.0), List[Float64]()))
    elif how == "nodes":
        var source = _kernel_read(kernel, fields, layout[1])
        _kernel_sequence(source)
        for i in range(len(source)):  # driver-loop: saved postfix nodes copied without Python conversions
            var node = source[i]
            _kernel_sequence(node)
            if len(node) != 3 or py_type(node[0]) is not py_type(PythonObject(0)):
                raise Error("TypeError: saved GP kernel nodes require an integer kind, parameter and scale list")
            var parameter = _kernel_scalar(node[1])
            var scales = _kernel_node_scales(node[2])
            nodes.append(GPKernelNode(node[0], parameter, scales^))
    elif how == "leaf":
        var parameter = Float64(0.0)
        if layout[2] is not None:
            parameter = _kernel_scalar(_kernel_read(kernel, fields, layout[2]))
        var scales = List[Float64]()
        if layout[3] is not None:
            scales = _kernel_node_scales(_kernel_read(kernel, fields, layout[3]))
        nodes.append(GPKernelNode(layout[1], parameter, scales^))
    else:
        raise Error("RuntimeError: unknown connected GP kernel layout")
    _ = active.pop()


def gp_kernel_native_nodes(kernel: PythonObject, table: PythonObject) raises -> List[GPKernelNode]:
    # UNPACK only: one shared owner capture, a native active stack and native
    # postfix/scalar containers. The import-connected layout table stays pinned.
    var snapshot = GPKernelSnapshot()
    var active = List[PythonObject]()
    var nodes = List[GPKernelNode]()
    _kernel_nodes_walk(kernel, table, active, snapshot, nodes)
    return nodes^


def gp_kernel_nodes(kernel: PythonObject, table: PythonObject) raises -> PythonObject:
    # Archive PACK: materialize the supported saved tuple/list schema only at
    # this serialization boundary, over the same capture used by ordinary GP.
    var captured = gp_kernel_native_nodes(kernel, table)
    var nodes = Python.list()
    for i in range(len(captured)):  # driver-loop: archive records in postfix order
        var scales = Python.list()
        for j in range(len(captured[i].scales)):  # driver-loop: saved scale metadata
            _ = py_call(scales.append, PythonObject(captured[i].scales[j]))
        _ = py_call(nodes.append, Python.tuple(captured[i].kind, PythonObject(captured[i].parameter), scales))
    return nodes


def _kernel_boxed_array(value: PythonObject, shape: PythonObject, context: PythonObject,
                        depth: Int) raises -> GPKernelInput:
    var result = GPKernelInput()
    var count = 1
    for axis in range(len(shape)):  # driver-loop: captured native ndarray shape
        var size = Int(py=shape[axis])
        result.shape.append(size)
        count *= size
    ref cpy = Python().cpython()
    var cpt = cpython_table()  # once per input, outside the element loop (N393)
    for index in range(count):  # driver-loop: scalar storage references, never NumPy numeric conversion
        var residual = index
        var coordinates = List[Int](length=len(result.shape), fill=0)
        for reverse in range(len(result.shape)):  # driver-loop: logical row-major index from captured extents
            var axis = len(result.shape) - reverse - 1
            coordinates[axis] = residual % result.shape[axis]
            residual //= result.shape[axis]
        var words = Python.list()
        for axis in range(len(coordinates)):  # driver-loop: native scalar index tuple
            _ = py_call(words.append, PythonObject(coordinates[axis]))
        var key = py_call(py_type(Python.tuple()), words)
        var raw = cpt[].PyObject_GetItem(value._obj_ptr, key._obj_ptr)
        if not raw:
            raise cpy.unsafe_get_error()
        var item = PythonObject(from_owned=raw)
        var child = _kernel_input(item, context, depth)
        if len(result.shape) == 0:
            return child^
        for scalar in child.values:  # driver-loop: admitted native scalar words only
            result.values.append(scalar)
    return result^
