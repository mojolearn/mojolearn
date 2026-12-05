# SPDX-License-Identifier: Apache-2.0
# Public loss preparation, native routing and result ownership; kernels unchanged.
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.optimizer_container_boundary_unpack import OptimizerInputOwners
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_type, py_fields
from bindings.optimizer_admission_door import opt_value, opt_numpy
from bindings.optimizer_public_door import tensor_view, new_array, refuse_kwargs
from bindings.tensor_view import TensorView, base_format
from training.optimizer_input_plan import optimizer_contiguous_address
from bindings.optimizer_device_native_door import device_entries, device_shape, shape_count, device_float32, DeviceLayerCall
from bindings.training_embedding_native_door import embedding_indices, embedding_leaves, embedding_native_call, embedding_int_list
from bindings.training_scalar_native_door import training_scalar_number, training_scalar_float
from bindings.training_loss_options_unpack import loss_truth, loss_reduction
from bindings.native_numpy_metadata_pack import native_numpy_type
from bindings.sequence_dtype_native_door import sequence_dtype_classes, sequence_dtype_instance, sequence_dtype_create
from bindings.optimizer_keys_unpack import optimizer_keys
from bindings.py_balanced import py_item
from bindings.optimizer_descriptor_boundary_door import training_primitive_call, training_optimizer_call, PRIM_CE_LOSS
from training.optimizer_native_api import OPT_NATIVE_CE_LOSS_DEV


def loss_buffer_dtype(value: PythonObject, context: PythonObject) raises:
    if not opt_numpy(py_type(value), context):
        return
    var dtype = value.dtype
    var admitted = sequence_dtype_instance(dtype, sequence_dtype_classes(context))
    for code in ["q", "Q"]:  # driver-loop: native long-long descriptor aliases
        admitted = admitted or py_type(dtype) is py_type(sequence_dtype_create(PythonObject(code), context))
    if not admitted:
        raise Error("TypeError: cross_entropy buffers require builtin native dtype metadata")


def loss_targets(value: PythonObject, device: Bool, context: PythonObject, mut buffer_pins: OptimizerInputOwners) raises -> PythonObject:
    # A flat exact list/tuple of exact ints in int32 range (the usual
    # targets): one native pass to the int32 index Array (lane
    # p3-neural-blocks), instead of the leaf walk, a second leaf scan, an
    # array('q') built through Python and the index cast. Everything else,
    # nested lists included, keeps the path below and its refusals.
    var fast = embedding_int_list(value)
    if fast is not None and len(fast[3]) == 1:
        return fast
    var input = value
    loss_buffer_dtype(value, context)
    var view = TensorView()
    if not tensor_view(value, view, buffer_pins):
        var dimensions = List[Int]()
        var depth = -1
        var leaves = Python.list()
        try:
            embedding_leaves(value, dimensions, 0, depth, leaves, context)
        except error:
            # The host wrapper translated failed Array.from_list to TypeError.
            if not device:
                raise Error("TypeError: cross_entropy targets require an integer array or a list of ints")
            raise error^
        if len(dimensions) != 1:
            if device:
                raise Error("TypeError: cross_entropy targets must be a 1-D integer array")
            raise Error("ValueError: cross_entropy targets must be 1-D class indices")
        var b = native_loaded_module("builtins")
        for i in range(len(leaves)):  # driver-loop: native integer-storage leaf admission
            var cls = py_type(leaves[i])
            var builtin = cls is b.int or cls is b.bool or cls is b.float
            var numpy = opt_numpy(cls, context)
            if not builtin and not numpy:
                raise Error("TypeError: cross_entropy target lists require native numeric leaves")
            if numpy and cls is native_numpy_type("ndarray", context):
                raise Error("TypeError: cross_entropy target lists require native scalar leaves")
        # array('q', ...) preserves integer-only list construction, including
        # NumPy integer scalars, and its old TypeError for floats/overflow.
        var nk = optimizer_keys()
        input = embedding_native_call(py_item(context, nk[].k_buffer_types)[2], Python.tuple("q", leaves), True)
        _ = leaves^
        _ = tensor_view(input, view, buffer_pins)
    var format = base_format(view.fmt)
    var integer = format == "b" or format == "B" or format == "h" or format == "H" or format == "i" or format == "I" or format == "l" or format == "L" or format == "q" or format == "Q" or format == "n" or format == "N"
    if len(view.shape) != 1:
        if device:
            raise Error("TypeError: cross_entropy targets must be a 1-D integer array")
        raise Error("ValueError: cross_entropy targets must be 1-D class indices")
    if not integer:
        raise Error("TypeError: cross_entropy targets require integer class indices, not probabilities")
    return embedding_indices(input, context, buffer_pins)


def training_cross_entropy(values: PythonObject, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    var buffer_pins = OptimizerInputOwners()
    try:
        # 9: the eight arguments and the admitted `device` item (lane vdf-linalg; read by the router)
        if len(values) != 9:
            raise Error("TypeError: invalid cross_entropy argument envelope")
        refuse_kwargs(values[7], "cross_entropy")
        var reduction = loss_reduction(values[3], context)
        # return_grad is admitted and read once per call; the three later reads
        # of the same value repeated the whole native admission walk.
        var want_grad = loss_truth(values[6], context)
        if want_grad and reduction == 0:
            raise Error("NotImplementedError: cross_entropy reduction='none' has no backward")
        var logits = values[0]
        var nk = optimizer_keys()
        var device = py_type(logits) is py_item(context, nk[].k_device_class)
        var native = entries
        var fields = Python.dict()
        var shape = List[Int]()
        var view = TensorView()
        if device:
            opt_value(logits, context)
            native = device_entries(py_item(entries, nk[].k_module), context)
            fields = py_fields(logits)
            if py_item(fields, nk[].k__b) is not py_item(entries, nk[].k_module):
                raise Error("ValueError: cross_entropy device logits must belong to the selected native binding")
            device_float32(fields, "logits", "cross_entropy")
            shape = device_shape(py_item(fields, nk[].k_shape), context)
            if shape_count(shape) != Int(py=py_item(fields, nk[].k_size)):
                raise Error("ValueError: cross_entropy device shape does not match its stored element count")
        else:
            loss_buffer_dtype(logits, context)
            if not tensor_view(logits, view, buffer_pins):
                raise Error("TypeError: cross_entropy logits require a float32 buffer")
            shape = view.shape.copy()
            if len(shape) != 2:
                raise Error("ValueError: cross_entropy logits must be 2-D (N,V)")
            var format = base_format(view.fmt)
            if format == "e":
                raise Error("NotImplementedError: cross_entropy mixed precision is not covered")
            if format != "f" or view.itemsize != 4:
                raise Error("TypeError: cross_entropy logits require native float32")
            if shape_count(shape) == 0:
                raise Error("ValueError: cross_entropy logits must be nonempty")
        if len(shape) != 2:
            raise Error("ValueError: cross_entropy logits must be 2-D (N,V)")
        var rows = shape[0]
        var vocab = shape[1]
        var targets = loss_targets(values[1], device, context, buffer_pins)
        if Int(py=targets[2]) != rows:
            raise Error("ValueError: cross_entropy logits and targets row counts differ")
        var smoothing = PythonObject(None)
        if not device:
            smoothing = training_scalar_float(values[4], nk[].k_cross_entropy, context)
        var loss = new_array([1], "<f4")
        # Row N118 (lane ne3-c-blocks-embedding): the per-row losses are an
        # output only under reduction='none'; for 'sum' and 'mean' no rows-long
        # array is made and the entry gets address 0 (no row download).
        var row_loss = PythonObject(None)
        var row_address = PythonObject(0)
        if reduction == 0:
            row_loss = new_array([rows], "<f4")
            row_address = row_loss._addr
        # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
        # lane typed-core-L11 wave 6 (FW-OPT2): a device gradient is allocated in the operation's RUN below (was
        # `device_allocate` here: provider resolution, GIL release and owner publication before the operation).
        var gradient = Optional[PythonObject]()
        if not device:
            if want_grad:
                gradient = new_array(shape, "<f4")
            else:
                gradient = new_array([1], "<f4")
        var ignored = training_scalar_number(values[2], nk[].k_cross_entropy, context, True)
        var divisor = training_scalar_number(PythonObject(0) if values[5] is None else values[5], nk[].k_cross_entropy, context, True)
        # lane typed-core-L8 wave 4f: the typed tables (the host route PRIM_CE_LOSS of the primitive table, the device
        # route OPT_NATIVE_CE_LOSS_DEV of the optimizer table), GIL released; was the by-name `ce_loss` /
        # `ce_loss_dev` entry, its compiled-type check and a Python list of the seven words (read back by the entry).
        var ints: List[Int] = [rows, vocab, Int(py=ignored), reduction, Int(py=divisor), 1 if want_grad else 0]
        if device:
            smoothing = training_scalar_float(values[4], nk[].k_cross_entropy, context)
        var floats: List[Float64] = [Float64(py=smoothing)]
        var loss_address = Int(py=loss._addr)
        var rows_address = Int(py=row_address)
        var targets_address = Int(py=targets[1])
        var keep = List[List[Float32]]()
        if device and want_grad:
            # lane typed-core-L11 wave 6 (FW-OPT2): the gradient's allocation and OPT_NATIVE_CE_LOSS_DEV are one RUN
            # (training/optimizer_device_run.mojo `optimizer_device_layer_run`, through `DeviceLayerCall`) under one
            # GIL release, the gradient handle written into the output word by RUN; published after it under a
            # native lease.
            var slots: List[Int] = [len(ints)]
            ints.append(-1)
            ints.append(Int(py=py_item(fields, nk[].k_h)))
            var counts: List[Int] = [shape_count(shape)]
            var layer = DeviceLayerCall(native, OPT_NATIVE_CE_LOSS_DEV)
            var outputs = layer.run(counts, slots, [loss_address, rows_address, targets_address], ints, floats)
            gradient = layer.publish(outputs, 0, shape, context)
            _ = outputs^
            _ = layer^
        elif device:
            # no gradient: the output word is the logits' own handle, as before
            ints.append(Int(py=py_item(fields, nk[].k_h)))
            ints.append(Int(py=py_item(fields, nk[].k_h)))
            _ = training_optimizer_call(entries, OPT_NATIVE_CE_LOSS_DEV, [loss_address, rows_address, targets_address],
                                        ints, floats)
        else:
            var address = 0
            try:
                with GILReleased(Python()):
                    address = optimizer_contiguous_address(view, keep)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = row_loss
                _ = targets
                _ = loss
                raise released_error^
            _ = training_primitive_call(entries, PRIM_CE_LOSS,
                                        [loss_address, rows_address, Int(py=gradient.value()._addr), address,
                                         targets_address], ints, floats)
        var result = PythonObject(None)
        if reduction == 0:
            result = row_loss
        else:
            var pointer = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=loss._addr))
            result = PythonObject(Float64(pointer[0]))
        if want_grad:
            result = Python.tuple(result, gradient.value())
        _ = keep^
        _ = targets^
        _ = logits^
        _ = loss^
        _ = row_loss^
        _ = gradient^
        return result
    finally:
        _ = buffer_pins^
