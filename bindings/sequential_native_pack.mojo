# SPDX-License-Identifier: Apache-2.0
"""Native owner of the existing Sequential model-description interface."""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_loaded_module_door import NativeModules
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_call, py_setitem, py_item, py_type


from bindings.sequential_description_unpack import sequential_fields, sequential_append
from bindings.sequential_description_pack import sequential_add, sequential_compile, sequential_program, sequential_table, sequential_layers, _shape
from bindings.sequential_execution_pack import sequential_entries, sequential_fit, sequential_forward, sequential_predict, sequential_targets
from bindings.sequential_weights_pack import sequential_load_weights, sequential_export_weights
from bindings.torch_to_unpack import torch_to_device
from bindings.py_model_records import bump_model_generation
from bindings.sequential_checkpoint_door import sequential_save, sequential_load_checkpoint
from providers.python.autograd_program_arrays_pyapi_door import initialize_program_arrays
from bindings.sequential_admission_door import sequential_admit
from bindings.sequential_route_door import sequential_device_admit, sequential_route_clear
from bindings.py_keys import py_op_code
from bindings.sequential_keys_unpack import (
    sequential_keys,
    SEQUENTIAL_OPN_ADD,
    SEQUENTIAL_OPN_APPEND,
    SEQUENTIAL_OPN_COMPILE,
    SEQUENTIAL_OPN_CONSTRUCT,
    SEQUENTIAL_OPN_FIT,
    SEQUENTIAL_OPN_FORWARD,
    SEQUENTIAL_OPN_INITIALIZE,
    SEQUENTIAL_OPN_LAYERS,
    SEQUENTIAL_OPN_LOAD_CHECKPOINT,
    SEQUENTIAL_OPN_VENDOR_USED,
    SEQUENTIAL_OPN_EXPORT_WEIGHTS,
    SEQUENTIAL_OPN_TO,
    SEQUENTIAL_OPN_LOAD_WEIGHTS,
    SEQUENTIAL_OPN_PREDICT,
    SEQUENTIAL_OPN_PREDICT_PROBA,
    SEQUENTIAL_OPN_PROGRAM,
    SEQUENTIAL_OPN_SAVE,
    SEQUENTIAL_OPN_TABLE,
    SEQUENTIAL_OPN_TARGETS,
    SEQUENTIAL_OPN_UNET,
    SEQUENTIAL_OPN_PREDICT_SEG_LABELS,  # lane small-fixes-1
    SequentialKeys,
)
from bindings.sequential_execution_pack import sequential_predict_seg_labels  # lane small-fixes-1
from bindings.sequential_sliding_window_pack import sequential_sliding_window  # lane nn-3d-infer
from bindings.sequential_unet_unpack import (  # lane nn-unet-2
    unet_plan,
    unet_input_shape,
    sequential_unet_layers,
    UNET_ARG_DEVICE,
    UNET_ARG_MODE,
)


@always_inline
def _sequential_construct(mut mods: NativeModules, model: PythonObject, numeric_mode: PythonObject,
                          input_shape: PythonObject, device: PythonObject,
                          nk: UnsafePointer[SequentialKeys, MutUntrackedOrigin], context: PythonObject) raises:
    """`Sequential(numeric_mode, input_shape=, device=)` on `model`: the CONSTRUCT operation's body, moved here
    unchanged (lane nn-unet-2) so UNet's constructor runs the same one."""
    var b = native_loaded_module("builtins")
    var fields = sequential_fields(model)
    # `device` is checked where it is given, before any field changes
    # (bindings/sequential_route_door.mojo); the default None reads nothing.
    sequential_device_admit(device, context)
    sequential_route_clear(model)
    py_setitem(fields, nk[].k_numeric_mode, numeric_mode)
    py_setitem(fields, nk[].k_device, device)
    py_setitem(fields, nk[].k_input_shape, PythonObject(None) if input_shape is None else py_call(b.tuple, _shape(mods, input_shape, "input_shape", False, context)))
    py_setitem(fields, nk[].k__layers, Python.list())
    py_setitem(fields, nk[].k__options, PythonObject(None))


def sequential_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    var mods = NativeModules()
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        # One lookup with the caller's own str (bindings/py_keys.mojo): the
        # former door copied the name into a String and compared it against
        # up to 16 names here and again in the admission.
        var nk = sequential_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        sequential_admit(mods, model, operation, args, context)
        var result = PythonObject(None)
        if operation == SEQUENTIAL_OPN_INITIALIZE:
            initialize_program_arrays()
        elif operation == SEQUENTIAL_OPN_CONSTRUCT:
            _sequential_construct(mods, model, args[0], args[1], args[2], nk, context)
        elif operation == SEQUENTIAL_OPN_ADD:
            result = sequential_add(mods, model, args[0], args[1], args[2], context)
        elif operation == SEQUENTIAL_OPN_APPEND:
            sequential_append(mods, model, args[0], args[1], args[2], args[3], args[4])
        elif operation == SEQUENTIAL_OPN_COMPILE:
            result = sequential_compile(mods, model, args, context)
        elif operation == SEQUENTIAL_OPN_LAYERS:
            result = sequential_layers(model, context)
        elif operation == SEQUENTIAL_OPN_PROGRAM:
            result = sequential_program(mods, model, args[0], args[1])
        elif operation == SEQUENTIAL_OPN_TABLE:
            result = sequential_table(model)
        elif operation == SEQUENTIAL_OPN_FIT:
            result = sequential_fit(mods, model, args, context)
        elif operation == SEQUENTIAL_OPN_PREDICT or operation == SEQUENTIAL_OPN_PREDICT_PROBA:
            result = sequential_predict(mods, model, args[0], operation == SEQUENTIAL_OPN_PREDICT_PROBA, context,
                                        args[1] if len(args) > 1 else PythonObject(None))
        elif operation == SEQUENTIAL_OPN_FORWARD:
            result = sequential_forward(mods, model, args[0], Int(py=args[1]), args[2], sequential_entries(model, context), context)
        elif operation == SEQUENTIAL_OPN_TARGETS:
            result = sequential_targets(mods, model, args[0], Int(py=args[1]), Int(py=args[2]), String(args[3]), sequential_entries(model, context), context)
        elif operation == SEQUENTIAL_OPN_LOAD_WEIGHTS:
            result = sequential_load_weights(mods, model, args, context)
        elif operation == SEQUENTIAL_OPN_SAVE:
            result = sequential_save(mods, model, args[0], Bool(py=args[1]), context)
        elif operation == SEQUENTIAL_OPN_LOAD_CHECKPOINT:
            result = sequential_load_checkpoint(mods, model, args[0], args[1], args[2], context)
        elif operation == SEQUENTIAL_OPN_VENDOR_USED:
            # The vendor word the route's binary answered and the route
            # resolution checked against the selected device
            # (bindings/sequential_route_door.mojo): 'cpu' for a
            # `device="cpu"` model, this installation's vendor otherwise.
            # A metadata read: resolves the route like any first operation.
            result = py_item(sequential_entries(model, context), nk[].k__sequential_checked_vendor)
        elif operation == SEQUENTIAL_OPN_EXPORT_WEIGHTS:
            # args[0]: 0 state_dict, 1 parameters, 2 named_parameters
            result = sequential_export_weights(mods, model, Int(py=args[0]), context)
        elif operation == SEQUENTIAL_OPN_TO:
            # `to(device, dtype)`: the arguments admitted by the shared UNPACK
            # (bindings/torch_to_unpack.mojo), the device word by the one
            # device rule, as the constructor admits it. params_ is a host
            # array on every route, so only the route is forgotten: the next
            # operation resolves it on the new device (as `__init__` does).
            var device = torch_to_device(mods, args[0], args[1], "Sequential")
            result = model
            if device is not None:
                var b = native_loaded_module("builtins")
                var fields = sequential_fields(model)
                var held = py_item(fields, nk[].k_device)
                if not (held is not None and py_type(held) is b.str and py_type(device) is b.str
                        and String(held) == String(device)):
                    sequential_device_admit(device, context)
                    _ = bump_model_generation(model)
                    sequential_route_clear(model)
                    py_setitem(fields, nk[].k_device, device)
        elif operation == SEQUENTIAL_OPN_UNET:
            # lane nn-unet-2: UNet(...) with the Sequential class as `model` (sequential_admit admits it): its
            # arguments are admitted, a new Sequential is constructed as Sequential(numeric_mode,
            # input_shape=(in_channels, height, width), device=) is, and the U-Net's layers are appended to it.
            # The last branch, so every other operation's dispatch is unchanged.
            var plan = unet_plan(mods, args, context)
            var created = py_call(native_loaded_module("builtins").object.__new__, model)
            _sequential_construct(mods, created, args[UNET_ARG_MODE], unet_input_shape(plan), args[UNET_ARG_DEVICE],
                                  nk, context)
            sequential_unet_layers(mods, created, plan, context)
            result = created
        elif operation == SEQUENTIAL_OPN_PREDICT_SEG_LABELS:
            # lane small-fixes-1: medimage.predict_labels (Sequential._predict_labels), one native predict that
            # returns the per-pixel labels. After the last branch, so every other operation's dispatch is unchanged.
            result = sequential_predict_seg_labels(mods, model, args[0], context)
        else:
            # lane nn-3d-infer: Sequential.sliding_window_inference (one native predict over the windows) on the
            # no-match path: its name is not in the family's shared operation table (bindings/sequential_keys_unpack.mojo,
            # which 23 bindings compile in), so py_op_code answers -1 and no operation of before pays a test
            if operation == -1 and String(py=call[1]) == "sliding_window":
                result = sequential_sliding_window(mods, model, args, context)
            else:
                raise Error("Sequential: unknown native operation")
        return result.steal_data()
    except error:
        if String(error).startswith("FileNotFoundError:"):
            return raise_python_exception(error_without_class(error, "FileNotFoundError"), ExceptionType("PyExc_FileNotFoundError"))
        if String(error).startswith("RuntimeError:"):
            return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
        if String(error).startswith("ImportError:"):
            return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
        if String(error).startswith("TypeError:"):
            return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
        return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
