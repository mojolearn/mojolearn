# SPDX-License-Identifier: Apache-2.0
"""Native owner of the existing Sequential model-description interface."""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_loaded_module_door import NativeModules
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_call, py_setitem, py_item, py_type


from bindings.sequential_description_unpack import sequential_fields, sequential_append
from bindings.sequential_description_pack import sequential_add, sequential_compile, sequential_program, sequential_table, sequential_layers, _shape
from bindings.sequential_description_pack import _sequential_add_named  # lane nn-layers-3d
from bindings.sequential_description_unpack import _positive  # lane nn-layers-3d
from bindings.py_balanced import py_fields  # lane nn-layers-3d
from core.device_route import device_mode_word  # lane mode-readback-2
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
    SEQUENTIAL_OPN_LAYER_SPEC,  # lane nn-layers-3d
    SequentialKeys,
)
from bindings.sequential_execution_pack import sequential_predict_seg_labels_dtype  # lane small-fixes-1, fp16-infer-2
from bindings.sequential_execution_pack import sequential_predict_dtype  # lane fp16-infer-2
from bindings.sequential_sliding_window_pack import sequential_sliding_window  # lane nn-3d-infer
from bindings.sequential_step_pack import sequential_step, sequential_step_part, sequential_forward_train  # p090n-step
from bindings.sequential_step_pack import (  # lane p090n-resident
    sequential_session_settle, sequential_settled_field, sequential_assign_field, sequential_settled_state,
)
from autograd.model import STEP_PART_STEP  # lane p090n-resident
from bindings.sequential_language_model_unpack import (  # lane p090n-bytelm
    language_model_plan,
    language_model_input_shape,
    sequential_language_model_layers,
    sequential_language_model_parameters,
    sequential_next_tokens,
    LM_ARG_DEVICE,
    LM_ARG_MODE,
    LM_ARG_PARAMETERS,
)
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


# lane nn-layers-3d (2026-11-29): the arguments of a layer object's construction, as
# python/mojolearn/_x_sequence_layers.py passes them: (class name, kind, in_channels or None, the kind's
# positional arguments, padding_mode, recompute_scale_factor or None)
comptime _LAYER_SPEC_ARGS = 6


def _sequential_layer_spec(mut mods: NativeModules, layer: PythonObject, args: PythonObject,
                           nk: UnsafePointer[SequentialKeys, MutUntrackedOrigin], context: PythonObject) raises:
    """A layer object's construction (Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample): every argument is
    admitted here, by Sequential.add's own body run on a scratch Sequential (so an option the layer does not
    support is refused now, with Sequential.add's words), and the record Sequential.add(layer) reads is written to
    the object (`_sequential_layer`: kind, in_channels, arguments, keywords, rank-chosen, class name, 3-D kind).
    Construction only: no kernel, no data."""
    if len(args) != _LAYER_SPEC_ARGS:
        raise Error("TypeError: a layer object takes its class's arguments")
    var b = native_loaded_module("builtins")
    var name = String(py=args[0])
    var kind = String(py=args[1])
    var supplied = py_call(b.tuple, args[3])
    var mode_arg = args[4]
    if py_type(mode_arg) is not b.str or String(py=mode_arg) != "zeros":
        raise Error(name + ": padding_mode must be 'zeros' (the other padding modes are not supported)")
    var in_channels = PythonObject(None)
    var by_rank = False
    var kind3 = kind
    if kind == "upsample":
        if args[5] is not None and Bool(py=args[5]):
            raise Error(name + ": recompute_scale_factor=True is not supported")
        var size = supplied[0]
        var sequence = Bool(py=py_call(b.isinstance, size, Python.tuple(b.tuple, b.list)))
        var three = sequence and len(size) == 3
        if three or (py_type(supplied[2]) is b.str and String(py=supplied[2]) == "trilinear"):
            kind = "upsample3d"
        elif not sequence:
            # nearest or linear on (C, L) / (C, H, W), the 3-D kind on a (C, D, H, W) input: chosen when added (a
            # size pair or one-element size is 1-D or 2-D only)
            by_rank = True
            kind3 = "upsample3d"
    elif kind != "afno2d":
        # lane fft-3: AFNO2D has no in_channels; its hidden_size is checked against the input's last axis (its
        # channels) when the model is parsed (autograd/nn_afno.mojo nn_afno_shape)
        in_channels = PythonObject(_positive(args[2], "in_channels", 1, context))
    var scratch = py_call(b.object.__new__, py_item(context, nk[].k_sequential_class))
    _sequential_construct(mods, scratch, PythonObject(None), PythonObject(None), PythonObject(None), nk, context)
    _ = _sequential_add_named(mods, scratch, kind, supplied, Python.dict(), b, context)
    if by_rank:
        # the 3-D kind admits the same options a volume will meet (mode nearest; size an integer; one scale)
        var mode_name = String(py_call(b.str, supplied[2]))
        if mode_name == "nearest":
            _ = _sequential_add_named(mods, scratch, kind3, supplied, Python.dict(), b, context)
    py_setitem(py_fields(layer), nk[].k__sequential_layer,
               Python.tuple(PythonObject(kind), in_channels, supplied, Python.dict(), PythonObject(by_rank),
                            PythonObject(name), PythonObject(kind3)))


@always_inline
def _settles(operation: Int) -> Bool:
    """lane p090n-resident: the operations that read or replace the model's parameters or optimizer state, so a
    training session that holds them is settled first (bindings/sequential_step_pack.mojo sequential_session_settle).
    A few Int compares once a call. Checkpoint loading is not one: it is called on the class and makes a new
    model."""
    return (operation == SEQUENTIAL_OPN_FIT or operation == SEQUENTIAL_OPN_PREDICT
            or operation == SEQUENTIAL_OPN_PREDICT_PROBA or operation == SEQUENTIAL_OPN_FORWARD
            or operation == SEQUENTIAL_OPN_TARGETS or operation == SEQUENTIAL_OPN_LOAD_WEIGHTS
            or operation == SEQUENTIAL_OPN_SAVE
            or operation == SEQUENTIAL_OPN_EXPORT_WEIGHTS or operation == SEQUENTIAL_OPN_TO
            or operation == SEQUENTIAL_OPN_PREDICT_SEG_LABELS or operation == SEQUENTIAL_OPN_COMPILE
            or operation == SEQUENTIAL_OPN_ADD or operation == SEQUENTIAL_OPN_APPEND)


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
        if _settles(operation):
            # lane p090n-resident: a training session that holds the parameters and the optimizer buffers writes
            # them into the model's arrays first (one native record lookup when none is held)
            sequential_session_settle(mods, model, context)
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
            # (X, lengths, dtype); lane fp16-infer-2: dtype read once, the body's float32 or float16 instantiation
            result = sequential_predict_dtype(mods, model, args, operation == SEQUENTIAL_OPN_PREDICT_PROBA, context)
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
                var bt = builtin_types()
                var fields = sequential_fields(model)
                var held = py_item(fields, nk[].k_device)
                if not (held is not None and py_type(held) is bt[].t_str and py_type(device) is bt[].t_str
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
            result = sequential_predict_seg_labels_dtype(mods, model, args, context)  # (X, dtype): lane fp16-infer-2
        elif operation == SEQUENTIAL_OPN_LAYER_SPEC:
            # lane nn-layers-3d: a layer object's construction (python/mojolearn/_x_sequence_layers.py), after the
            # last branch, so every other operation's dispatch is unchanged
            _sequential_layer_spec(mods, model, args, nk, context)
        else:
            # lane nn-3d-infer: Sequential.sliding_window_inference (one native predict over the windows) on the
            # no-match path: its name is not in the family's shared operation table (bindings/sequential_keys_unpack.mojo,
            # which 23 bindings compile in), so py_op_code answers -1 and no operation of before pays a test
            # care-review-neural: the no-match name is copied into a String once a call (the post-release wave's
            # branches had converted call[1] up to three times on train_step's path, once a branch)
            var name = String(py=call[1]) if operation == -1 else String()
            if operation == -1 and name == "sliding_window":
                sequential_session_settle(mods, model, context)  # lane p090n-resident
                result = sequential_sliding_window(mods, model, args, context)
            elif operation == -1 and name == "numeric_mode_used":
                # lane mode-readback-2: Sequential.numeric_mode_used(), on the same no-match path (the shared
                # table is unchanged; no operation of before pays a test): the tier word the route's binary
                # reports (`x_sequence_numeric_mode`, the getter the route resolution checked against the
                # selected mode), from the entries `vendor_used` reads. A metadata read.
                var entries = sequential_entries(model, context)
                result = PythonObject(device_mode_word(Int(py=py_call(py_item(entries, nk[].k_x_sequence_numeric_mode)))))
            elif operation == -1:
                # lane p090n-step: train_step, loss_and_grads, apply_gradients and forward (the training-mode
                # forward), on the same no-match path (the shared table is unchanged; no operation of before pays a
                # test): one native call each (bindings/sequential_step_pack.mojo)
                var part = sequential_step_part(name)
                if part >= 0:
                    result = sequential_step(mods, model, args, part, context)
                elif name == "train_steps":
                    # lane p090n-resident: several stacked batches, one native call (bindings/sequential_step_pack.mojo)
                    result = sequential_step(mods, model, args, STEP_PART_STEP, context, True)
                elif name == "settled_field":
                    # lane p090n-resident: a read of params_ or an optimizer buffer (the class's properties)
                    result = sequential_settled_field(mods, model, args, context)
                elif name == "assign_field":
                    result = sequential_assign_field(mods, model, args, context)
                elif name == "settled_state":
                    # lane p090n-resident: the instance dictionary after a settle (pickling, copies, the digests)
                    result = sequential_settled_state(mods, model, context)
                elif name == "forward_train":
                    sequential_session_settle(mods, model, context)  # lane p090n-resident
                    result = sequential_forward_train(mods, model, args, context)
                elif name == "next_tokens":
                    # lane p090n-bytelm: a language model's greedy next token of each row, one native predict
                    sequential_session_settle(mods, model, context)  # lane p090n-resident
                    result = sequential_next_tokens(mods, model, args, context)
                elif name == "language_model":
                    # lane p090n-bytelm: LanguageModel(...) with the Sequential class as `model` (admitted by
                    # sequential_admit's class branch): a new Sequential constructed as Sequential(numeric_mode,
                    # input_shape=(length,), device=) is, the decoder's layers appended, compiled, and, when
                    # given, the registry's parameters copied in (bindings/sequential_language_model_unpack.mojo)
                    var plan = language_model_plan(mods, args, context)
                    var created = py_call(native_loaded_module("builtins").object.__new__, model)
                    _sequential_construct(mods, created, args[LM_ARG_MODE], language_model_input_shape(plan),
                                          args[LM_ARG_DEVICE], nk, context)
                    sequential_language_model_layers(mods, created, plan, context)
                    if args[LM_ARG_PARAMETERS] is not None:
                        sequential_language_model_parameters(mods, created, plan, args[LM_ARG_PARAMETERS], context)
                    result = created
                else:
                    raise Error("Sequential: unknown native operation")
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
        if String(error).startswith("AttributeError:"):
            # lane p090n-resident: a read of a field the model does not have yet (hasattr(model, "params_"))
            return raise_python_exception(error_without_class(error, "AttributeError"), ExceptionType("PyExc_AttributeError"))
        if String(error).startswith("TypeError:"):
            return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
        return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
