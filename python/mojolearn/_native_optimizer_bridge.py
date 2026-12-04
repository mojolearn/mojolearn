# SPDX-License-Identifier: Apache-2.0
"""Import-time connection of optimizer native ABI entries and admitted types."""


# glue: the TrainDeviceArray layer entries the device doors read by name
# (bindings/training_layers_device_unpack.mojo `_dev_entry`,
# bindings/training_grads_device_unpack.mojo), exported only by identical GPU
# images (IDN_TRAIN_DEV_TENSORS, bindings/_mojolearn_training.mojo). They were
# exported but never connected here, so every device call refused "this build
# has no native device entry for this training layer" (9 fn-training-* and
# training-param-groups-device lanes, L40S smoke of main 3cd641b37e; lane gs-fix).
_DEVICE_LAYER_ENTRIES = ("rms_norm_forward_dev", "rms_norm_backward_dev", "embedding_forward_dev",
                         "embedding_backward_dev", "chunked_lm_head_dev", "clip_dev", "accumulate_dev",
                         "mlp_sessions_dev")


def _training_cpu_cells(_backend, entries, optional_entries):
    """The host training image's entries, the same table form as one mode's
    `bindings[mode]` cells, or the refusal text a device="cpu" call raises."""
    # glue: one host-image load and its fixed entry names, at the first device="cpu" admission
    from types import BuiltinFunctionType
    try:
        binding = _backend.load_host_module("_mojolearn_training_host")
        cells = {}
        for name in entries:  # glue: retain compiled symbols of the CPU image, no runtime backend selection
            entry = getattr(binding, name, None)
            if entry is None:
                if name in optional_entries:
                    continue
                raise ImportError(f"the CPU training image has no {name}")
            if not isinstance(entry, BuiltinFunctionType):
                raise TypeError(f"optimizer requires compiled {name}")
            cells[name] = entry
        cells["module"] = binding
        return cells
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, OSError) as error:
        return type(error).__name__ + ": " + str(error)


def connect(training):
    # glue: connect fixed ABI symbols and native type/descriptor identities once
    import array
    from collections import OrderedDict
    import mmap
    import sys
    from types import BuiltinFunctionType, MethodType, ModuleType
    from . import _backend, _buffer, _numeric_profile
    from ._native_host_owner import _binding
    from ._array import Array
    from ._native_classical_bridge import _numpy_free_context
    from ._native_classical_warnings import connect_warnings
    owners = (training.SGD, training.Adam, training.AdamW)
    schedules = (training.ConstantLR, training.WarmupLinearLR, training.WarmupCosineLR)
    guarded = (Array, training._Optimizer, training._Schedule, training._LrTable,
               training.TrainDeviceArray) + owners + schedules
    names = tuple(Array.__slots__) + ("__getattribute__", "__getattr__", "__setattr__", "__dict__")
    guards = tuple((cls, cls.__mro__, vars(cls), tuple((name, vars(cls).get(name)) for name in names))  # glue: connect fixed native descriptor identities at import
                   for cls in guarded)  # glue: snapshot native record and array layouts
    bindings = {}
    metadata_bindings = {}
    # neural_primitives_api_v1: the host layer doors' typed table (lane typed-core-L8 wave 4e; both images export it)
    # ce_loss / ce_loss_dev: no longer retained (lane typed-core-L8 wave 4f: cross_entropy calls PRIM_CE_LOSS and
    # OPT_NATIVE_CE_LOSS_DEV of the typed tables)
    entries = ("optimizer_native_api_v1", "neural_primitives_api_v1", "training_numeric_mode",
               "linear_forward_dev", "linear_backward_dev",
               "chunked_lm_head_v2_loss", "chunked_lm_head_v2_train", "mlp_sessions_rows", "mlp_sessions",
               "residual_dropout", "residual_dropout_backward") + _DEVICE_LAYER_ENTRIES
    optional_entries = ("linear_forward_dev", "linear_backward_dev", "chunked_lm_head_v2_loss",
                        "chunked_lm_head_v2_train", "mlp_sessions_rows", "mlp_sessions", "residual_dropout",
                        "residual_dropout_backward") + _DEVICE_LAYER_ENTRIES
    for mode in ("identical", "fast"):  # glue: connect every supported numeric-mode ABI at import
        try:
            binding = _backend.binding("_mojolearn_training", mode)
            # glue: metadata is available independently of optional training
            # kernels; retain its actual compiled entries once at import.
            try:
                # glue: the image's native table factory; its tier and vendor are read through the table
                # (bindings/training_metadata_native_pack.mojo), not through per-read Python entries
                metadata_entries = tuple(getattr(binding, name) for name in ("optimizer_native_api_v1",))  # glue: fixed compiled metadata export
                if any(type(entry) is not BuiltinFunctionType for entry in metadata_entries):  # glue: admit only native metadata entry points
                    raise TypeError("training metadata requires compiled native entries")
                metadata_bindings[mode] = metadata_entries
            except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError) as error:
                metadata_bindings[mode] = type(error).__name__ + ": " + str(error)
            cells = {}
            for name in entries:  # glue: retain compiled symbols, no runtime backend selection
                try:
                    entry = getattr(binding, name)
                except (ImportError, AttributeError, NotImplementedError):
                    if name in optional_entries:
                        continue
                    raise
                if not isinstance(entry, BuiltinFunctionType):
                    raise TypeError(f"optimizer requires compiled {name}")
                cells[name] = entry
            cells["module"] = binding
            try:  # glue: mlp_inference_sessions runs the x_sequence binding's small-MLP program (op SESSIONS)
                program = getattr(_backend.binding("_mojolearn_x_sequence", mode), "small_mlp_program")
                if isinstance(program, BuiltinFunctionType):
                    cells["small_mlp_program"] = program
            except (ImportError, AttributeError, ValueError, RuntimeError, NotImplementedError):
                pass  # glue: refused by name at the call (training_extra_native._entry)
            bindings[mode] = cells
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError) as error:
            bindings[mode] = type(error).__name__ + ": " + str(error)
            if mode not in metadata_bindings:
                metadata_bindings[mode] = bindings[mode]
    _numeric_profile.default_profile("training")  # glue: initialize the package's numeric-profile connection
    _backend.default_mode()  # glue: initialize metadata's shared default before public native calls
    input_context = _numpy_free_context()
    input_context["native_module_type"] = ModuleType
    context = {
        "owners": owners, "schedules": schedules, "device_class": training.TrainDeviceArray,
        "array_class": Array, "array_type": array.array,
        "buffer_types": (bytes, bytearray, array.array, mmap.mmap), "mapping_types": (dict, OrderedDict),
        # Fixed native identities; mutable builtins names cannot admit hooks.
        "container_types": (list, tuple, dict, set, frozenset, memoryview),
        "scalar_types": (type(None), bool, int, float, complex, str, bytes),
        "module_type": ModuleType, "modules": sys.modules,
        "type_flags": vars(type)["__flags__"].__get__, "type_mro": vars(type)["__mro__"].__get__,
        "type_name": vars(type)["__name__"].__get__,
        "numpy_names": ("ndarray", "bool_", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "longlong", "ulonglong", "float16", "float32", "float64", "longdouble"),
        "guards": guards, "bindings": bindings,
        "training_metadata_bindings": metadata_bindings,
        "training_metadata_types": (str, int, BuiltinFunctionType, tuple),
        "training_metadata_strip": str.strip, "training_metadata_lower": str.lower,
        "backend": vars(_backend), "profile_defaults": _numeric_profile._defaults,
        "profiles": _numeric_profile.PROFILES, "input_context": input_context,
        "array_getters": {name: vars(Array)[name].__get__ for name in Array.__slots__},  # glue: retain fixed native Array slot descriptors at import
    }
    # `device=` of the training functions (lane vdf-linalg; bindings/training_function_device_unpack.mojo):
    # the shared UNPACK reads the installation record here, and an explicit device="cpu" beside a GPU set
    # runs the host training image's entries, connected at the first device="cpu" admission of the process
    # (`cpu_load_later`), never at import and never per call.
    context["backend_fields"] = vars(_backend)
    if _backend._CPU_ONLY is None:
        from ._native_family_bridge import cpu_load_later

        def _connect_training_cpu():
            # glue: lazy connection of the CPU identical training image's entries, once per process
            context["training_bindings_cpu"] = _training_cpu_cells(_backend, entries, optional_entries)
        cpu_load_later(context, _connect_training_cpu)
    context["embedding_index_cast"] = _buffer._native("cast_elements")  # glue: retain the existing buffer conversion ABI at import
    if not isinstance(context["embedding_index_cast"], BuiltinFunctionType):
        raise TypeError("embedding requires compiled cast_elements")
    context["training_scalar_warnings"] = connect_warnings()
    context["training_scalar_locations"] = {
        name: (getattr(training, name).__code__.co_filename,
               max(line for _, _, line in getattr(training, name).__code__.co_lines() if line is not None),  # glue: retain fixed wrapper source metadata at import
               training.__name__)
        for name in ("rms_norm_forward", "rms_norm_backward", "embedding_backward", "cross_entropy")  # glue: retain public scalar-option warning locations at import
    }
    module = _binding()._module
    native = module.optimizer_native
    if not isinstance(native, BuiltinFunctionType):
        raise TypeError("optimizer requires compiled optimizer_native")
    finalizer = module.optimizer_device_finalize
    descriptor = module.classical_attribute_descriptor
    if not isinstance(finalizer, BuiltinFunctionType) or not isinstance(descriptor, BuiltinFunctionType):
        raise TypeError("training device ownership requires compiled finalizer descriptors")
    context["device_finalizer_types"] = (dict, int, BuiltinFunctionType, str, list)
    context["device_fields_getter"] = vars(training.TrainDeviceArray)["__dict__"].__get__
    training.TrainDeviceArray.__del__ = descriptor(MethodType(finalizer, context))
    optimizer_finalizer = module.optimizer_finalize_descriptor
    if not isinstance(optimizer_finalizer, BuiltinFunctionType):
        raise TypeError("optimizer ownership requires a compiled finalizer descriptor")
    training._Optimizer.__del__ = descriptor(MethodType(optimizer_finalizer, context))
    context["device_finalizer_descriptor"] = vars(training.TrainDeviceArray)["__del__"]
    # The linalg and decomposition doors read a TrainDeviceArray argument in place
    # (lane vdf-linalg4): the class and this owner context, published once into the
    # family context at import, so each of their calls tests an argument with one
    # identity compare and allocates results through this owner.
    from ._native_family_bridge import tables as _family_tables
    _family_tables(family_train_device=(training.TrainDeviceArray, context))
    # and into the decomposition kit contexts (solve, lstsq, randomized_svd, sparse_encode; lane vdf-linalg7)
    from ._native_decomp_kit_bridge import train_device as _decomp_train_device
    _decomp_train_device((training.TrainDeviceArray, context))
    # A schedule's attribute edit and deletion rebuild its native rate block
    # in the native hook itself (bindings/optimizer_native_router_door.mojo
    # schedule_attribute_c); the descriptor binds the schedule, as __del__ does.
    schedule_attribute = module.optimizer_schedule_attribute
    if not isinstance(schedule_attribute, BuiltinFunctionType):
        raise TypeError("schedule settings require the compiled schedule attribute hook")
    training._LrTable.__setattr__ = descriptor(MethodType(schedule_attribute, context))
    training._LrTable.__delattr__ = descriptor(MethodType(schedule_attribute, context))
    names += ("__del__", "__delattr__")
    context["guards"] = tuple((cls, cls.__mro__, vars(cls), tuple((name, vars(cls).get(name)) for name in names))  # glue: retain finalizer and layout identities after native descriptor connection
                              for cls in guarded)  # glue: snapshot admitted owner layouts at import
    return native, context


def connect_sequence(training, sequence):
    # glue: register built-in sequence schedule identities once when that module loads
    context = training._OPT_CONTEXT
    classes = (sequence.StepLR, sequence.ExponentialLR, sequence.OneCycleLR)
    context["schedules"] = context["schedules"][:3] + classes
    guarded = (sequence._Sched, sequence._PowSched) + classes
    names = ("__dict__", "__getattribute__", "__getattr__", "__setattr__")
    guards = tuple((cls, cls.__mro__, vars(cls), tuple((name, vars(cls).get(name)) for name in names))  # glue: retain fixed native metadata layouts at module import
                   for cls in guarded)  # glue: register only fixed built-in schedule classes at import
    context["guards"] += guards


def connect_sequence_optimizers(training, optim, device):
    # glue: connect exact sequence optimizer owner layouts at import
    context = training._OPT_CONTEXT
    classes = (optim.RMSprop, optim.Adagrad, optim.Lion, optim.Adamax,
               optim.NAdam, optim.Adafactor, optim.LAMB)
    context["sequence_owners"] = classes
    guarded = (optim._ResidentState, optim._SeqOptimizer) + classes
    names = ("__dict__", "__getattribute__", "__getattr__", "__setattr__")
    context["guards"] += tuple((cls, cls.__mro__, vars(cls), tuple((name, vars(cls).get(name)) for name in names))  # glue: connect fixed native descriptor identities at import
                                for cls in guarded)  # glue: snapshot sequence native owner layouts
    return training._OPT_NATIVE, context


def connect_sequence_device(training, device):
    # glue: connect sequence buffer/optimizer ABI symbols once at module import
    from types import BuiltinFunctionType, MethodType
    from ._native_host_owner import _binding
    from . import _backend
    from ._native_array_protocol_bridge import connect_array_protocol
    context = training._OPT_CONTEXT
    context.update(connect_array_protocol(device.SequenceDeviceTensor.__array__, device.__name__))
    context["sequence_device_class"] = device.SequenceDeviceTensor
    context["sequence_finalizer_types"] = (tuple, dict, int, BuiltinFunctionType)
    slots = tuple(device.SequenceDeviceTensor.__slots__)
    module = _binding()._module
    finalizer = module.sequence_tensor_finalize
    descriptor = module.classical_attribute_descriptor
    if not isinstance(finalizer, BuiltinFunctionType) or not isinstance(descriptor, BuiltinFunctionType):
        raise TypeError("sequence device ownership requires compiled finalizer descriptors")
    device.SequenceDeviceTensor.__del__ = descriptor(MethodType(finalizer, context))
    context["sequence_finalizer_descriptor"] = vars(device.SequenceDeviceTensor)["__del__"]
    names = slots + ("__dict__", "__getattribute__", "__getattr__", "__setattr__", "__del__")
    guarded = (device.SequenceDeviceTensor,)
    context["guards"] += tuple((cls, cls.__mro__, vars(cls), tuple((name, vars(cls).get(name)) for name in names))  # glue: connect fixed native descriptor identities at import
                                for cls in guarded)  # glue: snapshot sequence native owner layouts
    context["sequence_device_getters"] = {name: vars(device.SequenceDeviceTensor)[name].__get__ for name in slots}  # glue: retain native slot getters at import
    context["sequence_device_setters"] = {name: vars(device.SequenceDeviceTensor)[name].__set__ for name in slots if name != "__weakref__"}  # glue: retain native slot setters at import
    bindings = {}
    # The optimizer operations run through the image's native entry table
    # (core/byte_lm_entry_table.mojo, sequence/opt_entry_abi.mojo); the former
    # seq_optimizer_* Python entries are deleted (lane calltable-byte-lm).
    required = ()
    optional = ("seq_tensor_alloc", "seq_tensor_free", "seq_tensor_upload", "seq_tensor_download", "seq_tensor_copy",
                "optimizer_resident_open", "optimizer_resident_close", "optimizer_resident_move", "optimizer_resident_step", "optimizer_resident_step_dev",
                "adafactor_resident_open", "adafactor_resident_step", "adafactor_resident_step_dev",
                "lamb_resident_open", "lamb_resident_step", "lamb_resident_step_dev",
                "layer_norm", "layer_norm_dev", "layer_norm_dev_alloc", "moe_forward", "moe_backward", "moe_forward_dev",
                "moe_forward_dev_alloc", "moe_weights_put", "moe_weights_free",
                # the whole-model descriptor: the sequence layer and resident-tensor operations run on it
                # (bindings/sequence_ops_door.mojo); the fourteen entry names above are no longer read by a door
                "model_native_api_v1")
    for mode in ("identical", "fast"):  # glue: connect supported sequence numeric-mode ABI symbols at import
        try:
            binding = _backend.binding("_mojolearn_x_sequence", mode)
            cells = {"module": binding}
            _sequence_native_key(cells, binding)
            for name in required + optional:  # glue: retain fixed compiled symbols at import
                entry = getattr(binding, name, None)
                if entry is None and name in optional:
                    continue
                if not isinstance(entry, BuiltinFunctionType):
                    raise TypeError(f"sequence optimizer requires compiled {name}")
                cells[name] = entry
            bindings[mode] = cells
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError) as error:
            bindings[mode] = type(error).__name__ + ": " + str(error)
    context["sequence_bindings"] = bindings
    # `device=` of LayerNorm, layer_norm_forward/backward, MoEBlock and the sequence optimizers (lane vdf-seq,
    # bindings/sequence_optimizer_native_door.mojo `seq_binding_cpu`): an explicit device="cpu" beside a GPU set
    # runs the CPU identical x_sequence image's cells, connected at the first device="cpu" admission of the
    # process (`cpu_load_later`), never at import and never per call.
    if _backend._CPU_ONLY is None:
        from ._native_family_bridge import cpu_load_later

        def _connect_sequence_cpu():
            # glue: lazy connection of the CPU identical x_sequence image's cells, once per process
            context["sequence_bindings_cpu"] = _sequence_cpu_cells(_backend, required + optional)
        cpu_load_later(context, _connect_sequence_cpu)
    # Embedding.to_device uses the embedding module's own device context.
    # Connect its fixed native buffer ABI here, at import, so native tensor
    # admission/readback/finalization recognize that owner without callbacks.
    extra = []
    for mode in ("identical", "fast"):  # glue: existing numeric-mode owners
        try:
            owner = _backend.binding("_mojolearn_embedding", mode)
            cells = {"module": owner}
            for name in ("seq_tensor_alloc", "seq_tensor_free", "seq_tensor_upload", "seq_tensor_download"):  # glue: connect four fixed native ABI entries at import
                entry = getattr(owner, name, None)
                if not isinstance(entry, BuiltinFunctionType):
                    raise TypeError("embedding tensor owner requires compiled " + name)
                cells[name] = entry
            extra.append(cells)
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError):
            pass  # Unavailable optional owners are refused by their public loader.
    context["sequence_extra_bindings"] = tuple(extra)
    # TOMBSTONE: MOJOLEARN_SEQ_DEVICE_IO_OFF (env; removed: plumbing, the same kernels on host arrays vs resident tensors, rule 2026-11-22) deleted 2026-11-23 by lane/ab-owners; code recoverable at d125cb97c7.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.
    return training._OPT_NATIVE, context


def _sequence_cpu_cells(_backend, names):
    """The CPU identical x_sequence image's cells, the same table form as one
    mode's `sequence_bindings[mode]`, or the refusal text a device="cpu" call
    raises."""
    # glue: one host-image load and its fixed entry names, at the first device="cpu" admission
    from types import BuiltinFunctionType
    from . import _host_routes
    try:
        binding = _backend.load_host_module(_host_routes.routed_modules()["_mojolearn_x_sequence"])
        cells = {"module": binding}
        _sequence_native_key(cells, binding)
        if "native_key" not in cells:
            raise ImportError("the CPU sequence image publishes no native entry table")
        for name in names:  # glue: retain the fixed compiled symbols of the CPU image
            entry = getattr(binding, name, None)
            if entry is None:
                continue
            if not isinstance(entry, BuiltinFunctionType):
                raise TypeError(f"sequence optimizer requires compiled {name}")
            cells[name] = entry
        return cells
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, OSError, KeyError) as error:
        return type(error).__name__ + ": " + str(error)


#: The native entry tables' vendor words (core/byte_lm_entry_table.mojo).
_NATIVE_VENDORS = {"cpu": 0, "metal": 1, "cuda": 2, "hip": 3}


def _sequence_native_key(cells, binding):
    # glue: once at import, the connected x_sequence image's (tier, vendor)
    # key, which the native optimizer door reads instead of looking entries
    # up by name. An image without one leaves the key absent and the door
    # refuses.
    try:
        mode = int(binding.x_sequence_numeric_mode())  # import-time: the image's compiled tier
        vendor = _NATIVE_VENDORS.get(str(binding.x_sequence_vendor()), -1)  # import-time: the image's vendor
    except Exception:  # noqa: BLE001 - absent probes leave the key absent
        return
    if vendor >= 0 and mode in (0, 1):
        cells["native_key"] = (mode, vendor)


def connect_embedding(training, embedding_cls, archive_context):
    # glue: connect the Embedding layer's compiled entries and its native
    # lifetime descriptors once, at package import
    from types import BuiltinFunctionType, MethodType
    from . import _backend
    from ._native_host_owner import _binding
    # glue: connect the resident owner at import only when NumPy is already
    # loaded; importing it otherwise loaded NumPy for every `import mojolearn`.
    # Without it, device=True asks for `mojolearn._x_sequence_device` (or
    # `to_device`) by name (bindings/embedding_layer_native_door.mojo).
    import sys
    if "numpy" in sys.modules:
        from . import _x_sequence_device  # noqa: F401
    context = training._OPT_CONTEXT
    bindings = {}
    names = ("embedding_forward", "embedding_backward", "embedding_numeric_mode", "embedding_table_release", "seq_tensor_alloc",
             "embedding_forward_dev", "embedding_backward_dev", "seq_tensor_free", "seq_tensor_upload",
             "seq_tensor_download", "seq_tensor_copy")
    for mode in ("identical", "fast"):  # glue: connect every supported numeric-mode ABI at import
        try:
            module = _backend.binding("_mojolearn_embedding", mode)
            cells = {"module": module}
            for name in names:  # glue: retain the compiled symbols the layer reaches
                entry = getattr(module, name, None)
                if isinstance(entry, BuiltinFunctionType):
                    cells[name] = entry
            # glue: the binding's fixed tier and vendor answers, read once at
            # import: the native entry table key (core/neural_entry_table.mojo)
            cells["entry_mode"] = int(module.embedding_numeric_mode())
            cells["entry_vendor"] = str(module.embedding_vendor())
            bindings[mode] = cells
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError) as error:
            bindings[mode] = type(error).__name__ + ": " + str(error)
    context["embedding_bindings"] = bindings
    context["embedding_class"] = embedding_cls
    if "sequence_device_class" in context:
        native_owners = tuple(entry for entry in bindings.values()  # glue: preserve the full resident embedding ABI, including copy
                              if isinstance(entry, dict) and "seq_tensor_upload" in entry)
        context["sequence_extra_bindings"] = tuple(
            entry for entry in context.get("sequence_extra_bindings", ())  # glue: retain unrelated native device owners
            if not any(entry["module"] is owner["module"] for owner in native_owners)  # glue: compare import-connected native module identities
        ) + native_owners
    # The host inference class uses an import-connected native lookup owner;
    # a public operation never invokes the Python binding loader.
    context["embedding_host_module"] = "mojolearn._host._mojolearn_embedding_infer_host"
    # glue: connect the optional host lookup ABI once, including host_model.
    # Unavailable installs retain a refusal string instead of a runtime loader.
    try:
        host_module = _backend.load_host_module("_mojolearn_embedding_infer_host")  # import-time: import-time connection for explicitly selected CPU-only host_model lookup
        context["embedding_host_binding"] = {"module": host_module, **{
            name: getattr(host_module, name) for name in names  # glue: fixed host ABI connection at import
            if isinstance(getattr(host_module, name, None), BuiltinFunctionType)
        }, "entry_mode": int(host_module.embedding_numeric_mode()), "entry_vendor": "cpu", "entry_infer": True}
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError) as error:
        context["embedding_host_binding"] = type(error).__name__ + ": " + str(error)
    # glue: the CPU binding a `device="cpu"` layer runs beside a GPU set
    # (bindings/embedding_layer_native_door.mojo `_entries_resolve`): the CPU
    # binding a CPU-only install selects (forward and backward), else the
    # lookup binding above. Connected once at import; an unavailable one stays
    # a refusal string.
    if _backend._CPU_ONLY is None:
        try:
            cpu_module = _backend.load_host_module("_mojolearn_embedding_host")  # import-time: the CPU image of device="cpu"
            context["embedding_cpu_binding"] = {"module": cpu_module, **{
                name: getattr(cpu_module, name) for name in names  # glue: fixed host ABI connection at import
                if isinstance(getattr(cpu_module, name, None), BuiltinFunctionType)
            }, "entry_mode": int(cpu_module.embedding_numeric_mode()), "entry_vendor": "cpu"}
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, NotImplementedError) as error:
            context["embedding_cpu_binding"] = context["embedding_host_binding"]
            if not isinstance(context["embedding_cpu_binding"], dict):
                context["embedding_cpu_binding"] = type(error).__name__ + ": " + str(error)
    context["embedding_host_names"] = names
    context["embedding_archive_context"] = archive_context.get("host_archive_context", archive_context)
    module = _binding()._module
    lifetime = module.embedding_layer_lifetime
    descriptor = module.classical_attribute_descriptor
    if not isinstance(lifetime, BuiltinFunctionType) or not isinstance(descriptor, BuiltinFunctionType):
        raise TypeError("Embedding requires its compiled lifetime entry")
    embedding_cls.__setattr__ = descriptor(MethodType(lifetime, context))
    embedding_cls.__del__ = descriptor(MethodType(lifetime, context))
    names = ("__dict__", "__getattribute__", "__getattr__", "__setattr__", "__del__")
    context["guards"] += tuple((cls, cls.__mro__, vars(cls), tuple((name, vars(cls).get(name)) for name in names))  # glue: retain native Embedding metadata identities
                                for cls in (embedding_cls,))  # glue: retain the single native Embedding class guard
    return training._OPT_NATIVE, context
