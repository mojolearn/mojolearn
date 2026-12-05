# SPDX-License-Identifier: Apache-2.0
"""Import-time connection of the native owner of the CNN layers
(bindings/xcnn_native_pack.mojo). A migrated layer method is one call,
`_XCNN(self, "<operation>", args, _XCNN_CONTEXT)`; Python here only connects
the compiled `_mojolearn_x_cnn` entries of both numeric modes, the switch
words the binary reports and the layer classes, once, at import. NumPy is not
imported here; the native owner connects it at the first CNN operation."""

_ENTRY = None
_CONTEXT = None

#: the compiled entries the CNN layers run (those a binary lacks are absent)
_NAMES = (
    "x_cnn_adam_r",
    "x_cnn_adaptive_pool",
    "x_cnn_adaptive_pool_m",
    "x_cnn_add",
    "x_cnn_avgpool2d_backward",
    "x_cnn_avgpool2d_backward_m",
    "x_cnn_avgpool2d_forward",
    "x_cnn_avgpool2d_forward_m",
    "x_cnn_batchnorm_backward",
    "x_cnn_batchnorm_backward_m",
    "x_cnn_batchnorm_forward",
    "x_cnn_batchnorm_forward_m",
    "x_cnn_bounded_im2col",
    "x_cnn_chan_copy_m",
    "x_cnn_conv2d_backward",
    "x_cnn_conv2d_backward_m",
    "x_cnn_conv2d_forward",
    "x_cnn_conv2d_forward_m",
    "x_cnn_conv_block_backward_r",
    "x_cnn_conv_block_forward_r",
    "x_cnn_conv_shape",
    "x_cnn_csr_build",
    "x_cnn_csr_upload",
    "x_cnn_dropout2d",
    "x_cnn_dropout2d_m",
    "x_cnn_gcn_loops",
    "x_cnn_gcn_norm",
    "x_cnn_gcn_norm_m",
    "x_cnn_gemm",
    "x_cnn_gemm_m",
    "x_cnn_graph_op",
    "x_cnn_graph_op_m",
    "x_cnn_idn2_flags",
    "x_cnn_idn_flags",
    "x_cnn_linear_backward",
    "x_cnn_linear_backward_m",
    "x_cnn_linear_backward_r",
    "x_cnn_linear_forward",
    "x_cnn_linear_forward_m",
    "x_cnn_linear_forward_r",
    "x_cnn_map2_m",
    "x_cnn_maxpool2d_backward",
    "x_cnn_maxpool2d_backward_m",
    "x_cnn_maxpool2d_forward",
    "x_cnn_maxpool2d_forward_m",
    "x_cnn_mul",
    "x_cnn_neural_tape_budget_bytes",
    "x_cnn_numerical_profile",
    "x_cnn_pad2d_backward",
    "x_cnn_pad2d_forward",
    "x_cnn_pad2d_m",
    "x_cnn_perm_gather",
    "x_cnn_pool_shape",
    "x_cnn_relu_backward",
    "x_cnn_relu_forward",
    "x_cnn_res_alloc",
    "x_cnn_res_alloc_nofill",
    "x_cnn_res_download",
    "x_cnn_res_free",
    "x_cnn_res_upload",
    "x_cnn_sgd_r",
    "x_cnn_softmax_xent_r",
    "x_cnn_spmm",
    "x_cnn_spmm_m",
    "x_cnn_gcn_backward_t",
    "x_cnn_sage_backward_t",
    "x_cnn_vals_t",
    "x_cnn_vendor",
)


def _unavailable(error):
    # glue: an install without the compiled owner keeps the package
    # importable; the layers then explain what is missing.
    message = f"mojolearn: the CNN layers need the compiled host binding: {error}"

    def unavailable(*args):
        raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return unavailable


def _connect_mode(module):
    # glue: the compiled entries and the constant switch words of one binary
    from types import BuiltinFunctionType
    symbols = {}
    for name in _NAMES:  # glue: fixed compiled entry names
        try:
            fn = getattr(module, name)
        except AttributeError:
            continue
        if not isinstance(fn, BuiltinFunctionType):
            raise TypeError(f"the CNN layers require a compiled {name}")
        symbols[name] = fn
    mixed = "x_cnn_map2_m" in symbols
    idn = int(symbols["x_cnn_idn_flags"]()) if mixed and "x_cnn_idn_flags" in symbols else 0
    idn2 = int(symbols["x_cnn_idn2_flags"]()) if "x_cnn_idn2_flags" in symbols else 0
    profile = str(symbols["x_cnn_numerical_profile"]()) if "x_cnn_numerical_profile" in symbols else None
    connected = {"module": module, "symbols": symbols, "mixed": mixed, "idn": idn, "idn2": idn2, "profile": profile}
    _native_key(module, connected)
    return connected


#: The x_cnn entry table's vendor words (core/xcnn_entry_table.mojo), the
#: mapping `xcnn_entry_vendor` applies at publication.
_NATIVE_VENDORS = {"cpu": 0, "metal": 1, "cuda": 2, "hip": 3}


def _native_key(module, connected):
    # glue: once at import, the connected x_cnn image's (tier, vendor) key,
    # which the CNN layer doors read to call its published native entry
    # instead of its Python entries (lane calltable-xcnn). An image without
    # one leaves the key absent and the doors refuse.
    try:
        probe = getattr(module, "x_cnn_numeric_mode", None) or getattr(module, "x_cnn_host_numeric_mode")
        mode = int(probe())  # import-time: the image's compiled tier
        vendor = _NATIVE_VENDORS.get(str(module.x_cnn_vendor()), -1)  # import-time: the image's vendor
    except Exception:  # noqa: BLE001 - absent probes leave the key absent
        return
    if vendor >= 0 and mode in (0, 1):
        connected["native_key"] = (mode, vendor)


def _connect_cpu_device(context):
    # glue: `device="cpu"` beside a GPU set: the CPU identical image of the
    # x_cnn binding, registered at import and loaded at the first
    # device="cpu" admission (fx-host-import,
    # `_native_family_bridge.cpu_load_later`); a layer restored without
    # construction connects it at its route resolution
    # (bindings/xcnn_common_door.mojo `_xcnn_route_build`). A CPU-only
    # installation has no second set: its one set is the CPU's.
    from . import _backend
    if _backend._CPU_ONLY is not None:
        return
    from ._native_family_bridge import cpu_load_later
    cpu_load_later(context, lambda: _load_cpu_device(context))


def _load_cpu_device(context):
    # glue: once, at the first device="cpu" admission beside a GPU set. An
    # image that does not load records why, and the layer that asks for it
    # says so. The route table is the manifest's
    # (`_host_routes.routed_modules()`, read once here): `_backend._HOST_MODULES`
    # is read only by the CPU-only selector (tools/test_lane_select_narrowing.py).
    from . import _backend, _host_routes
    if "xcnn_cpu_bindings" in context:
        return
    bindings = {}
    try:
        bindings["identical"] = _connect_mode(
            _backend.load_host_module(_host_routes.routed_modules()["_mojolearn_x_cnn"]))  # import-time: the CPU image
    except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError, KeyError) as error:
        bindings["identical"] = type(error).__name__ + ": " + str(error)
    context.update(xcnn_cpu_bindings=bindings)


def connect():
    """`(entry, context)`: the compiled owner and the context every layer
    shares. Connected once; later calls return the same pair."""
    global _ENTRY, _CONTEXT
    if _CONTEXT is not None:
        return _ENTRY, _CONTEXT
    from types import BuiltinFunctionType
    from . import _backend
    try:
        from ._native_host_owner import _binding
        from ._host_import_aliases import connect_owners  # the sequence owner, at its family's import (lane host-owner-load-1)
        connect_owners("_mojolearn_runtime_xseq_host")
        entry = _binding()._module.xcnn_native_call
        if not isinstance(entry, BuiltinFunctionType):
            raise TypeError("the CNN layers require the compiled xcnn_native_call entry")
        # Importing the package never loads NumPy (NUMPY_FREE_CONTRACT.md):
        # the native owner connects it at the first CNN operation
        # (bindings/xcnn_common_door.mojo xcnn_connect_numpy).
        from ._native_classical_bridge import _state_context
        context = _state_context()
        # Shared neural metadata admission expects its native scalar tables
        # under admission_context; retain a separate setup snapshot, no cycle.
        context["admission_context"] = dict(context)
    except (ImportError, AttributeError, TypeError) as error:
        _ENTRY, _CONTEXT = _unavailable(error), {"xcnn_unavailable": str(error)}
        return _ENTRY, _CONTEXT
    selected = _backend.default_mode()
    bindings = {}
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: the two numeric modes, connected once
        try:
            bindings[mode] = _connect_mode(_backend.binding("_mojolearn_x_cnn", mode))
        except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError) as error:
            bindings[mode] = type(error).__name__ + ": " + str(error)
    context.update(xcnn_bindings=bindings)
    _connect_cpu_device(context)
    _ENTRY, _CONTEXT = entry, context
    return _ENTRY, _CONTEXT


def register(**tables):
    """Connect a CNN module's classes and switches (`xcnn_*` names the
    owner reads) at its definition. Each CNN module (`_cnn_common`,
    `_cnn_layers`, `_cnn_classifier`, `_cnn_graph`) registers its own; their
    `xcnn_device_cpu` rows join one table, which the compiled constructor
    check reads per call (bindings/xcnn_common_door.mojo `xcnn_device_init`)."""
    _, context = connect()
    if "xcnn_unavailable" not in context:
        rows = tables.pop("xcnn_device_cpu", None)
        context.update(tables)
        if rows is not None:
            # glue: once per CNN module import, the module's own classes
            context.setdefault("xcnn_device_cpu", {}).update(rows)
        cls = tables.get("xcnn_tensor_class")
        if cls is not None:
            context["xcnn_tensor_slots"] = {
                name: vars(cls)[name] for name in ("b", "shape", "h", "_host", "_base")  # glue: connect fixed native slot identities at import
            }  # glue: retain native slot identities during package connection
            import sys
            from types import ModuleType
            from ._native_classical_bridge import _numpy_free_context
            from ._native_array_protocol_bridge import connect_array_protocol
            input_context = _numpy_free_context()
            input_context["native_module_type"] = ModuleType
            array_context = connect_array_protocol(cls.__array__, cls.__module__,
                                                   warning_lineno=cls.__array__.__code__.co_firstlineno)
            array_context.update(module_type=ModuleType, modules=sys.modules,
                                 input_context=input_context,
                                 container_types=(list, tuple, dict, set, frozenset, memoryview),
                                 scalar_types=(type(None), bool, int, float, complex, str, bytes))
            context["xcnn_array_context"] = array_context
            from types import BuiltinFunctionType, MethodType
            from ._native_host_owner import _binding
            descriptor = _binding()._module.classical_attribute_descriptor
            if type(descriptor) is not BuiltinFunctionType:
                raise TypeError("CNN storage requires its native finalizer descriptor")
            cls.__del__ = descriptor(MethodType(_ENTRY, (context, "tensor_finalize")))
            # TOMBSTONE (lane XCS, wave 7): the `_Dev` class's `dev_finalize` finalizer is deleted with the class
            # (the native owner bindings/xcnn_resident_owner_pack.mojo frees its arrays itself).
            context["xcnn_tensor_finalizer"] = vars(cls)["__del__"]


def connect_classifier():
    """Connect what CNNClassifier's native owner reads beside the layers: the
    x_sequence binding's label sort of both tiers, the seeded draw, the pinned
    sum and the base gathers (fixed compiled entries, once, at import; NumPy
    is not imported)."""
    _, context = connect()
    if "xcnn_unavailable" in context:
        return
    import os
    from types import BuiltinFunctionType
    from . import _backend, _host_routes
    from ._buffer import _native
    labels = {}
    for mode in ("identical", "fast"):  # glue: the two numeric modes, connected once
        try:
            module = _backend.binding("_mojolearn_x_sequence", mode)
            entry = getattr(module, "model_labels")
            provider = getattr(module, "model_native_api_v1")
            if not isinstance(entry, BuiltinFunctionType) or not isinstance(provider, BuiltinFunctionType):
                raise TypeError("CNNClassifier requires the compiled label provider")
            labels[mode] = {"model_labels": entry, "model_native_api_v1": provider}
        except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError) as error:
            labels[mode] = type(error).__name__ + ": " + str(error)
    if _backend._CPU_ONLY is None:
        # glue: `device="cpu"` beside a GPU set: the CPU identical sequence
        # image's label provider, registered now and loaded at the first
        # device="cpu" admission (fx-host-import), held by a CPU-route
        # classifier's route.
        from ._native_family_bridge import cpu_load_later
        cpu_load_later(context, lambda: _load_cpu_labels(context))
    context.update(xcnn_label_bindings=labels, os_urandom=os.urandom,
                   xseq_base={"uniform_init_f32": _native("uniform_init_f32")})


def _load_cpu_labels(context):
    # glue: once, at the first device="cpu" admission beside a GPU set: the
    # CPU identical sequence image's label provider (the image
    # `_native_xseq_bridge` also loads; one load per process). Written before
    # the layer table's load runs or after it: the route reads it only after
    # `xcnn_cpu_bindings`, and both load inside the one `connect_cpu`.
    from types import BuiltinFunctionType
    from . import _backend, _host_routes
    if "xcnn_cpu_label_bindings" in context:
        return
    try:
        module = _backend.load_host_module(_host_routes.routed_modules()["_mojolearn_x_sequence"])
        entry = getattr(module, "model_labels")
        provider = getattr(module, "model_native_api_v1")
        if not isinstance(entry, BuiltinFunctionType) or not isinstance(provider, BuiltinFunctionType):
            raise TypeError("CNNClassifier requires the compiled label provider")
        cpu_labels = {"identical": {"model_labels": entry, "model_native_api_v1": provider}}
    except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError, KeyError) as error:
        cpu_labels = {"identical": type(error).__name__ + ": " + str(error)}
    context.update(xcnn_cpu_label_bindings=cpu_labels)
