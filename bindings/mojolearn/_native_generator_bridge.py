# SPDX-License-Identifier: Apache-2.0
"""Connection slots for the native `Generator` door.

`Generator` (`_training_impl.py`) calls two compiled entries of the host
owner: `generator_state` (construct, `state_dict`, `load_state_dict`,
`next_stream`) and `generator_draw` (the initializers, `uniform`, `normal`,
`dropout`, `dropout_backward`), both in `bindings/generator_draw_native_door.mojo`.
`RUNTIME` is the host owner module and `CONTEXT` the connection record those
doors read. `mojolearn.training` connects them at its import; the first read
of either slot connects them otherwise, after which they are plain module
globals.
"""


def __getattr__(name):
    # glue: lazy connection at the first read of a slot (the neural owner
    # connection it reads imports models.causal_lm, which imports
    # _training_impl, so it cannot run while _training_impl itself imports).
    if name not in ("RUNTIME", "CONTEXT"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import _native_neural_bridge
    from . import _training_impl
    slots = globals()
    if "CONTEXT" not in slots:
        runtime = _native_neural_bridge.RUNTIME
        slots["CONTEXT"] = connect(_training_impl, _native_neural_bridge)
        slots["RUNTIME"] = runtime
    return slots[name]


def connect(training, neural):
    # ABI connection once per process; no operation invokes this function.
    import _collections
    import _operator
    from . import _backend
    nc = neural.CONTEXT
    mode = _backend.default_mode()
    try:
        _backend.binding("_mojolearn_training", mode)
        connected = True
    except (ImportError, ValueError) as exc:
        # glue: an install without this tier (a CPU-only install under
        # MOJOLEARN_NUMERIC_MODE=fast refuses the fast tier by name) still
        # imports; the draw door refuses at use with this reason.
        connected = str(exc)
    # Which numeric modes have a connected training image (a Generator keeps
    # a per-instance numeric mode): True, or the reason it is not connected.
    # The draw itself goes through the image's entry table, so no symbol is held.
    generator_bindings = {mode: connected}
    if _backend.vendor() not in (None, "cpu"):
        for route, entries in nc["bindings"].items():  # glue: ABI connection records only
            if not route.startswith("gpu:"):
                continue
            selected = entries["primitives"]
            generator_bindings[route.split(":", 1)[1]] = selected if isinstance(selected, str) else True
    # The class layout the state door relies on (bindings/generator_draw_native_door.mojo
    # `_generator_admit_owner`): its MRO and the descriptors of the fields it reads and writes.
    cls = training.Generator
    names = ("seed", "counter", "numeric_mode", "device", "_host_device",
             "__dict__", "__getattribute__", "__getattr__", "__setattr__")
    namespace = vars(cls)
    guard = (cls, cls.__mro__, namespace, tuple((name, namespace.get(name)) for name in names))  # glue: snapshot fixed class descriptors at package connection
    result = {
        "generator_class": cls, "generator_guard": guard,
        "type_mro": vars(type)["__mro__"].__get__,
        "generator_bindings": generator_bindings, "generator_backend": _backend,
        "generator_index": _operator.index,
        "neural": nc, "vendor": _backend.vendor(),
        # The optimizer owner's context: its TrainDeviceArray class and bindings
        # (dropout of a device array) and its scalar / mapping admission rules.
        "schedule_context": training._OPT_CONTEXT,
        # load_state_dict admits an exact defaultdict whose factory is None or
        # one of these builtin constructors (bindings/generator_draw_native_door.mojo
        # `_generator_admit_defaultdict`).
        "defaultdict_class": _collections.defaultdict,
        "native_factories": (dict, list, tuple, set, bool, int, float, complex, str, bytes, bytearray),
        # `device=` (bindings/generator_device_unpack.mojo): the shared UNPACK
        # reads the installation record here.
        "backend_fields": vars(_backend),
    }
    # A Generator constructed with device="cpu" beside a GPU set draws on the host
    # training image's table entry (vendor 0), which the image publishes when it
    # loads: loaded at the first device="cpu" admission of the process, never at import.
    if _backend._CPU_ONLY is None:
        from ._native_family_bridge import cpu_load_later

        def _connect_generator_cpu():
            # glue: lazy load of the CPU identical training image, once per process
            try:
                _backend.load_host_module("_mojolearn_training_host")
                result["generator_host"] = True
            except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError) as error:
                result["generator_host"] = type(error).__name__ + ": " + str(error)
        cpu_load_later(result, _connect_generator_cpu)
    return result
