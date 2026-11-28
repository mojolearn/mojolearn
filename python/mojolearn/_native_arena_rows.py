# SPDX-License-Identifier: Apache-2.0
"""Import-time metadata connection for the native DeviceRows owner."""


def connect():
    # glue: retain native entry and immutable slot identities during import.
    # Once per process: by the estimator hub's first connection pass
    # (_families._connect_pass) or by model selection's import, whichever is
    # first (lane py-tables-1: the hub no longer imports model selection, and
    # a family import connected this door through it). The resident row
    # store's keys are model selection's (`connect_resident`).
    from . import _arena_io
    if _arena_io._ROWS_CONTEXT is not None:
        return _arena_io._ROWS_CONTEXT
    # The compound upload-error path constructs this exception natively.
    # Admit the immutable CPython builtin before retaining it: a replacement
    # installed before package import must never become a constructor hook.
    native_type = (0).__class__.__class__
    runtime_error = RuntimeError
    flags = native_type.__dict__["__flags__"].__get__
    if (native_type(runtime_error) is not native_type
            or flags(runtime_error) & 512 or not flags(runtime_error) & 256
            or native_type.__getattribute__(runtime_error, "__name__") != "RuntimeError"
            or native_type.__getattribute__(runtime_error, "__module__") != "builtins"):
        raise TypeError("DeviceCache requires the immutable native RuntimeError builtin")
    import_error = ImportError
    if (native_type(import_error) is not native_type
            or flags(import_error) & 512 or not flags(import_error) & 256
            or native_type.__getattribute__(import_error, "__name__") != "ImportError"
            or native_type.__getattribute__(import_error, "__module__") != "builtins"):
        raise TypeError("DeviceCache requires the immutable native ImportError builtin")
    from types import BuiltinFunctionType, ModuleType, MemberDescriptorType, SimpleNamespace
    import struct
    import re
    import sys
    from ._native_classical_warnings import connect_warnings
    from . import _backend
    from ._buffer import _native
    from ._array import Array
    from ._native_classical_bridge import _numpy_free_context
    from ._native_owner_lifetime import connect_owner_context
    from ._native_host_owner import _binding

    call = _binding()._module.arena_rows_native_call
    if type(call) is not BuiltinFunctionType:
        raise TypeError("DeviceRows requires its compiled metadata entry")
    # The fold store (put / take_rows / free) is reached through the
    # model-selection helper table's native entry, resolved when a resident
    # owner is built; no store builtin is connected here.
    entries = {'cast': _native('cast_elements')}
    if type(entries['cast']) is not BuiltinFunctionType:
        raise TypeError("DeviceRows requires its compiled cast entry")
    context = _numpy_free_context()
    connect_owner_context(context)
    # glue: describe the existing native half codec once; product copies use
    # Mojo bit operations and never call struct or convert through Python floats
    half_copy_canonical = struct.pack('<e', struct.unpack('<e', b'\x01\x7c')[0]) == b'\x00\x7e'
    # glue: retain native builtin constructors and exact scalar identities;
    # mutable builtins module names must never become product callbacks
    # The shared native Array snapshot path also needs memoryview when it
    # independently pins backing exports. Keep the complete owner table:
    # replacing it with an arena-only subset broke NumPy-free cross_val_score
    # with a missing ('memoryview',) lookup before the first fold could run.
    native_types = context["owner_native_types"]
    # The resident row store's four keys (model_selection._Resident) are
    # None until model selection's import connects them (`connect_resident`):
    # no `_Resident` exists before it, so no reader can meet one
    # (bindings/arena_rows_native_door.mojo compares a take by identity;
    # arena_resident_native_door.mojo and arena_owner_door.mojo serve a
    # `_Resident` only).
    context.update(arena_native_types=native_types, native_module_type=ModuleType, arena_memoryview=memoryview,
                   arena_half_copy_canonical=half_copy_canonical,
                   arena_resident_class=None,
                   arena_resident_owner_get=None,
                   arena_resident_owner_set=None,
                   arena_resident_take=None,
                   arena_cast=entries['cast'],
                   maxabs_rows_class=_arena_io.DeviceRows,
                   maxabs_rows_owner=vars(_arena_io.DeviceRows)['_owner'].__get__,
                   maxabs_rows_owner_set=vars(_arena_io.DeviceRows)['_owner'].__set__)
    # glue: retain ordinary metadata and native TLS access identities at import
    context.update(cache_type_mro=vars(type)["__mro__"].__get__,
                   cache_type_dict=vars(type)["__dict__"].__get__,
                   cache_object_getattribute=object.__getattribute__, cache_member_type=MemberDescriptorType,
                   cache_namespace_class=SimpleNamespace,
                   cache_namespace_getattribute=SimpleNamespace.__getattribute__,
                   cache_local_type=type(_arena_io._LOCAL),
                   cache_attribute_error=AttributeError)
    # glue: fixed scalar metadata/warning connection; no optional NumPy import
    scalar_context = dict(modules=sys.modules, module_type=ModuleType,
                          training_scalar_warnings=connect_warnings(),
                          training_scalar_locations={"cache_get": (_arena_io.DeviceCache.get.__code__.co_filename,
                                                                    _arena_io.DeviceCache.get.__code__.co_firstlineno,
                                                                    _arena_io.__name__)})
    # The cache's store (put / free / live) is the x_prep transport entry of
    # the binding a DeviceCache is built on, resolved natively at its
    # construction; no store builtin is connected here.
    context.update(cache_scalar_context=scalar_context,
                   cache_type_flags=vars(type)["__flags__"].__get__,
                   cache_primitive_bases=(int, float, complex, str, bytes, bytearray),
                   cache_little_endian=sys.byteorder == "little",
                   cache_deprecation_warning=DeprecationWarning,
                   cache_integer_types=(type(None), bool, int, float, complex, str, bytes,
                                        bytearray, list, tuple, dict, set, frozenset),
                   cache_itemsize_types=(type(None), object, bool, int, float, complex, str, bytes,
                                         bytearray, list, tuple, dict, set, frozenset, memoryview))
    # glue: preserve the CPU facade's by-name refusal without running its
    # Python __getattr__ during a public store capability probe.
    host_proxy = getattr(_backend, "_HostBinding", None)
    missing_proxy = getattr(_backend, "_NoGpuBinding", None)
    templates = ()
    no_cpu_entry = None
    if host_proxy is not None and missing_proxy is not None:
        no_cpu_entry = _backend.NoCpuEntry
        if type(no_cpu_entry) is not type or no_cpu_entry.__bases__ != (AttributeError,):
            raise TypeError("DeviceCache requires its ordinary NoCpuEntry exception class")
        if any(name in vars(no_cpu_entry) for name in ("__new__", "__init__", "__del__", "__getattribute__")):  # glue: never connect a Python exception-construction hook
            raise TypeError("DeviceCache cannot connect NoCpuEntry constructor hooks")
        markers = ("\0cache-module\0", "\0cache-entry\0", "\0cache-reason\0", "\0cache-host\0")
        pattern = "(" + "|".join(re.escape(marker) for marker in markers) + ")"  # glue: tokenize fixed CPU error metadata once during connection
        templates = tuple(tuple(markers.index(part) if part in markers else part  # glue: tokenize templates before inserting caller strings; marker-like caller text stays literal
                                for part in re.split(pattern, _backend._no_cpu_implementation(*markers[:3], basename)))  # glue: retain literal segments and slot indexes, not runtime Python formatting
                          for basename in (markers[3], None))  # glue: the two fixed host/missing-family refusal templates
    context.update(cache_cpu_host_proxy=host_proxy, cache_cpu_missing_proxy=missing_proxy,
                   cache_cpu_error_templates=templates, cache_no_cpu_entry=no_cpu_entry,
                   cache_import_error=import_error, cache_error_new=runtime_error.__mro__[-2].__new__,
                   cache_str_add=str.__add__,
                   cache_prefix_error_types=(type(None), bool, int, float, complex, bytes,
                                             bytearray, list, tuple, dict, set, frozenset, range))
    # glue: retain the lifecycle owners' fixed identities (DeviceCache,
    # resident scope, thread-local). A foreign fold container is
    # materialized natively by the model-selection input owner, connected
    # as arena_msel_input_context by _native_msel_inputs.connect.
    # Their state is native: each class keeps one slot (the bound member
    # descriptor entries below read and write it without the instance).
    context.update(cache_class=_arena_io.DeviceCache, cache_scope_class=_arena_io._Scope,
                   cache_resident_class=_arena_io.resident,
                   cache_owner_get=vars(_arena_io.DeviceCache)['_owner'].__get__,
                   cache_owner_set=vars(_arena_io.DeviceCache)['_owner'].__set__,
                   cache_scope_owner_get=vars(_arena_io._Scope)['_owner'].__get__,
                   cache_scope_owner_set=vars(_arena_io._Scope)['_owner'].__set__,
                   cache_resident_floor_get=vars(_arena_io.resident)['min_words'].__get__,
                   cache_resident_scope_get=vars(_arena_io.resident)['_scope'].__get__,
                   cache_resident_scope_set=vars(_arena_io.resident)['_scope'].__set__,
                   cache_local=_arena_io._LOCAL, cache_object_new=object.__new__)
    _arena_io._ROWS_CALL = call
    _arena_io._ROWS_CONTEXT = context
    return context


def connect_resident():
    # glue: once, at model selection's import: the door above (connected
    # first when nothing did) and model selection's resident row store, the
    # keys and the two names its methods call through.
    from . import _arena_io, model_selection
    context = connect()
    context.update(arena_resident_class=model_selection._Resident,
                   arena_resident_owner_get=vars(model_selection._Resident)['_owner'].__get__,
                   arena_resident_owner_set=vars(model_selection._Resident)['_owner'].__set__,
                   arena_resident_take=vars(model_selection._Resident)['take'])
    model_selection._RESIDENT_CALL = _arena_io._ROWS_CALL
    model_selection._RESIDENT_CONTEXT = context
