# SPDX-License-Identifier: Apache-2.0
"""Import-time ABI connection for the incremental native classical owner."""

_ERROR_ENTRY = None
_ERROR_CONTEXT = None
_ERROR_BRIDGES = {}


def _restore_not_fitted(message):
    return _ERROR_ENTRY(None, "restore_not_fitted", (message,), _ERROR_CONTEXT)


def _reduce_not_fitted(error):
    return _ERROR_ENTRY(error, "reduce_not_fitted", (), _ERROR_CONTEXT)


def _native_table_cells(module, prefix):
    # glue: create an immutable compiled connection owner once at import.
    # The compiled connector admits exact images/metadata and the published
    # endpoint; product operations never invoke the capsule factory.
    from ._native_host_owner import _binding
    families = {"estimators": (0, "linear_fit_native_api_v1"),
                "x_linear": (1, "ridge_fit_native_api_v1"),
                "x_metrics": (3, "metrics_program_native_api_v1")}
    family, factory = families[prefix]
    owner = _binding()._module.linear_entry_connection_v1(
        family, getattr(module, prefix + "_numeric_mode"),
        getattr(module, prefix + "_vendor"), getattr(module, factory))
    return {"_native_entry_connection": owner}


def _tsqr_cells(linear):
    # glue: LinearRegression's TSQR table, connected once at import from the
    # x_linear image (LINEAR_TABLE_TSQR = 4, x_linear/tsqr_descriptor_*.mojo;
    # lane untangle-loads-2, 2026-12-02). It was the decomposition image's
    # table (`_mojolearn_x_decomp`), so every LinearRegression process and
    # lane loaded the decomposition family's binding.
    from ._native_host_owner import _binding
    owner = _binding()._module.linear_entry_connection_v1(
        4, linear.x_linear_numeric_mode, linear.x_linear_vendor, linear.x_linear_tsqr_native_api_v1)
    return {"_native_entry_connection": owner}


def connect_host(host_ridge_class, host_linear_class, helpers):
    # glue: connect the existing explicit Host* CPU ABI once at setup;
    # `helpers` is the CPU x_linear binary (`_host_linear._host_fit_helpers`):
    # Ridge's weighted solve and LinearRegression's TSQR table.
    entry, context = connect(host_ridge_class, host_linear_class)
    owner = object.__new__(host_ridge_class)
    object.__setattr__(owner, "numeric_mode", "identical")
    module = host_ridge_class._bind(owner, "_mojolearn_estimators")
    # TOMBSTONE: the retained Python-callable CPU cells (`ols_predict`, `ols_fit`, `ridge_fit`, the `lm_*` helpers,
    # `py2mojo_rows` and ten optional ones; no reader: the owner calls the published native table through the
    # connection owner below) deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at bc0418b70a.
    cpu = _native_table_cells(module, "estimators")
    if module.estimators_vendor() != "cpu" or module.estimators_numeric_mode() != 1:
        raise RuntimeError("explicit host model requires the CPU identical binary")
    # The TSQR and x_linear helpers are the CPU binaries too: the device
    # ones report the device vendor, which the native fit refuses beside
    # the CPU estimator entries (and would not give the CPU column's bits).
    linear = helpers
    try:
        if isinstance(linear, ImportError):
            raise linear
        cpu["tsqr"] = _tsqr_cells(linear)
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
        cpu["tsqr"] = type(error).__name__ + ": " + str(error)
    weighted = _native_table_cells(linear, "x_linear")
    cpu["_native_weighted_connection"] = weighted["_native_entry_connection"]
    connected = {mode: dict(cpu) for mode in context["classical_bindings"]}  # glue: one CPU entry family per connected mode
    context.update(classical_bindings=connected, classical_explicit_cpu=True,
                   classical_metric_vendor=context["vendor"], vendor="cpu")
    return entry, context


def _archive_npy_dtypes():
    # Package-import metadata for the NumPy-free archive reader. The native
    # owner replaces these with dtype objects if the caller loads NumPy.
    return {"<f4": "<f4", "<f8": "<f8", "<i4": "<i4", "<i8": "<i8",
            "<u4": "<u4", "<u1": "<u1", "<f2": "<f2", "=f4": "<f4",
            "=f8": "<f8", "=i4": "<i4", "=i8": "<i8", "=u4": "<u4",
            "|u1": "<u1", "|b1": "<u1"}


def _numpy_free_context():
    # glue: the admission types and Array entries of a NumPy-free install,
    # the NumPy-free subset of the Sequential context.
    from collections import OrderedDict, defaultdict
    from pathlib import PosixPath, PurePosixPath
    import ctypes
    import mmap
    import sys
    from array import array
    from . import _backend
    from ._array import Array, SUPPORTED_DTYPES, _ARRAY_CONTEXT
    array_fields = {name: vars(Array)[name].__get__ for name in ("_mv", "_store", "_base", "_pin", "_addr", "_readonly", "shape", "dtype", "ndim", "size", "nbytes", "itemsize", "strides", "order")}  # glue: retain native slot descriptors once at package import
    array_storage_slots = _ARRAY_CONTEXT["from_buffer_slots"]  # glue: reuse the complete native storage descriptor inventory retained at import
    return {
        "array_storage_slots": array_storage_slots, "array_storage_dtypes": SUPPORTED_DTYPES,
        # the carrier a public fitted view's ndarray is based on (bindings/native_array_view_pack.mojo `_pinned_ndarray`)
        "array_interface_class": _ARRAY_CONTEXT["interface_class"],
        "mapping_types": (dict, OrderedDict, defaultdict), "defaultdict_class": defaultdict,
        "native_bytes_type": bytes, "native_bytearray_type": bytearray,
        "native_default_factories": (list, tuple, dict, OrderedDict, defaultdict, bool, int, float, str, bytes, bytearray),
        "native_value_types": (type(None), str, bytes, bytearray, bool, int, float, range, Array, array, PosixPath,
                               PurePosixPath, type(iter([])), type(iter(())), type(iter(range(0))), type(reversed([]))),
        "buffer_owner_types": (type(None), bytes, bytearray, array, mmap.mmap),
        # Large zero host buffers that may never be touched (the sequence
        # optimizers' state copies): a private anonymous mapping, zero filled
        # by the kernel on first touch (bindings/sequence_optimizer_native_door.mojo seq_array).
        "native_mmap_type": mmap.mmap, "native_mmap_private": mmap.MAP_PRIVATE,
        # The base of a native output store (a raw ctypes array class):
        # admission accepts a ctypes array class made directly from it with no
        # Python buffer hook (bindings/sequential_admission_door.mojo).
        "ctypes_array_base": ctypes.Array,
        "scalar_types": (), "integer_types": (int,), "array_fields": array_fields,
        "array_type": array, "array_class": Array, "backend_fields": vars(_backend), "vendor": _backend.vendor(),
        "buffer_codes": {("b", 1): "b", ("i", 1): "b", ("i", 2): "h", ("i", 4): "i",
                         ("i", 8): "q", ("u", 1): "B", ("u", 2): "H", ("u", 4): "I",
                         ("u", 8): "Q", ("f", 2): "H", ("f", 4): "f", ("f", 8): "d"},
        "int64_min": -(2 ** 63), "int64_max": 2 ** 63 - 1, "uint64_max": 2 ** 64 - 1,
        "modules": sys.modules,
    }


#: The compiled doors `classical_native_call` forwards to (2026-11-07 host
#: split, docs/build/HOT_GROUPS.md sections 6 and 9), in the order of the
#: native door numbers `OP_DOOR_TREES` .. `OP_DOOR_PARALLEL`
#: (bindings/native_operation_codes.mojo): the export name each door runs,
#: which is also the key the native door reads it under in the shared host
#: owner's namespace (bindings/classical_native_pack.mojo `classical_door_call`).
#: Which family connects which door is NOT kept here: it is the native table
#: `classical_glue_doors`, read once by `connect_doors`. tools/lane_select.py
#: reads this tuple to name a door's owner (`door_owner_evidence`) and does not
#: count its names as evidence of this file.
_DOOR_ENTRIES = ("trees_native_call",                 # OP_DOOR_TREES
                 "family_native_call",                # OP_DOOR_FAMILY (the kernel release family)
                 "composition_native_call",           # OP_DOOR_COMPOSITION (lane host-split-1)
                 "family_cluster_native_call",        # OP_DOOR_CLUSTER (lane family-host-split-1)
                 "family_metrics_native_call",        # OP_DOOR_METRICS
                 "family_linalg_native_call",         # OP_DOOR_LINALG
                 "family_parallel_native_call")       # OP_DOOR_PARALLEL

#: glue family -> the door numbers of its set, read once from the compiled
#: table (`connect_doors`); None until the first family connects a door.
_DOOR_SETS = None
#: The glue families whose doors are connected (once per process each).
_DOORS_CONNECTED = set()


def connect_doors(*families):
    """Connect the host bindings behind the doors of the named glue families
    (bindings/native_operation_codes.mojo `classical_glue_doors`: "trees",
    "composition", "kernel", "cluster", "metrics", "linalg",
    "parallel", "family"), once per family per process, at the import of the
    family's module and never on a call (lane family-door-1, 2026-11-28).

    WHY. The door of an operation is one entry of the shared host owner's
    namespace, read there by the native classical door on each call (one
    dictionary read, as the connection-context read before). The first
    connection context of ANY family connected all seven door owners and put
    their entries in every context, because a context is copied by the
    families that share it; so every classical lane loaded seven host
    binaries. Now the doors are not in any context: the native door reads the
    one namespace, which `_host_import_aliases` edits in place when an owner
    connects, so a context copied at any time sees every door connected at any
    time, and each family connects only its own set. A meta-estimator's member
    of another family needs no door in the meta-estimator's set: the member's
    class exists only once its family module was imported, which connected
    that family's set.

    The first call hands the shared host owner's namespace to the native door
    and reads the whole table (operation "door_sets", one call). Callers spell
    the family names as literals: tools/lane_select.py reads them."""
    # glue: import-time connection, once per family
    global _DOOR_SETS
    wanted = tuple(family for family in families if family not in _DOORS_CONNECTED)  # glue: the fixed family names of one module, at its import
    if not wanted:
        return
    # The generated copy of host_surface.HOST_IMPORT_ALIASES (lane host-surface-1), the table
    # `_host_import_aliases` connects from, so the manifest is not executed here.
    from . import _host_routes
    from ._host_import_aliases import _HUB, connect_owners
    from ._native_host_owner import _binding
    if _DOOR_SETS is None:
        module = _binding()._module
        _DOOR_SETS = module.classical_native_call(None, "door_sets", (vars(module),), {})
    owner_of = {name: spec["binding"] for spec in _host_routes.HOST_IMPORT_ALIASES.get(_HUB, ())  # glue: fixed import-time native ABI metadata
                for name in spec["functions"]}
    owners = []
    for family in wanted:  # glue: the fixed family names of one module, at its import
        doors = _DOOR_SETS.get(family)
        if doors is None:
            raise ValueError(f"mojolearn: {family!r} is not a glue family of the compiled door table "
                             "(bindings/native_operation_codes.mojo classical_glue_doors)")
        for door in doors:  # glue: the fixed doors of one family
            owner = owner_of.get(_DOOR_ENTRIES[door])
            if owner is None:
                raise ImportError(f"mojolearn: no runtime owner serves {_DOOR_ENTRIES[door]} "
                                  "(host_surface.HOST_IMPORT_ALIASES); rebuild the complete host layout")
            if owner not in owners:
                owners.append(owner)
    # A forward of the names just resolved: tools/lane_select.py and
    # tools/test_host_owner_loads.py read the families at the callers.
    connect_owners(*owners)
    _DOORS_CONNECTED.update(wanted)


def _state_context():
    # glue: connect compiled entries and exact native buffer classes once
    from types import BuiltinFunctionType, MethodDescriptorType, WrapperDescriptorType, ModuleType, MemberDescriptorType
    import io
    import os
    import sys
    from ._native_loaded_modules import PATH_TYPES, PATH_BASES
    from . import _backend
    from .exceptions import NotFittedError
    from ._native_classical_warnings import connect_warnings

    # Both import orders use the same native admission setup. Do not copy
    # Sequential's cached context or install a Python first-call callback.
    context = _numpy_free_context()
    from ._native_owner_lifetime import connect_owner_context
    connect_owner_context(context)
    context["archive_npy_dtypes"] = _archive_npy_dtypes()
    context.update(not_fitted_class=NotFittedError, not_fitted_doc=NotFittedError.__doc__,
                   not_fitted_function_type=type(_reduce_not_fitted),
                   native_module_type=ModuleType, not_fitted_bridges=_ERROR_BRIDGES,
                   not_fitted_reduce=_reduce_not_fitted, not_fitted_restore=_restore_not_fitted,
                   active_not_fitted_class=NotFittedError)
    context.update(connect_warnings())
    # TOMBSTONE (lane family-door-1, 2026-11-28): `context.update(_classical_doors(_binding))`, which connected all
    # seven door owners at the first context of any family and copied their entries into every context. The native
    # door reads them from the shared host owner's namespace; each family connects its own set (`connect_doors`).
    archive_types = (io.BytesIO, io.FileIO, io.BufferedReader, io.BufferedWriter, io.BufferedRandom)
    # CPython 3.14 builds builtin C types as heap types, so the former `__flags__ & 512`
    # (heap-type) test no longer tells a subclass from the builtin (2026-11-12, MAX 26.7 pixi env).
    archive_mmap = context["owner_mmap_class"]
    if (type(archive_mmap) is not type
            or archive_mmap.__module__ != "mmap" or archive_mmap.__name__ != "mmap"
            or not isinstance(archive_mmap.__new__, BuiltinFunctionType)
            or not isinstance(archive_mmap.__init__, WrapperDescriptorType)):
        raise TypeError("classical archives require the native mmap owner")
    if not isinstance(io.open, BuiltinFunctionType):
        raise TypeError("classical archives require native binary file opening")
    archive_methods = []
    for cls in archive_types:  # glue: cache exact native file descriptors at ABI connection
        methods = {}
        for name in ("read", "readinto", "readable", "fileno", "write", "seek", "tell", "flush", "close"):  # glue: validate native descriptor origin once
            entry = getattr(cls, name)
            if not isinstance(entry, (MethodDescriptorType, WrapperDescriptorType)):
                raise TypeError(f"classical archives require native {cls.__name__}.{name}")
            methods[name] = entry
        if cls is io.BytesIO:
            entry = cls.getbuffer
            if not isinstance(entry, MethodDescriptorType):
                raise TypeError("classical archives require native BytesIO.getbuffer")
            methods["getbuffer"] = entry
        archive_methods.append(methods)
    context.update(archive_file_types=archive_types, archive_file_methods=tuple(archive_methods),
                   archive_python_minor=sys.version_info.minor, archive_python_micro=sys.version_info.micro,
                   archive_open=io.open, archive_bytes_type=bytes, archive_bytearray_type=bytearray,
                   archive_memoryview_type=memoryview, archive_attribute_error=AttributeError,
                   archive_path_types=PATH_TYPES,
                   archive_path_bases=PATH_BASES,
                   archive_path_member_type=MemberDescriptorType,
                   archive_unicode_decode_error=UnicodeDecodeError, archive_unicode_encode_error=UnicodeEncodeError)
    return context


#: The model fields the classical door admits on a LinearRegression or Ridge call.
_CLASSICAL_FIELDS = ("numeric_mode", "device", "fit_intercept", "alpha", "solver", "normalize",
                     "coef_", "intercept_", "n_features_in_",
                     "_mojolearn_fitted", "_mojolearn_fitting")


def _connect_base():
    # glue: the part of the classical connection that names no estimator class
    # and loads no estimator binding (lane host-glue-finish-1, 2026-11-28): the
    # admission state, the doors, and every key `connect` sets, with the class
    # keys empty. The tables (`classical_kinds`, `classical_bindings`,
    # `classical_metrics`) are created here and only ever filled IN PLACE
    # (`_connect_tables`, `_connect_classes`), so a context copied from this
    # one before the linear classes connect holds the same tables.
    import os
    import sys
    context = _state_context()
    context.update(classical_kinds={}, classical_getframe=sys._getframe)
    context.update(ridge_class=None, linear_class=None, classical_bindings={},
                   classical_metrics={}, environment=os.environ._data,
                   ridge_name="Ridge", linear_name="LinearRegression",
                   ridge_saved_names=(), linear_saved_names=(),
                   classical_fields=_CLASSICAL_FIELDS)
    return context


def _connect_classes(context, ridge_class, linear_class):
    # glue: enter the connected classes in the context's own tables (in place)
    # and return the class keys, for the caller to store.
    kinds = context["classical_kinds"]
    kinds[ridge_class] = True
    if linear_class is not None:
        kinds[linear_class] = False
    return dict(
        ridge_class=ridge_class, linear_class=linear_class,
        ridge_name=ridge_class.__name__, linear_name="LinearRegression" if linear_class is None else linear_class.__name__,
        ridge_saved_names=tuple(cls.__name__ for cls in ridge_class.__mro__),  # glue: preserve the declared saved-estimator ancestry
        linear_saved_names=() if linear_class is None else tuple(cls.__name__ for cls in linear_class.__mro__))  # glue: preserve the declared saved-estimator ancestry


def _connect_tables(context, tsqr):
    # glue: connect the linear estimators' compiled entries of both numeric
    # modes into the context's tables, in place, once at setup; `tsqr` also
    # connects LinearRegression's TSQR table (the x_linear image's own, lane
    # untangle-loads-2: it was `_mojolearn_x_decomp`'s). Linear family only: `connect`
    # and `connect_public_classes` (`linear_model`); a decomposition bridge
    # never calls it (`connect_shared`).
    from types import BuiltinFunctionType
    from . import _backend
    connected = context["classical_bindings"]
    metric_bindings = context["classical_metrics"]
    selected = _backend.default_mode()
    for mode in (selected, "fast" if selected == "identical" else "identical"):  # glue: native ABI connection at setup only
        try:
            estimator = _backend.binding("_mojolearn_estimators", mode)
            linear = _backend.binding("_mojolearn_x_linear", mode)
            # TOMBSTONE: the retained Python-callable cells of the estimators binding (`ridge_fit`, `ols_fit`,
            # `ols_predict`, the `lm_*` helpers, `py2mojo_rows` and ten optional ones; no reader: fit, predict and
            # score call the published native table through the connection owner, resolved once per estimator)
            # deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at bc0418b70a.
            entries = _native_table_cells(estimator, "estimators")
            weighted = _native_table_cells(linear, "x_linear")
            entries["_native_weighted_connection"] = weighted["_native_entry_connection"]
            if tsqr:
                try:
                    entries["tsqr"] = _tsqr_cells(linear)
                except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
                    entries["tsqr"] = type(error).__name__ + ": " + str(error)
            connected[mode] = entries
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            connected[mode] = type(error).__name__ + ": " + str(error)
        try:
            metrics = _backend.binding("_mojolearn_x_metrics", mode)
            metric_entries = _native_table_cells(metrics, "x_metrics")
            name = "metrics_program_native_api_v1"
            entry = getattr(metrics, name)
            if not isinstance(entry, BuiltinFunctionType):
                raise TypeError(f"classical score requires compiled {name}")
            metric_entries[name] = entry
            metric_bindings[mode] = metric_entries
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as error:
            metric_bindings[mode] = type(error).__name__ + ": " + str(error)


def connect(ridge_class, linear_class=None):
    # glue: connect compiled entries and exact native buffer classes once.
    # The same steps in the same order as before the three parts above were
    # named: the admission state, the estimator tables, the class keys, then
    # the owner's entry.
    global _ERROR_ENTRY, _ERROR_CONTEXT
    from ._native_host_owner import _binding
    context = _connect_base()
    _connect_tables(context, linear_class is not None)
    context.update(_connect_classes(context, ridge_class, linear_class))
    _ERROR_ENTRY, _ERROR_CONTEXT = _binding()._module.classical_native_call, context
    return _ERROR_ENTRY, context


def connect_shared():
    """The classical connection with no estimator class and no estimator
    table in it: the admission state and the empty class tables of
    `_connect_base`. The decomposition bridges copy it for their own contexts
    (`_native_decomp_bridge`, `_native_pca_bridge`, `_native_ipca_bridge`,
    `_native_tsvd_bridge`); they passed Ridge and LinearRegression to
    `connect` for the class keys, which no decomposition owner reads, and so
    imported `linear_model` (lane host-glue-finish-1, 2026-11-28).

    It also filled the linear estimators' tables of both modes (`_connect_tables`:
    the estimators and x_linear images, LinearRegression's TSQR image and the
    x_metrics score table), which no decomposition owner reads either: their
    only readers are the linear doors (providers/python/linear_route_boundary_door.mojo
    `classical_bindings`, linear_score_boundary_unpack.mojo and
    member_linear_boundary_door.mojo `classical_metrics`, bindings/qn_native_door.mojo),
    whose contexts `linear_model` connects itself (`connect_public_classes`).
    Every decomposition process therefore loaded the linear family's images
    and every decomposition lane recorded on a linear change; removed (lane
    post090-vsplit-C, 2026-12-01). A decomposition family import now loads no
    estimator image here; nothing runs on a call either way."""
    # glue: import-time connection, once per family context
    global _ERROR_ENTRY, _ERROR_CONTEXT
    from ._native_host_owner import _binding
    context = _connect_base()
    _ERROR_ENTRY, _ERROR_CONTEXT = _binding()._module.classical_native_call, context
    return _ERROR_ENTRY, context


def connect_neutral():
    """The classical owner's entry and its context before any estimator class
    is connected (`_classical_owner`, lane host-glue-finish-1, 2026-11-28):
    every family's saved-model and CPU-inference operation is called with this
    one context, so it is built by a module that imports no family.
    `connect_public_classes` enters LinearRegression and Ridge in it when
    `linear_model` is imported. Loads no estimator binding."""
    # glue: import-time connection, once per process
    global _ERROR_ENTRY, _ERROR_CONTEXT
    from types import BuiltinFunctionType, MethodType
    try:
        context = _connect_base()
        from ._native_host_owner import _binding
        module = _binding()._module
        entry = module.classical_native_call
        attribute_entry = module.classical_attribute_call
        descriptor_entry = module.classical_attribute_descriptor
    except ImportError as error:
        return _unavailable(error)
    if not isinstance(entry, BuiltinFunctionType) or not isinstance(attribute_entry, BuiltinFunctionType) \
            or not isinstance(descriptor_entry, BuiltinFunctionType):
        raise TypeError("public classical methods require compiled ABI entries")
    descriptor = descriptor_entry(MethodType(attribute_entry, context))
    context.update(classical_attribute_descriptor=descriptor, classical_public_layouts={},
                   classical_public_installed=True)
    _ERROR_ENTRY, _ERROR_CONTEXT = entry, context
    return entry, context


def connect_public_classes(entry, context, ridge_class, linear_class, publish):
    """Connect the public LinearRegression and Ridge classes in the neutral
    owner's context (`connect_neutral`), once, at `linear_model`'s import: the
    estimator tables of both modes, the class keys and the two classes' native
    attribute descriptor and layouts. `publish(keys)` stores the class keys in
    the context and in every context already copied from it. Returns the
    entry and context `linear_model` holds (the neutral pair; the unavailable
    pair when the owner is not built, as `connect_public` returned)."""
    # glue: import-time connection, once per process
    if "classical_unavailable" in context:
        return entry, context
    try:
        _connect_tables(context, True)
    except ImportError as error:
        return _unavailable(error)
    publish(_connect_classes(context, ridge_class, linear_class))
    descriptor = context["classical_attribute_descriptor"]
    for cls in (ridge_class, linear_class):  # glue: the two public classes
        cls.__getattribute__ = descriptor
        context["classical_public_layouts"][cls] = _layout(cls, descriptor)
    return entry, context


#: The CPU binaries `device="cpu"` runs on a GPU installation: the estimators
#: host (fit and predict entries), the x_linear host (Ridge's weighted solve)
#: LinearRegression's TSQR table is the x_linear host's too (lane
#: untangle-loads-2, 2026-12-02: it was the decomposition host's).
_CPU_DEVICE_HOSTS = ("_mojolearn_estimators_host", "_mojolearn_x_linear_host")
_CPU_DEVICE_METRICS_HOST = "_mojolearn_x_metrics_host"


def connect_cpu_device(context):
    """Register the CPU entry family of `device="cpu"` beside the device
    family (`context["classical_bindings"]`): its host images load at the
    first device="cpu" admission beside a GPU set (fx-audit 9), never at
    import (`_native_family_bridge.cpu_load_later`); an estimator restored
    without construction connects it at its first CPU route
    (providers/python/linear_route_boundary_door.mojo). Nothing in a CPU-only
    process."""
    # glue: import-time registration, once
    if "classical_bindings" not in context or context["vendor"] == "cpu":
        return
    # The table is one dictionary made now and filled in place by the load:
    # the family contexts copied from this one at import (decomposition, PCA,
    # IPCA, TSVD: `dict(shared)`) hold the same dictionary, so they see it.
    holder = context.setdefault("classical_cpu_bindings", {})
    from ._native_family_bridge import cpu_load_later
    cpu_load_later(context, lambda: _load_cpu_device(holder))


def _load_cpu_device(holder):
    """Connect the CPU entry family of `device="cpu"` once, into `holder`
    (the context's `classical_cpu_bindings`), beside the device family.

    Each host binary publishes its native entry table when it initializes;
    the compiled owner resolves an estimator's route against the device
    table or this one, once per estimator
    (providers/python/linear_route_boundary_door.mojo). In a CPU-only process
    the selected family already is the CPU family and nothing is loaded.
    A host binary that is not built is kept as its refusal text, said when a
    `device="cpu"` estimator first runs."""
    # glue: load the CPU images once and retain their canonical connection owners
    from . import _backend
    if "identical" in holder:
        return
    errors = (ImportError, AttributeError, TypeError, ValueError, RuntimeError)
    estimators, linear = _CPU_DEVICE_HOSTS
    try:
        cpu = _native_table_cells(_backend.load_host_module(estimators), "estimators")
        linear_module = _backend.load_host_module(linear)
        weighted = _native_table_cells(linear_module, "x_linear")
        cpu["_native_weighted_connection"] = weighted["_native_entry_connection"]
        try:
            cpu["tsqr"] = _tsqr_cells(linear_module)
        except errors as error:
            cpu["tsqr"] = type(error).__name__ + ": " + str(error)
        # `score` of a device="cpu" estimator runs its R^2 program on the CPU
        # metrics table (providers/python/metrics_route_boundary_door.mojo).
        try:
            cpu["metrics"] = _native_table_cells(_backend.load_host_module(_CPU_DEVICE_METRICS_HOST), "x_metrics")
        except errors as error:
            cpu["metrics"] = type(error).__name__ + ": " + str(error)
    except errors as error:
        cpu = type(error).__name__ + ": " + str(error)
    holder["identical"] = cpu


def _layout(cls, attribute_descriptor):
    # glue: class-definition metadata the native attribute lookup reads; only
    # native descriptors and plain functions (whose binding is C) are bound.
    from types import (FunctionType, GetSetDescriptorType, MemberDescriptorType,
                       MethodDescriptorType, WrapperDescriptorType)
    mro = type.__dict__["__mro__"].__get__(cls)
    dictionaries = tuple(type.__dict__["__dict__"].__get__(base) for base in mro)  # glue: read class metadata once
    if type(cls) is not type or any(type(base) is not type for base in mro):  # glue: ordinary class layout admission
        raise TypeError("native classical models require ordinary Python classes")
    fields_descriptor = next((fields["__dict__"] for fields in dictionaries if "__dict__" in fields), None)  # glue: the instance dictionary member
    if type(fields_descriptor) is not GetSetDescriptorType:
        raise TypeError("native classical models require a native instance dictionary")
    names = {}
    for fields in dictionaries:  # glue: class lookup precedence
        for name, value in fields.items():  # glue: class attribute metadata
            names.setdefault(name, value)
    bindings = {}
    native = (GetSetDescriptorType, MemberDescriptorType, MethodDescriptorType, WrapperDescriptorType)
    for name, value in names.items():  # glue: bindable descriptor origin
        if type(value) in native or (attribute_descriptor is not None and value is attribute_descriptor) or type(value) is FunctionType:
            bindings[name] = (value, value.__get__)
        elif type(value) in (classmethod, staticmethod) and type(value.__func__) is FunctionType:
            bindings[name] = (value, value.__get__)
    layout = {"mro": mro, "fields_descriptor": fields_descriptor,
              "fields_get": fields_descriptor.__get__, "bindings": bindings,
              "attribute_error": AttributeError}
    if _IMPORT_LAYOUTS is not None:
        _IMPORT_LAYOUTS.append(layout)
    return layout


# Layouts taken while the package imports, before the native constructor and
# setter installers replace __init__/set_params on their classes (the neighbor
# query, host inference and other module-level connections run first).
# refresh_installed_members rebinds those members once, then stops recording.
_IMPORT_LAYOUTS = []


def arm_import_layouts():
    """Collect the layouts taken while a family imports (lane
    lazy-family-import): `_families` arms this when the outermost package
    import begins; `refresh_installed_members` rebinds and disarms it."""
    global _IMPORT_LAYOUTS
    if _IMPORT_LAYOUTS is None:
        _IMPORT_LAYOUTS = []


def refresh_installed_members(names=("__init__", "set_params")):
    # glue: called once by the package after every constructor/setter installer
    # and before any later snapshot; a stale binding would refuse the native
    # constructor as an unconnected descriptor.
    from types import FunctionType
    global _IMPORT_LAYOUTS
    layouts, _IMPORT_LAYOUTS = _IMPORT_LAYOUTS, None
    for layout in layouts or ():  # glue: import-time class layouts, once
        bindings = layout["bindings"]
        dictionaries = tuple(type.__dict__["__dict__"].__get__(base) for base in layout["mro"])  # glue: read class metadata once
        for name in names:  # glue: the fixed installer-replaced member names
            if name not in bindings:
                continue
            value = next((fields[name] for fields in dictionaries if name in fields), None)  # glue: class lookup precedence
            if type(value) is FunctionType and value is not bindings[name][0]:
                bindings[name] = (value, value.__get__)


def _unavailable(error):
    # glue: an install without the compiled owner keeps the package
    # importable; these classes then explain what is missing. (NumPy is
    # optional: without it the owner connects and returns Arrays.)
    message = f"mojolearn: LinearRegression and Ridge are unavailable: {error}"

    def unavailable(*args):
        raise ModuleNotFoundError(message, name=getattr(error, "name", None))
    return unavailable, {"classical_unavailable": message}


def connect_public(ridge_class, linear_class):
    """Connect the compiled owner of the public LinearRegression and Ridge
    classes once, at import; returns its entry and context."""
    from types import BuiltinFunctionType, MethodType
    try:
        entry, context = connect(ridge_class, linear_class)
        from ._native_host_owner import _binding
        module = _binding()._module
        attribute_entry = module.classical_attribute_call
        descriptor_entry = module.classical_attribute_descriptor
    except ImportError as error:
        return _unavailable(error)
    if not isinstance(entry, BuiltinFunctionType) or not isinstance(attribute_entry, BuiltinFunctionType) \
            or not isinstance(descriptor_entry, BuiltinFunctionType):
        raise TypeError("public classical methods require compiled ABI entries")
    descriptor = descriptor_entry(MethodType(attribute_entry, context))
    context.update(classical_attribute_descriptor=descriptor, classical_public_layouts={},
                   classical_public_installed=True)
    for cls in (ridge_class, linear_class):  # glue: the two public classes
        cls.__getattribute__ = descriptor
        context["classical_public_layouts"][cls] = _layout(cls, descriptor)
    return entry, context


def register_subclass(cls, context):
    """Connect a subclass of LinearRegression or Ridge when it is defined."""
    if context is None or "classical_attribute_descriptor" not in context:
        return
    host = context.get("classical_host_context")
    target = context
    if host is not None and any(issubclass(cls, base) for base in host["classical_kinds"]):  # glue: the two host classes
        target = host
    target["classical_kinds"][cls] = issubclass(cls, context["ridge_class"])
    try:
        context["classical_public_layouts"][cls] = _layout(cls, context["classical_attribute_descriptor"])
    except TypeError:
        # A class the native lookup cannot admit is refused when it is used.
        target["classical_kinds"].pop(cls, None)


def connect_host_public(host_ridge_class, host_linear_class, context, helpers):
    """Connect the explicit CPU host classes beside the public ones."""
    if "classical_attribute_descriptor" not in context:
        return
    entry, host_context = connect_host(host_ridge_class, host_linear_class, helpers)
    for cls in (host_ridge_class, host_linear_class):  # glue: the two host classes
        context["classical_kinds"].pop(cls, None)
    host_context.update(classical_public_layouts=context["classical_public_layouts"],
                        classical_public_installed=True,
                        classical_attribute_descriptor=context["classical_attribute_descriptor"],
                        classical_host_estimators={"Ridge": host_ridge_class,
                                                   "LinearRegression": host_linear_class})
    for cls in (host_ridge_class, host_linear_class):  # glue: the two host classes
        context["classical_public_layouts"][cls] = _layout(cls, context["classical_attribute_descriptor"])
    context["classical_host_context"] = host_context
