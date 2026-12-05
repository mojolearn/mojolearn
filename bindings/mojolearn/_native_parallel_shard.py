# SPDX-License-Identifier: Apache-2.0
"""Import-time connection of the Python-sharded multi-GPU drivers' native
owner (bindings/parallel_shard_native_door.mojo, on the native local process
pool). Each driver module registers its fixed classes, entries and contexts
here at its import; each public driver is then one call into it."""
from . import _native_process  # noqa: F401  (connects the native process pool)
from . import _backend
from ._native_host_owner import _binding
from ._host_import_aliases import connect_owners as _connect_owners

# The parallel owner, at this module's import (lane host-owner-load-1).
_connect_owners("_mojolearn_runtime_parallel_host")
_native_parallel_shard = _binding()._module.parallel_shard_call


def _connect_binding(name, required, optional=(), host=False):
    # Connection only, before any operation or worker request. Resolve lazy
    # host proxies here and retain the exact compiled module. The native
    # owners admit only that module: they read its dictionary natively (never
    # a module __getattr__) and accept only builtin entries it owns, so a
    # copied module was refused by every worker ("native provider requires
    # compiled entry prepare_targets") and lost entries such as
    # kernel_methods_api_v1 that the owners read beyond the listed ones.
    from types import BuiltinFunctionType, ModuleType
    try:
        if host:
            # The CPU twin beside the device set (vdv-gaps, 2026-11-24): a
            # device='cpu' member's host pool merges and decodes on the CPU
            # images. A CPU-only process has none: its own set is the CPU one.
            from ._native_family_bridge import _connect_cpu_binding
            connected = _connect_cpu_binding(_backend, name)
            if len(connected) == 1:
                raise ImportError(connected[0])
            module = connected[0]
        else:
            module = _backend.binding(name, "identical")
            module = _backend.exact_host_module(module)  # import-time: the CPU-only facade resolved to its compiled host module once
        if type(module) is not ModuleType:
            raise ImportError(f"parallel native binding requires the compiled {name} module")
        fields = vars(module)
        for key in required:  # glue: import-time check of a fixed set of compiled binding entries
            entry = fields.get(key)
            if entry is None:
                raise AttributeError(f"compiled {name} has no entry {key}")
            if type(entry) is not BuiltinFunctionType or entry.__self__ is not module:
                raise TypeError(f"parallel native binding requires compiled {name}.{key}")
        return module
    except (ImportError, AttributeError) as error:
        # A partial install stays importable; its native door reports this
        # error when the corresponding family is actually requested.
        return str(error)


# The worker bindings, table keys and their CPU twins the owner reads (`worker_bindings`, `table_keys`,
# `host_worker_bindings`, `host_table_keys`). This module connects the family-neutral base image only
# (`_mojolearn`: label codes, gathers, the forest offset merge and the reference top-k merge); each driver module
# adds its own family's images when it registers (`register(worker_bindings=..., table_keys=...)`), so a driver of
# one family does not load the others' (lane untangle-bridges-2, 2026-12-02: this table named the kernel, GP,
# neighbors, density and IVF images, and every driver's lane loaded all of them). The owner keeps these dict
# objects (`tables.update`); a later register adds to the same objects. A worker process imports every driver
# module (`_native_parallel_shard_worker.py`), so it holds every family's entries.
_WORKER_BINDINGS = {
    "_mojolearn": _connect_binding(
        "_mojolearn", ("prepare_targets", "gather_i64", "gather_f64")),
    "neighbors_base": _connect_binding(
        "_mojolearn", ("knn_classify", "knn_regress"),
        ("knn_index_prepare", "knn_index_release", "knn_classify_resident", "knn_regress_resident")),
}


def _table_keys():
    # glue: once at import, the (tier, vendor) key of the base image whose native table the owner calls
    # (core/parallel_entry_table.mojo: forest offset merge, reference top-k merge). An absent key makes the native
    # caller refuse when that family is actually requested. The IVF key is parallel_ivf.py's (`ivf_table_keys`).
    from ._native_table_key import connected_key
    return {"base": connected_key("_mojolearn")}


_TABLE_KEYS = _table_keys()

#: The CPU twins the parent reads for a host pool (a device='cpu' member in
#: a process with a GPU set): the base binding the parent itself calls (GP
#: label codes) and the key of the base CPU image; the GP twin and the IVF
#: key are their drivers' (parallel_gaussian_process.py, parallel_ivf.py). On
#: a CPU-only install no member is routed there (its own set is already the
#: CPU one): the entries hold the refusal words.
_HOST_WORKER_BINDINGS = {
    "_mojolearn": _connect_binding("_mojolearn", ("prepare_targets", "gather_i64", "gather_f64"), host=True),
}


def _host_table_key(name):
    # glue: once at import, the (tier, vendor) key of the CPU image NAME whose table the host pool's merges
    # call; loading the twin records its key (_native_table_key). None on a CPU-only install.
    if _backend._CPU_ONLY is not None:
        return None
    from ._native_table_key import key_of
    module = _connect_binding(name, (), host=True)
    return None if isinstance(module, str) else key_of(module)


_HOST_TABLE_KEYS = {"base": _host_table_key("_mojolearn")}

# TOMBSTONE: PLAN_BINDINGS (dead code: the tuple of every binding exporting device_plan_* that the retired
# verify --par placement witness read; no reader since a417309926) deleted 2026-12-02 by lane untangle-bridges-2;
# code recoverable at its parent commit.


def register(worker_bindings=None, table_keys=None, host_worker_bindings=None, host_table_keys=None, **fixed):
    """Add one driver module's fixed tables to the owner, once, at import; its own family's worker images and
    table keys (and their CPU twins) join the shared ones."""
    # glue: import-time connection of compiled entries, classes and contexts.
    # Every driver's owner reads the family owners' shared `context` (array
    # types, codes, classes); it was registered only by the neighbors drivers,
    # so fit_scaler, the IVF shards and the GP classifier refused ("has no
    # context") in a process that had not imported those (fb6-smoke census).
    from ._native_family_bridge import shared_context
    _WORKER_BINDINGS.update(worker_bindings or {})
    _TABLE_KEYS.update(table_keys or {})
    _HOST_WORKER_BINDINGS.update(host_worker_bindings or {})
    _HOST_TABLE_KEYS.update(host_table_keys or {})
    _native_parallel_shard('register', dict(fixed, worker_bindings=_WORKER_BINDINGS,
                                          table_keys=_TABLE_KEYS, host_worker_bindings=_HOST_WORKER_BINDINGS,
                                          host_table_keys=_HOST_TABLE_KEYS, context=shared_context()))
