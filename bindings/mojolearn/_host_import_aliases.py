# SPDX-License-Identifier: Apache-2.0
"""Connect fixed native module aliases once, before public APIs retain entries.

The shared host owner (`_mojolearn_tokenizer_host`) keeps a native refusal
under every entry a runtime owner serves; connecting an owner replaces those
refusals with the owner's compiled entries (host_surface.HOST_IMPORT_ALIASES).

WHEN an owner is connected (lane host-owner-load-1, 2026-11-28). Until then
the load of the shared host owner connected all fifteen owners, so
`import mojolearn` opened every family's host image.
  * The owners `host_surface.HOST_IMPORT_ALIASES_AT_LOAD` names are connected
    when the shared host owner itself loads (`connect`, called by
    `_backend.load_host_module`): the classical owner, whose attribute
    descriptor the package's own class connections read and which registers
    the Python types the later owners' entries allocate.
  * Every other owner is connected when the glue of its own family is first
    imported: that module calls `connect_owners("<owner binding>")` at import,
    BEFORE it reads an entry of that owner. Once per process and never on a
    call path: a later call returns at the first set lookup.
A module that reads an entry without connecting its owner retains the native
refusal, which raises by name when called; tools/test_host_owner_loads.py
checks every package file statically. tools/lane_select.py reads the same
calls (`_BINDING_CALLS`) to decide which owners a lane loads, so the owner
names are spelled as literals at every call.
"""
import os
from types import BuiltinFunctionType, ModuleType

# The generated copy of the manifest's alias tables (tools/host_routes_table.py),
# so the package import never reads host_surface.py (lane host-surface-1).
from . import _host_routes

#: The shared host owner the runtime owners are connected into.
_HUB = "_mojolearn_tokenizer_host"

#: (shared host owner, owner binding) connected so far: its entries published,
#: or its binary recorded missing. Fixed for the process, as before: adding a
#: previously missing binary requires a fresh process.
_CONNECTED = set()


def _at_load(basename):
    """The owner bindings connected when `basename` itself loads; None is
    every owner (a manifest that does not name the split)."""
    table = getattr(_host_routes, "HOST_IMPORT_ALIASES_AT_LOAD", None)
    if table is None:
        return None
    return table.get(basename, ())


def _publish(basename, module, wanted):
    # Import setup only. Successful aliases are the native objects themselves,
    # so no Python function chooses or forwards a public product operation.
    from . import _backend

    fields = vars(module)
    pending, missing, done = {}, [], []
    for spec in _host_routes.HOST_IMPORT_ALIASES.get(basename, ()):  # glue: fixed import-time native ABI metadata
        owner_name = spec["binding"]
        if (basename, owner_name) in _CONNECTED or (wanted is not None and owner_name not in wanted):
            continue
        done.append(owner_name)
        if not os.path.isfile(_backend.host_module_path(owner_name)):  # import-time: import-time existence check for the native alias owner
            # The legacy module's native refusal entries keep metadata import
            # available. Connected entries are fixed for this process; adding
            # a previously missing binary requires a fresh process.
            missing.append(owner_name)
            continue
        owner = _backend.load_host_module(owner_name)  # import-time: import-time connection of the canonical native alias owner
        if type(owner) is not ModuleType:
            raise ImportError(f"native alias owner {owner_name} is not an extension module")
        source = vars(owner)
        for name in spec["functions"]:  # glue: retain verified compiled entry objects once, without wrappers
            entry = source.get(name)
            if type(entry) is not BuiltinFunctionType:
                raise ImportError(f"native alias owner {owner_name} requires compiled {name}")
            pending[name] = entry
        for name in spec["types"]:  # glue: alias the existing registered type object; never register it again
            owner_type = source.get(name)
            if type(owner_type) is not type:
                raise ImportError(f"native alias owner {owner_name} has no registered type {name}")
            pending[name] = owner_type
    # Publish only after every present owner of this connection has passed
    # the complete inventory. Exact module dictionaries avoid module-level
    # __getattr__ callbacks.
    fields.update(pending)
    fields["_mojolearn_missing_import_owners"] = tuple(fields.get("_mojolearn_missing_import_owners", ())) + tuple(missing)
    _CONNECTED.update((basename, owner_name) for owner_name in done)  # glue: the owners of this connection, once


def connect(basename, module):
    """Called once by `_backend.load_host_module` when the shared host owner
    `basename` loads: check its ownership ABI against every owner's spec, then
    connect the owners that load with it (`_at_load`)."""
    if type(module) is not ModuleType:
        raise ImportError("native import aliases require an exact extension module")
    fields = vars(module)
    for spec in _host_routes.HOST_IMPORT_ALIASES.get(basename, ()):  # glue: fixed import-time native ABI metadata
        marker = fields.get(spec["marker"])
        if type(marker) is not BuiltinFunctionType or marker() != spec["abi"]:
            # An older tokenizer registers TreesResident itself. Refuse before
            # loading its new owner, which would register the same type twice.
            raise ImportError("the tokenizer native ownership ABI is outdated; rebuild the complete host layout")
    fields.pop("_mojolearn_missing_import_owners", None)
    _publish(basename, module, _at_load(basename))


def connect_owners(*owners):
    """Connect the named runtime owners into the shared host owner: called at
    import by the glue of the owners' own family, before it reads an entry.
    The owners that load with the shared host owner are connected first (the
    load below), so the types a later owner's entries allocate are registered.
    An owner whose binary is not built keeps its native refusals, which raise
    by name on use; an owner whose inventory is incomplete raises ImportError
    here, at its family's import."""
    for owner_name in owners:  # glue: the fixed owner names of one family module, at its import
        if (_HUB, owner_name) not in _CONNECTED:
            break
    else:
        return
    from . import _backend
    known = {spec["binding"] for spec in _host_routes.HOST_IMPORT_ALIASES.get(_HUB, ())}  # glue: fixed owner inventory
    for owner_name in owners:  # glue: the fixed owner names of one family module, at its import
        if owner_name not in known:
            raise ImportError(f"mojolearn: {owner_name} is not a runtime owner of {_HUB} (host_surface.HOST_IMPORT_ALIASES)")
    module = _backend.load_host_module(_HUB)  # import-time: the shared host owner, loaded once by the package
    _publish(_HUB, module, frozenset(owners))


def connect_all():
    """Connect every runtime owner: the set the shared host owner's load
    connected before lane host-owner-load-1. `_families.load_all` calls it, so
    `python -m mojolearn` (verify and the other commands) and every worker
    process run on the same connected set as before."""
    from . import _backend
    module = _backend.load_host_module(_HUB)  # import-time: the shared host owner, loaded once by the package
    _publish(_HUB, module, None)
