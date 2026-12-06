# SPDX-License-Identifier: Apache-2.0
# Setup/ownership boundary (door) for explicitly named native execution ABIs.
# No unwrapping of arbitrary Python functions, extension layouts or signatures.
# The Python pins (module, capsule, factory) live here; the typed record they
# keep valid (table entry, ABI name, call counts, workspace) and every call on
# it live in core/neural_descriptor_run.mojo, reached by the
# provider id word (`neural_descriptor_provider_id`).
from std.ffi import c_int
from std.collections import Dict
from std.python import Python, PythonObject
from bindings.native_owner_registry_pack import borrowed_native_owner
from std.python._cpython import GILReleased, PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.native_loaded_module_door import native_loaded_module, native_namespace_string_keys, shared_dict_watch, shared_dict_epoch
from bindings.py_cpython_table import cpython_table
from bindings.native_class_admission_door import dict_keys_admitted, dict_keys_admit, class_watch_ready
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.entry_table import entry_table_same_call
from core.image_identity import (
    ImageIdentity, image_identity_read, image_identity_answers,
    image_identity_provider_words, image_identity_provider_entry, IMAGE_PROVIDER_FOUND, IMAGE_PROVIDER_ABI_DIFFERS,
    image_identity_gpu_word,
)
from core.neural_descriptor_run import (
    NeuralDescriptorRecord, neural_descriptor_record_admit,
    neural_descriptor_record_call, neural_descriptor_reserved_begin, neural_descriptor_reserved_operation,
    neural_descriptor_reserved_end, neural_descriptor_admitted_find, neural_descriptor_admitted_store,
    NEURAL_DESCRIPTOR_ADMITTED_HIT,
)
from core.device_work_lock import device_work_at
from checks.vendor import COMPILED_VENDOR


# The neural doors' dispatch, fixed at build time (lane flag-native-dispatch-gate,
# 2026-11-15). Every neural door (CausalLM admission, standalone Transformer /
# Mamba blocks, Mamba decode sessions, Samba primitives, Transformer decode host
# arm) connects its native descriptor table once at construction/admission and
# calls the compiled entries through it: no CPython call per token or layer.
# Before, `getenv("MOJOLEARN_NEURAL_NATIVE_DISPATCH")` chose this at run time
# with default "0" in every door except CausalLM (default "1"), read per call
# in neural_block_execution and _use_native_generation_engine, so the default
# install looked each entry up by name and called it through CPython per token
# (and Samba's resident forward found no primitive provider: 280f95c150). Both
# arms run the same numerical functions with the same words
# (experiments/neural_native_dispatch_20261027/README.md): no bit change.
# The B arm (the by-name CPython entry calls) and the build constant
# NEURAL_NATIVE_DISPATCH that selected it are deleted: native dispatch is the
# one form.
# TOMBSTONE: MOJOLEARN_NEURAL_NATIVE_DISPATCH_OFF (removed without measurement: plumbing, rule 2026-11-22; the by-name CPython entry calls ran the same compiled entries with the same words) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NEURAL_NATIVE_DISPATCH_OFF.patch; record in docs/TOMBSTONES.md.

struct NeuralDescriptorProvider(Movable, Writable):
    # Door-side pins only: the compiled module, its capsule (which borrows the
    # table) and the factory entry. `record` holds the typed record in a
    # one-element heap list, so its address (the provider id word) is stable
    # while this provider is alive.
    var module: PythonObject
    var capsule: PythonObject
    var factory: PythonObject
    var record: List[NeuralDescriptorRecord]

    def __init__(out self, module: PythonObject, capsule: PythonObject, factory: PythonObject, var name: String, entry: NativeDescriptorCall, operation_count: Int = 6) raises:
        self.module = module
        self.capsule = capsule
        self.factory = factory
        self.record = List[NeuralDescriptorRecord]()
        self.record.append(NeuralDescriptorRecord(name^, entry, operation_count))
        # THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): a provider whose IMAGE is a GPU image
        # (its published identity record's vendor; core/image_identity.mojo) holds the device's lock in its core
        # calls (core/neural_descriptor_run.mojo); the table address is resolved here, once per connection. An image
        # that published no record is judged by this door's own binding (COMPILED_VENDOR): a host provider reached
        # from a GPU binding then holds it too, never unsafe, it only waits behind that device's work.
        var gpu = image_identity_gpu_word(Int(module._obj_ptr))
        if gpu == 1 or (gpu < 0 and COMPILED_VENDOR != "none"):
            self.record[0].work = device_work_at(1)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("NeuralDescriptorProvider(", self.record[0].name, ", calls=", self.record[0].calls, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def neural_descriptor_provider_id(provider: PythonObject) raises -> Int:
    """The provider id word: the address of the typed record
    (neural_descriptor_run.mojo) inside this pinned provider. Valid while the
    caller keeps `provider` alive; RUN code executes on it with no Python."""
    return Int(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record.unsafe_ptr())


def neural_descriptor_capsule(mut name: String, entries: List[NativeDescriptorCall]) raises -> PythonObject:
    # Shared table export for every engine. The caller MUST retain the name
    # and entries in module-global native storage for the entire image lifetime;
    # PyCapsule borrows both addresses and does not own or free either allocation.
    if len(entries) != 1:
        raise Error("native provider: a v1 descriptor table has one dispatch entry")
    return _neural_descriptor_capsule_at(Int(entries.unsafe_ptr()), Int(name.as_c_string_slice().unsafe_ptr()))


def _neural_descriptor_capsule_at(table: Int, name: Int) raises -> PythonObject:
    # PyCapsule_New over a table address and a NUL-terminated name address (the
    # same two words a factory passes; pointers travel as address words under the
    # C ABI, bindings/py_cpython_table.mojo). The capsule borrows both, with no
    # destructor; the caller guarantees they live for the image (lane IDR: shared
    # with `neural_descriptor_image_provider`).
    ref cpy = Python().cpython()
    var capsule = cpy.lib.get_function[PyObjectPtr]("PyCapsule_New")(table, name, PyObjectPtr())
    if not capsule:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=capsule)


def _neural_descriptor_keys(fields: PythonObject, string_type: PythonObject) raises:
    # Admit ALL live keys before any keyed read. The shared native iterator
    # neither constructs dict.keys()/list objects nor hashes caller keys.
    if not native_namespace_string_keys(fields._obj_ptr, string_type):
        raise Error("TypeError: neural provider metadata keys require exact strings")


def _neural_descriptor_dictionary(fields: PythonObject, bi: PythonObject) raises:
    if py_type(fields) is not bi.dict:
        raise Error("TypeError: neural provider metadata requires an exact dictionary")
    _neural_descriptor_keys(fields, bi.str)


def _neural_descriptor_module_fields(module: PythonObject, bi: PythonObject) raises -> PythonObject:
    # The caller has already admitted an exact module, so these are its native
    # dictionary fields. Reuse its current builtins connection through this
    # GIL-held, callback-free admission rather than reconnecting per helper.
    ref cpy = Python().cpython()
    var raw = cpython_table()[].PyModule_GetDict(module._obj_ptr)
    if not raw:
        raise cpy.unsafe_get_error()
    var fields = PythonObject(from_owned=cpy.Py_NewRef(raw))
    _neural_descriptor_keys(fields, bi.str)
    return fields


def _neural_descriptor_entry_fields(entries: PythonObject, bi: PythonObject) raises -> PythonObject:
    var cls = py_type(entries)
    if cls is py_type(bi):
        return _neural_descriptor_module_fields(entries, bi)
    elif cls is native_loaded_module("types").SimpleNamespace:
        ref cpy = Python().cpython()
        var raw = cpython_table()[].PyObject_GenericGetDict(entries._obj_ptr, PyObjectPtr())
        if not raw:
            raise cpy.unsafe_get_error()
        var fields = PythonObject(from_owned=raw)
        _neural_descriptor_keys(fields, bi.str)
        return fields
    else:
        raise Error("TypeError: neural provider entries require a native module or namespace")


def _neural_descriptor_function_owner(function: PythonObject) raises -> PyObjectPtr:
    # Callers first admit an exact native function (or its retained identity).
    # The public CPython API reads its borrowed owner directly: no __self__
    # attribute resolution or temporary owned PythonObject on the check path.
    # This neither inspects extension layout nor skips current owner checks.
    ref cpy = Python().cpython()
    var owner = cpython_table()[].PyCFunction_GetSelf(function._obj_ptr)
    if not owner and cpy.PyErr_Occurred():
        raise cpy.unsafe_get_error()
    _ = function
    return owner


def _neural_descriptor_module_fields_once(module: PythonObject, bi: PythonObject) raises -> PythonObject:
    # The module dictionary, with its key walk done once per module identity:
    # a primitive operation resolves its entry on every call, and walking the
    # whole binding namespace each time repeated the same verdict. The walk
    # runs again whenever the module, its dictionary or the dictionary size
    # changes. An inserted key changes the size; only a same-step delete plus
    # insert keeps it, which no Mojolearn code does to a compiled binding's
    # namespace (filled once at module init). Exact per-edit detection would
    # need CPython dict watchers (3.12+), recorded as owed for the 3.10 floor.
    ref cpy = Python().cpython()
    var raw = cpython_table()[].PyModule_GetDict(module._obj_ptr)
    if not raw:
        raise cpy.unsafe_get_error()
    var fields = PythonObject(from_owned=cpy.Py_NewRef(raw))
    # Python >= 3.12: the dictionary watcher reports every edit and the
    # deallocation of the namespace, so the verdict is exact and a recycled
    # address never matches (lane p3-neural-blocks). The integer record
    # below is the fallback only where watchers are unavailable.
    if dict_keys_admitted(fields):
        return fields
    if class_watch_ready():
        _neural_descriptor_keys(fields, bi.str)
        dict_keys_admit(fields)
        return fields
    var module_address = Int(module._obj_ptr)
    var dict_address = Int(raw)
    var size = len(fields)
    var slot = neural_descriptor_admitted_find(module_address, dict_address, size)
    if slot == NEURAL_DESCRIPTOR_ADMITTED_HIT:
        return fields
    _neural_descriptor_keys(fields, bi.str)
    neural_descriptor_admitted_store(slot, module_address, dict_address, size)
    return fields


struct NeuralDescriptorEntries(Defaultable, Movable):
    # The typed entry table per module (lane ne3-c-blocks-embedding, row
    # N140): every entry `neural_descriptor_entry` admitted, keyed by
    # (module address, entry name), with the module namespace's address and
    # its dictionary-watch epoch at admission. The record holds the entry
    # strongly; an admitted entry's owner IS the module, so the module stays
    # alive with it and its address cannot be recycled. A hit is served
    # while the watched namespace's epoch is unchanged: any insertion,
    # replacement or deletion of a key bumps it (CPython >= 3.12 dictionary
    # watcher, bindings/native_loaded_module.mojo shared_dict_watch), so a
    # replaced entry is admitted again with the full checks. Where watchers
    # are unavailable (3.10 / 3.11) nothing is kept and every call takes the
    # full path, as before.
    var keys: Dict[String, Int]
    var modules: List[Int]
    var dicts: List[Int]
    var epochs: List[Int]
    var entries: List[PythonObject]

    def __init__(out self):
        self.keys = Dict[String, Int]()
        self.modules = List[Int]()
        self.dicts = List[Int]()
        self.epochs = List[Int]()
        self.entries = List[PythonObject]()


# Shared by every Mojo extension in the process: bump the name's version
# whenever NeuralDescriptorEntries' layout changes.
comptime NEURAL_DESCRIPTOR_ENTRIES = SharedSlot[NeuralDescriptorEntries, "MojolearnNeuralDescriptorEntriesV2"]

#: entries kept at once (memory reasoning: a few hundred compiled entries per
#: process across every binding; past this the table starts over).
comptime NEURAL_DESCRIPTOR_ENTRIES_MAX = 4096


def _neural_entry_key(module_address: Int, name: String) -> String:
    return String(module_address) + ":" + name


def _neural_entry_cached(module: PythonObject, name: String) raises -> PythonObject:
    """The admitted entry `name` of `module` while its namespace is
    unchanged, else None. Native words only on a hit: no builtins fetch, no
    new Python str, no namespace read."""
    var g = NEURAL_DESCRIPTOR_ENTRIES.get_or_create_ptr()
    var address = Int(module._obj_ptr)
    var found = g[].keys.find(_neural_entry_key(address, name))
    if not found:
        return PythonObject(None)
    var i = found.value()
    if g[].modules[i] != address or shared_dict_epoch(g[].dicts[i]) != g[].epochs[i]:
        return PythonObject(None)
    return g[].entries[i]


def _neural_entry_keep(module: PythonObject, fields: PythonObject, name: String, entry: PythonObject) raises:
    """Keep an entry that just passed the full admission, when the module's
    namespace can be watched (else nothing is kept)."""
    if not shared_dict_watch(fields._obj_ptr):
        return
    var g = NEURAL_DESCRIPTOR_ENTRIES.get_or_create_ptr()
    var address = Int(module._obj_ptr)
    var dict_address = Int(fields._obj_ptr)
    var epoch = shared_dict_epoch(dict_address)
    var key = _neural_entry_key(address, name)
    var found = g[].keys.find(key)
    if found:
        var i = found.value()
        g[].modules[i] = address
        g[].dicts[i] = dict_address
        g[].epochs[i] = epoch
        g[].entries[i] = entry
        return
    if len(g[].entries) >= NEURAL_DESCRIPTOR_ENTRIES_MAX:
        # Start over (a released entry is a compiled function whose module
        # stays loaded: no Python code runs).
        g[].entries.clear()
        g[].keys = Dict[String, Int]()
        g[].modules.clear()
        g[].dicts.clear()
        g[].epochs.clear()
    g[].keys[key] = len(g[].entries)
    g[].modules.append(address)
    g[].dicts.append(dict_address)
    g[].epochs.append(epoch)
    g[].entries.append(entry)


def neural_descriptor_entry(module: PythonObject, name: String, required: Bool = True) raises -> PythonObject:
    # Read an exact module dictionary, never its optional Python __getattr__.
    # Metadata/ownership doors must be compiled entries too; provider execution
    # alone would not prevent callbacks during admission or readback.
    # Row N140: an entry admitted before, from a namespace not edited since,
    # is served from the typed entry table (NeuralDescriptorEntries).
    var kept = _neural_entry_cached(module, name)
    if kept is not None:
        return kept
    var bi = native_loaded_module("builtins")
    if py_type(module) is not py_type(bi):
        raise Error("TypeError: native provider requires an exact compiled module")
    # One borrowed keyed read of the admitted namespace (every key an exact
    # str, so no caller hash or equality hook runs), not a bound `dict.get`
    # method call per primitive operation (lane perf-provider-cache).
    var fields = _neural_descriptor_module_fields_once(module, bi)
    var key = PythonObject(name)
    ref cpy = Python().cpython()
    var raw = cpy.PyDict_GetItemWithError(fields._obj_ptr, key._obj_ptr)
    if not raw and cpy.PyErr_Occurred():
        raise cpy.unsafe_get_error()
    var entry = PythonObject(from_borrowed=raw) if raw else PythonObject(None)
    if entry is None and not required:
        return entry
    if entry is None or py_type(entry) is not py_type(bi.len) or _neural_descriptor_function_owner(entry) != module._obj_ptr:
        raise Error("TypeError: native provider requires compiled entry " + name)
    _neural_entry_keep(module, fields, name, entry)
    return entry


def neural_descriptor_module_fields(module: PythonObject) raises -> PythonObject:
    """The live namespace of an exact module, its key walk done once per
    module identity (`_neural_descriptor_module_fields_once`): every key an
    exact str, so a keyed read runs no caller hash or equality hook. Unlike
    `neural_descriptor_entry` it returns the namespace itself, for doors that
    read plain values (a mode word) or several entries from one module
    without copying the whole dictionary per call (N192)."""
    var bi = native_loaded_module("builtins")
    if py_type(module) is not py_type(bi):
        raise Error("TypeError: native provider requires an exact compiled module")
    return _neural_descriptor_module_fields_once(module, bi)


def neural_descriptor_connect(factory: PythonObject, var name: String, operation_count: Int = 6) raises -> PythonObject:
    if operation_count < 1:
        raise Error("native provider: operation_count must be positive")
    var bi = native_loaded_module("builtins")
    if py_type(factory) is not py_type(bi.len):
        raise Error("TypeError: neural native ABI factory must be a compiled extension entry")
    var raw_module = _neural_descriptor_function_owner(factory)
    # Cold connection owns the module reference; reuse/admission comparisons
    # above/below only need borrowed pointer identity while factory is pinned.
    var module = PythonObject(None)
    if raw_module:
        module = PythonObject(from_owned=Python().cpython().Py_NewRef(raw_module))
    if py_type(module) is not py_type(bi):
        raise Error("TypeError: neural native ABI factory must retain its extension module")
    # Lifetime belongs to the execution owner, which can use
    # neural_descriptor_reuse. A global weak-key record containing this
    # provider would retain factory through provider.factory and never expire.
    return _neural_descriptor_connect_new(factory, module, name, operation_count)


struct NeuralDescriptorConnections(Defaultable, Movable):
    # Providers connected once per process (lane perf-provider-cache,
    # 2026-11-06), keyed by (module, factory entry, ABI name, operation
    # count). Each record holds its module, factory and provider strongly: a
    # loaded extension module is never unloaded, so the retention costs
    # nothing, and holding them makes the identity compare sound. A replaced
    # factory entry (read from the live module namespace on every call) or a
    # replaced module misses and connects again, with the same refusals.
    var modules: List[PythonObject]
    var factories: List[PythonObject]
    var names: List[String]
    var counts: List[Int]
    var providers: List[PythonObject]

    def __init__(out self):
        self.modules = List[PythonObject]()
        self.factories = List[PythonObject]()
        self.names = List[String]()
        self.counts = List[Int]()
        self.providers = List[PythonObject]()


# The named global may be shared by every Mojo extension in the process:
# bump the name's version whenever NeuralDescriptorConnections' layout, or the
# layout of the NeuralDescriptorProvider it holds, changes (V3: typed record
# split out of the provider).
comptime NEURAL_DESCRIPTOR_CONNECTIONS = SharedSlot[NeuralDescriptorConnections, "MojolearnNeuralDescriptorConnectionsV3"]


def neural_descriptor_connect_once(module: PythonObject, factory_name: String, var name: String,
                                   operation_count: Int = 6) raises -> PythonObject:
    """The provider of `module`'s compiled factory `factory_name` for ABI
    `name`, connected on first use and reused while the module's live
    namespace still holds the same factory entry. The entry read
    (`neural_descriptor_entry`) runs every call, so a replaced entry or module
    reconnects and refuses exactly as `neural_descriptor_connect` does."""
    if operation_count < 1:
        raise Error("native provider: operation_count must be positive")
    var factory = neural_descriptor_entry(module, factory_name)
    var g = NEURAL_DESCRIPTOR_CONNECTIONS.get_or_create_ptr()
    for i in range(len(g[].modules)):  # small-loop(connected providers): a few compiled extension modules per process, never data
        if (g[].modules[i] is module and g[].factories[i] is factory and g[].names[i] == name
                and g[].counts[i] == operation_count):
            return g[].providers[i]
    var provider = neural_descriptor_connect(factory, name, operation_count)
    _neural_descriptor_connection_store(module, factory, name, operation_count, provider)
    return provider


def _neural_descriptor_connection_store(module: PythonObject, factory: PythonObject, name: String,
                                        operation_count: Int, provider: PythonObject) raises:
    # One record per (module, ABI name, operation count): a stale record of
    # the same module/ABI (a replaced factory entry) is overwritten in place.
    var g = NEURAL_DESCRIPTOR_CONNECTIONS.get_or_create_ptr()
    var slot = -1
    for i in range(len(g[].modules)):  # small-loop(connected providers): replace a stale record of the same module/ABI
        if g[].modules[i] is module and g[].names[i] == name and g[].counts[i] == operation_count:
            slot = i
            break
    if slot >= 0:
        g[].factories[slot] = factory
        g[].providers[slot] = provider
        return
    if len(g[].modules) >= 64:
        g[].modules.clear()
        g[].factories.clear()
        g[].names.clear()
        g[].counts.clear()
        g[].providers.clear()
    g[].modules.append(module)
    g[].factories.append(factory)
    g[].names.append(name)
    g[].counts.append(operation_count)
    g[].providers.append(provider)


def neural_descriptor_connect_factory_once(factory: PythonObject, var name: String,
                                           operation_count: Int = 6) raises -> PythonObject:
    """The provider of the compiled `factory` for ABI `name`, connected on
    first use and reused while the same factory object is retained in the
    process record (the record holds it strongly, so its identity is sound).
    For doors that hold the factory itself (an admitted entry record) rather
    than its module namespace; `neural_descriptor_connect_once` is the
    namespace form. A first or replaced factory connects with the same
    refusals as `neural_descriptor_connect` (N188: the training tape connected
    a fresh 41-operation provider on every forward)."""
    if operation_count < 1:
        raise Error("native provider: operation_count must be positive")
    # A HIT READS NO MODULE (lane gs-fix-4, 2026-11-26). The record holds each connected factory strongly, so an
    # identity match IS the object whose type was tested when it connected: the hit needs neither the builtins
    # module nor the type compare. The loaded-module read ran first on every call, so a device array's finalizer
    # (bindings/optimizer_device_native_door.mojo device_finalize -> optimizer_provider_entries) read
    # sys.modules['builtins'] on every release; with that entry gone the read refused, the finalizer's error went
    # to the unraisable hook (Python frames inside a native cleanup) and the buffer was not freed
    # (test_training_device_native_finalizer import_shutdown[explicit] on the L40S). Every optimizer and neural
    # call through this door also drops one admitted-module stamp check per call.
    var g = NEURAL_DESCRIPTOR_CONNECTIONS.get_or_create_ptr()
    for i in range(len(g[].modules)):  # small-loop(connected providers): a few compiled extension modules per process, never data
        if g[].factories[i] is factory and g[].names[i] == name and g[].counts[i] == operation_count:
            if g[].modules[i]._obj_ptr == _neural_descriptor_function_owner(factory):
                return g[].providers[i]
    var bi = native_loaded_module("builtins")
    if py_type(factory) is not py_type(bi.len):
        raise Error("TypeError: neural native ABI factory must be a compiled extension entry")
    var provider = neural_descriptor_connect(factory, name, operation_count)
    var module = provider.downcast_value_ptr[NeuralDescriptorProvider]()[].module
    _neural_descriptor_connection_store(module, factory, name, operation_count, provider)
    return provider


def _neural_descriptor_connect_new(factory: PythonObject, module: PythonObject, var name: String, operation_count: Int) raises -> PythonObject:
    var capsule = py_call(factory)
    ref cpy = Python().cpython()
    if cpy.lib.get_function[c_int]("PyCapsule_IsValid")(
        capsule._obj_ptr, name.as_c_string_slice().unsafe_ptr()) == 0:
        raise Error("neural native ABI: invalid capsule or version")
    var raw = cpy.lib.get_function[Optional[MutPointer[UInt8, MutUntrackedOrigin]]]("PyCapsule_GetPointer")(
        capsule._obj_ptr, name.as_c_string_slice().unsafe_ptr())
    if not raw:
        raise cpy.unsafe_get_error()
    var table = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=Int(raw.value()))
    return PythonObject(alloc=NeuralDescriptorProvider(module, capsule, factory, name^, table[0], operation_count))


def neural_descriptor_reuse(previous: PythonObject, factory: PythonObject, name: String, operation_count: Int = 6) raises -> PythonObject:
    if operation_count < 1:
        raise Error("native provider: operation_count must be positive")
    # Caller admits this exact compiled factory before entering here. Retain
    # factory identity as well as its module: swapping an ABI entry on the same
    # module must reconnect, even if the facade/canonical module did not change.
    if previous is not None:
        var held = previous.downcast_value_ptr[NeuralDescriptorProvider]()
        if held[].factory is factory and held[].module._obj_ptr == _neural_descriptor_function_owner(factory) and held[].record[0].name == name and len(held[].record[0].calls) == operation_count:
            return previous
    return neural_descriptor_connect(factory, name, operation_count)


def neural_descriptor_image_provider(previous: PythonObject, module: PythonObject, factory: String, var name: String,
                                     operation_count: Int = 6) raises -> PythonObject:
    """The provider of `module`'s capsule factory `factory` for ABI `name`, built from the identity record the
    module published (core/image_identity.mojo, found by the module object's address) without calling the factory
    (lane IDR, wave 6): the same table entry and a capsule over the same two addresses the factory's capsule
    carries. `previous` (the provider the caller kept, or None) is returned when it already holds that entry of
    that module under the same ABI name and operation count, where `neural_descriptor_reuse` returned it. None when
    the module published no record or its record names no such factory: the caller then takes its by-name path.
    Refusals are the old connection's: a non-positive count, and an ABI name other than the table's ("invalid
    capsule or version"). The lookup reads the registry in place (no allocation); a hit allocates nothing more.
    The provider's `factory` pin is the module's own compiled factory entry, read from its namespace once per
    BUILD (never on a reuse hit; `_neural_descriptor_image_factory`), so a by-name door handed this provider
    keeps it exactly as it keeps a provider the factory connected (lane AIDR)."""
    if operation_count < 1:
        raise Error("native provider: operation_count must be positive")
    # THE KEPT PROVIDER FIRST (round 1 COST, lane R1-SHR, finding F2 of lane NN): the block door calls this on
    # every forward, backward and step; the registry read below takes the registry's spin lock and scans every
    # published record. A provider kept for this same module object, ABI name and operation count holds the entry
    # that module's record names: a record is published once, at the module's init, for the module object the
    # registry pins (core/image_identity.mojo `image_identity_register`), and is never replaced by another entry.
    # So the kept provider is returned with no registry read, as the reuse test below returned it after one.
    if previous is not None:
        var kept = previous.downcast_value_ptr[NeuralDescriptorProvider]()
        if kept[].module is module and kept[].record[0].name == name and len(kept[].record[0].calls) == operation_count:
            return previous
    var words = image_identity_provider_words(Int(module._obj_ptr), factory, name)
    if words.status != IMAGE_PROVIDER_FOUND and words.status != IMAGE_PROVIDER_ABI_DIFFERS:
        return PythonObject(None)
    var entry = image_identity_provider_entry(words)
    if previous is not None:
        var held = previous.downcast_value_ptr[NeuralDescriptorProvider]()
        if (held[].module is module and held[].record[0].name == name and len(held[].record[0].calls) == operation_count
                and entry_table_same_call(held[].record[0].entry, entry)):
            return previous
    if words.status != IMAGE_PROVIDER_FOUND:
        raise Error("neural native ABI: invalid capsule or version")
    var capsule = _neural_descriptor_capsule_at(words.table, words.name)
    var pin = _neural_descriptor_image_factory(module, factory)
    return PythonObject(alloc=NeuralDescriptorProvider(module, capsule, pin, name^, entry, operation_count))


def _neural_descriptor_image_factory(module: PythonObject, factory: String) raises -> PythonObject:
    # The factory pin of a provider built from an image's record (lane AIDR, wave 6 audit). Before, the pin was
    # the module itself, which no factory object is: a by-name door (`neural_descriptor_reuse` keeps a provider
    # only when it holds the very factory it is handed) then called the factory and allocated a new provider on
    # every use where it does not store the result back (transformer_decode_pyapi_door.mojo, the host decode
    # session open reads `_native_block_provider_cache`, which neural_training_selection fills from the record).
    # Now the pin is the module's own compiled entry of that name, read from its namespace here, once per
    # provider BUILD (never on a reuse hit), so both paths keep each other's providers. An entry that is absent
    # or not this module's compiled function (a replaced namespace entry) pins the module, as before: a by-name
    # door then connects by name, as it did.
    # `module` is the registered module object (the caller found its record), so PyModule_GetDict cannot fail.
    var raw = cpython_table()[].PyModule_GetDict(module._obj_ptr)
    if not raw:
        return module
    var fields = PythonObject(from_borrowed=raw)
    var entry = py_get(fields, factory)
    # PyCFunction_GetSelf refuses anything that is not a compiled function (a SystemError, fetched and cleared
    # by `_neural_descriptor_function_owner`'s raise): such an entry, or one owned by another object, pins the
    # module.
    try:
        if module._obj_ptr == _neural_descriptor_function_owner(entry):
            return entry
    except:
        pass
    return module


def neural_descriptor_cached(
    fields: PythonObject, entries: PythonObject, slot: String, factory: String, name: String, eligible: Bool,
) raises -> PythonObject:
    # Construction/admission ONLY, never call this resolver from token/layer loops.
    # A later native binding replacement reconnects rather than reusing a
    # stale table/image.
    var bi = native_loaded_module("builtins")
    _neural_descriptor_dictionary(fields, bi)
    var entry_fields = _neural_descriptor_entry_fields(entries, bi)
    var canonical = py_get(entry_fields, "canonical", entries)
    var binding_key = slot + "_binding"
    if py_contains(fields, slot) and py_get(fields, binding_key) is canonical:
        return fields[slot]
    # The `<slot>_enabled` field that captured MOJOLEARN_NEURAL_NATIVE_DISPATCH
    # per owner is gone, and so is the build switch that replaced it.
    var result = PythonObject(None)
    # Lane IDR (wave 6): the image's identity record (core/image_identity.mojo) answers the mode word and the
    # factory's table when `entries` (the module object) published one answering the stem; else by name.
    var image = ImageIdentity()
    var stem = String("training") if factory == "neural_primitives_api_v1" else String("mamba")
    if eligible and image_identity_read(Int(entries._obj_ptr), image) and image_identity_answers(image, stem):
        if image.mode == 1:
            result = neural_descriptor_image_provider(PythonObject(None), entries, factory, name,
                29 if factory == "neural_primitives_api_v1" else 6)
            if result is None:
                result = neural_descriptor_connect(py_get(entry_fields, factory), name,
                    29 if factory == "neural_primitives_api_v1" else 6)
    elif eligible:
        var mode_name = "training_numeric_mode" if factory == "neural_primitives_api_v1" else "mamba_numeric_mode"
        var mode_entry = py_get(entry_fields, mode_name)
        if py_type(mode_entry) is not py_type(bi.len):
            raise Error("TypeError: neural native ABI mode entry must be compiled")
        if Int(py=py_call(mode_entry)) == 1:
            result = neural_descriptor_connect(py_get(entry_fields, factory), name,
                29 if factory == "neural_primitives_api_v1" else 6)
    py_setitem(fields, slot, result)
    py_setitem(fields, binding_key, canonical)
    return result


def _neural_descriptor_admit_entry(provider: PythonObject, factory: PythonObject) raises:
    var owner = provider.downcast_value_ptr[NeuralDescriptorProvider]()
    var bi = native_loaded_module("builtins")
    if py_type(factory) is not py_type(bi.len) or _neural_descriptor_function_owner(factory) != owner[].module._obj_ptr:
        raise Error("TypeError: native state admission requires the provider's compiled entry")


def neural_descriptor_construct(provider: PythonObject, factory: PythonObject) raises -> PythonObject:
    # A no-argument compiled state constructor is lifetime admission only;
    # subsequent computation uses the descriptor table rather than this door.
    _neural_descriptor_admit_entry(provider, factory)
    return py_call(factory)


def neural_descriptor_handle(provider: PythonObject, factory: PythonObject, value: PythonObject) raises -> Int:
    # The engine checks the exact value type. Retain value and provider for each
    # subsequent handle use; never unwrap a generic extension object layout.
    _neural_descriptor_admit_entry(provider, factory)
    var handle = Int(py=py_call(factory, value))
    if handle == 0:
        raise Error("native provider: state admission returned a null handle")
    return handle


# Lane causal-lm-sessions-native (2026-11-11): `neural_descriptor_value_handle`
# and its NeuralValueHandles cache served only the resident CausalLM session
# provider arms; those sessions are native registry handles now
# (core/causal_lm_entry_table_sessions.mojo), so both are deleted.


def neural_descriptor_matches(provider: PythonObject, canonical: PythonObject) raises -> Bool:
    # Native owner identity only: no getattr, Python callback or cache lookup.
    return provider is not None and provider.downcast_value_ptr[NeuralDescriptorProvider]()[].module is canonical


def neural_descriptor_execute(
    provider: PythonObject, operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64],
    release_gil: Bool = True,
) raises -> Int:
    var provider_id = neural_descriptor_provider_id(provider)
    try:
        return neural_descriptor_execute_id(provider_id, operation, addresses, ints, floats, release_gil)
    finally:
        # The id word does not retain the provider.
        _ = provider


def neural_descriptor_execute_id(
    provider_id: Int, operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64],
    release_gil: Bool = True,
) raises -> Int:
    """`neural_descriptor_execute` for a caller that unpacked the provider id
    once (`neural_descriptor_provider_id`) and keeps the provider pinned.
    THE DEVICE-WORK LOCK is the core call's (lane device-lock:
    `neural_descriptor_record_call` holds it with the record's address, set
    once at the provider's connection); this door releases the GIL before it
    and takes it back after it returns. Audit-tfix4's `work` argument (one
    slot read per causal request) is removed: the record carries it."""
    neural_descriptor_record_admit(provider_id, operation)
    var result = 0
    if release_gil:
        with GILReleased(Python()):
            result = neural_descriptor_record_call(provider_id, operation, addresses, ints, floats)
    else:
        # Native resource registry admission/finalization whose ownership
        # requires the admission lock uses this branch; computation keeps True.
        # The core call never touches the GIL, so holding with it held is safe.
        result = neural_descriptor_record_call(provider_id, operation, addresses, ints, floats)
    return result


def neural_descriptor_reserved_execute(
    provider: PythonObject, session_owner: PythonObject, handle: Int,
    reserve: Int, release: Int, operation: Int,
    addresses: List[Int], ints: List[Int], floats: List[Float64],
) raises -> Int:
    # Common provider ownership/GIL boundary for named tables with native
    # reservation operations. The caller obtained handle from that table's
    # checked native admission entry; no Python extension layout is inspected.
    # Reserve and release run under the GIL; the operation runs without it.
    var provider_id = neural_descriptor_provider_id(provider)
    var loan = neural_descriptor_reserved_begin(provider_id, handle, reserve, release, operation, ints)
    try:
        var result = 0
        try:
            with GILReleased(Python()):
                result = neural_descriptor_reserved_operation(provider_id, loan, operation, addresses, floats)
        except problem:
            neural_descriptor_reserved_end(provider_id, loan, release)
            raise problem
        neural_descriptor_reserved_end(provider_id, loan, release)
        return result
    finally:
        loan.release()
        _ = addresses
        _ = ints
        _ = floats
        _ = provider
        _ = session_owner


def neural_descriptor_info(provider: PythonObject) raises -> PythonObject:
    # Explicit untimed diagnostic for coverage retention; never called by the
    # executor itself. Counts record attempts, including refused native calls.
    var owner = provider.downcast_value_ptr[NeuralDescriptorProvider]()
    var counts = Python.list()
    for value in owner[].record[0].calls:  # small-loop(the admitted table's named native operations)
        _ = py_call(counts.append, value)
    return Python.tuple(PythonObject(owner[].record[0].name), counts)


struct NativeDescriptorResource(Movable, Writable):
    # Generic native registry resource. This provider and its compiled image
    # outlive the handle; context is opaque native metadata for that engine's
    # close operation, not a guessed extension object layout.
    var provider: PythonObject
    var handle: Int
    var close_operation: Int
    var context: List[Int]

    def __init__(out self, provider: PythonObject, handle: Int, close_operation: Int, var context: List[Int]):
        self.provider = provider
        self.handle = handle
        self.close_operation = close_operation
        self.context = context^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("NativeDescriptorResource(open=", self.handle != 0, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def close(mut self) raises:
        var handle = self.handle
        self.handle = 0
        if handle != 0:
            var addresses: List[Int] = [handle]
            _ = neural_descriptor_execute(self.provider, self.close_operation, addresses,
                self.context, List[Float64](), False)

    def __deinit__(deinit self):
        if self.handle != 0:
            try:
                var addresses: List[Int] = [self.handle]
                _ = neural_descriptor_execute(self.provider, self.close_operation, addresses,
                    self.context, List[Float64](), False)
            except:
                pass


def neural_descriptor_adopt(provider: PythonObject, handle: Int, close_operation: Int,
                             var context: List[Int]) raises -> PythonObject:
    var owner = NativeDescriptorResource(provider, handle, close_operation, context^)
    # RAII closes the native resource if boxing/registration fails.
    return PythonObject(alloc=owner^)


def neural_descriptor_resource_handle(value: PythonObject, context: List[Int]) raises -> Int:
    var owner = value.downcast_value_ptr[NativeDescriptorResource]()
    if len(owner[].context) != len(context):
        raise Error("TypeError: native resource belongs to another registry")
    for i in range(len(context)):  # driver-loop: over retained native resource identity words
        if owner[].context[i] != context[i]:
            raise Error("TypeError: native resource belongs to another registry")
    return owner[].handle


def neural_descriptor_resource_close(value: PythonObject, context: List[Int]) raises:
    _ = neural_descriptor_resource_handle(value, context)
    value.downcast_value_ptr[NativeDescriptorResource]()[].close()


def neural_descriptor_provider_pins(value: Int, index: Int) abi("C") -> Int:
    # Native registry inspection only; the caller retains the exact owner.
    if value == 0 or index < -1 or index >= 2:
        return -1
    try:
        var owner = borrowed_native_owner(value)
        var native = owner.downcast_value_ptr[NeuralDescriptorProvider]()
        if index == -1:
            # Mojolearn descriptor capsules borrow native table/name storage;
            # they are created with no destructor. Do not exempt an arbitrary
            # capsule callback merely because its enclosing owner is native.
            ref cpy = Python().cpython()
            var destructor = cpy.lib.get_function[PyObjectPtr]("PyCapsule_GetDestructor")(native[].capsule._obj_ptr)
            if destructor or cpy.PyErr_Occurred():
                return -1
        var result = 2
        if index == 0:
            result = Int(native[].module._obj_ptr)
        elif index == 1:
            result = Int(native[].factory._obj_ptr)
        _ = owner
        return result
    except:
        return -1


def native_descriptor_resource_pins(value: Int, index: Int) abi("C") -> Int:
    # Native registry inspection only; the caller retains the exact owner.
    if value == 0 or index < -1 or index >= 1:
        return -1
    try:
        var owner = borrowed_native_owner(value)
        var native = owner.downcast_value_ptr[NativeDescriptorResource]()
        var result = 1
        if index == 0:
            result = Int(native[].provider._obj_ptr)
        _ = owner
        return result
    except:
        return -1
