# SPDX-License-Identifier: Apache-2.0
# Shared fitted-state and compiled-binary metadata. Import time connects the
# exact read-back entries; a public operation never calls Python _bind,
# default_mode, getattr hooks, or a Python truth/string conversion protocol.
from core.mode_answer import MODE_FAMILY_METADATA, answer_mode_word
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_cpython_table import cpython_table
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_loaded_module_door import native_loaded_module, NativeModules, native_namespace_string_keys, native_mapping_string_keys
from bindings.native_error_class import error_without_class
from bindings.native_class_admission_door import class_record, class_admit, class_watch_ready
from bindings.py_balanced import py_call, py_type, py_get, py_contains, _is_exact_dict
from bindings.optimizer_public_words_unpack import stash_python_error, optimizer_python_error, PYTHON_ERROR_PENDING
from core.shared_slot import SharedSlot
from bindings.py_keys import py_key, py_op_add
from core.device_route import DEVICE_CPU
from providers.python.device_route_boundary_door import device_admit_class, device_request, device_route_resolved
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item


# ---- from bindings/mode_keys_unpack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The mode family's held name keys and operation codes (bindings/py_keys.mojo
# has the form and its cost rule). Written by the boundary codemod of lane
# fx-boundary-core; a name the family starts to read is added in the three
# places below (field, None, fill), and the slot name keeps its V<n> until a
# wheel that holds the old layout could meet this one in a process (bump
# `V<n>` and the version together then: core/shared_slot.mojo).

comptime MODE_OPN_IS_FITTED = 0
comptime MODE_OPN_NUMERIC_MODE_USED = 1
comptime MODE_OPN_VENDOR_USED = 2
# `device` checked where the shared constructor wrapper is given one (python/mojolearn/_mode.py).
comptime MODE_OPN_DEVICE_ADMIT = 3


struct ModeKeys(Defaultable, Movable):
    # Immutable interface names only: no model, state or user data.
    var ready: Bool
    var ops: PythonObject
    var k__BINDING: PythonObject
    var k__DEFAULT_MODE: PythonObject
    var k___dict__: PythonObject
    var k___get__: PythonObject
    var k___mro__: PythonObject
    var k__bind: PythonObject
    var k__mojolearn_fitted: PythonObject
    var k__mojolearn_fitting: PythonObject
    var k__mojolearn_params_reset: PythonObject
    var k_backend_fields: PythonObject
    var k_bind: PythonObject
    var k_binding: PythonObject
    var k_error: PythonObject
    var k_legacy_mode: PythonObject
    var k_mode: PythonObject
    var k_mode_codes: PythonObject
    var k_modes: PythonObject
    var k_plans: PythonObject
    var k_route: PythonObject
    var k_vendor: PythonObject
    var k_numeric_mode: PythonObject
    var k__fit_numeric_mode: PythonObject

    def __init__(out self):
        self.ready = False
        self.ops = PythonObject(None)
        self.k__BINDING = PythonObject(None)
        self.k__DEFAULT_MODE = PythonObject(None)
        self.k___dict__ = PythonObject(None)
        self.k___get__ = PythonObject(None)
        self.k___mro__ = PythonObject(None)
        self.k__bind = PythonObject(None)
        self.k__mojolearn_fitted = PythonObject(None)
        self.k__mojolearn_fitting = PythonObject(None)
        self.k__mojolearn_params_reset = PythonObject(None)
        self.k_backend_fields = PythonObject(None)
        self.k_bind = PythonObject(None)
        self.k_binding = PythonObject(None)
        self.k_error = PythonObject(None)
        self.k_legacy_mode = PythonObject(None)
        self.k_mode = PythonObject(None)
        self.k_mode_codes = PythonObject(None)
        self.k_modes = PythonObject(None)
        self.k_plans = PythonObject(None)
        self.k_route = PythonObject(None)
        self.k_vendor = PythonObject(None)
        self.k_numeric_mode = PythonObject(None)
        self.k__fit_numeric_mode = PythonObject(None)


comptime _MODE_KEYS = SharedSlot[ModeKeys, "MojolearnModeKeysV1"]


def _mode_keys_fill(nk: UnsafePointer[ModeKeys, MutUntrackedOrigin]) raises:
    # Once per process. `ready` is set last, so a fill that raised is run
    # again whole by the next call.
    nk[].k__BINDING = py_key("_BINDING")
    nk[].k__DEFAULT_MODE = py_key("_DEFAULT_MODE")
    nk[].k___dict__ = py_key("__dict__")
    nk[].k___get__ = py_key("__get__")
    nk[].k___mro__ = py_key("__mro__")
    nk[].k__bind = py_key("_bind")
    nk[].k__mojolearn_fitted = py_key("_mojolearn_fitted")
    nk[].k__mojolearn_fitting = py_key("_mojolearn_fitting")
    nk[].k__mojolearn_params_reset = py_key("_mojolearn_params_reset")
    nk[].k_backend_fields = py_key("backend_fields")
    nk[].k_bind = py_key("bind")
    nk[].k_binding = py_key("binding")
    nk[].k_error = py_key("error")
    nk[].k_legacy_mode = py_key("legacy_mode")
    nk[].k_mode = py_key("mode")
    nk[].k_mode_codes = py_key("mode_codes")
    nk[].k_modes = py_key("modes")
    nk[].k_plans = py_key("plans")
    nk[].k_route = py_key("route")
    nk[].k_vendor = py_key("vendor")
    nk[].k_numeric_mode = py_key("numeric_mode")
    nk[].k__fit_numeric_mode = py_key("_fit_numeric_mode")
    var ops = Python.dict()
    py_op_add(ops, "is_fitted", MODE_OPN_IS_FITTED)
    py_op_add(ops, "numeric_mode_used", MODE_OPN_NUMERIC_MODE_USED)
    py_op_add(ops, "vendor_used", MODE_OPN_VENDOR_USED)
    py_op_add(ops, "device_admit", MODE_OPN_DEVICE_ADMIT)
    nk[].ops = ops
    nk[].ready = True


@always_inline
def mode_keys() raises -> UnsafePointer[ModeKeys, MutUntrackedOrigin]:
    """The family's keys: one slot fetch and one flag test. Fetch once per
    function, outside loops."""
    var nk = _MODE_KEYS.get_or_create_ptr()
    if not nk[].ready:
        _mode_keys_fill(nk)
    return nk

def _native_read(entry: PythonObject) raises -> PythonObject:
    ref cpy = Python().cpython()
    if py_type(entry) is not py_type(native_loaded_module("builtins").len):
        raise Error("TypeError: binary metadata read-back must be a compiled native entry")
    var args = Python.tuple()
    var value = cpy.PyObject_Call(entry._obj_ptr, args._obj_ptr, PyObjectPtr())
    if not value:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=value)


def _fields(model: PythonObject) raises -> PythonObject:
    # Callers without an operation handle keep their per-call module checks.
    var mods = NativeModules()
    return _fields(mods, model)


def _fields(mut mods: NativeModules, model: PythonObject) raises -> PythonObject:
    # `mods`: the operation's admitted module connections (one check per GIL
    # release window instead of one per field read).
    var b = mods.module("builtins")
    var cls = py_type(model)
    # The storage-descriptor admission depends only on the class rows: run it
    # once per class state (native_class_admission), then read the instance
    # dictionary directly.
    if class_record(mods, _STORAGE_CLASS_SLOT, cls) is not None:
        return _instance_fields(b, model)
    # Native type descriptors read actual MRO/storage, including buffers with
    # native metaclasses. They do not consult a metaclass's Python hooks.
    var nk = mode_keys()
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    for i in range(len(ancestry)):  # driver-loop: over class ancestry to reject storage protocol overrides
        var namespace = _class_fields(mods, ancestry[i])
        if py_contains(namespace, nk[].k___dict__):
            var descriptor = py_item(namespace, nk[].k___dict__)
            if (py_type(descriptor) is not py_type(py_item(b.type.__dict__, nk[].k___dict__))
                    or descriptor.__objclass__ is not ancestry[i] or String(descriptor.__name__) != "__dict__"):
                raise Error("TypeError: native metadata refuses Python dictionary properties; use ordinary instance storage")
            break
    class_admit(mods, _STORAGE_CLASS_SLOT, cls, PythonObject(True))
    return _instance_fields(b, model)


comptime _STORAGE_CLASS_SLOT = "class_instance_storage_v1"


def _fields_from_admitted_rows(mut mods: NativeModules, model: PythonObject,
                              ancestry: PythonObject, rows: List[PythonObject]) raises -> PythonObject:
    # Native public-attribute admission already checked these live class rows
    # while holding the GIL. Reuse them for storage precedence without creating
    # another MRO/proxy inventory or repeating each namespace key scan.
    var b = mods.module("builtins")
    var nk = mode_keys()
    for i in range(len(ancestry)):  # driver-loop: over already admitted class rows in storage precedence order
        var namespace = rows[i]
        if py_contains(namespace, nk[].k___dict__):
            var descriptor = py_item(namespace, nk[].k___dict__)
            if (py_type(descriptor) is not py_type(py_item(b.type.__dict__, nk[].k___dict__))
                    or descriptor.__objclass__ is not ancestry[i] or String(descriptor.__name__) != "__dict__"):
                raise Error("TypeError: native metadata refuses Python dictionary properties; use ordinary instance storage")
            break
    return _instance_fields(b, model)


def _instance_fields(b: PythonObject, model: PythonObject) raises -> PythonObject:
    ref cpy = Python().cpython()
    # This documented accessor reads the actual native instance dictionary;
    # GenericGetAttr("__dict__") could invoke a user-defined property.
    var raw = cpython_table()[].PyObject_GenericGetDict(model._obj_ptr, PyObjectPtr())
    if not raw:
        raise cpy.unsafe_get_error()
    var fields = PythonObject(from_owned=raw)
    # fx-cnn-layers (2026-11-18): the exact-dict test of bindings/py_balanced
    # (`py_get` uses it: the type of a C-created dict, its address held once
    # per process). It read `builtins.dict` by name and made a class object
    # per instance-dictionary admission; every public call of every family
    # admits at least one, a CNN layer call two to five.
    if not _is_exact_dict(fields):
        raise Error("TypeError: native metadata requires an ordinary instance dictionary")
    if not native_namespace_string_keys(fields._obj_ptr, b.str):
        raise Error("TypeError: native metadata requires exact string state keys")
    return fields


def _truth(value: PythonObject) raises -> Bool:
    # None and the two bool singletons are answered by identity: no module
    # view, no Python protocol (they were the common flags; each used to
    # stamp the builtins connection and read builtins.bool). Every other
    # value takes the admitted type check below, unchanged.
    if value is None:
        return False
    if value is PythonObject(True):
        return True
    if value is PythonObject(False):
        return False
    var mods = NativeModules()
    return _truth(mods, value)


def _truth(mut mods: NativeModules, value: PythonObject) raises -> Bool:
    var b = mods.module("builtins")
    var kind = py_type(value)
    if value is None:
        return False
    if (kind is b.bool or kind is b.int or kind is b.float or kind is b.str
            or kind is b.bytes or kind is b.list or kind is b.tuple or kind is b.dict):
        return Bool(py=value)
    raise Error("TypeError: native fitted-state flags cannot invoke Python boolean protocols")


def _fitted(model: PythonObject) raises -> PythonObject:
    # One admitted module view for the whole check (no GIL release inside):
    # the field read, both flag tests and the name scans share it instead of
    # re-stamping builtins four times per guarded predict/transform.
    var mods = NativeModules()
    var fields = _fields(mods, model)
    var nk = mode_keys()
    if _truth(mods, py_get(fields, nk[].k__mojolearn_fitted)) or _truth(mods, py_get(fields, nk[].k__mojolearn_fitting)):
        return PythonObject(True)
    var reset = py_get(fields, nk[].k__mojolearn_params_reset)
    if reset is not None:
        # A native setter keeps unrelated user fields, including names ending
        # in '_'. After reset only the owner's learned fields establish fitted
        # state; a subsequent legacy fit need not set an explicit fitted flag.
        var b = mods.module("builtins")
        if py_type(reset) is not b.tuple:
            raise Error("TypeError: native parameter reset metadata requires an ordinary tuple")
        for i in range(len(reset)):  # driver-loop: over connected fitted-field metadata names
            if py_type(reset[i]) is not b.str:
                raise Error("TypeError: native parameter reset metadata requires exact string names")
            var name = String(reset[i])
            if (name.endswith("_") and not name.startswith("_")
                    and py_contains(fields, reset[i]) and fields[reset[i]] is not None):
                return PythonObject(True)
        return PythonObject(False)
    var names = py_call(mods.module("builtins").list, fields.keys())
    for i in range(len(names)):  # driver-loop: over fitted public attribute metadata names
        var name = String(names[i])
        if name.endswith("_") and not name.startswith("_") and fields[names[i]] is not None:
            return PythonObject(True)
    return PythonObject(False)


def _class_fields(cls: PythonObject) raises -> PythonObject:
    # Callers without an operation handle keep their per-call module checks.
    var mods = NativeModules()
    return _class_fields(mods, cls)


def instance_protocol_override(fields: PythonObject, name: PythonObject, b: PythonObject) raises -> Bool:
    """True when the instance dictionary `fields` holds `name` as an override
    of a connected class method or protocol (one shared predicate for every
    protected-name refusal: the parameter setters, the declared release walk
    and the model-selection estimator check).

    The tree and forest constructors (trees_constructor_native,
    trees_public_boost `_new_member`, trees_public_forest) deliberately store
    the native constructor flag `_has_constructor_parameters` (an exact bool)
    on each instance. That is native-owned state, not an override: an exact
    bool is admitted, any other value under that name is refused. Every other
    protected name present on the instance is an override."""
    if String(name) == "_has_constructor_parameters":
        var flag = py_get(fields, name)
        if flag is not None and py_type(flag) is not b.bool:
            raise Error("TypeError: native constructor-state flag must be an exact bool")
        return False
    return py_contains(fields, name)


comptime _CLASS_KEYS_SLOT = "class_string_keys_v1"


def _class_fields(mut mods: NativeModules, cls: PythonObject) raises -> PythonObject:
    var b = mods.module("builtins")
    var nk = mode_keys()
    var fields = py_call(py_item(b.type.__dict__, nk[].k___dict__).__get__, cls)
    # The exact-string key scan walks the whole class namespace. A class's
    # keys change only through a type modification, which bumps its watched
    # epoch (native_class_admission), so the scan runs once per class state.
    if class_record(mods, _CLASS_KEYS_SLOT, cls) is not None:
        return fields
    if not native_mapping_string_keys(fields, b.str):
        raise Error("TypeError: native metadata requires exact string class keys")
    class_admit(mods, _CLASS_KEYS_SLOT, cls, PythonObject(True))
    return fields


def _plan(model: PythonObject, state: PythonObject, context: PythonObject) raises -> PythonObject:
    # Old-arity callers (gp_common_native, gp_public_lifecycle_pyapi) build
    # their own module view, as _fields / _truth / _class_fields do.
    var mods = NativeModules()
    return _plan(mods, model, state, context)


def _plan(mut mods: NativeModules, model: PythonObject, state: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = mods.module("builtins")
    var cls = py_type(model)
    if py_type(cls) is not b.type:
        raise Error("TypeError: native metadata refuses Python metaclass protocols")
    var nk = mode_keys()
    if py_contains(state, nk[].k__bind) or py_contains(state, nk[].k__BINDING):
        raise Error("TypeError: native binary metadata requires its import-connected class binding; Python binding overrides are not accepted")
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    var plans = py_item(context, nk[].k_plans)
    # The binding word and the `_bind` protocol of every package class are
    # resolved ONCE, at import (python/mojolearn/_native_mode_metadata.py
    # connect_classes stores them in the class's plan). A call no longer reads
    # `_BINDING` / `_bind` from the connected ancestry rows (lane py-tail-2,
    # 2026-11-15; before: two class-dictionary probes per ancestry row on every
    # uncached walk and two plan-dict reads plus a string compare on every
    # cached call). Only the rows NEARER than the connected one (an application
    # subclass, never connected at import) are read, so a Python override of
    # the binding there is still refused.
    # Row N219 (ne1-e-admitted-call): while the class is unchanged (type
    # watchers, native_class_admission), reuse the admitted (plan, row); the
    # plan lookups up to the selected row are repeated, so a plan connected
    # later for a nearer row or a changed plan is still seen. Python 3.10/3.11
    # always walk.
    var record = class_record(mods, _MODE_PLAN_SLOT, cls)
    if record is not None and record[2] is plans:
        var row = Int(py=record[1])
        if row >= 0 and row < len(ancestry) and py_get(plans, ancestry[row]) is record[0]:
            var nearer = False
            for i in range(row):  # driver-loop: over nearer ancestry rows without a connected plan
                if py_get(plans, ancestry[i]) is not None:
                    nearer = True
                    break
            if not nearer:
                var reused = record[0]
                return reused
    # Optional, not a PythonObject read and reassigned in a loop (modular/modular#7546 pattern; runtime-fix-save-forest sweep).
    var found_plan = Optional[PythonObject]()
    var plan_row = -1
    for i in range(len(ancestry)):  # driver-loop: over class ancestry to resolve the native route
        if py_type(ancestry[i]) is not b.type:
            raise Error("TypeError: native metadata refuses Python metaclass protocols")
        var candidate = py_get(plans, ancestry[i])
        if candidate is not None:
            found_plan = candidate
            plan_row = i
            break
    if not found_plan:
        raise Error("RuntimeError: this estimator's native binary metadata route was not connected")
    var plan = found_plan.value()
    for i in range(plan_row + 1, len(ancestry)):  # driver-loop: over the remaining ancestry rows (metaclass refusal only)
        if py_type(ancestry[i]) is not b.type:
            raise Error("TypeError: native metadata refuses Python metaclass protocols")
    for i in range(plan_row):  # driver-loop: over the unconnected (application subclass) rows nearer than the plan
        var fields = _class_fields(mods, ancestry[i])
        if py_contains(fields, nk[].k__BINDING):
            var binding = py_item(fields, nk[].k__BINDING)
            if binding is not None:
                if py_type(binding) is not b.str:
                    raise Error("TypeError: estimator binding metadata changed after native connection")
                if Bool(py=binding != py_item(plan, nk[].k_binding)):
                    raise Error("TypeError: estimator binding metadata changed after native connection")
        if py_contains(fields, nk[].k__bind):
            var bind = py_item(fields, nk[].k__bind)
            if bind is not None and bind is not py_item(plan, nk[].k_bind):
                raise Error("TypeError: estimator binding metadata changed after native connection")
    if class_watch_ready():
        # The payload holds the admitted plan, the row and the plans mapping;
        # never the class itself.
        class_admit(mods, _MODE_PLAN_SLOT, cls, Python.tuple(plan, PythonObject(plan_row), plans))
    return plan


comptime _MODE_PLAN_SLOT = "mode_metadata_plan_v1"


def _mode(value: PythonObject) raises -> String:
    # Old-arity callers (trees_agnostic_native, trees_explainer_native).
    var mods = NativeModules()
    return _mode(mods, value)


def _mode(mut mods: NativeModules, value: PythonObject) raises -> String:
    if py_type(value) is not mods.module("builtins").str:
        raise Error("ValueError: numeric_mode must be fast, identical or None")
    var result = String(py_call(py_call(value.strip).lower))
    if result != "identical" and result != "fast":
        raise Error("ValueError: numeric_mode must be fast, identical or None")
    answer_mode_word(result, MODE_FAMILY_METADATA)
    return result


def _configuration_value(model: PythonObject, fields: PythonObject,
                         name: String) raises -> PythonObject:
    # Old-arity caller (gp_public_lifecycle_pyapi): builds its key once here.
    var mods = NativeModules()
    return _configuration_value(mods, model, fields, PythonObject(name), name)


def _configuration_value(mut mods: NativeModules, model: PythonObject, fields: PythonObject,
                         key: PythonObject, name: String) raises -> PythonObject:
    # `key`: the held str of `name` (bindings/mode_keys_unpack.mojo); `name`
    # is the text of the slot check and the refusal only.
    var b = mods.module("builtins")
    var cls = py_type(model)
    var nk = mode_keys()
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var inherited = Optional[PythonObject]()
    for i in range(len(ancestry)):  # driver-loop: over class ancestry for plain metadata defaults
        var namespace = _class_fields(mods, ancestry[i])
        if py_contains(namespace, key):
            var member = py_item(namespace, key)
            inherited = member
            var kind = py_type(member)
            if kind is mods.module("types").MemberDescriptorType:
                if member.__objclass__ is not ancestry[i] or String(member.__name__) != name:
                    raise Error("TypeError: native mode metadata refuses a foreign slot descriptor")
                ref cpy = Python().cpython()
                var getter = member.__get__
                var args = Python.tuple(model, cls)
                var value = cpy.PyObject_Call(getter._obj_ptr, args._obj_ptr, PyObjectPtr())
                if not value:
                    if cpython_table()[].PyErr_ExceptionMatches(b.AttributeError._obj_ptr) != 0:
                        cpython_table()[].PyErr_Clear()
                        return PythonObject(None)
                    var failure = stash_python_error()
                    raise failure^
                return PythonObject(from_owned=value)
            var value_ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, kind)
            for j in range(len(value_ancestry)):  # driver-loop: over descriptor class ancestry before attribute access
                if py_contains(_class_fields(mods, value_ancestry[j]), nk[].k___get__):
                    raise Error("TypeError: native mode metadata cannot invoke Python properties; store " + name + " as a native value")
            break
    if py_contains(fields, key):
        return py_item(fields, key)
    if inherited:
        return inherited.value()
    return PythonObject(None)


def _readback(model: PythonObject, operation: Int, context: PythonObject) raises -> PythonObject:
    # One admitted module view for the metadata reads below (no GIL release
    # until the route's read-back entry is called).
    var mods = NativeModules()
    var b = mods.module("builtins")
    var fields = _fields(mods, model)
    var plan = _plan(mods, model, fields, context)
    var nk = mode_keys()
    var requested = _configuration_value(mods, model, fields, nk[].k_numeric_mode, "numeric_mode")
    var route = String(py_item(plan, nk[].k_route))
    if route != "host" and route != "host_gp":
        # DEVICE-AWARE: the class's read-back plan below names the device
        # binaries. An estimator whose device route resolved to the CPU
        # beside a GPU set runs the CPU identical binaries
        # (providers/python/device_route_boundary_door.mojo), so the answer is
        # the route's. Before its first operation the estimator holds no
        # route yet: the answer is then what its admitted `device` will
        # resolve to (the one read a route miss makes; the constructor
        # accepted 'cpu' only for a class whose operations take their
        # binaries from the route).
        if py_get(py_item(context, nk[].k_backend_fields), "_CPU_ONLY") is None:
            var resolved = device_route_resolved(model)
            if resolved < 0 and device_request(fields, b) == DEVICE_CPU:
                resolved = DEVICE_CPU
            if resolved == DEVICE_CPU:
                return PythonObject("identical" if operation == MODE_OPN_NUMERIC_MODE_USED else "cpu")
    var selected = String()
    if route == "host" or route == "host_gp":
        if requested is not None and (py_type(requested) is not b.str or String(requested) != "identical"):
            raise Error("ValueError: this host estimator runs identical only")
        selected = "identical"
    else:
        if requested is None:
            var defaults = py_item(context, nk[].k_backend_fields)
            if py_type(defaults) is not b.dict:
                raise Error("TypeError: native default mode requires its connected module dictionary")
            var names = py_call(b.list, defaults.keys())
            for i in range(len(names)):  # driver-loop: over connected process metadata names
                if py_type(names[i]) is not b.str:
                    raise Error("TypeError: native default mode requires exact string module keys")
            selected = _mode(mods, py_item(defaults, nk[].k__DEFAULT_MODE))
        else:
            selected = _mode(mods, requested)
        if route == "forest":
            var captured = _configuration_value(mods, model, fields, nk[].k__fit_numeric_mode, "_fit_numeric_mode")
            if captured is not None:
                var locked = _mode(mods, captured)
                if requested is not None and selected != locked:
                    raise Error("ValueError: this forest was fitted with numeric_mode=" + locked
                                + "; refit or use set_params before changing numeric_mode")
                selected = locked
    var connection = py_item(plan, nk[].k_modes)[selected]
    var error = py_get(connection, nk[].k_error)
    if error is not None:
        # Preserve the exact refusal recorded at import without invoking an
        # exception constructor, __str__, or an optional Python adapter.
        var kind = py_type(error)
        cpython_table()[].PyErr_SetObject(kind._obj_ptr, error._obj_ptr)
        var failure = stash_python_error()
        raise failure^
    var mode_entry = py_item(connection, nk[].k_mode)
    var mode_value = py_item(connection, nk[].k_legacy_mode)
    if mode_entry is not None:
        if py_type(mode_entry) is not py_type(b.len):
            raise Error("TypeError: binary numeric mode read-back must be a compiled native entry")
        var code = _native_read(mode_entry)
        if py_type(code) is not b.int or not py_contains(py_item(context, nk[].k_mode_codes), code):
            raise Error("RuntimeError: compiled binary returned an unknown numeric mode")
        mode_value = py_item(context, nk[].k_mode_codes)[code]
        if String(mode_value) != selected:
            raise Error("RuntimeError: compiled binary numeric mode does not match the selected mode")
    if operation == MODE_OPN_NUMERIC_MODE_USED:
        if mode_value is None:
            raise Error("IndexError: legacy binary has no numeric-mode path component")
        return mode_value
    var entry = py_item(connection, nk[].k_vendor)
    if entry is None:
        return PythonObject(None)
    if py_type(entry) is not py_type(b.len):
        raise Error("TypeError: binary vendor read-back must be a compiled native entry")
    var value = _native_read(entry)
    var kind = py_type(value)
    if not (kind is b.str or kind is b.int or kind is b.float or kind is b.bool or value is None):
        raise Error("TypeError: binary vendor metadata cannot invoke Python string protocols")
    return py_call(b.str, value)


def mode_metadata_readback(model: PythonObject, operation: Int, context: PythonObject) raises -> PythonObject:
    """`_readback` for another door that answers with a held estimator
    (lane mode-readback-2: a fitted search's `numeric_mode_used`, with its
    best estimator). `context` is the connected mode-metadata context
    (`mojolearn._mode._MODE_METADATA_CONTEXT`). Metadata, in no loop."""
    return _readback(model, operation, context)


def mode_metadata_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        if (len(args) != 3 and len(args) != 4) or py_type(args[1]) is not py_type(PythonObject("")):
            raise Error("TypeError: mode metadata expects model, operation and native context")
        var nk = mode_keys()
        var operation = py_op_code(nk[].ops, args[1])
        var result = PythonObject(None)
        if operation == MODE_OPN_DEVICE_ADMIT:
            # `device` of a class whose constructor is the shared wrapper:
            # refused in words before the constructor body runs. The fourth
            # argument is the value; the context holds the ONE table of the
            # classes that run device="cpu" beside a device set.
            if len(args) != 4:
                raise Error("TypeError: device admission expects model, operation, native context and the device")
            var admit_context = args[2]
            var cpu_only = py_get(py_item(admit_context, nk[].k_backend_fields), "_CPU_ONLY") is not None
            device_admit_class(args[0], args[3], cpu_only, py_get(admit_context, "device_cpu"),
                               native_loaded_module("builtins"), py_get(admit_context, "device_cpu_connect"))
        elif len(args) != 3:
            raise Error("TypeError: mode metadata expects model, operation and native context")
        elif operation == MODE_OPN_IS_FITTED:
            result = _fitted(args[0])
        elif operation == MODE_OPN_NUMERIC_MODE_USED or operation == MODE_OPN_VENDOR_USED:
            result = _readback(args[0], operation, args[2])
        else:
            raise Error("ValueError: unknown native mode metadata operation")
        return result.steal_data()
    except error:
        if String(error) == PYTHON_ERROR_PENDING:
            return optimizer_python_error(error)
        if String(error).startswith("ValueError:"):
            return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
        if String(error).startswith("ImportError:"):
            return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
        if String(error).startswith("ModuleNotFoundError:"):
            return raise_python_exception(error_without_class(error, "ModuleNotFoundError"), ExceptionType("PyExc_ModuleNotFoundError"))
        if String(error).startswith("AttributeError:"):
            return raise_python_exception(error_without_class(error, "AttributeError"), ExceptionType("PyExc_AttributeError"))
        if String(error).startswith("IndexError:"):
            return raise_python_exception(error_without_class(error, "IndexError"), ExceptionType("PyExc_IndexError"))
        if String(error).startswith("RuntimeError:"):
            return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
