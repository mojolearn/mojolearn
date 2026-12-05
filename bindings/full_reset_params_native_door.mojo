# SPDX-License-Identifier: Apache-2.0
# ParamsMixin full-reset is separate from the nineteen linear setters' fitted-
# field-only reset. Constructor event schemas borrow inputs without cloning or
# calling Python constructors. Every old owner that will actually be dropped is
# admitted before clearing the existing dictionary, whose identity is preserved.
from std.python import Python, PythonObject
from bindings.py_error_raise import native_error_raise, ERR_ATTRIBUTE, ERR_DEFAULT_TYPE, ERR_NOT_IMPLEMENTED, ERR_RUNTIME, ERR_VALUE
from bindings.py_scalars import builtin_types
from bindings.py_cpython_table import cpython_table
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_error_class import error_without_class
from bindings.native_owner_lifetime_door import native_release_weakrefs
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.native_mode_recipe_pack import mode_recipe_call
from bindings.umap_parameters_native_door import umap_parameters_fields, umap_neighbors_code
from bindings.mode_metadata_native_door import _fields, _class_fields
from bindings.params_metadata_native_door import _read, _connected_plan, _resolved
from bindings.linear_constructor_native_pack import _constructor_plan
from bindings.params_setter_native_door import _set as _linear_set, _constructor_layout
from bindings.declared_params_native_door import _assign as _declared_set, _release as _declared_release
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from bindings.optimizer_public_words_unpack import stash_python_error, optimizer_python_error, PYTHON_ERROR_PENDING
from bindings.py_model_records import bump_model_generation
from providers.python.device_route_boundary_door import device_route_clear, device_admit_class
from bindings.py_optional import py_present
from bindings.parameter_names_unpack import resolve_parameter_names
from bindings.py_c_entry import c_entry_args
from bindings.member_held_view_door import member_records_drop
from bindings.member_held_owner_unpack import MemberHeldOwner, MEMBER_HELD_SLOT
from bindings.py_model_records import records_get, RECORDS_PREPARED
from core.member_families import MEMBER_FAMILY_NEIGHBORS


def _hold_keys_its_table(model: PythonObject) raises -> Bool:
    """True when `model`'s held member state keys its own route: a neighbor estimator's door-route state
    (bindings/neighbors_knn_native_door.mojo THE MEMBER: the k-NN classes, NearestNeighbors, RadiusNeighbors
    and the radius estimators; a meta caller's generation hold of the family is never hit after a set_params,
    whose dict write moves the generation), whose hold key carries the neighbors table's (mode, vendor) and
    whose route record is re-resolved for a different table. A device move keeps both records: the next query on the same table finds the
    state and its resident index (the old door kept its handle while the query's binding was the minting
    one), a query on another table misses and makes the state (and its one upload) once, as the old door
    re-minted there. One record read, at set_params only (audit lane L4e, wave 6)."""
    var record = records_get(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)
    if record is None:
        return False
    return record.downcast_value_ptr[MemberHeldOwner]()[].plan.family == MEMBER_FAMILY_NEIGHBORS


def _plan(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> PythonObject:
    var plan = _constructor_plan(model, fields, context)
    var names = plan["field_names"]
    var cls = py_type(model)
    for i in range(len(names)):  # driver-loop: fixed extra fields must reject subclass descriptors too
        var value = _resolved(cls, names[i], context["missing"])
        if value is context["missing"]:
            continue
        var kind = py_type(value)
        if (_resolved(kind, "__set__", context["missing"]) is not context["missing"]
                or _resolved(kind, "__delete__", context["missing"]) is not context["missing"]):
            raise Error("TypeError: native parameter reset cannot invoke field descriptor callbacks")
    return plan


def _release_owned(values: PythonObject, retained: PythonObject, context: PythonObject) raises:
    var b = native_loaded_module("builtins")
    var todo = py_call(b.list, values)
    var seen = Python.dict()
    var cursor = 0
    while cursor < len(todo):  # driver-loop: cycle-safe ownership admission before the full dictionary reset
        var item = todo[cursor]
        cursor += 1
        # Exact immutable scalar leaves own nothing and take no weak
        # references; the declared release admission accepts them
        # unconditionally. Skip the identity record, retained-owner scan and
        # weakref probe for each of them.
        var leaf = py_type(item)
        if (item is None or leaf is b.str or leaf is b.int or leaf is b.float or leaf is b.bool
                or leaf is b.bytes or leaf is b.complex):
            continue
        var identity = PythonObject(Int(item._obj_ptr))
        if py_contains(seen, identity):
            continue
        py_setitem(seen, identity, item)
        var kept = False
        for i in range(len(retained)):  # driver-loop: replacement fields already retain these identical owners
            if item is retained[i]:
                kept = True
                break
        if kept:
            continue
        var cls = py_type(item)
        if cls is b.object:
            # Exact object() has no instance dictionary, slots, weakrefs or
            # destructor callback. Parameter sentinels remain valid owners.
            continue
        if cls is b.type and py_contains(context["plans"], item):
            # Import-time schema keys independently retain these exact classes.
            continue
        native_release_weakrefs(item, context["declared"]["ownership"])
        if cls is b.list or cls is b.tuple:
            for i in range(len(item)):  # driver-loop: ordinary container elements, no input protocols
                _ = py_call(todo.append, item[i])
        elif cls is b.dict:
            var pairs = py_call(b.list, item.items())
            for i in range(len(pairs)):  # driver-loop: visit key/value owners without hashing caller keys
                _ = py_call(todo.append, pairs[i][0])
                _ = py_call(todo.append, pairs[i][1])
        elif py_type(cls) is b.type and _connected_plan(cls, context) is not None:
            var fields = _fields(item)
            var plan = _plan(item, fields, context)
            if not Bool(py=plan["release_allowed"]):
                raise Error("TypeError: native parameter reset cannot execute Python finalizers")
            var ancestry = py_call(b.type.__dict__["__mro__"].__get__, cls)
            for i in range(len(ancestry)):  # driver-loop: refuse unenumerated slot owners before destruction
                var slots = py_get(_class_fields(ancestry[i]), PythonObject("__slots__"))
                if slots is not None and py_type(slots) is not b.tuple and py_type(slots) is not b.list and py_type(slots) is not b.str:
                    raise Error("TypeError: native parameter reset cannot invoke slot metadata protocols")
                if slots is not None and len(slots) > 0:
                    raise Error("TypeError: native parameter reset requires supported native ownership for slotted values")
            _ = py_call(todo.append, fields)
        else:
            # Existing admission covers native buffers, NumPy ownership,
            # connected built-in models and retained native module handles.
            _declared_release(item, context["declared"])


def _fresh_fields(model: PythonObject, values: PythonObject, plan: PythonObject,
                  context: PythonObject) raises -> PythonObject:
    var fresh = Python.dict()
    var events = plan["events"]
    for i in range(len(events)):  # driver-loop: original constructor assignment and wrapper order
        var event = events[i]
        var name = event[0]
        var value = event[2]
        if String(event[1]) == "parameter":
            value = values[event[2]]
        if Bool(py=event[3]) and value is None:
            # A replacement is fresh: the old instance mode is irrelevant.
            # Nested NumericModeMixin wrappers preserve already-written mode,
            # and ordinary inherited class metadata satisfies old hasattr().
            if (py_contains(fresh, name)
                    or _resolved(py_type(model), name, context["missing"]) is not context["missing"]):
                continue
        py_setitem(fresh, name, value)
    return fresh


def _replacement(model: PythonObject, values: PythonObject, plan: PythonObject,
                 context: PythonObject) raises -> PythonObject:
    var b = builtin_types()
    var recipe = plan["native_constructor"]
    var entry = recipe["entry"]
    if not Bool(py=plan["release_allowed"]):
        raise Error("TypeError: parameter reconstruction cannot invoke a Python owner finalizer")
    var owner = native_storage_allocate(py_type(model))
    var packed = Python.list()
    var selectors = recipe["arguments"]
    var post_mode = Bool(py=recipe["post_mode"])
    for i in range(len(selectors)):  # driver-loop: fixed native constructor argument recipe
        var item = selectors[i]
        var value = item[1]
        if String(item[0]) == "parameter":
            value = values[item[1]]
            if post_mode and String(item[1]) == "numeric_mode":
                value = PythonObject(None)
        _ = py_call(packed.append, value)
    var args = Python.tuple(owner, recipe["operation"], py_call(b[].t_tuple, packed), recipe["context"])
    _ = mode_recipe_call(entry, args)
    if post_mode:
        var fields = _fields(owner)
        var mode = values["numeric_mode"]
        if (mode is not None or (not py_contains(fields, "numeric_mode")
                and _resolved(py_type(owner), PythonObject("numeric_mode"), context["missing"]) is context["missing"])):
            py_setitem(fields, "numeric_mode", mode)
    return owner


def _merge(model: PythonObject, params: PythonObject, values: PythonObject,
           context: PythonObject, depth: Int) raises:
    var b = native_loaded_module("builtins")
    var pairs = py_call(b.list, params.items())
    var nested = Python.dict()
    var at = 0
    var renamed = False
    while at < len(pairs):  # driver-loop: validate every root before any nested or parent mutation
        var key = pairs[at][0]
        if py_type(key) is not b.str:
            raise Error("TypeError: native parameter names must be exact strings")
        var parts = py_call(key.partition, "__")
        var name = parts[0]
        if not py_contains(values, name):
            # Another library's name for one of this class's parameters (lane
            # api-boost; the gradient-boosting table, python/mojolearn/
            # _boosting_param_names.py): read only when a name is not a
            # parameter. The whole update is resolved onto canonical names (or
            # refused in the table's words) and validated again from the
            # start; `values` is the parameter read, not the model, so the
            # roots already set are set again with the same objects.
            var tables = py_get(context, PythonObject("parameter_names"))
            var table = PythonObject(None)
            if tables is not None:
                table = py_get(tables, py_type(model))
            if not renamed and table is not None and py_contains(table, name):
                pairs = py_call(b.list, resolve_parameter_names(params, table).items())
                nested = Python.dict()
                renamed = True
                at = 0
                continue
            raise Error("ValueError: Invalid parameter " + String(py_call(b.repr, name)) + " for estimator "
                        + String(py_type(model).__name__) + ". Valid parameters are: "
                        + String(py_call(b.repr, py_call(b.sorted, values))) + ".")
        if String(parts[1]) == "":
            py_setitem(values, name, pairs[at][1])
        else:
            if not py_contains(nested, name):
                py_setitem(nested, name, Python.dict())
            py_setitem(nested[name], parts[2], pairs[at][1])
        at += 1
    var names = py_call(b.list, nested.keys())
    for i in range(len(names)):  # driver-loop: earlier successful nested changes remain if a later child refuses
        _ = _set(values[names[i]], nested[names[i]], context, depth + 1)


def _reset(model: PythonObject, params: PythonObject, context: PythonObject, depth: Int) raises -> PythonObject:
    # Generation word (bindings/py_model_records.mojo, lane ne1-e-records):
    # every stamped record of this object misses from here on.
    _ = bump_model_generation(model)
    var b = native_loaded_module("builtins")
    var fields = _fields(model)
    var plan = _plan(model, fields, context)
    var values = _read(model, False, context["parameter_metadata"], Python.list())
    _merge(model, params, values, context, depth)
    if Bool(py=py_get(plan, "device_admit", False)):
        # The new `device` is refused in the shared words before the
        # estimator changes (the constructor door's check, same table).
        device_admit_class(model, values["device"], py_get(context["backend_fields"], "_CPU_ONLY") is not None,
                           py_get(context, "device_cpu"), b,
                               py_get(context, "device_cpu_connect"))
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var replacement = Optional[PythonObject]()
    var fresh: PythonObject
    if py_contains(plan, "native_constructor"):
        replacement = py_present(_replacement(model, values, plan, context))
        fresh = _fields(replacement.value())
    else:
        fresh = _fresh_fields(model, values, plan, context)
    if py_get(plan, "validation_kind") is not None and String(plan["validation_kind"]) == "umap":
        # The original setter validates a replacement constructor before
        # clearing fitted state. Failed settings leave this model untouched.
        var checked = umap_parameters_fields(fresh, context["umap_validation_context"])
        # the neighbor search (lane perf-fix-12a: no longer inside umap_parameters_fields, which transform runs)
        _ = umap_neighbors_code(fresh, Int(py=checked[1][0]))
    var previous = py_call(b.list, fields.values())
    var retained = py_call(b.list, fresh.values())
    _release_owned(previous, retained, context)
    # Native dictionary operations preserve the public dictionary's identity.
    # All removed references are retained in previous until admission completes.
    _ = py_call(fields.clear)
    _ = py_call(fields.update, fresh)
    if Bool(replacement):
        # Move ownership into the live model before the temporary's native
        # finalizer runs; do not leave it aliases of transferred handles.
        _ = py_call(fresh.clear)
    # The device or the numeric mode may have changed: the next operation
    # resolves the estimator's device route again.
    device_route_clear(model)
    return model


def _device_move(model: PythonObject, params: PythonObject, context: PythonObject) raises -> Bool:
    """`set_params(device=...)` ALONE moves a fitted estimator to the other device and keeps its fitted state
    (DESIGN, lane gs-fix-2: as the declared-parameter families already do, bindings/declared_params_native_door.mojo
    `_assign`; the full reset made a GPU-fitted PCA, TruncatedSVD, KernelPCA, PolynomialCountSketch or
    KernelRidge unfitted on the CPU, test_decomp_device_boundary / test_kernel_methods_device_boundary on the
    L40S). The new device is refused in the shared words before anything changes; the estimator's next
    operation resolves its route again. Every other parameter change keeps the full reset. False when the
    estimator has no `device` parameter (the caller's own path then refuses the key in its words)."""
    var b = native_loaded_module("builtins")
    var values = _read(model, False, context["parameter_metadata"], Python.list())
    if not py_contains(values, PythonObject("device")):
        return False
    var value = params["device"]
    device_admit_class(model, value, py_get(context["backend_fields"], "_CPU_ONLY") is not None,
                       py_get(context, "device_cpu"), b, py_get(context, "device_cpu_connect"))
    _ = bump_model_generation(model)
    py_setitem(_fields(model), "device", value)
    device_route_clear(model)
    return True


def _dispatch(model: PythonObject, params: PythonObject, context: PythonObject, depth: Int) raises -> PythonObject:
    var b = builtin_types()
    if py_type(params) is not b[].t_dict:
        raise Error("TypeError: native parameter keywords require an ordinary dict")
    if len(params) == 0:
        return model
    if not Bool(py=context["ready"]):
        raise Error("RuntimeError: native full-reset constructor schemas are not connected")
    var cls = py_type(model)
    if py_type(cls) is not b[].t_type:
        raise Error("TypeError: native parameter reset cannot invoke Python metaclass hooks")
    var generic = py_get(context, "generic_setter")
    var is_generic = generic is not None and _resolved(cls, "set_params", context["missing"]) is generic
    if len(params) == 1 and py_contains(params, PythonObject("device")) and (
            is_generic or _connected_plan(cls, context) is not None):
        var moved = _device_move(model, params, context)
        if moved:
            # The fitted state stays (`_device_move`); a hold keyed on its own table stays with it.
            if not _hold_keys_its_table(model):
                member_records_drop(model)
            return model
    if is_generic:
        # The generic setter is explicitly kept for classes without a native
        # schema; an inherited base plan must not stand in for their own
        # constructor contract.
        var rebuilt = _generic_reset(model, params, context, depth)
        member_records_drop(model)
        return rebuilt
    if _connected_plan(cls, context) is not None:
        var reset = _reset(model, params, context, depth)
        member_records_drop(model)
        return reset
    if _connected_plan(cls, context["linear"]) is not None:
        var linear = _linear_set(model, params, context["linear"])
        member_records_drop(model)
        return linear
    if _connected_plan(cls, context["declared"]) is not None:
        var declared = _declared_set(model, params, context["declared"])
        member_records_drop(model)
        return declared
    var native = py_get(context["native_setters"], cls)
    if native is not None:
        var fields = _fields(model)
        _constructor_layout(model, fields, native["layout"])
        # The snapshot keeps every old field owner alive across the call, so
        # nothing the setter drops is released before it is admitted.
        var snapshot = py_call(b[].t_dict, fields)
        # Forward the exact existing native ABI, never a Python public method
        # or constructor. Export identity alone does not qualify its transitive
        # owner release, so the owners it dropped are admitted below.
        ref cpy = Python().cpython()
        var entry = native["entry"]
        var args = Python.tuple(model, native["operation"], Python.tuple(params), native["context"])
        var result = cpy.PyObject_Call(entry._obj_ptr, args._obj_ptr, PyObjectPtr())
        if not result:
            var failure = stash_python_error()
            raise failure^
        var out = PythonObject(from_owned=result)
        var after = _fields(model)
        try:
            # Owners still referenced by the child's fields are retained;
            # every dropped one (a caller's object with a Python __del__,
            # for one) must pass the same admission as a full reset.
            _release_owned(py_call(b[].t_list, snapshot.values()), py_call(b[].t_list, after.values()), context)
        except error:
            # Refused: restore the child's exact fields and order; the
            # snapshot still owns every old value, so no finalizer ran.
            _ = py_call(after.clear)
            _ = py_call(after.update, snapshot)
            raise error^
        member_records_drop(model)
        return out
    if _resolved(cls, "set_params", context["missing"]) is context["missing"]:
        raise Error("AttributeError: '" + String(cls.__name__) + "' object has no attribute 'set_params'")
    raise Error("TypeError: Python parameter callbacks are not accepted; use a connected native setter")


def _generic_reset(model: PythonObject, params: PythonObject, context: PythonObject, depth: Int) raises -> PythonObject:
    # ParamsMixin.set_params for a package class without a connected native
    # constructor schema: scikit-learn's rebuild, type(self)(**params), with the
    # parameter read, key validation and nested routing above in native code.
    # Only package classes are admitted (their raw __module__ is mojolearn.*);
    # an application subclass is refused, as by every other native setter.
    # The replacement is built by the class's own public constructor, which is
    # its own audited endpoint: a pending Python constructor body (the
    # explainers, DART, OrderedRMSE, ExperimentalTwoLevelFeatureFreq on
    # 2026-10-28) remains that constructor's inventory row and owner's debt.
    var b = builtin_types()
    var cls = py_type(model)
    var module = py_get(_class_fields(cls), PythonObject("__module__"))
    if module is None or py_type(module) is not b[].t_str:
        raise Error("TypeError: native parameter reset requires a package class")
    var owner = String(module)
    if not owner.startswith("mojolearn.") or owner.startswith("mojolearn.tests"):
        raise Error("TypeError: set_params of an application subclass requires a connected native estimator; "
                    + "construct a new " + String(cls.__name__) + " instead")
    var values = _read(model, False, context["parameter_metadata"], Python.list())
    _merge(model, params, values, context, depth)
    ref cpy = Python().cpython()
    var replacement: PythonObject
    # A class whose public __init__ is a one-line Python body around its native
    # constructor registers that constructor at import
    # (python/mojolearn/_mode.py `_connect_native_init`): the rebuild calls it
    # directly, with no Python frame. Census d95f805cce: the seven set_params
    # members that re-entered a Python __init__ (DART, explainers, OrderedRMSE,
    # ExperimentalTwoLevelFeatureFreq). Same native constructor and checks as
    # type(self)(**params); only the Python wrapper frame is gone.
    var native_init = py_get(context["native_inits"], cls)
    if native_init is not None:
        # (entry, operation, argument names in constructor order (None = a
        # fixed None argument), owner context, object.__new__), fixed at import.
        var names = native_init[2]
        var argv = Python.list()
        for i in range(len(names)):  # driver-loop: over constructor parameters
            var name = names[i]
            if name is None:
                _ = py_call(argv.append, PythonObject(None))
            else:
                var value = values[name]
                _ = py_call(argv.append, value)
        var b_args = py_call(b[].t_tuple, argv)
        replacement = py_call(native_init[4], cls)
        var call_args = Python.tuple(replacement, native_init[1], b_args, native_init[3])
        var entry = native_init[0]
        var init_raw = cpy.PyObject_Call(entry._obj_ptr, call_args._obj_ptr, PyObjectPtr())
        if not init_raw:
            var failure = stash_python_error()
            raise failure^
        _ = PythonObject(from_owned=init_raw)
    else:
        var empty = Python.tuple()
        var raw = cpy.PyObject_Call(cls._obj_ptr, empty._obj_ptr, values._obj_ptr)
        if not raw:
            var failure = stash_python_error()
            raise failure^
        replacement = PythonObject(from_owned=raw)
    var fields = _fields(model)
    var fresh = _fields(replacement)
    # Old owners stay referenced until the public dictionary (whose identity
    # is preserved) holds the replacement state.
    var previous = py_call(b[].t_list, fields.values())
    _ = py_call(fields.clear)
    _ = py_call(fields.update, fresh)
    _ = previous
    # The device or the numeric mode may have changed: the estimator's next
    # operation resolves its device route again (the replacement's
    # constructor checked the new device before anything changed here).
    device_route_clear(model)
    return model


comptime _FULL_RESET_MAX_DEPTH = 256


def _set(model: PythonObject, params: PythonObject, context: PythonObject, depth: Int = 0) raises -> PythonObject:
    ref cpy = Python().cpython()
    var label = String(" while setting estimator parameters")
    # Python 3.12+ bounds Py_EnterRecursiveCall by the C stack, not by
    # sys.getrecursionlimit(): a cyclic estimator__estimator__... chain past
    # the limit raised nothing and the outer reset rewrote the parent.
    # Each nested level is one Python set_params call in the scikit-learn
    # contract, so the interpreter's own limit bounds the nesting depth, and
    # so does the native stack: one level here is about 8.5 KB of native
    # frames, so the default limit of 1000 overflowed an 8 MB main-thread
    # stack at depth ~950 under CPython 3.12.13 (cpc1, segmentation fault;
    # GitHub's 3.12.16 passed by frame-size margin; lane sr3-smoke,
    # 2026-11-22). _FULL_RESET_MAX_DEPTH (2.2 MB at that frame size) is a
    # stack bound, far past any real estimator nesting; the smaller of the
    # two refuses, in the interpreter's words.
    if depth >= min(Int(cpython_table()[].Py_GetRecursionLimit()), _FULL_RESET_MAX_DEPTH):
        raise Error("RecursionError: maximum recursion depth exceeded" + label)
    if cpython_table()[].Py_EnterRecursiveCall(Int(label.as_c_string_slice().unsafe_ptr())) != 0:
        var failure = stash_python_error()
        raise failure^
    # The C string is passed as an address: keep `label` alive past the call.
    _ = label.byte_length()
    try:
        var result = _dispatch(model, params, context, depth)
        cpython_table()[].Py_LeaveRecursiveCall()
        return result
    except error:
        cpython_table()[].Py_LeaveRecursiveCall()
        raise error^


def full_reset_params_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = c_entry_args(args_ptr, 3, "TypeError: full-reset parameters expect model, keywords and native context")
        var result = _set(args[0], args[1], args[2])
        return result.steal_data()
    except error:
        if String(error) == PYTHON_ERROR_PENDING:
            return optimizer_python_error(error)
        # Python 3.10 counts C-level calls against the recursion limit, so a deep
        # cyclic chain can fail inside a std PythonObject call, whose Error keeps
        # only the message: it is still a RecursionError.
        if String(error).startswith("RecursionError:") or String(error).startswith("maximum recursion depth exceeded"):
            return raise_python_exception(error_without_class(error, "RecursionError"), ExceptionType("PyExc_RecursionError"))
        return native_error_raise(error, ERR_RUNTIME | ERR_NOT_IMPLEMENTED | ERR_VALUE | ERR_ATTRIBUTE | ERR_DEFAULT_TYPE)
