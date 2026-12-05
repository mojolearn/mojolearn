# SPDX-License-Identifier: Apache-2.0
# RadiusNeighbors.fit owns its complete public lifecycle here. Search remains
# the separately owned neighbor_query provider; fit only stores the admitted X.
from bindings.admitted_finite_wording import admitted_finite_wording
from std.math import isfinite
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family_meta, admit_family_owned_finite
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from bindings.native_loaded_module_door import native_loaded_module
from bindings.mode_metadata_native_door import _fields, _class_fields
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout, classical_getattribute, _type_mro
from bindings.classical_pandas_door import classical_admit_value, native_pandas_exact, _pd_class, _pd_fields, _pd_get, _pd_values
from bindings.classical_warnings_unpack import classical_warn_column
from bindings.classical_arrays_door import classical_address
from bindings.host_inference_scalars_door import host_inference_scalar, host_inference_primitive_number
from bindings.host_sparse_native_door import host_sparse_format, _sparse_fields
from bindings.neighbors_metric_refusals_door import host_archive_radius_refusals
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.native_numpy_metadata_unpack import native_numpy_dtype
from bindings.native_torch_admission_door import native_torch_numpy
from bindings.sequential_admission_door import _ordinary_torch
from providers.python.array_metadata_pyapi_door import ArrayPin, array_slot_once, array_owner_once
from providers.python.neighbors_public_lifecycle_pyapi_door import NeighborPublicCall, neighbors_public_end, neighbors_public_finish, neighbors_public_refusal
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_outside, estimator_fit_begin
from core.native_scalar_decode import native_scalar_real
from core.host_finite_scan import host_all_finite_f32_strided
from bindings.py_optional import py_or_none, py_present
from bindings.fingerprint_input_unpack import fp_input
from bindings.neighbors_fp_radius_door import radius_fp_metric_code, radius_fp_refusals, radius_fp_store
from neighbors.fp_run import fp_knn_metric_word
from bindings.member_held_view_door import member_held_drop


def radius_settings(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var fields = _fields(model)
    # RadiusNeighbors owns the native neighbor-query attribute descriptor, not
    # the generic public-output descriptor. Use its import-connected context
    # for both layout admission and setting reads; this also admits the saved
    # CPU class registered by connect_host without invoking Python hooks.
    var attributes = py_get(context, "family_xn_radius_attributes")
    if attributes is None:
        raise Error("RuntimeError: native RadiusNeighbors attribute context was not connected")
    classical_check_layout(model, attributes)
    var ancestry = _type_mro(py_type(model))
    var setter_seen = False
    for i in range(len(ancestry)):  # driver-loop: native field writes and fit callbacks are admitted before mutation
        var names = _class_fields(ancestry[i])
        if not setter_seen and py_contains(names, "__setattr__"):
            if names["__setattr__"] is not b.object.__dict__["__setattr__"]:
                raise Error("TypeError: native RadiusNeighbors fit cannot invoke Python field setters")
            setter_seen = True
        if py_contains(names, "_mojolearn_after_fit"):
            raise Error("TypeError: native RadiusNeighbors fit cannot invoke Python after-fit callbacks")
    if py_contains(fields, "_mojolearn_after_fit"):
        raise Error("TypeError: native RadiusNeighbors fit cannot invoke Python after-fit callbacks")
    var settings = Python.dict()
    var names = Python.tuple("metric", "algorithm", "p", "radius")
    for i in range(len(names)):  # small-loop(four current radius settings)
        var value = classical_getattribute(model, names[i], attributes)
        host_inference_scalar(value, context)
        # NumPy primitives decode through retained native scalar buffers before
        # the shared archive refusal helper uses builtin float parsing. This
        # prevents NumPy numeric conversion slots or custom scalar hooks.
        py_setitem(settings, names[i], host_inference_primitive_number(value, context))
    return settings


def _radius_refusals(fields: PythonObject, settings: PythonObject, context: PythonObject) raises:
    try:
        host_archive_radius_refusals(settings, "RadiusNeighbors", context)
    finally:
        if py_contains(settings, "_metric_value"):
            py_setitem(fields, "_metric_value", settings["_metric_value"])
            py_setitem(fields, "_metric_arg", settings["_metric_arg"])


def radius_refusals(model: PythonObject, context: PythonObject) raises:
    classical_connect_numpy(context)
    var settings = radius_settings(model, context)
    _radius_refusals(_fields(model), settings, context)


def _target_length(shape: PythonObject, rows: Int) raises:
    if len(shape) > 0 and Int(py=shape[0]) != rows:
        raise Error("Found input variables with inconsistent numbers of samples: [" + String(rows) + ", " + String(Int(py=shape[0])) + "]")


def _list_finite(value: PythonObject, context: PythonObject, name: String, depth: Int = 0) raises:
    if depth > 64:
        raise Error("TypeError: native target containers exceed the supported nesting depth")
    var b = builtin_types()
    if py_type(value) is b[].t_list or py_type(value) is b[].t_tuple:
        for i in range(len(value)):  # driver-loop: ignored float targets still preserve their finite-value validation
            _list_finite(value[i], context, name, depth + 1)
        return
    host_inference_scalar(value, context)
    var number = host_inference_primitive_number(value, context)
    if not isfinite(Float64(py=py_call(b[].t_float, number))):
        raise Error(admitted_finite_wording(name, "y"))


def _complex_scalar(value: PythonObject, context: PythonObject) raises -> Bool:
    if py_get(context, "ndarray") is None:
        return False
    var dtype = native_numpy_dtype(context)
    var names = Python.tuple("F", "D", "G")
    for i in range(len(names)):  # small-loop(three exact NumPy complex scalar identities)
        if py_type(value) is py_call(dtype, names[i]).type:
            return True
    return False


def radius_target(source: PythonObject, rows: Int, context: PythonObject, transposed: Bool,
                  columns: PythonObject, name: String = "RadiusNeighbors") raises -> PythonObject:
    # y is ignored numerically. Keep only the old public length, complex,
    # column-warning and float-finiteness semantics, without flatten/tolist or
    # a second read of exporter metadata. The returned owner survives fit.
    if source is None:
        return source
    var b = builtin_types()
    var sparse = host_sparse_format(source)
    if sparse.byte_length() > 0:
        var shape = _sparse_fields(source)["_shape"]
        if py_type(shape) is not b[].t_tuple or len(shape) != 2 or py_type(shape[0]) is not b[].t_int:
            raise Error("TypeError: sparse target shape requires native dimensions")
        _target_length(shape, rows)
        return source
    var cls = py_type(source)
    if cls is b[].t_list or cls is b[].t_tuple:
        _target_length(Python.tuple(len(source)), rows)
        var first = source
        var depth = 0
        while py_type(first) is b[].t_list or py_type(first) is b[].t_tuple:  # driver-loop: first-element target rank metadata
            if len(first) == 0:
                return source
            first = first[0]
            depth += 1
            if depth > 64:
                raise Error("TypeError: native target containers exceed the supported nesting depth")
        if py_type(first) is b[].t_complex or _complex_scalar(first, context):
            raise Error("Complex data not supported: " + name + " got a complex y.")
        var number = host_inference_primitive_number(first, context)
        if py_type(number) is b[].t_float:
            _list_finite(source, context, name)
        return source
    if cls is b[].t_str or cls is b[].t_bytes or cls is b[].t_int or cls is b[].t_float or cls is b[].t_bool or cls is b[].t_complex:
        return source  # former describe(y) has no shape for these scalar values
    if _complex_scalar(source, context):
        raise Error("Complex data not supported: " + name + " got a complex y.")
    classical_admit_value(source, context)
    var storage = source
    var array = cls is context["array_class"]
    var reshape = array or cls is py_get(context, "ndarray")
    if native_pandas_exact(source):
        var series = cls is _pd_class("pandas.core.series", "Series")
        var manager = py_get(_pd_fields(source), "_mgr")
        var blocks = PythonObject(None)
        if series:
            if py_type(manager) is not _pd_class("pandas.core.internals.managers", "SingleBlockManager"):
                raise Error("TypeError: pandas Series requires native single-block storage")
            blocks = py_get(_pd_fields(manager), "blocks")
        else:
            if py_type(manager) is not _pd_class("pandas.core.internals.managers", "BlockManager"):
                raise Error("TypeError: pandas DataFrame requires native block storage")
            blocks = _pd_get("pandas._libs.internals", "BlockManager", "blocks", manager)
        if py_type(blocks) is not b[].t_tuple or len(blocks) == 0 or (series and len(blocks) != 1):
            raise Error("TypeError: pandas target requires ordinary nonempty block metadata")
        var owners = Python.list(source)
        var column_count = Python.list(PythonObject(0))
        for i in range(len(blocks)):  # driver-loop: native pandas target block owners, without dtype conversion
            var block = blocks[i]
            var block_type = py_type(block)
            if block_type is not _pd_class("pandas.core.internals.blocks", "NumpyBlock") and block_type is not _pd_class("pandas.core.internals.blocks", "NumericBlock") and block_type is not _pd_class("pandas.core.internals.blocks", "ObjectBlock") and block_type is not _pd_class("pandas.core.internals.blocks", "ExtensionBlock"):
                raise Error("TypeError: pandas target requires ordinary native blocks")
            var pair = _pd_values(_pd_get("pandas._libs.internals", "Block", "values", block), series, context)
            _ = py_call(owners.append, radius_target(pair[0], rows, context, not series, column_count, name))
        if not series and Int(py=column_count[0]) == 1:
            classical_warn_column(context)
        return owners
    elif _ordinary_torch(cls, context):
        storage = native_torch_numpy(source)
        reshape = True
    var owner = array_owner_once(source, context) if array else storage
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var view = Optional[PythonObject]()
    var shape = PythonObject(None)
    var strides = PythonObject(None)
    var code = String()
    var width = 0
    var address = 0
    var little = True
    if py_type(storage) is py_get(context, "ndarray"):
        # Exact ndarray metadata also covers StringDType/object/record targets
        # without demanding a PEP3118 export they need not implement. Ignored
        # nonnumeric targets require only their native shape, never conversion.
        shape = storage.shape
        strides = storage.strides
        var dtype = storage.dtype
        code = String(dtype.char)
        width = Int(py=dtype.itemsize)
        little = String(dtype.byteorder) != ">"
        if code == "F" or code == "D" or code == "G":
            code = "Z"
        if code == "e" or code == "f" or code == "d" or code == "g":
            address = Int(py=classical_address(storage))
    else:
        view = py_present(native_buffer_view(array_slot_once(source, "_mv", context) if array else storage))
        shape = array_slot_once(source, "shape", context) if array else view.value().shape
        strides = array_slot_once(source, "strides", context) if array else view.value().strides
        code = String(view.value().format)
        width = Int(py=view.value().itemsize)
        if array:
            var dtype = String(array_slot_once(source, "dtype", context))
            width = Int(py=array_slot_once(source, "itemsize", context))
            address = Int(py=array_slot_once(source, "_addr", context))
            code = String("e") if dtype == "<f2" else String("f") if dtype == "<f4" else String("d") if dtype == "<f8" else String("integer")
    if transposed and len(shape) > 0:
        _target_length(Python.tuple(shape[len(shape) - 1]), rows)
    else:
        _target_length(shape, rows)
    if columns is not None:
        py_setitem(columns, PythonObject(0), PythonObject(Int(py=columns[0]) + (Int(py=shape[0]) if transposed and len(shape) == 2 else 1)))
    if code.startswith(">") or code.startswith("!"):
        little = False
        var suffix = String(code[byte=1:])
        code = suffix^
    elif code.startswith("<") or code.startswith("=") or code.startswith("@") or code.startswith("|"):
        var suffix = String(code[byte=1:])
        code = suffix^
    if code.startswith("Z"):
        raise Error("Complex data not supported: " + name + " got a complex y.")
    if columns is None and reshape and len(shape) == 2 and Int(py=shape[1]) == 1:
        classical_warn_column(context)
    if code != "e" and code != "f" and code != "d" and code != "g":
        return Python.tuple(source, storage, owner, py_or_none(view))  # integer/string/object/record targets had no finite scan
    var dimensions = List[Int]()
    var steps = List[Int]()
    var count = 1
    for axis in range(len(shape)):  # small-loop(captured target shape and strides)
        if py_type(shape[axis]) is not b[].t_int or py_type(strides[axis]) is not b[].t_int:
            raise Error("TypeError: target shape and strides require native integers")
        var length = Int(py=shape[axis])
        dimensions.append(length)
        steps.append(Int(py=strides[axis]))
        count *= length
    # Documented CPython Py_buffer, matching native_scalar_decode's supported
    # 64-bit ABI. Acquire from the retained memoryview, never from the exporter
    # again; word zero is buf. Release on every path.
    var buffer = List[Int](length=10, fill=0)
    var pointer = buffer.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    ref cpy = Python().cpython()
    var exported = Bool(view)
    if exported:
        if cpy.lib.get_function[Int32]("PyObject_GetBuffer")(view.value()._obj_ptr, pointer, Int32(0x118)) != 0:
            raise cpy.unsafe_get_error()
        if not array:
            address = buffer[0]
    try:
        var data = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(count):  # driver-loop: native finite scan over the captured target buffer
            var remaining = i
            var offset = 0
            for reversed_axis in range(len(dimensions)):  # small-loop(target rank coordinates, not exporter metadata)
                var axis = len(dimensions) - reversed_axis - 1
                offset += (remaining % dimensions[axis]) * steps[axis]
                remaining //= dimensions[axis]
            if native_scalar_real(data, offset, code, width, little).special != 0:
                raise Error(admitted_finite_wording(name, "y"))
    finally:
        if exported:
            cpy.lib.get_function[NoneType]("PyBuffer_Release")(pointer)
            # Keep the Py_buffer storage alive past the release on every path
            # (ASAP destruction could free it before PyBuffer_Release reads it).
            _ = len(buffer)
    return Python.tuple(source, storage, owner, py_or_none(view))


def _radius_fp_fit(model: PythonObject, args: PythonObject, settings: PythonObject, fields: PythonObject,
                   depth: Int, code: Int, name: String, context: PythonObject) raises -> PythonObject:
    """`RadiusNeighbors.fit(X)` under a fingerprint metric (lane
    chem-graph-3): the rows admitted in their own form (packed integer words,
    boolean bytes or float32 counts), the ignored y with the older fit's
    checks, the refusals, then the fingerprint state, in the same public
    lifecycle as the older metrics' fit."""
    var x = fp_input(args[0], fp_knn_metric_word(code), name, "X", context)
    var target = radius_target(args[1] if len(args) > 1 else PythonObject(None), x.rows, context,
                               False, PythonObject(None)) if depth == 0 else PythonObject(None)
    var call = NeighborPublicCall(args, fields, args[0], "fit", True, estimator_outside(), estimator_fit_begin(fields),
                                  x.rows, x.buf.shape[1])
    try:
        radius_fp_refusals(settings, name)
        radius_fp_store(model, fields, x, code, name, context)
    except error:
        var refused = neighbors_public_refusal(error, call, model)
        raise refused^
    finally:
        neighbors_public_end(model, call)
    var result = neighbors_public_finish(model, "family_xn_radius_fit", model, call, context)
    _ = x^
    _ = target^
    return result


def radius_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    classical_connect_numpy(context)
    return radius_fit_settings(model, args, radius_settings(model, context), context)


def radius_fit_settings(model: PythonObject, args: PythonObject, settings: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    """`radius_fit`'s body over settings the caller read (lane radius-est-1 split
    it out): RadiusNeighborsClassifier / Regressor read their settings, map
    scikit-learn's algorithm names onto the one exact search and fit here."""
    var fields = _fields(model)
    # Audit lane L4e (wave 6): the last fit's member state (it borrows, and pins, the replaced `_index`) is
    # released at the refit, as NearestNeighbors' fit releases its own (`knn_release`): one record drop.
    member_held_drop(model)
    var depth = py_get(fields, "_mojolearn_fitting", PythonObject(0))
    if py_type(depth) is not py_type(PythonObject(0)):
        raise Error("TypeError: native radius fit depth requires an exact integer")
    if host_sparse_format(args[0]).byte_length() > 0:
        raise Error("TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert to a dense numpy array. (RadiusNeighbors takes dense X only.)")
    # Lane a8b-device-x-neighbors-rest: the index is tested finite ONCE,
    # here at fit (a cast input by its cast; a held float32 C-order one by
    # one parallel host scan, below), on the GPU and the CPU column alike; no
    # radius query scans the index again.
    var name = String(py_type(model).__name__)
    # lane chem-graph-3: metric='tanimoto' | 'jaccard' | 'minmax' is asked
    # once per fit, before the float32 admission below, so the caller's
    # integer words are never cast (bindings/neighbors_fp_radius_door.mojo).
    var fp_code = radius_fp_metric_code(settings["metric"])
    if fp_code >= 0:
        return _radius_fp_fit(model, args, settings, fields, Int(py=depth), fp_code, name, context)
    var x_pin = ArrayPin()
    var x = admit_family_meta(args[0], 2, "X", context, x_pin, False, True,
                              refusal=admitted_finite_wording(name, "X"), defer_finite=True)
    var target = radius_target(args[1] if len(args) > 1 else PythonObject(None), x.shape[0], context,
                               False, PythonObject(None)) if Int(py=depth) == 0 else PythonObject(None)
    var call = NeighborPublicCall(args, fields, args[0], "fit", True, estimator_outside(), estimator_fit_begin(fields), x.shape[0], x.shape[1])
    try:
        _radius_refusals(fields, settings, context)
        # fb-infer/D (2026-11-17): a float32 C-order X that admission did
        # not copy is HELD, not copied (0.8.55 held `as_f32_dense_c(X)`;
        # NearestNeighbors' fit holds `input_pin.keep` the same way). Its
        # one finite test stays here (lane a8b: no radius query scans the
        # index again). `admit_family_owned_finite` scanned AND made a
        # parallel copy of every borrowed X: RadiusNeighbors fit 0.03 ->
        # 33 ms on a 200k x 220 float32 X (L40S box, d95f805cce). A cast or
        # strided input still takes the owned cast copy that tests it.
        # fx-rows (2026-11-18): the refusal stays at fit (Andrew: reliability
        # is not traded; 0.8.55 did no test here and raised at the query).
        # `host_all_finite_f32_strided` is already the fastest general form:
        # a C-order view is one flat SIMD span split across every allowed
        # host core (core/host_finite_scan.mojo), one read of each word, no
        # copy; fit uploads nothing, so there is no device pass to fold it
        # into, and no other fit step walks X. Its cost is one memory-
        # bandwidth pass (about 1.1 ms for 200k x 220 float32 on 14 cores).
        var index: PythonObject
        if x.f32_c() and not x.copied:
            var src = x.source
            if not host_all_finite_f32_strided(src.addr, src.s0, src.s1, src.rows, src.cols):
                raise Error(admitted_finite_wording(name, "X"))
            index = x_pin.keep
        else:
            index = admit_family_owned_finite(x, x_pin, name, context)
        py_setitem(fields, "_index", index)
        # lane chem-graph-3: a refit on an older metric releases a fingerprint
        # fit's rows (one dictionary read per fit).
        if py_get(fields, "_fp_index") is not None:
            py_setitem(fields, "_fp_index", PythonObject(None))
        py_setitem(fields, "n_samples_fit_", PythonObject(x.shape[0]))
        py_setitem(fields, "n_features_in_", PythonObject(x.shape[1]))
    except error:
        var refused = neighbors_public_refusal(error, call, model)
        raise refused^
    finally:
        neighbors_public_end(model, call)
    var result = neighbors_public_finish(model, "family_xn_radius_fit", model, call, context)
    _ = x^
    _ = target^
    return result
