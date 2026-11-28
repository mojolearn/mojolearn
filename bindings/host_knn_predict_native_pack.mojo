# SPDX-License-Identifier: Apache-2.0
# Complete saved-host KNN prediction. The host ABI has no resident-index
# entry: retain the established per-call search/vote and exact output layout.
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module, _loaded_fields
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_fields
from bindings.family_common_unpack import family_min
from bindings.family_common_pack import family_call
from bindings.classical_arrays_door import classical_address, classical_wrap_array
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.host_archive_helpers_door import host_archive_neighbor_metric
from bindings.host_array_native_pack import host_archive_typed
from core.hotpath_impl import cast_elements, HP_I32, HP_I64
from bindings.host_rest_keys_unpack import host_rest_keys
from bindings.py_balanced import py_item


def _knn_entry(context: PythonObject, name: String) raises -> PythonObject:
    var nk = host_rest_keys()
    var binding = py_item(context, nk[].k_host_archive_predict_knn_binding)
    if py_type(binding) is py_type(PythonObject("")):
        raise Error(String(binding))
    var entry = py_get(_loaded_fields(binding), name)
    if entry is None:
        raise Error("ImportError: CPU neighbor binding does not export " + name)
    if py_type(entry) is not py_item(context, nk[].k_host_archive_predict_entry_type):
        raise Error("TypeError: CPU neighbor inference requires its compiled native entry")
    return entry


def _knn_numpy_context(archive: PythonObject) raises -> PythonObject:
    var nk = host_rest_keys()
    # The query admission needs NumPy's connected types, but `archive` is
    # the shared archive-reader context: connecting NumPy there makes every
    # later archive read decode ndarrays, which the host archive builders
    # (Array `order`/`_mv`/`_store` layouts) refuse. Connect a private copy
    # once NumPy is loaded and keep the reader context NumPy-free.
    var cached = py_get(archive, nk[].k_host_archive_predict_knn_numpy)
    if cached is not None:
        return cached
    var own = py_call(py_type(Python.dict()), archive)
    classical_connect_numpy(own)
    if py_get(own, nk[].k_ndarray) is not None:
        py_setitem(archive, nk[].k_host_archive_predict_knn_numpy, own)
    return own


def host_knn_predict(model: PythonObject, source: PythonObject, classifier: Bool,
                     probability: Bool, archive: PythonObject) raises -> PythonObject:
    var nk = host_rest_keys()
    var context = _knn_numpy_context(archive)
    var fields = py_fields(model)
    var index = py_get(fields, nk[].k__index)
    var targets = py_get(fields, nk[].k__y_cols)
    if index is None or targets is None:
        raise Error("mojolearn: call fit before predict")
    var query = admit_family(source, 2, "X", context, dense=True).array
    var metric = host_archive_neighbor_metric(py_item(fields, nk[].k_metric), Float64(py=py_item(fields, nk[].k_p)), False, context)
    if String(py_item(fields, nk[].k_metric)).lower() == "jensenshannon" and Int(py=query.size) > 0 and family_min(query) < 0:
        var name = "HostKNeighborsClassifier" if classifier else "HostKNeighborsRegressor"
        raise Error("mojolearn " + name + ": metric='jensenshannon' needs X >= 0 (it takes logarithms of the coordinates)")
    var rows = Int(py=query.shape[0])
    var features = Int(py=query.shape[1])
    var fitted_features = Int(py=py_item(fields, nk[].k_n_features_in_))
    if features != fitted_features:
        raise Error("mojolearn: X has " + String(features) + " features, index has " + String(fitted_features))
    var count = Int(py=py_item(fields, nk[].k_n_samples_fit_))
    var k = Int(py=py_item(fields, nk[].k_n_neighbors))
    if k < 1 or k > count:
        raise Error("mojolearn: n_neighbors must be in [1, " + String(count) + "], got " + String(k))
    var outputs = Int(py=targets.shape[0])
    var multi = Bool(py=py_item(fields, nk[].k_outputs_2d_))
    var options = Python.list(metric[0], metric[1], PythonObject(1 if String(py_item(fields, nk[].k_weights)) == "distance" else 0))
    var params = Python.list(index.shape[0], PythonObject(rows), index.shape[1], PythonObject(k), py_item(fields, nk[].k_query_tile), PythonObject(outputs))
    if not classifier:
        var output = host_archive_typed(Python.tuple(rows, outputs), "<f4", context)
        var tile = family_call(_knn_entry(context, "knn_regress"), classical_address(index), classical_address(query),
            classical_address(targets), classical_address(output), params, options)
        _ = index^
        _ = query^
        _ = targets^
        py_setitem(fields, nk[].k_used_query_tile_, tile)
        if multi:
            return output
        return classical_wrap_array(output._store, Python.tuple(rows), "<f4", "C", context)

    var classes = py_item(fields, nk[].k__classes_list)
    var total = 0
    var counts = List[Int]()
    _ = py_call(params.append, PythonObject(1 if probability else 0))
    for i in range(outputs):  # driver-loop: distinct class counts for each output column
        var width = len(classes[i])
        counts.append(width)
        total += width
        _ = py_call(params.append, PythonObject(width))
    var labels = host_archive_typed(Python.tuple(1) if probability else Python.tuple(rows, outputs), "<i4", context)
    var proba = host_archive_typed(Python.tuple(rows * total if probability else 1), "<f4", context)
    var unique = host_archive_typed(Python.tuple(total), "<i4", context)
    var tile = family_call(_knn_entry(context, "knn_classify"), classical_address(index), classical_address(query),
        classical_address(targets), classical_address(labels), classical_address(proba), classical_address(unique), params, options)
    _ = index^
    _ = query^
    _ = targets^
    py_setitem(fields, nk[].k_used_query_tile_, tile)
    var actual = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(unique)))
    var offset = 0
    for output in range(outputs):  # driver-loop: cross-check the completed distinct class metadata
        var expected = classes[output]
        for c in range(counts[output]):  # driver-loop: sorted unique class names for one output
            if Int(actual[offset + c]) != Int(py=expected[c]):
                raise Error("RuntimeError: mojolearn: output " + String(output) + ": the implemented getUniquelabels and host sort class sets disagree")
        offset += counts[output]
    _ = unique^
    if not probability:
        var shape = Python.tuple(rows, outputs) if multi else Python.tuple(rows)
        var widened = host_archive_typed(shape, "<i8", context)
        _ = cast_elements(Int(py=classical_address(labels)), HP_I32, Int(py=classical_address(widened)), HP_I64, rows * outputs)
        _ = labels^
        # The established saved-neighbor schema refuses _label_names at
        # save, and restores integer classes. Live string-label KNN is a
        # different public schema; no unsupported conversion is introduced.
        return widened
    var result = Python.list()
    offset = 0
    for output in range(outputs):  # driver-loop: publish the native per-output probability blocks
        var width = counts[output]
        var block = host_archive_typed(Python.tuple(rows, width), "<f4", context)
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(block))),
               src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(proba)) + 4 * offset),
               count=rows * width)
        _ = py_call(result.append, block)
        offset += rows * width
    _ = proba^
    return result if multi else result[0]
