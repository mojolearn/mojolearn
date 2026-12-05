# SPDX-License-Identifier: Apache-2.0
# The host archive helpers the tree doors read, as a leaf (lane family-host-split-1, 2026-11-28). They were
# functions of bindings/host_archive_native_door.mojo, the loader of every family's saved model, so
# bindings/host_tree_native_door.mojo, bindings/trees_public_gbdt_fit_door.mojo and
# bindings/host_knn_predict_native_pack.mojo pulled that whole file (and through it the GP, UMAP, SVM, mixture
# and neighbor loaders) into the trees host's closure for five small functions. Moved WHOLE, text unchanged;
# bindings/host_archive_native_door.mojo imports them back for its own loaders.
#   _archive_exact                 one saved member with its exact dtype, as C-order Array storage
#   host_archive_allocate          `object.__new__(cls)` after the layout check
#   host_archive_gbdt_state        the parsed gradient-boosting model text as the host tree state
#   host_archive_category_map      the category map member of a gradient-boosting file, or None
#   host_archive_neighbor_metric   a saved neighbor metric as its (code, argument)
from std.python import Python, PythonObject
from std.math import isfinite
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_setitem, py_contains
from bindings.classical_archive_read_door import _archive_exact as _raw_archive_exact
from bindings.classical_arrays_door import classical_address, classical_is_array
from bindings.host_array_native_pack import host_archive_typed
from core.host_archive_impl import host_archive_reorder_bytes
from core.host_archive_gbdt import HostArchiveGBDT, host_archive_gbdt_text
from neighbors.neighbors_knn_run import knn_metric_code, knn_rbc_metric_code
from bindings.host_tree_archive_keys_unpack import host_tree_archive_keys
from bindings.host_input_native_door import host_archive_check_layout


def _archive_exact(arrays: PythonObject, name: String, dtype: String, context: PythonObject) raises -> PythonObject:
    var value = _raw_archive_exact(arrays, name, dtype, context)
    # pv-catmap (2026-11-22): every value this returns is Array storage, the
    # form the file reader publishes and a fit stores, because the readers
    # downstream (gbdt_category_unpack's `trees_address`, the digest) read the
    # Array's `_addr` slot. A NumPy array reaches here only from a constructor
    # argument (HostGBDT(category_map=model.category_map_): the public
    # attribute reads back an ndarray); it is copied once, here, into a fresh
    # C-order Array (the exact dtype was checked above, so no cast), and the
    # predict path reads it as it reads a loaded or fitted map. Before, the
    # ndarray was held as given and the first predict refused "'numpy.ndarray'
    # object has no attribute '_addr'".
    var array = classical_is_array(value, context)
    # The rank first (pv-categories, 2026-11-22): a vector needs no reorder.
    if array and (Int(py=value.ndim) < 2 or String(value.order) == "C"):
        return value
    var dimensions = List[Int]()
    var strides = List[Int]()
    for i in range(Int(py=value.ndim)):  # driver-loop: saved array shape metadata
        dimensions.append(Int(py=value.shape[i]))
        strides.append(Int(py=value.strides[i]))
    var result = host_archive_typed(value.shape, dtype, context)
    host_archive_reorder_bytes(Int(py=classical_address(value)), dimensions, strides,
        Int(py=value.size), Int(py=value._mv.itemsize) if array else Int(py=value.itemsize),
        Int(py=classical_address(result)))
    _ = value  # keep the Python object alive through the native call above
    _ = result  # keep the Python object alive through the native call above
    return result


def host_archive_allocate(cls: PythonObject, context: PythonObject) raises -> PythonObject:
    host_archive_check_layout(cls, context)
    var b = native_loaded_module("builtins")
    var model = py_call(b.object.__new__, cls)
    return model


def host_archive_neighbor_metric(metric: PythonObject, p: Float64, rbc: Bool,
                                  context: PythonObject) raises -> PythonObject:
    # The tables are typed (neighbors/neighbors_knn_run.mojo, lane
    # py-neighbors 2026-11-14; were the Python dicts connected into the context).
    var key = String(py=py_call(metric.lower))
    var code = knn_rbc_metric_code(key) if rbc else knn_metric_code(key)
    if code < 0:
        raise Error("saved neighbor metric is unsupported by its search algorithm")
    var arg = Float64(2.0)
    if code == 9:
        if not isfinite(p) or (p < 1.0 if rbc else p < 1.1754943508222875e-38):
            raise Error("saved Minkowski p is outside the supported search algorithm range")
        arg = p
    elif p != 2.0:
        raise Error("saved p is read only by the Minkowski metric")
    return Python.tuple(code, arg)


def host_archive_gbdt_state(text: PythonObject, context: PythonObject) raises -> PythonObject:
    return host_archive_gbdt_state_pack(host_archive_gbdt_text(String(text)), context)


def host_archive_gbdt_state_pack(parsed: HostArchiveGBDT, context: PythonObject) raises -> PythonObject:
    """PACK of the parsed model text as the host tree state dict (split from
    `host_archive_gbdt_state` so the saved-model reader, which parses the
    file's text bytes in core, publishes the same dict; lane ARCH)."""
    var nk = host_tree_archive_keys()
    var state = Python.dict()
    for entry in parsed.metadata.items():  # driver-loop: native parsed model dimensions
        py_setitem(state, entry.key, entry.value)
    for entry in parsed.integers.items():  # driver-loop: native parsed integer layout arrays
        var array = host_archive_typed(Python.tuple(len(entry.value)), "<i4", context)
        var out = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(array)))
        _ = array  # keep the Python object alive through the native call above
        for i in range(len(entry.value)):  # driver-loop: publish native parsed buffer words
            out[i] = entry.value[i]
            _ = array  # keep the Python object alive through the native call above
        py_setitem(state, entry.key, array)
    for entry in parsed.floats.items():  # driver-loop: native parsed floating layout arrays
        var array = host_archive_typed(Python.tuple(len(entry.value)), "<f4", context)
        var out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(array)))
        _ = array  # keep the Python object alive through the native call above
        for i in range(len(entry.value)):  # driver-loop: publish native parsed buffer words
            out[i] = entry.value[i]
            _ = array  # keep the Python object alive through the native call above
        py_setitem(state, entry.key, array)
    py_setitem(state, nk[].k_bias, parsed.bias)
    py_setitem(state, nk[].k_non_symmetric, parsed.non_symmetric)
    return state


def host_archive_category_map(arrays: PythonObject, context: PythonObject) raises -> PythonObject:
    """The category map of a gradient-boosting file fitted with cat_features
    (lane cat-ctr: the words of gbdt/data/category_map.mojo, as saved), or
    None for a file without the member (a model that reads dense codes). The
    ONE read of the member for both loaders: `GradientBoosting.load`
    (host_archive_public_gbdt) and `HostGBDT.from_file` (host_archive_gbdt).
    The map is checked against the fitted width at the first predict
    (`category_block_columns`), which refuses a corrupt one by name."""
    var nk = host_tree_archive_keys()
    if not py_contains(arrays, nk[].k_category_map):
        return PythonObject(None)
    return _archive_exact(arrays, "category_map", "<i8", context)
