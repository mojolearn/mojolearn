# SPDX-License-Identifier: Apache-2.0
# Native PCA transform/inverse_transform envelope: admitted private state,
# captured inputs, existing native execution, and the finished owned ndarray.
from std.python import Python, PythonObject
from bindings.device_rows_door import door_rows_refuse, door_is_device_rows
from bindings.admitted_input_unpack import admitted_finite_refuse
from bindings.classical_validate_run import classical_check_width
from bindings.sequential_arrays_door import sequential_address
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call
from core.native_array_layout import NativeArrayLayout
from providers.python.array_layout_boundary_unpack import native_shape_unpack
from providers.python.array_layout_boundary_pack import native_shape_pack
from bindings.pca_exact_run import pca_refusal
from bindings.pca_descriptor_boundary_door import pca_fold_connection, pca_run_query
from x_decomp.pca_descriptor_boundary_run import pca_mode, pca_vendor, pca_whiten_capability
from core.pca_native_api import PCAQueryRequest, PCAFoldStore
from providers.python.pca_model_pyapi_unpack import pca_query_admitted
from providers.python.pca_input_pyapi_unpack import pca_state_snapshot
from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.admitted_input_unpack import admit_x_unrecorded, AdmittedX
from bindings.host_sparse_native_door import host_sparse_format
from bindings.decomp_csr_unpack import DecompCsr, decomp_admit_densified
from bindings.decomp_csr_door import decomp_csr_project
from bindings.pca_csr_fit_door import pca_csr_query_connection
from providers.python.pca_fit_model_pyapi_unpack import pca_fit_host_only
from bindings.pca_keys_unpack import pca_keys
from bindings.py_balanced import py_item


@fieldwise_init
struct _PCACsrQuery(Movable):
    """`taken` False: this build's decomposition image does not export the
    CSR routes; the query densifies X as before."""
    var taken: Bool
    var result: PythonObject


def _pca_csr_query(fields: PythonObject, source: PythonObject, features: Int, count: Int, connection: Int,
                   context: PythonObject) raises -> _PCACsrQuery:
    """`transform` of a SciPy CSR X by an unwhitened model (lane
    sc-sparse-pca-1): X W^T - 1 (mean W^T), never densified, into the
    query's own float32 output (bindings/pca_csr_fit_door.mojo)."""
    var nk = pca_keys()
    var csr_connection = pca_csr_query_connection(pca_vendor(connection), pca_mode(connection), context)
    if csr_connection < 0:
        return _PCACsrQuery(False, PythonObject(None))
    var x = DecompCsr(source, "PCA", context)
    classical_check_width(x.cols, features, "PCA")
    var components_pin = ArrayPin()
    var mean_pin = ArrayPin()
    var components = pca_state_snapshot(fields, "components_", [count, features], context, components_pin, False)
    var mean = pca_state_snapshot(fields, "mean_", [features], context, mean_pin, False)
    var output = _pca_output(Python.tuple(x.rows, count), py_item(context, nk[].k_float32), context)
    decomp_csr_project(csr_connection, x, components.source.addr, mean.source.addr,
                       Int(py=sequential_address(output)), count, "PCA")
    x.keep_alive()
    _ = components^
    _ = mean^
    _ = components_pin^  # the pins hold the fitted state through the RUN read
    _ = mean_pin^
    return _PCACsrQuery(True, output)


def _pca_output(shape: PythonObject, dtype: PythonObject, context: PythonObject) raises -> PythonObject:
    """The query's float32 output from NumPy's own allocation
    (`ndarray(shape, dtype)`: C order, owned, writable), its words left
    uninitialised: every route writes all rows x width words before the door
    returns it, and a refused X discards it. `sequential_array`'s bytearray
    zero-filled the whole output per call (in 0.8.66 too) only for the
    download to overwrite it (fix-classical-infer-xq). Kept in this door so
    no other binding's source closure changes."""
    var nk = pca_keys()
    var mods = NativeModules()
    var layout = NativeArrayLayout(native_shape_unpack(shape), Int(py=dtype.itemsize))
    var packed_shape = native_shape_pack(layout.shape)
    var result = py_call(py_item(context, nk[].k_ndarray), packed_shape, dtype=dtype)
    mods.released()
    return result^


def pca_query_operation(model: PythonObject, source: PythonObject, inverse: Bool,
                        context: PythonObject) raises -> PythonObject:
    var nk = pca_keys()
    # Settings, fitted fields and binding entries: full admission on first
    # use and after any change, else the per-model record
    # (providers/python/pca_model_pyapi.mojo, pca_query_admitted).
    var admitted = pca_query_admitted(model, context, String("inverse_transform") if inverse else String("transform"))
    var fields = admitted.fields
    var fit_rows = admitted.state.fit_rows
    var features = admitted.state.features
    var count = admitted.state.count
    var whiten = admitted.state.whiten
    var connection = admitted.state.connection
    # Lane a6: a cross-validation fold of a plain transform is gathered on
    # the device out of model selection's resident base by the GPU entry
    # `pca_transform_fold` (no host gather, no upload of X; connected from
    # the identical base binding that holds the fold store); without it (the
    # host column) the door gets the host rows.
    # Lane a8d: only an identical model takes it (the entry is the identical
    # base binding's, on the identical context); a `fast` model's fold is
    # gathered on the host and its own `fast` binding uploads it on the
    # `fast` context, as QN's door does (bindings/qn_native.mojo).
    # fix-classical-infer-xq (2026-11-14): the fold provider is connected
    # (provider lookup, vendor and mode refusals) only for a DeviceRows fold,
    # the one input it can serve; 0.8.66 had no such step and wave-9 ran it
    # on every identical transform of a plain array. Same refusals, same
    # route for a fold.
    var fold_connection = -1
    # A `device="cpu"` model takes the fold's host rows (the fold entry is the
    # device image's); the vendor word is read for a DeviceRows fold only.
    if (not inverse and not whiten and pca_mode(connection) == 1 and door_is_device_rows(source, context)
            and pca_vendor(connection) != "cpu"):
        fold_connection = pca_fold_connection(context)
    var fold_ok = fold_connection >= 0
    # The plain transform's entry tests a borrowed X on the device after its
    # upload and returns the finite word (lane a6, defer_finite): no host
    # scan of X here.
    # Lane sc-sparse-pca-1: the input's kind, read once here where decomp_admit read it. A SciPy CSR X of an
    # unwhitened transform is projected without densifying (bindings/pca_csr_fit_door.mojo); every other sparse
    # X is densified as before; a dense X is admitted exactly as decomp_admit admitted it.
    var format = host_sparse_format(source)
    var x: AdmittedX
    if format.byte_length() > 0:
        # an explicit host inference class (HostPCA) keeps its densified projection (its saved-model contract)
        if format == "csr" and not inverse and not whiten and not pca_fit_host_only(model):
            var sparse = _pca_csr_query(fields, source, features, count, connection, context)
            if sparse.taken:
                return sparse.result
        x = decomp_admit_densified(source, format, context)
    else:
        x = admit_x_unrecorded(source, "PCA", context, defer_finite=not inverse and not whiten, device_x=fold_ok)
    var rows = x.rows
    if x.cols != (count if inverse else features):
        if inverse:
            raise Error("mojolearn PCA component count differs from fit")
        classical_check_width(x.cols, features, "PCA")
    # The whitening path refuses non-finite (and negative) fitted state on
    # every call, as 0.8.55 did: one native scan of the four fitted buffers,
    # so a value written in place into components_ or mean_ after an earlier
    # whitened transform is still refused. No Python walk is involved.
    var scan = whiten
    var components_pin = ArrayPin()
    var mean_pin = ArrayPin()
    var components = pca_state_snapshot(fields, "components_", [count, features], context, components_pin, scan)
    var mean = pca_state_snapshot(fields, "mean_", [features], context, mean_pin, scan)
    # NumPy's native ndarray constructor owns this fresh C-order float32
    # output, uninitialised: every route writes all rows x width words
    # before it is returned (a refused X discards it), so the bytearray's
    # zero fill of the whole output (one host pass, in 0.8.66 too) is gone
    # (fix-classical-infer-xq). No later Python wrapper converts its result.
    var output = _pca_output(Python.tuple(rows, features if inverse else count), py_item(context, nk[].k_float32), context)
    var output_address = Int(py=sequential_address(output))
    var fold = PCAFoldStore()
    if x.store.active():
        fold = PCAFoldStore(x.store.base_id, x.store.base_rows, x.store.index_id)
    var request = PCAQueryRequest(x.address, mean.source.addr, components.source.addr, 0,
        output_address, rows, features, count, fit_rows, inverse, whiten, fold)
    if whiten:
        pca_whiten_capability(connection)
        if fit_rows < 2:
            raise Error("PCA whitening requires fit rows >=2")
        var singular_pin = ArrayPin()
        var variance_pin = ArrayPin()
        var singular = pca_state_snapshot(fields, "singular_values_", [count], context, singular_pin, scan, scan)
        var variance = pca_state_snapshot(fields, "explained_variance_", [count], context, variance_pin, scan, scan)
        # The fit row count governs whitening; the current input's row count
        # only governs output shape. All owners and addresses are now frozen.
        request.singular = singular.source.addr
        try:
            _ = pca_run_query(connection, request)
        except error:
            var failure = pca_refusal(error^)
            raise failure^
        _ = singular^
        _ = variance^
        _ = singular_pin^
        _ = variance_pin^
    elif inverse:
        _ = pca_run_query(connection, request)
    elif x.store.active():
        var words = pca_run_query(fold_connection, request)
        door_rows_refuse(words.finite, words.in_range, "PCA", x.store.base_rows)
    else:
        var status = pca_run_query(connection, request)
        if not x.finite:
            admitted_finite_refuse(status.finite, "PCA")
    _ = x^
    _ = components^
    _ = mean^
    _ = components_pin^  # the door's pins hold the fitted state through every RUN read
    _ = mean_pin^
    return output
