# SPDX-License-Identifier: Apache-2.0
# Saved PCA/SVD projection owns preparation, validation, dispatch and outputs.
# Existing CPU numerical entries and their reduction order remain unchanged.
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_contains
from bindings.classical_arrays_door import classical_input, classical_address, classical_is_array, classical_is_f32, classical_c_order, classical_kind
from bindings.classical_pandas_door import classical_admit_value, native_pandas_exact
from bindings.sequential_admission_door import _ordinary_torch
from bindings.native_torch_admission_door import native_torch_numpy
from bindings.host_array_native_pack import host_archive_typed
from bindings.host_input_native_door import host_tree_input, host_tree_cast
from bindings.host_sparse_native_door import host_sparse_format, host_sparse_dense
from bindings.host_inference_features_unpack import host_inference_feature_names
from bindings.host_inference_preparation_unpack import host_inference_pandas_finite
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.host_kernel_inference_native_unpack import _kernel_entry
from bindings.host_kde_fit_native_door import _kde_cast
from core.host_inference_impl import host_inference_raw_finite
from core.host_sparse_impl import host_sparse_uint64_bound
from bindings.py_optional import py_present
from bindings.host_rest_keys_unpack import host_rest_keys
from bindings.py_balanced import py_item


def host_projection_admit_state(fields: PythonObject, pca: Bool, context: PythonObject) raises:
    var nk = host_rest_keys()
    var names = Python.tuple("n_components_", "n_samples_") if pca else Python.tuple("n_components_")
    for i in range(len(names)):  # driver-loop: declared native projection scalar fields
        if py_contains(fields, names[i]):
            host_inference_scalar(fields[names[i]], context)
    if pca and py_contains(fields, nk[].k_whiten):
        host_inference_scalar(py_item(fields, nk[].k_whiten), context, True)


def _projection_buffer(value: PythonObject, rows: Int, columns: Int, matrix: Bool, context: PythonObject) raises -> PythonObject:
    var array = classical_input(value, context, "stored projection array")
    if not classical_is_f32(array, context) or (not classical_is_array(array, context) and not Bool(py=array.dtype.isnative)):
        raise Error("stored projection arrays require native float32 values")
    if Int(py=array.ndim) != (2 if matrix else 1) or Int(py=array.shape[0]) != rows:
        raise Error("stored projection array shape differs from fitted dimensions")
    if matrix and Int(py=array.shape[1]) != columns:
        raise Error("stored projection array shape differs from fitted dimensions")
    # edge-hunt-classical round 2 (2026-12-02): pca_transform / tsvd_transform / inverse_transform read components_
    # as row-major words (no layout word), but an unwhitened call passed a Fortran-order components_ (a saved buffer
    # reassigned or restored in F order) as it is, its column-major bytes read as rows: silently wrong projections
    # for more than one component and feature. Any buffer that is not C-order (F-order or strided; whitening and
    # strided refused before) is copied once into C-order float32 (_kde_cast, the fit's cast) for the call; the
    # model's field is unchanged. A C-order buffer (every fit's and load's) takes no copy. `c_required` (whitening)
    # has nothing left to decide here and is gone.
    if not classical_c_order(array, context):
        return _kde_cast(array, context, "stored projection array")
    return array


def host_projection_inference(model: PythonObject, fields: PythonObject, pca: Bool, inverse: Bool, source: PythonObject, context: PythonObject, public: Bool) raises -> PythonObject:
    var nk = host_rest_keys()
    var fitting = Bool(py=py_get(fields, nk[].k__mojolearn_fitting, False))
    var format = host_sparse_format(source)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var x = Optional[PythonObject]()
    if format.byte_length() > 0:
        # Sparse inputs bypassed the old dense validation scan, then expanded
        # in their original dtype before the shared f32 preparation step.
        x = py_present(host_sparse_dense(source, format, context))
    else:
        classical_admit_value(source, context)
        var prepared = native_torch_numpy(source) if _ordinary_torch(py_type(source), context) else source
        if native_pandas_exact(prepared):
            if not fitting:
                host_inference_pandas_finite(prepared, context)
        else:
            var raw = classical_input(prepared, context, "X")
            if classical_kind(raw, context) == "c":
                raise Error("Complex data not supported")
            var width = Int(py=raw.itemsize)
            if Int(py=raw.ndim) == 2 and classical_kind(raw, context) == "u" and width == 8:
                host_sparse_uint64_bound(Int(py=classical_address(raw)), Int(py=raw.shape[0]), Int(py=raw.shape[1]),
                    Int(py=raw.strides[0]), Int(py=raw.strides[1]), classical_is_array(raw, context) or Bool(py=raw.dtype.isnative))
            if not fitting and Int(py=raw.ndim) == 2 and classical_kind(raw, context) == "f" and (width == 4 or width == 8):
                host_inference_raw_finite(Int(py=classical_address(raw)), Int(py=raw.strides[0]), Int(py=raw.strides[1]),
                    Int(py=raw.shape[0]), Int(py=raw.shape[1]), width,
                    classical_is_array(raw, context) or Bool(py=raw.dtype.isnative))
            # Row N279: X was admitted and viewed above; cast that view
            # instead of admitting and viewing it again in host_tree_input.
            x = py_present(host_tree_cast(raw, context))
            _ = raw^
        if not x:
            x = py_present(host_tree_input(prepared, context))
        _ = prepared^
    var rows = Int(py=x.value().shape[0])
    var features = Int(py=py_item(fields, nk[].k_n_features_in_))
    var components = Int(py=py_item(fields, nk[].k_n_components_))
    if features < 1 or components < 1 or components > 2147483647 // features or rows > 2147483647 // max(features, components):
        raise Error("projection dimensions must be positive and fit native indexing")
    if Int(py=x.value().shape[1]) != (components if inverse else features):
        raise Error("projection input width differs from fitted dimensions")
    if not fitting and not inverse:
        host_inference_feature_names(model, fields, context)
    var whiten = pca and Bool(py=py_item(fields, nk[].k_whiten))
    var basis = _projection_buffer(py_item(fields, nk[].k_components_), components, features, True, context)
    var mean = _projection_buffer(py_item(fields, nk[].k_mean_), features, 1, False, context) if pca else basis
    var singular = PythonObject(None)
    var variance = PythonObject(None)
    var samples = 0
    if whiten:
        singular = _projection_buffer(py_item(fields, nk[].k_singular_values_), components, 1, False, context)
        # The established public check inspects variance metadata only. The
        # whitening ABI consumes singular values, not explained variance;
        # retain that distinction for caller-assigned native model state.
        variance = _projection_buffer(py_item(fields, nk[].k_explained_variance_), components, 1, False, context)
        samples = Int(py=py_item(fields, nk[].k_n_samples_))
        if samples < 2:
            raise Error("PCA whitening requires fit rows >=2 and nonnegative singular values/variance")
    var out = host_archive_typed(Python.tuple(rows, features if inverse else components), "<f4", py_item(context, nk[].k_output_context))
    if whiten and inverse:
        _ = py_call(_kernel_entry("pca_whiten_inverse_transform", context), classical_address(x.value()), classical_address(basis),
            classical_address(singular), classical_address(mean), classical_address(out), Python.list(rows, features, components, samples))
    elif whiten:
        _ = py_call(_kernel_entry("pca_whiten_transform", context), classical_address(x.value()), classical_address(mean),
            classical_address(basis), classical_address(singular), classical_address(out), Python.list(rows, features, components, samples))
    elif inverse:
        _ = py_call(_kernel_entry("inverse_transform", context), classical_address(x.value()), classical_address(basis),
            classical_address(mean), classical_address(out), Python.list(rows, features, components, Int(pca)))
    elif pca:
        _ = py_call(_kernel_entry("pca_transform", context), classical_address(x.value()), classical_address(mean),
            classical_address(basis), classical_address(out), Python.list(rows, features, components))
    else:
        _ = py_call(_kernel_entry("tsvd_transform", context), classical_address(x.value()), classical_address(basis),
            classical_address(out), Python.list(rows, features, components))
    _ = x^
    _ = basis^
    _ = mean^
    _ = singular^
    _ = variance^
    return classical_input(out, context, "projection") if public and py_get(context, nk[].k_ndarray) is not None else out
