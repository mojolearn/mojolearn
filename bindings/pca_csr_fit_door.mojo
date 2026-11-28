# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PCA's sparse (CSR) fit, fit_transform and transform (lane sc-sparse-pca-1,
2026-11-28): the implicitly centred randomized solver of x_decomp/csr_pca.mojo
on the caller's CSR, never densified, through bindings/decomp_csr_door.mojo.

THE RULE (decided once, at admission, where bindings/pca_fit_native_door.mojo
and bindings/pca_query_native_unpack.mojo already read the input's kind; a
dense X never reaches this file):
  * a SciPy CSR X with svd_solver='randomized', or with svd_solver='auto'
    and n_components None or an int below min(n_samples, n_features), and
    whiten=False, is fitted here. 'auto' with n_components None keeps
    min(n_samples, n_features) - 1 components (scikit-learn's rule for its
    sparse 'auto', which solves by ARPACK);
  * every other sparse X (svd_solver 'full', 'covariance_eigh' or 'jacobi',
    whiten=True, a float or 'mle' n_components, another sparse layout, an
    'auto' n_components the randomized solver cannot keep, or a build whose
    decomposition image does not export the CSR routes) is densified and
    fitted as before;
  * `transform` of a CSR X by a model fitted without whitening is the
    sparse projection X W^T - 1 (mean W^T), whatever solver fitted it.
The fitted attributes are the dense fit's names, shapes and types."""
from std.python import Python, PythonObject
from bindings.decomp_csr_door import decomp_csr_connection, decomp_csr_fit
from bindings.decomp_csr_unpack import DecompCsr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.pca_exact_run import pca_too_small
from bindings.pca_keys_unpack import pca_keys
from bindings.py_balanced import py_call, py_item, py_setitem, py_type
from bindings.sequential_arrays_door import sequential_address, sequential_array
from providers.python.pca_fit_scalar_pyapi_unpack import PCAFitScalar, pca_fit_scalar_capture
from core.device_route import DEVICE_CPU, DEVICE_GPU

#: The context tables of the decomposition image's TruncatedSVD ABI factories PCA's sparse route connects
#: (python/mojolearn/_native_pca_bridge.py): the device image's per mode, the CPU image's of `device="cpu"`.
comptime PCA_CSR_TABLE = "pca_csr_decomp"
comptime PCA_CSR_CPU_TABLE = "pca_csr_cpu_decomp"


def pca_csr_eligible(solver: String, whiten: Bool, requested: PythonObject) raises -> Bool:
    """The module docstring's rule, before the CSR is read: the solver, the
    whitening and the n_components type (the count bound is checked once the
    shape is known, `pca_csr_fit`)."""
    if whiten:
        return False
    if solver == "randomized":
        return True
    if solver != "auto":
        return False
    var b = native_loaded_module("builtins")
    return requested is None or py_type(requested) is b.int


def pca_csr_connection(device: Int, tier: Int, context: PythonObject) raises -> Int:
    """The CSR route's connection for a PCA route, or -1 (densify)."""
    return decomp_csr_connection(device, tier, String(PCA_CSR_TABLE), String(PCA_CSR_CPU_TABLE), context)


def _f32_output(shape: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = pca_keys()
    return sequential_array(shape, py_item(context, nk[].k_float32), context)


@fieldwise_init
struct PCACsrFitted(Movable):
    """`taken` False: the CSR was admitted but 'auto' cannot keep the asked
    count with the randomized solver; the door densifies as before."""
    var taken: Bool
    var result: PythonObject


def pca_csr_fit(model: PythonObject, state: PythonObject, fields: PythonObject, source: PythonObject,
                solver: String, mut settings: List[PCAFitScalar], count_setting: Int, connection: Int, project: Bool,
                operation: String, context: PythonObject) raises -> PCACsrFitted:
    """The sparse fit (fit_transform with `project`), its attributes
    published into `state` (the admitted instance dictionary) exactly as the
    dense fit publishes them."""
    var nk = pca_keys()
    var b = native_loaded_module("builtins")
    var x = DecompCsr(source, "PCA", context)
    var rows = x.rows
    var cols = x.cols
    if rows < 2 or cols < 2:
        raise Error(pca_too_small(rows, cols))
    var requested = py_item(fields, nk[].k_n_components)
    var count = min(rows, cols)
    if requested is None:
        if solver == "auto":
            count = min(rows, cols) - 1
    else:
        requested = settings[count_setting].convert(operation, context, True)
        count = Int(py=requested)
        if count < 1 or count > cols:
            raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(count))
    if count >= min(rows, cols):
        if solver == "auto":
            return PCACsrFitted(False, PythonObject(None))
        raise Error("svd_solver='randomized' needs n_components < min(n_samples, n_features)")
    # The randomized options, refused in the dense randomized branch's order and words
    # (bindings/pca_fit_native_door.mojo `pca_fit_operation`).
    var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
    if py_type(normalizer) is not b.str or (String(normalizer) != "auto" and String(normalizer) != "QR" and String(normalizer) != "LU" and String(normalizer) != "none"):
        raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
    var seed_value = py_item(fields, nk[].k_random_state)
    if seed_value is not None and py_type(seed_value) is not b.int:
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    var extra_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_n_oversamples), settings, context)
    var power_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_iterated_power), settings, context)
    var extra = settings[extra_setting].convert(operation, context, True)
    var oversamples = Int(py=extra)
    if oversamples < 0:
        raise Error("n_oversamples must be nonnegative")
    var iterations = 0
    var power = py_item(fields, nk[].k_iterated_power)
    var auto = py_type(power) is b.str and String(power) == "auto"
    if not auto:
        power = settings[power_setting].convert(operation, context, True)
        iterations = Int(py=power)
    var seed = 0
    if seed_value is not None:
        seed = Int(py=py_call(py_item(b.int.__dict__, nk[].k___and__), seed_value, PythonObject(0xFFFFFFFF)))
    var components = _f32_output(Python.tuple(count, cols), context)
    var mean = _f32_output(Python.tuple(cols), context)
    var variance = _f32_output(Python.tuple(count), context)
    var ratio = _f32_output(Python.tuple(count), context)
    var singular = _f32_output(Python.tuple(count), context)
    var projection = PythonObject(None)
    var projection_address = 0
    if project:
        projection = _f32_output(Python.tuple(rows, count), context)
        projection_address = Int(py=sequential_address(projection))
    var noise = decomp_csr_fit(connection, x, True, count, oversamples, iterations, auto, seed,
        Int(py=sequential_address(components)), Int(py=sequential_address(mean)),
        Int(py=sequential_address(variance)), Int(py=sequential_address(ratio)),
        Int(py=sequential_address(singular)), projection_address, "PCA")
    # Publish only after the solver passed, the dense fit's keys and order.
    py_setitem(state, nk[].k_input_copied_, PythonObject(x.copied()))
    py_setitem(state, nk[].k_components_, components)
    py_setitem(state, nk[].k_mean_, mean)
    py_setitem(state, nk[].k_explained_variance_, variance)
    py_setitem(state, nk[].k_explained_variance_ratio_, ratio)
    py_setitem(state, nk[].k_singular_values_, singular)
    py_setitem(state, nk[].k_noise_variance_, PythonObject(noise))
    py_setitem(state, nk[].k_n_components_, count)
    py_setitem(state, nk[].k_n_features_in_, cols)
    py_setitem(state, nk[].k_n_samples_, rows)
    py_setitem(state, nk[].k__mojolearn_fitted, True)
    x.keep_alive()
    return PCACsrFitted(True, projection if project else model)


def pca_csr_query_connection(vendor: String, tier: Int, context: PythonObject) raises -> Int:
    """The CSR route's connection for a fitted model's transform, from its
    connection's vendor word (`cpu`: the CPU image) and mode, or -1."""
    var device = DEVICE_CPU if vendor == "cpu" else DEVICE_GPU
    return pca_csr_connection(device, tier, context)
