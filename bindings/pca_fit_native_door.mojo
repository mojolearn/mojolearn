# SPDX-License-Identifier: Apache-2.0
# Complete PCA fit/fit_transform owner. Only this native operation orchestrates
# admission, scalar snapshots, native solvers and publication of finished state.
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_get, py_setitem, py_type
from bindings.sequential_admission_door import sequential_admit_value
from bindings.sequential_arrays_door import sequential_array, sequential_address
from bindings.native_loaded_module_door import native_loaded_module
from bindings.pca_exact_run import pca_too_small, pca_refusal
from bindings.pca_descriptor_boundary_door import pca_fold_connection, pca_run_fit
from x_decomp.pca_descriptor_boundary_run import pca_capabilities, pca_mode, pca_whiten_capability
from core.pca_native_api import (
    PCAFitRequest, PCAFitResult, PCAFoldStore, PCA_CAP_EXACT, PCA_CAP_FULL, PCA_CAP_RANDOMIZED,
)
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from bindings.decomp_inputs_unpack import decomp_admit_densified
from bindings.host_sparse_native_door import host_sparse_format
from bindings.pca_csr_fit_door import pca_csr_eligible, pca_csr_connection, pca_csr_fit
from bindings.admitted_input_unpack import admitted_finite_refuse, admit_x_unrecorded, AdmittedX
from bindings.device_rows_door import door_rows_refuse, door_is_device_rows
from providers.python.pca_fit_scalar_pyapi_unpack import PCAFitScalar, pca_fit_scalar_capture
from providers.python.pca_fit_model_pyapi_unpack import pca_fit_route, pca_fit_host_only, pca_fit_preflight
from core.device_route import DEVICE_CPU
from providers.python.pca_fit_model_pyapi_pack import pca_fit_fields
from bindings.pca_keys_unpack import pca_keys
from bindings.py_balanced import py_item


struct PCAFitOutput(Copyable, Movable):
    var keep: PythonObject
    var address: Int

    def __init__(out self, rows: Int, cols: Int, context: PythonObject) raises:
        var nk = pca_keys()
        self.keep = sequential_array(Python.tuple(rows, cols) if cols else Python.tuple(rows), py_item(context, nk[].k_float32), context)
        self.address = Int(py=sequential_address(self.keep))

    def prefix(self, rows: Int, cols: Int, context: PythonObject) raises -> Self:
        var result = Self(rows, cols, context)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=result.address),
               src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=self.address),
               count=rows * (cols if cols else 1) * 4)
        _ = self.keep  # retain the original output owner through the native copy
        return result^


def pca_fit_operation(model: PythonObject, args: PythonObject, project: Bool,
                       context: PythonObject) raises -> PythonObject:
    var nk = pca_keys()
    var state = classical_family_admit(model)
    if len(args) != 2:
        raise Error("TypeError: native PCA fitting requires X and ignored y")
    # The ignored target keeps its existing native input admission. X uses
    # PCA's dedicated sparse/pandas/Torch/buffer provider, not the narrower
    # sequential-value admission that formerly preempted its supported paths.
    sequential_admit_value(args[1], context)
    if py_get(context, nk[].k_ndarray) is None:
        raise Error("ImportError: mojolearn: PCA requires optional NumPy support. Install it with: "
                    + 'python -m pip install "mojolearn[numpy]" ("mojolearn[verify]" also includes NumPy).')
    var operation = String("fit_transform") if project else String("fit")
    var fields = pca_fit_fields(state, operation, context)
    var route = pca_fit_route(model, fields, context)
    var connection = route.connection
    var capabilities = pca_capabilities(connection)
    if pca_fit_host_only(model):
        raise Error("ImportError: mojolearn: no CPU implementation of the PCA fit on the host class; "
                    + "the host PCA transforms a saved model only")
    var preflight = pca_fit_preflight(fields, operation, context)
    var solver = preflight[0]
    var whiten = preflight[1]
    if whiten:
        pca_whiten_capability(connection)
    # Freeze mutable scalar storage before Torch/native input preparation
    # can release the GIL. Conversion/errors stay at their prior stages.
    var settings = List[PCAFitScalar]()
    var count_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_n_components), settings, context)
    var extra_setting = -1
    var power_setting = -1
    if solver == "randomized":
        extra_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_n_oversamples), settings, context)
        power_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_iterated_power), settings, context)
    var source = args[0]
    # The one admission path: borrowed when X already is C float32, else one
    # parallel cast into uninitialised storage (scikit-learn wording, est PCA).
    # Lane a7d: the exact solvers' entry (pca_fit_owned) tests a borrowed X
    # on the device after its upload and returns the status word
    # (defer_finite): no host scan of X. Lane a8d: the randomized driver
    # returns the word too (its centred-square total, read before the
    # decomposition), so no solver scans X here.
    # Lane a8d: an identical exact fit (no projection) of a cross-validation
    # fold resident on the device is gathered there by the base binding's
    # `pca_fit_fold` (no host gather, no upload of X; finite and range
    # words from the gather); otherwise a fold's rows are gathered on the
    # host by the admission.
    var fold_connection = -1
    # fix-classical-infer-xq: the fold provider (lookup, vendor and mode
    # refusals) is connected only for a DeviceRows fold, never per plain fit.
    # A `device="cpu"` estimator takes the fold's host rows: the fold entry
    # is the device image's.
    if (pca_mode(connection) == 1 and not project and solver != "randomized"
            and route.device != DEVICE_CPU and door_is_device_rows(source, context)):
        fold_connection = pca_fold_connection(context)
    var fold_ok = fold_connection >= 0
    # Lane sc-sparse-pca-1: the input's kind, read once here where decomp_admit read it. A SciPy CSR X under
    # the sparse rule (bindings/pca_csr_fit_door.mojo) is fitted without densifying; every other sparse X is
    # densified as before; a dense X is admitted exactly as decomp_admit admitted it (one format read, one test).
    var format = host_sparse_format(source)
    var x: AdmittedX
    if format.byte_length() > 0:
        if format == "csr" and pca_csr_eligible(solver, whiten, py_item(fields, nk[].k_n_components)):
            var csr_connection = pca_csr_connection(route.device, route.mode, context)
            if csr_connection >= 0:
                var sparse = pca_csr_fit(model, state, fields, source, solver, settings, count_setting,
                                         csr_connection, project, operation, context)
                if sparse.taken:
                    _ = settings^
                    _ = fields^
                    return sparse.result
        x = decomp_admit_densified(source, format, context)
    else:
        x = admit_x_unrecorded(source, "PCA", context, defer_finite=True, device_x=fold_ok)
    var on_device = x.store.active()
    var rows = x.rows
    var cols = x.cols
    var b = native_loaded_module("builtins")
    var source_type = py_type(source)
    # The former pca_copied reports native C-f32 ndarray/Array/buffer inputs
    # as uncopied; sequences, sparse, pandas and Torch are materialized. The
    # conversion bit is captured by the same descriptor used for execution.
    var direct = source_type is py_item(context, nk[].k_ndarray) or source_type is py_item(context, nk[].k_array_class) or source_type is b.memoryview or source_type is py_item(context, nk[].k_array_type) or source_type is b.bytearray
    var copied = not direct or not x.borrowed
    var randomized = solver == "randomized"
    var dense = solver == "full" and cols >= 2
    if dense and (capabilities & PCA_CAP_FULL) == 0:
        raise Error("NotImplementedError: mojolearn PCA: svd_solver='full' needs the dense arm and this build of "
                    + "_mojolearn_decomp does not export it; rebuild it with bindings/build_decomp.sh")
    if rows < 2 or (randomized and cols < 2):
        raise Error(pca_too_small(rows, cols))
    if dense and rows < cols and pca_mode(connection) != 1:
        raise Error("NotImplementedError: mojolearn PCA: svd_solver='full' needs at least as many samples as "
                    + "features and got " + String(rows) + " x " + String(cols) + ". The dense route is an R-SVD, "
                    + "which needs a tall matrix; svd_solver='covariance_eigh' handles this shape "
                    + "(decomposition/NOT_IMPLEMENTED.tsv, DEVIATION 593)")
    var requested = py_item(fields, nk[].k_n_components)
    var keep_mode = 0
    var fraction = Float64(0)
    var count = min(rows, cols)
    if not randomized and py_type(requested) is b.str and String(requested) == "mle":
        if rows < cols:
            raise Error("n_components='mle' is only supported if n_samples >= n_features")
        keep_mode = 2
    elif not randomized and (py_type(requested) is b.float or py_type(requested) is py_item(context, nk[].k_float64).type):
        requested = settings[count_setting].convert(operation, context, False)
        fraction = Float64(py=requested)
        if not (fraction > 0 and fraction < 1):
            raise Error("mojolearn PCA: a float n_components must be in (0, 1)")
        keep_mode = 1
    else:
        if requested is not None:
            requested = settings[count_setting].convert(operation, context, True)
            count = Int(py=requested)
        if count < 1 or count > cols:
            raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(count))
    if dense and count > min(rows, cols):
        raise Error("full SVD n_components cannot exceed min(n_samples, n_features)")
    if randomized and count >= min(rows, cols):
        raise Error("svd_solver='randomized' needs n_components < min(n_samples, n_features)")
    var oversamples = 0
    var iterations = 0
    var auto = False
    var seed = 0
    if randomized:
        var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
        if py_type(normalizer) is not b.str or (String(normalizer) != "auto" and String(normalizer) != "QR" and String(normalizer) != "LU" and String(normalizer) != "none"):
            raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
        var seed_value = py_item(fields, nk[].k_random_state)
        if seed_value is not None and py_type(seed_value) is not b.int:
            raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
        var extra = settings[extra_setting].convert(operation, context, True)
        oversamples = Int(py=extra)
        if oversamples < 0:
            raise Error("n_oversamples must be nonnegative")
        var power = py_item(fields, nk[].k_iterated_power)
        auto = py_type(power) is b.str and String(power) == "auto"
        if not auto:
            power = settings[power_setting].convert(operation, context, True)
            iterations = Int(py=power)
        if (capabilities & PCA_CAP_RANDOMIZED) == 0:
            raise Error("NotImplementedError: mojolearn PCA: this build of _mojolearn_decomp does not export "
                        + "pca_fit_randomized; rebuild it with bindings/build_decomp.sh")
        # Exact immutable native integer, frozen before any input/reader work.
        if seed_value is not None:
            seed = Int(py=py_call(py_item(b.int.__dict__, nk[].k___and__), seed_value, PythonObject(0xFFFFFFFF)))
    elif (capabilities & PCA_CAP_EXACT) == 0:
        raise Error("NotImplementedError: mojolearn PCA: this build of _mojolearn_decomp does not export "
                    + "pca_fit_owned; rebuild it with bindings/build_decomp.sh")
    var components = PCAFitOutput(count, cols, context)
    var mean = PCAFitOutput(cols, 0, context)
    var variance = PCAFitOutput(count, 0, context)
    var ratio = PCAFitOutput(count, 0, context)
    var singular = PCAFitOutput(count, 0, context)
    # No dummy numerical output is allocated for fit. A missing projection
    # is represented by a native null address, as in the existing solver ABI.
    var projection = PythonObject(None)
    var projection_address = 0
    if project:
        projection = sequential_array(Python.tuple(rows, count), py_item(context, nk[].k_float32), context)
        projection_address = Int(py=sequential_address(projection))
    var fold = PCAFoldStore()
    if on_device:
        fold = PCAFoldStore(x.store.base_id, x.store.base_rows, x.store.index_id)
    var request = PCAFitRequest(x.address, components.address, mean.address, variance.address,
        ratio.address, singular.address, projection_address, rows, cols, count, dense, keep_mode,
        whiten, randomized, oversamples, iterations, auto, seed, not x.finite, fraction, fold)
    var fitted: PCAFitResult
    if randomized:
        try:
            fitted = pca_run_fit(connection, request)
        except error:
            var failure = pca_refusal(error^)
            raise failure^
    else:
        fitted = pca_run_fit(fold_connection if on_device else connection, request)
    if on_device:
        door_rows_refuse(fitted.finite, fitted.in_range, "PCA", x.store.base_rows)
    elif not x.finite:
        admitted_finite_refuse(fitted.finite, "PCA")
    var keep = fitted.keep
    if keep != count:
        components = components.prefix(keep, cols, context)
        variance = variance.prefix(keep, 0, context)
        ratio = ratio.prefix(keep, 0, context)
        singular = singular.prefix(keep, 0, context)
        if project:
            # Preserve the exact solver's packed-prefix copy, including a
            # matrix result when MLE selects an empty component axis.
            var cropped = sequential_array(Python.tuple(rows, keep), py_item(context, nk[].k_float32), context)
            var cropped_address = Int(py=sequential_address(cropped))
            if keep > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=cropped_address),
                       src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=projection_address),
                       count=rows * keep * 4)
            _ = projection  # retain the original allocation through RUN and the prefix copy
            projection = cropped
    # Publish only after the solver and all finished-output allocations pass.
    # Writes target the admitted original dict; no live settings are reread.
    py_setitem(state, nk[].k_input_copied_, copied)
    py_setitem(state, nk[].k_components_, components.keep)
    py_setitem(state, nk[].k_mean_, mean.keep)
    py_setitem(state, nk[].k_explained_variance_, variance.keep)
    py_setitem(state, nk[].k_explained_variance_ratio_, ratio.keep)
    py_setitem(state, nk[].k_singular_values_, singular.keep)
    py_setitem(state, nk[].k_noise_variance_, PythonObject(fitted.noise))
    py_setitem(state, nk[].k_n_components_, keep)
    py_setitem(state, nk[].k_n_features_in_, cols)
    py_setitem(state, nk[].k_n_samples_, rows)
    py_setitem(state, nk[].k__mojolearn_fitted, True)
    _ = settings^
    _ = fields^
    _ = x^
    return projection if project else model
