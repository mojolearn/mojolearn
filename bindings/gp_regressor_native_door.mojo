# SPDX-License-Identifier: Apache-2.0
# GaussianProcessRegressor boundary admission, storage/image pins and public
# result packing. Fit/query/covariance/sample/optimizer/gradient/parameter
# execution uses typed GP requests and the existing numerical providers.
# Kernel packing, resident admission records and StandardScaler normalization
# are staged boundary dependencies, migrated in the following chunk.
from core.gp_native_api import GPRFitRequest, GPRQueryRequest, GPRCovarianceRequest, GPRSampleRequest, GPRGradientRequest, GPROptimizeRequest, GPThetaRequest, GP_CAP_GRADIENT, GP_CAP_OPTIMIZE, GP_CAP_SAMPLE, GP_CAP_THETA, GP_CAP_COVARIANCE
from core.gp_native_storage import GPRFitScratch, GPRGradientScratch, GPRGradientResult, GPOptimizerScratch, GPFreeParameters
from bindings.gp_score_boundary_door import GPRPredictionRoom, gpr_score_result
from bindings.gp_native_boundary_door import GPConnection, gp_kernel_view, gp_run, gp_seed_word, gp_route_cpu_metrics
from gaussian_process.gp_native_boundary_run import gp_require
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.gp_argument_pins_unpack import GPArgumentPins
from bindings.admitted_family_door import admit_family, admit_family_f64, admit_family_owned
from bindings.native_loaded_module_door import native_loaded_module
from bindings.metrics_native_support_door import metric_warn, metric_is_integral, metric_is_bool
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields, py_setitem
from bindings.py_attr import py_attr
from bindings.gp_svm_gp_state_door import gp_kernel_arrays_reused, gp_x_known
from bindings.fitted_resident_door import fitted_resident_drop, fitted_reads_stored
from bindings.gp_resident_boundary_unpack import gp_resident_lease
from bindings.classical_arrays_door import classical_address
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_validate_unpack import classical_view
from bindings.gp_query_x_door import GpQuery, gp_query, gp_query_address, gp_query_scan
from bindings.gp_fp_words_unpack import gp_fp_words_source
from gaussian_process.gp_query_x_run import gp_query_refuse
# thin-unpack-kit (2026-11-11): one C-API read per scalar parameter in place
# of a call of the builtin bool/int/float (same semantics and exceptions).
from bindings.boundary_read_door import read_bool, read_int_like, read_float_like
from bindings.family_common_unpack import (
    family_repr,
    family_is_str,
    family_isinstance,
    family_shape_repr,
    family_is_real,
    FAMILY_F32P,
    FAMILY_F64P,
)
from bindings.family_common_pack import (
    family_call,
    family_array,
    family_field,
)
from bindings.gp_normalization_boundary_unpack import GPNormalizationConnection, gp_normalization_run
from core.gp_native_normalization import GPRNormalizeRequest
from bindings.gp_common_native_unpack import gp_fit_owned
from bindings.gp_common_native_unpack import (
    gp_kernel_arrays,
    gp_free,
    gp_n_dims,
)
from bindings.gp_common_native_pack import (
    gp_extension,
    gp_numeric_mode_used,
    gp_model_kernel,
    gp_with_free_values,
    gp_f32,
)
from gaussian_process.gp_regressor_native_run import GPRNormalization
from bindings.gp_keys_unpack import gp_keys
from bindings.operation_names_gp import (
    GP_OPN_FAMILY_GP_GPR_FIT, GP_OPN_FAMILY_GP_GPR_PREDICT, GP_OPN_FAMILY_GP_GPR_SAMPLE_Y,
    GP_OPN_FAMILY_GP_GPR_LML, GP_OPN_FAMILY_GP_GPR_SCORE)
from bindings.py_balanced import py_item

comptime _GPR = "mojolearn GaussianProcessRegressor"
comptime _K_PROD = 5


# The prepared-owner slot of a regressor's device-resident fitted state.
comptime _GPR_RESIDENT_SLOT = "gpr_resident_fitted_v1"


def _gpr_ext(model: PythonObject, binding: PythonObject, context: PythonObject) raises -> PythonObject:
    return gp_extension(model, binding, _GPR, "the binary and the directory it sits in disagree, rebuild it with "
                        + "bash bindings/build_gp.sh", context)


def _gpr_default_kernel(context: PythonObject) raises -> PythonObject:
    """`ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")`, built from fields."""
    var b = native_loaded_module("builtins")
    var nk = gp_keys()
    var classes = py_item(context, nk[].k_family_gp_classes)
    var const = family_call(b.object.__new__, py_item(classes, nk[].k_const))
    var cf = py_fields(const)
    py_setitem(cf, nk[].k_constant_value, PythonObject(Float64(1.0)))
    py_setitem(cf, nk[].k_constant_value_bounds, PythonObject("fixed"))
    var rbf = family_call(b.object.__new__, py_item(classes, nk[].k_rbf))
    var rf = py_fields(rbf)
    py_setitem(rf, nk[].k_length_scale, Python.list(PythonObject(Float64(1.0))))
    py_setitem(rf, nk[].k_length_scale_bounds, PythonObject("fixed"))
    var pair = family_call(b.object.__new__, py_item(classes, nk[].k_combined))
    var pf = py_fields(pair)
    py_setitem(pf, nk[].k_a, const)
    py_setitem(pf, nk[].k_b, rbf)
    py_setitem(pf, nk[].k_op, PythonObject(_K_PROD))
    py_setitem(pf, nk[].k_sym, PythonObject("*"))
    return pair


def _is_integral(value: PythonObject, context: PythonObject) raises -> Bool:
    """Native integral scalar admission; never call numbers.Integral hooks."""
    var b = native_loaded_module("builtins")
    return metric_is_integral(value, context) and not metric_is_bool(value, context)


def _gpr_validate(model: PythonObject, context: PythonObject) raises:
    """`GaussianProcessRegressor._validate_params`."""
    _gpr_validate_fields(py_fields(model), context)


def _gpr_validate_fields(fields: PythonObject, context: PythonObject) raises:
    """`_gpr_validate` on a field dictionary: reads the public parameters from
    `fields` and writes the private fit settings (`_kernel`, `_alpha`, ...)
    into the same dictionary. The member admit passes a scratch copy so the
    caller's template estimator is never changed."""
    var b = native_loaded_module("builtins")
    var kernel = family_field(fields, "kernel")
    var alpha = family_field(fields, "alpha")
    var optimizer = family_field(fields, "optimizer")
    var n_restarts = family_field(fields, "n_restarts_optimizer")
    var normalize_y = family_field(fields, "normalize_y")
    var copy_x = family_field(fields, "copy_X_train")
    var n_targets = family_field(fields, "n_targets")
    var random_state = family_field(fields, "random_state")
    if kernel is None:
        kernel = _gpr_default_kernel(context)
    var nk = gp_keys()
    if not family_isinstance(kernel, py_item(context, nk[].k_family_gp_kernel_base)):
        raise Error("TypeError: " + String(_GPR) + ": kernel must be a "
                    + "composition of mojolearn's RBF, Matern, ConstantKernel and "
                    + "WhiteKernel (a scikit-learn kernel object carries bounds "
                    + "and a theta this implementation deliberately has no use for; "
                    + "DEVIATION 1761)")
    if Bool(py=family_call(b.callable, optimizer)):
        raise Error("NotImplementedError: " + String(_GPR) + ": a callable optimizer is "
                    + "refused; it would run caller code on host floats whose "
                    + "arithmetic no column can pin. optimizer='fmin_l_bfgs_b' runs "
                    + "the identical bounded quasi-Newton optimizer (DEVIATION 2881)")
    if optimizer is None or (family_is_str(optimizer) and String(family_call(optimizer.lower)) == "none"):
        optimizer = PythonObject(None)
    elif not (family_is_str(optimizer) and String(optimizer) == "fmin_l_bfgs_b"):
        raise Error(String(_GPR) + ": optimizer=" + family_repr(optimizer) + " is "
                    + "not one of None and 'fmin_l_bfgs_b'")
    if not _is_integral(n_restarts, context) or read_int_like(n_restarts) < 0:
        raise Error(String(_GPR) + ": n_restarts_optimizer must "
                    + "be a non-negative int, got " + family_repr(n_restarts))
    var restarts = read_int_like(n_restarts)
    if (not family_isinstance(normalize_y, Python.tuple(b.bool, b.int))
            or not py_contains(Python.tuple(PythonObject(0), PythonObject(1)), normalize_y)):
        raise Error("TypeError: " + String(_GPR) + ": normalize_y must be a bool, "
                    + "got " + family_repr(normalize_y))
    if not read_bool(copy_x):
        raise Error("NotImplementedError: " + String(_GPR) + ": copy_X_train=False is "
                    + "refused. sklearn's False stores a REFERENCE to X; this "
                    + "surface always copies -- X crosses to float32 C-order host "
                    + "memory and to the device -- so False has nothing it could "
                    + "mean here, and accepting it would promise a memory saving "
                    + "that cannot be delivered")
    if n_targets is not None:
        raise Error("NotImplementedError: " + String(_GPR) + ": n_targets is refused; "
                    + "it shapes sample_y's draws from the unfitted prior, which is "
                    + "not implemented. y is single-target here")
    if random_state is not None:
        var bad = not _is_integral(random_state, context)
        if not bad:
            var seed = family_call(b.int, random_state)
            bad = not (Bool(py=py_call(py_attr(b.int, "__ge__"), seed, PythonObject(0)))
                       and Bool(py=py_call(py_attr(b.int, "__lt__"), seed, py_item(context, nk[].k_family_gp_seed_bound))))
        if bad:
            raise Error(String(_GPR) + ": random_state must be None "
                        + "or an int in [0, 2**64), got " + family_repr(random_state) + "; it keys the "
                        + "restart draws (DEVIATION 2881). sample_y takes its own "
                        + "random_state argument (DEVIATION 2793)")
    if optimizer is not None and restarts > 0 and random_state is None:
        raise Error(String(_GPR) + ": n_restarts_optimizer > 0 "
                    + "needs random_state to be an int; the restart starting points "
                    + "are position-mapped Philox keyed by it (DEVIATION 2881), and "
                    + "scikit-learn's None (the global NumPy generator) has no "
                    + "identical counterpart")
    py_setitem(fields, nk[].k__kernel, kernel)
    py_setitem(fields, nk[].k__alpha, family_call(b.float, alpha))
    py_setitem(fields, nk[].k__optimizer, optimizer)
    py_setitem(fields, nk[].k__n_restarts_optimizer, PythonObject(restarts))
    py_setitem(fields, nk[].k__normalize_y, PythonObject(read_bool(normalize_y)))
    py_setitem(fields, nk[].k__random_state, PythonObject(None) if random_state is None else family_call(b.int, random_state))


@fieldwise_init
struct GPRNormalizedTargets(Movable):
    var targets: PythonObject
    var mean: Float64
    var stddev: Float64


def _gpr_normalize(model: PythonObject, binding: PythonObject, targets: PythonObject, n: Int,
                   context: PythonObject) raises -> GPRNormalizedTargets:
    var nk = gp_keys()
    var scaler_context = py_item(context, nk[].k_family_gp_scaler)[1]
    classical_connect_numpy(scaler_context)
    var mode = gp_numeric_mode_used(binding, context)
    var connection = GPNormalizationConnection(py_item(scaler_context, nk[].k_scaler_bindings)[mode], 1 if String(mode) == "identical" else 0)
    # Only the normalized targets become public y_train_ storage. Column,
    # statistics, transformed targets and programs belong to native RUN.
    var flat = family_array(Python.tuple(n), "<f4", context)
    var request = GPRNormalizeRequest(Int(py=classical_address(targets)), Int(py=classical_address(flat)), n, connection.direct)
    var answer = gp_normalization_run(connection, request)
    _ = targets
    _ = flat
    return GPRNormalizedTargets(flat, answer.mean, answer.stddev)


def _gpr_lml_grad(model: PythonObject, binding: PythonObject, kernel: PythonObject, x: PythonObject,
                  targets: PythonObject, n_rows: Int, n_cols: Int, context: PythonObject) raises -> GPRGradientResult:
    var arrays = gp_kernel_arrays(kernel, context)
    var free = GPFreeParameters()
    gp_free(kernel, free, context)
    var scratch = GPRGradientScratch(len(free.values))
    var fields = py_fields(model)
    var ext = _gpr_ext(model, binding, context)
    var connection = GPConnection(ext)
    gp_require(connection.native, GP_CAP_GRADIENT, "gpr_lml_grad")
    var view = gp_kernel_view(arrays)
    var nk = gp_keys()
    var request = GPRGradientRequest(Int(py=classical_address(x)), Int(py=classical_address(targets)),
        Int(free.flags.unsafe_ptr()), Int(scratch.gradient.unsafe_ptr()), Int(scratch.scalars.unsafe_ptr()),
        n_rows, n_cols, view^, Float64(py=py_item(fields, nk[].k__alpha)))
    var info = gp_run(connection, request)
    lifecycle_admit_fields(fields)
    _ = arrays
    _ = free
    _ = x
    _ = targets
    var likelihood = scratch.scalars[1]
    var gradient = List[Float64]()
    swap(gradient, scratch.gradient)
    # Scratch owns one unused word when there are no free parameters; the
    # public gradient has always been empty in that case.
    if len(free.values) == 0:
        gradient = List[Float64]()
    return GPRGradientResult(info, likelihood, gradient^)


def _gpr_optimize(model: PythonObject, binding: PythonObject, x: PythonObject, targets: PythonObject,
                   n_rows: Int, n_cols: Int, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var nk = gp_keys()
    var base = py_item(fields, nk[].k__kernel)
    var arrays = gp_kernel_arrays(base, context)
    var free = GPFreeParameters()
    gp_free(base, free, context)
    var n_theta = len(free.values)
    var n_runs = 1 + Int(py=py_item(fields, nk[].k__n_restarts_optimizer))
    var scratch = GPOptimizerScratch(n_theta, n_runs)
    var seed = PythonObject(0) if py_item(fields, nk[].k__random_state) is None else py_item(fields, nk[].k__random_state)
    var b = native_loaded_module("builtins")
    var bits = gp_seed_word(family_call(b.int, seed))
    var ext = _gpr_ext(model, binding, context)
    var connection = GPConnection(ext)
    gp_require(connection.native, GP_CAP_OPTIMIZE, "gpr_optimize")
    var kernel = gp_kernel_view(arrays)
    var request = GPROptimizeRequest(Int(py=classical_address(x)), Int(py=classical_address(targets)),
        Int(free.flags.unsafe_ptr()), Int(free.bounds.unsafe_ptr()), Int(scratch.theta.unsafe_ptr()),
        Int(scratch.values.unsafe_ptr()), Int(scratch.runs.unsafe_ptr()), n_rows, n_cols, kernel^,
        Float64(py=py_item(fields, nk[].k__alpha)), n_runs - 1, Int(bits & UInt64(0xFFFFFFFF)), Int(bits >> 32))
    _ = gp_run(connection, request)
    lifecycle_admit_fields(fields)
    _ = arrays
    _ = free
    _ = x
    _ = targets
    var runs = py_item(fields, nk[].k_optimizer_runs_)
    if py_type(runs) is not b.list:
        raise Error("TypeError: native GP optimizer history requires an exact list")
    var stops = py_item(context, nk[].k_family_gp_opt_stops)
    if py_type(stops) is not b.tuple and py_type(stops) is not b.list:
        raise Error("TypeError: native GP optimizer stop metadata requires an exact sequence")
    for run in range(n_runs):  # driver-loop: pack public optimizer restart records
        _ = py_call(runs.append, Python.tuple(PythonObject(Int(scratch.runs[run * 4])),
            PythonObject(Int(scratch.runs[run * 4 + 1])), stops[Int(scratch.runs[run * 4 + 2])],
            PythonObject(-scratch.runs[run * 4 + 3])))
    return gp_with_free_values(base, scratch.values, scratch.theta, context)


def _gpr_fit(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises:
    """`GaussianProcessRegressor.fit(X, y)`; args = (binding, X, y)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    _gpr_validate(model, context)
    var fields = py_fields(model)
    # lane api-gaps-nn: packed fingerprint words under a Tanimoto-only kernel (bindings/gp_fp_words_unpack.mojo)
    var source = admit_family(gp_fp_words_source(fields, args[1], context), 2, "X", context).array
    var nk = gp_keys()
    py_setitem(fields, nk[].k_input_copied_, PythonObject(not (source is args[1])))
    var x = gp_fit_owned(source, args[1], context)
    _ = source^
    var n_rows = Int(py=x.shape[0])
    var n_cols = Int(py=x.shape[1])
    var view = classical_view(args[2], context, "y")
    var rank = Int(py=view.ndim)
    if rank != 1:
        raise Error(String(_GPR) + ": y must be 1-D, got "
                    + String(rank) + "-D shape " + family_shape_repr(view) + "; multi-target GP fits are not "
                    + "implemented (the n_targets refusal in __init__ is this same "
                    + "boundary)")
    # The admitted view goes on to the float32 cast (lane p3-svm-gp-kernel,
    # row 878): y is not viewed and converted a second time.
    var targets = admit_family_owned(admit_family(view, 1, "y", context).array, context)
    _ = view^
    if Int(py=targets.shape[0]) != n_rows:
        raise Error(String(_GPR) + ": y has " + String(Int(py=targets.shape[0]))
                    + " entries, X has " + String(n_rows) + " rows")
    var y_mean = Float64(0.0)
    var y_std = Float64(1.0)
    var normalize_y = Bool(py=py_item(fields, nk[].k__normalize_y))
    if normalize_y:
        var scaled = _gpr_normalize(model, args[0], targets, n_rows, context)
        lifecycle_admit_fields(fields)
        targets = scaled.targets
        y_mean = scaled.mean
        y_std = scaled.stddev
    var kernel_fit = py_item(fields, nk[].k__kernel)
    py_setitem(fields, nk[].k_optimizer_runs_, Python.list())
    if py_item(fields, nk[].k__optimizer) is not None and gp_n_dims(py_item(fields, nk[].k__kernel), context) > 0:
        kernel_fit = _gpr_optimize(model, args[0], x, targets, n_rows, n_cols, context)
    var arrays = gp_kernel_arrays(kernel_fit, context)
    # EVERY SIZE IS A FUNCTION OF (n_rows, n_cols) ALONE.
    var l_out = family_array(Python.tuple(n_rows, n_rows), "<f4", context)
    var dual = family_array(Python.tuple(n_rows), "<f4", context)
    # info, nb, logdet, ydotalpha, lml -- in that order.
    var scratch = GPRFitScratch()
    var ext = _gpr_ext(model, args[0], context)
    var connection = GPConnection(ext)
    var kernel = gp_kernel_view(arrays)
    var info = 0
    var alpha = Float64(py=py_item(fields, nk[].k__alpha))
    while True:  # driver-loop: over the tenfold ridge retries (alpha up to 1.0)
        # ORDER MATCHES bindings/_mojolearn_gp.mojo::gpr_fit_binding.
        # x, y, kinds, kparams, ls_len, ls, l_out, dual_out, scalars_out;
        # n_train, n_features, n_nodes, n_ls, alpha
        var request = GPRFitRequest(Int(py=classical_address(x)), Int(py=classical_address(targets)),
            Int(py=classical_address(l_out)), Int(py=classical_address(dual)), scratch.address(),
            n_rows, n_cols, kernel.copy(), alpha, (connection.native.capabilities & 2) == 2)
        info = gp_run(connection, request)
        lifecycle_admit_fields(fields)
        _ = targets  # keep the Python object alive through the native call above
        _ = x  # keep the Python object alive through the native call above
        _ = scratch  # keep the Python object alive through the native call above
        _ = dual  # keep the Python object alive through the native call above
        _ = l_out  # keep the Python object alive through the native call above
        # A ridge too small for float32: a positive alpha is raised tenfold
        # and the fit repeated until the factor exists or the ridge reaches
        # the kernel's unit diagonal, with a warning naming the ridge used.
        if info == 0 or not alpha > 0.0 or alpha >= 1.0:
            break
        var raised = min(alpha * 10.0, 1.0)
        py_setitem(fields, nk[].k__alpha, PythonObject(raised))
        var message = (String(_GPR) + ": K + alpha*I is not positive "
                       + "definite in float32 with alpha=" + String(py_call(b.format, PythonObject(alpha), "g"))
                       + "; refitting with alpha=" + String(py_call(b.format, PythonObject(raised), "g"))
                       + ". Pass a larger alpha to skip this step.")
        metric_warn(message, b.RuntimeWarning, context)
        alpha = raised
    var sp = scratch.scalars.unsafe_ptr()
    _ = scratch  # keep the Python object alive through the native call above
    py_setitem(fields, nk[].k_X_train_, x)
    py_setitem(fields, nk[].k_y_train_, targets)
    py_setitem(fields, nk[].k__y_train_mean, PythonObject(y_mean))
    py_setitem(fields, nk[].k__y_train_std, PythonObject(y_std))
    py_setitem(fields, nk[].k_normalize_y_, PythonObject(normalize_y))
    py_setitem(fields, nk[].k_kernel_, kernel_fit)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(n_cols))
    py_setitem(fields, nk[].k_L_, l_out)
    py_setitem(fields, nk[].k_alpha_, dual)
    py_setitem(fields, nk[].k_info_, PythonObject(info))
    py_setitem(fields, nk[].k_nb_, PythonObject(Int(sp[1])))
    _ = scratch  # keep the Python object alive through the native call above
    py_setitem(fields, nk[].k_log_marginal_likelihood_value_, PythonObject(sp[4]))
    _ = scratch  # keep the Python object alive through the native call above
    py_setitem(fields, nk[].k__logdet, PythonObject(sp[2]))
    _ = scratch  # keep the Python object alive through the native call above
    py_setitem(fields, nk[].k__ydotalpha, PythonObject(sp[3]))
    _ = scratch  # keep the Python object alive through the native call above
    _ = arrays^
    _ = scratch^


def _gpr_fitted(fields: PythonObject, message: String) raises:
    var nk = gp_keys()
    if not py_contains(fields, nk[].k_alpha_):
        raise Error(String(_GPR) + ": " + message)


def _gpr_query(fields: PythonObject, source: PythonObject, context: PythonObject,
               entry_tests: Bool = False) raises -> GpQuery:
    """`as_f32_c(X, ndim=2, name="X")` with the fitted feature count, as a
    GpQuery (bindings/gp_query_x_door.mojo; lane a7a): `entry_tests` (the
    resident predict, which returns the query's status words) keeps a
    cross-validation fold on the device. A caller whose entry returns no
    status word calls gp_query_scan."""
    # The public door already admitted this X as C-order float32 and
    # registered it (bindings/gp_svm_records.mojo): no second snapshot.
    var q = gp_query(gp_fp_words_source(fields, source, context), "GaussianProcessRegressor", context, entry_tests)
    var nk = gp_keys()
    var fitted = Int(py=py_item(fields, nk[].k_n_features_in_))
    if q.cols != fitted:
        raise Error(String(_GPR) + ": X has " + String(q.cols) + " "
                    + "features, fit saw " + String(fitted))
    return q^

def _gpr_normalization(fields: PythonObject) raises -> GPRNormalization:
    var b = native_loaded_module("builtins")
    var nk = gp_keys()
    var enabled = Bool(py=py_call(b.bool, py_get(fields, nk[].k_normalize_y_, PythonObject(False))))
    if enabled:
        return GPRNormalization(True, read_float_like(py_item(fields, nk[].k__y_train_std)),
            read_float_like(py_item(fields, nk[].k__y_train_mean)))
    return GPRNormalization(False, 1.0, 0.0)


def _gpr_predict(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`predict(X, return_std, return_cov)`; args = (binding, X, return_std, return_cov)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    var fields = py_fields(model)
    var return_std = read_bool(args[2])
    var return_cov = read_bool(args[3])
    if return_cov and return_std:
        raise Error("RuntimeError: " + String(_GPR) + ": at most one of return_std "
                    + "or return_cov can be requested (scikit-learn's rule)")
    if return_cov:
        return _gpr_predict_cov(model, args, context)
    var result = _gpr_predict_result(model, fields, args[0], args[1], return_std, False, context)
    if return_std:
        return Python.tuple(result.mean, result.stddev)
    return result.mean


def _gpr_predict_result(model: PythonObject, fields: PythonObject,
                        binding: PythonObject, source: PythonObject, return_std: Bool,
                        private_mean: Bool, context: PythonObject) raises -> GPRPredictionRoom:
    """One existing query route; score can retain its mean in native storage."""
    _gpr_fitted(fields, "call fit() first (the unfitted-prior arm of sklearn's predict is not implemented)")
    var ext = _gpr_ext(model, binding, context)
    var connection = GPConnection(ext)
    var caps = connection.native.capabilities
    var resident = (caps & 4) == 4
    var gq = _gpr_query(fields, source, context, resident)
    var q = gq.q
    var n_star = gq.rows
    var nk = gp_keys()
    var xt = gp_f32(fields, nk[].k_X_train_, "X_train_", 2, context)
    var n_train = Int(py=xt.shape[0])
    var arrays = gp_kernel_arrays_reused(model, gp_model_kernel(fields), context)  # packed once per kernel state
    var mean = GPRPredictionRoom(n_star, private_mean, context)
    # The variance, std and clamp outputs exist only for return_std (lane
    # p3-svm-gp-kernel, row 628): every binding leaves their addresses
    # untouched when return_std is 0, so a mean-only predict passes 0.
    var variance = List[Float32]()
    var std = PythonObject(None)
    var clamped = PythonObject(None)
    var var_address = 0
    var std_address = 0
    var clamped_address = 0
    if return_std:
        variance = List[Float32](length=n_star, fill=0.0)
        std = family_array(Python.tuple(n_star), "<f4", context)
        clamped = family_array(Python.tuple(n_star), "<i4", context)
        var_address = Int(variance.unsafe_ptr())
        std_address = Int(py=classical_address(std))
        clamped_address = Int(py=classical_address(clamped))
    var lf = gp_f32(fields, nk[].k_L_, "L_", -1, context)
    var dual = gp_f32(fields, nk[].k_alpha_, "alpha_", -1, context)
    var normalization = _gpr_normalization(fields)
    var route = 1 if (caps & 2) == 2 else 0
    var lease = 0
    if not resident:
        # These entries return no status word: the query is tested here.
        gp_query_scan(gq, "GaussianProcessRegressor", context)
    if resident:
        # Device-resident fitted state (lane ne1-a-gp-svm): X_train_, alpha_
        # and L_ cross to the device once per fitted state; the lease word
        # follows the pointer route's params. Lease 0 (an array the binding
        # reads is not the field itself, or cannot be made read-only) uploads
        # per call, as before.
        # The lease is taken on the fitted fields themselves (the owners of the words); the admitted arrays
        # are those fields or, with NumPy connected, views of them (fitted_reads_stored).
        var own_xt = py_item(fields, nk[].k_X_train_)
        var own_lf = py_item(fields, nk[].k_L_)
        var own_dual = py_item(fields, nk[].k_alpha_)
        if fitted_reads_stored(xt, own_xt) and fitted_reads_stored(lf, own_lf) and fitted_reads_stored(dual, own_dual):
            var mirrors = List[PythonObject]()
            mirrors.append(own_xt)
            mirrors.append(own_dual)
            mirrors.append(own_lf)
            lease = gp_resident_lease(model, _GPR_RESIDENT_SLOT, connection, mirrors)
        else:
            fitted_resident_drop(model, _GPR_RESIDENT_SLOT)
        route = 2
    # ORDER MATCHES bindings/_mojolearn_gp.mojo::gpr_predict_binding.
    # xtrain, l, dual, xstar, kinds, kparams, ls_len, ls, mean_out, var_out, std_out, clamped_out;
    # n_train, n_features, n_star, n_nodes, n_ls, return_std, info (+ normalize_y, y_std, y_mean)
    # (+ lease: gpr_predict_resident_binding)
    var kernel = gp_kernel_view(arrays)
    var request = GPRQueryRequest(Int(py=classical_address(xt)), Int(py=classical_address(lf)),
        Int(py=classical_address(dual)), Int(py=gp_query_address(gq)), mean.mean_address(),
        var_address, std_address, clamped_address, n_train, Int(py=py_item(fields, nk[].k_n_features_in_)), n_star,
        kernel^, Int(py=py_item(fields, nk[].k_info_)), return_std, normalization.enabled, normalization.stddev,
        normalization.mean, route, lease, gq.store.base_id if gq.store.active() else -1,
        gq.store.base_rows if gq.store.active() else 0, gq.store.index_id if gq.store.active() else -1)
    var answer = gp_run(connection, request)
    lifecycle_admit_fields(fields)
    if resident:
        gp_query_refuse(answer.finite, answer.range_status, gq.store, "GaussianProcessRegressor")
    var n_clamped = answer.value
    _ = dual  # keep the Python object alive through the native call above
    _ = lf  # keep the Python object alive through the native call above
    _ = xt  # keep the Python object alive through the native call above
    _ = q  # keep the Python object alive through the native call above
    _ = variance  # keep the Python object alive through the native call above
    _ = mean  # keep the Python object alive through the native call above
    _ = clamped  # keep the Python object alive through the native call above
    _ = std  # keep the Python object alive through the native call above
    _ = xt^
    _ = lf^
    _ = dual^
    _ = q^
    _ = arrays^
    _ = variance^
    if return_std:
        py_setitem(fields, nk[].k_clamped_, clamped)
        py_setitem(fields, nk[].k_n_clamped_, PythonObject(n_clamped))
        _ = clamped  # keep the Python object alive through the native call above
        _ = std  # keep the Python object alive through the native call above
        _ = mean  # keep the Python object alive through the native call above
        mean.stddev = std
    return mean^


def _gpr_predict_cov(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`predict(X, return_cov=True)`: (mean, cov) through `gpr_predict_cov`."""
    var b = native_loaded_module("builtins")
    var fields = py_fields(model)
    _gpr_fitted(fields, "call fit() first (the unfitted-prior arm of sklearn's predict is not implemented)")
    # This entry returns no status word: the query is tested here (lane a7a).
    var gq = _gpr_query(fields, args[1], context)
    gp_query_scan(gq, "GaussianProcessRegressor", context)
    var q = gq.q
    var n_star = Int(py=q.shape[0])
    var nk = gp_keys()
    var xt = gp_f32(fields, nk[].k_X_train_, "X_train_", 2, context)
    var n_train = Int(py=xt.shape[0])
    var arrays = gp_kernel_arrays_reused(model, gp_model_kernel(fields), context)  # packed once per kernel state
    var ext = _gpr_ext(model, args[0], context)
    var connection = GPConnection(ext)
    gp_require(connection.native, GP_CAP_COVARIANCE, "gpr_predict_cov")
    # n_star >= 1 (as_f32_c refuses an empty X), so max(n, 1) is n.
    var mean = family_array(Python.tuple(n_star), "<f4", context)
    var cov = family_array(Python.tuple(n_star, n_star), "<f4", context)
    var lf = gp_f32(fields, nk[].k_L_, "L_", -1, context)
    var dual = gp_f32(fields, nk[].k_alpha_, "alpha_", -1, context)
    var normalization = _gpr_normalization(fields)
    var kernel = gp_kernel_view(arrays)
    var request = GPRCovarianceRequest(Int(py=classical_address(xt)), Int(py=classical_address(lf)),
        Int(py=classical_address(dual)), Int(py=classical_address(q)), Int(py=classical_address(mean)),
        Int(py=classical_address(cov)), n_train, Int(py=py_item(fields, nk[].k_n_features_in_)), n_star,
        kernel^, Int(py=py_item(fields, nk[].k_info_)), normalization.enabled, normalization.stddev, normalization.mean)
    _ = gp_run(connection, request)
    lifecycle_admit_fields(fields)
    _ = dual  # keep the Python object alive through the native call above
    _ = lf  # keep the Python object alive through the native call above
    _ = xt  # keep the Python object alive through the native call above
    _ = q  # keep the Python object alive through the native call above
    _ = cov  # keep the Python object alive through the native call above
    _ = mean  # keep the Python object alive through the native call above
    _ = xt^
    _ = lf^
    _ = dual^
    _ = q^
    _ = arrays^
    return Python.tuple(mean, cov)


def _gpr_sample_y(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`sample_y(X, n_samples, random_state)`; args = (binding, X, n_samples, random_state)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    var fields = py_fields(model)
    _gpr_fitted(fields, "call fit() first (sampling the unfitted prior is not implemented)")
    if not _is_integral(args[2], context):
        raise Error("TypeError: " + String(_GPR) + ": n_samples must be an int")
    var seed = args[3]
    var bad = not _is_integral(seed, context)
    var nk = gp_keys()
    if not bad:
        var value = family_call(b.int, seed)
        bad = not (Bool(py=py_call(py_attr(b.int, "__ge__"), value, PythonObject(0)))
                   and Bool(py=py_call(py_attr(b.int, "__lt__"), value, py_item(context, nk[].k_family_gp_seed_bound))))
    if bad:
        raise Error(String(_GPR) + ": sample_y needs random_state to "
                    + "be an int in [0, 2**64), got " + family_repr(seed) + "; it is the key of every "
                    + "draw (DEVIATION 2793)")
    seed = family_call(b.int, seed)
    var n = read_int_like(args[2])
    # This entry returns no status word: the query is tested here (lane a7a).
    var gq = _gpr_query(fields, args[1], context)
    gp_query_scan(gq, "GaussianProcessRegressor", context)
    var q = gq.q
    var n_star = Int(py=q.shape[0])
    var xt = gp_f32(fields, nk[].k_X_train_, "X_train_", 2, context)
    var n_train = Int(py=xt.shape[0])
    var arrays = gp_kernel_arrays_reused(model, gp_model_kernel(fields), context)  # packed once per kernel state
    # Never a zero-length buffer: a refused n still addresses real memory
    # (the binding refuses n_samples < 1 by name).
    var out = family_array(Python.tuple(n_star, n) if n_star * n >= 1 else Python.tuple(1), "<f4", context)
    var lf = gp_f32(fields, nk[].k_L_, "L_", -1, context)
    var dual = gp_f32(fields, nk[].k_alpha_, "alpha_", -1, context)
    var ext = _gpr_ext(model, args[0], context)
    var seed_bits = gp_seed_word(seed)
    var normalization = _gpr_normalization(fields)
    # Admit the actual native provider capability at this boundary position.
    var connection = GPConnection(ext)
    gp_require(connection.native, GP_CAP_SAMPLE, "gpr_sample_y")
    var kernel = gp_kernel_view(arrays)
    var request = GPRSampleRequest(Int(py=classical_address(xt)), Int(py=classical_address(lf)),
        Int(py=classical_address(dual)), Int(py=classical_address(q)), Int(py=classical_address(out)),
        n_train, Int(py=py_item(fields, nk[].k_n_features_in_)), n_star, kernel^, Int(py=py_item(fields, nk[].k_info_)),
        n, Int(seed_bits & UInt64(0xFFFFFFFF)), Int(seed_bits >> 32), normalization.enabled,
        normalization.stddev, normalization.mean)
    _ = gp_run(connection, request)
    lifecycle_admit_fields(fields)
    _ = dual  # keep the Python object alive through the native call above
    _ = lf  # keep the Python object alive through the native call above
    _ = xt  # keep the Python object alive through the native call above
    _ = q  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = xt^
    _ = lf^
    _ = dual^
    _ = q^
    _ = arrays^
    if n_star * n < 1:
        raise Error("mojolearn: cannot reshape size 1 into (" + String(n_star) + ", " + String(n) + ")")
    return out


def _gpr_theta(theta: PythonObject, context: PythonObject) raises -> List[Float64]:
    """`[float(t) for t in _flatten(theta)] if _shape_of(theta) else [float(theta)]`."""
    var b = native_loaded_module("builtins")
    var values = List[Float64]()
    if py_type(theta) is b.int or py_type(theta) is b.float:
        values.append(read_float_like(theta))
        return values^
    var view = classical_view(theta, context, "theta")
    if Int(py=view.ndim) == 0:
        host_inference_scalar(theta, context)
        values.append(read_float_like(theta))
        return values^
    var wide = admit_family_f64(view, "theta", context)
    var count = Int(py=wide.size)
    var wp = FAMILY_F64P(unsafe_from_address=Int(py=classical_address(wide)))
    _ = wide  # keep the Python object alive through the native call above
    for i in range(count):  # driver-loop: over the kernel hyperparameters (n_dims entries)
        values.append(wp[i])
        _ = wide  # keep the Python object alive through the native call above
    _ = wide^
    _ = view^
    return values^


def _gpr_log_marginal_likelihood(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`log_marginal_likelihood(theta, eval_gradient, clone_kernel)`;
    args = (binding, theta, eval_gradient, clone_kernel)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    var fields = py_fields(model)
    _gpr_fitted(fields, "call fit() first")
    var eval_gradient = args[2]
    var nk = gp_keys()
    if args[1] is not None:
        if not py_contains(Python.tuple(PythonObject(True), PythonObject(False)), eval_gradient):
            raise Error("TypeError: " + String(_GPR) + ": eval_gradient must be a bool")
        var kern = py_item(fields, nk[].k_kernel_)
        var theta = _gpr_theta(args[1], context)
        var n_dims = gp_n_dims(kern, context)
        if len(theta) != n_dims:
            raise Error(String(_GPR) + ": theta has " + String(len(theta)) + " entries, "
                        + "kernel_ has " + String(n_dims) + " free hyperparameters")
        var ext = _gpr_ext(model, args[0], context)
        var connection = GPConnection(ext)
        gp_require(connection.native, GP_CAP_THETA, "gp_theta_params")
        var params = List[Float64](length=len(theta), fill=0.0)
        var request = GPThetaRequest(Int(theta.unsafe_ptr()), Int(params.unsafe_ptr()), len(theta))
        _ = gp_run(connection, request)
        lifecycle_admit_fields(fields)
        _ = theta
        _ = params
        var xt = gp_f32(fields, nk[].k_X_train_, "X_train_", 2, context)
        var yt = gp_f32(fields, nk[].k_y_train_, "y_train_", 1, context)
        var at = gp_with_free_values(kern, params, List[Float64](), context)
        var result = _gpr_lml_grad(model, args[0], at, xt, yt, Int(py=xt.shape[0]), Int(py=xt.shape[1]), context)
        var lml = result.likelihood
        var info = result.info
        var grad = List[Float64]()
        swap(grad, result.gradient)
        if info != 0:
            lml = Float64(py=py_call(b.float, PythonObject("-inf")))
            grad = List[Float64](length=len(theta), fill=0.0)
        _ = xt^
        _ = yt^
        if Bool(py=py_call(b.bool, eval_gradient)):
            var packed = Python.list()
            for i in range(len(grad)):  # driver-loop: pack the public hyperparameter gradient
                _ = py_call(packed.append, PythonObject(grad[i]))
            return Python.tuple(PythonObject(lml), packed)
        return PythonObject(lml)
    if read_bool(eval_gradient):
        raise Error(String(_GPR) + ": eval_gradient=True needs a theta, "
                    + "scikit-learn's rule (_gpr.py:582)")
    var info = Int(py=py_item(fields, nk[].k_info_))
    if info != 0:
        raise Error("RuntimeError: " + String(_GPR) + ": the factorization "
                    + "failed (info=" + String(info) + "), so the leading minor of order "
                    + String(info) + " of K + alpha*I was not positive definite and "
                    + "there is no marginal likelihood to report. For a Gaussian "
                    + "process that is a RESULT and not a bug: this kernel and "
                    + "this ridge do not describe these points. The usual causes "
                    + "are duplicate or near-duplicate training rows, a length "
                    + "scale far larger than the spread of the data, and alpha=0. "
                    + "sklearn's optimizer answers -inf here (_gpr.py:593) "
                    + "because it is comparing candidates; there is no optimizer "
                    + "in this lane (DEVIATION 1761), so this refuses instead. "
                    + "DEVIATION 1634")
    return py_item(fields, nk[].k_log_marginal_likelihood_value_)


def _gpr_score(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`score(X, y)`: R^2 from `linear_model._r2_sums`' one program (the y
    mean rounded to float32 on the device, both sums of squares binary64);
    1.0 for a constant target predicted exactly, else 0.0 when SS_tot is 0.
    args = (binding, X, y)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    var pred = _gpr_predict_result(model, fields, args[0], args[1], False, True, context)
    var n = pred.rows
    var view = classical_view(args[2], context, "y")
    if Int(py=view.ndim) != 1 or Int(py=view.shape[0]) != n:
        raise Error(String(_GPR) + ": y must be 1-D with one "
                    + "entry per row of X, got shape " + family_shape_repr(view) + " against "
                    + String(n) + " predictions")
    var nk = gp_keys()
    if not py_contains(context, nk[].k_family_metrics_prog_context):
        raise Error("ImportError: mojolearn GaussianProcessRegressor.score needs the metrics owner (mojolearn._expansion_metrics)")
    # The admitted view goes on to the float32 cast (lane p3-svm-gp-kernel,
    # row 629): y is not viewed and converted a second time.
    var t = admit_family(view, 1, "y", context).array
    _ = view^
    # A CPU route resolved beside a GPU set scores on the CPU metrics image
    # its route holds; every other route and every module scores as before.
    var cpu_metrics = gp_route_cpu_metrics(args[0])
    var result = gpr_score_result(pred.score.value(), t, cpu_metrics, context)
    _ = pred
    _ = t
    return PythonObject(result)


def gp_regressor_operation(model: PythonObject, operation: Int, args: GPArgumentPins,
                           context: PythonObject) raises -> PythonObject:
    """GaussianProcessRegressor's public operations: args[0] is the resolved binding."""
    if operation == GP_OPN_FAMILY_GP_GPR_FIT:
        _gpr_fit(model, args, context)
        return model
    if operation == GP_OPN_FAMILY_GP_GPR_PREDICT:
        return _gpr_predict(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPR_SAMPLE_Y:
        return _gpr_sample_y(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPR_LML:
        return _gpr_log_marginal_likelihood(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPR_SCORE:
        return _gpr_score(model, args, context)
    raise Error("RuntimeError: unknown gaussian process regressor operation code " + String(operation))


def gp_regressor_operation(model: PythonObject, operation: Int, args: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    # Compatibility UNPACK for internal archive/model-selection callers.
    # Public GP lifecycle already owns these slots in its native call record.
    var inputs = GPArgumentPins(args)
    return gp_regressor_operation(model, operation, inputs, context)
