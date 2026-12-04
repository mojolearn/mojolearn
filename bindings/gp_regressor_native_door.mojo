# SPDX-License-Identifier: Apache-2.0
# GaussianProcessRegressor boundary admission (UNPACK): the estimator's own
# parameter checks (`_gpr_validate`), its binding and mode check (`_gpr_ext`)
# and the theta admission of log_marginal_likelihood. Every public operation
# runs over the Gp member with the view hold
# (providers/python/gpr_member_public_door.mojo; lane typed-core-L2, wave 4f).
# TOMBSTONE (door code, not an experiment): the door's own fit / predict /
# predict_cov / sample_y / log_marginal_likelihood / score paths, its
# normalization, optimizer and gradient helpers and its resident record
# (`gpr_resident_fitted_v1`) were deleted when the class moved onto the
# member; recoverable at the parent of the commit that removed them.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family_f64
from bindings.native_loaded_module_door import native_loaded_module
from bindings.metrics_native_support_door import metric_is_integral, metric_is_bool
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.py_balanced import py_call, py_type, py_contains, py_fields, py_setitem
from bindings.py_attr import py_attr
from bindings.classical_arrays_door import classical_address
from bindings.classical_validate_unpack import classical_view
# thin-unpack-kit (2026-11-11): one C-API read per scalar parameter in place
# of a call of the builtin bool/int/float (same semantics and exceptions).
from bindings.boundary_read_door import read_bool, read_int_like, read_float_like
from bindings.family_common_unpack import (
    family_repr,
    family_is_str,
    family_isinstance,
    FAMILY_F64P,
)
from bindings.family_common_pack import (
    family_call,
    family_field,
)
from bindings.gp_common_native_pack import gp_extension
from bindings.gp_keys_unpack import gp_keys
from bindings.py_balanced import py_item

comptime _GPR = "mojolearn GaussianProcessRegressor"
comptime _K_PROD = 5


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



def _gpr_theta(theta: PythonObject, context: PythonObject) raises -> List[Float64]:
    """`[float(t) for t in _flatten(theta)] if _shape_of(theta) else [float(theta)]`."""
    var bt = builtin_types()
    var values = List[Float64]()
    if py_type(theta) is bt[].t_int or py_type(theta) is bt[].t_float:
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

