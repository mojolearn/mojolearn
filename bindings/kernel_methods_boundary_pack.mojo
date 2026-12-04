# SPDX-License-Identifier: Apache-2.0
# PACK of the kernel methods door (bindings/kernel_methods_native_door.mojo):
# the public arrays an operation writes, the fitted fields of KernelRidge,
# Nystroem and RBFSampler (the member PACK of a meta-estimator's KernelRidge;
# the public doors pack views, providers/python/member_*_boundary_door.mojo)
# and the pickle state. KernelRidge's resident device copy is its member
# state's (lane typed-core-L2, wave 4c); `_resident_holder` is still popped
# from a pickle and reset at unpickle for the archive finalizer's sake.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_setitem
from bindings.classical_arrays_door import classical_address
from bindings.mode_metadata_native_door import _fields
from bindings.public_attributes_native_door import _string_keys
from bindings.family_common_pack import family_array
from bindings.svm_keys_unpack import svm_keys
from bindings.kernel_methods_boundary_unpack import KmUnpacked

comptime _HOLDER = "_resident_holder"


@fieldwise_init
struct KmArray(Movable):
    """A public array and its address for RUN."""
    var value: PythonObject
    var address: Int


def km_vector(count: Int, typestr: String, context: PythonObject) raises -> KmArray:
    var value = family_array(Python.tuple(PythonObject(count)), typestr, context)
    return KmArray(value, Int(py=classical_address(value)))


def km_matrix(rows: Int, cols: Int, context: PythonObject) raises -> KmArray:
    """`rows` x `cols` zeroed float32 cells."""
    var value = family_array(Python.tuple(PythonObject(rows), PythonObject(cols)), "<f4", context)
    return KmArray(value, Int(py=classical_address(value)))


def km_krr_public(rows: Int, targets: Int, squeeze: Bool, context: PythonObject) raises -> KmArray:
    """dual_coef_ or a prediction: (rows,) for a 1-D target, else (rows, targets)."""
    if squeeze:
        return km_vector(rows, "<f4", context)
    return km_matrix(rows, targets, context)


# ---------------------------------------------------------------- fitted state


def km_krr_fit_pack(model: PythonObject, u: KmUnpacked, kept: PythonObject, dual: PythonObject,
                    info: Int) raises:
    """KernelRidge's fitted fields (the member PACK of a meta-estimator's
    KernelRidge). `kept` (X_fit_) is an owned copy, never the caller's own X
    (hazard class A, caller-aliased inputs, lane p3-svm-gp-kernel). The
    resident device copy is the member state's (lane typed-core-L2, wave 4c)."""
    var nk = svm_keys()
    var fields = u.fields
    py_setitem(fields, nk[].k_X_fit_, kept)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(u.cols))
    py_setitem(fields, nk[].k_n_targets_, PythonObject(u.targets))
    py_setitem(fields, nk[].k__squeeze, PythonObject(u.squeeze))
    py_setitem(fields, nk[].k_dual_coef_, dual)
    py_setitem(fields, nk[].k_info_, PythonObject(info))
    py_setitem(fields, nk[].k__kernel_params, Python.tuple(
        PythonObject(u.kernel.kernel), PythonObject(u.kernel.degree), PythonObject(u.kernel.gamma),
        PythonObject(u.kernel.coef0), PythonObject(u.alpha)))


def km_nys_fit_pack(u: KmUnpacked, components: PythonObject, indices: PythonObject, normalization: PythonObject,
                    eigenvalues: PythonObject, eigenvectors: PythonObject, sweeps: Int) raises:
    var nk = svm_keys()
    var fields = u.fields
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(u.cols))
    py_setitem(fields, nk[].k_components_, components)
    py_setitem(fields, nk[].k_component_indices_, indices)
    py_setitem(fields, nk[].k_normalization_, normalization)
    py_setitem(fields, nk[].k_eigenvalues_, eigenvalues)
    py_setitem(fields, nk[].k_eigenvectors_, eigenvectors)
    py_setitem(fields, nk[].k_sweeps_, PythonObject(sweeps))
    py_setitem(fields, nk[].k__kernel_params, Python.tuple(
        PythonObject(u.kernel.kernel), PythonObject(u.kernel.degree), PythonObject(u.kernel.gamma),
        PythonObject(u.kernel.coef0), PythonObject(u.seed)))


def km_rbf_fit_pack(u: KmUnpacked, weights: PythonObject, offset: PythonObject, sigma: Float64,
                    scale: Float64) raises:
    var nk = svm_keys()
    var fields = u.fields
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(u.cols))
    py_setitem(fields, nk[].k_random_weights_, weights)
    py_setitem(fields, nk[].k_random_offset_, offset)
    py_setitem(fields, nk[].k_sigma_, PythonObject(sigma))
    py_setitem(fields, nk[].k_scale_, PythonObject(scale))
    py_setitem(fields, nk[].k__params, Python.tuple(PythonObject(u.kernel.gamma), PythonObject(u.seed)))


def km_getstate(model: PythonObject) raises -> PythonObject:
    var state = py_call(builtin_types()[].t_dict, _fields(model))
    _ = py_call(state.pop, PythonObject(_HOLDER), PythonObject(None))
    _ = py_call(state.pop, "_native_kernel_method_provider", PythonObject(None))
    return state


def km_setstate(model: PythonObject, state: PythonObject) raises:
    var fields = _fields(model)
    if py_type(state) is not builtin_types()[].t_dict:
        raise Error("TypeError: kernel state requires an ordinary native dictionary")
    _string_keys(state)
    _ = py_call(fields.update, state)
    py_setitem(fields, _HOLDER, Python.dict())
