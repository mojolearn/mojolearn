# SPDX-License-Identifier: Apache-2.0
"""RBFSampler.transform of one row block for the multi-process driver
(bindings/parallel_shard_native_door.mojo `_transform_rbf_sampler`: its
zero-row call, and the worker's RBF_ROWS request on each row block).

Why a leaf door and not the member (lane typed-core-L2, wave 5, 2026-12-04):
the public transform runs the KernelApprox member over the estimator's held
state (providers/python/member_kernel_approx_boundary_door.mojo
`kernel_approx_public_transform`). A worker's model is rebuilt from the
state record for each call (`shard_stored_model`), so it never has a held
state: the member path would pay, per worker and per call (per row block when
the state rides with each block), a route resolution, `member_resolve_family`,
a NEW and an IMPORT that copies random_weights_ (d x q) and random_offset_.
The old door (`_rbf_transform`, bindings/kernel_methods_native_door.mojo,
recoverable at 4779b1e612) admitted the two fitted arrays by address and ran
one provider request. This file is that function, restored whole: the same
UNPACK reads and refusals in the same order (`km_rbf_transform_unpack` of
4779b1e612 bindings/kernel_methods_boundary_unpack.mojo), the same request
(`km_rbf_transform_call`, provider operation 12) with the GIL released. A
binding without the provider (`fast`; the driver admits IDENTICAL only, so
this is never reached from it today) runs the image's own table
(`kernel_method_member_provider`), whose bodies are the list entries' that
the old `km_listed` called: the member route's own rule
(`kernel_approx_device_route`).
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family_meta
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_field
from bindings.kernel_methods_boundary_pack import km_matrix
from bindings.kernel_methods_boundary_unpack import km_extension, km_int, km_number, km_tuple
from bindings.py_balanced import py_contains, py_fields
from bindings.svm_keys_unpack import svm_keys
from kernel_methods.km_door_run import km_check_features
from kernel_methods.native_call_run import km_call_admit, km_call_run, km_rbf_transform_call
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from providers.python.kernel_method_descriptor_pyapi_door import kernel_method_member_provider
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_provider_id


def rbf_shard_transform(model: PythonObject, args: PythonObject, context: PythonObject, x_meta: ArrayMetadata,
                        x_pin: ArrayPin) raises -> PythonObject:
    """`RBFSampler.transform(X)` of one block: scale_ * cos(X @ random_weights_
    + random_offset_). `args` is (binding, X); `x_meta` / `x_pin` are X's
    admission. The fitted fields are read by address (no copy)."""
    classical_connect_numpy(context)
    var where = String("RBFSampler")
    var fields = py_fields(model)
    var nk = svm_keys()
    if not py_contains(fields, nk[].k_random_weights_):
        raise Error("mojolearn " + where + ": call fit before transform")
    var m = x_meta.source.rows
    var d = x_meta.source.cols
    var fitted = km_int(family_field(fields, "n_features_in_"), "n_features_in_")
    km_check_features(d, fitted, where)
    var weights_pin = ArrayPin()
    var offset_pin = ArrayPin()
    var weights_meta = admit_family_meta(family_field(fields, "random_weights_"), 2, "random_weights_", context,
        weights_pin)
    var q = weights_meta.source.cols
    var params_in = km_tuple(family_field(fields, "_params"), 2, "_params")
    var gamma = km_number(params_in[0], "gamma", context)
    var seed = km_int(params_in[1], "random_state")
    var offset_meta = admit_family_meta(family_field(fields, "random_offset_"), 1, "random_offset_", context,
        offset_pin)
    if weights_meta.source.rows != d or offset_meta.count != q:
        raise Error("ValueError: RBFSampler fitted arrays do not match the fitted dimensions")
    var route = km_extension(fields, args[0], where, context)
    var sigma = km_number(family_field(fields, "sigma_"), "sigma_", context)
    var scale = km_number(family_field(fields, "scale_"), "scale_", context)
    # The provider of the route, else (a module without one) the image's own
    # table; `table` keeps it loaded through RUN.
    var provider_id = route.provider_id
    var table = route.native
    if not route.described():
        table = kernel_method_member_provider(fields, args[0])
        provider_id = neural_descriptor_provider_id(table)
    var dst = km_matrix(m, q, context)
    var call = km_rbf_transform_call(weights_meta.source.addr, offset_meta.source.addr, x_meta.source.addr,
                                     dst.address, d, q, gamma, seed, sigma, scale, m)
    km_call_admit(provider_id, call)
    try:
        with GILReleased(Python()):
            _ = km_call_run(provider_id, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = weights_pin
        _ = offset_pin
        _ = dst
        raise released_error^
    # The fitted arrays, X and the table outlive RUN.
    _ = weights_pin^
    _ = offset_pin^
    _ = weights_meta
    _ = offset_meta
    _ = x_meta
    _ = x_pin
    _ = table
    return dst.value
