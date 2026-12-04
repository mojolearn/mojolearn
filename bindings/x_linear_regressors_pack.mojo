# SPDX-License-Identifier: Apache-2.0
# PACK of the plain regressors' fits: the flat float32 result of
# x_linear/door_run.mojo `xl_fit_run` / `xl_huber_fit_run` becomes the
# fitted attributes (the names, types, shapes and order the Python wrote),
# one function per public operation; nothing is published before the fit
# returned. UNPACK is bindings/x_linear_regressors_unpack.mojo.
from std.ffi import c_int, c_long
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.x_linear_common_unpack import _xl_float, _xl_slice
from bindings.py_balanced import py_setitem
from bindings.x_linear_keys_unpack import x_linear_keys


def _xl_set_linear(fields: PythonObject, out_buf: PythonObject, d: Int, context: PythonObject) raises:
    """coef_ = vals[:d] (float32 Array), intercept_ = float(vals[d])."""
    var nk = x_linear_keys()
    py_setitem(fields, nk[].k_coef_, _xl_slice(out_buf, 0, d, Python.tuple(d), context))
    py_setitem(fields, nk[].k_intercept_, _xl_float(out_buf, d))


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `xl_fit_glm_pack` is
# deleted: the GLM's fitted attributes are views of its XLinear member state
# (providers/python/member_xlinear_boundary_door.mojo `_xl_regressor_pack_views`, same
# attributes in the same order; the out-of-range refusal is the member's, in the
# same words). Code recoverable at f2b535acaf.


def _xl_huber_mask(flags: PythonObject, address: Int, count: Int) raises -> PythonObject:
    # The private <u1 output already has one completed native flag per row.
    # Keep its owner live while publishing directly into one final bool list.
    ref cpy = Python().cpython()
    var raw = cpy.lib.get_function[PyObjectPtr]("PyList_New")(count)
    if not raw:
        raise cpy.unsafe_get_error()
    # Own the NULL-filled list immediately: partial failures release every
    # initialized slot, while CPython skips the uninitialized NULL slots.
    var out = PythonObject(from_owned=raw)
    var box = cpy.lib.get_function[PyObjectPtr]("PyBool_FromLong")
    var set_item = cpy.lib.get_function[c_int]("PyList_SetItem")
    var data = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(count):  # driver-loop: publish completed native Huber result bytes as Python bool slots
        var item = box(c_long(data[i] != 0))
        if not item:
            raise cpy.unsafe_get_error()
        # SetItem steals the new reference on both success and failure.
        if set_item(out._obj_ptr, i, item) != 0:
            raise cpy.unsafe_get_error()
    _ = flags
    return out


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `xl_fit_huber_pack` is
# deleted: HuberRegressor publishes views of its XLinear member state
# (providers/python/member_xlinear_boundary_door.mojo `_xl_regressor_pack_views`,
# same attributes in the same order, outliers_ through `_xl_huber_mask` over the
# fit's flag bytes, then `_link`). Code recoverable at f2b535acaf.


# TOMBSTONE (lane typed-core-L1, wave 4d, 2026-12-04): `xl_fit_bayes_pack`,
# `xl_bayes_posterior_pack` and `xl_fit_ard_pack` are deleted: BayesianRidge /
# ARDRegression publish views of their XLinear member state
# (providers/python/member_xlinear_boundary_door.mojo `_xl_regressor_pack_views` and
# `_xl_posterior_views`, same attributes in the same order, then `_link`). Code
# recoverable at 419a8874a2.


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `xl_fit_lars_pack` is
# deleted: Lars / LassoLars publish views of their XLinear member state
# (providers/python/member_xlinear_boundary_door.mojo `_xl_regressor_pack_views`,
# same attributes in the same order, then `_link`). Code recoverable at f2b535acaf.


# TOMBSTONE (lane typed-core-L1, wave 4c, 2026-12-04): `xl_fit_quantile_pack` is
# deleted: QuantileRegressor's fitted attributes are views of its XLinear member
# state (providers/python/member_xlinear_boundary_door.mojo
# `_xl_regressor_pack_views`, same attributes in the same order, then `_link`).
# Code recoverable at f2b535acaf.
