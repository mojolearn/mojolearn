# SPDX-License-Identifier: Apache-2.0
# The native owner of python/mojolearn/_expansion_decomp.py's
# AlternatingLeastSquares: fit, recommend and similar_items are each one call
# into als_c. The owner runs the steps the Python shell ran (the confidence
# scale, the Philox factor draws, the one `x_decomp_als_fit` sweep call, the
# score row and the top-N order of `_topn`) through
# bindings/decomp_kit_native.mojo: the same x_decomp entries with the same
# words in the same order, so the bits are unchanged.
#
# Typed core (lane typed-core-L3, 2026-12-04; docs/plans/TYPED_CORE.md): UNPACK reads typed words through the held
# keys (bindings/als_keys_unpack.mojo, from tools/keys_tables/als.keys) and the operation code; every decision
# (the cg_steps and N refusals, the row checks, the skip row of recommend) is a RUN function in
# bindings/als_run.mojo; the error classes are the one ladder (bindings/py_error_raise.mojo).
#
# Since audit lane A5 (wave 5 second run) this file is the entry, the lifecycle and the metadata reads only: fit,
# recommend and similar_items are the XDecomp member's public door (providers/python/member_xdecomp_boundary_door.mojo
# `als_public_fit` / `als_public_query`, core/xdecomp_member.mojo kind 20: the same bindings/als_run.mojo steps).
# TOMBSTONE-NOTE: `als_fit`, `als_query`, `_fitted`, `_typed`, `_topn_pack` and `_ALS_UNIT` are gone, recoverable at
# the parent of the switch commit.
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_type, _is_exact_dict
from bindings.py_keys import py_op_code
from bindings.py_c_entry import c_entry_args
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from bindings.als_keys_unpack import (
    als_keys, ALS_OPN_FIT, ALS_OPN_RECOMMEND, ALS_OPN_SIMILAR_ITEMS, ALS_OPN_VENDOR_USED, ALS_OPN_NUMERIC_MODE_USED,
)
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.decomp_public_lifecycle_unpack import decomp_public_begin
from bindings.decomp_public_lifecycle_pack import decomp_public_finish
from x_decomp.decomp_public_lifecycle_run import decomp_public_method
from bindings.public_lifecycle_owner_door import lifecycle_end
from bindings.decomp_kit_native_door import decomp_kit_device_operation, decomp_kit_numeric_mode_used
from providers.python.member_xdecomp_boundary_door import als_public_fit, als_public_query


#: The classes this door's errors raise (its ladder before the conversion: these, else ValueError).
comptime _ALS_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


def als_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4,
                                "TypeError: als_native_call requires model, operation, arguments and connected context")
        var bt = builtin_types()
        # `call` is this entry's own argument tuple, an exact tuple, so its type is the `tuple` the old check read
        # from builtins; the context is an exact dict as before.
        if py_type(call[1]) is not bt[].t_str or py_type(call[2]) is not py_type(call) or not _is_exact_dict(call[3]):
            raise Error("TypeError: native AlternatingLeastSquares requires an operation, an argument tuple and its context")
        var context = call[3]
        classical_connect_numpy(context)
        var nk = als_keys()
        var op = py_op_code(nk[].ops, call[1])
        var model = call[0]
        var args = call[2]
        if op == ALS_OPN_VENDOR_USED:
            # Metadata, no input: the vendor of the image the estimator's
            # route names (`cpu` for a device="cpu" estimator), as PLS.
            return decomp_kit_device_operation(model, False, args, context).steal_data()
        # user_items is the estimator's own interaction matrix (dense or
        # sparse), not a feature table: no X refusals or width checks
        var method = decomp_public_method(String(py=call[1]))
        var depth = decomp_public_begin(model, method, args, False, True, context)
        var result = PythonObject(None)
        try:
            if op == ALS_OPN_FIT:
                result = als_public_fit(model, args[0], context)
            elif op == ALS_OPN_NUMERIC_MODE_USED:
                # lane mode-readback-2: the tier of the x_decomp image the
                # route names, as vendor_used reads it (method "" above: no
                # lifecycle step). One integer compare per query, in no loop.
                result = decomp_kit_numeric_mode_used(model, context)
            elif op == ALS_OPN_RECOMMEND:
                # args: (userid, user_items, N, filter_already_liked_items)
                result = als_public_query(model, False, args, context)
            elif op == ALS_OPN_SIMILAR_ITEMS:
                # args: (itemid, N)
                result = als_public_query(model, True, args, context)
            else:
                raise Error("unknown native AlternatingLeastSquares operation")
        finally:
            lifecycle_end(model, method, depth)
        result = decomp_public_finish(model, method, args, result, "", context)
        return result.steal_data()
    except error:
        return native_error_raise(error, _ALS_ERRORS)
