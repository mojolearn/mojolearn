# SPDX-License-Identifier: Apache-2.0
# The public door of the preprocessing estimators that hold a member of ANY
# family: IterativeImputer (bindings/prep_iterimp_native_door.mojo) and RFE
# (bindings/prep_select_native_door.mojo), registered as
# prep_composition_native_call by `_mojolearn_runtime_composition_host` (lane
# host-split-1, 2026-11-28). The two branches below were branches of
# `prep_owner_c` (bindings/prep_owner_native_door.mojo, registered as
# prep_encode_native_call by the prep host), which put every family's member
# door in the prep host's closure. They are here byte for byte, after the same
# steps (the owner kind of the model's class, the operation code, the NumPy
# connection) and before the same error mapping. The owners they call, and
# the member calls inside those owners, are the same code.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.prep_owner_native_door import _owner_kind, prep_owner_python_error
from bindings.prep_owner_route_unpack import prep_route_context, prep_route_vendor_used, prep_route_numeric_mode_used
from bindings.prep_iterimp_native_door import prep_iterimp_call
from bindings.prep_select_native_door import prep_rfe_call
from bindings.prep_rank_logreg_door import prep_rank_logreg_call
from bindings.prep_composition_lifecycle_door import composition_before, composition_after_fit
from bindings.parallel_public_result_door import parallel_public_result
from bindings.prep_keys_unpack import prep_keys, PREP_OPN_FIT, PREP_OPN_FIT_TRANSFORM
from bindings.py_keys import py_op_code


def prep_composition_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        var operation = String(call[1])
        var args = call[2]
        var context = call[3]
        var kind = _owner_kind(model, context)
        # The code of the operation (one lookup with the caller's str); the
        # name String stays for the lifecycle owner and the refusal texts.
        var op = py_op_code(prep_keys()[].ops, call[1])
        classical_connect_numpy(context)
        var result = PythonObject(None)
        if kind == "iterative_imputer":
            if op < 0:
                # the image of this estimator's device route, read back (a
                # name outside the operation table: one integer test on a
                # data operation). `numeric_mode_used` (lane mode-readback-2)
                # is tested only here, after `vendor_used`: no table
                # operation pays it.
                if operation == "vendor_used":
                    return prep_route_vendor_used(model, context).steal_data()
                if operation == "numeric_mode_used":
                    return prep_route_numeric_mode_used(model, context).steal_data()
            # The connected context of this estimator's device route (one
            # record read and one pointer compare; resolved once per
            # estimator). Every program of the operation, the initial
            # SimpleImputer included, selects its image from it; a member
            # estimator runs on its own `device`. Nothing below reads `device`.
            var run = prep_route_context(model, context)
            if run is not context:
                # the CPU context beside a device set: its own NumPy cells
                classical_connect_numpy(run)
            var prepared = composition_before(model, kind, op, operation, args, run)
            result = prep_iterimp_call(model, op, operation, prepared, run)
            if op == PREP_OPN_FIT or op == PREP_OPN_FIT_TRANSFORM:
                composition_after_fit(model, args[0], run)
            return parallel_public_result(result, operation, PythonObject(None), run).steal_data()
        elif kind == "rfe":
            if op < 0:
                # the image of this estimator's device route, read back, as for
                # the iterative imputer above. w3-fix-12 (2026-11-25): RFE's
                # vendor_used (w3-fix-11 ec19b09241) reached composition_before,
                # whose args[0] on the empty tuple raised "tuple index out of
                # range" (gate 9 row 1, arm coverage-gate-x_prep-store-cpu).
                # `numeric_mode_used` (lane mode-readback-2) after it.
                if operation == "vendor_used":
                    return prep_route_vendor_used(model, context).steal_data()
                if operation == "numeric_mode_used":
                    return prep_route_numeric_mode_used(model, context).steal_data()
            # The connected context of RFE's device route (lane vdf-misc: RFE
            # takes `device`; the one read of it, resolved once per
            # estimator as for SelectKBest; a hit is one record read and one
            # pointer compare). "cpu" beside a GPU set is the family's CPU
            # context; its rounds and member follow (`_rfe_fit`).
            var run = prep_route_context(model, context)
            if run is not context:
                # the CPU context beside a device set: its own NumPy cells
                classical_connect_numpy(run)
            var prepared = composition_before(model, kind, op, operation, args, run)
            result = prep_rfe_call(model, op, operation, prepared, run)
            if op == PREP_OPN_FIT or op == PREP_OPN_FIT_TRANSFORM:
                composition_after_fit(model, args[0], run)
            return parallel_public_result(result, operation, PythonObject(None), run).steal_data()
        elif model is None and operation == "rank_genes_groups":
            # lane ref-gaps-1: rank_genes_groups(method='logreg'), handed here whole by the encode owner's door
            # (bindings/prep_markers_native_door.mojo) with the encode context; tested after both estimator
            # kinds, so no IterativeImputer or RFE call reaches this test.
            return prep_rank_logreg_call(args, context).steal_data()
        # A class of the encode owner, or a module function: the prep host's
        # prep_encode_native_call serves it.
        raise Error("TypeError: the native composition prep owner does not serve this class")
    except error:
        return prep_owner_python_error(error^)
