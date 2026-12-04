# SPDX-License-Identifier: Apache-2.0
# StandardScaler.fit's C entry: the public adapter over the Scaler member
# (providers/python/scaler_standard_public_door.mojo). The shared admission,
# entry, route-call and publication helpers this module held live in the leaf
# bindings/scaler_door_unpack.mojo (lane pyout-w4d-L6), which the adapter and
# the member boundary import; this module imports the adapter, so nothing it
# imports imports it back (AGENTS.md part 6: no cycle on the host bindings'
# import path).
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import native_error_raise, ERR_TYPE, ERR_IMPORT, ERR_RUNTIME
from bindings.classical_attributes_door import classical_check_layout
from bindings.scaler_route_unpack import scaler_route_context
from bindings.py_c_entry import c_entry_args
from providers.python.scaler_standard_public_door import standard_public_fit

#: The classes StandardScaler.fit's C entry raises (its ladder before the conversion: these, else ValueError).
comptime _SCALER_FIT_ERRORS = ERR_TYPE | ERR_IMPORT | ERR_RUNTIME


def scaler_fit_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = c_entry_args(args_ptr, 5, "TypeError: StandardScaler.fit requires model, X, y, sample_weight and context")
        classical_check_layout(args[0], args[4])
        # The estimator's route (bindings/scaler_route_unpack.mojo): the
        # process's context, the CPU one of `device="cpu"`, or an explicit Host*
        # class's own. One record read and one pointer compare; the route's
        # first resolution reads `device` and the host table by class.
        var context = scaler_route_context(args[0], args[4])
        # Lane pyout-w4c-L6: the public adapter over the Scaler member (UNPACK -> member FIT -> PACK as views).
        return standard_public_fit(args[0], args[1], args[3], context, PythonObject(None), False).steal_data()
    except error:
        return native_error_raise(error, _SCALER_FIT_ERRORS)
