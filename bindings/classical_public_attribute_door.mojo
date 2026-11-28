# SPDX-License-Identifier: Apache-2.0
# The generic public attribute read registered as standard_scaler_attribute_call:
# `classical_getattribute` and the public Array conversion. Despite its name it
# is the attribute entry of the tree ensembles, logistic regression, the
# classical host classes, model selection's extra owners and the scalers
# (python/mojolearn/_native_trees_bridge.py, _native_logistic_bridge.py,
# _classical_host.py, _native_msel_extra.py, _expansion_trees.py and the scaler
# bridges). MOVED WHOLE, byte for byte, out of
# bindings/scaler_lifecycle_native_door.mojo (lane host-split-1, 2026-11-28) and
# registered by `_mojolearn_runtime_classical_host` (release family `shared`)
# instead of the prep host: a lane that reads an attribute of a tree model no
# longer calls into the prep family's binary. Same entry name, same body.
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_get, py_fields
from bindings.classical_attributes_door import classical_connect_numpy, classical_getattribute
from bindings.classical_arrays_door import classical_is_array
from bindings.public_result_door import _outside


def scaler_attribute_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        var context = args[0]
        var model = args[1]
        var name = args[2]
        classical_connect_numpy(context)
        var value = classical_getattribute(model,name,context)
        # The caller frame is walked only when the stored value is an Array
        # that the public conversion changed (p3-prep): method lookups and
        # plain fields return without the frame walk.
        var fields = py_fields(model)
        var original = py_get(fields,name)
        if original is not value and classical_is_array(original,context) and not _outside(context,0):
            value = original
        return value.steal_data()
    except error:
        if String(error) == PYTHON_ERROR_PENDING:
            # a native property read's own exception (bindings/classical_attributes_door.mojo
            # `_classical_native_property`: the GBDT adapters' feature_importances_, NotFittedError), restored
            # with its class (lane w3-fix-a, row 1)
            return optimizer_python_error(error^)
        if String(error).startswith("AttributeError:"):
            return raise_python_exception(error_without_class(error,"AttributeError"),ExceptionType("PyExc_AttributeError"))
        return raise_python_exception(error_without_class(error,"TypeError"),ExceptionType.TypeError)
