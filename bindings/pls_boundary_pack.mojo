# SPDX-License-Identifier: Apache-2.0
# PACK of the PLS family (the door is bindings/pls_native_door.mojo; the
# fitted fields and the public arrays are the member door's views, providers/
# python/member_pls_boundary_door.mojo): the instance marks of the fit envelope (the fit depth, the annotated one-row /
# one-feature refusal, the feature names, the fitted mark). Same fields,
# same order, same words as the door held before the split.
from std.python import Python, PythonObject
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_item
from bindings.metrics_native_support_door import metric_warn
from bindings.native_loaded_module_door import native_loaded_module
from bindings.pls_keys_unpack import pls_keys


def pls_fit_warn(done: Int, context: PythonObject) raises:
    """The fit's "y residual is constant" UserWarning (the member's notice:
    `done` components completed of the requested), before anything is
    published, as the old `pls_fit_pack` warned."""
    metric_warn("y residual is constant at iteration " + String(done),
                native_loaded_module("builtins").UserWarning, context)


# ---------------------------------------------------------------- the fit envelope's instance marks


def pls_fit_enter(fields: PythonObject, state: PythonObject) raises -> Int:
    """Mark the instance as fitting (one level deeper); the depth before."""
    var nk = pls_keys()
    var depth_value = py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0))
    if py_type(depth_value) is not py_type(PythonObject(0)):
        raise Error("TypeError: native fit depth must be an exact integer")
    var depth = Int(py=depth_value)
    py_setitem(state, nk[].k__mojolearn_fitting, PythonObject(depth + 1))
    return depth


def pls_fit_leave(state: PythonObject, depth: Int) raises:
    var nk = pls_keys()
    if depth > 0:
        py_setitem(state, nk[].k__mojolearn_fitting, PythonObject(depth))
    else:
        _ = py_call(state.pop, "_mojolearn_fitting", PythonObject(None))


def pls_fit_annotate(message: String, name: String, rows: Int, cols: Int) raises:
    """_sk_validate.reraise annotated failed one-row / one-feature fits:
    raises the annotated refusal, or returns for the caller to re-raise."""
    var device_fault = message.find("device_context") >= 0 or message.find("CUDA") >= 0 or message.find("HIP") >= 0 or message.find("hipError") >= 0 or message.find("Metal") >= 0 or message.find("MTL") >= 0
    if not device_fault and not message.startswith("TypeError:") and not message.startswith("RuntimeError:") and not message.startswith("NotImplementedError:") and not message.startswith("ImportError:") and message != PYTHON_ERROR_PENDING and not message.startswith("Input X contains NaN or infinity"):
        if rows == 1:
            raise Error(name + " cannot be fit on n_samples=1: " + message)
        if cols == 1:
            raise Error(name + " cannot be fit on n_features=1: " + message)


def pls_fit_mark(state: PythonObject, feature_names: PythonObject) raises:
    """A finished fit: the feature names it saw (or none) and the fitted mark."""
    var nk = pls_keys()
    if feature_names is None:
        _ = py_call(state.pop, "feature_names_in_", PythonObject(None))
    else:
        py_setitem(state, nk[].k_feature_names_in_, feature_names)
    py_setitem(state, nk[].k__mojolearn_fitted, PythonObject(True))
