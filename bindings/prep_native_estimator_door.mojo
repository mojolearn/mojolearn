# SPDX-License-Identifier: Apache-2.0
# Inner-estimator calls of the prep owners (RFE, IterativeImputer) and the
# TargetEncoder's splitter, without a Python frame.
#
# A wrapped estimator is reached through its fixed native ABI plan, the one
# native cross-validation uses (bindings/mojolearn/_native_msel_dispatch.py
# `register`, bindings/msel_estimator_native.mojo): the model-selection
# owner's compiled entry clones it from its constructor schema
# (`family_msel_estimator_clone`) and runs its fit / predict / score as the
# compiled operation its plan names (`family_msel_estimator_call`). The
# estimator's Python `fit`, `predict`, `get_params` or `__init__` is never
# called. The entry and its context are connected at package import
# (bindings/mojolearn/__init__.py) as `native_estimator_entry` and
# `native_estimator_context` of the encode owner's context.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.py_balanced import py_call, py_type, py_get, py_contains
from bindings.prep_keys_unpack import prep_keys
from bindings.py_balanced import py_item


def prep_entry_call(entry: PythonObject, args: PythonObject) raises -> PythonObject:
    """`entry(*args)` on a compiled entry; the exception it sets is restored
    at the door unchanged."""
    ref cpy = Python().cpython()
    var result = cpy.PyObject_Call(entry._obj_ptr, args._obj_ptr, PyObjectPtr())
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def prep_native_entry(context: PythonObject) raises -> PythonObject:
    """The model-selection owner's compiled entry (a builtin function, never a
    Python callable)."""
    var nk = prep_keys()
    var b = native_loaded_module("builtins")
    var entry = py_get(context, nk[].k_native_estimator_entry)
    if entry is None or py_type(entry) is not py_type(b.len):
        raise Error("ImportError: mojolearn: the native estimator entry is unavailable")
    return entry


def prep_native_context(context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    var found = py_get(context, nk[].k_native_estimator_context)
    if found is None:
        # Model selection's own context (a search's plan context, handed down a META work-list: lane w3f2-rfe,
        # failures row C) IS the plan table; it holds no reference to itself (bindings/mojolearn/_families.py).
        # Read only when the key is absent, never on a connected owner's call.
        if py_get(context, nk[].k_family_msel_estimators) is not None:
            return context
        raise Error("ImportError: mojolearn: the native estimator plans are not connected")
    return found


def prep_estimator_plan(est: PythonObject, context: PythonObject) raises -> PythonObject:
    """The connected native ABI plan of est's exact class, or None."""
    var nk = prep_keys()
    var b = builtin_types()
    var cls = py_type(est)
    if py_type(cls) is not b[].t_type:
        return PythonObject(None)
    return py_get(py_item(prep_native_context(context), nk[].k_family_msel_estimators), cls)


def prep_estimator_admit(est: PythonObject, owner: String, context: PythonObject) raises:
    """Refuse an estimator without a connected native plan: a user class, a
    subclass of a mojolearn estimator, or a built-in whose native schema is
    still pending. Its methods would be Python code in the runtime."""
    var nk = prep_keys()
    var b = builtin_types()
    if py_type(py_type(est)) is not b[].t_type:
        # A class with its own metaclass (scikit-learn's ABCMeta estimators)
        # has no connected plan either: the same by-name refusal, its name
        # read through type's own descriptor so no metaclass hook runs.
        var name = py_call(py_item(b[].t_type.__dict__, nk[].k___name__).__get__, py_type(est))
        raise Error("TypeError: mojolearn: " + owner + " requires a mojolearn estimator; got " + String(name))
    if prep_estimator_plan(est, context) is None:
        raise Error("TypeError: mojolearn: " + owner + " requires a mojolearn estimator; got "
                    + String(py_type(est).__name__))


def prep_estimator_has(est: PythonObject, method: String, context: PythonObject) raises -> Bool:
    """Whether est's native plan serves `method` (the plan's fixed method
    table): scikit-learn's `hasattr(estimator, method)` for a connected
    estimator. A MEMBER-ONLY plan (python/mojolearn/_native_msel_more.py
    `connect_members`: a marked class registered without method recipes: a
    search, an encoder, a host class) has an empty table; its methods are
    its member's, so its class's attribute answers (lane w3f2-cv, gate 14f1
    group B: a stacked, calibrated or one-vs-rest search answered no
    predict_proba / decision_function, where scikit-learn reads the
    search's methods). Read only on the miss path of a member-only plan."""
    var nk = prep_keys()
    var plan = prep_estimator_plan(est, context)
    if plan is None:
        return False
    if py_contains(py_item(plan, nk[].k_methods), PythonObject(method)):
        return True
    if py_get(plan, "member_only") is None:
        return False
    var b = native_loaded_module("builtins")
    return py_call(b.getattr, py_type(est), PythonObject(method), PythonObject(None)) is not None


def prep_estimator_clone(est: PythonObject, context: PythonObject) raises -> PythonObject:
    """`type(est)(**est.get_params(deep=False))`, built natively from the
    constructor schema (no constructor or get_params call)."""
    return prep_entry_call(prep_native_entry(context),
                       Python.tuple(est, "family_msel_estimator_clone", Python.tuple(), prep_native_context(context)))


def prep_estimator_call(est: PythonObject, method: String, args: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    # Keep native-object construction out of compile-time default evaluation.
    return prep_estimator_call(est, method, args, context, PythonObject(None))


def prep_estimator_call(est: PythonObject, method: String, args: PythonObject,
                        context: PythonObject, keywords: PythonObject) raises -> PythonObject:
    """`est.<method>(*args)` as the compiled operation est's plan names."""
    return prep_entry_call(prep_native_entry(context),
                       Python.tuple(est, "family_msel_estimator_call", Python.tuple(method, args, keywords),
                                    prep_native_context(context)))


def prep_estimator_predict_internal(est: PythonObject, args: PythonObject,
                                    context: PythonObject) raises -> PythonObject:
    """`est.predict(*args)` for a package-internal caller that reads the
    result as float32 words (a meta-estimator placing or accumulating member
    predictions): the plan's internal predict operation when it names one
    (`scorer_predict_operation`: the linear models' float32 kernel output),
    else its `predict`. The public `predict` of a linear model widens to
    float64 for a caller outside the package, and a door has no Python frame
    of its own, so a member called from a meta door saw the user's frame."""
    return prep_entry_call(prep_native_entry(context),
                       Python.tuple(est, "family_msel_estimator_call",
                                    Python.tuple("predict", args, PythonObject(None), PythonObject(True)),
                                    prep_native_context(context)))


def prep_native_split(cv: PythonObject, x: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    """`cv.split(x, y)` of a mojolearn splitter as the model-selection owner's
    `family_msel_split` operation (the operation its `split` calls)."""
    return prep_entry_call(prep_native_entry(context),
                       Python.tuple(cv, "family_msel_split", Python.tuple(x, y, PythonObject(None)),
                                    prep_native_context(context)))


# REMOVED (lane mf-rfe7, 2026-11-23): `prep_estimator_attribute`, RFE's attribute path over a fitted
# estimator's connected state or its registered attribute operation (SVM coef_); its one caller, RFE's door
# rounds, is deleted (every RFE round reads its member's EXPORT block).
