# SPDX-License-Identifier: Apache-2.0
"""PACK of `set_output(transform=...)`: a transformer's `transform` and
`fit_transform` results as a pandas DataFrame, a Polars DataFrame or a
pyarrow Table (lane frame-output-1, 2026-11-28).

Andrew, 2026-11-28: DataFrames are not an adapter, "it should just be in the
python boundary". Two entries, registered in the shared host owner
(`_mojolearn_tokenizer_host`):

- `frame_output_set_native_call(model, transform, context)` is the whole body
  of `set_output`. It refuses a value it does not know, imports the chosen
  library once (a missing one is refused here, by name, not at `transform`),
  and writes into the instance dictionary: `_sklearn_output_config`
  (scikit-learn's attribute, `{"transform": <value>}`) and, for a table
  value, one `FrameOutputMethod` (python/mojolearn/_frame_output.py) per
  method the class defines, under the method's own name. `"default"` removes
  them again. Nothing else changes.
- `frame_output_call_native_call(method, args, kwargs, context)` is the body of
  a `FrameOutputMethod` call: the class's own method on the same arguments
  (its result exactly as a caller outside the package gets it), then the
  table built around that array by the library's constructor, with the column
  names of `get_feature_names_out()` and, for pandas, the row index of a pandas
  input.
- `frame_output_state_native_call(record, context)` and
  `frame_output_restore_native_call(model, kind, context)` (decisions-fix-1,
  2026-11-28; Andrew approved the audit's recommendation): copies. `set_output`
  also stores a `FrameOutputState` under `__getstate__`, which CPython's
  `object.__reduce_ex__` reads from the instance (copy.copy, copy.deepcopy,
  pickle). The state is the instance fields without the stored records, and
  the slot state `{"_mojolearn_frame_output_restore": kind}`; reconstruction
  assigns it to the class's `FrameOutputRestore` descriptor, whose setter
  stores records bound to the NEW estimator. Before, a shallow copy's records
  still named the original, so `copy.copy(est).transform` ran on the
  original's fitted state. An estimator that never called `set_output` has no
  `__getstate__` entry: its copy, pickle and deepcopy read `object.__getstate__`
  and run the instructions they ran before.

WHY THE INSTANCE DICTIONARY (the zero-cost form). Every attribute door of the
package (bindings/classical_attributes_door.mojo `_classical_getattribute_impl`,
bindings/public_attributes_native_door.mojo `_lookup_impl`, CPython's generic
lookup behind `public_attribute_generic_slot_c`) already probes the instance
dictionary for `transform` before it binds the class function, exactly as
Python's own lookup does for a method. An estimator that never called
`set_output` misses that probe as it always did and gets the class method: no
new lookup, read, compare or branch on its calls. Only an estimator that asked
for a table finds the `FrameOutputMethod` there.

Module state: none. The libraries' constructors are cached in the context
dictionary `_frame_output.py` owns (`libraries`), written only by the set entry.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.py_balanced import py_call, py_type, py_get, py_item, py_setitem, py_contains, py_fields
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import native_loaded_module
from bindings.optimizer_public_words_unpack import stash_python_error, optimizer_python_error


def _frame_error(error: Error) -> PyObjectPtr:
    """Raise the Python class an error names; a caller's own pending exception
    (the wrapped method's, a library constructor's) is restored unchanged."""
    var message = String(error)
    if message.startswith("ImportError: "):
        return raise_python_exception(Error(message[byte=13:]), ExceptionType("PyExc_ImportError"))
    return optimizer_python_error(error)


def _call_kept(callable: PythonObject, args: PythonObject, kwargs: PythonObject) raises -> PythonObject:
    """`callable(*args, **kwargs)`; a failure keeps its Python exception (class,
    message, traceback) for `_frame_error` to restore. `kwargs` None: no keywords."""
    ref cpy = Python().cpython()
    var keywords = PyObjectPtr() if kwargs is None else kwargs._obj_ptr
    var raw = cpy.PyObject_Call(callable._obj_ptr, args._obj_ptr, keywords)
    _ = args
    _ = kwargs
    if not raw:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=raw)


def _class_function(model: PythonObject, name: PythonObject) raises -> PythonObject:
    """The class's own member `name` (the instance dictionary skipped): the
    first class of the MRO whose namespace holds it; None when none does."""
    var b = native_loaded_module("builtins")
    var mro = py_call(py_item(b.type.__dict__, PythonObject("__mro__")).__get__, py_type(model))
    for k in range(len(mro)):  # driver-loop: over the class ancestry (model structure), not data
        var fields = py_fields(mro[k])
        if py_contains(fields, name):
            return py_item(fields, name)
    return PythonObject(None)


def _package_function(function: PythonObject) raises -> Bool:
    """True for a plain function the package defines (`__module__` under
    `mojolearn.`), the only Python body this PACK calls on an estimator
    (wave5-audit, 2026-11-28: "No calls back into Python"). An override written
    in an application subclass is refused before it is called; an exact
    function's `__module__` is a member read that runs no hook."""
    if py_type(function) is not native_loaded_module("types").FunctionType:
        return False
    var module = function.__module__
    if py_type(module) is not native_loaded_module("builtins").str:
        return False
    var text = String(module)
    return text.startswith("mojolearn.") and not text.startswith("mojolearn.tests")


def _bound_package_method(model: PythonObject, name: PythonObject) raises -> PythonObject:
    """The class's own package method `name` bound to `model` (no instance
    lookup, no attribute hook), or a TypeError when the class's member is
    missing or not the package's."""
    return _bind_package(model, _class_function(model, name), name)


def _bind_package(model: PythonObject, function: PythonObject, name: PythonObject) raises -> PythonObject:
    """`function`, the class's member `name` (None: missing), bound to `model`; `_bound_package_method`'s
    refusal when it is missing or not the package's."""
    if function is None or not _package_function(function):
        raise Error("TypeError: set_output: " + String(name) + " of this class is not the package's plain method; "
                    + "set_output tables are made only from mojolearn's own transformers' methods")
    ref cpy = Python().cpython()
    var bound_ptr = cpython_table()[].PyMethod_New(function._obj_ptr, model._obj_ptr)
    if not bound_ptr:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=bound_ptr)


def _library(kind: String, context: PythonObject) raises -> PythonObject:
    """(numpy.ndarray, constructors...) of one table kind, imported once:
    pandas (ndarray, pandas.DataFrame); polars (ndarray, polars.DataFrame);
    arrow (ndarray, pyarrow.array, pyarrow.Table.from_arrays)."""
    var libraries = py_item(context, PythonObject("libraries"))
    var key = PythonObject(kind)
    var held = py_get(libraries, key)
    if held is not None:
        return held
    var name = String("pyarrow") if kind == "arrow" else kind
    var numpy = PythonObject(None)
    var library = PythonObject(None)
    try:
        numpy = Python.import_module("numpy")
        library = Python.import_module(name)
    except error:
        raise Error("ImportError: set_output(transform='" + kind + "') needs " + name
                    + " and NumPy installed (pip install " + name + "): " + String(error))
    var entry = PythonObject(None)
    if kind == "arrow":
        entry = Python.tuple(numpy.ndarray, library.array, library.Table.from_arrays)
    else:
        entry = Python.tuple(numpy.ndarray, library.DataFrame)
    py_setitem(libraries, key, entry)
    return entry


def _frame_set(model: PythonObject, transform: PythonObject, context: PythonObject) raises -> PythonObject:
    if transform is None:
        # scikit-learn: None leaves the configuration unchanged.
        return model
    var b = native_loaded_module("builtins")
    var kind = String("")
    if py_type(transform) is b.str:
        kind = String(transform)
    if kind != "default" and kind != "pandas" and kind != "polars" and kind != "arrow":
        raise Error("ValueError: set_output: transform must be 'default', 'pandas', 'polars', 'arrow' or None, got "
                    + String(py_call(b.repr, transform)))
    if kind != "default":
        # A missing library is refused here, before anything is written.
        _ = _library(kind, context)
    var method_type = py_item(context, PythonObject("method_type"))
    var state_type = py_item(context, PythonObject("state_type"))
    var fields = py_fields(model)
    var names = Python.tuple("transform", "fit_transform")
    var state_name = PythonObject("__getstate__")
    # First pass: refuse before any write.
    var held_state = py_get(fields, state_name)
    if held_state is not None and py_type(held_state) is not state_type:
        raise Error("TypeError: set_output: this estimator's instance attribute '__getstate__' replaces its "
                    + "copy state; set_output cannot configure it")
    for i in range(2):  # driver-loop: over the two methods set_output configures
        var name = names[i]
        var current = py_get(fields, name)
        if current is not None and py_type(current) is not method_type:
            raise Error("TypeError: set_output: this estimator's instance attribute '" + String(name)
                        + "' replaces its method; set_output cannot configure it")
        if kind != "default":
            var function = _class_function(model, name)
            if function is not None and not _package_function(function):
                raise Error("TypeError: set_output: " + String(name) + " of this class is not a plain method of "
                            + "the package (an application override is not called from set_output's tables)")
    if _class_function(model, names[0]) is None:
        raise Error("TypeError: set_output: this estimator has no transform method")
    if kind != "default":
        # The column names come from the class's own get_feature_names_out (wave5-audit: refused here, before
        # any write, when it is not the package's).
        _ = _bound_package_method(model, PythonObject("get_feature_names_out"))
    # Second pass: write.
    for i in range(2):  # driver-loop: over the two methods set_output configures
        var name = names[i]
        if kind == "default":
            if py_get(fields, name) is not None:
                _ = py_call(fields.pop, name)
            continue
        if _class_function(model, name) is None:
            continue
        py_setitem(fields, name, py_call(method_type, Python.tuple(model, name, transform)))
    # The copy state (decisions-fix-1): with a table, a `FrameOutputState` bound to this estimator; "default"
    # removes it, so the estimator copies with `object.__getstate__` again.
    if kind == "default":
        if held_state is not None:
            _ = py_call(fields.pop, state_name)
    else:
        py_setitem(fields, state_name, py_call(state_type, Python.tuple(model, transform)))
    var config = Python.dict()
    py_setitem(config, PythonObject("transform"), transform)
    py_setitem(fields, PythonObject("_sklearn_output_config"), config)
    return model


def _input_x(args: PythonObject, kwargs: PythonObject) raises -> PythonObject:
    """The X the caller passed: the first positional argument, else `X=`."""
    if len(args) > 0:
        return args[0]
    return py_get(kwargs, PythonObject("X"))


def _table(model: PythonObject, data: PythonObject, x: PythonObject, kind: String,
           library: PythonObject, mro: PythonObject, at: Int, found: PythonObject) raises -> PythonObject:
    """The table around the finished 2-D array `data`; the array is not
    copied for pandas (`copy=False`, as scikit-learn builds it). `found` is
    `get_feature_names_out` when `_frame_call`'s ancestry walk met it in
    `mro[0:at]`, else None and the walk goes on from `at` (lane
    perf-leftovers-1: one walk of the ancestry per table call, was two)."""
    var b = native_loaded_module("builtins")
    var names_key = PythonObject("get_feature_names_out")
    var names_function = found
    var k = at
    while names_function is None and k < len(mro):  # driver-loop: over the rest of the class ancestry
        var fields = py_fields(mro[k])
        if py_contains(fields, names_key):
            names_function = py_item(fields, names_key)
        k += 1
    var names_method = _bind_package(model, names_function, names_key)
    var names = py_call(b.list, _call_kept(names_method, py_call(b.tuple), PythonObject(None)))
    var keywords = Python.dict()
    if kind == "pandas":
        var index = PythonObject(None)
        if x is not None and py_type(x) is library[1]:
            # scikit-learn keeps the row index of a pandas input.
            index = x.index
        py_setitem(keywords, PythonObject("index"), index)
        py_setitem(keywords, PythonObject("columns"), names)
        py_setitem(keywords, PythonObject("copy"), PythonObject(False))
        return _call_kept(library[1], Python.tuple(data), keywords)
    if kind == "polars":
        # scikit-learn's Polars container: schema = the names, row orientation.
        py_setitem(keywords, PythonObject("schema"), names)
        py_setitem(keywords, PythonObject("orient"), PythonObject("row"))
        return _call_kept(library[1], Python.tuple(data), keywords)
    # Arrow stores a table by column: one pyarrow array per output column.
    var arrays = Python.list()
    var everything = py_call(b.slice, PythonObject(None))
    var columns = Int(py=data.shape[1])
    for j in range(columns):  # driver-loop: over the output columns (Arrow's layout is one array per column)
        var column = py_item(data, Python.tuple(everything, j))
        _ = py_call(arrays.append, _call_kept(library[1], Python.tuple(column), PythonObject(None)))
    py_setitem(keywords, PythonObject("names"), names)
    return _call_kept(library[2], Python.tuple(arrays), keywords)


def _frame_call(method: PythonObject, args: PythonObject, kwargs: PythonObject,
                context: PythonObject) raises -> PythonObject:
    var model = method[0]
    var name = method[1]
    var kind = String(method[2])
    # wave5-audit (2026-11-28): only the package's own method is called (an application subclass's override is
    # refused, "No calls back into Python").
    # lane perf-leftovers-1 (regress-audit-5): ONE walk of the class ancestry finds the method (the first class
    # holding it, as `_class_function`) and, in the classes it passes, `get_feature_names_out`, which `_table`
    # reads; before, `_table` fetched the ancestry and walked it again from the start.
    var b0 = native_loaded_module("builtins")
    var mro = py_call(py_item(b0.type.__dict__, PythonObject("__mro__")).__get__, py_type(model))
    var names_key = PythonObject("get_feature_names_out")
    var function = PythonObject(None)
    var names_function = PythonObject(None)
    var at = 0
    while at < len(mro):  # driver-loop: over the class ancestry (model structure), not data
        var fields = py_fields(mro[at])
        if names_function is None and py_contains(fields, names_key):
            names_function = py_item(fields, names_key)
        at += 1
        if py_contains(fields, name):
            function = py_item(fields, name)
            break
    var bound = _bind_package(model, function, name)
    var result = _call_kept(bound, args, kwargs)
    _ = bound
    var library = _library(kind, context)
    var b = native_loaded_module("builtins")
    var first = result
    var wrapped = py_type(result) is b.tuple
    if wrapped:
        if len(result) == 0:
            return result
        first = result[0]
    # Only a 2-D array becomes a table (scikit-learn wraps the array result,
    # and the first member of a tuple result); anything else is returned as the
    # method gave it.
    if py_type(first) is not library[0] or Int(py=first.ndim) != 2:
        return result
    var table = _table(model, first, _input_x(args, kwargs), kind, library, mro, at, names_function)
    if not wrapped:
        return table
    var parts = py_call(b.list, result)
    py_setitem(parts, PythonObject(0), table)
    return py_call(b.tuple, parts)


def _frame_state(record: PythonObject, context: PythonObject) raises -> PythonObject:
    """`__getstate__` of an estimator configured with `set_output` (`record` is
    its `FrameOutputState`, `(estimator, kind)`): a copy of the instance fields
    without the records `set_output` stored, and as the slot state the kind,
    which reconstruction assigns to `_mojolearn_frame_output_restore`."""
    var model = record[0]
    var b = native_loaded_module("builtins")
    var state = py_call(b.dict, py_fields(model))
    var method_type = py_item(context, PythonObject("method_type"))
    var state_type = py_item(context, PythonObject("state_type"))
    var names = Python.tuple("transform", "fit_transform", "__getstate__")
    for i in range(3):  # driver-loop: over the three names set_output stores, not the fields
        var name = names[i]
        var held = py_get(state, name)
        if held is not None and (py_type(held) is method_type or py_type(held) is state_type):
            _ = py_call(state.pop, name)
    var slot = Python.dict()
    py_setitem(slot, PythonObject("_mojolearn_frame_output_restore"), record[1])
    return Python.tuple(state, slot)


def _frame_restore(model: PythonObject, kind_value: PythonObject, context: PythonObject) raises:
    """The copy's or unpickled estimator's records, bound to `model`: a method
    record where the state left the name free and the class defines it, and
    the copy state. Nothing is imported here: as before, a missing library
    is met at the copy's first table call."""
    var b = native_loaded_module("builtins")
    var kind = String("")
    if py_type(kind_value) is b.str:
        kind = String(kind_value)
    if kind != "pandas" and kind != "polars" and kind != "arrow":
        raise Error("ValueError: set_output: a copied estimator's table kind must be 'pandas', 'polars' or 'arrow', got "
                    + String(py_call(b.repr, kind_value)))
    var method_type = py_item(context, PythonObject("method_type"))
    var state_type = py_item(context, PythonObject("state_type"))
    var fields = py_fields(model)
    var names = Python.tuple("transform", "fit_transform")
    for i in range(2):  # driver-loop: over the two methods set_output configures
        var name = names[i]
        if py_contains(fields, name) or _class_function(model, name) is None:
            continue
        py_setitem(fields, name, py_call(method_type, Python.tuple(model, name, kind_value)))
    py_setitem(fields, PythonObject("__getstate__"), py_call(state_type, Python.tuple(model, kind_value)))


def frame_output_state_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """A `FrameOutputState` call: (record, context) -> (fields, slot state)."""
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        var result = _frame_state(args[0], args[1])
        return result.steal_data()
    except error:
        return _frame_error(error)


def frame_output_restore_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """The `FrameOutputRestore` setter: (model, kind, context) -> None."""
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        _frame_restore(args[0], args[1], args[2])
        var none = PythonObject(None)
        return none.steal_data()
    except error:
        return _frame_error(error)


def frame_output_set_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`set_output`'s body: (model, transform, context) -> model."""
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        var result = _frame_set(args[0], args[1], args[2])
        return result.steal_data()
    except error:
        return _frame_error(error)


def frame_output_call_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """A `FrameOutputMethod` call: (method, args, kwargs, context) -> the table."""
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        var result = _frame_call(args[0], args[1], args[2], args[3])
        return result.steal_data()
    except error:
        return _frame_error(error)
