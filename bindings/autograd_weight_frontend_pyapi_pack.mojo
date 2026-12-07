# SPDX-License-Identifier: Apache-2.0
# Existing Session.load_weights inputs, parsed and validated natively.
# A checkpoint PATH is core's (lane nn1b, 2026-12-07: autograd/session_weights_load.mojo `weights_checkpoint_load`
# finds the files, admits each header with the one safetensors reader, maps each file and builds the records; the C
# library runs the same body). This door reads only the Python values: the (handle, name[, 'transpose']) items and,
# for a mapping, the live tensors' addresses, dtypes, shapes and strides (UNPACK of Python objects). No Python
# safetensors reader, NumPy conversion, tensor conversion or package callback executes here.
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_contains, py_type
from bindings.native_torch_admission_door import native_torch_metadata
from sequence.exec_trait import Exec
from autograd.program_io import ProgramInput
from bindings.autograd_program_pyapi_door import program_input, _integer
from bindings.autograd_pyapi_door import ops_load_weights_py
from bindings.native_json_door import native_path
from autograd.autograd_weight_frontend_run import _dtype
from autograd.session_weights_load import weights_checkpoint_load
from bindings.autograd_keys_unpack import autograd_keys
from bindings.py_balanced import py_item


# lane nn1b: `_file_header` and `_checkpoint` (a path's files, headers and per-tensor views over Python objects) and the
# checkpoint branch of `_record` are deleted: their core form is autograd/session_weights_load.mojo
# (`_checkpoint_files`, `weights_checkpoint_load`), with the same refusal words.


def _record(name: PythonObject, target: Int, layout: Int, value: PythonObject,
            mut scalar_owners: List[ProgramInput]) raises -> PythonObject:
    """One import record of a MAPPING's tensor (a torch tensor, a NumPy array or a list): read from the live Python
    object (UNPACK)."""
    var b = native_loaded_module("builtins")
    var addr = 0
    var offset = 0
    var dtype = 0
    var size = 0
    var dims = PythonObject(None)
    var strides = PythonObject(None)
    var unit = 0
    var nk = autograd_keys()
    if String(py_type(value).__module__).startswith("torch"):
        var metadata = native_torch_metadata(value)
        var dt = _dtype(String(metadata[0]))
        dtype = dt[0]
        size = dt[1]
        if String(metadata[1]) != "cpu":
            raise Error("ValueError: load_weights requires CPU source tensors")
        addr = Int(py=metadata[4])
        dims = metadata[2]
        strides = metadata[3]
        unit = 2
    elif Bool(py=py_call(b.hasattr, value, "dtype")) and Bool(py=py_call(b.hasattr, value, "strides")):
        if not Bool(py=value.dtype.isnative):
            raise Error("TypeError: a weight must use native byte order")
        dtype = 4096 if String(value.dtype.type.__name__) == "bfloat16" else Int(py=value.dtype.num)
        size = Int(py=value.itemsize)
        addr = Int(py=py_item(value.__array_interface__, nk[].k_data)[0])
        dims = value.shape
        strides = value.strides
        unit = 1
    else:
        scalar_owners.append(program_input(value, False))
        var at = len(scalar_owners) - 1
        addr = scalar_owners[at].src.addr
        dtype = 12
        size = 8
        dims = Python.list()
        for k in range(scalar_owners[at].shape.ndim):  # small-loop(rank: list weight shape): metadata only
            _ = py_call(dims.append, scalar_owners[at].shape.d[k])
    var nd = len(dims)
    # the record takes the tensor's own rank (autograd/weight_import.mojo wi_record_words: 9 + 2 * rank words)
    if nd < 1:
        raise Error("ValueError: a weight must have one or more dimensions")
    var row = Python.list()
    _ = py_call(row.append, target)
    _ = py_call(row.append, 0)
    _ = py_call(row.append, layout)
    _ = py_call(row.append, addr)
    _ = py_call(row.append, offset)
    _ = py_call(row.append, dtype)
    _ = py_call(row.append, size)
    _ = py_call(row.append, nd)
    for k in range(nd):  # small-loop(nd: the weight's rank): metadata only
        _ = py_call(row.append, _integer(dims[k], "dimension", 1))
    _ = py_call(row.append, unit)
    for k in range(nd):  # small-loop(nd: the weight's rank): metadata only
        _ = py_call(row.append, Int(py=strides[k]) if unit != 0 else 0)
    return row


def ops_weights_native_py[E: Exec & Movable & Deinitable, KIND: Int](
    sid: PythonObject, obj: PythonObject, names: PythonObject, source: PythonObject,
) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var path = Bool(py=py_call(b.isinstance, obj, b.str)) or Bool(py=py_call(b.isinstance, obj, b.bytes)) or Bool(py=py_call(b.hasattr, obj, "__fspath__"))
    var kind = ("safetensors" if path else "torch") if source is PythonObject(None) else String(source)
    if kind != "torch" and kind != "safetensors":
        raise Error("ValueError: source must be 'torch' or 'safetensors'")
    if (kind == "safetensors") != path:
        raise Error("TypeError: safetensors takes a path; torch takes a mapping of names to tensors")
    if not path and (not Bool(py=py_call(b.hasattr, obj, "keys")) or not Bool(py=py_call(b.hasattr, obj, "__getitem__"))):
        raise Error("TypeError: source='torch' takes a mapping of names to tensors")
    var requested = py_call(b.list, names)
    if len(requested) == 0:
        raise Error("ValueError: names must hold at least one (handle, name) pair")
    var known = py_call(b.set, obj.keys()) if not path else PythonObject(None)
    var records = Python.list()
    var keys = Python.list()
    var handles = Python.list()
    var typed_handles = List[Int]()
    var typed_names = List[String]()
    var typed_layouts = List[Int]()
    var tensor_owners = Python.list()
    var scalar_owners = List[ProgramInput]()
    for k in range(len(requested)):  # driver-loop: over requested named tensors
        var item = requested[k]
        if (py_type(item) is not b.list and py_type(item) is not b.tuple) or (len(item) != 2 and len(item) != 3):
            raise Error("ValueError: names takes (handle, name) or (handle, name, 'transpose') pairs")
        var handle = _integer(item[0], "handle", 1)
        if not Bool(py=py_call(b.isinstance, item[1], b.str)):
            raise Error("TypeError: a tensor name must be a string")
        var layout = 2
        if len(item) == 3:
            if String(item[2]) != "transpose":
                raise Error("ValueError: the third item of a names entry must be 'transpose'")
            layout = 3
        _ = py_call(handles.append, handle)
        if path:
            # a path: the typed triple, for core
            typed_handles.append(handle)
            typed_names.append(String(py=item[1]))
            typed_layouts.append(layout)
            continue
        if not py_contains(known, item[1]):
            raise Error("ValueError: load_weights source has no tensor '" + String(item[1]) + "'")
        # A caller mapping may create a fresh tensor on lookup. Keep the
        # returned object, as well as the mapping, through native transfer.
        var value = obj[item[1]]
        _ = py_call(tensor_owners.append, value)
        _ = py_call(records.extend, _record(item[1], handle, layout, value, scalar_owners))
        _ = py_call(keys.append, item[1])
    if path:
        _ = weights_checkpoint_load[E, KIND](Int(py=sid), String(py=native_path(obj)), typed_handles, typed_names,
                                             typed_layouts)
        return handles
    _ = ops_load_weights_py[E, KIND](sid, records, keys)
    _ = tensor_owners^
    _ = scalar_owners^
    return handles
