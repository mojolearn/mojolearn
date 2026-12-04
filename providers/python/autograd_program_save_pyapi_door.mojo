# SPDX-License-Identifier: Apache-2.0
# Provider boundary for native checkpoints and verification sidecars. Admit
# the exact owner and passive metadata before reading any user-set field.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_fields, py_get, py_contains
from bindings.native_loaded_module_door import native_loaded_module
from sequence.exec_trait import Exec
from autograd.ops_api import ops_session, ops_session_registry_token
from autograd.program_save import program_save_verified
from bindings.native_json_door import native_path
from providers.python.autograd_import_metadata_pyapi_door import _fields
from providers.python.autograd_session_frontend_pyapi_door import ops_session_fields
from providers.python.autograd_program_arrays_pyapi_door import program_admission_context
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_resource_handle
from bindings.autograd_keys_unpack import autograd_keys
from bindings.py_balanced import py_item


def _save_fields(program: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var nk = autograd_keys()
    var layouts = py_item(context, nk[].k_layouts)
    if py_type(layouts) is not b.tuple:
        raise Error("TypeError: Program save requires its connected native layouts")
    for i in range(len(layouts)):  # small-loop(layouts: connected Program classes): exact owner metadata only
        var layout = layouts[i]
        if py_type(layout) is not b.dict:
            raise Error("TypeError: Program save requires a native layout dictionary")
        if py_type(program) is py_item(layout, nk[].k_cls):
            return _fields(program, layout)
    raise Error("TypeError: save requires an exact Program or ImportedProgram")


def _names(fields: PythonObject, attribute: String, count: Int) raises -> List[String]:
    # Preserve unnamed/count-mismatch fallback without running hasattr,
    # descriptors, len/index hooks, or arbitrary name string conversions.
    var out = List[String]()
    var b = native_loaded_module("builtins")
    if not py_contains(fields, attribute):
        return out^
    var entries = fields[PythonObject(attribute)]
    if py_type(entries) is not b.list and py_type(entries) is not b.tuple:
        raise Error("TypeError: program names require an exact list or tuple")
    if len(entries) != count:
        return out^
    for k in range(count):  # driver-loop: over admitted input/output name descriptors
        var row = entries[k]
        if (py_type(row) is not b.list and py_type(row) is not b.tuple) or len(row) == 0:
            raise Error("TypeError: each program name requires a native descriptor tuple or list")
        if py_type(row[0]) is not b.str:
            raise Error("TypeError: program names require exact native strings")
        out.append(String(py=row[0]))
    return out^


def _save_provenance(context: PythonObject) raises -> Tuple[String, String]:
    var bt = builtin_types()
    var nk = autograd_keys()
    var version = py_item(context, nk[].k_version)
    var platform = py_item(context, nk[].k_platform)
    if py_type(version) is not bt[].t_str or py_type(platform) is not bt[].t_str:
        raise Error("TypeError: checkpoint provenance requires exact native strings")
    return (String(py=version), String(py=platform))


def ops_program_save_native_py[E: Exec & Movable & Deinitable, KIND: Int](
    program: PythonObject, path: PythonObject,
) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var nk = autograd_keys()
    var context = py_item(program_admission_context(), nk[].k_program_save_context)
    if py_type(context) is not b.dict:
        raise Error("TypeError: Program save requires its native admission context")
    var fields = _save_fields(program, context)
    var state = ops_session_fields(py_item(fields, nk[].k__s))
    return ops_program_save_fields_py[E, KIND](fields, state, path, fields, True)


def ops_program_save_fields_py[E: Exec & Movable & Deinitable, KIND: Int](
    fields: PythonObject, state: PythonObject, path: PythonObject, metadata: PythonObject,
    replay: Bool,
) raises -> PythonObject:
    var bt = builtin_types()
    var nk = autograd_keys()
    var context = py_item(program_admission_context(), nk[].k_program_save_context)
    if py_item(state, nk[].k__id) is None:
        raise Error("ValueError: this session is closed")
    if py_type(py_item(state, nk[].k__id)) is not bt[].t_int or py_type(py_item(fields, nk[].k__id)) is not bt[].t_int:
        raise Error("TypeError: program and Session handles require exact native integers")
    var sid = Int(py=py_item(state, nk[].k__id))
    var pid = Int(py=py_item(fields, nk[].k__id))
    var scope: List[Int] = [ops_session_registry_token(), KIND]
    if neural_descriptor_resource_handle(py_item(state, nk[].k__lifetime), scope) != sid:
        raise Error("TypeError: Program save belongs to another native Session owner")
    var s = ops_session[E, KIND](sid)
    var p = s[].program(pid)
    var normalized = native_path(path)
    var input_names = _names(metadata, "inputs", p.n_in)
    var output_names = _names(metadata, "outputs", len(p.outs))
    var provenance = _save_provenance(context)
    program_save_verified[E, KIND](sid, pid, String(py=normalized), input_names,
                                  output_names, provenance[0], provenance[1], replay)
    _ = fields
    _ = state
    return PythonObject(None)
