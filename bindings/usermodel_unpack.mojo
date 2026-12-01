# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of a user model's program (lane nf-usermodels, 2026-12-01), shared by the doors that take one
(bindings/bayes_usermodel_door.mojo, bindings/optimize_usermodel_door.mojo, bindings/seqmc_usermodel_door.mojo).

A program is given as
  - a path (str or os.PathLike) to a saved program (`mojolearn.ops` `Program.save(path)`), or
  - a record tuple (int_words, float_words, parameters): the words `program_words` writes (autograd/program.mojo)
    as an integer array and a float32 array, and the parameters' values as one float32 array (each parameter's
    block in order, C order).
The program is lowered ONCE here into a plan (usermodel/lower.mojo, typed Mojo); RUN reads only the plan's words.
A Python callable (a log density, an objective, a transition written in Python) is refused before anything runs:
nothing of the caller's Python is ever called (AGENTS.md "No calls back into Python"). A `Program` object is refused
with the call that saves it. No module state.
"""
from std.python import PythonObject
from std.memory import unsafe_memcpy
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type
from bindings.admitted_input_unpack import AdmittedTypedPin, admit_view, admitted_typed_c
from bindings.admitted_input_run import admitted_view_kind
from usermodel.lower import um_lower_file, um_lower_record


def _count(shape: List[Int]) -> Int:
    var c = 1
    for i in range(len(shape)):  # driver-loop: over the array's axes
        c *= shape[i]
    return c


def _words_i64(source: PythonObject, name: String, context: PythonObject) raises -> List[Int64]:
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    _ = admitted_view_kind(view, name)
    var buf = admitted_typed_c(view, hold^, "<i8", name, context)
    var n = _count(buf.shape)
    var out = List[Int64](length=n, fill=Int64(0))
    if n > 0:
        unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr())),
                      src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=buf.addr), count=n)
    _ = buf.addr
    return out^


def _words_f32(source: PythonObject, name: String, context: PythonObject) raises -> List[Float32]:
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    _ = admitted_view_kind(view, name)
    var buf = admitted_typed_c(view, hold^, "<f4", name, context)
    var n = _count(buf.shape)
    var out = List[Float32](length=n, fill=Float32(0.0))
    if n > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr())),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf.addr), count=n)
    _ = buf.addr
    return out^


def usermodel_plan(program: PythonObject, who: String, role: String, context: PythonObject,
                   b: PythonObject) raises -> List[Float32]:
    """The plan of `program` (module docstring). `who` names the public class or function and `role` what the
    program states (a log density, an objective ...) in the refusals."""
    if py_type(program) is b.str:
        return um_lower_file(String(program))
    var mods = NativeModules()
    var os = mods.module("os")
    if Bool(py=py_call(b.isinstance, program, os.PathLike)):
        var path = py_call(os.fspath, program)
        if py_type(path) is not b.str:
            raise Error("TypeError: " + who + ": the program path must be text, not bytes")
        return um_lower_file(String(path))
    if py_type(program) is b.tuple:
        if Int(py=py_call(b.len, program)) != 3:
            raise Error("TypeError: " + who + ": a program record is the tuple (int_words, float_words, parameters)")
        var w0 = program[0]
        var w1 = program[1]
        var w2 = program[2]
        var xi = _words_i64(w0, "int_words", context)
        var xf = _words_f32(w1, "float_words", context)
        var params = _words_f32(w2, "parameters", context)
        return um_lower_record(xi, xf, params, who + ": the program record")
    if Bool(py=py_call(b.hasattr, program, PythonObject("save"))) and Bool(
            py=py_call(b.hasattr, program, PythonObject("input_shapes"))):
        raise Error("TypeError: " + who + ": pass the path of a saved program: call program.save(path) on the "
                    + "captured mojolearn.ops Program and pass that path")
    if Bool(py=py_call(b.callable, program)):
        raise Error("TypeError: " + who + ": " + role + " written as a Python callable is never run; state it as a "
                    + "program: capture it with mojolearn.ops.Session.capture(inputs, outputs), save it with "
                    + "Program.save(path) and pass the path")
    raise Error("TypeError: " + who + ": the program must be the path of a saved mojolearn.ops Program or the record "
                + "tuple (int_words, float_words, parameters)")
