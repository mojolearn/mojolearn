# SPDX-License-Identifier: Apache-2.0
# `int(value)` and `float(value)` of the family doors without a variadic pack (lane TFIX-D, 2026-12-05).
# A one-line wrapper that forwarded its own `read` argument as the only element of `family_call`'s `*args` pack
# and returned the call's result directly (`return family_call(builtin_types()[].t_int, value)`, the B1 codemods
# 8657c21c7e / 0ce6024663 / d1e0bad41e / 432891444d) was compiled by the optimized build with the pack's slot never
# written: `family_call` read an uninitialized stack word as the argument's address and the process died
# (GaussianMixture.fit, the first optimized test run). This is the AGENTS.md tail-call rule (2026-11-12): Mojo
# 1.2.0 emits a return-position variadic-pack call with a borrowed argument as an LLVM `tail call`, and LLVM drops
# the stores into the caller's pack. Before the codemods the callable was an owned temporary
# (`native_loaded_module("builtins").int`) destroyed after the call, so the call was not in tail position.
# Here the argument travels as its object word: no address of it is formed and there is no pack to lose.
# `int(x)` with the exact builtin type IS `PyNumber_Long(x)` and `float(x)` IS `PyNumber_Float(x)` (CPython's
# long_new_impl / float_new_impl; a str goes to the same parsers), so the result, the exception class and its
# words are the builtin call's; the exception is stashed and restored at the door as `family_call` does.
from std.python import PythonObject
from bindings.py_cpython_table import cpython_table
from bindings.optimizer_public_words_unpack import stash_python_error


def family_int(value: PythonObject) raises -> PythonObject:
    """`int(value)`, its exception unchanged."""
    var result = cpython_table()[].PyNumber_Long(value._obj_ptr)
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def family_float(value: PythonObject) raises -> PythonObject:
    """`float(value)`, its exception unchanged."""
    var result = cpython_table()[].PyNumber_Float(value._obj_ptr)
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def family_index(value: PythonObject) raises -> PythonObject:
    """`operator.index(value)`: the exact int of an integral object, its exception unchanged (PyNumber_Index)."""
    var result = cpython_table()[].PyNumber_Index(value._obj_ptr)
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def family_callable(value: PythonObject) raises -> Bool:
    """`callable(value)` (PyCallable_Check never fails; reaching the CPython table may raise)."""
    return cpython_table()[].PyCallable_Check(value._obj_ptr) != 0
