# SPDX-License-Identifier: Apache-2.0
"""The typed scalar and option readers of UNPACK, one per scalar kind (lane typed-core-pilot, 2026-12-04;
docs/plans/TYPED_CORE.md "The shared blocks", B1).

Every family wrote its own `_int`, `_float`, `_truth`, `_word` (741 definitions, 590 distinct bodies,
~/mojolearn-evidence/briefs-20261203/boundary-measure-RESULT.md section 2). These readers are the one form:

    builtin_types()                         the exact builtin type objects (int, float, bool, str, list, tuple, dict,
                                            type, bytes, bytearray, range, complex, memoryview, slice),
                                            held for the process: one slot fetch and one flag test per call, the
                                            form of the keys tables (bindings/py_keys.mojo). Fetch once per door
                                            call, outside loops.
    read_bool(v, bt, words)                 an exact `bool`, else Error(words)
    read_int(v, bt, words)                  an exact `int` (a bool is refused), else Error(words)
    read_int_or(v, bt, missing)             an exact `int`'s value, or `missing` for any other object (no raise)
    read_float(v, bt, words)                an exact `int` or `float` (a bool is refused) as Float64, else Error(words)
    read_str_choice(v, bt, *choices)        the index of an exact `str` among `choices`, -1 for any other object or
                                            word: one String built per call, never one per choice

What they never do: cast to another value (an int read is the int, a float read is the float's Float64 bits),
pick a route, or code a label (docs/plans/TYPED_CORE.md "UNPACK"). The refusal words are a `StaticString` the
caller passes: an Error is built only on the raise path.

COST (AGENTS.md "No refactor adds cost on a hot path"): each reader is one pointer compare per accepted type and
one conversion, inlined; `builtin_types()` replaces the per-call `native_loaded_module("builtins")` lookup and the
`b.int` / `b.str` attribute reads the doors made with one slot fetch per call.
"""
from std.python import Python, PythonObject
from core.shared_slot import SharedSlot
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_type


struct BuiltinTypes(Defaultable, Movable):
    """The exact builtin types UNPACK compares against. Immutable interpreter objects: no model, state or data."""
    var ready: Bool
    var t_int: PythonObject
    var t_float: PythonObject
    var t_bool: PythonObject
    var t_str: PythonObject
    var t_list: PythonObject
    var t_tuple: PythonObject
    var t_dict: PythonObject
    var t_type: PythonObject
    var t_bytes: PythonObject
    var t_bytearray: PythonObject
    var t_range: PythonObject
    var t_complex: PythonObject
    var t_memoryview: PythonObject
    var t_slice: PythonObject

    def __init__(out self):
        self.ready = False
        self.t_int = PythonObject(None)
        self.t_float = PythonObject(None)
        self.t_bool = PythonObject(None)
        self.t_str = PythonObject(None)
        self.t_list = PythonObject(None)
        self.t_tuple = PythonObject(None)
        self.t_dict = PythonObject(None)
        self.t_type = PythonObject(None)
        self.t_bytes = PythonObject(None)
        self.t_bytearray = PythonObject(None)
        self.t_range = PythonObject(None)
        self.t_complex = PythonObject(None)
        self.t_memoryview = PythonObject(None)
        self.t_slice = PythonObject(None)


# V2 (typed-core-L8b, 2026-12-04): t_tuple, t_dict and the other types lanes 1-7 asked for added
# (core/shared_slot.mojo: bump the name and the version together).
comptime _BUILTIN_TYPES = SharedSlot[BuiltinTypes, "MojolearnBuiltinTypesV2", 2]


def _builtin_types_fill(bt: UnsafePointer[BuiltinTypes, MutUntrackedOrigin]) raises:
    # Once per process. `ready` is set last, so a fill that raised is run again whole by the next call.
    var b = native_loaded_module("builtins")
    bt[].t_int = b.int
    bt[].t_float = b.float
    bt[].t_bool = b.bool
    bt[].t_str = b.str
    bt[].t_list = b.list
    bt[].t_tuple = b.tuple
    bt[].t_dict = b.dict
    bt[].t_type = b.type
    bt[].t_bytes = b.bytes
    bt[].t_bytearray = b.bytearray
    bt[].t_range = b.range
    bt[].t_complex = b.complex
    bt[].t_memoryview = b.memoryview
    bt[].t_slice = b.slice
    bt[].ready = True


@always_inline
def builtin_types() raises -> UnsafePointer[BuiltinTypes, MutUntrackedOrigin]:
    """The process's builtin types: one slot fetch and one flag test. Fetch once per door call, outside loops."""
    var bt = _BUILTIN_TYPES.get_or_create_ptr()
    if not bt[].ready:
        _builtin_types_fill(bt)
    return bt


@always_inline
def read_bool(v: PythonObject, bt: UnsafePointer[BuiltinTypes, MutUntrackedOrigin], words: StaticString) raises -> Bool:
    if py_type(v) is not bt[].t_bool:
        raise Error(words)
    return Bool(py=v)


@always_inline
def read_int(v: PythonObject, bt: UnsafePointer[BuiltinTypes, MutUntrackedOrigin], words: StaticString) raises -> Int:
    if py_type(v) is not bt[].t_int:
        raise Error(words)
    return Int(py=v)


@always_inline
def read_int_or(v: PythonObject, bt: UnsafePointer[BuiltinTypes, MutUntrackedOrigin], missing: Int) raises -> Int:
    """An exact `int`'s value, or `missing` for any other object (a bool, None, a NumPy integer)."""
    if py_type(v) is not bt[].t_int:
        return missing
    return Int(py=v)


@always_inline
def read_float(v: PythonObject, bt: UnsafePointer[BuiltinTypes, MutUntrackedOrigin],
               words: StaticString) raises -> Float64:
    var t = py_type(v)
    if t is not bt[].t_float and t is not bt[].t_int:
        raise Error(words)
    return Float64(py=v)


def read_str_choice(v: PythonObject, bt: UnsafePointer[BuiltinTypes, MutUntrackedOrigin],
                    *choices: StaticString) raises -> Int:
    """The index of an exact `str` among `choices`; -1 for another type or another word."""
    if py_type(v) is not bt[].t_str:
        return -1
    var word = String(py=v)
    for i in range(len(choices)):  # small-loop(choices): the few words a parameter admits
        if word == choices[i]:
            return i
    return -1
