# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of a user objective for `mojolearn.optimize.minimize` (lane nf-usermodels, 2026-12-01), called by the
minimize door (bindings/optimize_door.mojo, the hook lines of optimize/usermodel_hooks.patch) when `fun` is a
`mojolearn.optimize.UserObjective`.

`fun.program` is lowered ONCE into its plan (bindings/usermodel_unpack.mojo, usermodel/lower.mojo) and copied into
one new float32 array, the problem's A (shared by every start of a batch); the variables' count must equal x0's
last dimension. A Python callable as `fun` is refused by the door itself (it names the built-in objectives and
UserObjective). Every refusal comes before any work. No module state.
"""
from std.python import PythonObject
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_call
from bindings.family_raw_attr_pack import family_raw_get
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import AdmittedBuf, admitted_storage_native
from bindings.native_loaded_module_door import native_loaded_module
from bindings.usermodel_unpack import usermodel_plan
from optimize.usermodel_objective import OBJ_USER, user_variables, user_scratch


def optimize_usermodel_is(fun: PythonObject) raises -> Bool:
    """`fun` is a UserObjective (its `_objective_kind` word is OBJ_USER)."""
    var b = native_loaded_module("builtins")
    var kind = py_call(b.getattr, fun, PythonObject("_objective_kind"), PythonObject(None))
    if kind is None or not Bool(py=py_call(b.isinstance, kind, b.int)):
        return False
    return Int(py=kind) == OBJ_USER


def optimize_usermodel_buf(fun: PythonObject, n: Int, where: String, context: PythonObject) raises -> AdmittedBuf:
    """UNPACK of a UserObjective: its plan in a new float32 array (kept alive by the returned buffer)."""
    var b = native_loaded_module("builtins")
    var plan = usermodel_plan(family_raw_get(fun, "program"), where, "the objective", context, b)
    var shape = List[Int]()
    shape.append(len(plan))
    var arr = admitted_storage_native(shape.copy(), "<f4", context)
    var addr = Int(py=classical_address(arr))
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr),
                  src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(plan.unsafe_ptr())),
                  count=len(plan))
    _ = len(plan)
    var d = user_variables(addr)
    if d != n:
        raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the objective's program takes "
                    + String(d) + " (the words of its inputs)")
    return AdmittedBuf(arr, addr, shape^)


def optimize_usermodel_scratch(plan_addr: Int) -> Int:
    """The problem's MW_M for a user objective: the plan's scratch words."""
    return user_scratch(plan_addr)
