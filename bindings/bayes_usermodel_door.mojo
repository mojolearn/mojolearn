# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK and PACK of `mojolearn.bayes.UserModel` (lane nf-usermodels, 2026-12-01), called by the MCMC door
(bindings/bayes_mcmc_door.mojo, the hook lines of bayes/usermodel_hooks.patch) for a model whose `_kind` is
MODEL_USER.

UNPACK: the model's `program` lowered ONCE into its plan (bindings/usermodel_unpack.mojo, usermodel/lower.mojo),
copied into one new float32 array that the request's data buffer `a` names (the host column reads it in place, the
device column uploads it once per call), and its `param_names` checked against the program's inputs. PACK: the name
of site t. Every refusal comes before any work. No module state.
"""
from std.python import PythonObject
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_call, py_type
from bindings.family_raw_attr_pack import family_raw_get
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import AdmittedBuf, admitted_storage_native
from bindings.usermodel_unpack import usermodel_plan
from usermodel.words import UH_NIN, UH_D
from usermodel.lower import um_plan_header
from usermodel.eval import um_header
from bayes.common import fp


def _names(model: PythonObject, n_in: Int, b: PythonObject) raises -> List[String]:
    """The site names: `param_names` (one distinct str per program input), or None: "theta" for one input, else
    "theta_0", "theta_1", ..."""
    var given = family_raw_get(model, "param_names")
    var out = List[String]()
    if given is None:
        if n_in == 1:
            out.append(String("theta"))
        else:
            for t in range(n_in):  # small-loop(the program's inputs, at most four)
                out.append(String("theta_") + String(t))
        return out^
    if py_type(given) is b.str:
        raise Error("TypeError: UserModel: param_names must be a sequence of names, one per program input")
    var n = Int(py=py_call(b.len, given))
    if n != n_in:
        raise Error("ValueError: UserModel: param_names holds " + String(n) + " names; the program has "
                    + String(n_in) + " inputs")
    for t in range(n):  # small-loop(the program's inputs, at most four)
        var item = given[t]
        if py_type(item) is not b.str:
            raise Error("TypeError: UserModel: param_names must hold str names")
        var name = String(item)
        for u in range(len(out)):  # small-loop(the names so far)
            if out[u] == name:
                raise Error("ValueError: UserModel: param_names repeats '" + name + "'")
        out.append(name)
    return out^


def bayes_usermodel_buf(model: PythonObject, b: PythonObject, context: PythonObject) raises -> AdmittedBuf:
    """UNPACK of a UserModel: its plan in a new float32 array (kept alive by the returned buffer)."""
    var plan = usermodel_plan(family_raw_get(model, "program"), "UserModel", "the log density", context, b)
    _ = _names(model, um_plan_header(plan, UH_NIN), b)
    var shape = List[Int]()
    shape.append(len(plan))
    var arr = admitted_storage_native(shape.copy(), "<f4", context)
    var addr = Int(py=classical_address(arr))
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr),
                  src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(plan.unsafe_ptr())),
                  count=len(plan))
    _ = len(plan)
    return AdmittedBuf(arr, addr, shape^)


def bayes_usermodel_dim(plan_addr: Int) -> Int:
    """The unknowns' word count of the plan at a host address."""
    return um_header(fp(plan_addr), UH_D)


def bayes_usermodel_inputs(plan_addr: Int) -> Int:
    """The program's input count (its named sites) of the plan at a host address."""
    return um_header(fp(plan_addr), UH_NIN)


def bayes_usermodel_site_name(model: PythonObject, t: Int, n_in: Int, b: PythonObject) raises -> PythonObject:
    """PACK: the name of site t of a program with n_in inputs (the names were checked in UNPACK)."""
    var names = _names(model, n_in, b)
    return PythonObject(names[t])
