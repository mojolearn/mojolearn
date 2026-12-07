# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK: a resolved `numeric_profile` (the canonical form the profile door
returns: a preset string, or an exact dict `{"preset": name, part: name,
...}`) into the native parts mask of `core/numeric_profile_parts.mojo`.

Called ONCE per model at construction or load (CausalLM, ParallelCausalLM,
TransformerBlock); the mask is what the native plan keeps. Validation of the
spelling (unknown parts, a format a part cannot use, a family without the
part) is the profile door's (`numeric_profile_native_door.mojo` `resolve`).

ONE BODY (lane lm3c, 2026-12-07): this file only UNPACKS the Python value
into typed keys and values; the mask is computed by the core reader the C
library uses too (`core/numeric_profile_spec.mojo` `np_spec_resolve` /
`np_spec_name`), so a dict given through Python and through C resolves to
the same mask."""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_item
from core.numeric_profile_spec import np_spec_name, np_spec_resolve, NP_FAMILY_TRANSFORMER


def profile_parts_mask(spec: PythonObject) raises -> Int:
    """The parts mask of a resolved profile (module docstring)."""
    var b = builtin_types()
    if py_type(spec) is b[].t_str:
        return np_spec_name(String(py=spec), String("numeric_profile")).mask
    if py_type(spec) is not b[].t_dict:
        raise Error("TypeError: mojolearn: numeric_profile must be a profile name or a dict "
                    + "{'preset': name, part: name, ...}")
    var raw = py_call(b[].t_list, py_call(spec.keys))
    var keys = List[String](capacity=len(raw))
    var values = List[String](capacity=len(raw))
    for i in range(len(raw)):  # driver-loop: over the few part overrides of one model (UNPACK)
        var key = raw[i]
        if py_type(key) is not b[].t_str:
            raise Error("TypeError: mojolearn: numeric_profile part names are strings")
        var value = py_item(spec, key)
        if py_type(value) is not b[].t_str:
            raise Error("TypeError: mojolearn: numeric_profile part " + String(py=key) + " takes a profile name")
        keys.append(String(py=key))
        values.append(String(py=value))
    # the family check is the profile door's (it resolved `spec` for its family already): the widest family here
    return np_spec_resolve(keys, values, String("numeric_profile"), NP_FAMILY_TRANSFORMER).mask
