# SPDX-License-Identifier: Apache-2.0
"""THE nn.ParamGroup SPEC VALUE, READ BY ITS RECEIVERS (lane nn2b2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 4.3:
66.10, "the dict of a parameter group"). A leaf: it imports the state table, the family numbers and the schema types
only, so the optimizers (training/optim_member.mojo), the session (autograd/session_member.mojo) and Sequential.compile's
schema hook (autograd/sequential_compile_admit.mojo, imported by the generated schema table) read it with no module
cycle.

A ParamGroup state holds nothing of its own: its given keys and values ARE its record's (core/member_state_table.mojo
entry.record.keys / .values, in the caller's order: Python's dict order), read here ONCE by a receiver at that
receiver's construction, bind or compile (never per step). `params` is read as the receiver needs it: an INT count of
arrays (a torch-style optimizer's group: the arrays travel in the bind call's array block) or one tensor id (a
Session), a list of tensor ids (a Session), a list of names (Sequential); `layers` a list of layer indices.
"""
from core.member_state_table import member_state_find
from core.member_families import MEMBER_FAMILY_NN_OPTIM
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE

#: the ParamGroup kind of family 66 (training/optim_member.mojo OPTIM_PARAM_GROUP; core/schema/nn_optim.json)
comptime PARAM_GROUP_KIND = 10


struct ParamGroupSpec(Movable):
    """One `nn.ParamGroup`'s given keys and values, in the caller's order. `count` the number of arrays or names its
    `params` names (-1: no `params`); `ids` its integers (tensor ids, or the one count); `names` its parameter names;
    `layers` its layer indices."""
    var keys: List[String]
    var values: List[SchemaValue]
    var count: Int
    var has_params: Bool
    var has_layers: Bool
    var ids: List[Int]
    var names: List[String]
    var layers: List[Int]
    var layers_ok: Bool

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.count = -1
        self.has_params = False
        self.has_layers = False
        self.ids = List[Int]()
        self.names = List[String]()
        self.layers = List[Int]()
        self.layers_ok = True


def _ints(v: SchemaValue, mut out: List[Int]) -> Bool:
    """A NUMBERS / INTEGERS list as integers (False: an item is not whole)."""
    var n = len(v.exact) if len(v.exact) > 0 else len(v.numbers)
    for j in range(n):  # driver-loop: over the group's items (once per receiver)
        if len(v.exact) > 0:
            out.append(Int(v.exact[j]))
        else:
            var x = v.numbers[j]
            if x != x or Float64(Int(x)) != x:
                return False
            out.append(Int(x))
    return True


def param_group_read(handle: Int) raises -> ParamGroupSpec:
    """The ParamGroup a C handle names (another state is refused in words)."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_NN_OPTIM or entry[].record.kind != PARAM_GROUP_KIND:
        raise Error("TypeError: param_groups must be a list of dicts (nn.ParamGroup)")
    var spec = ParamGroupSpec()
    ref rec = entry[].record
    for k in range(len(rec.keys)):  # driver-loop: over the group's given keys (once per receiver)
        ref v = rec.values[k]
        if v.kind == SCHEMA_VALUE_NONE:
            continue
        spec.keys.append(rec.keys[k].copy())
        spec.values.append(v.copy())
        if rec.keys[k] == "params":
            spec.has_params = True
            if v.kind == SCHEMA_VALUE_INT:
                spec.count = Int(v.integer)
                spec.ids.append(Int(v.integer))
            elif v.kind == SCHEMA_VALUE_TEXT:
                if len(v.texts) == 0:
                    spec.names.append(v.text.copy())
                for j in range(len(v.texts)):  # driver-loop: over the group's names
                    spec.names.append(v.texts[j].copy())
                spec.count = len(spec.names)
            else:
                _ = _ints(v, spec.ids)
                spec.count = len(spec.ids)
        elif rec.keys[k] == "layers":
            spec.has_layers = True
            if v.kind == SCHEMA_VALUE_INT:
                spec.layers.append(Int(v.integer))
            elif v.kind == SCHEMA_VALUE_TEXT:
                spec.layers_ok = False
            else:
                spec.layers_ok = _ints(v, spec.layers)
    return spec^
