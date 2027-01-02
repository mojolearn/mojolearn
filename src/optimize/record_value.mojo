# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM'S RECORD AS THE VALUE OF A UserObjective, for a family that writes or derives a program and hands it to a public function by that function's
name (core/verify_c.mojo): the identified models of sindy/simulate.mojo, the orbits and the large states of continuation/. A leaf: it imports the
record (usermodel/lower.mojo) and the values of the C interface.

Host code over a small program's words, once a program. No state."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT
from core.verify_c import VERIFY_C_VALUE_TREE, verify_c_new
from usermodel.lower import UmRecord

#: core/member_param_tree.mojo's node kinds
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21


def record_value(record: UmRecord) -> SchemaValue:
    """A program's record as the value of a UserObjective: the tuple (ints, floats, parameters), its nodes in order."""
    var v = SchemaValue(VERIFY_C_VALUE_TREE, 0.0, String(""))
    v.exact.append(Int64(_TREE_TUPLE | (3 << 8)))
    v.exact.append(Int64(0))
    v.numbers.append(0.0)
    v.exact.append(Int64(_TREE_LIST | (len(record.ints) << 8)))
    v.exact.append(Int64(0))
    v.numbers.append(0.0)
    for k in range(len(record.ints)):  # driver-loop: over a small program's words
        v.exact.append(Int64(SCHEMA_VALUE_INT))
        v.exact.append(record.ints[k])
        v.numbers.append(Float64(Int(record.ints[k])))
    for part in range(2):  # small-loop(the floats, the parameters)
        var values = record.floats.copy() if part == 0 else record.params.copy()
        v.exact.append(Int64(_TREE_LIST | (len(values) << 8)))
        v.exact.append(Int64(0))
        v.numbers.append(0.0)
        for k in range(len(values)):  # driver-loop: over a small program's numbers
            v.exact.append(Int64(SCHEMA_VALUE_FLOAT))
            v.exact.append(Int64(0))
            v.numbers.append(Float64(values[k]))
    v.texts = List[String](length=len(v.numbers), fill=String(""))
    return v^


def record_objective(record: UmRecord, mut family: Int) raises -> Int:
    """The state of a UserObjective over the program `record`, which the caller frees (`verify_c_free(family, state)`)."""
    var keys: List[String] = [String("program")]
    var values = List[SchemaValue]()
    values.append(record_value(record))
    return verify_c_new(String("UserObjective"), keys, values, family)
