# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM THE LIBRARY WROTE, AS THE VALUE OF A UserObjective: what a family gives `verify_c_new` to have another family's solver run it by name
through the C interface (sindy/simulate.mojo, sindy/universal.mojo, equations/asked.mojo). Host, once a call; no state."""
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SchemaValue
from core.verify_c import VERIFY_C_VALUE_TREE
from usermodel.lower import UmRecord

#: core/member_param_tree.mojo's node kinds
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21


def um_record_tree(record: UmRecord) -> SchemaValue:
    """A program's record as the tuple (ints, floats, parameters), its nodes in order."""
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
