# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METHOD OF LINES' UNIT of the split C library (core/split_unit.mojo): the function table mojolearn.mol.functions.v1 (mol/mol_entry.mojo:
pde.method_of_lines and pde.method_of_lines_sparsity). Beside mol/ it compiles the program form of a caller's function (usermodel/,
optimize/fn_shared.mojo, optimize/record_slopes.mojo), the checkpoint writer (training/checkpoint.mojo, for a program saved to a file), the weights
of finite differences (sindy/fornberg.mojo) and leaves; no solver: what it answers is a program, which the integrators take. An edit under mol/
rebuilds this library alone. It asks no other unit and answers none. No member family and no derivative rule. Exports `mjunit_mol_v1` only."""
from core.function_schema_rows_mol import function_schema_rows_mol
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at, split_unit_fail,
    split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_MOL
from mol.function_rows_mol import fn_mol_route_serves, fn_mol_route


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        var seam = split_int(pp, np, 0)
        if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
            schema_rows_put(function_schema_rows_mol(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
            return
        raise split_not_here("mol", "seam " + String(seam))
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_MOL, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if not fn_mol_route_serves(table[]):
            raise split_not_here("mol", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_mol_route(table[]))
        split_put_result(result, 1)
    else:
        raise split_not_here("mol", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_mol_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
