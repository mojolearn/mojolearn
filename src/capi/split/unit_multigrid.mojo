# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTIGRID UNIT of the split C library (lane w1204, 2026-12-31; core/split_unit.mojo): the function table
mojolearn.sparse.multigrid.v1 (multigrid/multigrid_fn_entry.mojo) and the derivative rule of its solve. It asks the linalgfn unit
for products of sparse matrices and the coarsest level's pseudo-inverse and the spectral unit for a Krylov solve with a cycle
as its preconditioner, each once a level or a call. It answers its functions' schema rows and, once a fit of SpectralEmbedding or
SpectralClustering with eigen_solver='amg', the cycle of their Laplacian (multigrid/seam_laplacian_cycle.mojo). No member family.
Exports `mjunit_multigrid_v1` only.

WHY A UNIT. An edit of the setup or of the solve rebuilds this library alone. The cycle is a node of a linear operator
(operators/words.mojo, steps.mojo), which every unit that applies an operator compiles: that is what lets each solver take a
hierarchy as its preconditioner without a call between libraries in an iteration."""
from autograd.rule_door import rule_ask_at, rule_made_at
from core.function_schema_rows_multigrid import function_schema_rows_multigrid
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.seam_ids_u3 import SEAM_LAPLACIAN_CYCLE
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_RULE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_MULTIGRID
from multigrid.function_rows_multigrid import fn_multigrid_route_serves, fn_multigrid_route
from multigrid.laplacian_cycle import laplacian_cycle  # (never multigrid/seam_laplacian_cycle.mojo, whose split form calls this unit)
from multigrid.rules_multigrid import rule_rows_multigrid


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_multigrid(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    if seam == SEAM_LAPLACIAN_CYCLE:  # once a spectral fit with eigen_solver='amg'
        var words = MutPointer[List[UInt32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
        words[] = laplacian_cycle(split_int(pp, np, 1), split_int(pp, np, 2), split_int(aa, na, 0), split_int(aa, na, 1),
                                  split_int(aa, na, 2), split_int(aa, na, 3))
        return
    raise split_not_here("multigrid", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_multigrid_route_serves(table[]):
        split_put_function_route(route_at, fn_multigrid_route(table[]))
    else:
        raise split_not_here("multigrid", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_MULTIGRID, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_multigrid(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("multigrid", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_multigrid_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
