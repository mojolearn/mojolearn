# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPARSE CONSTRUCTORS' UNIT of the split C library (lane w1000, 2026-12-28; core/split_unit.mojo): the function table
mojolearn.sparse_make.functions.v1 (scipy.sparse's constructors, find, tril, triu, save_npz and load_npz:
formats/sparse_make_entry.mojo) and nothing else. Its closure is the floor, formats/sparse_*.mojo and the file calls of
formats/formats_io.mojo; it holds no reader or writer of the formats unit, so an edit of a constructor rebuilds this library
alone and makes only its own verify tests stale. It asks no other unit; it answers the random unit's one
(formats/seam_sparse_make.mojo). No member family. Exports
`mjunit_sparsemake_v1` only (capi/split/unit_doubles.mojo's form)."""
from core.function_schema_rows_sparsemake import function_schema_rows_sparsemake
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_SPARSEMAKE
from core.seam_ids_u3 import SEAM_SPARSE_FORMATTED
from formats.function_rows_sparse_make import fn_sparse_make_route_serves, fn_sparse_make_route
from formats.sparse_make_entry import sparse_formatted  # (never formats/seam_sparse_make.mojo, whose split form calls this unit)


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit (core/split_unit.mojo SPLIT_OP_SEAM): a matrix put in a format, once per
    make_sparse_spd_matrix call that asks for one beside csr; or a function's packed rows, twice per function per process
    (its plan's build)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SPARSE_FORMATTED:
        split_put_result(split_int(aa, na, 1), sparse_formatted(split_int(aa, na, 0), split_int(pp, np, 1),
                                                                split_int(pp, np, 2), split_int(pp, np, 3)))
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_sparsemake(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("sparsemake", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_sparse_make_route_serves(table[]):
        split_put_function_route(route_at, fn_sparse_make_route(table[]))
    else:
        raise split_not_here("sparsemake", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_SPARSEMAKE, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_sparse_make(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("sparsemake", "operation " + String(operation) + " (it holds no member family)")


# lane w1110b: the derivative rules of the constructions live with them (formats/rule_rows_sparse_make.mojo) and are answered
# here (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from formats.rule_rows_sparse_make import rule_rows_sparse_make


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_sparsemake_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
