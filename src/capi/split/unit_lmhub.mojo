# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL HUB FUNCTION UNIT of the split C library (lane w981, 2026-12-28: cut out of the causal-LM unit, whose
host compile took 186 s; core/split_unit.mojo): the Hugging Face models' function tables
(transformer/function_rows_lm3.mojo: `mojolearn.models.hf.v1`, the tokenizer pattern, pre-tokenizer, plan and catalog
functions of transformer/hf_models_fn_entry.mojo and its device form, and `mojolearn.models.catalog.v1`, whose entry
is the nnimport stack unit's, asked once per function plan), with core/function_route_rows.mojo's statements for
them. No member family; it answers no seam but its functions' schema rows. Exports `mjunit_lmhub_v1` only.

WHY A UNIT, AND WHAT IS LEFT. These entries read the catalog, the plans and the pre-tokenizer; none builds or runs a
causal model. The causal-LM unit keeps the LmCausal member and the two verify captures, which run the same model core
(transformer/causal_lm_core.mojo): cutting those two apart would compile that core twice. So this cut takes little of
that unit's seconds; the block layers' tables, which took more, are the unit nnblocks (capi/split/unit_nnblocks.mojo).

WHAT A CALL PAYS. Nothing new: a function's route is asked of this unit once per function per process (its plan), as
it was asked of the causal-LM unit."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_LMHUB
# this unit's functions' packed layout and params rows (core/function_schema_rows_lmhub.mojo, generated), answered
# twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_lmhub import function_schema_rows_lmhub
from core.split_unit_fn import split_put_function_route
from transformer.function_rows_lm3 import fn_lm3_route_serves, fn_lm3_route


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_lmhub(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("lmhub", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LMHUB, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if not fn_lm3_route_serves(table[]):
            raise split_not_here("lmhub", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_lm3_route(table[]))
        split_put_result(result, 1)
    else:
        raise split_not_here("lmhub", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all): the causal-LM unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_lmhub_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
