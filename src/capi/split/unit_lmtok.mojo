# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TOKENIZER UNIT of the split C library (lane split-build round 3, 2026-12-08: the language unit, measured 14.5 GiB,
split by rows file; core/split_unit.mojo): LmTokenizer (lm1) and the lm_corpus function table, and the front's
tokenizer adoption seam (core/seam_lm_tok.mojo). core/member_route_resolve.mojo's and core/function_route_rows.mojo's
statements for them. Exports `mjunit_lmtok_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM,
    SEAM_TOK_STATE_MINT, split_int, split_unit_hello, split_put_text, split_put_plan,
    split_put_result, split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_LMTOK
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_lmtok.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_lmtok import schema_rows_lmtok
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_lmtok.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_lmtok import function_schema_rows_lmtok
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_lmtok import verify_lmtok_answer
from core.split_unit import SEAM_SCHEMA_HOOK
from core.split_hooks_lmtok import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from core.split_unit_fn import split_put_function_route
from tokenizer.member_route_rows_lm1 import lm1_route_serves, lm1_route, lm1_route_refusal
from tokenizer.function_rows_lm1 import fn_lm1_route_serves, fn_lm1_route
# lane w550-a17: TextFeatures (78) and the text functions' table, beside the tokenizer code they read
from tokenizer.member_route_rows_textfeat import textfeat_route_serves, textfeat_route, textfeat_route_refusal
from tokenizer.function_rows_textfeat import fn_textfeat_route_serves, fn_textfeat_route
from tokenizer.corpus_entry import tok_state_mint


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was fourth)
        if split_int(pp, np, 0) == SEAM_SCHEMA_HOOK:
            split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_lmtok.mojo)
            return
        if split_int(pp, np, 0) != SEAM_TOK_STATE_MINT:
            if split_int(pp, np, 0) == SEAM_SCHEMA_ROWS:  # once per estimator per binary; no compare added to the mint
                schema_rows_put(schema_rows_lmtok(split_int(pp, np, 1)), aa, na)
                return
            if split_int(pp, np, 0) == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
                schema_rows_put(function_schema_rows_lmtok(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
                return
            raise split_not_here("lmtok", "seam " + String(split_int(pp, np, 0)))
        split_put_result(result, tok_state_mint(split_int(pp, np, 1), split_int(pp, np, 2)))
    elif operation == SPLIT_OP_VERIFY:
        verify_lmtok_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_lmtok.mojo)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LMTOK, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if fn_textfeat_route_serves(table[]):
            split_put_function_route(split_int(aa, na, 1), fn_textfeat_route(table[]))
            split_put_result(result, 1)
            return
        if not fn_lm1_route_serves(table[]):
            raise split_not_here("lmtok", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_lm1_route(table[]))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        var family = split_int(pp, np, 0)
        if textfeat_route_serves(family):
            if operation == SPLIT_OP_REFUSAL:
                split_put_text(split_int(aa, na, 0), textfeat_route_refusal(family, split_int(pp, np, 2),
                    split_int(pp, np, 3), split_int(pp, np, 4)))
            elif operation == SPLIT_OP_ROUTE:
                split_put_plan(split_int(aa, na, 0), split_with_kind(textfeat_route(family, split_int(pp, np, 2),
                    split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
            else:
                raise split_not_here("lmtok", "operation " + String(operation))
            return
        if not lm1_route_serves(family):
            raise split_not_here("lmtok", "the " + member_family_name(family) + " member family")
        if operation == SPLIT_OP_REFUSAL:
            split_put_text(split_int(aa, na, 0), lm1_route_refusal(family, split_int(pp, np, 2), split_int(pp, np, 3),
                split_int(pp, np, 4)))
        elif operation == SPLIT_OP_ROUTE:
            split_put_plan(split_int(aa, na, 0), split_with_kind(lm1_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
        else:
            raise split_not_here("lmtok", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_lmtok_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
