# SPDX-License-Identifier: Apache-2.0
"""THE PROBABILISTIC FAMILY UNIT of the split C library (lane split-build round 3, 2026-12-08: from the kernel unit,
measured 12.0 GiB, split by rows file; core/split_unit.mojo): NaiveBayes, Discriminant, Gp
(core/member_route_rows_fam2bp.mojo), with core/member_route_resolve.mojo's statements for them. Exports
`mjunit_prob_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_with_kind,
    split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_PROB
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_prob import verify_prob_answer
from gaussian_process.member_route_rows_fam2bp import fam2bp_route_serves, fam2bp_route
# lane untangle-front: the front's schema-finish seams of the GP family (core/seam_schema_finish.mojo, ids 430-431)
from core.split_unit import SPLIT_OP_SEAM
from gaussian_process.front_seam_answer import front_seam_prob_answer


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    # the front's GP finishes (once per construction); any other seam falls through to this unit's own seam answer
    # when it has one (lane untangle-classical adds `_seam` below), else to the unknown-operation refusal
    if operation == SPLIT_OP_SEAM and front_seam_prob_answer(split_int(pp, np, 0), aa, na, pp, np):
        return
    if operation == SPLIT_OP_VERIFY:
        verify_prob_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_prob.mojo)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_PROB, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # no rule of its own in the resolver
    elif operation == SPLIT_OP_ROUTE:
        var family = split_int(pp, np, 0)
        if not fam2bp_route_serves(family):
            raise split_not_here("prob", "the " + member_family_name(family) + " member family")
        split_put_plan(split_int(aa, na, 0), split_with_kind(fam2bp_route(family, split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        raise split_not_here("prob", "operation " + String(operation))


@export
def mjunit_prob_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
