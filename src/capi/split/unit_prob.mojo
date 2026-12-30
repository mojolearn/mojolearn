# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROBABILISTIC FAMILY UNIT of the split C library (lane split-build round 3, 2026-12-08: from the kernel unit,
measured 12.0 GiB, split by rows file; core/split_unit.mojo): NaiveBayes, Discriminant, Gp
(core/member_route_rows_fam2bp.mojo), with core/member_route_resolve.mojo's statements for them. Exports
`mjunit_prob_v1` only."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_families import member_family_name
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_with_kind,
    split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_PROB
# lane w1110e: the derivative rules of naive Bayes and the discriminants live with them (naive_bayes/rule_rows_densities.mojo) and are
# answered here (core/split_unit.mojo SPLIT_OP_RULE), for the unit cluster's Gaussian mixtures too; the processes' are the unit
# kernel's (capi/split/front/autograd/rule_rows.mojo `_beside`)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from naive_bayes.rule_rows_densities import rule_rows_densities
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_prob.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_prob import schema_rows_prob
# lane w55-layers: this unit's schema hooks (tools/ops/capi_units.json hook_modules: gaussian_process.gp_schema), which
# the front and every other unit compiled directly; core/split_hooks_prob.mojo is generated into the split stage
from core.split_unit import SEAM_SCHEMA_HOOK
from core.split_hooks_prob import split_hooks_answer
from core.split_unit import SPLIT_OP_SEAM
from gaussian_process.member_route_rows_fam2bp import fam2bp_route_serves, fam2bp_route
# lane untangle-front: the front's schema-finish seams of the GP family (core/seam_schema_finish.mojo, ids 430-431)
from gaussian_process.front_seam_answer import front_seam_prob_answer
# other families' coarse uses of this unit's tables (lane untangle-classical: gaussian_process/seam_prob.mojo, ids
# core/seam_ids_prob.mojo), answered with the value the single form returns
from core.seam_ids_prob import SEAM_PROB_GP_DEVICE_TABLE, SEAM_PROB_NB_PUBLISH, SEAM_PROB_DA_PUBLISH
from gaussian_process.gp_native_provider import gp_native_v1
from gaussian_process.gp_native_device import GPDeviceKernels
from naive_bayes.naive_bayes_member import naive_bayes_member_publish
from naive_bayes.discriminant_member import discriminant_member_publish
# lane split-wiring (2026-12-09): the front's admission seams for NaiveBayes / Discriminant (core/seam_admit.mojo, ids
# 62, 63, 66) and the model file seams for Gp (core/seam_archive.mojo, ids 60, 61): this unit holds those families
from naive_bayes.member_admit_prob import member_admit_prob_answer
from gaussian_process.archive_unit_prob import archive_unit_prob_answer
from core.split_unit import split_code_of


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """Once per Cholesky route or route-word fill of the decomposition unit, once per x_prep transport publication
    (never per call of a member); once per public call of a NaiveBayes / Discriminant state (admission) and once per
    Gp save or load (model files)."""
    var seam = split_int(pp, np, 0)
    if member_admit_prob_answer(seam, aa, na, pp, np):
        return
    # the GP schema finishes 430 / 431 (once per construction; audit2-seams: asked after the per-public-call admission
    # above, which `_answer` used to test them before)
    if front_seam_prob_answer(seam, aa, na, pp, np):
        return
    if archive_unit_prob_answer(seam, aa, na, pp, np):
        return
    if seam == SEAM_PROB_GP_DEVICE_TABLE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("prob", "the GP device table on the CPU column")
        else:
            split_put_result(result, split_code_of(gp_native_v1[GPDeviceKernels]))
    elif seam == SEAM_PROB_NB_PUBLISH:
        # once per x_prep transport publication (naive_bayes/seam_nb_publish.mojo): a named shared slot
        naive_bayes_member_publish(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
        split_put_result(result, 0)
    elif seam == SEAM_PROB_DA_PUBLISH:
        discriminant_member_publish(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
        split_put_result(result, 0)
    else:
        if seam == SEAM_SCHEMA_HOOK:  # once per hooked param of a construction (the GP kernels' bounds)
            split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_prob.mojo)
            return
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_prob(split_int(pp, np, 1)), aa, na)
            return
        raise split_not_here("prob", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    # audit2-seams (2026-12-09): SEAM first (NaiveBayes / Discriminant admission, per public call; it was the last of
    # eight operations, after the GP finishes' answer); the others after it in their order
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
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
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_densities(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("prob", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_kernel import KERNEL_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_prob_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert KERNEL_GUARDS_OK, "invalid integrated experiment configuration (kernel guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
