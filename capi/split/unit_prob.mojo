# SPDX-License-Identifier: Apache-2.0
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
from core.split_unit_map import SPLIT_UNIT_PROB
from core.split_unit import SPLIT_OP_VERIFY, SPLIT_OP_SEAM
from core.verify_table_prob import verify_prob_answer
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


def _code_of(entry: NativeDescriptorCall) -> Int:
    """The code address of a thin C entry (core/split_unit.mojo `_split_locate`'s form, as capi/split/unit_nbr.mojo)."""
    var held = entry
    var code = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return code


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
            split_put_result(result, _code_of(gp_native_v1[GPDeviceKernels]))
    elif seam == SEAM_PROB_NB_PUBLISH:
        # once per x_prep transport publication (naive_bayes/seam_nb_publish.mojo): a named shared slot
        naive_bayes_member_publish(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
        split_put_result(result, 0)
    elif seam == SEAM_PROB_DA_PUBLISH:
        discriminant_member_publish(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
        split_put_result(result, 0)
    else:
        raise split_not_here("prob", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    # the front's GP finishes (once per construction); any other seam falls through to this unit's own seam answer
    # when it has one (lane untangle-classical adds `_seam` below), else to the unknown-operation refusal
    # audit2-seams (2026-12-09): SEAM first (NaiveBayes / Discriminant admission, per public call; it was the last of
    # eight operations, after the GP finishes' answer); the others after it in their order
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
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
