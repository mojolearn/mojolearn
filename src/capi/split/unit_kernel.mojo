# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL-METHODS FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form
of capi/split/unit_neural.mojo): KernelSvm, KernelRidge, KernelApprox (fam2b; round 3: NaiveBayes, Discriminant and
Gp moved to the prob unit, capi/split/unit_prob.mojo, after this unit measured 12.0 GiB with all six), with the
statements of core/member_route_resolve.mojo for them. Exports `mjunit_kernel_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_with_kind,
    split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_KERNEL
# lane w1110e: the derivative rules of the kernel methods' classes live with them (kernel_methods/rule_rows_kernels.mojo) and are
# answered here (core/split_unit.mojo SPLIT_OP_RULE), for the classes of the units prob, neighbors and density whose rules are the
# kernels' too (capi/split/front/autograd/rule_rows.mojo `_beside`)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from kernel_methods.rule_rows_kernels import rule_rows_kernels
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_kernel.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_kernel import schema_rows_kernel
from core.split_unit import SPLIT_OP_SEAM
from kernel_methods.archive_unit_kernel import archive_unit_kernel_answer
from kernel_methods.member_admit_kernel import member_admit_kernel_answer
from kernel_methods.member_route_rows_fam2b import fam2b_route_serves, fam2b_route
# lane w8-core: the kernel methods provider table for KernelPCA's fourth slot (cluster unit) and KernelRidge's own row
# (kernel_methods/seam_km.mojo, id 506), once per route
from kernel_methods.seam_km_answer import km_seam_answer
# lane w814: this unit's param hook (Nystroem's kernel_params), which 11 images compiled directly;
# core/split_hooks_kernel.mojo is generated into the split stage by tools/ops/capi_split.py from the map's hook_modules
from core.split_unit import SEAM_SCHEMA_HOOK
from core.split_hooks_kernel import split_hooks_answer


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if fam2b_route_serves(family):
        return split_with_kind(fam2b_route(family, device, mode, vendor), kind)
    raise split_not_here("kernel", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        # the front's archive and admission calls (split-seams-b: core/seam_archive.mojo, core/seam_admit.mojo)
        var seam = split_int(pp, np, 0)
        # audit2-seams (2026-12-09): the per-public-call admission (63, 66, 71, 72) before the archive (per save / load)
        if member_admit_kernel_answer(seam, aa, na, pp, np):
            return
        if archive_unit_kernel_answer(seam, aa, na, pp, np):
            return
        if km_seam_answer(seam, aa, na, pp, np):  # once per route (KernelRidge, KernelPCA's pre-image map)
            return
        if seam == SEAM_SCHEMA_HOOK:  # once per hooked param of a construction, after the per-call seams
            split_hooks_answer(aa, na, pp, np)
            return
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_kernel(split_int(pp, np, 1)), aa, na)
            return
        raise split_not_here("kernel", "seam " + String(seam))
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_KERNEL, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # fam2b has no rule of its own in the resolver
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_kernels(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("kernel", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_kernel import KERNEL_GUARDS_OK


@export
def mjunit_kernel_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert KERNEL_GUARDS_OK, "invalid integrated experiment configuration (kernel guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
