# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP STACK UNIT of the split C library (sub-lane split-stack-prep, round 3, 2026-12-08; core/split_unit.mojo):
a unit with no member family and no function table. It holds the prep stack's operations (x_prep/, preprocessing/,
metrics/, x_metrics/: the x_prep transport, the metric programs, R^2 and the cluster metrics, the scorecard
operations, the scaler kernels and prep programs, the prep member store, the Scrublet table) and answers the seams of
x_prep/seam_prep.mojo (ids core/seam_ids_prep.mojo, this stack's range 250-299) with the direct statements of its
single form. The family units (linear, prepsel, metricsfn, stats, meta, kernel, prob, trees, nnmodels) and the front
ask it once per route row, function plan, score call or construction and keep the entry pointer it answers.

A host column answers the host entries only; a GPU column answers both (a GPU library's search plan names the host
R^2 entry for a candidate on the CPU, core/meta_admit_search.mojo), exactly what each column's single library
compiles. Exports `mjunit_prep_v1` only. Imports core.seam_ids_prep, never x_prep.seam_prep (the split build
stages that one's split form, which asks this unit)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.scaler_native_api import scaler_native_v1, prep_program_v1
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_result, split_unit_fail, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_PREP
from core.seam_ids_prep import (
    SEAM_PREP_ENTRY, SEAM_PREP_SCALER_DIRECT,
    SEAM_PREP_SCRUBLET_PUBLISH, SEAM_PREP_STORE_PUBLISH, SEAM_PREP_METRICS_STORE_PUBLISH,
    PREP_ENTRY_XP_TRANSPORT_HOST, PREP_ENTRY_XP_TRANSPORT_DEVICE, PREP_ENTRY_METRICS_PROGRAM_HOST,
    PREP_ENTRY_METRICS_PROGRAM_DEVICE, PREP_ENTRY_METRICS_R2_HOST, PREP_ENTRY_METRICS_R2_DEVICE,
    PREP_ENTRY_METRICS_CLUSTER_HOST, PREP_ENTRY_METRICS_CLUSTER_DEVICE, PREP_ENTRY_SCORECARD_OPS_HOST,
    PREP_ENTRY_SCORECARD_OPS_DEVICE, PREP_ENTRY_SCALER_NATIVE_HOST, PREP_ENTRY_SCALER_NATIVE_DEVICE,
    PREP_ENTRY_PREP_PROGRAM_HOST, PREP_ENTRY_PREP_PROGRAM_DEVICE, PREP_ENTRY_PREP_MEMBER_STORE,
    prep_entry_address,
)
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
from x_prep.host.scorecard_host import scorecard_ops_host_v1
from x_prep.scorecard_device import scorecard_ops_device_v1
from x_prep.prep_program_native_host import PrepProgramHostKernels
from x_prep.prep_program_native_device import PrepProgramDeviceKernels
from x_prep.scrublet_publish import scrublet_ops_publish_column
from x_prep.store_transport_device import publish_store_transport_device  # lane w73-providers: SEAM_PREP_STORE_PUBLISH
from metrics.metrics_store import metrics_store_publish_column  # lane w74-tables: SEAM_PREP_METRICS_STORE_PUBLISH
from x_metrics.descriptor_host import metrics_program_host_v1
from x_metrics.descriptor_device import metrics_program_device_v1
from metrics.host.r2_entry_host import metrics_r2_host_v1
from metrics.r2_entry_device import metrics_r2_device_v1
from metrics.host.cluster_entry_host import metrics_cluster_host_v1
from metrics.cluster_entry_device import metrics_cluster_device_v1
from x_prep.scaler_native_host import ScalerHostKernels
from x_prep.scaler_native_device import ScalerDeviceKernels
from x_prep.prep_member_store import prep_member_store_v1
from core.seam_ids_map import SEAM_PREP_CLS_RUN
from x_prep.prep_classify_prog_run import ClsRunPlan, ClsProgram, ClsBorrowed, ClsBorrowedDone
from x_prep.prep_classify_run import cls_borrowed_run_body
from core.seam_ids_prep import PREP_METRICS_OP_R2, PREP_METRICS_OP_R2_WEIGHTED
from metrics.metrics_entry_table import MR_R2, MR_R2_WEIGHTED
# lane seams (2026-12-10): the IterativeImputer owner's entry and steps and the META member's IterativeImputer RUN
# (core/seam_ids_w3.mojo 643-644, core/seam_ids_verify.mojo 450), answered with their single forms' statements
from core.member_abi import MemberCall, MEMBER_OP_FIT
from core.seam_ids_w3 import SEAM_PREP_ITERIMP_OWNER, SEAM_PREP_ITERIMP_RUN
from core.seam_ids_verify import SEAM_META_ITERIMP_STEPS, SEAM_META_ITERIMP_NESTED_PLAN
from core.member_abi import MemberPlan
from core.meta_iterimp_words import IterImpHeldStep, MetaIterImpSteps
from x_prep.meta_iterimp_owner import meta_iterimp_owner_v1, meta_iterimp_steps, meta_iterimp_nested_plan
from x_prep.meta_iterimp_run import MetaIterImpFitBox, MetaIterImpApplyBox, meta_iterimp_fit, meta_iterimp_transform
# lane seams (642): the META member's RFE fit (x_prep/seam_select_run.mojo's single form)
from core.seam_ids_w3 import SEAM_PREP_RFE_FIT
from x_prep.rfe_fit_words import RfeFitPlan, RfeFitResult
from x_prep.prep_select_run import rfe_fit_run


def _host_entry(which: Int) raises -> NativeDescriptorCall:
    """The host entries (every column)."""
    if which == PREP_ENTRY_XP_TRANSPORT_HOST:
        return x_prep_transport_host_v1
    if which == PREP_ENTRY_METRICS_PROGRAM_HOST:
        return metrics_program_host_v1
    if which == PREP_ENTRY_METRICS_R2_HOST:
        return metrics_r2_host_v1
    if which == PREP_ENTRY_METRICS_CLUSTER_HOST:
        return metrics_cluster_host_v1
    if which == PREP_ENTRY_SCORECARD_OPS_HOST:
        return scorecard_ops_host_v1
    if which == PREP_ENTRY_SCALER_NATIVE_HOST:
        return scaler_native_v1[ScalerHostKernels]
    if which == PREP_ENTRY_PREP_PROGRAM_HOST:
        return prep_program_v1[PrepProgramHostKernels]
    raise split_not_here("prep", "entry " + String(which) + " on this library's column")


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_prep.mojo) of this column: x_prep/seam_prep.mojo's single form, by number."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _host_entry(which)
    else:
        if which == PREP_ENTRY_XP_TRANSPORT_DEVICE:
            return x_prep_transport_device_v1
        if which == PREP_ENTRY_METRICS_PROGRAM_DEVICE:
            return metrics_program_device_v1
        if which == PREP_ENTRY_METRICS_R2_DEVICE:
            return metrics_r2_device_v1
        if which == PREP_ENTRY_METRICS_CLUSTER_DEVICE:
            return metrics_cluster_device_v1
        if which == PREP_ENTRY_SCORECARD_OPS_DEVICE:
            return scorecard_ops_device_v1
        if which == PREP_ENTRY_SCALER_NATIVE_DEVICE:
            return scaler_native_v1[ScalerDeviceKernels]
        if which == PREP_ENTRY_PREP_PROGRAM_DEVICE:
            return prep_program_v1[PrepProgramDeviceKernels]
        if which == PREP_ENTRY_PREP_MEMBER_STORE:
            return prep_member_store_v1
        return _host_entry(which)


def _scaler_direct(device: Int) raises -> Int:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if device != 0:
            raise split_not_here("prep", "the device scaler kernels on this library's column")
        return ScalerHostKernels.direct()
    else:
        if device != 0:
            return ScalerDeviceKernels.direct()
        return ScalerHostKernels.direct()


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    var seam = split_int(pp, np, 0)
    # audit2-seams (2026-12-09): the whole run first (502 per program run of a covariance function call: it was asked
    # after five others; the R^2 values 252 / 253 are gone: the front calls the R^2 entry it keeps), then the entry tables (once per entry per process: the front
    # keeps them, SplitPrepEntries), the Scaler word (per route) and the Scrublet publication (per construction)
    if seam == SEAM_PREP_CLS_RUN:
        # lane untangle2-map (502): one whole classifier program run, x_prep/seam_cls_run.mojo's single form's statements
        # (audit untangle2-map G: each pointer held in a `var` before its pointee is passed, `kept` as the `mut` word)
        var plan_at = MutPointer[ClsRunPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var program_at = MutPointer[ClsProgram, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var sources_at = MutPointer[List[ClsBorrowed], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        var kept_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
        var done_at = MutPointer[Optional[ClsBorrowedDone], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
        done_at[] = Optional[ClsBorrowedDone](cls_borrowed_run_body(plan_at[], program_at[], sources_at[],
                                                                    split_int(pp, np, 1), kept_at[]))
    elif seam == SEAM_PREP_ITERIMP_RUN:
        # lane seams (643): x_prep/seam_iterimp_run.mojo's single form, statement for statement, over the caller's
        # call, steps and two words (once per IterativeImputer fit or transform of a META state)
        var call_at = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        if split_int(pp, np, 1) == MEMBER_OP_FIT:
            var box = MutPointer[MetaIterImpFitBox, MutUntrackedOrigin](unsafe_from_address=call_at[].params)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = box[].gil
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = (
                1 if box[].has_member else 0)
            meta_iterimp_fit(call_at, box)
        else:
            var apply = MutPointer[MetaIterImpApplyBox, MutUntrackedOrigin](unsafe_from_address=call_at[].params)
            var held = MutPointer[List[IterImpHeldStep], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            meta_iterimp_transform(call_at, apply, held[], split_int(pp, np, 2) != 0)
    elif seam == SEAM_PREP_RFE_FIT:
        # lane seams (642): one RFE fit, x_prep/seam_select_run.mojo's single form over the caller's plan and result
        var plan_at = MutPointer[RfeFitPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        MutPointer[RfeFitResult, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = rfe_fit_run(
            plan_at[])
    elif seam == SEAM_PREP_ENTRY:
        split_put_result(result, prep_entry_address(_entry(split_int(pp, np, 1))))
    elif seam == SEAM_PREP_ITERIMP_OWNER:
        # lane seams (644): once per IterativeImputer construction
        split_put_result(result, prep_entry_address(meta_iterimp_owner_v1))
    elif seam == SEAM_META_ITERIMP_STEPS:
        # core/seam_verify.mojo (450; the meta unit's until lane seams): once per digest or attribute read of a fitted
        # IterativeImputer state
        MutPointer[MetaIterImpSteps, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            meta_iterimp_steps(split_int(pp, np, 1)))
    elif seam == SEAM_META_ITERIMP_NESTED_PLAN:
        # core/seam_verify.mojo (lane iterimp-save's seam; answered here since the merge with lane seams): once per
        # loaded IterativeImputer with step states
        MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            meta_iterimp_nested_plan(split_int(pp, np, 1)))
    elif seam == SEAM_PREP_SCALER_DIRECT:
        split_put_result(result, _scaler_direct(split_int(pp, np, 1)))
    elif seam == SEAM_PREP_SCRUBLET_PUBLISH:
        scrublet_ops_publish_column()
    elif seam == SEAM_PREP_STORE_PUBLISH:
        # lane w73-providers (core/seam_store.mojo's split form): this GPU column's resident store entry, on a store
        # table miss only (core/store_entry_table.mojo `xp_store_ref`)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("prep", "the resident device store on the CPU column")
        else:
            publish_store_transport_device()
    elif seam == SEAM_PREP_METRICS_STORE_PUBLISH:
        # lane w74-tables (core/seam_metrics_store.mojo's split form): this GPU column's metrics store entry, asked by
        # the SpectralClustering / UMAP GPU route rows while the table holds none (idempotent)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("prep", "the metrics device store on the CPU column")
        else:
            metrics_store_publish_column()
    else:
        raise split_not_here("prep", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first (per program run, score call); HELLO is once per process
        _seam(aa, na, pp, np, result)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_PREP, aa, na)
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        raise split_not_here("prep", "operation " + String(operation) + " (a stack unit routes no family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_prep_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert PREP_METRICS_OP_R2 == MR_R2, "core/seam_ids_prep.mojo PREP_METRICS_OP_R2 is not MR_R2"
    comptime assert PREP_METRICS_OP_R2_WEIGHTED == MR_R2_WEIGHTED, "PREP_METRICS_OP_R2_WEIGHTED is not MR_R2_WEIGHTED"
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
