# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR FAMILY UNIT of the split C library (lane split-build round 3, 2026-12-08: the classical unit split by rows
file after the box measured it over 14 GiB before code generation; core/split_unit.mojo; the form of
capi/split/unit_neural.mojo): Scaler, Linear (core/member_route_rows_own.mojo) and Logistic, XLinear, Sgd, Cd,
LinearSvm (fam2a), with core/member_route_resolve.mojo's statements for them (KMeans' row and its model-file branches
are unit cluster's since lane untangle2-map, O4: cluster/member_route_rows_kmeans.mojo, cluster/archive_unit_cluster.mojo).
Exports `mjunit_linear_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_with_kind,
    split_library_refusal, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_LINEAR
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_linear.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_linear import schema_rows_linear
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_linear import verify_linear_answer
from core.split_unit import SPLIT_OP_SEAM
from glm.archive_unit_linear import archive_unit_linear_answer
from glm.member_admit_linear import member_admit_linear_answer
from glm.front_seam_answer import front_seam_linear_answer  # lane untangle-front: the schema finishes (ids 432-435)
from glm.member_route_rows_own import own_route_serves, own_route_row
from glm.member_route_rows_fam2a import fam2a_route_serves, fam2a_route
# lane untangle3 (O9 of untangle2-meta, id 544): the causal family's device nuisances' decision, asked once per fitted
# nuisance model (glm/seam_qn_scores.mojo), filled here into the weight buffer the caller made (GPU builds only)
from max.gpu.host import DeviceBuffer, DeviceContext
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_meta import SEAM_QN_SCORES_RESIDENT
from glm.qn_infer import qn_scores_into


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if fam2a_route_serves(family):
        return split_with_kind(fam2a_route(family, device, mode, vendor), kind)
    if own_route_serves(family):
        # core/member_route_resolve.mojo `_own_route`: the library's rules, then the row
        var refusal = split_library_refusal(device, mode, vendor)
        if refusal.byte_length() > 0:
            raise Error(refusal)
        return split_with_kind(own_route_row(family, device, mode, vendor), kind)
    raise split_not_here("linear", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        # the front's archive and admission calls (split-seams-b: core/seam_archive.mojo, core/seam_admit.mojo)
        var seam = split_int(pp, np, 0)
        # audit2-seams (2026-12-09): the per-public-call admission (62, 63, 66) before the archive (per save / load)
        if member_admit_linear_answer(seam, aa, na, pp, np):
            return
        if archive_unit_linear_answer(seam, aa, na, pp, np):
            return
        if front_seam_linear_answer(seam, aa, na, pp, np):  # lane untangle-front: core/seam_schema_finish.mojo
            return
        # lane untangle3 (O9, id 544; core/seam_ids_meta.mojo's layout): after the per-call seams above. THE COLUMN
        # GUARD (capi/split/unit_cluster.mojo's 545): the decision launches device kernels, so it is referenced only in
        # a GPU build, as its callers (causal/device.mojo, causal/device_dr.mojo) are reached only there
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if seam == SEAM_QN_SCORES_RESIDENT:
                var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
                var x = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                    unsafe_from_address=split_int(aa, na, 1))
                var coef = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
                var scores = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                    unsafe_from_address=split_int(aa, na, 3))
                var w = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                    unsafe_from_address=split_int(aa, na, 4))
                qn_scores_into(ctx[], x[], coef, scores[], split_int(pp, np, 1), split_int(pp, np, 2),
                               split_int(pp, np, 3) != 0, split_int(pp, np, 4), w[])
                return
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_linear(split_int(pp, np, 1)), aa, na)
            return
        raise split_not_here("linear", "seam " + String(seam))
    if operation == SPLIT_OP_VERIFY:
        verify_linear_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_linear.mojo)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LINEAR, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # no family here has a rule of its own
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        raise split_not_here("linear", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK


@export
def mjunit_linear_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
