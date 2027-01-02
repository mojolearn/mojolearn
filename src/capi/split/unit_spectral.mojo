# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPECTRAL FAMILY UNIT of the split C library (lane w981, 2026-12-28: cut out of the cluster unit, whose host
compile took 231 s; capi/split/unit_cluster.mojo CUT ON 2026-12-28; core/split_unit.mojo): Spectral
(spectral/member_route_rows_spectral.mojo: its route word), with core/member_route_resolve.mojo's statements for it,
and the sparse.linalg function tables (lane w740: the Krylov solvers, and eigsh and svds on this unit's Lanczos and
LOBPCG). It answers three calls of other units into the same code: UMAP's spectral start (spectral/seam_umap_spectral.mojo),
one operation of the sparse.linalg entry for Ridge's named solvers (spectral/seam_sparse_linalg.mojo) and a Krylov solve of a matrix
known only by its product, for the nonlinear solves of finite elements (spectral/seam_called_solve.mojo). Exports
`mjunit_spectral_v1` only.

WHAT IT HOLDS. The spectral fit, assignment and preparation entries, the member, and the sparse solvers' entries: one
unit, because the tables' eigsh and svds, the member's embedding and UMAP's start run the same Lanczos and LOBPCG
bodies, so they are compiled once. The x_decomp table the row names is the linalg stack unit's, asked once per route.
So an edit of a clustering fit, a mixture, a density or a neighbors member does not rebuild this unit.

WHAT A CALL PAYS. Nothing new: a route and the route word are asked of this unit once per construction, as they were
asked of the cluster unit; the two seams are the calls they were, of another unit; the admission, model file and
schema seams are answered by modules this unit alone compiles (spectral/member_admit_spectral.mojo,
spectral/archive_unit_spectral.mojo: lane w1083), with fewer compares before them than the one root had. The k-means
steps of an assignment are the cluster unit's, asked once per route or once per fit (x_cluster/seam_spectral_assign.mojo,
cluster/kmeans_ivf_seam.mojo)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM,
    SPLIT_OP_FN_ROUTE, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_not_here, split_table_at,
)
from core.split_unit_names import SPLIT_UNIT_SPECTRAL
# this unit's function tables (lane w740's mojolearn.sparse.linalg.v1 and the block solvers' table of the one rows
# file) and their packed rows (core/function_schema_rows_spectral.mojo, generated)
from core.split_unit_fn import split_put_function_route
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_spectral import function_schema_rows_spectral
from spectral.function_rows_sparse_linalg import fn_sparse_linalg_route_serves, fn_sparse_linalg_route
# this unit's estimators' packed schema rows (core/member_schema_rows_spectral.mojo, generated), answered to
# SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_spectral import schema_rows_spectral
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from spectral.member_route_rows_spectral import (
    spectral_rows_serves, spectral_rows_refusal, spectral_rows_route, spectral_rows_words,
)
# lane untangle3 (untangle2-map-AUDIT I): UMAP's spectral start, once per UMAP fit's init (seams 602-605,
# spectral/seam_umap_spectral.mojo): the device solves in a GPU build, the host solves on every column
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_u3 import (
    SEAM_UMAP_SPECTRAL_COO, SEAM_UMAP_SPECTRAL_COO_REPORT, SEAM_UMAP_SPECTRAL_WHOLE_HOST, SEAM_UMAP_SPECTRAL_REPORT_HOST,
)
from spectral.impl.sparse.coo import CooGraph
from umap.spectral_components_math import SpectralInitReport
from spectral.umap_spectral_init import spectral_initialize_device_coo, spectral_initialize_device_coo_report
from spectral.host.umap_spectral_components_host import host_spectral_initialize_report, host_spectral_initialize_whole
# lane w768a: one operation of this unit's sparse.linalg entry for Ridge's named solvers (seam 610,
# spectral/seam_sparse_linalg.mojo)
from core.seam_ids_u3 import SEAM_SPARSE_LINALG
from core.native_call_output import NativeCallOutput
from core.native_descriptor_call import native_descriptor_call_spans
from spectral.sparse_linalg_fn_entry import sparse_linalg_fn_v1
# lane S12: a solve of a matrix known only by its product, for fem's nonlinear solves (seam 629, spectral/seam_called_solve.mojo)
from core.seam_ids_u3 import SEAM_CALLED_SOLVE
from spectral.called_run import called_solve
from spectral.called_words import CalledAsk
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from spectral.archive_unit_spectral import archive_unit_spectral_answer
from spectral.member_admit_spectral import member_admit_spectral_answer


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses; each family
    module answers its own seams (`*_answer`: True when the seam is its). The cluster root's order for these seams."""
    var seam = split_int(pp, np, 0)
    # the per-public-call admission answers first, then per save / load, per fit
    if member_admit_spectral_answer(seam, aa, na, pp, np):
        return
    if archive_unit_spectral_answer(seam, aa, na, pp, np):
        return
    # lane untangle3 (ids 604-605; core/seam_ids_u3.mojo's layouts): UMAP's host spectral start, once per fit's init,
    # after the per-call seams above; host code, so on every column
    if seam == SEAM_UMAP_SPECTRAL_WHOLE_HOST or seam == SEAM_UMAP_SPECTRAL_REPORT_HOST:
        var graph = MutPointer[CooGraph, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var seed_at = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        if seam == SEAM_UMAP_SPECTRAL_WHOLE_HOST:
            var embedding = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            embedding[] = host_spectral_initialize_whole(graph[], split_int(pp, np, 1), split_int(pp, np, 2),
                                                         seed_at[], split_int(pp, np, 3) != 0)
        else:
            var report = MutPointer[SpectralInitReport, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            report[] = host_spectral_initialize_report(graph[], split_int(pp, np, 1), seed_at[])
        return
    # lane w768a (id 610; core/seam_ids_u3.mojo's layout): one solve of a Ridge fit that names 'lsqr' or 'sparse_cg', on
    # this library's column
    if seam == SEAM_SPARSE_LINALG:
        var output = NativeCallOutput()
        var answer = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            answer = native_descriptor_call_spans(sparse_linalg_fn_v1[False], split_int(pp, np, 1),
                split_int(aa, na, 0), split_int(pp, np, 2), split_int(aa, na, 1), split_int(pp, np, 3),
                split_int(aa, na, 2), split_int(pp, np, 4), output)
        else:
            answer = native_descriptor_call_spans(sparse_linalg_fn_v1[True], split_int(pp, np, 1),
                split_int(aa, na, 0), split_int(pp, np, 2), split_int(aa, na, 1), split_int(pp, np, 3),
                split_int(aa, na, 2), split_int(pp, np, 4), output)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = answer
        return
    if seam == SEAM_CALLED_SOLVE:  # lane S12 (id 629): one linear solve of a nonlinear finite element solve, on this library's column
        ref ask = MutPointer[CalledAsk, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[]
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            called_solve[False](ask)
        else:
            called_solve[True](ask)
        return
    # THE COLUMN GUARD (capi/split/unit_nbr.mojo `_entry_code`): the device start launches device kernels, so it is
    # referenced only in a GPU build
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if seam == SEAM_UMAP_SPECTRAL_COO or seam == SEAM_UMAP_SPECTRAL_COO_REPORT:
            # lane untangle3 (ids 602-603): UMAP's device spectral start, once per fit's init. The caller's buffers are
            # handed on as retained handles (`.copy()`: the same allocation, as the caller's own `coo.rows.copy()`)
            var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            var rows = MutPointer[DeviceBuffer[DType.int32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            var cols = MutPointer[DeviceBuffer[DType.int32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
            var vals = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 3))
            var seed_at = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
            if seam == SEAM_UMAP_SPECTRAL_COO:
                var embedding = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))
                embedding[] = spectral_initialize_device_coo(
                    ctx[], split_int(pp, np, 1), split_int(pp, np, 2), rows[].copy(), cols[].copy(), vals[].copy(),
                    split_int(pp, np, 3), split_int(pp, np, 4), seed_at[], split_int(pp, np, 5) != 0,
                )
            else:
                var report = MutPointer[SpectralInitReport, MutUntrackedOrigin](
                    unsafe_from_address=split_int(aa, na, 5))
                report[] = spectral_initialize_device_coo_report(
                    ctx[], split_int(pp, np, 1), split_int(pp, np, 2), rows[].copy(), cols[].copy(), vals[].copy(),
                    split_int(pp, np, 3), split_int(pp, np, 4), seed_at[],
                )
            return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # lane w740: twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_spectral(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_spectral(split_int(pp, np, 1)), aa, na)
        return
    raise split_not_here("spectral", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    """This unit's function tables (lane w740), once per function per process."""
    var table = split_table_at(table_at)
    if fn_sparse_linalg_route_serves(table[]):
        split_put_function_route(route_at, fn_sparse_linalg_route(table[]))
    else:
        raise split_not_here("spectral", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first (per public call), before HELLO
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_SPECTRAL, aa, na)
        return
    if operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_sparse(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
        return
    var family = split_int(pp, np, 0)
    if not spectral_rows_serves(family):
        raise split_not_here("spectral", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), spectral_rows_refusal(family, split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), spectral_rows_route(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)  # no kind-dependent rule (core/member_route_resolve.mojo MEMBER_ROUTE_KIND_NONE)
    elif operation == SPLIT_OP_WORDS:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        spectral_rows_words(family, plan[], words[])
    else:
        raise split_not_here("spectral", "operation " + String(operation))


# lane w1110b: the derivative rules of sparse.linalg live with it (spectral/rule_rows_sparse.mojo) and are answered here and in
# the linalgfn unit, which holds its direct solves (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from spectral.rule_rows_sparse import rule_rows_sparse


# the experiment-define refusals of this unit's families (the front root asserts all): the cluster unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK


@export
def mjunit_spectral_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
