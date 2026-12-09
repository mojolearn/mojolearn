# SPDX-License-Identifier: Apache-2.0
"""THE CLUSTER / NEIGHBORS FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the
form of capi/split/unit_neural.mojo): Neighbors, XNeighbors, XCluster, Mixture, Density, Hdbscan, Hierarchy, Spectral
(fam2d: their kind rule, kind word and route words), with core/member_route_resolve.mojo's statements for them.
Exports `mjunit_cluster_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_CLUSTER
from core.member_route_rows_fam2d import (
    fam2d_route_serves, fam2d_route_refusal, fam2d_route, fam2d_new_kind, fam2d_route_words,
)
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from core.split_unit import SPLIT_OP_SEAM
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_unit_cluster import archive_save_unit_cluster, archive_load_unit_cluster


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = (
            archive_save_unit_cluster(plan[], record[], split_int(pp, np, 1)))
    elif seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = (
            archive_load_unit_cluster(members[], tag[], saved[], split_int(pp, np, 1)))
    else:
        raise split_not_here("cluster", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_CLUSTER, aa, na)
        return
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
        return
    var family = split_int(pp, np, 0)
    if not fam2d_route_serves(family):
        raise split_not_here("cluster", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), fam2d_route_refusal(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), fam2d_route(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, fam2d_new_kind(family, split_int(pp, np, 1), split_int(pp, np, 2)))
    elif operation == SPLIT_OP_WORDS:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        fam2d_route_words(family, split_int(pp, np, 1), plan[], words[])
    else:
        raise split_not_here("cluster", "operation " + String(operation))


@export
def mjunit_cluster_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
