# SPDX-License-Identifier: Apache-2.0
"""THE DECOMPOSITION FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form
of capi/split/unit_neural.mojo): Pls, Decomposition, XDecomp, Manifold, Cholesky, Tsne (fam2e: the kind rule, the kind
word of Decomposition and XDecomp, the route words), and the linalg, fft / decomposition and graph / manifold function
tables (f3a, f3b, f7). core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them.
Exports `mjunit_decomposition_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_function_route, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_DECOMPOSITION
from core.member_route_rows_fam2e import (
    fam2e_route_serves, fam2e_route_refusal, fam2e_route_kind, fam2e_route_needs_kind, fam2e_route_words,
)
from core.function_rows_f3a import fn_f3a_route_serves, fn_f3a_route
from core.function_rows_f3b import fn_f3b_route_serves, fn_f3b_route
from core.function_rows_f7 import fn_f7_route_serves, fn_f7_route
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from core.split_unit import SPLIT_OP_SEAM
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_unit_decomposition import archive_save_unit_decomposition, archive_load_unit_decomposition


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = (
            archive_save_unit_decomposition(plan[], record[], split_int(pp, np, 1)))
    elif seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = (
            archive_load_unit_decomposition(members[], tag[], saved[], split_int(pp, np, 1)))
    else:
        raise split_not_here("decomposition", "seam " + String(seam))


@always_inline
def _fam2e_kind(kind: Int) -> Int:
    """core/member_route_resolve.mojo `_fam2e_kind`: MEMBER_ROUTE_KIND_ANY (-2) is kind 0's route."""
    return 0 if kind == -2 else kind


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_f3a_route_serves(table[]):
        split_put_function_route(route_at, fn_f3a_route(table[]))
    elif fn_f3b_route_serves(table[]):
        split_put_function_route(route_at, fn_f3b_route(table[]))
    elif fn_f7_route_serves(table[]):
        split_put_function_route(route_at, fn_f7_route(table[]))
    else:
        raise split_not_here("decomposition", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_DECOMPOSITION, aa, na)
        return
    if operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
        return
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
        return
    var family = split_int(pp, np, 0)
    if not fam2e_route_serves(family):
        raise split_not_here("decomposition", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), fam2e_route_refusal(family, _fam2e_kind(split_int(pp, np, 1)),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), fam2e_route_kind(family, _fam2e_kind(split_int(pp, np, 1)),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        # core/member_route_resolve.mojo `member_route_new_kind`: NEW word 0 of a kind-dependent family
        var params = split_int(pp, np, 1)
        var kind = -1
        if fam2e_route_needs_kind(family) and params != 0 and split_int(pp, np, 2) >= 1:
            kind = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])
        split_put_result(result, kind)
    elif operation == SPLIT_OP_WORDS:
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        fam2e_route_words(family, split_int(pp, np, 1), words[])
    else:
        raise split_not_here("decomposition", "operation " + String(operation))


@export
def mjunit_decomposition_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                            context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
