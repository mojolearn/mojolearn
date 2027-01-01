# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILES OF THE DECOMPOSITION MEMBERS (lane P3-S1 SAVE-LOAD; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6): SAVE
(a fitted C state -> the ONE writer Python's save calls, core/native_archive_writer.mojo) and LOAD (the ONE reader Python's
load calls, core/native_archive_reader.mojo -> core/archive_member_common.mojo `ArchiveLoad`) of mojolearn-pca-1 and
mojolearn-tsvd-1: PCA, TruncatedSVD (core/decomposition_member.mojo). The kernel members' files are
kernel_methods/archive_member_kernel.mojo. Imports layouts only, never a fit.

Once per save or load; nothing per row.
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_decomposition_plan, ARCHIVE_DECOMP_COMPONENTS, ARCHIVE_DECOMP_SINGULAR,
    ARCHIVE_DECOMP_MEAN, ARCHIVE_DECOMP_VARIANCE, ARCHIVE_DECOMP_RATIO,
)
from core.native_archive_writer import native_archive_pca_members, native_archive_tsvd_members
from core.native_archive_write import NativeArchiveMember, archive_string
from core.abi.abi_core import MemberPlan, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT
from core.archive_member_common import (
    ArchiveLoad, archive_block, archive_view_member, archive_named_value, archive_word, archive_is_fast, archive_f64_at,
    archive_fitted, archive_c_refusal, archive_c_ancestry, archive_saved_text, archive_block_of, archive_block_f64,
    archive_block_f32, archive_mode_of_plan, archive_value_int, archive_value_bool, archive_value_text,
)
from x_decomp.archive_code_spelling import archive_code_spelling


def _no_tables() -> List[List[String]]:
    return List[List[String]]()


def archive_param_spelling(record_index: Int, record: MemberSchemaRecord, name: String) raises -> String:
    """Parameter `name`'s text as the save writes it (`_typed_text`: the str field as held): the str given; an int
    code by its first spelling in the schema's table."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_INT:
        return archive_code_spelling(record_index, name, Int(value.integer))
    raise Error("ValueError: mojolearn " + record.name + ".save: " + name + " holds a value whose saved text the "
        + "format does not give")


# ---- PCA / TruncatedSVD (`mojolearn-pca-1` / `-tsvd-1`; bindings/archive_schema_native_door.mojo
# `_typed_save_decomposition`) ----
#
# The member: NEW words [5] whiten (PCA); blocks SCALARS float64 (PCA [noise_variance_, n_components_,
# n_features_in_, n_samples_]; TruncatedSVD [n_components_, n_features_in_]), FAMILY components float32 nc x nf,
# FAMILY + 1 mean (PCA) 1 x nf, FAMILY + 2 explained_variance_, + 3 explained_variance_ratio_, + 4 singular_values_,
# each float32 1 x nc.

comptime _DECOMP_COMPONENTS = MEMBER_BLOCK_FAMILY
comptime _DECOMP_MEAN = MEMBER_BLOCK_FAMILY + 1
comptime _DECOMP_VARIANCE = MEMBER_BLOCK_FAMILY + 2
comptime _DECOMP_RATIO = MEMBER_BLOCK_FAMILY + 3
comptime _DECOMP_SINGULAR = MEMBER_BLOCK_FAMILY + 4


def archive_save_decomposition(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                               pca: Bool) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var components = archive_block(plan, state, _DECOMP_COMPONENTS, est)
    var singular = archive_block(plan, state, _DECOMP_SINGULAR, est)
    var nc = components.rows
    var nf = components.cols
    var admitted = List[NativeArchiveMember]()
    if pca:
        var mean = archive_block(plan, state, _DECOMP_MEAN, est)
        var variance = archive_block(plan, state, _DECOMP_VARIANCE, est)
        var ratio = archive_block(plan, state, _DECOMP_RATIO, est)
        admitted.append(archive_view_member(String("components"), components, [nc, nf]))
        admitted.append(archive_view_member(String("explained_variance"), variance, [nc]))
        admitted.append(archive_view_member(String("explained_variance_ratio"), ratio, [nc]))
        admitted.append(archive_view_member(String("mean"), mean, [nf]))
        admitted.append(archive_view_member(String("singular_values"), singular, [nc]))
        admitted.append(archive_string(String("svd_solver"), archive_param_spelling(record.index, record,
                                                                                    String("svd_solver"))))
        var meta: List[Int] = [Int(archive_f64_at(scalars, 1, est)), Int(archive_f64_at(scalars, 2, est)),
                               Int(archive_f64_at(scalars, 3, est)), 1 if archive_word(record, 5) != 0.0 else 0]
        return native_archive_pca_members(admitted^, est, archive_is_fast(plan), archive_f64_at(scalars, 0, est), meta)
    admitted.append(archive_string(String("algorithm"), archive_param_spelling(record.index, record,
                                                                               String("algorithm"))))
    admitted.append(archive_view_member(String("components"), components, [nc, nf]))
    admitted.append(archive_view_member(String("singular_values"), singular, [nc]))
    var meta: List[Int] = [Int(archive_f64_at(scalars, 0, est)), Int(archive_f64_at(scalars, 1, est))]
    return native_archive_tsvd_members(admitted^, est, archive_is_fast(plan), meta)


def archive_load_decomposition(members: List[NativeArchiveDecoded], pca: Bool) raises -> ArchiveLoad:
    """PCA.load / TruncatedSVD.load through C. A TruncatedSVD file holds no explained_variance_ /
    explained_variance_ratio_ (Python's loaded model has neither): their blocks are zero placeholders and the two
    attributes are refused in Python's words after the load (ArchiveLoad.not_held)."""
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_decomposition_plan(members, False, 0, pca, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var nc = plan.ints[0]
    var nf = plan.ints[1]
    load.put(String("n_components"), archive_value_int(nc))
    if pca:
        load.put(String("whiten"), archive_value_bool(plan.ints[3] != 0))
        load.put(String("svd_solver"), archive_value_text(archive_saved_text(members, String("svd_solver"))))
        var scalars: List[Float64] = [plan.reals[0], Float64(nc), Float64(nf), Float64(plan.ints[2])]
        load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
        load.block(archive_block_of(_DECOMP_COMPONENTS, members[plan.blocks[ARCHIVE_DECOMP_COMPONENTS]], nc, nf))
        load.block(archive_block_of(_DECOMP_MEAN, members[plan.blocks[ARCHIVE_DECOMP_MEAN]], 1, nf))
        load.block(archive_block_of(_DECOMP_VARIANCE, members[plan.blocks[ARCHIVE_DECOMP_VARIANCE]], 1, nc))
        load.block(archive_block_of(_DECOMP_RATIO, members[plan.blocks[ARCHIVE_DECOMP_RATIO]], 1, nc))
        load.block(archive_block_of(_DECOMP_SINGULAR, members[plan.blocks[ARCHIVE_DECOMP_SINGULAR]], 1, nc))
        return load^
    load.put(String("algorithm"), archive_value_text(archive_saved_text(members, String("algorithm"))))
    var scalars: List[Float64] = [Float64(nc), Float64(nf)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_of(_DECOMP_COMPONENTS, members[plan.blocks[ARCHIVE_DECOMP_COMPONENTS]], nc, nf))
    # (lane AUDIT-P3-S1) the member's completion needs both variance blocks of the fitted size
    # (core/decomposition_member.mojo `_import` :1213-1216; the lane's EMPTY blocks were refused there): they are
    # imported as zero placeholders, which no transform reads, and the two attributes are refused after the load in
    # Python's words (TruncatedSVD.load sets neither: bindings/host_archive_native_door.mojo:186-189). No member
    # edit is needed (the lane's SHARED NEED 1 is withdrawn)
    var zeros = List[Float64](length=nc, fill=0.0)
    load.block(archive_block_f32(_DECOMP_VARIANCE, zeros, 1, nc))
    load.block(archive_block_f32(_DECOMP_RATIO, zeros, 1, nc))
    load.block(archive_block_of(_DECOMP_SINGULAR, members[plan.blocks[ARCHIVE_DECOMP_SINGULAR]], 1, nc))
    load.not_held(String("explained_variance_"))
    load.not_held(String("explained_variance_ratio_"))
    return load^
