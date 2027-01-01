# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECOMPOSITION UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of
core/archive_member_entry.mojo `_save_members` / `_load_of` for Cholesky, PCA, TruncatedSVD and UMAP, moved here
unchanged, in their order (core/archive_unit_linear.mojo's note). Family code (the decomposition unit's). Once per save
or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_archive_answers import seam_archive_save_into, seam_archive_load_into
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from cholesky.archive_member_cholesky import archive_save_cholesky, archive_load_cholesky
from x_decomp.archive_member_decomp import archive_save_decomposition, archive_load_decomposition
from umap.archive_member_manifold import archive_save_umap, archive_load_umap


def archive_save_unit_decomposition(plan: MemberPlan, record: MemberSchemaRecord,
                                    state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "Cholesky":
        return archive_save_cholesky(plan, record, state)
    if name == "PCA" or name == "TruncatedSVD":
        return archive_save_decomposition(plan, record, state, name == "PCA")
    if name == "UMAP":
        return archive_save_umap(plan, record, state)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_decomposition(members: List[NativeArchiveDecoded], tag: String, saved: String,
                                    index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-cholesky-1":
        return archive_load_cholesky(members)
    if tag == "mojolearn-pca-1" or tag == "mojolearn-tsvd-1":
        var pca = tag == "mojolearn-pca-1"
        if saved != (String("PCA") if pca else String("TruncatedSVD")):
            raise _not_held(saved, tag)
        return archive_load_decomposition(members, pca)
    if tag == "mojolearn-umap-2":
        if saved != "UMAP":
            raise _not_held(saved, tag)
        return archive_load_umap(members, index)
    raise Error(archive_pending(tag))


def archive_unit_decomposition_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The decomposition unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        seam_archive_save_into(archive_save_unit_decomposition, aa, na, pp, np)
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        seam_archive_load_into(archive_load_unit_decomposition, aa, na, pp, np)
        return True
    return False
