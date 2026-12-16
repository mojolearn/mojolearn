# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EMBEDDING LAYER'S MODEL FILE (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for Embedding (family NN_LAYER: the nnlayer unit), moved here unchanged
(core/archive_unit_linear.mojo's note). Family code. Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from embedding.archive_member_embedding import archive_save_embedding, archive_load_embedding  # lane nn-graph2


def _embedding_class(name: String) -> Bool:
    """A state made by Embedding or its named constructor (C56; core/archive_member_entry.mojo's same test)."""
    return name == "Embedding" or name == "Embedding.from_pretrained"


def archive_save_unit_nnlayer(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for Embedding."""
    var name = record.name.copy()
    if _embedding_class(name):
        return archive_save_embedding(plan, record, state)  # lane nn-graph2 (the one writer's members)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_nnlayer(members: List[NativeArchiveDecoded], tag: String, saved: String,
                              index: Int) raises -> ArchiveLoad:
    """`_load_of` for embedding-1."""
    if tag == "mojolearn-embedding-1":
        # lane nn-graph2: the reader checks the saving class (an Embedding subclass's file names its class)
        return archive_load_embedding(members)
    raise Error(archive_pending(tag))


def archive_unit_nnlayer_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The nnlayer unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_nnlayer(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_nnlayer(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
