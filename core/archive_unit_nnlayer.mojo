# SPDX-License-Identifier: Apache-2.0
"""THE EMBEDDING LAYER'S MODEL FILE (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for Embedding (family NN_LAYER: the nnlayer unit), moved here unchanged
(core/archive_unit_linear.mojo's note). Family code. Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending
from core.archive_member_embedding import archive_save_embedding, archive_load_embedding  # lane nn-graph2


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
