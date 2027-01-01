# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A UNIT'S ANSWER TO THE TWO MODEL FILE SEAMS, ONE BODY (audit w1083a, 2026-12-28): the request's addresses and words
read (core/seam_ids_b.mojo's layouts), the unit's own save or load called, its answer moved into the caller's word.
Thirteen modules (`<family>/archive_unit_*.mojo`) each carried these reads as a copy of their own. Each now names its
functions and compares the seam itself (tools/ops/check_split_seams.py reads the comparison there). Inlined, and generic
over the function, so the call is the direct one it was. Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.seam_words import seam_word


@always_inline
def seam_archive_save_into[
    F: def(MemberPlan, MemberSchemaRecord, Int) raises -> List[NativeArchiveMember]
](ref save: F, aa: Int, na: Int, pp: Int, np: Int) raises:
    """SEAM_ARCHIVE_SAVE: addresses [plan, record, the members' list to fill] | ints [seam, state]."""
    var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
    var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
    MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
        save(plan[], record[], seam_word(pp, np, 1)))


@always_inline
def seam_archive_load_into[
    F: def(List[NativeArchiveDecoded], String, String, Int) raises -> ArchiveLoad
](ref load: F, aa: Int, na: Int, pp: Int, np: Int) raises:
    """SEAM_ARCHIVE_LOAD: addresses [members, tag, saved class, the load to fill] | ints [seam, schema index]."""
    var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
    var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
    var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
    MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
        load(members[], tag[], saved[], seam_word(pp, np, 1)))
