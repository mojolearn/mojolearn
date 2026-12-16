# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROB UNIT'S MODEL FILES (lane split-wiring, 2026-12-09): the GaussianProcessRegressor and
GaussianProcessClassifier branches of core/archive_member_entry.mojo `_save_members` / `_load_of`, moved here unchanged
from kernel_methods/archive_unit_kernel.mojo. Round 3 moved Gp from the kernel unit to the prob unit
(capi/split/unit_prob.mojo), but its model file body stayed in the kernel unit's module: the split library's front
asked the prob unit for SEAM_ARCHIVE_SAVE and the prob unit had no answer ("seam 60 is not in the prob unit", 5 smoke
parts at 757f2efd87). Family code (the prob unit's); core/seam_family_map.mojo ARCHIVE_AT_PROB names it. Once per save
or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from gaussian_process.archive_member_gp import archive_save_gpr, archive_load_gpr, archive_save_gpc, archive_load_gpc


def archive_save_unit_prob(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "GaussianProcessRegressor":
        return archive_save_gpr(plan, record, state)  # lane lack-a2 (was refused: kernels are C values now)
    if name == "GaussianProcessClassifier":
        return archive_save_gpc(plan, record, state)  # lane lack-a2
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_prob(members: List[NativeArchiveDecoded], tag: String, saved: String,
                           index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-gp-1":
        if saved != "GaussianProcessRegressor":
            raise _not_held(saved, tag)
        return archive_load_gpr(members, saved)
    if tag == "mojolearn.gpc.v1":
        if saved != "GaussianProcessClassifier":
            raise _not_held(saved, tag)
        return archive_load_gpc(members, saved)
    raise Error(archive_pending(tag))


def archive_unit_prob_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The prob unit's answer to the front's model file seams (kernel_methods/archive_unit_kernel.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_prob(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_prob(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
