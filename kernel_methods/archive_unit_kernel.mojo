# SPDX-License-Identifier: Apache-2.0
"""THE KERNEL UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for KernelRidge, Nystroem, RBFSampler, SVC, SVR, GaussianProcessRegressor and
GaussianProcessClassifier, moved here unchanged, in their order (core/archive_unit_linear.mojo's note). Family code
(the kernel unit's). Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from x_decomp.archive_member_decomp import (
    archive_save_kernel_ridge, archive_load_kernel_ridge, archive_save_kernel_approx, archive_load_kernel_approx,
)
from svm.archive_member_svm import archive_save_svc, archive_save_svr, archive_load_svm
from gaussian_process.archive_member_gp import archive_save_gpr, archive_load_gpr, archive_save_gpc, archive_load_gpc


def archive_save_unit_kernel(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "KernelRidge":
        return archive_save_kernel_ridge(plan, record, state)
    if name == "Nystroem" or name == "RBFSampler":
        return archive_save_kernel_approx(plan, record, state, name == "Nystroem")
    if name == "SVC":
        return archive_save_svc(plan, record, state)
    if name == "SVR":
        return archive_save_svr(plan, record, state)
    if name == "GaussianProcessRegressor":
        return archive_save_gpr(plan, record, state)  # lane lack-a2 (was refused: kernels are C values now)
    if name == "GaussianProcessClassifier":
        return archive_save_gpc(plan, record, state)  # lane lack-a2
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_kernel(members: List[NativeArchiveDecoded], tag: String, saved: String,
                             index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-kernel-ridge-1":
        if saved != "KernelRidge":
            raise _not_held(saved, tag)
        return archive_load_kernel_ridge(members, index)
    if tag == "mojolearn-nystroem-1" or tag == "mojolearn-rbf-sampler-1":
        var nystroem = tag == "mojolearn-nystroem-1"
        if saved != (String("Nystroem") if nystroem else String("RBFSampler")):
            raise _not_held(saved, tag)
        return archive_load_kernel_approx(members, index, nystroem)
    if tag == "mojolearn-svc-1":
        if saved != "SVC":
            raise _not_held(saved, tag)
        return archive_load_svm(members, index, True)
    if tag == "mojolearn-svr-1":
        if saved != "SVR":
            raise _not_held(saved, tag)
        return archive_load_svm(members, index, False)
    if tag == "mojolearn-gp-1":
        if saved != "GaussianProcessRegressor":
            raise _not_held(saved, tag)
        return archive_load_gpr(members, saved)
    if tag == "mojolearn.gpc.v1":
        if saved != "GaussianProcessClassifier":
            raise _not_held(saved, tag)
        return archive_load_gpc(members, saved)
    raise Error(archive_pending(tag))


def archive_unit_kernel_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The kernel unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_kernel(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_kernel(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
