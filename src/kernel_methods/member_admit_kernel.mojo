# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of core/member_host_surface.mojo's
admission for KernelSvm / KernelRidge (X's host scan and the fingerprint fit; their weights), moved here unchanged
(core/member_admit_linear.mojo's note). Family code (the kernel unit's). Once per public call.

Lane split-wiring (2026-12-09): the NaiveBayes / Discriminant branches (empty X, the value part, NaiveBayes' weights)
moved unchanged to naive_bayes/member_admit_prob.mojo, the module of the prob unit that holds those families since
round 3; with them went `kernel_admit_shape` (its only rule was theirs: KernelSvm / KernelRidge have no X-shape rule of
their own, the caller asks none) and this module's SEAM_ADMIT_SHAPE answer."""
from core.member_abi import MemberMatrix, MEMBER_OP_FIT
from core.member_families import MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_KERNEL_APPROX
from core.ignored_y_admit import ignored_y_check  # lane w6-core: Nystroem / RBFSampler's ignored y
from kernel_methods.kernel_family_admit import (
    kernel_family_host_admit_x, kernel_family_admit_weights, kernel_svm_fp_admit_shape, kernel_svm_fp_admit_fit,
)
from core.member_abi import MemberPlan
from core.seam_ids_b import SEAM_KSVM_FP_SHAPE, SEAM_KSVM_FP_FIT
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_VALUE, SEAM_ADMIT_WEIGHTS

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]


def kernel_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                       weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit`: KernelSvm / KernelRidge's X (the caller skips a KernelSvm query whose X is deferred)."""
    if family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE:
        # `x_deferred` passed on: a fingerprint fit (audit-p3-m-svm SN2') skips X's float32 scan; a KernelSvm FIT is
        # never deferred otherwise (`member_host_x_deferred` answers False for it)
        kernel_family_host_admit_x(family, kind, operation, x, y, classes, est, x_deferred)
        return
    if family == MEMBER_FAMILY_KERNEL_APPROX:
        # lane w6-core (nf-pb left, parity_b_neighbors test_kernel_features_check_ignored_y): Nystroem / RBFSampler's
        # fit(X, y) and fit_transform(X, y) check the y scikit-learn ignores, as the old package did, with the manifold
        # kinds' one body (core/ignored_y_admit.mojo); a fit without y pays two compares
        if operation == MEMBER_OP_FIT and y.supplied():
            ignored_y_check(x.rows, y, est)


def kernel_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """`member_host_admit_weights`: KernelSvm / KernelRidge."""
    if family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE:
        kernel_family_admit_weights(weights)


def member_admit_kernel_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The kernel unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_VALUE:
        kernel_admit_value(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 5),
            _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)
        return True
    if seam == SEAM_ADMIT_WEIGHTS:
        kernel_admit_weights(seam_word(pp, np, 1), seam_word(pp, np, 2),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], seam_word(pp, np, 3))
        return True
    if seam == SEAM_KSVM_FP_SHAPE:
        kernel_svm_fp_admit_shape(_MMP(unsafe_from_address=seam_word(aa, na, 0))[],
            _SP(unsafe_from_address=seam_word(aa, na, 1))[])
        return True
    if seam == SEAM_KSVM_FP_FIT:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var settings = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 4))[] = kernel_svm_fp_admit_fit(
            plan[], settings[], _MMP(unsafe_from_address=seam_word(aa, na, 2))[],
            _SP(unsafe_from_address=seam_word(aa, na, 3))[])
        return True
    return False
