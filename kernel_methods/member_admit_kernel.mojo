# SPDX-License-Identifier: Apache-2.0
"""THE KERNEL UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of core/member_host_surface.mojo's
admission for KernelSvm / KernelRidge (X's host scan and the fingerprint fit; their weights) and NaiveBayes /
Discriminant (empty X, the value part, NaiveBayes' weights), moved here unchanged (core/member_admit_linear.mojo's
note). Family code (the kernel unit's). Once per public call."""
from core.member_abi import MemberMatrix
from core.member_families import (
    MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT,
)
from kernel_methods.kernel_family_admit import (
    kernel_family_host_admit_x, kernel_family_admit_weights, kernel_svm_fp_admit_shape, kernel_svm_fp_admit_fit,
)
from core.member_abi import MemberPlan
from core.seam_ids_b import SEAM_KSVM_FP_SHAPE, SEAM_KSVM_FP_FIT
from x_prep.classify_xprep_admit import xprep_classify_admit_x, xprep_classify_host_admit, naive_bayes_admit_weights
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_WEIGHTS

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]


def kernel_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """`member_host_admit_shape`: NaiveBayes / Discriminant's empty-X words. True: the family's rule ran."""
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        xprep_classify_admit_x(x)
        return True
    return False


def kernel_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                       weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit`: KernelSvm / KernelRidge's X (the caller skips a KernelSvm query whose X is deferred),
    NaiveBayes / Discriminant's value part."""
    if family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE:
        # `x_deferred` passed on: a fingerprint fit (audit-p3-m-svm SN2') skips X's float32 scan; a KernelSvm FIT is
        # never deferred otherwise (`member_host_x_deferred` answers False for it)
        kernel_family_host_admit_x(family, kind, operation, x, y, classes, est, x_deferred)
        return
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        xprep_classify_host_admit(family, kind, operation, x, y, classes, est)


def kernel_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """`member_host_admit_weights`: KernelSvm / KernelRidge, NaiveBayes."""
    if family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE:
        kernel_family_admit_weights(weights)
        return
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        naive_bayes_admit_weights(weights, rows)


def member_admit_kernel_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The kernel unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_SHAPE:
        var ran = kernel_admit_shape(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = 1 if ran else 0
        return True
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
