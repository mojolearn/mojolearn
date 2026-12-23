# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL FAMILIES' WORDS THE SHARED DOOR READS (lane split-seams-b, 2026-12-08): KernelRidge's FIT flag
(`kernel_family_fit_flags`, KERNEL_RIDGE_Y_TESTED), KernelSvm's fingerprint kernel codes and test
(`kernel_svm_fingerprint`), and KernelSvm's family-local KERNEL_SVM_FP_ADMITTED, moved here from
core/kernel_family_admit.mojo so that core/member_host_door.mojo compiles none of the kernel family's admission (its
fingerprint checks go through core/seam_admit.mojo). core/kernel_family_admit.mojo imports them back. Compares only."""
from core.member_families import MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE

#: `call.flags` of a KernelRidge MEMBER_OP_FIT, family-local (read only by kernel_methods/kernel_ridge_member.mojo
#: `_fit`; core/member_abi.mojo's family-local note gives 2^57 as the next free bit): y was tested finite by
#: `kernel_ridge_admit_fit` in the door's words, so the member does not scan y a second time (lane afam1-b: ONE
#: pass over y on the C path). 0 (the default, every existing caller): the member tests y itself, in its own words.
comptime KERNEL_RIDGE_Y_TESTED = 72057594037927936  # 2^56, family-local (2^57 is a reserved shared value: tools/ops/check_hand_numbers.py)

#: `call.flags` of a KernelSvm MEMBER_OP_FIT, family-local (read only by svm/kernel_svm_member.mojo `_fit`, and only
#: from a caller that is not the public adapter): the C fit's MinMax counts were checked by `kernel_svm_fp_admit_fit`
#: in the door's place and words, so the member makes the Gram matrix without checking them again (one pass, as the
#: Python door's KSVM_FIT_FP_ADMITTED). The same bit as KernelRidge's KERNEL_RIDGE_Y_TESTED, of another family.
comptime KERNEL_SVM_FP_ADMITTED = 72057594037927936  # 2^56, family-local (lane audit-p3-m-svm)

#: NEW word 1's fingerprint kernel codes (svm/kernel_svm_member.mojo KSVM_KERNEL_TANIMOTO / KSVM_KERNEL_MINMAX;
#: core/schema/kernel_svm.json "tanimoto": 5, "minmax": 6), restated here so this admission imports no member.
comptime KERNEL_SVM_FP_TANIMOTO_CODE = 5
comptime KERNEL_SVM_FP_MINMAX_CODE = 6


def kernel_svm_classifier_class(name: String) -> Bool:
    """The classifier classes of KernelSvm (kinds 0 and 2 of svm/kernel_svm_member.mojo): the one list the model file's
    tag, its unit and the several-devices door read."""
    return name == "SVC" or name == "NuSVC"


def kernel_svm_regressor_class(name: String) -> Bool:
    """The regressor classes of KernelSvm (kinds 1 and 3)."""
    return name == "SVR" or name == "NuSVR"


def kernel_family_fit_flags(family: Int) -> Int:
    """The family-local FIT flags the C door ORs into the FIT call after `kernel_family_host_admit` ran for that
    fit (core/member_host_door.mojo `_fit_steps`, the wiring lane's one line): KernelRidge's KERNEL_RIDGE_Y_TESTED
    (its y was scanned here). 0 for every other family. One compare per fit."""
    if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return KERNEL_RIDGE_Y_TESTED
    return 0


def kernel_svm_fingerprint(family: Int, settings: List[Float64]) -> Bool:
    """Whether a state's NEW words (`settings`, the record's: empty for a state not made by name) name a fingerprint
    kernel of KernelSvm (lane M-SVM): X is then fingerprint rows, admitted as the Python door admits them
    (`kernel_svm_fp_admit_shape`; the MinMax counts by the member's `fp_pairs_run`), never scanned as float32
    features. Two compares per public call of a KernelSvm state; one for any other family. (Lane split-seams-b:
    core/kernel_family_admit.mojo `kernel_svm_fp_metric(family, settings) >= 0`, read on the codes it maps: both
    metrics it answers are >= 0, so the answer is the same without naming x_neighbors' metric words.)"""
    if family != MEMBER_FAMILY_KERNEL_SVM or len(settings) < 2:
        return False
    var code = Int(settings[1])
    return code == KERNEL_SVM_FP_TANIMOTO_CODE or code == KERNEL_SVM_FP_MINMAX_CODE
