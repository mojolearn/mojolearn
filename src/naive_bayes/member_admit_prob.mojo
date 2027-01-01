# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROB UNIT'S HOST ADMISSION (lane split-wiring, 2026-12-09): the NaiveBayes / Discriminant branches of
core/member_host_surface.mojo's admission (empty X, the value part, NaiveBayes' weights), moved here unchanged from
kernel_methods/member_admit_kernel.mojo. Round 3 moved NaiveBayes and Discriminant from the kernel unit to the prob unit
(capi/split/unit_prob.mojo), but their admission stayed in the kernel unit's module: the split library's front asked the
prob unit for SEAM_ADMIT_SHAPE and the prob unit had no answer ("seam 62 is not in the prob unit", 159 smoke parts at
757f2efd87). Family code (the prob unit's); core/seam_family_map.mojo ADMIT_AT_PROB names it. Once per public call."""
from core.abi.abi_core import MemberMatrix
from core.member_families import MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT
from x_prep.classify_xprep_admit import xprep_classify_admit_x, xprep_classify_host_admit, naive_bayes_admit_weights
from core.seam_admit_answers import seam_admit_shape_with, seam_admit_value_with, seam_admit_weights_with
from core.seam_ids_b import SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_WEIGHTS


def prob_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """`member_host_admit_shape`: NaiveBayes / Discriminant's empty-X words. True: the family's rule ran."""
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        xprep_classify_admit_x(x)
        return True
    return False


def prob_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                     weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit`: NaiveBayes / Discriminant's value part."""
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        xprep_classify_host_admit(family, kind, operation, x, y, classes, est)


def prob_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """`member_host_admit_weights`: NaiveBayes."""
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        naive_bayes_admit_weights(weights, rows)


def member_admit_prob_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The prob unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts; the form of
    kernel_methods/member_admit_kernel.mojo `member_admit_kernel_answer`)."""
    if seam == SEAM_ADMIT_SHAPE:
        seam_admit_shape_with(prob_admit_shape, aa, na, pp, np)
        return True
    if seam == SEAM_ADMIT_VALUE:
        seam_admit_value_with(prob_admit_value, aa, na, pp, np)
        return True
    if seam == SEAM_ADMIT_WEIGHTS:
        seam_admit_weights_with(prob_admit_weights, aa, na, pp, np)
        return True
    return False
