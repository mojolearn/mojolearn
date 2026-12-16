# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_schema_finish.mojo IN A SPLIT BUILD (lane untangle-front, 2026-12-09; staged over it by
tools/ops/capi_split.py): the same names, each through the entry of the unit that holds the estimator's family
(core/split_unit.mojo SPLIT_OP_SEAM; ids core/seam_ids_front.mojo; the unit answers with the direct call:
gaussian_process/front_seam_answer.mojo, glm/front_seam_answer.mojo, xtrees/front_seam_answer.mojo). Once per
construction / set_params of such an estimator. Imports no family module."""
from core.member_families import (
    MEMBER_FAMILY_GP, MEMBER_FAMILY_LINEAR_SVM, MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_SGD, MEMBER_FAMILY_XLINEAR,
    MEMBER_FAMILY_TREE,
)
from core.split_unit import split_unit_seam
from core.split_unit_map_families import split_unit_of_family
from core.seam_ids_front import (
    SEAM_FINISH_GP_KERNEL, SEAM_FINISH_GP, SEAM_FINISH_LINEAR_SVM, SEAM_FINISH_LOGISTIC, SEAM_FINISH_SGD,
    SEAM_FINISH_XLINEAR, SEAM_FINISH_TREE,
)


def _finish(family: Int, seam: Int, kind: Int, mut words: List[Float64]) raises:
    """One finish through the family's unit: addresses [words], ints [seam, kind]."""
    var addresses: List[Int] = [Int(UnsafePointer(to=words))]
    var ints: List[Int] = [kind]
    _ = split_unit_seam(split_unit_of_family(family), seam, addresses, ints^)
    _ = words


def seam_gaussian_process_gp_kernel_schema_finish(kind: Int, mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_GP, SEAM_FINISH_GP_KERNEL, kind, words)


def seam_gaussian_process_gp_schema_finish(kind: Int, mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_GP, SEAM_FINISH_GP, kind, words)


def seam_glm_linear_svm_schema_finish(kind: Int, mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_LINEAR_SVM, SEAM_FINISH_LINEAR_SVM, kind, words)


def seam_glm_logistic_schema_finish(kind: Int, mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_LOGISTIC, SEAM_FINISH_LOGISTIC, kind, words)


def seam_x_linear_sgd_schema_finish(kind: Int, mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_SGD, SEAM_FINISH_SGD, kind, words)


def seam_x_linear_xlinear_schema_finish(kind: Int, mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_XLINEAR, SEAM_FINISH_XLINEAR, kind, words)


def seam_xtrees_tree_schema_finish(kind: Int, mut words: List[Float64]) raises:
    _finish(MEMBER_FAMILY_TREE, SEAM_FINISH_TREE, kind, words)
