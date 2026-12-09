# SPDX-License-Identifier: Apache-2.0
"""THE SCHEMA TABLE'S CALLS INTO THE FAMILIES' ESTIMATOR FINISHES (lane untangle-front, 2026-12-09; the form of
core/seam_lm_finish.mojo and core/seam_dart.mojo): core/schema/{gp_kernels,gp,linear_svm,logistic,sgd,xlinear,tree}.json
name these entries as their "finish", so the generated core/member_schema_table.mojo `schema_finish` imports no family
module. In the single library each is the direct call, inlined (@always_inline: the same module edge the table had
before, no call added). A split build stages capi/split/front/core/seam_schema_finish.mojo over this file: the same
names through the unit of the estimator's family (core/split_unit.mojo SPLIT_OP_SEAM; ids core/seam_ids_front.mojo;
each unit answers with the direct call). Once per construction / set_params of such an estimator; never on a fit's,
a call's or a row's path.

The names are `seam_<family directory>_<finish>`, so the generator's sorted order of the finish references (their codes,
tools/ops/gen_member_schema.py `finish_refs`) keeps these seven in the order they had: codes 2-8 (were 3-9), the byte-LM
finish stays 1 and the DART finish (core/trees_dart_words.mojo, sorted after this module) becomes 9 (was 2). A finish
code is a construction-time dispatch word only: no state, file or reference holds it."""
from gaussian_process.gp_schema import gp_kernel_schema_finish, gp_schema_finish
from glm.linear_svm_schema import linear_svm_schema_finish
from glm.logistic_schema import logistic_schema_finish
from x_linear.sgd_schema import sgd_schema_finish
from x_linear.xlinear_schema import xlinear_schema_finish
from xtrees.tree_schema import tree_schema_finish


@always_inline
def seam_gaussian_process_gp_kernel_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """gaussian_process/gp_schema.mojo `gp_kernel_schema_finish`."""
    gp_kernel_schema_finish(kind, words)


@always_inline
def seam_gaussian_process_gp_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """gaussian_process/gp_schema.mojo `gp_schema_finish`."""
    gp_schema_finish(kind, words)


@always_inline
def seam_glm_linear_svm_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """glm/linear_svm_schema.mojo `linear_svm_schema_finish`."""
    linear_svm_schema_finish(kind, words)


@always_inline
def seam_glm_logistic_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """glm/logistic_schema.mojo `logistic_schema_finish`."""
    logistic_schema_finish(kind, words)


@always_inline
def seam_x_linear_sgd_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """x_linear/sgd_schema.mojo `sgd_schema_finish`."""
    sgd_schema_finish(kind, words)


@always_inline
def seam_x_linear_xlinear_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """x_linear/xlinear_schema.mojo `xlinear_schema_finish`."""
    xlinear_schema_finish(kind, words)


@always_inline
def seam_xtrees_tree_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """xtrees/tree_schema.mojo `tree_schema_finish`."""
    tree_schema_finish(kind, words)
