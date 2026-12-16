# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LinearSVC / LinearSVR on the schema path (lane fam1-a, 2026-12-06): the member's NEW words (core/linear_svm_member.mojo,
11 words, then LinearSVC's class-weight tail) from the words core/schema/linear_svm.json packs. Python-free.

The schema packs every value the door reads directly into its member word ([1] fit_intercept, [2] max_iter, [3]
linesearch_max_iter, [4] lbfgs_memory, [6] the loss code, [9] tol, [10] epsilon; [0] the kind and [5]
penalty_normalized are fixed) and three RAW words past them: [11] C, [12] the penalty code (1 'l1', 2 'l2'), [13]
LinearSVC's class_weight code (0 None, 1 'balanced'). `linear_svm_schema_finish` makes the words the door makes from
them (bindings/svc_linear_boundary_unpack.mojo:109 `_linear_strengths_values`: 1/C on the chosen penalty, the other
0; bindings/member_linear_svm_boundary_door.mojo:142 the 'balanced' tail), then drops the raw words. Once per
construction (a few words); never on a fit or a predict.
"""
from core.member_class_weight import member_cw_balanced_words

comptime LINEAR_SVM_SCHEMA_WORDS = 11      # core/linear_svm_member.mojo LINEAR_SVM_MEMBER_PARAMS
comptime LINEAR_SVM_SCHEMA_C = 11          # raw: C
comptime LINEAR_SVM_SCHEMA_PENALTY = 12    # raw: 1 'l1', 2 'l2'
comptime LINEAR_SVM_SCHEMA_WEIGHTING = 13  # raw (LinearSVC): 0 None, 1 'balanced'
comptime _PENALTY_L1 = 1.0


def linear_svm_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """[7] l1 and [8] l2 strength from C and the penalty (1/C in binary64 on the chosen one, as the door's
    `1.0 / float(C)`), the raw words dropped, then LinearSVC's 'balanced' tail (core/member_class_weight.mojo)."""
    if len(words) <= LINEAR_SVM_SCHEMA_PENALTY:
        raise Error("RuntimeError: mojolearn core: the LinearSVM schema words hold " + String(len(words))
            + " words, fewer than its raw C and penalty words")
    var inverse = 1.0 / words[LINEAR_SVM_SCHEMA_C]
    var l1 = words[LINEAR_SVM_SCHEMA_PENALTY] == _PENALTY_L1
    words[7] = inverse if l1 else 0.0
    words[8] = 0.0 if l1 else inverse
    var balanced = kind == 0 and len(words) > LINEAR_SVM_SCHEMA_WEIGHTING and words[LINEAR_SVM_SCHEMA_WEIGHTING] == 1.0
    while len(words) > LINEAR_SVM_SCHEMA_WORDS:  # small-loop(the two or three raw words)
        _ = words.pop()
    if balanced:
        member_cw_balanced_words(words)
