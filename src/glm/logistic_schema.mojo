# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LogisticRegression (kind 0) and QNRegressor (kind 1) on the schema path (lane fam1-a, 2026-12-06): the member's
NEW words (glm/logistic_member.mojo, 10 words then the class-weight tail; core/qn_regressor_member.mojo, 11 words)
from the words core/schema/logistic.json packs. Python-free.

LogisticRegression: the schema packs [1] fit_intercept, [4] max_iter, [5] linesearch_max_iter, [8] tol ([0] the kind,
[6] lbfgs_memory 5 and [7] penalty_normalized 1 are the class constants) and four RAW words: [10] C, [11] the penalty
code (core/logistic_config.mojo LOGISTIC_*: 0 None, 1 'l1', 2 'l2', 3 'elasticnet'), [12] l1_ratio, [13] class_weight
(0 None, 1 'balanced'). The finish makes what the door makes from them, with the door's own core functions:
[2] / [3] the l1 / l2 strengths (`logistic_strength_plan`, bindings/logistic_config_boundary_unpack.mojo:177) and
[9] the change tolerance (`logistic_change_tolerance`, :194, tol * 0.01). A value that crosses the C API is a
builtin real (a LogisticScalar of kind 0, width 8): NumPy's scalar promotion is a Python door's concern only.
QNRegressor: the schema packs every word but [10] the change tolerance, and the RAW word [11] delta (-1: None); the
finish writes `qn_change_tolerance`'s value (glm/qn_door_run.mojo:82: delta, or tol * 0.01).
Once per construction (a few words); never on a fit or a predict.
"""
from glm.logistic_config import LogisticScalar, logistic_strength_plan, logistic_change_tolerance
from core.member_class_weight import member_cw_balanced_words

comptime LOGISTIC_SCHEMA_WORDS = 10        # glm/logistic_member.mojo: 10 NEW words before the class-weight tail
comptime LOGISTIC_SCHEMA_C = 10            # raw: C
comptime LOGISTIC_SCHEMA_PENALTY = 11      # raw: the penalty code
comptime LOGISTIC_SCHEMA_RATIO = 12        # raw: l1_ratio
comptime LOGISTIC_SCHEMA_WEIGHTING = 13    # raw: 0 None, 1 'balanced'
comptime QN_SCHEMA_WORDS = 11              # core/qn_regressor_member.mojo QN_REGRESSOR_MEMBER_PARAMS
comptime QN_SCHEMA_DELTA = 11              # raw: delta (-1: None)
comptime QN_SCHEMA_NO_DELTA = -1.0


#: The penalty word of scikit-learn 1.9's default, penalty='deprecated' (lane w520-s1): the penalty follows l1_ratio
#: and C as scikit-learn's LogisticRegression.fit derives it (`logistic_schema_penalty`).
comptime LOGISTIC_SCHEMA_PENALTY_FROM_RATIO = 4


def logistic_schema_penalty(code: Int, ratio: Float64, c: Float64) -> Int:
    """The penalty code the fit runs (glm/logistic_config.mojo LOGISTIC_*): an explicit penalty as given; the default
    'deprecated' (LOGISTIC_SCHEMA_PENALTY_FROM_RATIO) as scikit-learn 1.9 derives it: l1_ratio 0 (or None, which
    packs 0) 'l2', l1_ratio 1 'l1', any other l1_ratio 'elasticnet', and C = inf no penalty. Once per construction."""
    if code != LOGISTIC_SCHEMA_PENALTY_FROM_RATIO:
        return code
    if c > 1.7976931348623157e308:  # C = inf (above the largest finite double)
        return 0  # LOGISTIC_NO_PENALTY
    if ratio == 0.0:
        return 2  # LOGISTIC_L2
    if ratio == 1.0:
        return 1  # LOGISTIC_L1
    return 3  # LOGISTIC_ELASTIC


def logistic_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """The derived words of `kind` (module note), the raw words dropped, then LogisticRegression's 'balanced'
    tail (core/member_class_weight.mojo)."""
    if kind == 1:
        if len(words) <= QN_SCHEMA_DELTA:
            raise Error("RuntimeError: mojolearn core: the QNRegressor schema words hold " + String(len(words))
                + " words, fewer than its raw delta word")
        var delta = words[QN_SCHEMA_DELTA]
        words[10] = words[9] * 0.01 if delta == QN_SCHEMA_NO_DELTA else delta
        while len(words) > QN_SCHEMA_WORDS:  # small-loop(the one raw word)
            _ = words.pop()
        return
    if len(words) <= LOGISTIC_SCHEMA_WEIGHTING:
        raise Error("RuntimeError: mojolearn core: the LogisticRegression schema words hold " + String(len(words))
            + " words, fewer than its four raw words")
    var penalty = logistic_schema_penalty(Int(words[LOGISTIC_SCHEMA_PENALTY]), words[LOGISTIC_SCHEMA_RATIO],
        words[LOGISTIC_SCHEMA_C])
    var plan = logistic_strength_plan(penalty, LogisticScalar(words[LOGISTIC_SCHEMA_C], 0, 8),
        LogisticScalar(words[LOGISTIC_SCHEMA_RATIO], 0, 8), False)
    words[2] = plan.l1
    words[3] = plan.l2
    words[9] = logistic_change_tolerance(LogisticScalar(words[8], 0, 8), False)
    var balanced = words[LOGISTIC_SCHEMA_WEIGHTING] == 1.0
    while len(words) > LOGISTIC_SCHEMA_WORDS:  # small-loop(the four raw words)
        _ = words.pop()
    if balanced:
        member_cw_balanced_words(words)
