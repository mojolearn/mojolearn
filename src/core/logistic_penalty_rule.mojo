# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LogisticRegression's default penalty rule (scikit-learn 1.9's penalty='deprecated'), one body for every caller:
the LogisticRegression member's schema finish (glm/logistic_schema.mojo), the meta causal admission
(ensemble/meta_admit_causal.mojo) and the scorecard's logistic inference (survival/scorecard_fn_entry.mojo). Shared
code: it imports nothing. Python-free. Once per construction or admission; never on a fit or a predict.
"""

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
