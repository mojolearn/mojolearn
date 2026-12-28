# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""log(1 + e^x) in float32, the one body of the logit's likelihood (x_prep/scorecard.mojo, both columns) and of
SGDClassifier.predict_log_proba (x_linear/sgd_member.mojo). A leaf, no state."""
from checks.numerics import ftz, identical_exp, portable_log1pf


@always_inline
def softplus32(v: Float32) -> Float32:
    """ln(1 + e^v) without overflow: max(v, 0) + log1p(e^-|v|)."""
    var base = ftz(v) if v > Float32(0) else Float32(0)
    var tail = ftz(portable_log1pf(ftz(identical_exp(ftz(-abs(v))))))
    return ftz(base + tail)
