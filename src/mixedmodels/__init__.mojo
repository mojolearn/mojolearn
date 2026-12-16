# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# DEVICE AND HOST (GPU-gap round, lane cov-nf-b, 2026-12-01). Every fit (GEE, MixedLM, MixedGLM) and every read
# (conf_int, predict) runs on both columns from one word body each (mixedmodels/*_words.mojo over core/d64_words.mojo
# float64 words; the device image `_mojolearn_x_mixedmodels`, the host image `_mojolearn_x_mixedmodels_host`; the
# door picks the image per call from the model's `device`). The Nelder-Mead decisions are the driver loop of both
# columns; cov_params is a stored array (no arithmetic); the coefficient table (bse, tvalues, pvalues) and llf / aic
# / bic are the door's PACK, the same code for either column.
"""Models for repeated measures in Mojo (lane nf-mixed, 2026-12-01): generalized estimating equations, linear
mixed models (ML and REML) and generalized linear mixed models by the Laplace approximation. Typed host code only:
no Python import, no module state."""
