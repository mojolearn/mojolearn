# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# DEVICE AND HOST (GPU-gap round, lane cov-nf-b, 2026-12-01). GEE runs on both columns from one word body
# (mixedmodels/gee_words.mojo over core/d64_words.mojo float64 words; the device image `_mojolearn_x_mixedmodels`,
# the host image `_mojolearn_x_mixedmodels_host`; the door picks the image per call). MixedLM and MixedGLM, and the
# result reads (conf_int, predict, cov_params), still run on the host cores only and refuse device="gpu" by name:
# that is owed work of the GPU-gap round (their Nelder-Mead objective is a per-group fold that becomes the same
# leaf / tree / step kernels as GEE's), not a design choice.
"""Models for repeated measures in Mojo (lane nf-mixed, 2026-12-01): generalized estimating equations, linear
mixed models (ML and REML) and generalized linear mixed models by the Laplace approximation. Typed host code only:
no Python import, no module state."""
