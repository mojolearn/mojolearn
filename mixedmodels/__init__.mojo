# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# CPU ONLY, BY DESIGN (coverage round, lane cov-nf-b, 2026-12-01). The mixed-models fits run on the host cores in
# float64 and have no device kernel: GEE is a few Fisher-scoring steps over small per-group p x p blocks, MixedLM
# and MixedGLM are a Nelder-Mead search (sequential by nature: each trial point depends on the last objective)
# whose every objective is a per-group fold already split across the host cores (host_parallelize, a fixed tree
# fold). A device column would pay a launch and a download per objective evaluation and needs float64 on the
# device, which Metal has not (tools/metal_float64_lint.py). `device="gpu"` is refused by name in the doors; the
# verify lanes (tools/identity_lanes/mixedmodels.py) are one-sided and say so.
"""Models for repeated measures in Mojo (lane nf-mixed, 2026-12-01): generalized estimating equations, linear
mixed models (ML and REML) and generalized linear mixed models by the Laplace approximation. Typed host code only:
no Python import, no module state."""
