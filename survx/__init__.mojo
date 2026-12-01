# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# CPU ONLY, BY DESIGN (coverage round, lane cov-nf-b, 2026-12-01). The survx estimators run on the host cores in
# float64 and have no device kernel: each fit is a sort and a few sequential passes over the unique times (Aalen-
# Johansen), Newton iterations whose every step is a small p x p solve over the subjects' rows run through the
# survival family's Cox host column (Fine-Gray, cause-specific Cox), or a Newton fit of 2 to p + 2 parameters (the
# AFT models); the row work inside each step is already split across the host cores (host_parallelize). A device
# column would pay a launch and a download per Newton step for a few thousand rows of float64 and needs float64
# on the device, which Metal has not (tools/metal_float64_lint.py). `device="gpu"` is refused by name in the doors;
# the verify lanes (tools/identity_lanes/survx.py) are one-sided and say so.
"""More survival analysis in Mojo (lane nf-survx, 2026-12-01): competing risks (Aalen-Johansen, Fine-Gray,
cause-specific Cox) and the parametric accelerated failure time models. Typed host code only: no Python import, no
module state. The `survival` family is read and called, never edited."""
