# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# TWO COLUMNS (GPU-gap round, lane cov-nf-b, 2026-12-01; replaces the coverage round's CPU-only note). Every survx
# body that writes a published word runs on the host cores and on the device from ONE source: the reads
# (survx/reads.mojo, one row per thread) and the AFT fit's row terms (survx/aft_body.mojo) over binary64 words
# (core/d64_words.mojo: the native double on the host, core/soft_f64.mojo in a kernel, so Metal needs no float64
# unit), run by the family's GPU image `_mojolearn_x_survx` (survx/survx_device.mojo); the Cox steps of the
# Fine-Gray and cause-specific fits are the survival family's Cox model on its GPU image. LEFT ON THE HOST, owed
# (survx/REGISTRATION.md "GPU-gap round"): the Aalen-Johansen fit (its device="gpu" is refused by name until it has
# its kernels), the Fine-Gray row expansion before the Cox fit, and each AFT fit's prepare (moments, standardizing,
# log times, start sums, timeline) and the P x P Newton algebra (the documented host step of the Cox pattern).
"""More survival analysis in Mojo (lane nf-survx, 2026-12-01): competing risks (Aalen-Johansen, Fine-Gray,
cause-specific Cox) and the parametric accelerated failure time models. No Python import, no module state. The `survival` family is read and called, never edited."""
