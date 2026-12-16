# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The compile-time switches of x_decomp's fast-only modules, in one module that every build reads. A leaf: it
imports the floor, checks/ and gemm/afn_apple_gate.mojo only, never an x_decomp module, so a reader of a switch
takes no kernel module into its closure. A shared
module takes its switch from here and imports the fast-only module inside the branch the switch opens; the fast-only
module (x_decomp/lda_fast.mojo, dict_fast.mojo, mcd_fast.mojo) imports its switch from here too, so the name is
still found there. Constants only: no kernel and no launch. Each switch is False in every identical build (its
terms are `GLOBAL_NUMERIC_MODE == NUMERIC_FAST` or a `CF_*` constant of core/classical_fast_nvamd.mojo, which has
the term `FAST_BUILD`). The measurements, the history and the TOMBSTONE lines of each switch stay in its module."""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_LDA_FUSED_SS, CF_MCD_BATCH
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from gemm.afn_apple_gate import AFN_GEMM_APPLE

#: The switch of the kit's GEMM on the Apple matrix unit (x_decomp/device.mojo `launch_gemm`; the launcher is the
#: fast-only x_decomp/device_fast.mojo). Defined here, not in x_decomp/device.mojo, so that this module imports no
#: x_decomp module: device.mojo imports it from here, and its reasoning, measurements and TOMBSTONE lines stay
#: there. False in every identical build (AFN_GEMM_APPLE, gemm/afn_apple_gate.mojo).
comptime DECOMP_FAST_GEMM_MMA = AFN_GEMM_APPLE

#: x_decomp/lda_fast.mojo. The switch: FAST + Apple default ON since the M3 A/B (nb-lda-fused-zones:
#: LDA taxi-zones 2,721 -> 1,509 ms, -44.5%, perplexity 45.22 same).
# lane fast-2-classical (2026-12-02): `or CF_LDA_FUSED_SS` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime LDA_FUSED_SS = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_LDA_FUSED_SS

#: x_decomp/dict_fast.mojo (the measurements are beside its import there).
comptime DECOMP_FAST_DICT_DEV = GLOBAL_NUMERIC_MODE == NUMERIC_FAST

#: x_decomp/mcd_fast.mojo (the measurements and the quality record of each are beside its import there).
# lane fast-3-classical (2026-12-02): `or CF_MCD_BATCH` makes this route the NVIDIA/AMD fast default too (Andrew,
# no A/B); off Apple its batched products run on x_decomp/mcd_bgemm.mojo's portable tile kernel.
comptime MCD_BATCH_MMA = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and DECOMP_FAST_GEMM_MMA) or CF_MCD_BATCH
comptime MCD_BATCH_COMPAT = MCD_BATCH_MMA
comptime MCD_DEVICE_CSTEPS = MCD_BATCH_COMPAT
