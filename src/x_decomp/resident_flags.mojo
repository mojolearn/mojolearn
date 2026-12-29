# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT-ROUTE SWITCHES of the x_decomp image (moved UNCHANGED out of x_decomp/resident.mojo by sub-lane
split-stack-linalg, 2026-12-08; resident.mojo imports them back, so every `from x_decomp.resident import IDN_*` still
reads the same values). A LEAF of the linalg stack: compile-time words only, no kernel, no device code. The route rows
(through x_decomp/kit_present.mojo `xdecomp_present`) read them from here, so a family unit that only needs the
image's capability bits does not import the resident pool and its kernels. The comments beside each switch (what the
route keeps resident, its tombstones) stay in x_decomp/resident.mojo beside the code they describe."""
from core.classical_fast_nvamd import CF_IDN_CD_RESIDENT, CF_IDN_SVD_RESIDENT, CF_IDN_LU_RESIDENT, CF_IDN_CODE_RESIDENT, CF_IDN_EIGH_RESIDENT
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

# lane fast-2-classical (2026-12-02): `or CF_IDN_CD_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_CD_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_CD_RESIDENT

# lane fast-2-classical (2026-12-02): `or CF_IDN_SVD_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo). Apple's fast
# set too (audit w1108a).
comptime IDN_SVD_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_SVD_RESIDENT

# lane fast-2-classical (2026-12-02): `or CF_IDN_LU_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_LU_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_LU_RESIDENT

# lane fast-2-classical (2026-12-02): `or CF_IDN_CODE_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_CODE_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_CODE_RESIDENT

# lane fast-2-classical (2026-12-02): `or CF_IDN_EIGH_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_EIGH_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_EIGH_RESIDENT
