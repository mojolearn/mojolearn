# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two constants of the tall-panel Cholesky step (cholesky/checks/chol_fast_tall.mojo, fast-only) that
cholesky/checks/potrf.mojo reads in every build: the switch and the inner step width that sizes its workspace.
A leaf with no kernel and no launch, so that potrf.mojo reads the switch without reading the fast-only module.
CHOL_FAST_TALL is False in every identical build: AFN_GEMM_APPLE has the term
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST` (gemm/afn_apple_gate.mojo)."""
from std.sys.compile import is_defined
from gemm.afn_apple_gate import AFN_GEMM_APPLE

#: FAST+Apple DEFAULT (rollback `-D MOJOLEARN_CHOL_FAST_TALL_OFF`; gated on
#: AFN_GEMM_APPLE). M3, source 3e5b8fc59, one run per arm: cholesky synthetic
#: 275.9 -> 260.8 ms; w2-cholt-quality PASS (tools/chol_fast_tall_pair.py).
comptime CHOL_FAST_TALL = AFN_GEMM_APPLE and not is_defined["MOJOLEARN_CHOL_FAST_TALL_OFF"]()
#: The inner step (columns per diagonal block). At most the tile width, so
#: the in-place solve has one output tile per row band.
comptime CTL_NB = 64
