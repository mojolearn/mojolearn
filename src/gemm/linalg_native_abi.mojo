# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The linalg operations table's ABI name (moved UNCHANGED out of gemm/host/linalg_dispatch.mojo and
gemm/linalg_dispatch.mojo, which held the same constant, by sub-lane split-stack-linalg, 2026-12-08; both import it
back). A LEAF of the linalg stack: a family's route row that names the table's record (core/member_route_rows_fam2e.mojo
`cholesky_linalg_record`) reads the name here and takes the table itself from the linalg stack's entry
(x_decomp/seam_linalg.mojo `seam_linalg_native`), with no import of either dispatch."""

comptime LINALG_NATIVE_ABI_NAME = "mojolearn.linalg.v1"
