# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The model catalog verification table's words (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): moved
UNCHANGED out of the verifier (now autograd/hf_catalog_verify.mojo, lane untangle-nn), which imports them back, so the route row
(core/function_rows_lm3.mojo) names the table without compiling the verifier. A LEAF: constants only, no import."""

comptime HF_CATALOG_ABI = "mojolearn.models.catalog.v1"
comptime HF_CATALOG_OPERATIONS = "0 verify_catalog_entry -;"
comptime HF_CATALOG_OPERATION_COUNT = 1
comptime HF_CATALOG_ADDRESSES = 4
comptime HF_CATALOG_INTS = 4  # lane nn2b2: int 3 a GraphIR source's C handle
comptime HF_CATALOG_FLOATS = 0
