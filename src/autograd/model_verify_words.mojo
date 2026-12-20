# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The verify_model function table's words (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): moved UNCHANGED out
of autograd/model_verify_entry.mojo (which imports them back), so the route row
(autograd/function_rows_custom_evidence.mojo) names the table without compiling the entry. A LEAF: constants only."""

comptime MODEL_VERIFY_ABI = "mojolearn.model_verify.v1"
comptime MODEL_VERIFY_OP_VERIFY = 0
comptime MODEL_VERIFY_OPERATION_COUNT = 1
comptime MODEL_VERIFY_ADDRESSES = 4
comptime MODEL_VERIFY_INTS = 6
comptime MODEL_VERIFY_FLOATS = 0
#: The operation list a later tool reads (code, public name, the float word's parameter).
comptime MODEL_VERIFY_OPERATIONS_TEXT = "0 verification.model -"
