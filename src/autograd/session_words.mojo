# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NnSession's words (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): moved UNCHANGED out of
autograd/session_member.mojo, which imports them back, so a route row (core/member_route_rows_nn1.mojo,
core/function_rows_nn1.mojo) names the family and its function tables without compiling the session runtime. A LEAF:
constants only, no import."""

#: The family number (core/member_families.mojo MEMBER_FAMILY_NN_SESSION, written by the wiring lane; the same value).
comptime SESSION_FAMILY = 62
# the state kinds (kind 1, the BatchSource, is autograd/batch_source_schema.mojo SESSION_KIND_BATCH_SOURCE)
comptime SESSION_KIND_SESSION = 0
comptime SESSION_KIND_IMPORTED = 2
comptime SESSION_KIND_GRAPH = 3
comptime SESSION_KIND_PROGRAM = 4

# ---- the function entry of ops.gradcheck (core/schema/functions/nn_ops.json; core/function_rows_nn1.mojo)

#: The entry table the function route row names (one operation).
comptime NN1_GRADCHECK_ABI = "mojolearn.nn.gradcheck.v1"
comptime NN1_GRADCHECK_OPERATION_COUNT = 1
comptime NN1_GRADCHECK_OP_GRADCHECK = 0   # the one code (the word counts below are not codes)
comptime NN1_GRADCHECK_ADDRESSES = 4
comptime NN1_GRADCHECK_INTS = 8
comptime NN1_GRADCHECK_FLOATS = 3

# ---- the function entry of ops.BatchSource.seal (a classmethod: no state; core/schema/functions/nn_ops.json)

comptime NN1_SEAL_ABI = "mojolearn.nn.batch_source_seal.v1"
comptime NN1_SEAL_OPERATION_COUNT = 1
comptime NN1_SEAL_OP_SEAL = 0   # the one code
