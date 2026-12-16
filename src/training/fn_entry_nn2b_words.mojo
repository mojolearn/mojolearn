# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The training functions' table words (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): moved UNCHANGED out of
training/fn_entry_nn2b.mojo, which imports them back, so the route row (core/function_rows_nn2b.mojo) names the table
without compiling the entry. A LEAF: constants only, no import."""

comptime NN2B_FN_ABI = "mojolearn.training.functions.v1"
comptime NN2B_FN_OPERATION_COUNT = 19
comptime NN2B_FN_OPERATIONS = "0 linear_forward -;1 linear_backward -;2 rms_norm_forward -;3 rms_norm_backward -;4 embedding_forward -;5 embedding_backward -;6 cross_entropy -;7 accumulation_is_aligned -;8 accumulate_grads -;9 clip_grad_norm_ -;10 chunked_lm_head_loss -;11 mlp_inference_sessions -;12 residual_dropout -;13 residual_dropout_backward -;14 numeric_mode_used -;15 vendor_used -;16 layer_norm_forward -;17 layer_norm_backward -;18 supported_ops -"
comptime NN2B_FN_ADDRESSES = 10
comptime NN2B_FN_INTS = 52
comptime NN2B_FN_FLOATS = 5
