# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The record of the host MLP oracle: every body is deleted (the TOMBSTONE lines below say where each is recoverable)
and nothing imports this module."""

# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (host_mlp_validate_shape, host_mlp_finite, host_mlp_add and host_mlp_bias_activation: the bias and ReLU
# of MLPInference's CPU forward, bindings/_mojolearn_neural_host.mojo `mlp_forward_logits`.)

# TOMBSTONE: host_mlp_relu_backward and host_mlp_sum_rows (the CPU twins of training/mlp_ops.mojo's ReLU backward and row sum, and the descending row-sum MOJOLEARN_HOST_SABOTAGE arm in them) deleted 2026-11-09 by lane/m2-neural-leftovers; code recoverable at 0ce88411d3.
# Restore: git apply experiments/removed/M2_SMALL_MLP_PRIMITIVES.patch

