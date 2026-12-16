# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""The host column's negative-control define of the training host binding.

`MLP_ORACLE_HOST_SABOTAGE` (`-D MOJOLEARN_HOST_SABOTAGE=1`) is read back by
`training_host_sabotage`; the same define walks every `gemm_oracle` leaf
descending.
"""
from std.sys.compile import is_defined


#: The host column's negative control define (read back by training_host_sabotage).
comptime MLP_ORACLE_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (host_mlp_validate_shape, host_mlp_finite, host_mlp_add and host_mlp_bias_activation: the bias and ReLU
# of MLPInference's CPU forward, bindings/_mojolearn_neural_host.mojo `mlp_forward_logits`.)

# TOMBSTONE: host_mlp_relu_backward and host_mlp_sum_rows (the CPU twins of training/mlp_ops.mojo's ReLU backward and row sum, and the descending row-sum MOJOLEARN_HOST_SABOTAGE arm in them) deleted 2026-11-09 by lane/m2-neural-leftovers; code recoverable at 0ce88411d3.
# Restore: git apply experiments/removed/M2_SMALL_MLP_PRIMITIVES.patch

