# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Uncompiled opt-in neural message-passing and channel-dropout schedules.

NI55/58/60 change ownership of independent cells, preserving each cell's exact
operation sequence. NI59 uses one supported thread-block barrier to share the
existing channel draw. The public mask stays dense and unchanged.
"""
from max.gpu import block_idx, block_dim, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.numerics import ftz, identical_mul, identical_div
from x_cnn.ops import FP, IP, dropout2d_mask_val
from x_cnn.neural_aux_contract import NEURAL_AUX_FEATURE_TILE

