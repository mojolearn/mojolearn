# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""permutation_importance's and partial_dependence's array work on the device (x_prep/inspection_device.mojo)."""
# THE FACADE (tools/ops/abi_split_apply.py; core/io/io_core.mojo)
from core.member_device_io import (
    member_handoff_shuffles, member_handoff_replaced, member_handoff_sorted, member_handoff_part, member_device_averages,
    member_device_tree_walk,
)
