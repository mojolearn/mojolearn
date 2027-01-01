# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE END OF THE RESIDENT STORE'S OPERATION NUMBERS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"; the
pattern of core/member_family_count.mojo). One past the largest number of core/transport_abi.mojo and the leaves
core/xp_dev_<topic>.mojo: the next free number. A new operation takes it and raises it here, in the change that adds its
leaf. No library imports this file, so raising it rebuilds none; tools/ops/check_hand_numbers.py (TABLES
XP_DEV_OPERATION_END) holds it equal to the highest number plus one and every number distinct, and
tools/tests/test_xp_dev_numbers.py that no number between is missing.

It is not the word a store and its callers agree on: that is XP_OP_COUNT (core/transport_abi.mojo), frozen."""

comptime XP_DEV_OPERATION_END = 48
