# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a caller already knows of the numbers it hands over: tested, finite, or holding a value that is not
(MEMBER_X_UNTESTED, which every admission sets, is in core/abi/abi_core.mojo)."""
# THE FACADE (tools/ops/abi_split_apply.py; core/abi/abi_core.mojo)
from core.member_abi import (
    MEMBER_X_NONFINITE, MEMBER_X_FINITE, MEMBER_X_TESTED, MEMBER_W_TESTED, MEMBER_Y_UNTESTED, MEMBER_STATE_UNTESTED,
    member_x_told, member_x_told_made,
)
