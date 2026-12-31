# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The layouts a few kinds take or answer beside dense rows: column-major words, a caller's arena, a table of columns, a
block of bytes, a field of four axes."""
# THE FACADE (tools/ops/abi_split_apply.py; core/abi/abi_core.mojo)
from core.member_abi import (
    MEMBER_X_F_ORDER, MEMBER_EXPORT_BYTES, MEMBER_DST_ARENA, MEMBER_DST_F_ORDER, MEMBER_Y_COLUMNS, MEMBER_STEPS_RANK4_BASE,
    MEMBER_STEPS_RANK4_SPAN,
)
