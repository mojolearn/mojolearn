# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One slot laid out of several parts, and a slot's copy that a fit keeps."""
# THE FACADE (tools/ops/abi_split_apply.py; core/io/io_core.mojo)
from core.member_device_io import (
    MemberBlockParts, member_handoff_block, member_handoff_copy,
)
