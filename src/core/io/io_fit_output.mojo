# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The slot a fit makes for its own output: how it is asked for, and how its caller takes it over."""
# THE FACADE (tools/ops/abi_split_apply.py; core/io/io_core.mojo)
from core.member_device_io import (
    member_slot_unmade, member_slot_asked, member_handoff_adopt,
)
