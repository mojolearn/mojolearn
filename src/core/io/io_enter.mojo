# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A member's side of a call that names slots: its views become the words its entries read, and are put back after.

These stay beside their callers and not behind the store's table: a call whose X was tested already asks the store nothing,
and a table call would add a lookup to every such operation."""
# THE FACADE (tools/ops/abi_split_apply.py; core/io/io_core.mojo)
from core.member_device_io import (
    MemberHandoffSaved, member_handoff_enter, member_w_home, member_y_home, member_handoff_fit, MemberHanded,
)
