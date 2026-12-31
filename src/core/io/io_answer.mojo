# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An answer that stays on the device: the words a RESULT owns, the labels read off codes or scores, a float32 answer
widened."""
# THE FACADE (tools/ops/abi_split_apply.py; core/io/io_core.mojo)
from core.member_device_io import (
    MemberAnswer, member_handoff_largest, member_handoff_labelled, member_handoff_widened, member_handoff_widened_into,
)
