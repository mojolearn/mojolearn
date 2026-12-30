# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SMALL RULES OF THE HOST DOOR THAT ITS CALLERS READ WITHOUT ITS BODIES (audit w1185a, 2026-12-30): whether a RESULT fit
runs on an unfitted twin, and the aux copy of a construction that is not minted by the door. A few compares and one
copy; they read the construction half (core/member_host_make.mojo) and nothing of the door."""
# THE FACADE (tools/ops/abi_split_apply.py PARTS; core/member_host_cast.mojo says the rule)
from core.member_host_door import (
    member_host_fit_on_twin, member_host_aux_admit,
)
