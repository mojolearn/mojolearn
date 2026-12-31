# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT'S HELD-OUT LABELS, WITHOUT THE DOOR (audit w1185a, 2026-12-30): the held-out set of a call, and of each step of a
Pipeline or a search told of its steps' keywords, as codes of the fit's classes or as the numbers they are. The door
runs them after its one encoding of y, and the C fit's steps (core/member_state_ops.mojo) where a fit-time admission
encoded y; they read the label tables (core/member_labels.mojo), the views' words (core/member_fit_handed.mojo) and the
input cast (core/member_host_cast.mojo), and nothing of the door."""
# THE FACADE (tools/ops/abi_split_apply.py PARTS; core/member_host_cast.mojo says the rule)
from core.member_host_door import (
    HeldOutCodes, _held_out_words, member_held_out_codes, member_held_out_numbers, _held_out_number,
    _step_label_codes, _eval_label_codes,
)
