# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's model-selection and base helper entries, as the route rows name them
(model_selection/msel_route_entries.mojo), for the splitter checks. Importable; no `main()`, no `test_*`.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.base_entry_table import BH_OP_COUNT
from core.base_helpers_host import base_helpers_host_v1
from core.entry_table import EntryRef, entry_ref_word
from model_selection.msel_entry_table import MH_OP_COUNT
from model_selection.msel_helpers_host import msel_helpers_host_v1


def msel_host_entry() -> EntryRef:
    return EntryRef(msel_helpers_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, MH_OP_COUNT))


def base_host_entry() -> EntryRef:
    return EntryRef(base_helpers_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, BH_OP_COUNT))
