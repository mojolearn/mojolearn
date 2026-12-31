# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Rows, columns and entries of a slot taken on the device: a fold's rows, one class's, a union's columns, a category map's
codes, the CSR of an answer."""
# THE FACADE (tools/ops/abi_split_apply.py; core/io/io_core.mojo)
from core.member_device_io import (
    member_handoff_codes, member_handoff_wide_column, member_handoff_columns, member_handoff_rows, member_handoff_rows_at,
    member_handoff_class_rows, member_handoff_entries, member_identity_columns,
)
