# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sparse rows and documents in a member call: the bits of the kinds that take or answer them, the flags of a call that
holds them, and the question whether a transform's answer is a sparse matrix."""
# THE FACADE (tools/ops/abi_split_apply.py; core/abi/abi_core.mojo)
from core.member_abi import (
    MEMBER_CAN_X_CSR, MEMBER_X_DOCUMENTS, MEMBER_DEVICE_DST_CSR, MEMBER_X_FROM_SPARSE, MEMBER_X_CSR, MEMBER_X_COO,
    MEMBER_DST_NONZEROS, MEMBER_OUTPUTS_SPARSE, MEMBER_OUTPUTS_ENTRIES, MEMBER_OUTPUTS_ENTRIES_F32, member_said_sparse,
    member_answers_sparse,
)
