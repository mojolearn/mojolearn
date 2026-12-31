# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The kinds that read X or y in the caller's own form: any label, any dtype, texts, column kinds, fingerprint words, the
rows of a call together."""
# THE FACADE (tools/ops/abi_split_apply.py; core/abi/abi_core.mojo)
from core.member_abi import (
    MEMBER_READS_Y_GIVEN, MEMBER_Y_OPTIONAL, MEMBER_LABELS_ANY, MEMBER_Y_AS_GIVEN, MEMBER_LABEL_TRANSFORMER,
    MEMBER_X_AS_GIVEN, MEMBER_X_FP_WORDS, MEMBER_ROWS_TOGETHER, MEMBER_X_TEXTS, MEMBER_X_KINDS,
)
