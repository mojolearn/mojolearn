# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The flags of a forecaster's calls: series-major views, a fit whose checks are made, a prediction over a span."""
# THE FACADE (tools/ops/abi_split_apply.py; core/abi/abi_core.mojo)
from core.member_abi import (
    MEMBER_SERIES_MAJOR, MEMBER_FIT_CHECKED, MEMBER_PREDICT_SPAN,
)
