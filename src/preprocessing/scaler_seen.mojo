# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""How a fitted scaler holds n_samples_seen_: the kinds the fit (preprocessing/scaler_core.mojo), the member's store and the
model file (glm/archive_member_linear.mojo) share. A leaf: it imports nothing."""

comptime SCALER_SEEN_INT = 0        # one native int (seen_scalar)
comptime SCALER_SEEN_FLOAT = 1      # one native float (seen_scalar)
comptime SCALER_SEEN_INT_ROW = 2    # an int64 row of d (seen, Float32 words narrowed at PACK)
comptime SCALER_SEEN_FLOAT_ROW = 3  # a float32 row of d (seen)
