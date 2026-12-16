# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one NaN payload a recorded float32 scalar may carry, and the inlined test that writes it. Moved unchanged out
of metrics/checks/pinned_sum.mojo by lane untangle-front (2026-12-09): the host rows of core/ (core/hotpath_impl.mojo,
core/hotpath_impl_rows.mojo, core/hotpath_device.mojo) call it inside their folds, and shared code never imports family
code. pinned_sum.mojo imports both names back, so every caller that names them there is unchanged. Words only: an
@always_inline compare and a constant; no bit moves."""
from std.memory import bitcast


#: numerics.mojo's quiet-NaN payload (`identical_log`/`identical_sqrt`
#: write it explicitly); the ONE payload a recorded scalar may carry.
comptime CANONICAL_NAN_BITS: UInt32 = 0x7FC00000


@always_inline
def canonicalize_nan(x: Float32) -> Float32:
    """IDENTITY_PATHS row 39: a COMPUTED NaN carries the vendor's payload
    (Apple 0x7fc00000, NVIDIA 0x7fffffff, AMD 0xffc00000; an x86 host
    0xffc00000, an ARM host 0x7fc00000), so a metric's returned scalar that
    can be NaN is passed through this before it is recorded or returned:
    NaN -> the one payload `CANONICAL_NAN_BITS`, every non-NaN untouched
    (the compare is the only op; no bit of a finite or infinite value
    moves). Used by the r2 (DEVIATION 657) and KL (DEVIATION 658)
    epilogues; their checks plant the NaN and read these bits."""
    if x != x:
        return bitcast[DType.float32](CANONICAL_NAN_BITS)
    return x
