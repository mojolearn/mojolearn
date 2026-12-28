# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Host marshaling helpers of the cluster-fit-b family owner
# (bindings/cluster_fit_b_native.mojo, lane mcb2-cfb): reads of a kernel's
# small per-row flag output, no arithmetic on data.


def cfb_any_positive_i32[src_origin: Origin, //](
    src: Pointer[Int32, src_origin], count: Int
) -> Bool:
    """`int(flags.max()) > 0` for `count` >= 1 int32 flags."""
    for i in range(count):  # native output marshaling: one scan of a kernel's per-row flags
        if src[unsafe_offset=i] > Int32(0):
            return True
    return False


# TOMBSTONE: cfb_f64_to_i32 (a serial COO index cast) deleted 2026-11-09 by lane a6-device-x-family-classical; code recoverable at f59d913b0b.
# Restore: experiments/removed/A6_FAMILY_VIEW.patch. bindings/admitted_input_unpack.mojo admit_typed casts the index vectors in parallel.
