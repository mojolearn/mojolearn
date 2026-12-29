# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MISSING VALUES IN THE TREES (lane w1101): the device scan that tells a NaN from an infinity.

A tree fit takes a NaN in X as a missing value (ensemble/missing_side.mojo) and refuses an infinity, as scikit-learn's
does (`sklearn/tree/_classes.py` `_compute_missing_values_in_feature_mask`: "Raise a ValueError in case of the presence
of an infinite element", then the per-feature NaN mask). The fit entries' own scans answer one question each (any NaN:
ensemble/device_layout.mojo `device_has_nan_f32`; any NaN or infinity: ensemble/device_finite.mojo, the `fast` Apple
arm), so:

  * `ForestMissingScan` is device_finite.mojo's scan with two flag words, [a NaN was seen, an infinity was seen]. The
    `fast` Apple arm runs it in place of its one-flag scan: the same launch over the same words, one more store on a
    non-finite word.
  * `forest_refuse_infinity` runs it for the other arm ONLY after that arm's NaN scan found a NaN: a fit without a NaN
    launches nothing here.

`missing_infinity_refusal` is the entries' one non-finite text, which the doors map to the public words."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.memory import bitcast
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL

comptime MISSING_SCAN_TPB = 256
comptime MISSING_SCAN_MAX_BLOCKS = 4096


def missing_infinity_refusal() -> String:
    """The refusal of an infinity in the X of a fit that takes NaN: the forest entries' one non-finite text
    (ensemble/nan_refusal.mojo RF_NONFINITE_REFUSAL), which every door already maps to the public words
    "Input X contains NaN or infinity (<estimator>)." (core/admitted_refusals.mojo `admitted_entry_nonfinite`)."""
    return String(RF_NONFINITE_REFUSAL)


def forest_missing_scan_kernel(
    data: MutPointer[Float32, MutAnyOrigin],
    n: Int64,
    flags: MutPointer[Int32, MutAnyOrigin],
):
    """Every thread walks `i = gid, gid + grid, ...` of `[0, n)`; a word whose exponent field is all ones is a NaN
    (a nonzero fraction: `flags[0]` <- 1) or an infinity (`flags[1]` <- 1). Every writer of a flag stores the same
    word, so the flags are the same whatever the order."""
    var gid = Int64(block_idx.x) * Int64(block_dim.x) + Int64(thread_idx.x)
    var stride = Int64(grid_dim.x) * Int64(block_dim.x)
    var nan_seen = False
    var inf_seen = False
    var i = gid
    while i < n:
        var bits = bitcast[DType.uint32](data.unsafe_load(Int(i))) & UInt32(0x7FFFFFFF)
        if bits >= UInt32(0x7F800000):
            if bits == UInt32(0x7F800000):
                inf_seen = True
            else:
                nan_seen = True
        i += stride
    if nan_seen:
        flags.unsafe_store(0, Int32(1))
    if inf_seen:
        flags.unsafe_store(1, Int32(1))


struct ForestMissingScan(Movable):
    """The two flags of one enqueued scan: `enqueue` after X's upload, read after the caller's next synchronize
    (`refuse_infinity`, then `any_nan`)."""

    var dflag: DeviceBuffer[DType.int32]
    var hflag: HostBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.dflag = ctx.enqueue_create_buffer[DType.int32](2)
        self.hflag = ctx.enqueue_create_host_buffer[DType.int32](2)

    def enqueue(
        mut self, ctx: DeviceContext, mut data: DeviceBuffer[DType.float32], n: Int
    ) raises:
        self.dflag.enqueue_fill(Int32(0))
        if n > 0:
            var blocks = min(
                (n + MISSING_SCAN_TPB * 16 - 1) // (MISSING_SCAN_TPB * 16),
                MISSING_SCAN_MAX_BLOCKS,
            )
            ctx.enqueue_function[forest_missing_scan_kernel](
                data.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                Int64(n),
                self.dflag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                grid_dim=(blocks, 1, 1),
                block_dim=(MISSING_SCAN_TPB, 1, 1),
            )
        ctx.enqueue_copy(dst_ptr=self.hflag.unsafe_ptr(), src_buf=self.dflag)

    def refuse_infinity(self) raises:
        """Call after a synchronize that follows `enqueue`."""
        if self.hflag.unsafe_ptr().unsafe_load(1) != 0:
            raise Error(missing_infinity_refusal())

    def any_infinity(self) -> Bool:
        """Call after a synchronize that follows `enqueue`: for a caller that refuses in its own words."""
        return self.hflag.unsafe_ptr().unsafe_load(1) != 0

    def any_nan(self) -> Bool:
        """Call after a synchronize that follows `enqueue`."""
        return self.hflag.unsafe_ptr().unsafe_load(0) != 0


def forest_refuse_infinity(ctx: DeviceContext, mut data: DeviceBuffer[DType.float32], n: Int) raises:
    """The refusal of an infinity in an X already found to hold a NaN (the entries' NaN-only scan): one scan and one
    drain, on the missing-value path only."""
    var scan = ForestMissingScan(ctx)
    scan.enqueue(ctx, data, n)
    ctx.synchronize()
    scan.refuse_infinity()
