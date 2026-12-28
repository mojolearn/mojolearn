# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""CatBoost category hashes on the prediction device, one thread per input value."""
from std.atomic import Atomic
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_zero import enqueue_fill
from xtrees.catboost_hash import cb_hash_key, cb_numeric_key, cb_code_hash, CB_INVALID_HASH
from xtrees.catboost_features import cb_invalid_category

comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _TPB = 128
comptime _NO_ERROR = Int32(2147483647)


def _hash_kernel[HAS_KEYS: Bool, CODES: Bool = False](n: Int32, d: Int32, n_cat: Int32, raw: _F32P, keys: _U64P,
                                  columns: _I32P, hashes: _U32P, first_bad: _I32P):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n):
        return
    # The y grid is capped at CUDA's limit; large dictionaries stride across it.
    var col = Int(block_idx.y)
    while col < Int(n_cat):
        var source = Int(columns[unsafe_offset=col])
        var hash: UInt64
        comptime if CODES:
            hash = cb_code_hash(raw[unsafe_offset=row * Int(d) + source])
        else:
            var key: UInt64
            comptime if HAS_KEYS:
                if source >= 0:
                    key = keys[unsafe_offset=source * Int(n) + row]
                else:
                    key = cb_numeric_key(raw[unsafe_offset=row * Int(d) - source - 1])
            else:
                key = cb_numeric_key(raw[unsafe_offset=row * Int(d) + source])
            hash = cb_hash_key(key)
        if hash == CB_INVALID_HASH:
            _ = Atomic.min(first_bad.unsafe_offset(col), Int32(row))
        hashes[unsafe_offset=col * Int(n) + row] = UInt32(hash)
        col += min(Int(n_cat), 65535)


def _numeric_hash_kernel(n: Int32, d: Int32, n_cat: Int32, raw: _F32P, columns: _I32P,
                         hashes: _U32P, first_bad: _I32P):
    _hash_kernel[False](n, d, n_cat, raw, raw.unsafe_bitcast[UInt64](), columns, hashes, first_bad)


def _code_kernel(n: Int32, d: Int32, n_cat: Int32, raw: _F32P, columns: _I32P, hashes: _U32P, first_bad: _I32P):
    """Lane w1060: a plan of dense codes (xtrees/catboost_features.mojo `CatBoostFeatures.codes`)."""
    _hash_kernel[False, True](n, d, n_cat, raw, raw.unsafe_bitcast[UInt64](), columns, hashes, first_bad)


struct CatBoostBatchHashes(Movable):
    var values: DeviceBuffer[DType.uint32]
    var error_rows: DeviceBuffer[DType.int32]
    var host_errors: HostBuffer[DType.int32]
    var keys: Optional[DeviceBuffer[DType.uint64]]
    var columns: Optional[DeviceBuffer[DType.int32]]
    var host_columns: List[Int32]

    def __init__(out self, ctx: DeviceContext, mut raw: DeviceBuffer[DType.float32],
                 mut numeric_columns: DeviceBuffer[DType.int32], categories: List[Int32],
                 var keyed_at: List[Int32], n: Int, d: Int, keys_addr: Int, codes: Bool) raises:
        if n <= 0 or n > Int(_NO_ERROR) or len(categories) == 0:
            raise Error("ValueError: invalid CatBoost GPU category batch dimensions")
        var count = len(categories)
        self.values = ctx.enqueue_create_buffer[DType.uint32](n * count)
        self.error_rows = ctx.enqueue_create_buffer[DType.int32](count)
        self.host_errors = ctx.enqueue_create_host_buffer[DType.int32](count)
        self.keys = Optional[DeviceBuffer[DType.uint64]]()
        self.columns = Optional[DeviceBuffer[DType.int32]]()
        self.host_columns = List[Int32]()
        var used = 0
        for col in range(count):  # model columns only; rows are hashed on the GPU
            if keyed_at[col] >= 0:
                used += 1
        enqueue_fill(ctx, self.error_rows, _NO_ERROR)
        var blocks = ((n + _TPB - 1) // _TPB, min(count, 65535), 1)
        if codes:
            ctx.enqueue_function[_code_kernel](
                Int32(n), Int32(d), Int32(count), raw.unsafe_ptr(),
                numeric_columns.unsafe_ptr(), self.values.unsafe_ptr(), self.error_rows.unsafe_ptr(),
                grid_dim=blocks, block_dim=(_TPB, 1, 1),
            )
        elif used == 0:
            ctx.enqueue_function[_numeric_hash_kernel](
                Int32(n), Int32(d), Int32(count), raw.unsafe_ptr(),
                numeric_columns.unsafe_ptr(), self.values.unsafe_ptr(), self.error_rows.unsafe_ptr(),
                grid_dim=blocks, block_dim=(_TPB, 1, 1),
            )
        else:
            if keys_addr == 0:
                raise Error("ValueError: missing CatBoost category key buffer")
            self.keys = ctx.enqueue_create_buffer[DType.uint64](used * n)
            self.columns = ctx.enqueue_create_buffer[DType.int32](count)
            self.host_columns = keyed_at^
            # Copy only model category columns, coalescing adjacent rows
            # of the keyed sidecar into a single transfer.
            var col = 0
            var target = 0
            ref keys = self.keys.value()
            ref columns = self.columns.value()
            while col < count:  # model column metadata
                var source = Int(self.host_columns[col])
                if source < 0:
                    self.host_columns[col] = -categories[col] - 1
                    col += 1
                    continue
                var start = col
                while col < count and Int(self.host_columns[col]) == source + col - start:
                    self.host_columns[col] = Int32(target + col - start)
                    col += 1
                var length = col - start
                ctx.enqueue_copy(dst_buf=keys.create_sub_buffer[DType.uint64](target * n, length * n),
                                 src_ptr=_U64P(unsafe_from_address=keys_addr + 8 * source * n))
                target += length
            try:
                ctx.enqueue_copy(dst_buf=columns, src_ptr=_I32P(unsafe_from_address=Int(self.host_columns.unsafe_ptr())))
                ctx.enqueue_function[_hash_kernel[True]](
                    Int32(n), Int32(d), Int32(count), raw.unsafe_ptr(), keys.unsafe_ptr(), columns.unsafe_ptr(),
                    self.values.unsafe_ptr(), self.error_rows.unsafe_ptr(), grid_dim=blocks, block_dim=(_TPB, 1, 1),
                )
            except e:
                ctx.synchronize()
                raise e^
        try:
            ctx.enqueue_copy(dst_ptr=self.host_errors.unsafe_ptr(), src_buf=self.error_rows)
        except e:
            # In the keyed path the earlier transfer may still be reading
            # this batch's host column map when construction unwinds.
            ctx.synchronize()
            raise e^

    def check(mut self, categories: List[Int32]) raises:
        # The caller has synchronized after this batch's status copy, before anything else of the call is enqueued.
        for col in range(len(categories)):  # one status per category column
            var row = self.host_errors.unsafe_ptr()[unsafe_offset=col]
            if row != _NO_ERROR:
                raise cb_invalid_category(Int(categories[col]), Int(row))
