# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""GPU preparation of CatBoost's mixed numerical and categorical input.

Device tables live for the model's lifetime. One thread prepares one
output cell using the same unit as the host. The batch owns transfer
storage until the caller synchronizes the prediction stream.
"""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_fill
from xtrees.catboost_features import CatBoostFeatures, cb_project_cell, cb_validate_columns
from xtrees.catboost_hash_device import CatBoostBatchHashes

comptime _TPB = 128
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


def _project_kernel(n: Int64, d: Int32, raw_width: Int32, width: Int32, x: _F32P, hashes: _U32P,
                    desc: _I32P, words: _U64P, dst: _F32P):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u < Int(n) * Int(width):
        dst[unsafe_offset=u] = cb_project_cell(u, Int(n), Int(d), Int(raw_width), Int(width), x, hashes, desc, words)


def _prefix_kernel(n: Int64, d: Int32, width: Int32, x: _F32P, dst: _F32P):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u < Int(n) * Int(width):
        dst[unsafe_offset=u] = x[unsafe_offset=(u // Int(width)) * Int(d) + u % Int(width)]


struct CatBoostProjectedBatch(Movable):
    var x: DeviceBuffer[DType.float32]
    var raw: Optional[DeviceBuffer[DType.float32]]
    var hashes: Optional[CatBoostBatchHashes]

    def __init__(out self, ctx: DeviceContext, categories: List[Int32], mut desc: Optional[DeviceBuffer[DType.int32]],
                 mut words: Optional[DeviceBuffer[DType.uint64]], mut numeric_columns: Optional[DeviceBuffer[DType.int32]],
                 raw_width: Int, width: Int, x_addr: Int, n: Int, d: Int,
                 keys_addr: Int, info_addr: Int, keyed: Int, codes: Bool) raises:
        self.raw = Optional[DeviceBuffer[DType.float32]]()
        self.hashes = Optional[CatBoostBatchHashes]()
        self.x = ctx.enqueue_create_buffer[DType.float32](max(1, n * width))
        self.prepare(ctx, categories, desc, words, numeric_columns, raw_width, width, x_addr, n, d,
                     keys_addr, info_addr, keyed, codes)

    def prepare(mut self, ctx: DeviceContext, categories: List[Int32], mut desc: Optional[DeviceBuffer[DType.int32]],
                mut words: Optional[DeviceBuffer[DType.uint64]], mut numeric_columns: Optional[DeviceBuffer[DType.int32]],
                raw_width: Int, width: Int, x_addr: Int, n: Int, d: Int, keys_addr: Int, info_addr: Int, keyed: Int,
                codes: Bool) raises:
        var keyed_at = cb_validate_columns(categories, d, info_addr, keyed, raw_width)
        if n == 0 or width == 0:
            return
        if not desc and d == width:
            fold_x_fill(ctx, self.x, x_addr, n * d)  # host rows, or a hand-off slot (lane w833)
            return
        self.raw = ctx.enqueue_create_buffer[DType.float32](n * d)
        try:
            ref raw = self.raw.value()
            fold_x_fill(ctx, raw, x_addr, n * d)
            if not desc:
                ctx.enqueue_function[_prefix_kernel](
                    Int64(n), Int32(d), Int32(width), raw.unsafe_ptr(), self.x.unsafe_ptr(),
                    grid_dim=(n * width + _TPB - 1) // _TPB, block_dim=_TPB,
                )
                return
            # For a projection with solely numerical operands (no raw categories)
            # the kernel never dereferences its hash argument.
            var hashes = _U32P(unsafe_from_address=Int(raw.unsafe_ptr()))
            if numeric_columns:
                var batch_hashes = CatBoostBatchHashes(ctx, raw, numeric_columns.value(), categories,
                                                      keyed_at^, n, d, keys_addr, codes)
                var ready = Optional[CatBoostBatchHashes](batch_hashes^)
                swap(self.hashes, ready)
                hashes = _U32P(unsafe_from_address=Int(self.hashes.value().values.unsafe_ptr()))
            ref descriptors = desc.value()
            ref data = words.value()
            ctx.enqueue_function[_project_kernel](
                Int64(n), Int32(d), Int32(raw_width), Int32(width), raw.unsafe_ptr(), hashes,
                descriptors.unsafe_ptr(), data.unsafe_ptr(), self.x.unsafe_ptr(),
                grid_dim=(n * width + _TPB - 1) // _TPB, block_dim=_TPB,
            )
        except e:
            ctx.synchronize()
            raise e^

    def check_categories(mut self, categories: List[Int32], n: Int) raises:
        if n > 0 and self.hashes:
            self.hashes.value().check(categories)


struct CatBoostDeviceFeatures(Movable):
    var categories: List[Int32]
    var raw_width: Int
    var width: Int
    var codes: Bool  # lane w1060: `CatBoostFeatures.codes`
    var descriptors: Optional[DeviceBuffer[DType.int32]]
    var words: Optional[DeviceBuffer[DType.uint64]]
    var numeric_columns: Optional[DeviceBuffer[DType.int32]]

    def __init__(out self, ctx: DeviceContext, plan: CatBoostFeatures) raises:
        self.categories = plan.categories.copy()
        self.raw_width = plan.raw_width
        self.width = plan.width()
        self.codes = plan.codes
        self.descriptors = Optional[DeviceBuffer[DType.int32]]()
        self.words = Optional[DeviceBuffer[DType.uint64]]()
        self.numeric_columns = Optional[DeviceBuffer[DType.int32]]()
        if len(plan.descriptors) != 0:
            self.descriptors = ctx.enqueue_create_buffer[DType.int32](len(plan.descriptors))
            self.words = ctx.enqueue_create_buffer[DType.uint64](len(plan.words))
            ctx.enqueue_copy(dst_buf=self.descriptors.value(), src_ptr=_I32P(unsafe_from_address=Int(plan.descriptors.unsafe_ptr())))
            ctx.enqueue_copy(dst_buf=self.words.value(), src_ptr=_U64P(unsafe_from_address=Int(plan.words.unsafe_ptr())))
            if len(plan.categories) != 0:
                self.numeric_columns = ctx.enqueue_create_buffer[DType.int32](len(plan.categories))
                ctx.enqueue_copy(dst_buf=self.numeric_columns.value(),
                                 src_ptr=_I32P(unsafe_from_address=Int(self.categories.unsafe_ptr())))

    def project(mut self, ctx: DeviceContext, x_addr: Int, n: Int, d: Int,
                keys_addr: Int, info_addr: Int, keyed: Int) raises -> CatBoostProjectedBatch:
        if d < self.raw_width:
            raise Error("ValueError: CatBoost input has too few features")
        return CatBoostProjectedBatch(ctx, self.categories, self.descriptors, self.words, self.numeric_columns,
                                      self.raw_width, self.width, x_addr, n, d, keys_addr, info_addr, keyed,
                                      self.codes)
