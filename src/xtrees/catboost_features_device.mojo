# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""GPU preparation of CatBoost's mixed numerical and categorical input.

Device tables live for the model's lifetime. One thread prepares one
output cell using the same unit as the host. The batch owns transfer
storage until the caller synchronizes the prediction stream.
"""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from xtrees.catboost_features import CatBoostFeatures, cb_project_cell, cb_category_hashes

comptime _TPB = 128
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


def _project_kernel(n: Int64, d: Int32, width: Int32, x: _F32P, hashes: _U32P,
                    desc: _I32P, words: _U64P, out: _F32P):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u < Int(n) * Int(width):
        out[unsafe_offset=u] = cb_project_cell(u, Int(n), Int(d), Int(width), x, hashes, desc, words)


struct CatBoostProjectedBatch(Movable):
    var x: DeviceBuffer[DType.float32]
    var raw: DeviceBuffer[DType.float32]
    var hashes: DeviceBuffer[DType.uint32]
    var host_hashes: List[UInt32]

    def __init__(out self, ctx: DeviceContext, categories: List[Int32], mut desc: DeviceBuffer[DType.int32],
                 mut words: DeviceBuffer[DType.uint64], width: Int, x_addr: Int, n: Int, d: Int,
                 keys_addr: Int, info_addr: Int, keyed: Int) raises:
        self.host_hashes = cb_category_hashes(categories, x_addr, n, d, keys_addr, info_addr, keyed)
        self.x = ctx.enqueue_create_buffer[DType.float32](max(1, n * width))
        self.raw = ctx.enqueue_create_buffer[DType.float32](max(1, n * d))
        self.hashes = ctx.enqueue_create_buffer[DType.uint32](max(1, len(self.host_hashes)))
        if n == 0:
            return
        try:
            ctx.enqueue_copy(dst_buf=self.raw, src_ptr=_F32P(unsafe_from_address=x_addr))
            if len(self.host_hashes) > 0:
                ctx.enqueue_copy(dst_buf=self.hashes,
                                 src_ptr=_U32P(unsafe_from_address=Int(self.host_hashes.unsafe_ptr())))
            ctx.enqueue_function[_project_kernel](
                Int64(n), Int32(d), Int32(width), self.raw.unsafe_ptr(), self.hashes.unsafe_ptr(),
                desc.unsafe_ptr(), words.unsafe_ptr(), self.x.unsafe_ptr(),
                grid_dim=(n * width + _TPB - 1) // _TPB, block_dim=_TPB,
            )
        except e:
            ctx.synchronize()
            raise e^


struct CatBoostDeviceFeatures(Movable):
    var categories: List[Int32]
    var raw_width: Int
    var width: Int
    var descriptors: DeviceBuffer[DType.int32]
    var words: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, plan: CatBoostFeatures) raises:
        # Construct only when the imported model actually uses projections.
        self.categories = plan.categories.copy()
        self.raw_width = plan.raw_width
        self.width = plan.width()
        self.descriptors = ctx.enqueue_create_buffer[DType.int32](len(plan.descriptors))
        self.words = ctx.enqueue_create_buffer[DType.uint64](len(plan.words))
        ctx.enqueue_copy(dst_buf=self.descriptors, src_ptr=_I32P(unsafe_from_address=Int(plan.descriptors.unsafe_ptr())))
        ctx.enqueue_copy(dst_buf=self.words, src_ptr=_U64P(unsafe_from_address=Int(plan.words.unsafe_ptr())))

    def project(mut self, ctx: DeviceContext, x_addr: Int, n: Int, d: Int,
                keys_addr: Int, info_addr: Int, keyed: Int) raises -> CatBoostProjectedBatch:
        if d != self.raw_width:
            raise Error("ValueError: CatBoost input width differs from the saved model")
        return CatBoostProjectedBatch(ctx, self.categories, self.descriptors, self.words, self.width,
                                      x_addr, n, d, keys_addr, info_addr, keyed)
