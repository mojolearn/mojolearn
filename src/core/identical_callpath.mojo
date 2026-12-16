# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Experimental opt-in vendor-neutral storage and completion for any GPU algorithm.

No math, replacement kernels, implicit zeroing, global cache, or hidden queue.
Existing algorithms enqueue their exact kernels against the typed device slots.
Public calls require serialized host ownership. Never mutate internal banks.
"""
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer


struct CallBufferBank[dtype: DType](Movable):
    var device: List[DeviceBuffer[Self.dtype]]
    var upload_host: List[HostBuffer[Self.dtype]]
    var download_host: List[HostBuffer[Self.dtype]]
    var sizes: List[Int]
    var staged: List[Bool]
    var uploaded: List[Bool]
    var requested: List[Bool]
    var ready: List[Bool]

    def __init__(out self):
        self.device = List[DeviceBuffer[Self.dtype]]()
        self.upload_host = List[HostBuffer[Self.dtype]]()
        self.download_host = List[HostBuffer[Self.dtype]]()
        self.sizes = List[Int]()
        self.staged = List[Bool]()
        self.uploaded = List[Bool]()
        self.requested = List[Bool]()
        self.ready = List[Bool]()

    def check(self, index: Int) raises:
        if index < 0 or index >= len(self.sizes):
            raise Error("call buffer index out of range")

    def reserve(mut self, ctx: DeviceContext, count: Int) raises -> Int:
        if count < 0:
            raise Error("negative call buffer extent")
        var index = len(self.sizes)
        self.device.append(ctx.enqueue_create_buffer[Self.dtype](max(count, 1)))
        self.upload_host.append(ctx.enqueue_create_host_buffer[Self.dtype](max(count, 1)))
        self.download_host.append(ctx.enqueue_create_host_buffer[Self.dtype](max(count, 1)))
        self.sizes.append(count)
        self.staged.append(False)
        self.uploaded.append(False)
        self.requested.append(False)
        self.ready.append(False)
        # Allocation completion is a setup boundary, never a warmed call.
        ctx.synchronize()
        return index

    def stage(mut self, index: Int, values: List[Scalar[Self.dtype]]) raises:
        self.check(index)
        if len(values) != self.sizes[index]:
            raise Error("call buffer shape mismatch")
        for i in range(len(values)):
            self.upload_host[index].unsafe_ptr()[i] = values[i]
        self.staged[index] = True

    def begin(mut self):
        for i in range(len(self.sizes)):
            self.uploaded[i] = False
            self.requested[i] = False
            self.ready[i] = False

    def upload(mut self, ctx: DeviceContext, index: Int) raises:
        self.check(index)
        if not self.staged[index] or self.uploaded[index]:
            raise Error("upload requires staged data and one submission per batch")
        self.uploaded[index] = True
        if self.sizes[index] > 0:
            ctx.enqueue_copy(dst_buf=self.device[index],
                             src_ptr=self.upload_host[index].unsafe_ptr())

    def readback(mut self, ctx: DeviceContext, index: Int) raises:
        self.check(index)
        if self.requested[index]:
            raise Error("one readback per buffer per batch")
        self.requested[index] = True
        if self.sizes[index] > 0:
            ctx.enqueue_copy(dst_ptr=self.download_host[index].unsafe_ptr(),
                             src_buf=self.device[index])

    def complete(mut self):
        for i in range(len(self.sizes)):
            self.ready[i] = self.requested[i]

    def collect(mut self, index: Int, mut result: List[Scalar[Self.dtype]]) raises:
        self.check(index)
        if not self.ready[index] or len(result) != self.sizes[index]:
            raise Error("readback not ready or result shape mismatch")
        for i in range(len(result)):
            result[i] = self.download_host[index].unsafe_ptr()[i]

    def release(mut self):
        self.download_host.clear()
        self.upload_host.clear()
        self.device.clear()


# IdenticalCallSession (the shared-callpath session; it always refused since the opt-in below was deleted, and nothing
# imported it) deleted 2026-12-03 by lane/purge-classical as dead code; recoverable at c5085ac112. Its markers:
# TOMBSTONE: MOJOLEARN_EXPERIMENT_IDENTICAL_CALLPATH (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at d1343040f6.
# Restore: git apply experiments/removed/MOJOLEARN_EXPERIMENT_IDENTICAL_CALLPATH.patch; record in docs/TOMBSTONES.md.
