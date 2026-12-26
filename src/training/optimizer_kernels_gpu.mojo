# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Pure native GPU optimizer dispatch over the existing tuned operations."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import neural_ctx
from training.optimizer_kernels import OptKernels
from training.dev_tensors import IDN_TRAIN_DEV_TENSORS, train_dev_free, train_dev_alloc, train_dev_put, train_dev_get
from training.optimizer_device_plan import optimizer_device_plan
from training.optimizer_public_common import PublicStep, PublicStepOut
from training.optimizer_public import (
    public_step, public_io, public_clip, public_clip_device, public_accumulate, public_accumulate_lent, resident_download,
    resident_upload, resident_open, resident_close,
)
from core.device_lent import is_lent_word
from core.science_ctx_slots import TRAINING_CTX_SLOT

comptime _NEURAL_CTX = TRAINING_CTX_SLOT


struct GpuOptKernels(OptKernels):
    @staticmethod
    def open(count: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        return resident_open(ctx, count)

    @staticmethod
    def close(handle: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        return resident_close(ctx, handle)

    @staticmethod
    def free_device(handle: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        train_dev_free(ctx, handle)
        return 0

    @staticmethod
    def device_available() -> Bool:
        return IDN_TRAIN_DEV_TENSORS

    @staticmethod
    def allocate_device(count: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        return train_dev_alloc(ctx, count)

    @staticmethod
    def upload_device(handle: Int, address: Int, count: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        train_dev_put(ctx, handle, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count)
        return count

    @staticmethod
    def download_device(handle: Int, address: Int, count: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        train_dev_get(ctx, handle, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count)
        return count

    @staticmethod
    def is_host() -> Bool:
        return False

    @staticmethod
    def step(req: PublicStep) raises -> PublicStepOut:
        var ctx = neural_ctx[_NEURAL_CTX]()
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
            # amsgrad's own route (a `fast` library only); one Bool test per step, the flag resolved at construction
            from training.amsgrad_step_fast import amsgrad_public_step
            if req.amsgrad:
                return amsgrad_public_step(ctx, optimizer_device_plan(), req)
        return public_step(ctx, req)

    @staticmethod
    def io(req: PublicStep, op_code: Int, tensor: Int) raises -> Tuple[Int, Int]:
        var ctx = neural_ctx[_NEURAL_CTX]()
        return public_io(ctx, req, op_code, tensor)

    @staticmethod
    def clip(addrs: List[Int], nbytes: List[Int], max_norm: Float32, refuse_nonfinite: Bool,
             on_device: Bool) raises -> Tuple[Float32, Float32]:
        var ctx = neural_ctx[_NEURAL_CTX]()
        if on_device:
            return public_clip_device(ctx, addrs, nbytes, max_norm, refuse_nonfinite)
        return public_clip(ctx, addrs, nbytes, max_norm, refuse_nonfinite)

    @staticmethod
    def accumulate(in_addrs: List[Int], nbytes: List[Int], out_addrs: List[Int], a_count: Int, tokens: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        for k in range(len(out_addrs)):  # small-loop(to the first tensor that holds an element: the first one)
            if nbytes[k] > 0:
                if is_lent_word(out_addrs[k]):  # (lane w923) a tensor was lent on the device: every answer stays there
                    return public_accumulate_lent(ctx, in_addrs, nbytes, out_addrs, a_count, tokens)
                break
        return public_accumulate(ctx, in_addrs, nbytes, out_addrs, a_count, tokens)

    @staticmethod
    def download(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        return resident_download(ctx, handle, m_addr, v_addr, n)

    @staticmethod
    def upload(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
        var ctx = neural_ctx[_NEURAL_CTX]()
        return resident_upload(ctx, handle, m_addr, v_addr, n)
