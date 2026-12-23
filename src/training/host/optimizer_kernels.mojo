# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Pure native host optimizer dispatch with existing update and ownership rules."""
from training.optimizer_kernels import OptKernels
from training.optimizer_public_common import PublicStep, PublicStepOut
from training.host.optimizer_public_host import (
    public_step_host, public_io_host, public_clip_host, public_accumulate_host, host_download, host_upload,
    host_open, host_close,
)


struct HostOptKernels(OptKernels):
    @staticmethod
    def open(count: Int) raises -> Int:
        return host_open(count)

    @staticmethod
    def close(handle: Int) raises -> Int:
        return host_close(handle)

    @staticmethod
    def free_device(handle: Int) raises -> Int:
        raise Error("RuntimeError: optimizer: a CPU-only install has no device tensor allocation")

    @staticmethod
    def device_available() -> Bool:
        return False

    @staticmethod
    def allocate_device(count: Int) raises -> Int:
        raise Error("RuntimeError: this build has no training device arrays (identical GPU builds only)")

    @staticmethod
    def upload_device(handle: Int, address: Int, count: Int) raises -> Int:
        raise Error("RuntimeError: this build has no training device arrays (identical GPU builds only)")

    @staticmethod
    def download_device(handle: Int, address: Int, count: Int) raises -> Int:
        raise Error("RuntimeError: this build has no training device arrays (identical GPU builds only)")

    @staticmethod
    def is_host() -> Bool:
        return True

    @staticmethod
    def step(req: PublicStep) raises -> PublicStepOut:
        return public_step_host(req)

    @staticmethod
    def io(req: PublicStep, op_code: Int, tensor: Int) raises -> Tuple[Int, Int]:
        return public_io_host(req, op_code, tensor)

    @staticmethod
    def clip(addrs: List[Int], nbytes: List[Int], max_norm: Float32, refuse_nonfinite: Bool,
             on_device: Bool) raises -> Tuple[Float32, Float32]:
        if on_device:
            # (never reached from the function call, which refuses a device tensor first: core/device_array_rule.mojo)
            raise Error("RuntimeError: clip_grad_norm_: the CPU library reads host arrays only")
        return public_clip_host(addrs, nbytes, max_norm, refuse_nonfinite)

    @staticmethod
    def accumulate(in_addrs: List[Int], nbytes: List[Int], out_addrs: List[Int], a_count: Int, tokens: Int) raises -> Int:
        return public_accumulate_host(in_addrs, nbytes, out_addrs, a_count, tokens)

    @staticmethod
    def download(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
        return host_download(handle, m_addr, v_addr, n)

    @staticmethod
    def upload(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
        return host_upload(handle, m_addr, v_addr, n)
