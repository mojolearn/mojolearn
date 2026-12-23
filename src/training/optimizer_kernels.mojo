# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed optimizer operations. Python admission and GIL management stay outside RUN."""
from training.optimizer_public_common import PublicStep, PublicStepOut


trait OptKernels:
    """The typed kernel entries behind the door, one binding's set."""

    @staticmethod
    def open(count: Int) raises -> Int:
        ...

    @staticmethod
    def close(handle: Int) raises -> Int:
        ...

    @staticmethod
    def free_device(handle: Int) raises -> Int:
        ...

    @staticmethod
    def device_available() -> Bool:
        ...

    @staticmethod
    def allocate_device(count: Int) raises -> Int:
        ...

    @staticmethod
    def upload_device(handle: Int, address: Int, count: Int) raises -> Int:
        ...

    @staticmethod
    def download_device(handle: Int, address: Int, count: Int) raises -> Int:
        ...

    @staticmethod
    def is_host() -> Bool:
        ...

    @staticmethod
    def step(req: PublicStep) raises -> PublicStepOut:
        ...

    @staticmethod
    def io(req: PublicStep, op_code: Int, tensor: Int) raises -> Tuple[Int, Int]:
        ...

    @staticmethod
    def clip(addrs: List[Int], nbytes: List[Int], max_norm: Float32, refuse_nonfinite: Bool,
             on_device: Bool) raises -> Tuple[Float32, Float32]:
        """clip_grad_norm_; `refuse_nonfinite` False is torch's error_if_nonfinite=False (lane w642); `on_device`: the
        addresses are this column's device memory (lane w701b)."""
        ...

    @staticmethod
    def accumulate(
        in_addrs: List[Int], nbytes: List[Int], out_addrs: List[Int], a_count: Int, tokens: Int
    ) raises -> Int:
        ...

    @staticmethod
    def download(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
        ...

    @staticmethod
    def upload(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
        ...


