# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A VERIFY LANE'S DEVICE ARRAY (lane w703a, 2026-12-26; core/verify_types.mojo VERIFY_ARRAY_DEVICE): a caller's CUDA /
ROCm float32 vector, as a PyTorch gradient on the GPU is, made by the verify itself from the lane's host words: a
resident tensor of the sequence context (sequence/seq_tensor.mojo: the one store of caller-visible device vectors),
which core/verify_run.mojo hands to the call as a DLPack tensor on that device. Reached through core/seam_verify.mojo
`seam_verify_lend` only (the split build: the evidence unit, never a product unit). On the CPU library and on Metal, whose
arrays no C caller can lend, nothing is made and the caller hands the host array: the lane has the same answer on every
column. Once per such array per verify call."""
from core.device_route import VENDOR_METAL
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from sequence.seq_tensor import seq_tensor_alloc, seq_tensor_download, seq_tensor_free, seq_tensor_ptr, seq_tensor_upload


def verify_lend(source: Int, n: Int, handle: Int, lent: MutPointer[Int, MutUntrackedOrigin]) raises:
    """`handle` 0: a device vector of the n floats at host address `source`: lent[0] its handle, lent[1] its device
    address, lent[2] the vendor (core/device_route.mojo VENDOR_*); all 0 where no device array can be lent. Otherwise
    `lent` is not written: with `source` 0 that vector is freed (after the queue drains); else its n floats are read
    back into `source` (lane w703b: an array the call wrote in place on the device, judged as a host one is)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        if handle == 0:
            lent[unsafe_offset=0] = 0
            lent[unsafe_offset=1] = 0
            lent[unsafe_offset=2] = 0
    else:
        var hold = DeviceWorkHold(device_work_entry_root0())
        if handle != 0 and source != 0:
            _ = seq_tensor_download(handle, source, n)
        elif handle != 0:
            _ = seq_tensor_free(handle)
        else:
            var made = seq_tensor_alloc(n, False)
            try:
                _ = seq_tensor_upload(made, source, n)
                lent[unsafe_offset=1] = Int(seq_tensor_ptr(made, n, "a verify array"))
            except error:
                _ = seq_tensor_free(made)
                raise error^
            lent[unsafe_offset=0] = made
            lent[unsafe_offset=2] = MEMBER_ROUTE_VENDOR
        hold.give()
