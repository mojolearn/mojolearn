# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A VERIFY LANE'S DEVICE ARRAY (lane w703a, 2026-12-26; core/verify_types.mojo VERIFY_ARRAY_DEVICE): a caller's CUDA /
ROCm float32 vector, as a PyTorch gradient on the GPU is, made by the verify itself from the lane's host words: a
resident tensor of the sequence context (sequence/seq_tensor.mojo: the one store of caller-visible device vectors),
which core/verify_run.mojo hands to the call as a DLPack tensor on that device. Reached through core/seam_verify.mojo
`seam_verify_lend` only (the split build: the evidence unit, never a product unit). On the CPU library and on Metal, whose
arrays no C caller can lend, nothing is made and the caller hands the host array: the lane has the same answer on every
column. Once per such array per verify call.
Lane w1043 (a Program's run on device arrays, which those two columns do not run): `how` the vector is written
(core/seam_ids_verify.mojo VERIFY_LEND_*: a copy, a kernel, or sequence/verify_late_writer.mojo's second stream), the read
of an output the core allocated, and whether the second stream has run."""
from core.device_route import VENDOR_METAL
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.seam_ids_verify import VERIFY_LEND_KERNEL, VERIFY_LEND_LATE, VERIFY_LEND_READ_AT, VERIFY_LEND_DONE
from sequence.seq_tensor import seq_tensor_alloc, seq_tensor_download, seq_tensor_free, seq_tensor_ptr, seq_tensor_upload
from sequence.seq_tensor import seq_tensor_adopt, seq_tensor_disown
# (its kernels are compiled in the libraries that launch them: the branch below that a CPU or Metal library does not take)
from sequence.verify_late_writer import late_done, late_end, late_write, own_stream_write


def verify_lend(source: Int, n: Int, handle: Int, how: Int, lent: MutPointer[Int, MutUntrackedOrigin]) raises:
    """`handle` 0: a device vector of the n floats at host address `source`: lent[0] its handle, lent[1] its device
    address, lent[2] the vendor (core/device_route.mojo VENDOR_*); all 0 where no device array can be lent. `how`
    VERIFY_LEND_KERNEL: written by a kernel on the library's own stream, then synchronized; VERIFY_LEND_LATE: zeros,
    until a kernel queued on a second stream writes the floats, lent[3] that stream's handle; else copied. Otherwise
    `lent` is not written: with `source` 0 that vector is freed (after the queue drains, and the second stream); else its n
    floats are read back into `source` (lane w703b: an array the call wrote in place on the device, judged as a host one
    is). VERIFY_LEND_READ_AT: `handle` is the device ADDRESS of n floats another owner holds, read into `source`.
    VERIFY_LEND_DONE: lent[0] is 1 when the second stream that writes vector `handle` has run, else 0."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        if handle == 0:
            lent[unsafe_offset=0] = 0
            lent[unsafe_offset=1] = 0
            lent[unsafe_offset=2] = 0
    else:
        var hold = DeviceWorkHold(device_work_entry_root0())
        if how == VERIFY_LEND_READ_AT:
            var adopted = List[Int](length=1, fill=seq_tensor_adopt(handle, n))
            try:
                _ = seq_tensor_download(adopted[0], source, n)
            except error:
                seq_tensor_disown(adopted)
                raise error^
            seq_tensor_disown(adopted)
        elif how == VERIFY_LEND_DONE:
            lent[unsafe_offset=0] = 1 if late_done(handle) else 0
        elif handle != 0 and source != 0:
            _ = seq_tensor_download(handle, source, n)
        elif handle != 0:
            late_end(handle)
            _ = seq_tensor_free(handle)
        else:
            var made = seq_tensor_alloc(n, False)  # (each branch below writes every word)
            try:
                if how == VERIFY_LEND_LATE:
                    lent[unsafe_offset=3] = late_write(made, n, source)
                elif how == VERIFY_LEND_KERNEL:
                    own_stream_write(made, n, source)
                else:
                    _ = seq_tensor_upload(made, source, n)
                lent[unsafe_offset=1] = Int(seq_tensor_ptr(made, n, "a verify array"))
            except error:
                late_end(made)
                _ = seq_tensor_free(made)
                raise error^
            lent[unsafe_offset=0] = made
            lent[unsafe_offset=2] = MEMBER_ROUTE_VENDOR
        hold.give()
