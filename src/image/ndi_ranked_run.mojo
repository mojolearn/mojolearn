# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RANK FILTER'S RUN ON A COLUMN (out of signal/samples_fn_entry.mojo unchanged, lane w860, 2026-12-25): a program of one rank
pass (image/ndi_program.mojo) over float32 or float64 words, as scipy.signal's order_filter, medfilt and medfilt2d ask it
through image/seam_ndi.mojo. Imported by that seam's single form and by the image unit's root. No state.

`lent` (lane w912): `src` and `dst` are device memory on the session's queue, which this family runs on
(core/session_queue.mojo IMAGE_CTX_SLOT): the array is read where it lies, the answer written, published and waited for
there. The same program, passes and kernel."""
from image.host.ndi_host import ndi_rank_host64, ndi_run_host
from image.ndi_device import ndi_rank_device64, ndi_run_device
from image.ndi_program import NdiProgram


def ndi_ranked_run[DEVICE: Bool](src: Int, program: NdiProgram, single: Bool, dst: Int, lent: Bool = False) raises:
    """`program` over the caller's words at `src` into `dst`, program.n of each: float32 (`single`) or float64 ones."""
    comptime if DEVICE:
        if single:
            ndi_run_device([src], program, dst, lent, lent)
        else:
            ndi_rank_device64(src, program, Float64(0), dst, lent, lent)
    else:
        if single:
            ndi_run_host([src], program, dst)
        else:
            ndi_rank_host64(src, program, Float64(0), dst)
