# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.ndimage's RANK FILTER, ASKED BY scipy.signal's (lane w860, 2026-12-25): SciPy's order_filter, medfilt and medfilt2d are
its rank_filter, and so are these (signal/samples_fn_entry.mojo): one program of one pass, run by the image family
(image/ndi_ranked_run.mojo), reached here ONCE PER CALL, so the `filters` library compiles none of the window filters' loops
and kernels.

In the single library the function here is that call. A split build stages capi/split/front/image/seam_ndi.mojo over this file:
the same name, one call of the image unit (capi/split/unit_image.mojo answers SEAM_NDI_RANKED, core/seam_ids_series.mojo).

COST (Care): once per call of the three functions; the run walks the whole array."""
from image.ndi_program import NdiProgram
from image.ndi_ranked_run import ndi_ranked_run


@always_inline
def seam_ndi_ranked[DEVICE: Bool](src: Int, program: NdiProgram, single: Bool, dst: Int, lent: Bool = False) raises:
    """`program` over the caller's words at `src` into `dst`: float32 (`single`) or float64 ones. `lent`: both are device
    memory on the session's queue (image/ndi_ranked_run.mojo)."""
    ndi_ranked_run[DEVICE](src, program, single, dst, lent)
