# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The medimg table's morphology operation (medimg/plan.mojo operation 8) as ndimage's program (lane w753, 2026-12-23):
its offset codes are the places of a 3 x 3 x 3 structure in row-major order, so the operation is
image/ndi_binary.mojo's, the one binary morphology of the library, on either column (medimg/region_device.mojo,
medimg/host/region_host.mojo). ndimage.binary_erosion and its neighbours call that program themselves
(image/ndi_binary_entry.mojo); the pinned SciPy fixtures of checks/oracle_fixtures/medimg reach it here. No GPU import."""
from image.ndi_binary import NdiElement, ndi_morphology_program
from image.ndi_program import NdiProgram
from medimg.plan import (
    MI_MORPH_CLOSE, MI_MORPH_ERODE, MI_MORPH_OPEN, MedimgRegion, RW_BORDER, RW_ITERATIONS, RW_KIND,
)


def medimg_morph_program(p: List[Int]) raises -> NdiProgram:
    """The program of operation 8's words. Once per call."""
    var r = MedimgRegion(p)
    var kept = List[Bool](length=27, fill=False)
    for k in range(r.n_off):  # small-loop(at most MI_MAX_OFFSETS codes)
        kept[Int(r.offs[k])] = True
    var axes: List[Int] = [0, 1, 2]
    var lengths: List[Int] = [3, 3, 3]
    var origins: List[Int] = [0, 0, 0]
    var kind = p[RW_KIND]
    return ndi_morphology_program(
        [r.d0, r.d1, r.d2], NdiElement(axes^, lengths^, kept^, origins^),
        kind == MI_MORPH_ERODE or kind == MI_MORPH_OPEN, kind == MI_MORPH_OPEN or kind == MI_MORPH_CLOSE,
        p[RW_ITERATIONS], p[RW_BORDER] != 0, False)
