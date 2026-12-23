# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BINARY MORPHOLOGY AS PROGRAMS OF PASSES (lane w753, 2026-12-23): an erosion is NDI_WINDOW_ALL over a structure's
elements, a dilation NDI_WINDOW_ANY over the structure read back to front, both reading the program's cval past the
edges; iterations are passes, and below 1 they repeat until nothing changes; where a mask is 0 an element keeps its word
at every iteration. Formed once per call (image/ndi_binary_entry.mojo; medimg/region_device.mojo and
medimg/host/region_host.mojo for the medimg table's morphology operation). No GPU import."""
from image.ndi_admit import ndi_mirrored_origins, ndi_spread, ndi_window
from image.ndi_body import NDI_WINDOW_ALL, NDI_WINDOW_ANY
from image.ndi_program import NdiProgram
from image.resample_body import IMG_FMODE_CONSTANT


@fieldwise_init
struct NdiElement(Copyable, Movable):
    """A structuring element over the filtered axes: its lengths, the elements it keeps (row-major), its origins."""
    var axes: List[Int]
    var lengths: List[Int]
    var kept: List[Bool]
    var origins: List[Int]


def ndi_element_pass(mut p: NdiProgram, e: NdiElement, one: Bool, mirrored: Bool, src: Int, dst: Int):
    """One window over the element: whether one (`one`) or all of its places on the array hold a value that is not 0."""
    var rank = len(p.dims)
    var origins = ndi_mirrored_origins(e.lengths, e.origins) if mirrored else e.origins.copy()
    p.window(NDI_WINDOW_ANY if one else NDI_WINDOW_ALL, src, dst,
             ndi_window(e.lengths, e.kept, 0, Float32(1), e.axes, rank, mirrored),
             ndi_spread(origins, e.axes, rank, 0), IMG_FMODE_CONSTANT)


def ndi_repeated(mut p: NdiProgram, e: NdiElement, grow: Bool, iterations: Int, mask: Int, src: Int, first: Int,
                 second: Int) -> Int:
    """`iterations` dilations (`grow`) or erosions from `src` by way of `first` and `second`, or below 1 until nothing
    changes: the buffer the answer is in."""
    var cur = src
    var to = second if src == first else first
    ndi_element_pass(p, e, grow, grow, cur, to)
    if iterations < 1:
        p.settle(mask)
        return to
    p.keep(cur, to, mask)
    for _ in range(1, iterations):  # driver-loop: over the iterations (a parameter)
        cur = to
        to = second if cur == first else first
        p.again(cur, to)
        p.keep(cur, to, mask)
    return to


def ndi_morphology_program(dims: List[Int], e: NdiElement, shrink_first: Bool, both: Bool, iterations: Int,
                           border: Bool, masked: Bool) -> NdiProgram:
    """An erosion (`shrink_first`) or a dilation of input 0, and with `both` the other after it (an opening, a closing);
    input 1 is the mask when `masked`."""
    var inputs = 2 if masked else 1
    var mask = 1 if masked else -1
    var p = NdiProgram(dims, Float64(1.0 if border else 0.0), inputs)
    var cur = ndi_repeated(p, e, not shrink_first, iterations, mask, 0, inputs, inputs + 1)
    if both:
        _ = ndi_repeated(p, e, shrink_first, iterations, mask, cur, inputs, inputs + 1)
    return p^
