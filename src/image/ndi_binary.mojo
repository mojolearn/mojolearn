# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BINARY MORPHOLOGY AS PROGRAMS OF PASSES (lane w753, 2026-12-23; uint8 words since lane w753a): any structure, mask,
origin and axes. An erosion is NDI_BINARY_ALL over a structure's elements, a dilation NDI_BINARY_ANY over the structure
read back to front, both reading border_value past the edges; iterations are passes, and below 1 they repeat until
nothing changes; where a mask is 0 an element keeps its word at every iteration.

The programs are image/ndi_program.mojo's lists of passes and window words; every buffer holds uint8 0 / 1, and
image/ndi_binary_device.mojo and image/host/ndi_binary_host.mojo run them with the one body below. What medimg's own
erosion and dilation kernels serve (medimg/region_device.mojo) runs there: image/ndi_binary_entry.mojo decides once per
call. No GPU import."""
from core.fn_entry_kit import FnArray
from image.ndi_admit import ndi_check_origins, ndi_kept, ndi_mirrored_origins, ndi_spread, ndi_window
from image.ndi_body import NDI_MAX_RANK, ndi_window_inside
from image.ndi_program import NDI_PASS_SETTLE, NdiProgram
from image.resample_body import IMG_FMODE_CONSTANT, ImgI32Ptr

comptime NdiU8Ptr = MutPointer[UInt8, MutAnyOrigin]

# ---- a binary pass' kinds
comptime NDI_BINARY_ALL = 0  # a window: 1 when no element is 0 (an erosion; 1 over no element), else 0
comptime NDI_BINARY_ANY = 1  # a window: 1 when an element is not 0 (a dilation; 0 over no element), else 0
comptime NDI_BINARY_WITHOUT = 2  # elementwise, `a` the array written: a where b is 0, else 0
comptime NDI_BINARY_NOT = 3  # 1 where b is 0, else 0
comptime NDI_BINARY_ONES = 4  # 1

#: The steps of a settling pass between two reads of its flags (even: the last step writes src's buffer).
comptime NDI_SETTLE_STEPS = 8
#: A structure that holds its own centre only grows (a dilation) or only shrinks (an erosion) the array, so it settles
#: within as many steps as there are elements. One without can move the array round for ever; scipy never returns then.
comptime NDI_UNSETTLED = "ValueError: mojolearn.ndimage: iterations below 1 repeat until nothing changes, and this structure never settles on this input"


@always_inline
def ndi_binary_point[ANY: Bool](src: NdiU8Ptr, g: ImgI32Ptr, rank: Int, m: Int, border: UInt8, t: Int) -> UInt8:
    """Element `t` of an erosion or (ANY) a dilation over the `m` kept elements of a footprint (image/ndi_body.mojo THE
    WINDOW'S WORDS); `border` is read past the edges. The first element that decides ends the window."""
    var c = Array[Int, NDI_MAX_RANK](fill=0)
    var inside = ndi_window_inside(g, rank, t, c)
    for k in range(m):  # small-loop(the structure's elements, until one decides)
        var row = 4 * rank + k * (rank + 1)
        var held = True
        if not inside:
            for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
                var j = c[a] + Int(g[unsafe_offset=row + a])
                if j < 0 or j >= Int(g[unsafe_offset=a]):
                    held = False
        var v = border
        if held:
            v = src[unsafe_offset=t + Int(g[unsafe_offset=row + rank])]
        if (v != UInt8(0)) == ANY:
            return UInt8(1) if ANY else UInt8(0)
    return UInt8(0) if ANY else UInt8(1)


@always_inline
def ndi_binary_blend[KIND: Int](a: UInt8, b: UInt8) -> UInt8:
    comptime if KIND == NDI_BINARY_WITHOUT:
        return a if b == UInt8(0) else UInt8(0)
    elif KIND == NDI_BINARY_NOT:
        return UInt8(1) if b == UInt8(0) else UInt8(0)
    else:
        return UInt8(1)


@fieldwise_init
struct NdiElement(Copyable, Movable):
    """A structuring element over the filtered axes: its lengths, the elements it keeps (row-major), its origins."""
    var axes: List[Int]
    var lengths: List[Int]
    var kept: List[Bool]
    var origins: List[Int]

    def holds_centre(self) -> Bool:
        """Whether the element an output place reads at that place itself is kept."""
        var at = 0
        for k in range(len(self.lengths)):  # small-loop(the structure's axes)
            at = at * self.lengths[k] + self.lengths[k] // 2 + self.origins[k]
        return self.kept[at]


def ndi_cross(rank: Int, connectivity: Int) -> List[Bool]:
    """scipy `generate_binary_structure`: of 3^rank elements in row-major order the ones at most `connectivity` steps
    from the centre along the axes."""
    var n = 1
    for _ in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        n *= 3
    var kept = List[Bool](length=n, fill=False)
    for k in range(n):  # driver-loop: over a structure's elements (a parameter, not data)
        var rest = k
        var away = 0
        for _ in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
            if rest % 3 != 1:
                away += 1
            rest = rest // 3
        kept[k] = away <= max(connectivity, 1)
    return kept^


def ndi_structure(given: FnArray, axes: List[Int], var origins: List[Int], rank: Int) raises -> NdiElement:
    """The structure given, or the cross of the filtered axes."""
    var n = len(axes)
    if not given.given():
        return ndi_checked(NdiElement(axes.copy(), List[Int](length=n, fill=3), ndi_cross(n, 1), origins^))
    if given.rank() != n:
        if n < rank:
            raise Error("RuntimeError: structure.ndim (" + String(given.rank()) + ") must match len(axes) ("
                        + String(n) + ")")
        raise Error("RuntimeError: structure and input must have same dimensionality")
    if given.count() < 1:
        raise Error("RuntimeError: structure must not be empty")
    return ndi_checked(NdiElement(axes.copy(), given.dims.copy(), ndi_kept(given), origins^))


def ndi_checked(var e: NdiElement) raises -> NdiElement:
    ndi_check_origins(e.lengths, e.origins, "invalid origin")
    return e^


def ndi_element_pass(mut p: NdiProgram, e: NdiElement, one: Bool, mirrored: Bool, src: Int, dst: Int, mask: Int = -1):
    """One window over the element: whether one (`one`) or all of its places on the array hold a value that is not 0.
    An element where buffer `mask` (-1: none) is 0 keeps its word."""
    var rank = len(p.dims)
    var origins = ndi_mirrored_origins(e.lengths, e.origins) if mirrored else e.origins.copy()
    p.window(NDI_BINARY_ANY if one else NDI_BINARY_ALL, src, dst,
             ndi_window(e.lengths, e.kept, 0, Float32(1), e.axes, rank, mirrored),
             ndi_spread(origins, e.axes, rank, 0), IMG_FMODE_CONSTANT)
    p.passes[p.latest].mask = mask


def ndi_settle(mut p: NdiProgram, e: NdiElement):
    """The latest window, over the element, repeated until nothing changes (its source is written then)."""
    p.passes[p.latest].what = NDI_PASS_SETTLE
    p.passes[p.latest].lead = 0 if e.holds_centre() else 1  # 1: the images may cycle


def ndi_fill_program(dims: List[Int], e: NdiElement) -> NdiProgram:
    """scipy `binary_fill_holes`: the dilation of nothing, from past the edges, over the elements the image does not
    hold, turned over. Turned over at every step it is an erosion that starts with every element, reads 0 past the edges
    and leaves the image's elements alone."""
    var p = NdiProgram(dims, Float64(0))
    p.blend(NDI_BINARY_NOT, 1, 0)
    p.blend(NDI_BINARY_ONES, 2, 0)
    ndi_element_pass(p, e, False, True, 2, 3, 1)
    ndi_settle(p, e)
    return p^


def ndi_repeated(mut p: NdiProgram, e: NdiElement, grow: Bool, iterations: Int, mask: Int, src: Int, first: Int,
                 second: Int) -> Int:
    """`iterations` dilations (`grow`) or erosions from `src` by way of `first` and `second`, or below 1 until nothing
    changes (`src` is written then): the buffer the answer is in."""
    var cur = src
    var to = second if src == first else first
    ndi_element_pass(p, e, grow, grow, cur, to, mask)
    if iterations < 1:
        ndi_settle(p, e)
        return to
    for _ in range(1, iterations):  # driver-loop: over the iterations (a parameter)
        cur = to
        to = second if cur == first else first
        p.again(cur, to)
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
