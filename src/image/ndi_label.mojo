# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CONNECTED FEATURES IN ANY NUMBER OF DIMENSIONS (lane w753a, 2026-12-23): scipy.ndimage's label past the three
dimensions medimg's own region kernels hold (medimg/region_body.mojo, which serve one to three as before), one element's
arithmetic written once for the kernels (image/ndi_label_device.mojo) and the host loops (image/host/ndi_label_host.mojo).

Each element that is not 0 starts with its own number and takes the least of its neighbours' and then of the element that
number names, every element at once, until none changes. The structure is the same turned about its centre, so the least
number spreads both ways along every path and the steps end with each feature's elements all holding the number of its
first element in row-major order: one answer whatever the order of the threads. An element that still holds its own
number is a feature's first; numbering those in order gives scipy's labels, which count the features as a scan of the
array first meets them.

The operations of the medimg table that run it (medimg/plan.mojo 15 and 16) take their words here."""
from image.ndi_binary import NdiElement
from image.ndi_body import NDI_MAX_RANK, ndi_window_inside
from image.ndi_program import NdiProgram, NdiWindow
from image.resample_body import IMG_FMODE_CONSTANT, ImgI32Ptr

#: The number of an element that is 0: above every other.
comptime NDI_LABEL_NONE = Int32(2147483647)


@always_inline
def ndi_label_start(v: Float32, t: Int) -> Int32:
    return Int32(t) if v != Float32(0) else NDI_LABEL_NONE


@always_inline
def ndi_label_point(src: ImgI32Ptr, g: ImgI32Ptr, rank: Int, m: Int, t: Int) -> Int32:
    """Element t's number after a step. `g`: the neighbours (image/ndi_body.mojo THE WINDOW'S WORDS)."""
    var least = src[unsafe_offset=t]
    if least == NDI_LABEL_NONE:
        return least
    var c = Array[Int, NDI_MAX_RANK](fill=0)
    var inside = ndi_window_inside(g, rank, t, c)
    for k in range(m):  # small-loop(the structure's elements)
        var row = 4 * rank + k * (rank + 1)
        var held = True
        if not inside:
            for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
                var j = c[a] + Int(g[unsafe_offset=row + a])
                if j < 0 or j >= Int(g[unsafe_offset=a]):
                    held = False
        if held:
            least = min(least, src[unsafe_offset=t + Int(g[unsafe_offset=row + rank])])
    return min(least, src[unsafe_offset=Int(least)])


def ndi_label_words(dims: List[Int], kept: List[Bool]) -> List[Int]:
    """The words of the label operation: the rank, the neighbours' number and their window's words; `kept`: the elements
    of the 3^rank structure."""
    var rank = len(dims)
    var places = List[Int]()
    for k in range(len(kept)):  # driver-loop: over a structure's elements (a parameter, not data)
        if kept[k] and k != len(kept) // 2:
            places.append(k)
    var words: List[Int] = [rank, len(places)]
    var p = NdiProgram(dims, Float64(0))
    p.window(0, 0, 1, NdiWindow(List[Int](length=rank, fill=3), places^, List[Float32]()),
             List[Int](length=rank, fill=0), IMG_FMODE_CONSTANT)
    for k in range(len(p.words)):  # driver-loop: over the window's words (a parameter, not data)
        words.append(Int(p.words[k]))
    return words^


struct NdiLabelPlan(Movable):
    """The label operation's words, read back."""
    var rank: Int
    var count: Int
    var n: Int
    var words: List[Int32]

    def __init__(out self, p: List[Int]):
        self.rank = p[0]
        self.count = p[1]
        self.words = List[Int32](capacity=len(p) - 2)
        for k in range(2, len(p)):  # driver-loop: over the window's words (a parameter, not data)
            self.words.append(Int32(p[k]))
        self.n = 1
        for a in range(self.rank):  # small-loop(rank <= NDI_MAX_RANK)
            self.n *= Int(self.words[a])


def ndi_fill_words(dims: List[Int], e: NdiElement) -> List[Int]:
    """The words of the fill operation: the two ranks, the array's lengths, then the structure's axes, lengths, origins
    and elements."""
    var words: List[Int] = [len(dims), len(e.axes)]
    words.extend(dims.copy())
    words.extend(e.axes.copy())
    words.extend(e.lengths.copy())
    words.extend(e.origins.copy())
    for k in range(len(e.kept)):  # driver-loop: over a structure's elements (a parameter, not data)
        words.append(1 if e.kept[k] else 0)
    return words^


def _part(p: List[Int], first: Int, count: Int) -> List[Int]:
    var found = List[Int](capacity=count)
    for k in range(count):  # small-loop(at most NDI_MAX_RANK words)
        found.append(p[first + k])
    return found^


def ndi_fill_dims(p: List[Int]) -> List[Int]:
    """The array's lengths of the fill operation's words."""
    return _part(p, 2, p[0])


def ndi_fill_element(p: List[Int]) -> NdiElement:
    """The structure of the fill operation's words."""
    var n = p[1]
    var at = 2 + p[0]
    var kept = List[Bool]()
    for k in range(at + 3 * n, len(p)):  # driver-loop: over a structure's elements (a parameter, not data)
        kept.append(p[k] != 0)
    return NdiElement(_part(p, at, n), _part(p, at + n, n), kept^, _part(p, at + 2 * n, n))
