# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW FILTERS' PROGRAMS (lane w753, 2026-12-23): one call of a scipy.ndimage filter as a short list of passes
over whole arrays, formed ONCE per call from the lengths and the parameters (never from the data) and run by either
column (image/ndi_device.mojo, image/host/ndi_host.mojo), so both do the same passes in the same order.

A pass reads one buffer and writes another: a filter along one axis, a filter over a footprint, an elementwise step
(image/ndi_body.mojo), a mask's choice between two buffers, or a window repeated until nothing changes. Buffers 0 ..
inputs - 1 hold the inputs at the start; `answer` is the buffer the result is in.
The boundary mode, the taps and the footprint are settled here, outside every loop over elements. No GPU import."""
from image.image_plan import img_gauss_kernel
from image.ndi_body import (
    NDI_LINE_EVEN, NDI_LINE_ODD, NDI_LINE_TAPS, NDI_RANK_FEW, NDI_WINDOW_RANK_FEW, NDI_WINDOW_RANK_MANY,
)

comptime NDI_PASS_LINE = 0
comptime NDI_PASS_WINDOW = 1
comptime NDI_PASS_BLEND = 2
comptime NDI_PASS_KEEP = 3  # dst keeps its word where the mask is not 0 and takes src's elsewhere
comptime NDI_PASS_SETTLE = 4  # a window from src to dst and back (each with its mask) until a step changes no truth

#: The steps of a settling pass between two reads of its one flag (even: the last step writes src's buffer).
comptime NDI_SETTLE_STEPS = 8
#: A window that grows or shrinks an array settles within as many steps as it has elements; one that turns it over never
#: does (scipy repeats it for ever).
comptime NDI_UNSETTLED = "ValueError: mojolearn.ndimage: iterations below 1 repeat until nothing changes, and this structure never settles on this input"


@fieldwise_init
struct NdiPass(ImplicitlyCopyable, Movable):
    """One pass: `what` (NDI_PASS_*), its `kind` (NDI_LINE_* / NDI_WINDOW_* / NDI_BLEND_*), the buffers read and written.
    A line filter: `size` taps, `lead` (size // 2 + origin), the axis' `stride` and length `span`, its weights from
    `values`. A window: `size` kept elements, the rank `lead` picks, its words from `words`, its values from `values`.
    `mask`: the buffer of a KEEP's or a SETTLE's mask (-1: none)."""
    var what: Int
    var kind: Int
    var src: Int
    var dst: Int
    var size: Int
    var lead: Int
    var stride: Int
    var span: Int
    var words: Int
    var values: Int
    var fmode: Int
    var mask: Int


@fieldwise_init
struct NdiWindow(Copyable, Movable):
    """A footprint over the whole array's axes: its lengths, each kept element's place in it (row-major) and the
    element's weight or value (empty: zeros)."""
    var lengths: List[Int]
    var kept: List[Int]
    var values: List[Float32]


struct NdiProgram(Movable):
    var dims: List[Int]
    var strides: List[Int]
    var n: Int
    var cval: Float32
    var passes: List[NdiPass]
    var words: List[Int32]  # the windows' words (image/ndi_body.mojo THE WINDOW'S WORDS)
    var values: List[Float32]  # the weights and the values
    var buffers: Int  # buffers the passes use, the inputs' included
    var answer: Int
    var latest: Int  # the latest window pass

    def __init__(out self, dims: List[Int], cval: Float64, inputs: Int = 1):
        self.dims = dims.copy()
        self.strides = List[Int](length=len(dims), fill=1)
        var n = 1
        for a in range(len(dims) - 1, -1, -1):  # small-loop(the array's axes)
            self.strides[a] = n
            n *= dims[a]
        self.n = n
        self.cval = Float32(cval)
        self.passes = List[NdiPass]()
        self.words = List[Int32]()
        self.values = List[Float32]()
        self.buffers = inputs
        self.answer = 0
        self.latest = 0

    def _add(mut self, p: NdiPass):
        self.passes.append(p)
        self.buffers = max(self.buffers, p.dst + 1)
        self.answer = p.dst

    def line(mut self, kind: Int, src: Int, dst: Int, axis: Int, size: Int, origin: Int, fmode: Int, values: Int = 0):
        """A filter of `size` taps along `axis`: tap k reads position i - origin - size // 2 + k."""
        self._add(NdiPass(NDI_PASS_LINE, kind, src, dst, size, size // 2 + origin, self.strides[axis], self.dims[axis],
                          0, values, fmode, -1))

    def weighted_line(mut self, src: Int, dst: Int, axis: Int, weights: List[Float32], origin: Int, fmode: Int):
        """scipy `correlate1d`: symmetric and antisymmetric weights of an odd count take the paired sum, as scipy's do."""
        var size = len(weights)
        var even = size % 2 == 1
        var odd = even
        for k in range(size // 2):  # driver-loop: over the filter's taps (a parameter, not data)
            if weights[k] != weights[size - 1 - k]:
                even = False
            if weights[k] != -weights[size - 1 - k]:
                odd = False
        if odd and weights[size // 2] != Float32(0):
            odd = False
        var at = len(self.values)
        for k in range(size):  # driver-loop: over the filter's taps (a parameter, not data)
            self.values.append(weights[k])
        self.line(NDI_LINE_EVEN if even else (NDI_LINE_ODD if odd else NDI_LINE_TAPS), src, dst, axis, size, origin,
                  fmode, at)

    def gaussian_line(mut self, src: Int, dst: Int, axis: Int, sigma: Float64, order: Int, radius: Int, fmode: Int):
        self.weighted_line(src, dst, axis, img_gauss_kernel(sigma, order, radius), 0, fmode)

    def window(mut self, kind: Int, src: Int, dst: Int, w: NdiWindow, origins: List[Int], fmode: Int, pick: Int = 0):
        """A filter over a footprint: its element k (place p in the footprint) reads the array at
        i - origin - length // 2 + p on each axis."""
        var rank = len(self.dims)
        var m = len(w.kept)
        var at = len(self.words)
        for a in range(rank):  # small-loop(the array's axes)
            self.words.append(Int32(self.dims[a]))
        for a in range(rank):  # small-loop(the array's axes)
            self.words.append(Int32(self.strides[a]))
        for _ in range(2 * rank):  # small-loop(the array's axes): the offsets' ranges, found below
            self.words.append(Int32(0))
        var values = len(self.values)
        for k in range(m):  # driver-loop: over the footprint's kept elements (a parameter, not data)
            var rest = w.kept[k]
            var row = len(self.words)
            for _ in range(rank + 1):  # small-loop(the array's axes)
                self.words.append(Int32(0))
            var flat = 0
            for a in range(rank - 1, -1, -1):  # small-loop(the array's axes)
                var off = rest % w.lengths[a] - w.lengths[a] // 2 - origins[a]
                rest = rest // w.lengths[a]
                flat += off * self.strides[a]
                self.words[row + a] = Int32(off)
                if k == 0 or Int32(off) < self.words[at + 2 * rank + a]:
                    self.words[at + 2 * rank + a] = Int32(off)
                if k == 0 or Int32(off) > self.words[at + 3 * rank + a]:
                    self.words[at + 3 * rank + a] = Int32(off)
            self.words[row + rank] = Int32(flat)
            self.values.append(w.values[k] if len(w.values) > 0 else Float32(0))
        self.latest = len(self.passes)
        self._add(NdiPass(NDI_PASS_WINDOW, kind, src, dst, m, pick, 1, 1, at, values, fmode, -1))

    def again(mut self, src: Int, dst: Int):
        """The latest window once more from another buffer, its words shared."""
        var p = self.passes[self.latest]
        p.src = src
        p.dst = dst
        self._add(p)

    def keep(mut self, src: Int, dst: Int, mask: Int):
        """Outside the mask (-1: there is none) dst takes src's words."""
        if mask >= 0:
            self._add(NdiPass(NDI_PASS_KEEP, 0, src, dst, 1, 0, 1, 1, 0, 0, 0, mask))

    def settle(mut self, mask: Int):
        """The latest window repeated until a step changes no element's truth, each step's words kept outside the mask."""
        self.passes[self.latest].what = NDI_PASS_SETTLE
        self.passes[self.latest].mask = mask

    def ranked(mut self, src: Int, dst: Int, w: NdiWindow, origins: List[Int], fmode: Int, pick: Int):
        """The element of rank `pick` (from 0) of each window."""
        self.window(NDI_WINDOW_RANK_FEW if len(w.kept) <= NDI_RANK_FEW else NDI_WINDOW_RANK_MANY, src, dst, w, origins,
                    fmode, pick)

    def blend(mut self, kind: Int, dst: Int, src: Int):
        """dst = f(dst, src), element by element (`src` is another buffer than `dst`)."""
        self._add(NdiPass(NDI_PASS_BLEND, kind, src, dst, 1, 0, 1, 1, 0, 0, 0, -1))
