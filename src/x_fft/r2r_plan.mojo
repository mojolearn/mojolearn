# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed requests of the cosine, sine and Hankel transforms (lane w752, 2026-12-23), made once per call by
x_fft/real_fn_entry.mojo and run by x_fft/host/r2r_host.mojo or x_fft/device/r2r_device.mojo. The arithmetic is
x_fft/r2r_body.mojo's. Arrays are float32 words the caller keeps for the call (a complex array is a real one with a last
axis of 2 that is never transformed)."""
from core.d64_words import D64, D64_ZERO
from x_fft.fft_plan import FFT_MAX_N, FFT_MAX_WORDS
from x_fft.r2r_body import r2r_pass_keep, r2r_pass_length, r2r_pass_source


@fieldwise_init
struct R2rPass(ImplicitlyCopyable, Movable):
    """One axis: its length becomes `n`; the answer is times `scale`."""
    var axis: Int
    var n: Int
    var scale: D64


struct R2rProgram(Movable):
    """A cosine (`sine` False) or sine transform of type `kind` (1 .. 4) over the axes of `passes`, in their order."""
    var in_addr: Int
    var out_addr: Int
    #: lane w880: in_addr and out_addr are device memory (an array lent where it lies, answered there)
    var resident: Bool
    var kind: Int
    var sine: Bool
    var ortho: Bool
    var dims: List[Int]
    var passes: List[R2rPass]

    def __init__(out self, kind: Int, sine: Bool, ortho: Bool, var dims: List[Int]):
        self.in_addr = 0
        self.out_addr = 0
        self.resident = False
        self.kind = kind
        self.sine = sine
        self.ortho = ortho
        self.dims = dims^
        self.passes = List[R2rPass]()


struct R2rLines(Movable):
    """Where one pass's lines are: `outer` blocks of src_len x `inner` values, each line n long after the pass."""
    var outer: Int
    var inner: Int
    var src_len: Int
    var n: Int
    var source: Int
    var keep: Int
    var length: Int

    def __init__(out self, extents: List[Int], one: R2rPass, kind: Int, sine: Bool) raises:
        var outer = 1
        for i in range(one.axis):  # driver-loop: over the axes before the transformed one
            outer *= extents[i]
        var inner = 1
        for i in range(one.axis + 1, len(extents)):  # driver-loop: over the axes after the transformed one
            inner *= extents[i]
        self.outer = outer
        self.inner = inner
        self.src_len = extents[one.axis]
        self.n = one.n
        self.source = r2r_pass_source(kind, sine, one.n)
        self.keep = r2r_pass_keep(kind, sine, one.n)
        self.length = r2r_pass_length(kind, sine, one.n)
        if self.length > FFT_MAX_N:
            raise Error("ValueError: mojolearn.fft: the transform of a line is longer than 2**30 points")
        if 2 * outer * inner * max(self.length, self.src_len) > FFT_MAX_WORDS:
            raise Error("ValueError: mojolearn.fft: the transform needs more than 2**31 - 1 words of work storage")

    def before(self) -> Int:
        """The elements the pass reads."""
        return self.outer * self.source * self.inner

    def spectrum(self) -> Int:
        """The elements the pass answers."""
        return self.outer * self.keep * self.inner

    def after(self) -> Int:
        return self.outer * self.n * self.inner

    def extents(self) -> List[Int]:
        """The pass's array: its lines on axis 1."""
        var d: List[Int] = [self.outer, self.source, self.inner]
        return d^


struct HankelProgram(Movable):
    """scipy.fft.fht (`inverse`: ifht) of `lines` lines of n values; the float64 words are the parameters of
    x_fft/r2r_body.mojo `hankel_coefficient`, `hankel_start` (in_*) and `hankel_finish` (out_*)."""
    var in_addr: Int
    var out_addr: Int
    var resident: Bool  # lane w880: as R2rProgram's
    var lines: Int
    var n: Int
    var inverse: Bool
    var biased: Bool
    var dln: D64
    var xp: D64
    var xm: D64
    var log_step: D64
    var log_scale: D64
    var first: D64
    var in_rate: D64
    var in_shift: D64
    var out_rate: D64
    var out_shift: D64

    def __init__(out self, lines: Int, n: Int, inverse: Bool) raises:
        self.in_addr = 0
        self.out_addr = 0
        self.resident = False
        self.lines = lines
        self.n = n
        self.inverse = inverse
        self.biased = False
        self.dln = D64_ZERO
        self.xp = D64_ZERO
        self.xm = D64_ZERO
        self.log_step = D64_ZERO
        self.log_scale = D64_ZERO
        self.first = D64_ZERO
        self.in_rate = D64_ZERO
        self.in_shift = D64_ZERO
        self.out_rate = D64_ZERO
        self.out_shift = D64_ZERO
        if n > FFT_MAX_N or 4 * lines * n > FFT_MAX_WORDS:
            raise Error("ValueError: mojolearn.fft: the transform needs more than 2**31 - 1 words of work storage")
