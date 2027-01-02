# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""REAL FIELDS AND THEIR FOURIER COEFFICIENTS (lane S15), many at once, on either column: the library's own transform passes
(x_fft/device/fft_device.mojo, x_fft/host/fft_host.mojo), one a grid axis over every field of the call.

TWO FIELDS A TRANSFORM. Two real fields a and b are carried as the one complex field a + i b: their coefficients are added so before an inverse
transform (`Joined`), and taken apart after a forward one by the conjugate symmetry of a real field's (`coefficient_of`):
A_k = (G_k + conj G_-k) / 2 and B_k = (G_k - conj G_-k) / 2i. The pairs are made inside one member of a batch, so what a member answers does not
depend on the others.

THE MODES KEPT, 3 |m| < n on every axis: the two-thirds rule (S. A. Orszag, J. Atmos. Sci. 28 (1971) 1074) with the strict bound, by which the
product of two kept modes never returns as another kept one, and the mode n / 2 of an even n, which has no partner, is never kept.

WHAT A PASS LEAVES BEHIND: a device pass rents two work buffers of its own and looks its tables up, as it does for every caller (x_fft/device/fft_device.mojo
`fft_device_pass`), and hands back the buffers, which the launches still read: held here until their words reach HELD_WORDS, then waited for and freed.
So a step has that one wait every some passes, and none that reads a number. Everything here is over the word W of the call (pkpd/width_steps.mojo), as the
passes are. CARE: a pass an axis, each over all fields; an axis of one point has none.
State: none."""
from max.gpu.host import DeviceBuffer
from core.width_words import unum
from pde.pde_body import pde_coord, pde_extent, pde_freq, pde_pick
from pkpd.width_steps import WPtr, oa, oint, om, os, oword
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords, word_bytes
from x_fft.device.fft_device import fft_device_pass
from x_fft.fft_body import FftWords
from x_fft.fft_plan import FftPassOf
from x_fft.host.fft_host import fft_host_pass

#: the 32-bit words of the passes' work buffers that may wait to be freed: a quarter of a GiB, or the last pass's alone where that is more
comptime HELD_WORDS = 1 << 26


struct FlowGrid[W: DType](Copyable, Movable):
    """A periodic box of `axes` axes as the three extents of pde/pde_body.mojo THE GRID, leading ones of 1. W: the word of its numbers."""

    var axes: Int
    var n0: Int
    var n1: Int
    var n2: Int
    var points: Int
    var wave: SIMD[Self.W, 4]  # 2 pi / length of axes 0, 1, 2

    def __init__(out self, shape: List[Int], length: List[Float64]):
        self.axes = len(shape)
        self.n0 = shape[0] if self.axes == 3 else 1
        self.n1 = shape[self.axes - 2] if self.axes > 1 else 1
        self.n2 = shape[self.axes - 1]
        self.points = self.n0 * self.n1 * self.n2
        self.wave = SIMD[Self.W, 4](unum[Self.W, 0.0]())
        for a in range(self.axes):  # small-loop(the axes)
            self.wave[3 - self.axes + a] = oword[Self.W](6.283185307179586476925286766559 / length[a])

    def extent(self, a: Int) -> Int:
        """The points along axis a of the array."""
        return pde_extent(self.n0, self.n1, self.n2, 3 - self.axes + a)

    def args(self, i4: Int = 0, i5: Int = 0, i6: Int = 0, s3: Scalar[Self.W] = 0) -> StiffArgsOf[Self.W]:  # (0 in either word)
        """What a cell over the modes reads: n, i0 .. i3 and s0 .. s2; the others are the cell's own."""
        return StiffArgsOf[Self.W](n=self.points, i0=self.n0, i1=self.n1, i2=self.n2, i3=self.axes, i4=i4, i5=i5, i6=i6, s0=self.wave[0], s1=self.wave[1],
                         s2=self.wave[2], s3=s3)

    def stacked(self, lines: Int) -> List[Int]:
        """The shape of `lines` fields one behind another."""
        var dims: List[Int] = [lines]
        for a in range(self.axes):  # small-loop(the axes)
            dims.append(self.extent(a))
        return dims^


@always_inline
def mode_kept[W: DType, //](i: Int, g: StiffArgsOf[W]) -> Bool:
    """Whether mode i is kept (module note)."""
    for a in range(3 - g.i3, 3):  # small-loop(the axes)
        var n = pde_extent(g.i0, g.i1, g.i2, a)
        var m = pde_freq(pde_coord(i, g.i1, g.i2, a), n)
        if 3 * m >= n or -3 * m >= n:
            return False
    return True


@always_inline
def mode_wave[W: DType, //](i: Int, g: StiffArgsOf[W], c: Int) -> Scalar[W]:
    """The wavenumber of mode i along direction c: 0 is x, the array's last axis, 1 is y and 2 is z."""
    var a = 2 - c
    var m = pde_freq(pde_coord(i, g.i1, g.i2, a), pde_extent(g.i0, g.i1, g.i2, a))
    return om(oint[W](m), pde_pick(a, g.s0, g.s1, g.s2))


@always_inline
def mode_partner[W: DType, //](i: Int, g: StiffArgsOf[W]) -> Int:
    """The mode -k of mode i."""
    var j = 0
    for a in range(3 - g.i3, 3):  # small-loop(the axes)
        var n = pde_extent(g.i0, g.i1, g.i2, a)
        var c = pde_coord(i, g.i1, g.i2, a)
        j = j * n + (n - c if c > 0 else 0)
    return j


@always_inline
def coefficient_of[W: DType, //](packed: WPtr[W], c: Int, i: Int, partner: Int, n: Int) -> SIMD[W, 2]:
    """Mode i of real field c of one member, out of its transforms `packed`, n modes each, two fields a transform."""
    var at = packed.unsafe_offset(2 * (c // 2) * n)
    var x = at[unsafe_offset=2 * i]
    var y = at[unsafe_offset=2 * i + 1]
    var s = at[unsafe_offset=2 * partner]
    var t = at[unsafe_offset=2 * partner + 1]
    var half = unum[W, 0.5]()
    if c % 2 == 0:
        return SIMD[W, 2](om(half, oa(x, s)), om(half, os(y, t)))
    return SIMD[W, 2](om(half, oa(y, t)), om(half, os(s, x)))


@always_inline
def pairs_of(fields: Int) -> Int:
    """The transforms of one member's real fields."""
    return (fields + 1) // 2


struct Laid[W: DType, TERMS: Int](StiffWordCell):
    """a = 0, b, or b + c, by TERMS: the words of a vector laid down. (stiff/cells.mojo has such cells beside those of its matrices and programs, which
    this unit does not compile.)"""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        comptime if Self.TERMS == 0:
            a[unsafe_offset=u] = unum[Self.E, 0.0]()
        elif Self.TERMS == 1:
            a[unsafe_offset=u] = b[unsafe_offset=u]
        else:
            a[unsafe_offset=u] = oa(b[unsafe_offset=u], c[unsafe_offset=u])


struct PairedFields[W: DType](StiffWordCell):
    """Real fields b [members, i4 fields, n] -> the complex ones a [members, pairs, n]."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var pair = u // g.n
        var i = u - pair * g.n
        var member = pair // pairs_of(g.i4)
        var first = 2 * (pair - member * pairs_of(g.i4))
        var at = (member * g.i4 + first) * g.n + i
        a[unsafe_offset=2 * u] = b[unsafe_offset=at]
        a[unsafe_offset=2 * u + 1] = b[unsafe_offset=at + g.n] if first + 1 < g.i4 else unum[Self.E, 0.0]()


struct PairedRead[W: DType](StiffWordCell):
    """The transpose: complex fields b [members, pairs, n] -> the real fields a [members, i4 fields, n]."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var field = u // g.n
        var i = u - field * g.n
        var member = field // g.i4
        var own = field - member * g.i4
        a[unsafe_offset=u] = b[unsafe_offset=2 * ((member * pairs_of(g.i4) + own // 2) * g.n + i) + own % 2]


struct Parted[W: DType](StiffWordCell):
    """The coefficients a [members, i4 fields, n] of the real fields whose transforms are b; the modes not kept are 0."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var field = u // g.n
        var i = u - field * g.n
        var made = SIMD[Self.E, 2](unum[Self.E, 0.0]())
        if mode_kept(i, g):
            var member = field // g.i4
            made = coefficient_of(b.unsafe_offset(2 * member * pairs_of(g.i4) * g.n), field - member * g.i4, i, mode_partner(i, g), g.n)
        a[unsafe_offset=2 * u] = made[0]
        a[unsafe_offset=2 * u + 1] = made[1]


struct Joined[W: DType](StiffWordCell):
    """Coefficients b [members, i4 fields, n] -> those of the complex fields a [members, pairs, n]: A + i B."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var pair = u // g.n
        var i = u - pair * g.n
        var member = pair // pairs_of(g.i4)
        var first = 2 * (pair - member * pairs_of(g.i4))
        var at = 2 * ((member * g.i4 + first) * g.n + i)
        var re = b[unsafe_offset=at]
        var im = b[unsafe_offset=at + 1]
        if first + 1 < g.i4:
            re = os(re, b[unsafe_offset=at + 2 * g.n + 1])
            im = oa(im, b[unsafe_offset=at + 2 * g.n])
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


struct Transforms[DEVICE: Bool, W: DType](Movable):
    """The passes of a run over one grid, and two arrays they go between."""

    comptime Args = StiffArgsOf[Self.W]

    var grid: FlowGrid[Self.W]
    var held: List[DeviceBuffer[DType.float32]]
    var words: Int
    var one: Int  # two complex arrays of `most` fields: `turned` answers in either
    var other: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], grid: FlowGrid[Self.W], most: Int) raises:
        self.grid = grid.copy()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.words = 0
        self.one = col.room[Self.W](2 * most * grid.points)
        self.other = col.room[Self.W](2 * most * grid.points)

    def turned(mut self, mut col: StiffColumn[Self.DEVICE], lines: Int, inverse: Bool) raises:
        """The `lines` complex fields in `one`, transformed along every axis of the grid; left in `one` (the two arrays change their names)."""
        var dims = self.grid.stacked(lines)
        for a in range(1, len(dims)):  # driver-loop: over the grid's axes
            var n = dims[a]
            if n == 1:
                continue
            var by = FftPassOf[Self.W](a, n, n, inverse, False, oword[Self.W](1.0 / Float64(n)) if inverse else unum[Self.W, 1.0](), inverse)
            var src = FftWords[Self.W](unsafe_from_address=self.one)
            var dst = FftWords[Self.W](unsafe_from_address=self.other)
            comptime if Self.DEVICE:
                if self.words > HELD_WORDS:
                    self.release(col)
                fft_device_pass(col.ctx[0], src, False, dims, by, False, False, False, dst, self.held)
                self.words += word_bytes[Self.W]() * lines * self.grid.points  # (two arrays of two 4-byte words a number, or twice that)
            else:
                fft_host_pass(src, False, dims, by, False, False, False, dst)
            swap(self.one, self.other)

    def release(mut self, mut col: StiffColumn[Self.DEVICE]) raises:
        """The passes' work buffers freed, no launch reading them. Waits."""
        col.wait()
        self.held.clear()
        self.words = 0

    def coefficients(mut self, mut col: StiffColumn[Self.DEVICE], fields: Int, members: Int, count: Int, into: Int) raises:
        """The kept coefficients of `count` real fields of each member, `fields` [members, count, points]."""
        var n = self.grid.points
        col.word_cells[PairedFields[Self.W]](members * pairs_of(count) * n, 2, Self.Args(n=n, i4=count), StiffWords(a=self.one, b=fields))
        self.parted(col, members, count, into)

    def parted(mut self, mut col: StiffColumn[Self.DEVICE], members: Int, count: Int, into: Int) raises:
        """`coefficients` of fields that stand in `one` already, two a complex one."""
        self.turned(col, members * pairs_of(count), False)
        col.word_cells[Parted[Self.W]](members * count * self.grid.points, 16, self.grid.args(i4=count), StiffWords(a=into, b=self.one))

    def joined(mut self, mut col: StiffColumn[Self.DEVICE], spectra: Int, members: Int, count: Int) raises:
        """The real fields whose coefficients are `spectra`, left in `one`, two a complex one."""
        var lines = members * pairs_of(count)
        var n = self.grid.points
        col.word_cells[Joined[Self.W]](lines * n, 2, Self.Args(n=n, i4=count), StiffWords(a=self.one, b=spectra))
        self.turned(col, lines, True)

    def fields_of(mut self, mut col: StiffColumn[Self.DEVICE], spectra: Int, members: Int, count: Int, into: Int) raises:
        """The real fields whose coefficients are `spectra`."""
        var n = self.grid.points
        self.joined(col, spectra, members, count)
        col.word_cells[PairedRead[Self.W]](members * count * n, 1, Self.Args(n=n, i4=count), StiffWords(a=into, b=self.one))
