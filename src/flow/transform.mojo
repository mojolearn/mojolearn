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
So a step has that one wait every some passes, and none that reads a number. CARE: a pass an axis, each over all fields; an axis of one point has none.
State: none."""
from max.gpu.host import DeviceBuffer
from core.pinned_scalar import pk_a, pk_m, pk_s
from pde.pde_body import pde_coord, pde_extent, pde_freq, pde_pick
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords
from x_fft.device.fft_device import fft_device_pass
from x_fft.fft_plan import FftPass
from x_fft.host.fft_host import fft_host_pass

#: the words of the passes' work buffers that may wait to be freed: a quarter of a GiB, or the last pass's alone where that is more
comptime HELD_WORDS = 1 << 26


struct FlowGrid(Copyable, Movable):
    """A periodic box of `axes` axes as the three extents of pde/pde_body.mojo THE GRID, leading ones of 1."""

    var axes: Int
    var n0: Int
    var n1: Int
    var n2: Int
    var points: Int
    var wave: SIMD[DType.float32, 4]  # 2 pi / length of axes 0, 1, 2

    def __init__(out self, shape: List[Int], length: List[Float64]):
        self.axes = len(shape)
        self.n0 = shape[0] if self.axes == 3 else 1
        self.n1 = shape[self.axes - 2] if self.axes > 1 else 1
        self.n2 = shape[self.axes - 1]
        self.points = self.n0 * self.n1 * self.n2
        self.wave = SIMD[DType.float32, 4](0.0)
        for a in range(self.axes):  # small-loop(the axes)
            self.wave[3 - self.axes + a] = Float32(6.283185307179586476925286766559 / length[a])

    def extent(self, a: Int) -> Int:
        """The points along axis a of the array."""
        return pde_extent(self.n0, self.n1, self.n2, 3 - self.axes + a)

    def args(self, i4: Int = 0, i5: Int = 0, i6: Int = 0, s3: Float32 = 0.0) -> StiffArgs:
        """What a cell over the modes reads: n, i0 .. i3 and s0 .. s2; the others are the cell's own."""
        return StiffArgs(n=self.points, i0=self.n0, i1=self.n1, i2=self.n2, i3=self.axes, i4=i4, i5=i5, i6=i6, s0=self.wave[0], s1=self.wave[1],
                         s2=self.wave[2], s3=s3)

    def stacked(self, lines: Int) -> List[Int]:
        """The shape of `lines` fields one behind another."""
        var dims: List[Int] = [lines]
        for a in range(self.axes):  # small-loop(the axes)
            dims.append(self.extent(a))
        return dims^


@always_inline
def mode_kept(i: Int, g: StiffArgs) -> Bool:
    """Whether mode i is kept (module note)."""
    for a in range(3 - g.i3, 3):  # small-loop(the axes)
        var n = pde_extent(g.i0, g.i1, g.i2, a)
        var m = pde_freq(pde_coord(i, g.i1, g.i2, a), n)
        if 3 * m >= n or -3 * m >= n:
            return False
    return True


@always_inline
def mode_wave(i: Int, g: StiffArgs, c: Int) -> Float32:
    """The wavenumber of mode i along direction c: 0 is x, the array's last axis, 1 is y and 2 is z."""
    var a = 2 - c
    var m = pde_freq(pde_coord(i, g.i1, g.i2, a), pde_extent(g.i0, g.i1, g.i2, a))
    return pk_m(Float32(m), pde_pick(a, g.s0, g.s1, g.s2))


@always_inline
def mode_partner(i: Int, g: StiffArgs) -> Int:
    """The mode -k of mode i."""
    var j = 0
    for a in range(3 - g.i3, 3):  # small-loop(the axes)
        var n = pde_extent(g.i0, g.i1, g.i2, a)
        var c = pde_coord(i, g.i1, g.i2, a)
        j = j * n + (n - c if c > 0 else 0)
    return j


@always_inline
def coefficient_of(packed: FPtr, c: Int, i: Int, partner: Int, n: Int) -> SIMD[DType.float32, 2]:
    """Mode i of real field c of one member, out of its transforms `packed`, n modes each, two fields a transform."""
    var at = packed.unsafe_offset(2 * (c // 2) * n)
    var x = at[unsafe_offset=2 * i]
    var y = at[unsafe_offset=2 * i + 1]
    var s = at[unsafe_offset=2 * partner]
    var t = at[unsafe_offset=2 * partner + 1]
    if c % 2 == 0:
        return SIMD[DType.float32, 2](pk_m(Float32(0.5), pk_a(x, s)), pk_m(Float32(0.5), pk_s(y, t)))
    return SIMD[DType.float32, 2](pk_m(Float32(0.5), pk_a(y, t)), pk_m(Float32(0.5), pk_s(s, x)))


@always_inline
def pairs_of(fields: Int) -> Int:
    """The transforms of one member's real fields."""
    return (fields + 1) // 2


struct Laid[TERMS: Int](StiffCell):
    """a = 0, b, or b + c, by TERMS: the words of a vector laid down. (stiff/cells.mojo has such cells beside those of its matrices and programs, which
    this unit does not compile.)"""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        comptime if Self.TERMS == 0:
            a[unsafe_offset=u] = Float32(0)
        elif Self.TERMS == 1:
            a[unsafe_offset=u] = b[unsafe_offset=u]
        else:
            a[unsafe_offset=u] = pk_a(b[unsafe_offset=u], c[unsafe_offset=u])


struct PairedFields(StiffCell):
    """Real fields b [members, i4 fields, n] -> the complex ones a [members, pairs, n]."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var pair = u // g.n
        var i = u - pair * g.n
        var member = pair // pairs_of(g.i4)
        var first = 2 * (pair - member * pairs_of(g.i4))
        var at = (member * g.i4 + first) * g.n + i
        a[unsafe_offset=2 * u] = b[unsafe_offset=at]
        a[unsafe_offset=2 * u + 1] = b[unsafe_offset=at + g.n] if first + 1 < g.i4 else Float32(0)


struct PairedRead(StiffCell):
    """The transpose: complex fields b [members, pairs, n] -> the real fields a [members, i4 fields, n]."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var field = u // g.n
        var i = u - field * g.n
        var member = field // g.i4
        var own = field - member * g.i4
        a[unsafe_offset=u] = b[unsafe_offset=2 * ((member * pairs_of(g.i4) + own // 2) * g.n + i) + own % 2]


struct Parted(StiffCell):
    """The coefficients a [members, i4 fields, n] of the real fields whose transforms are b; the modes not kept are 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var field = u // g.n
        var i = u - field * g.n
        var made = SIMD[DType.float32, 2](0.0)
        if mode_kept(i, g):
            var member = field // g.i4
            made = coefficient_of(b.unsafe_offset(2 * member * pairs_of(g.i4) * g.n), field - member * g.i4, i, mode_partner(i, g), g.n)
        a[unsafe_offset=2 * u] = made[0]
        a[unsafe_offset=2 * u + 1] = made[1]


struct Joined(StiffCell):
    """Coefficients b [members, i4 fields, n] -> those of the complex fields a [members, pairs, n]: A + i B."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var pair = u // g.n
        var i = u - pair * g.n
        var member = pair // pairs_of(g.i4)
        var first = 2 * (pair - member * pairs_of(g.i4))
        var at = 2 * ((member * g.i4 + first) * g.n + i)
        var re = b[unsafe_offset=at]
        var im = b[unsafe_offset=at + 1]
        if first + 1 < g.i4:
            re = pk_s(re, b[unsafe_offset=at + 2 * g.n + 1])
            im = pk_a(im, b[unsafe_offset=at + 2 * g.n])
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


struct Transforms[DEVICE: Bool](Movable):
    """The passes of a run over one grid, and two arrays they go between."""

    var grid: FlowGrid
    var held: List[DeviceBuffer[DType.float32]]
    var words: Int
    var one: Int  # two complex arrays of `most` fields: `turned` answers in either
    var other: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], grid: FlowGrid, most: Int) raises:
        self.grid = grid.copy()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.words = 0
        self.one = col.rent(2 * most * grid.points)
        self.other = col.rent(2 * most * grid.points)

    def turned(mut self, mut col: StiffColumn[Self.DEVICE], lines: Int, inverse: Bool) raises:
        """The `lines` complex fields in `one`, transformed along every axis of the grid; left in `one` (the two arrays change their names)."""
        var dims = self.grid.stacked(lines)
        for a in range(1, len(dims)):  # driver-loop: over the grid's axes
            var n = dims[a]
            if n == 1:
                continue
            var by = FftPass(a, n, n, inverse, False, Float32(1.0 / Float64(n)) if inverse else Float32(1), inverse)
            var src = FPtr(unsafe_from_address=self.one)
            var dst = FPtr(unsafe_from_address=self.other)
            comptime if Self.DEVICE:
                if self.words > HELD_WORDS:
                    self.release(col)
                fft_device_pass(col.ctx[0], src, False, dims, by, False, False, False, dst, self.held)
                self.words += 4 * lines * self.grid.points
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
        col.cells[PairedFields](members * pairs_of(count) * n, 2, StiffArgs(n=n, i4=count), StiffWords(a=self.one, b=fields))
        self.parted(col, members, count, into)

    def parted(mut self, mut col: StiffColumn[Self.DEVICE], members: Int, count: Int, into: Int) raises:
        """`coefficients` of fields that stand in `one` already, two a complex one."""
        self.turned(col, members * pairs_of(count), False)
        col.cells[Parted](members * count * self.grid.points, 16, self.grid.args(i4=count), StiffWords(a=into, b=self.one))

    def joined(mut self, mut col: StiffColumn[Self.DEVICE], spectra: Int, members: Int, count: Int) raises:
        """The real fields whose coefficients are `spectra`, left in `one`, two a complex one."""
        var lines = members * pairs_of(count)
        var n = self.grid.points
        col.cells[Joined](lines * n, 2, StiffArgs(n=n, i4=count), StiffWords(a=self.one, b=spectra))
        self.turned(col, lines, True)

    def fields_of(mut self, mut col: StiffColumn[Self.DEVICE], spectra: Int, members: Int, count: Int, into: Int) raises:
        """The real fields whose coefficients are `spectra`."""
        var n = self.grid.points
        self.joined(col, spectra, members, count)
        col.cells[PairedRead](members * count * n, 1, StiffArgs(n=n, i4=count), StiffWords(a=into, b=self.one))
