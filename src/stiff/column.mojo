# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMN OF A SPREAD INTEGRATION (lane S11, 2027-01-01): words where the library computes, device memory or the host's, and one way to
run a cell over them: a thread an item of one launch, or the items over the host's cores. A cell (`StiffCell`, stiff/cells.mojo) is the work
of one item, written once, so every column makes the same words.

WHY NOT cde/column.mojo, whose form this is: a launch there takes one whole number and its floats in a buffer put up for it and kept to the
end of the run. An integration makes tens of launches a step with other coefficients each time and takes thousands of steps: here a
launch carries its few numbers as arguments, and a small matrix of coefficients goes through a ring of a fixed size (`table`).

ONE QUEUE: the structured solves' (core/structured_context.mojo), which the sparse factorization, the Krylov kit and a session share.

LIFETIMES. What a run rents lives in this value until it ends, which waits first (`close`). The ring's host words are fields of it, and a slot
is written again only after a wait has passed (`_used`). An address is asked of a buffer once, when it is rented; neither a
DeviceBuffer's words nor a list's move with their owner.

A CELL OVER A WORD (`StiffWordCell`, lane S10c) reads and writes float32, or float64 in 64 bits (pkpd/width_steps.mojo). `word_cells` runs its items:
one of float32 is the `StiffCell` that `Singles` makes of it, launched as every other. What a run rents, puts and brings home is words of either kind.

CARE: `cells` is one launch or one split; nothing is allocated by it. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view
from core.host_column import host_items
from core.launch_words import launch_tid
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from pkpd.width_steps import WPtr

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]
comptime DPtr = MutPointer[UInt64, MutAnyOrigin]
comptime _TPB = 256
#: the ring of small tables: words a slot, and slots
comptime STIFF_TABLE = 64
comptime _SLOTS = 32


@always_inline
def word_bytes[W: DType]() -> Int:
    return 8 if W == DType.uint64 else 4


struct StiffArgsOf[W: DType](ImplicitlyCopyable, Movable):
    """The numbers of one launch; each cell says which it reads."""

    var n: Int
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var i6: Int
    var s0: Scalar[Self.W]
    var s1: Scalar[Self.W]
    var s2: Scalar[Self.W]
    var s3: Scalar[Self.W]

    @always_inline
    def __init__(out self, n: Int = 0, i0: Int = 0, i1: Int = 0, i2: Int = 0, i3: Int = 0, i4: Int = 0, i5: Int = 0, i6: Int = 0,
                 s0: Scalar[Self.W] = 0, s1: Scalar[Self.W] = 0, s2: Scalar[Self.W] = 0, s3: Scalar[Self.W] = 0):  # (0 in either word)
        self.n = n
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.i3 = i3
        self.i4 = i4
        self.i5 = i5
        self.i6 = i6
        self.s0 = s0
        self.s1 = s1
        self.s2 = s2
        self.s3 = s3


comptime StiffArgs = StiffArgsOf[DType.float32]


struct StiffWords(ImplicitlyCopyable, Movable):
    """The arrays of one launch by their addresses on the column, 0 for one the cell does not read: six of the cell's words, two of int32,
    one of 64-bit words."""

    var a: Int
    var b: Int
    var c: Int
    var d: Int
    var e: Int
    var f: Int
    var p: Int
    var q: Int
    var w: Int

    @always_inline
    def __init__(out self, *, a: Int = 0, b: Int = 0, c: Int = 0, d: Int = 0, e: Int = 0, f: Int = 0, p: Int = 0, q: Int = 0, w: Int = 0):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.f = f
        self.p = p
        self.q = q
        self.w = w


trait StiffCell:
    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        """Item u."""
        ...


def stiff_cell_kernel[F: StiffCell](a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr, count: Int64,
                                    n: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64,
                                    s0: Float32, s1: Float32, s2: Float32, s3: Float32):
    var u = launch_tid()
    if u < Int(count):
        F.run(u, StiffArgs(Int(n), Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), s0, s1, s2, s3), a, b, c, d, e, f, p, q, w)


trait StiffWordCell:
    """`StiffCell` over the word E (module note, A CELL OVER A WORD)."""

    comptime E: DType

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        """Item u."""
        ...


struct Singles[F: StiffWordCell](StiffCell):
    """A cell over float32 as the `StiffCell` that it is."""

    @staticmethod
    @always_inline
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        comptime assert Self.F.E == DType.float32, "stiff/column.mojo: a cell over another word"
        Self.F.run(u, rebind[StiffArgsOf[Self.F.E]](g), rebind[WPtr[Self.F.E]](a), rebind[WPtr[Self.F.E]](b), rebind[WPtr[Self.F.E]](c),
                   rebind[WPtr[Self.F.E]](d), rebind[WPtr[Self.F.E]](e), rebind[WPtr[Self.F.E]](f), p, q, w)


def stiff_word_kernel[F: StiffWordCell](a: WPtr[F.E], b: WPtr[F.E], c: WPtr[F.E], d: WPtr[F.E], e: WPtr[F.E], f: WPtr[F.E], p: IPtr, q: IPtr, w: DPtr,
                                        count: Int64, n: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64,
                                        s0: Scalar[F.E], s1: Scalar[F.E], s2: Scalar[F.E], s3: Scalar[F.E]):
    var u = launch_tid()
    if u < Int(count):
        F.run(u, StiffArgsOf[F.E](Int(n), Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), s0, s1, s2, s3), a, b, c, d, e, f, p, q, w)


@always_inline
def _wp[W: DType](at: Int) -> WPtr[W]:
    return WPtr[W](unsafe_from_address=at)


@always_inline
def _fp(at: Int) -> FPtr:
    return FPtr(unsafe_from_address=at)


@always_inline
def _ip(at: Int) -> IPtr:
    return IPtr(unsafe_from_address=at)


struct StiffColumn[DEVICE: Bool](Movable):
    var ctx: List[DeviceContext]  # the device's one; none on the host
    var floats: List[DeviceBuffer[DType.float32]]
    var ints: List[DeviceBuffer[DType.int32]]
    var wides: List[DeviceBuffer[DType.uint64]]
    var host_floats: List[List[Float32]]
    var host_ints: List[List[Int32]]
    var host_wides: List[List[UInt64]]
    var spare: Int  # two words that an array a cell does not read points at
    var ring: Int
    var ring_host: List[Float32]
    var ring_wide: Int  # the same ring of 64-bit words, made by the first table of them (0: none yet)
    var ring_wide_host: List[UInt64]
    var _next: Int
    var _used: Int  # slots written since the last wait

    def __init__(out self) raises:
        self.ctx = List[DeviceContext]()
        self.floats = List[DeviceBuffer[DType.float32]]()
        self.ints = List[DeviceBuffer[DType.int32]]()
        self.wides = List[DeviceBuffer[DType.uint64]]()
        self.host_floats = List[List[Float32]]()
        self.host_ints = List[List[Int32]]()
        self.host_wides = List[List[UInt64]]()
        self.spare = 0
        self.ring = 0
        self.ring_host = List[Float32](length=_SLOTS * STIFF_TABLE, fill=Float32(0))
        self.ring_wide = 0
        self.ring_wide_host = List[UInt64]()
        self._next = 0
        self._used = 0
        comptime if Self.DEVICE:
            self.ctx.append(process_ctx[STRUCTURED_CTX_SLOT]())
        self.spare = self.rent(4)
        self.ring = self.rent(_SLOTS * STIFF_TABLE) if Self.DEVICE else Int(self.ring_host.unsafe_ptr())

    def rent(mut self, words: Int, zeros: Bool = False) raises -> Int:
        """The address of `words` float32 words of the run's own, 0 where `zeros` says so."""
        comptime if Self.DEVICE:
            var made = self.ctx[0].enqueue_create_buffer[DType.float32](max(words, 1))
            if zeros:
                made.enqueue_fill(Float32(0))
            var at = Int(made.unsafe_ptr())
            self.floats.append(made^)
            return at
        else:
            var made = List[Float32](unsafe_uninit_length=max(words, 1))
            if zeros:
                for k in range(len(made)):  # admission: one clearing a run
                    made[k] = Float32(0)
            var at = Int(made.unsafe_ptr())
            self.host_floats.append(made^)
            return at

    def rent_wide(mut self, words: Int, zeros: Bool = False) raises -> Int:
        """64-bit words."""
        comptime if Self.DEVICE:
            var made = self.ctx[0].enqueue_create_buffer[DType.uint64](max(words, 1))
            if zeros:
                made.enqueue_fill(UInt64(0))
            var at = Int(made.unsafe_ptr())
            self.wides.append(made^)
            return at
        else:
            var made = List[UInt64](unsafe_uninit_length=max(words, 1))
            if zeros:
                for k in range(len(made)):  # admission: one clearing a run
                    made[k] = UInt64(0)
            var at = Int(made.unsafe_ptr())
            self.host_wides.append(made^)
            return at

    def room[W: DType](mut self, words: Int, zeros: Bool = False) raises -> Int:
        """`rent` of words W."""
        comptime if W == DType.uint64:
            return self.rent_wide(words, zeros)
        else:
            return self.rent(words, zeros)

    def put[W: DType = DType.float32](mut self, values: List[Scalar[W]]) raises -> Int:
        """The host's numbers on the column, once. Waits on the device."""
        var at = self.room[W](len(values))
        if len(values) > 0:
            self.take[W](Int(values.unsafe_ptr()), False, len(values), at)
        _ = len(values)  # read through its address above, by a copy that was waited for
        return at

    def take[W: DType = DType.float32](mut self, address: Int, there: Bool, count: Int, at: Int) raises:
        """`count` words of an array of the call into the column's at `at`: a copy on the device, or the host's words, waited for."""
        comptime if Self.DEVICE:
            var view = device_view[W](self.ctx[0], at, count)
            if there:
                var theirs = device_view[W](self.ctx[0], address, count)
                self.ctx[0].enqueue_copy(dst_buf=view, src_buf=theirs)
                _ = theirs^  # (views: the words are the run's and the caller's)
            else:
                self.ctx[0].enqueue_copy(dst_buf=view, src_ptr=MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=address))
                self.wait()
            _ = view^
        else:
            for k in range(count):  # PACK: the words of the call
                _wp[W](at)[unsafe_offset=k] = _wp[W](address)[unsafe_offset=k]

    def put_ints(mut self, values: List[Int32]) raises -> Int:
        """`put` of whole numbers."""
        comptime if Self.DEVICE:
            var made = self.ctx[0].enqueue_create_buffer[DType.int32](max(len(values), 1))
            if len(values) > 0:
                self.ctx[0].enqueue_copy(dst_buf=made,
                                         src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())))
                self.wait()
            _ = len(values)  # read by the copy the wait ended
            var at = Int(made.unsafe_ptr())
            self.ints.append(made^)
            return at
        else:
            var made = values.copy()
            if len(made) == 0:
                made.append(Int32(0))
            var at = Int(made.unsafe_ptr())
            self.host_ints.append(made^)
            return at

    def table[W: DType = DType.float32](mut self, values: List[Scalar[W]]) raises -> Int:
        """At most STIFF_TABLE numbers for the launches before the next wait but _SLOTS - 1 tables: one copy, no wait, except where the ring has
        gone round since the last one."""
        if self._used >= _SLOTS:
            self.wait()
        var first = self._next * STIFF_TABLE
        self._next = (self._next + 1) % _SLOTS
        self._used += 1
        comptime if W == DType.uint64:
            if self.ring_wide == 0:
                self.ring_wide_host = List[UInt64](length=_SLOTS * STIFF_TABLE, fill=UInt64(0))
                self.ring_wide = self.rent_wide(_SLOTS * STIFF_TABLE) if Self.DEVICE else Int(self.ring_wide_host.unsafe_ptr())
            for k in range(min(len(values), STIFF_TABLE)):  # small-loop(a small table's numbers)
                self.ring_wide_host[first + k] = rebind[UInt64](values[k])
            comptime if Self.DEVICE:
                var view = device_view[DType.uint64](self.ctx[0], self.ring_wide + 8 * first, STIFF_TABLE)
                self.ctx[0].enqueue_copy(
                    dst_buf=view,
                    src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(self.ring_wide_host.unsafe_ptr()) + 8 * first))
                _ = view^  # (a view: the words are the ring's)
            return self.ring_wide + 8 * first
        else:
            for k in range(min(len(values), STIFF_TABLE)):  # small-loop(a small table's numbers)
                self.ring_host[first + k] = rebind[Float32](values[k])
            comptime if Self.DEVICE:
                var view = device_view[DType.float32](self.ctx[0], self.ring + 4 * first, STIFF_TABLE)
                self.ctx[0].enqueue_copy(
                    dst_buf=view, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(self.ring_host.unsafe_ptr()) + 4 * first))
                _ = view^  # (a view: the words are the ring's)
            return self.ring + 4 * first

    def cells[F: StiffCell](mut self, count: Int, work: Int, g: StiffArgs, x: StiffWords) raises:
        """Items 0 .. count - 1 of the cell F, each of about `work` operations. Enqueued."""
        if count < 1:
            return
        var s = self.spare
        var a = _fp(x.a if x.a != 0 else s)
        var b = _fp(x.b if x.b != 0 else s)
        var c = _fp(x.c if x.c != 0 else s)
        var d = _fp(x.d if x.d != 0 else s)
        var e = _fp(x.e if x.e != 0 else s)
        var f = _fp(x.f if x.f != 0 else s)
        var p = _ip(x.p if x.p != 0 else s)
        var q = _ip(x.q if x.q != 0 else s)
        var w = DPtr(unsafe_from_address=x.w if x.w != 0 else s)
        comptime if Self.DEVICE:
            self.ctx[0].enqueue_function[stiff_cell_kernel[F]](
                a, b, c, d, e, f, p, q, w, Int64(count), Int64(g.n), Int64(g.i0), Int64(g.i1), Int64(g.i2), Int64(g.i3),
                Int64(g.i4), Int64(g.i5), Int64(g.i6), g.s0, g.s1, g.s2, g.s3, grid_dim=((count + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        else:

            def one(u: Int) {imm a, imm b, imm c, imm d, imm e, imm f, imm p, imm q, imm w, imm g}:
                F.run(u, g, a, b, c, d, e, f, p, q, w)

            host_items(one, count, count * max(work, 1))

    def word_cells[F: StiffWordCell](mut self, count: Int, work: Int, g: StiffArgsOf[F.E], x: StiffWords) raises:
        """`cells` of a cell over a word."""
        comptime if F.E == DType.float32:
            self.cells[Singles[F]](count, work, rebind[StiffArgs](g), x)
        else:
            if count < 1:
                return
            var s = self.spare
            var a = _wp[F.E](x.a if x.a != 0 else s)
            var b = _wp[F.E](x.b if x.b != 0 else s)
            var c = _wp[F.E](x.c if x.c != 0 else s)
            var d = _wp[F.E](x.d if x.d != 0 else s)
            var e = _wp[F.E](x.e if x.e != 0 else s)
            var f = _wp[F.E](x.f if x.f != 0 else s)
            var p = _ip(x.p if x.p != 0 else s)
            var q = _ip(x.q if x.q != 0 else s)
            var w = DPtr(unsafe_from_address=x.w if x.w != 0 else s)
            comptime if Self.DEVICE:
                self.ctx[0].enqueue_function[stiff_word_kernel[F]](
                    a, b, c, d, e, f, p, q, w, Int64(count), Int64(g.n), Int64(g.i0), Int64(g.i1), Int64(g.i2), Int64(g.i3),
                    Int64(g.i4), Int64(g.i5), Int64(g.i6), g.s0, g.s1, g.s2, g.s3, grid_dim=((count + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
            else:

                def one(u: Int) {imm a, imm b, imm c, imm d, imm e, imm f, imm p, imm q, imm w, imm g}:
                    F.run(u, g, a, b, c, d, e, f, p, q, w)

                host_items(one, count, count * max(work, 1))

    def wait(mut self) raises:
        """Every launch and copy before this has ended."""
        comptime if Self.DEVICE:
            self.ctx[0].synchronize()
        self._used = 0

    def home[W: DType = DType.float32](mut self, at: Int, count: Int) raises -> List[Scalar[W]]:
        """`count` words of the column on the host. Waits."""
        var made = List[Scalar[W]](length=max(count, 1), fill=Scalar[W](0))  # (0 in either word)
        self.home_into[W](at, count, Int(made.unsafe_ptr()))
        _ = len(made)  # written through its address above
        return made^

    def home_into[W: DType = DType.float32](mut self, at: Int, count: Int, address: Int) raises:
        """`home` to `count` host words at `address`."""
        if count < 1:
            return
        comptime if Self.DEVICE:
            var view = device_view[W](self.ctx[0], at, count)
            self.ctx[0].enqueue_copy(dst_ptr=MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=address), src_buf=view)
            self.wait()
            _ = view^  # (a view: the words are the run's)
        else:
            for k in range(count):  # PACK: the words, which are the host's already
                _wp[W](address)[unsafe_offset=k] = _wp[W](at)[unsafe_offset=k]

    def __deinit__(deinit self):
        """A run that was refused midway ends here: no launch reads what goes with this value."""
        comptime if Self.DEVICE:
            try:
                if len(self.ctx) > 0:
                    self.ctx[0].synchronize()
            except:
                pass

    def close(mut self) raises:
        """What was rented is given back, no launch reading it."""
        self.wait()
        self.floats.clear()
        self.ints.clear()
        self.wides.clear()
        self.host_floats.clear()
        self.host_ints.clear()
        self.host_wides.clear()
