# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN piece of the linalg decompositions (qr, eigh, svdvals, svd): the typed
x_decomp kit, python/mojolearn/_expansion_decomp.py's `_M` / `_Kit` for the
operations `_linalg_impl` used, entry for entry (lane entangled-kits,
2026-11-12; was the Python-holding `LinKit` of bindings/linalg_ops_kit.mojo).

A matrix lives on the host (a kit-owned float32 store, or a caller buffer the
door admitted and keeps alive: `borrow`) or on the device (a pool id of the
x_decomp image). A host matrix handed to a resident operation is uploaded once
and MOVES to the device; a device matrix read on the host is downloaded once
and moves back, exactly as `_M.s` / `_Kit._did` moved them. Every operation is
one call through the x_decomp image's dispatch (`EntryRef`, resolved by the
door's UNPACK); no Python object is held or called. The same operations on the
same words in the same order: the bits do not move.

The door (bindings/linalg_ops_decomp.mojo) releases the GIL around each RUN
sequence and keeps every admitted owner alive across it; PACK copies a
matrix's words into the public Array (`lin_kit_out`).

A KIT OF BINARY64 NUMBERS (lane S10e, 2027-01-02): `wide`, set by the holder before the first matrix. Its matrices hold two
float32 words a number, in the same stores and the same pool, and an operation on them is the same one of the image's table with
XD_WIDE beside its code: the kernel's own body over the 64-bit word. Index lists stay float32 (`index_zeros`). What the table has
no binary64 form of is refused here by its name, before a word is read (`_single`); the host reads and writes a matrix' numbers by
`number`, `numbers` and `put`, in either width, and `ptr` refuses a matrix of the other one.
"""
from core.d64_words import dv, dw
from std.memory import unsafe_memcpy, unsafe_memset_zero
from core.entry_table import EntryRef, entry_ref_call
from x_decomp.classical_tsqr_impl import tsqr_fill_constant, tsqr_copy_columns, tsqr_fill_eye
from x_decomp.descriptor_schema import (
    XD_CAP_RESIDENT, XD_CAP_DEV_SVD,
    XD_EW, XD_GEMM, XD_COLSUM, XD_ROWSUM, XD_MOVE,
    XD_DEV_ALLOC, XD_DEV_FREE, XD_DEV_UPLOAD, XD_DEV_DOWNLOAD, XD_DEV_EW, XD_DEV_GEMM,
    XD_DEV_COLSUM, XD_DEV_ROWSUM, XD_DEV_MOVE,
    XD_ORDER, XD_DEV_REDUCE, XD_DEV_ORDER, XD_ORDER_SMALL, XD_DEV_ORDER_SMALL,
    XD_SVD, XD_DEV_SVD_TO, XD_RANK, XD_ORTH_DIAG, XD_DEV_ORTH_DIAG, XD_GEQRF, XD_ORGQR, XD_EIGH,
    XD_DEV_GEQRF, XD_DEV_ORGQR, XD_DEV_TRIU, XD_DEV_EYE, XD_DEV_FROM_TRAIN, XD_DEV_TO_TRAIN, XD_DEV_EIGH_TO,
    XD_ABSMAX_SIGN, XD_DEV_ABSMAX,
    XD_REDUCE, XD_LU_GESV, XD_DEV_LU_GESV,  # lane w649: max_word, gesv (linalg.expm's wide route)
    # lane w890: a matrix lent on the device
    XD_DEV_CHOL, XD_DEV_CHO_SOLVE, XD_DEV_FINITE, XD_DEV_FROM_LENT, XD_DEV_NORM, XD_DEV_PART,
    XD_DEV_PERMUTE, XD_DEV_PIVOT_ORDER, XD_PIVOT_ORDER, XD_DEV_QR_R, XD_DEV_R_SIGNS, XD_DEV_SVDVALS, XD_DEV_TO_LENT,
    XD_DEV_TRSM, XD_DEV_TSQR_Q, XD_DEV_TSQR_R,
    XD_DEV_WIDEN, XD_WIDE, XD_WIDEN, xd_wide_refused,
)
from x_decomp.descriptor_mani_schema import XD_CAP_DEV_EIGH

comptime KIT_F32P = MutPointer[Float32, MutUntrackedOrigin]

#: x_decomp/moves.mojo `move` ops
comptime MV_TAKE_ROWS = 0
comptime MV_TRANSPOSE = 1
comptime MV_PLACE_COLS = 2
comptime MV_TAKE_COLS = 4
comptime F32_INDEX_MAX = 1 << 24
comptime I32_MAX = (1 << 31) - 1

#: `_expansion_decomp._OP` codes the decompositions use
comptime OP_MUL = 2
comptime OP_DIV = 3
comptime OP_ABS = 13
comptime OP_SCALE = 14
comptime OP_ADDS = 22
comptime OP_LE = 34
comptime OP_SELECT = 35
comptime OP_RECIP = 16  # lane w530-t13: the pinv weight (x_decomp/pinv_cell.mojo `pinv_weight`)
# lane w649: linalg.expm's wide route (gemm/linalg_expm_wide.mojo); x_decomp/cells.mojo `ew_cell` codes
comptime OP_ADD = 0
comptime OP_SUB = 1
comptime OP_AXPY = 4  # s * B + A, one rounding (identical_mul_add)


struct KitStore(Movable):
    """A kit-owned host store (at least one word, so an empty matrix keeps a
    valid address, as `_M._one` did) and the matrices that view it."""
    var words: List[Float32]
    var references: Int

    def __init__(out self, cells: Int):
        self.words = List[Float32](length=max(cells, 1), fill=0.0)
        self.references = 0


struct KitMatrix(Copyable, Movable):
    # `store`: the kit store holding the host words, -1 when none.
    # `borrowed` (row N293): the address of an admitted caller buffer the
    # matrix reads in place (no host copy), kept alive by the door; 0 when the
    # matrix does not borrow. A borrowed matrix is a host matrix for every
    # route decision; it is never a write target (every operation writes a
    # fresh output).
    var store: Int
    var device: Int
    var rows: Int
    var cols: Int
    var borrowed: Int
    var wide: Bool  # binary64 numbers, two float32 words each

    def __init__(out self, store: Int, device: Int, rows: Int, cols: Int, wide: Bool = False):
        self.store = store
        self.device = device
        self.rows = rows
        self.cols = cols
        self.borrowed = 0
        self.wide = wide


struct LinKit(Movable):
    """`_Kit(mode)` over the x_decomp image of the process's default mode."""
    var entry: EntryRef
    var matrices: List[KitMatrix]
    var stores: List[KitStore]
    var allocations: List[Int]
    var resident: Bool  # `_Kit._res`: the image has the resident operations (a GPU image)
    var dev_svd: Bool   # the image registers the resident SVD (IDN_SVD_RESIDENT)
    var dev_eigh: Bool  # the image registers the resident eigh (IDN_EIGH_RESIDENT: XD_DEV_EIGH_TO)
    var zero: Int  # the kit's one 1 x 1 zero operand (row N294), -1 until made
    var minus_one: Int  # neg_signs' constants, made once per kit (-1 until made)
    var plus_one: Int
    var wide: Bool  # the kit's numbers are binary64 (module note); set before the first matrix

    def __init__(out self, entry: EntryRef, capabilities: Int):
        """`entry` and `capabilities` come from the door's UNPACK (the image's
        connected dispatch and its capability word, read once per binding)."""
        self.entry = entry
        self.matrices = List[KitMatrix]()
        self.stores = List[KitStore]()
        self.allocations = List[Int]()
        self.resident = (capabilities & XD_CAP_RESIDENT) != 0
        self.dev_svd = self.resident and (capabilities & XD_CAP_DEV_SVD) != 0
        self.dev_eigh = self.resident and (capabilities & XD_CAP_DEV_EIGH) != 0
        self.zero = -1
        self.minus_one = -1
        self.plus_one = -1
        self.wide = False

    # ---- the two widths (module note)
    @always_inline
    def _op(self, op: Int) -> Int:
        """`op` of the image's table for the kit's numbers."""
        return op + XD_WIDE if self.wide else op

    @always_inline
    def _single(self, op: Int) raises:
        """Refuses operation `op` of the image's table, which it has for float32 numbers alone."""
        if self.wide:
            raise xd_wide_refused(op)

    @always_inline
    def words(self, a: Int) -> Int:
        """The float32 words of matrix a."""
        return self.n(a) * 2 if self.matrices[a].wide else self.n(a)

    def index_zeros(mut self, rows: Int, cols: Int) -> Int:
        """`zeros` for a list of indices, float32 in both widths."""
        var store = len(self.stores)
        self.stores.append(KitStore(rows * cols))
        return self.add(store, rows, cols, narrow=True)

    def widened(mut self, a: Int) raises -> Int:
        """The float32 matrix a (`index_zeros`, `single`) as one of the kit's own numbers, exactly; a itself in a float32 kit."""
        if not self.wide or self.matrices[a].wide:
            return a
        var count = self.n(a)
        if count and self.resident:
            var da = self.device(a)
            var made = self.device_output(self.r(a), self.c(a))
            _ = self.dcall(XD_DEV_WIDEN + XD_WIDE, [da, self.matrices[made].device, count])
            return made
        var made = self.zeros(self.r(a), self.c(a))
        if count:
            var pa = self.addr(a)
            var po = self.addr(made)
            _ = self.hcall(XD_WIDEN + XD_WIDE, [pa, po], [count])
        return made

    def number(mut self, a: Int, at: Int = 0) raises -> Float64:
        """Number `at` of matrix a, on the host (`addr`: a device matrix comes down once)."""
        var words = KIT_F32P(unsafe_from_address=self.addr(a))
        if self.matrices[a].wide:
            return dv(words.unsafe_bitcast[UInt64]()[unsafe_offset=at])
        return Float64(words[unsafe_offset=at])

    def numbers(mut self, a: Int) raises -> List[Float64]:
        """Every number of matrix a, a few a mode; a matrix on the device stays there (read through a view)."""
        var view = self.reshape(a, self.r(a), self.c(a))
        var count = self.n(a)
        var found = List[Float64](capacity=count)
        var words = KIT_F32P(unsafe_from_address=self.addr(view))
        if self.matrices[view].wide:
            var doubles = words.unsafe_bitcast[UInt64]()
            for i in range(count):  # small-loop(a few numbers a mode)
                found.append(dv(doubles[unsafe_offset=i]))
            return found^
        for i in range(count):  # small-loop(a few numbers a mode)
            found.append(Float64(words[unsafe_offset=i]))
        return found^

    def put_all(mut self, a: Int, values: List[Float64]) raises:
        """`values`, a number for each of the host matrix a's, rounded to the matrix' width."""
        var words = KIT_F32P(unsafe_from_address=self.addr(a))
        if self.matrices[a].wide:
            var doubles = words.unsafe_bitcast[UInt64]()
            for i in range(self.n(a)):  # small-loop(a few numbers a mode)
                doubles[unsafe_offset=i] = dw(values[i])
            return
        for i in range(self.n(a)):  # small-loop(a few numbers a mode)
            words[unsafe_offset=i] = Float32(values[i])

    def put(mut self, a: Int, at: Int, value: Float64) raises:
        """`value` as number `at` of the host matrix a, rounded to the matrix' width."""
        var words = KIT_F32P(unsafe_from_address=self.addr(a))
        if self.matrices[a].wide:
            words.unsafe_bitcast[UInt64]()[unsafe_offset=at] = dw(value)
        else:
            words[unsafe_offset=at] = Float32(value)

    # ---- the x_decomp dispatch (x_decomp/descriptor_schema.mojo)
    def dcall(mut self, op: Int, ints: List[Int], s: Float64 = 0.0) raises -> Int:
        """A device-resident operation on pool ids."""
        var floats = List[Float64]()
        if op == XD_DEV_EW or op == XD_DEV_EW + XD_WIDE:
            floats.append(s)
        return entry_ref_call(self.entry, op, List[Int](), ints, floats)

    def hcall(mut self, op: Int, addresses: List[Int], ints: List[Int], s: Float64 = 0.0) raises -> Int:
        """A host-address operation; the caller keeps every address alive."""
        var floats = List[Float64]()
        if op == XD_EW or op == XD_EW + XD_WIDE:
            floats.append(s)
        return entry_ref_call(self.entry, op, addresses, ints, floats)

    def call(mut self, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
        return entry_ref_call(self.entry, op, addresses, ints, floats)

    def shared_zero(mut self) raises -> Int:
        """The kit's 1 x 1 zero (row N294): the absent-operand and unused-index
        constant. Read-only, so one per kit serves all."""
        if self.zero < 0:
            self.zero = self.zeros(1, 1)
        return self.zero

    def close(mut self):
        """Return every device buffer this call allocated to the pool."""
        for i in range(len(self.allocations) - 1, -1, -1):  # driver-loop: over native matrix allocation handles
            try:
                _ = self.dcall(XD_DEV_FREE, [self.allocations[i]])
            except:
                pass
        self.allocations.clear()

    def add(mut self, store: Int, rows: Int, cols: Int, device: Int = -1, narrow: Bool = False) -> Int:
        """narrow: float32 words in a kit of either width."""
        if store >= 0:
            self.stores[store].references += 1
        var result = len(self.matrices)
        self.matrices.append(KitMatrix(store, device, rows, cols, self.wide and not narrow))
        return result

    def _release_store(mut self, a: Int):
        # A matrix that moved to the device drops its host store; the words go
        # when no view (reshape) still reads them, as the Python `_M` dropped
        # its array.
        var store = self.matrices[a].store
        if store >= 0:
            self.stores[store].references -= 1
            if self.stores[store].references == 0:
                self.stores[store].words = List[Float32]()
            self.matrices[a].store = -1

    def n(self, a: Int) -> Int:
        return self.matrices[a].rows * self.matrices[a].cols

    def r(self, a: Int) -> Int:
        return self.matrices[a].rows

    def c(self, a: Int) -> Int:
        return self.matrices[a].cols

    def on_device(self, a: Int) -> Bool:
        return self.matrices[a].device >= 0

    def zeros(mut self, rows: Int, cols: Int) -> Int:
        """`_M.zeros(rows, cols)`."""
        var store = len(self.stores)
        self.stores.append(KitStore(2 * rows * cols if self.wide else rows * cols))
        return self.add(store, rows, cols)

    def single(mut self, addr: Int, rows: Int, cols: Int, there: Bool) raises -> Int:
        """The rows x cols FLOAT32 words at `addr` (there: on the device) as the kit's own numbers: `lend` or `borrow`, and in a kit of
        binary64 ones widened."""
        if not self.wide:
            return self.lend(addr, rows, cols) if there else self.borrow(addr, rows, cols)
        var count = rows * cols
        var a: Int
        if there:
            var id = self.dcall(XD_DEV_ALLOC, [max(count, 1)])
            self.allocations.append(id)
            a = self.add(-1, rows, cols, id, narrow=True)
            _ = self.dcall(XD_DEV_FROM_LENT, [addr, id, count])
        else:
            if count == 0 or addr == 0:
                return self.zeros(rows, cols)
            a = self.add(-1, rows, cols, narrow=True)
            self.matrices[a].borrowed = addr
        return self.widened(a)

    def borrow(mut self, addr: Int, rows: Int, cols: Int) -> Int:
        """`_xd_matrix` without the copy (row N293): a host matrix that reads
        the admitted C-order float32 buffer at `addr` in place (the door keeps
        its owner alive). A resident operation uploads straight from `addr`."""
        if rows * cols == 0 or addr == 0:
            # an empty operand keeps an owned spare word
            return self.zeros(rows, cols)
        var out = self.add(-1, rows, cols)
        self.matrices[out].borrowed = addr
        return out

    def adopt(mut self, handle: Int, rows: Int, cols: Int) raises -> Int:
        """A device matrix holding a training device array's words (core/train_dev_pool.mojo handle `handle`, C
        order, rows * cols >= 1 floats), copied device to device into a pool id this kit owns (XD_DEV_FROM_TRAIN;
        lane vdf-linalg6). The training array is never written: every operation writes a fresh output."""
        self._single(XD_DEV_FROM_TRAIN)
        var count = rows * cols
        var id = self.dcall(XD_DEV_ALLOC, [max(count, 1)])
        self.allocations.append(id)
        _ = self.dcall(XD_DEV_FROM_TRAIN, [handle, id, count])
        return self.add(-1, rows, cols, id)

    # ---- a matrix lent where it lies on the device (lane w890; x_decomp/resident_lent.mojo; core/lent_call.mojo)

    def lend(mut self, address: Int, rows: Int, cols: Int) raises -> Int:
        """The rows x cols >= 1 numbers of the kit's width lent at device `address` as a device matrix of the kit: one device copy."""
        var a = self.device_output(rows, cols)
        _ = self.dcall(XD_DEV_FROM_LENT, [address, self.matrices[a].device, self.words(a)])
        return a

    def land(mut self, a: Int, address: Int) raises:
        """Matrix a's words into the answer's device memory at `address`: one device copy (a small matrix a host step made
        goes up first, `device`)."""
        var count = self.n(a)
        if count:
            _ = self.dcall(self._op(XD_DEV_TO_LENT), [self.device(a), address, count])

    def part(mut self, a: Int, part: Int) raises -> Int:
        """The part (XD_PART_*) of the square matrix a that a function reads."""
        self._single(XD_DEV_PART)
        var n = self.r(a)
        var made = self.device_output(n, n)
        var da = self.device(a)
        _ = self.dcall(XD_DEV_PART, [da, self.matrices[made].device, n, part])
        return made

    def chol(mut self, a: Int, mut info: Int) raises -> Int:
        """The Cholesky factor L, zeros above, of the whole symmetric matrix a; `info` 0, or the leading minor that is not
        positive definite."""
        self._single(XD_DEV_CHOL)
        var n = self.r(a)
        var made = self.device_output(n, n)
        var da = self.device(a)
        info = self.dcall(XD_DEV_CHOL, [da, self.matrices[made].device, n])
        return made

    def trsm(mut self, a: Int, b: Int, lower: Bool, trans: Bool, unit: Bool = False) raises -> Int:
        """X = T^-1 B, T the triangle of a that `lower` names, transposed with `trans`."""
        self._single(XD_DEV_TRSM)
        var x = self.device_output(self.r(b), self.c(b))
        var db = self.device(b)
        var da = self.device(a)
        _ = self.dcall(XD_DEV_TRSM, [da, db, self.matrices[x].device, self.r(b), self.c(b), Int(lower), Int(trans),
                                     Int(unit)])
        return x

    def cho_solve(mut self, l: Int, b: Int) raises -> Int:
        """X = (L L^T)^-1 B, L the lower triangle of l."""
        self._single(XD_DEV_CHO_SOLVE)
        var x = self.device_output(self.r(b), self.c(b))
        var db = self.device(b)
        var dl = self.device(l)
        _ = self.dcall(XD_DEV_CHO_SOLVE, [dl, db, self.matrices[x].device, self.r(b), self.c(b)])
        return x

    def norm(mut self, a: Int, outer: Int, length: Int, inner: Int, kind: Int, p: Float32 = Float32(0)) raises -> Int:
        """XD_NORM of matrix a's words read as (outer, length, inner), length >= 1: the 1 x (outer inner) values."""
        self._single(XD_DEV_NORM)
        var made = self.device_output(1, outer * inner)
        var da = self.device(a)
        _ = entry_ref_call(self.entry, XD_DEV_NORM, List[Int](),
                           [da, self.matrices[made].device, outer, length, inner, kind], [Float64(p)])
        return made

    def permute(mut self, a: Int, extents: List[Int], strides: List[Int]) raises -> Int:
        """Matrix a's words in another axis order: the output's extents and, along each, the input's stride."""
        self._single(XD_DEV_PERMUTE)
        var made = self.device_output(self.r(a), self.c(a))
        var nd = len(extents)
        var ints: List[Int] = [self.device(a), self.matrices[made].device, nd]
        for k in range(16):  # small-loop(the eight extents, then the eight strides)
            var axis = k if k < 8 else k - 8
            var word = 1
            if axis < nd:
                word = extents[axis] if k < 8 else strides[axis]
            ints.append(word)
        _ = self.dcall(XD_DEV_PERMUTE, ints)
        return made

    def svdvals(mut self, a: Int) raises -> Int:
        """linalg.svdvals' values (1 x min(rows, cols), descending) of a device matrix, a wide one through its transpose."""
        self._single(XD_DEV_SVDVALS)
        var x = a
        if self.r(a) < self.c(a):
            x = self.transpose(a)
        var s = self.device_output(1, self.c(x))
        var dx = self.device(x)
        _ = self.dcall(XD_DEV_SVDVALS, [dx, self.matrices[s].device, self.r(x), self.c(x)])
        return s

    def qr_r(mut self, a: Int) raises -> Int:
        """linalg.qr(mode='r')'s R (cols x cols) of a tall device matrix."""
        self._single(XD_DEV_QR_R)
        var r = self.device_output(self.c(a), self.c(a))
        var da = self.device(a)
        _ = self.dcall(XD_DEV_QR_R, [da, self.matrices[r].device, self.r(a), self.c(a)])
        return r

    def tsqr(mut self, a: Int, r: Int) raises -> Int:
        """R (cols x cols) of a tall device matrix into the device matrix r; the factorization's owner handle, which
        `tsqr_apply` frees (or XD_TSQR_Q with no column, when a step between them raises)."""
        self._single(XD_DEV_TSQR_R)
        var da = self.device(a)
        return self.call(XD_DEV_TSQR_R, [0], [da, self.r(a), self.c(a), 1, self.matrices[r].device, -1, 0],
                         List[Float64]())

    def tsqr_apply(mut self, owner: Int, c: Int, rows: Int) raises -> Int:
        """Q C (rows x cols of C) of the factorization `owner`, freed on every path of the operation."""
        var q = self.device_output(rows, self.c(c))
        var dc = self.device(c)
        _ = self.call(XD_DEV_TSQR_Q, [0], [owner, dc, self.matrices[q].device, rows, self.r(c), self.c(c)],
                      List[Float64]())
        return q

    def r_signs(mut self, r: Int) raises -> Int:
        """XD_R_SIGNS on a device R (cols x cols): its rows signed so that its diagonal is not negative, and the diagonal
        matrix of those signs."""
        var signs = self.device_output(self.r(r), self.r(r))
        _ = self.dcall(XD_DEV_R_SIGNS, [self.matrices[r].device, self.matrices[signs].device, self.r(r)])
        return signs

    def pivot_order(mut self, a: Int, parts: Int = 1) raises -> List[Int32]:
        """LAPACK geqp3's column order of a device matrix (x_decomp/pivot_order.mojo). parts 2: a's columns, two by two, are
        those of (re, im) pairs."""
        self._single(XD_DEV_PIVOT_ORDER)
        var cols = self.c(a) // parts
        var order = List[Int32](length=max(cols, 1), fill=Int32(0))
        var da = self.device(a)
        _ = self.call(XD_DEV_PIVOT_ORDER, [Int(order.unsafe_ptr())], [da, self.r(a), cols, parts, I32_MAX], [-1.0])
        return order^

    def pivot_order_upto(mut self, a: Int, parts: Int, steps: Int, tolerance: Float64, mut taken: Int) raises -> List[Int32]:
        """`pivot_order` of a matrix wherever it lies, by the column's own table, that ends after `steps` columns, or where
        the longest remaining part is at most `tolerance` times the first; `taken` is how many were, 0 for a tolerance below 0,
        which asks for no such test and no count (lane w1236)."""
        self._single(XD_DEV_PIVOT_ORDER)
        var cols = self.c(a) // parts
        var order = List[Int32](length=cols + 1, fill=Int32(0))
        if self.r(a) > 0 and cols > 0:
            if self.resident:
                var da = self.device(a)
                _ = self.call(XD_DEV_PIVOT_ORDER, [Int(order.unsafe_ptr())], [da, self.r(a), cols, parts, steps], [tolerance])
            else:
                var pa = self.addr(a)
                _ = self.call(XD_PIVOT_ORDER, [pa, Int(order.unsafe_ptr())], [self.r(a), cols, parts, steps], [tolerance])
        taken = Int(order.pop())
        return order^

    def place(mut self, dst: Int, source: Int, offset: Int) raises:
        """The rows of `source` into columns offset .. of the device matrix `dst`."""
        self._single(XD_DEV_MOVE)
        var count = self.n(source)
        var one = self.shared_zero()
        var ds = self.device(source)
        var di = self.device(one)
        _ = self.dcall(XD_DEV_MOVE, [ds, di, self.matrices[dst].device, MV_PLACE_COLS, count, self.c(source), self.c(dst),
                                     offset, 0, 0, count, self.n(dst), 1])

    def finite(mut self, a: Int) raises -> Bool:
        """Whether every word of the device matrix a is finite, tested there."""
        return self.dcall(self._op(XD_DEV_FINITE), [self.device(a), self.n(a)]) == 0

    def to_train(mut self, a: Int, handle: Int) raises:
        """Matrix a's words into training handle `handle` (a fresh device array of a's element count): one device
        copy (XD_DEV_TO_TRAIN). A host matrix (a small result a host operation made: R, a value vector) is uploaded
        once first (`device`)."""
        self._single(XD_DEV_FROM_TRAIN)
        var count = self.n(a)
        if count:
            _ = self.dcall(XD_DEV_TO_TRAIN, [self.device(a), handle, count])

    def device_output(mut self, rows: Int, cols: Int, narrow: Bool = False) raises -> Int:
        """`_Kit._dout`; narrow: of float32 words in both widths (`widened`)."""
        var handle = self.dcall(XD_DEV_ALLOC, [max(2 * rows * cols if self.wide and not narrow else rows * cols, 1)])
        self.allocations.append(handle)
        return self.add(-1, rows, cols, handle, narrow=narrow)

    def addr(mut self, a: Int) raises -> Int:
        """`_M.s`: the host address of matrix a's words, downloading a device
        matrix once (it moves)."""
        if self.matrices[a].borrowed != 0 and self.matrices[a].device < 0:
            return self.matrices[a].borrowed
        if self.matrices[a].store < 0:
            var count = self.words(a)
            var store = len(self.stores)
            self.stores.append(KitStore(count))
            if count:
                _ = self.hcall(XD_DEV_DOWNLOAD, [Int(self.stores[store].words.unsafe_ptr())],
                               [self.matrices[a].device, count])
            self.stores[store].references = 1
            self.matrices[a].store = store
            self.matrices[a].device = -1
        return Int(self.stores[self.matrices[a].store].words.unsafe_ptr())

    def ptr(mut self, a: Int) raises -> KIT_F32P:
        """`addr` as float32 words: of a matrix of them (module note)."""
        if self.matrices[a].wide:
            raise Error("RuntimeError: the matrix kit: a float64 matrix is read as float32 words")
        return KIT_F32P(unsafe_from_address=self.addr(a))

    def device(mut self, a: Int) raises -> Int:
        """`_Kit._did`: the device id, uploading a host matrix (it moves)."""
        if self.matrices[a].device < 0:
            var count = self.words(a)
            var handle = self.dcall(XD_DEV_ALLOC, [max(count, 1)])
            self.allocations.append(handle)
            if count:
                # straight from the admitted buffer (row N293) or the store
                var source = self.addr(a)
                _ = self.hcall(XD_DEV_UPLOAD, [source], [handle, count])
            self.matrices[a].borrowed = 0
            self._release_store(a)
            self.matrices[a].device = handle
        return self.matrices[a].device

    def constant(mut self, value: Float32, rows: Int = 1, cols: Int = 1) raises -> Int:
        """`_M.of([value] * (rows * cols), rows, cols)` / `_Kit.const`."""
        var out = self.zeros(rows, cols)
        if self.wide:
            var word = dw(Float64(value))
            var words = KIT_F32P(unsafe_from_address=self.addr(out)).unsafe_bitcast[UInt64]()
            for i in range(rows * cols):  # host-column: a fill, as `tsqr_fill_constant`'s
                words[unsafe_offset=i] = word
            return out
        tsqr_fill_constant(self.ptr(out), rows * cols, value)
        return out

    def reshape(mut self, a: Int, rows: Int, cols: Int) -> Int:
        """`_M.reshape`: the same words (a view of the same store or buffer)."""
        var out = self.add(self.matrices[a].store, rows, cols, self.matrices[a].device, narrow=not self.matrices[a].wide)
        self.matrices[out].borrowed = self.matrices[a].borrowed
        return out

    def _mode(self, a: Int, x: Int) -> Int:
        if self.r(x) == self.r(a) and self.c(x) == self.c(a):
            return 0
        if self.r(x) == 1 and self.c(x) == self.c(a):
            return 1
        if self.c(x) == 1 and self.r(x) == self.r(a):
            return 2
        return 3

    def ew(mut self, op: Int, a: Int, b: Int = -1, c: Int = -1, scalar: Float64 = 0.0) raises -> Int:
        """`_Kit.ew(op, A, B, C, s)`."""
        # one shared zero per kit for the absent operands (row N294)
        var zero = self.shared_zero() if (b < 0 or c < 0) else -1
        var ib = zero if b < 0 else b
        var ic = zero if c < 0 else c
        var bm = 3 if b < 0 else self._mode(a, ib)
        var cm = 3 if c < 0 else self._mode(a, ic)
        if b >= 0 and bm == 3 and not (self.r(ib) == 1 and self.c(ib) == 1):
            raise Error("x_decomp: cannot broadcast " + String(self.r(ib)) + "x" + String(self.c(ib)) + " against "
                        + String(self.r(a)) + "x" + String(self.c(a)))
        if c >= 0 and cm == 3 and not (self.r(ic) == 1 and self.c(ic) == 1):
            raise Error("x_decomp: cannot broadcast " + String(self.r(ic)) + "x" + String(self.c(ic)) + " against "
                        + String(self.r(a)) + "x" + String(self.c(a)))
        var rows = self.r(a)
        var cols = self.c(a)
        var words: List[Int] = [op, rows * cols, cols, self.n(ib), bm, self.n(ic), cm]
        if rows * cols and self.resident:
            var out = self.device_output(rows, cols)
            var da = self.device(a)
            var db = self.device(ib)
            var dc = self.device(ic)
            _ = self.dcall(self._op(XD_DEV_EW), [da, db, dc, self.matrices[out].device, words[0], words[1], words[2], words[3],
                                       words[4], words[5], words[6]], scalar)
            return out
        var out = self.zeros(rows, cols)
        if rows * cols:
            var pa = self.addr(a)
            var pb = self.addr(ib)
            var pc = self.addr(ic)
            var po = self.addr(out)
            # every store sits in self.stores, alive through the call
            _ = self.hcall(self._op(XD_EW), [pa, pb, pc, po], words, scalar)
        return out

    def mul_into(mut self, a: Int, b: Int, dst: Int) raises:
        """`ew(OP_MUL, a, b)` with its words written at host address `dst` (the caller's, a's element count) and nowhere
        else on the host."""
        self._single(XD_DEV_DOWNLOAD)
        var count = self.n(a)
        if count == 0:
            return
        if self.resident:
            var made = self.ew(OP_MUL, a, b)
            _ = self.hcall(XD_DEV_DOWNLOAD, [dst], [self.matrices[made].device, count])
            return
        var none = self.shared_zero()
        _ = self.hcall(XD_EW, [self.addr(a), self.addr(b), self.addr(none), dst],
                       [OP_MUL, count, self.c(a), self.n(b), self._mode(a, b), 1, 3])

    def mm(mut self, a: Int, b: Int, ta: Bool = False, tb: Bool = False) raises -> Int:
        """`_Kit.mm(A, B, ta, tb)`."""
        var m = self.c(a) if ta else self.r(a)
        var k = self.r(a) if ta else self.c(a)
        var k2 = self.c(b) if tb else self.r(b)
        var n = self.r(b) if tb else self.c(b)
        if k != k2:
            raise Error("x_decomp: gemm inner dimensions " + String(k) + " and " + String(k2) + " differ")
        var words: List[Int] = [m, k, n, Int(ta), Int(tb)]
        if m * n and m * k and k * n and self.resident:
            var out = self.device_output(m, n)
            var da = self.device(a)
            var db = self.device(b)
            _ = self.dcall(self._op(XD_DEV_GEMM), [da, db, self.matrices[out].device, m, k, n, Int(ta), Int(tb)])
            return out
        var out = self.zeros(m, n)
        if m * n:
            var pa = self.addr(a)
            var pb = self.addr(b)
            var po = self.addr(out)
            _ = self.hcall(self._op(XD_GEMM), [pa, pb, po], words)
        return out

    def _sum(mut self, a: Int, columns: Bool) raises -> Int:
        """`_Kit.colsum` / `rowsum`."""
        var rows = self.r(a)
        var cols = self.c(a)
        var nr = 1 if columns else rows
        var nc = cols if columns else 1
        if rows * cols and self.resident:
            var out = self.device_output(nr, nc)
            var da = self.device(a)
            _ = self.dcall(self._op(XD_DEV_COLSUM if columns else XD_DEV_ROWSUM), [da, self.matrices[out].device, rows, cols])
            return out
        var out = self.zeros(nr, nc)
        var pa = self.addr(a)
        var po = self.addr(out)
        _ = self.hcall(self._op(XD_COLSUM if columns else XD_ROWSUM), [pa, po], [rows, cols])
        return out

    def total_word(mut self, a: Int) raises -> Float32:
        """`_Kit.total(A).s[0]`: rows ascending, then the row sums ascending."""
        var rows = self._sum(a, False)
        var t = self._sum(rows, True)
        return self.ptr(t)[unsafe_offset=0]

    def total_number(mut self, a: Int) raises -> Float64:
        """`total_word` of a kit of either width."""
        return self.number(self._sum(self._sum(a, False), True))

    def max_of(mut self, a: Int) raises -> Int:
        """The largest word of A (n >= 1) as a 1 x 1 matrix of the kit, left where the reduction wrote it (on the
        device of a resident image: nothing comes down): the image's max reduction (XD_DEV_REDUCE / XD_REDUCE op 1,
        the decomposition kit's `reduce(A, 1)`; a max is exact, so the fold order does not matter). Lane w649, for
        linalg.expm's wide route (gemm/linalg_expm_wide.mojo), which reads several of them in ONE download (audit
        w649a)."""
        var n = self.n(a)
        if n == 0:
            raise Error("x_decomp: max of an empty matrix")
        if self.resident:
            var top = self.device_output(1, 1)
            var da = self.device(a)
            _ = self.dcall(self._op(XD_DEV_REDUCE), [da, self.matrices[top].device, n, 1])
            return top
        var top = self.zeros(1, 1)
        var pa = self.addr(a)
        var po = self.addr(top)
        _ = self.hcall(self._op(XD_REDUCE), [pa, po], [n, 1])
        return top

    def max_word(mut self, a: Int) raises -> Float32:
        """The largest word of A (n >= 1), one word down (`max_of`, then that word read)."""
        return self.ptr(self.max_of(a))[unsafe_offset=0]

    def max_number(mut self, a: Int) raises -> Float64:
        """`max_word` of a kit of either width."""
        return self.number(self.max_of(a))

    def onenorm_of(mut self, a: Int) raises -> Int:
        """||A||_1 = max over columns of the column's absolute sum (`abs`, `colsum`, `max_of`: three kit operations,
        every word the same on every column) as a 1 x 1 matrix of the kit, not read (audit w649a). Lane w649."""
        return self.max_of(self._sum(self.ew(OP_ABS, a), True))

    def onenorm(mut self, a: Int) raises -> Float32:
        """||A||_1, one word down (`onenorm_of`, then that word read). Lane w649."""
        return self.ptr(self.onenorm_of(a))[unsafe_offset=0]

    def words_of(mut self, scalars: List[Int]) raises -> List[Float32]:
        """The words of the 1 x 1 matrices `scalars` (k >= 1 of them) in ONE download (audit w649a: a resident image
        read each word with its own synchronisation): an index row [0, 1, .., k - 1] (made on the host once, one
        upload) and k selects, select(index > i - 1/2, scalar i, row), so word i lands at position i and stays there
        (a later select writes only the positions above it); then the k-word row comes down once. A select moves
        words and computes nothing, except the kit cells' flush of a subnormal word to zero (x_decomp/cells.mojo
        `ew_cell`), the same on every column. The host column runs the same k selects on host words (no transfer)."""
        var k = len(scalars)
        var words = self.ptr(self._gathered(scalars))
        var result = List[Float32](capacity=k)
        for i in range(k):  # driver-loop: over the k downloaded words (host words already down)
            result.append(words[unsafe_offset=i])
        return result^

    def numbers_of(mut self, scalars: List[Int]) raises -> List[Float64]:
        """`words_of` of a kit of either width."""
        return self.numbers(self._gathered(scalars))

    def _gathered(mut self, scalars: List[Int]) raises -> Int:
        """The 1 x 1 matrices `scalars` as one row (`words_of`)."""
        var k = len(scalars)
        if k == 1:
            return scalars[0]
        var index = self.zeros(1, k)
        var places = KIT_F32P(unsafe_from_address=self.addr(index))
        if self.wide:
            var doubles = places.unsafe_bitcast[UInt64]()
            for i in range(k):  # driver-loop: over the k gathered scalars (at most 27: the powers of one `_ell`)
                doubles[unsafe_offset=i] = dw(Float64(i))
        else:
            for i in range(k):  # driver-loop: over the k gathered scalars (as above)
                places[unsafe_offset=i] = Float32(i)
        var row = self.zeros(1, k)
        for i in range(k):  # driver-loop: over the k gathered scalars
            row = self.ew(OP_SELECT, index, scalars[i], row, scalar=Float64(i) - 0.5)
        return row

    def gesv(mut self, a: Int, b: Int, mut singular: Bool) raises -> Int:
        """X = A^-1 B by one LU with partial pivoting and the solve of B's columns (XD_DEV_LU_GESV on the device,
        XD_LU_GESV on the host: the same launches and words, `DevExec.lu_gesv` / `HostExec.lu_gesv`, linalg.solve's
        body). A and B are left as they are. `singular`: the factor met a zero pivot (info != 0). Lane w649.

        OF BINARY64 NUMBERS (lane S10e) the LU is not asked: its trailing updates are tuned for float32 words
        (x_decomp/device.mojo `launch_lu`). X = V ((U^T B) / s) by the kit's singular value decomposition; `singular`: the
        smallest value is at the rounding of the largest."""
        var n = self.r(a)
        var nrhs = self.c(b)
        if self.wide:
            singular = False
            if n == 0 or nrhs == 0:
                return self.zeros(n, nrhs)
            var s = 0
            var vt = 0
            var u = lin_svd_tall_run(self, a, False, 0.0, s, vt)
            var values = self.numbers(s)
            singular = not (values[n - 1] > values[0] * Float64(n) * 2.220446049250313e-16)
            if singular:
                return self.zeros(n, nrhs)
            var inner = self.ew(OP_DIV, self.mm(u, b, ta=True), self.reshape(s, n, 1))
            return self.mm(vt, inner, ta=True)
        var info = self.zeros(1, 1)
        var pinfo = self.addr(info)
        var x: Int
        if n * nrhs and self.resident:
            x = self.device_output(n, nrhs)
            var da = self.device(a)
            var db = self.device(b)
            var dx = self.matrices[x].device
            _ = self.call(XD_DEV_LU_GESV, [pinfo], [da, db, dx, n, nrhs], List[Float64]())
        else:
            x = self.copy(b)
            if n * nrhs:
                var pa = self.addr(a)
                var px = self.addr(x)
                _ = self.hcall(XD_LU_GESV, [pa, px, pinfo], [n, nrhs])
        singular = self.ptr(info)[unsafe_offset=0] != Float32(0)
        return x

    def move(mut self, a: Int, idx: Int, rows: Int, cols: Int, words: List[Int], resident: Bool) raises -> Int:
        """A move into a fresh rows x cols output; words = [op, count, a1,
        a2, a3, ist, ioff, nsrc, ndst, nidx]."""
        if rows * cols and resident:
            var out = self.device_output(rows, cols)
            var da = self.device(a)
            var di = self.device(idx)
            var ints: List[Int] = [da, di, self.matrices[out].device]
            for i in range(len(words)):  # driver-loop: native Mojo values, no CPython call: (params: the ten move words): 10
                ints.append(words[i])
            _ = self.dcall(self._op(XD_DEV_MOVE), ints)
            return out
        var out = self.zeros(rows, cols)
        if rows * cols:
            var pa = self.addr(a)
            var pi = self.addr(idx)
            var po = self.addr(out)
            _ = self.hcall(self._op(XD_MOVE), [pa, pi, po], words)
        return out

    def take_rows(mut self, a: Int, idx: Int) raises -> Int:
        """`_M.take_rows(idx)` (the kit's TAKE_ROWS move; idx exact floats)."""
        if self.r(a) >= F32_INDEX_MAX:
            raise Error("x_decomp: take_rows exceeds the float32 row-index bound (2^24 rows)")
        var count = self.n(idx)
        var cols = self.c(a)
        return self.move(a, idx, count, cols, [MV_TAKE_ROWS, count * cols, cols, 0, 0, 1, 0, self.n(a), count * cols,
                                               count], self.resident)

    def take_cols(mut self, a: Int, start: Int, stop: Int) raises -> Int:
        """`_M.take_cols(range(start, stop))`: gathered on the device when
        the matrix is resident there, else one host copy."""
        var rows = self.r(a)
        var cols = self.c(a)
        var width = stop - start
        if (self.on_device(a) or self.wide) and width and rows * width > 0 and rows < F32_INDEX_MAX and cols < F32_INDEX_MAX:
            var idx = self.index_zeros(1, width)
            var p = self.ptr(idx)
            for t in range(width):  # driver-loop: over the selected column indices (matrix columns)
                p[unsafe_offset=t] = Float32(start + t)
            return self.move(a, idx, rows, width, [MV_TAKE_COLS, rows * width, width, cols, 0, 0, 0, rows * cols,
                                                   rows * width, width], self.resident)
        var out = self.zeros(rows, width)
        if rows * width:
            tsqr_copy_columns(self.ptr(a), self.ptr(out), rows, cols, start, width)
        return out

    def transpose(mut self, a: Int) raises -> Int:
        """`_M.T`."""
        var rows = self.r(a)
        var cols = self.c(a)
        var count = rows * cols
        if rows == 1 or cols == 1:
            return self.reshape(a, cols, rows)
        var words: List[Int] = [MV_TRANSPOSE, count, rows, cols, 0, 0, 0, count, count, 1]
        if count and count < I32_MAX and self.resident:
            # the index operand is unused: the source's own id stands in
            var da = self.device(a)
            var out = self.device_output(cols, rows)
            var ints: List[Int] = [da, da, self.matrices[out].device]
            for i in range(len(words)):  # driver-loop: native Mojo values, no CPython call: (params: the ten move words): 10
                ints.append(words[i])
            _ = self.dcall(self._op(XD_DEV_MOVE), ints)
            return out
        var out = self.zeros(cols, rows)
        if count:
            var one = self.shared_zero()
            var pa = self.addr(a)
            var pi = self.addr(one)
            var po = self.addr(out)
            _ = self.hcall(self._op(XD_MOVE), [pa, pi, po], words)
        return out

    def strided(mut self, a: Int, count: Int, stride: Int, offset: Int = 0) raises -> Int:
        """`_Kit.strided(A, count, stride, off)`."""
        var actual = offset + 1 if count == 1 else stride
        var idx = self.index_zeros(1, 1)
        self.put(idx, 0, Float64(offset))
        return self.move(a, idx, 1, count, [MV_TAKE_COLS, count, 1, actual, 0, 0, 0, self.n(a), count, 1],
                         self.resident)

    def word(mut self, a: Int) raises -> Float32:
        """`_Kit.word(A)`: the first value, one word down."""
        var index = a
        if self.on_device(a) and self.n(a) > 1:
            index = self.strided(a, 1, 1)
        return self.ptr(index)[unsafe_offset=0]

    def order(mut self, a: Int) raises -> Int:
        """`_Kit.order(A)`: the stable ascending order (ties to the lower
        index) as an n x 1 matrix of exact floats; NaN refused."""
        self._single(XD_ORDER)
        var n = self.n(a)
        if n and self.resident:
            if n >= F32_INDEX_MAX:
                raise Error("x_decomp: order_f exceeds the float32 index bound")
            # `_refuse_nan`: the max is NaN when any value is
            var maximum = self.device_output(1, 1)
            var da = self.device(a)
            _ = self.dcall(XD_DEV_REDUCE, [da, self.matrices[maximum].device, n, 1])
            var v = self.word(maximum)
            if v != v:
                raise Error("x_decomp: a NaN has no order (refused)")
            var out = self.device_output(n, 1)
            var count = self.device_output(1, 1)
            _ = self.dcall(XD_DEV_ORDER, [da, da, self.matrices[out].device, self.matrices[count].device, n, 0, 0])
            return out
        var out = self.zeros(n, 1)
        if n:
            var pa = self.addr(a)
            var po = self.addr(out)
            _ = self.hcall(XD_ORDER, [pa, po], [n])
        return out

    def order_small(mut self, a: Int) raises -> Int:
        """`_Kit.order_small(A)` (ties to the lower index, NaN last)."""
        self._single(XD_ORDER_SMALL)
        var n = self.n(a)
        if n and self.resident:
            var out = self.device_output(n, 1)
            var da = self.device(a)
            _ = self.dcall(XD_DEV_ORDER_SMALL, [da, self.matrices[out].device, n])
            return out
        var out = self.zeros(n, 1)
        if n:
            var pa = self.addr(a)
            var po = self.addr(out)
            _ = self.hcall(XD_ORDER_SMALL, [pa, po], [n])
        return out

    def take_cols_m(mut self, a: Int, idx: Int, w: Int) raises -> Int:
        """`_Kit.take_cols_m(A, idx, w)`."""
        var rows = self.r(a)
        var cols = self.c(a)
        return self.move(a, idx, rows, w, [MV_TAKE_COLS, rows * w, w, cols, 0, 0, 0, rows * cols, rows * w, w],
                         self.resident)

    def hstack2(mut self, a: Int, b: Int) raises -> Int:
        """`_Kit.hstack([a, b])` (PLACE_COLS moves; `_hstack` on a host kit)."""
        var rows = self.r(a)
        var w = self.c(a) + self.c(b)
        var resident = self.resident and rows * w > 0
        var out = self.device_output(rows, w) if resident else self.zeros(rows, w)
        var offset = 0
        for part in range(2):  # driver-loop: over the two stacked matrices
            var source = a if part == 0 else b
            var count = self.n(source)
            if count:
                var words: List[Int] = [MV_PLACE_COLS, count, self.c(source), w, offset, 0, 0, count, rows * w, 1]
                var one = self.shared_zero()
                if resident:
                    var ds = self.device(source)
                    var di = self.device(one)
                    var ints: List[Int] = [ds, di, self.matrices[out].device]
                    for i in range(len(words)):  # driver-loop: native Mojo values, no CPython call: (params: the ten move words): 10
                        ints.append(words[i])
                    _ = self.dcall(self._op(XD_DEV_MOVE), ints)
                else:
                    var ps = self.addr(source)
                    var pi = self.addr(one)
                    var po = self.addr(out)
                    _ = self.hcall(self._op(XD_MOVE), [ps, pi, po], words)
            offset += self.c(source)
        return out

    def neg_signs(mut self, v: Int) raises -> Int:
        """`_Kit.neg_signs(V)`: -1 where V < 0, else +1 (NaN: +1)."""
        var negated = self.ew(OP_SCALE, v, scalar=-1.0)
        # the two constants, made once per kit (row N294); read-only operands
        if self.minus_one < 0:
            self.minus_one = self.constant(-1.0)
            self.plus_one = self.constant(1.0)
        return self.ew(OP_SELECT, negated, self.minus_one, self.plus_one, 0.0)

    def copy(mut self, a: Int) raises -> Int:
        """`_M.copy()`: a host copy (a device matrix is downloaded first)."""
        var rows = self.r(a)
        var cols = self.c(a)
        var out = self.zeros(rows, cols)
        if rows * cols:
            unsafe_memcpy(dest=KIT_F32P(unsafe_from_address=self.addr(out)), src=KIT_F32P(unsafe_from_address=self.addr(a)),
                          count=self.words(out))
        return out

    def geqrf(mut self, a: Int, mut tau: Int) raises -> Int:
        """`_Kit.geqrf(A)`: (h, tau), LAPACK geqrf's factored form. On a
        resident kit h and tau are made and kept on the device
        (XD_DEV_GEQRF, lane vdf-linalg2 2026-11-24: was the host-address
        XD_GEQRF, which uploaded A and downloaded h and tau each call; the
        same kernel on the same words)."""
        var kk = min(self.r(a), self.c(a))
        if self.resident and kk > 0:
            var dh = self.device_output(self.r(a), self.c(a))
            tau = self.device_output(1, kk)
            var da = self.device(a)
            _ = self.dcall(self._op(XD_DEV_GEQRF), [da, self.matrices[dh].device, self.matrices[tau].device,
                                          self.r(a), self.c(a)])
            return dh
        var h = self.copy(a)
        tau = self.zeros(1, kk)
        var ph = self.addr(h)
        var pt = self.addr(tau)
        _ = self.hcall(self._op(XD_GEQRF), [ph, pt], [self.r(a), self.c(a)])
        return h

    def orgqr(mut self, h: Int, tau: Int, qc: Int) raises -> Int:
        """`_Kit.orgqr(h, tau, qc)`: on the device when h is resident there
        (XD_DEV_ORGQR; was XD_ORGQR, which uploaded h and tau again)."""
        if self.resident and self.on_device(h) and qc > 0:
            var dq = self.device_output(self.r(h), qc)
            var dh = self.device(h)
            var dt = self.device(tau)
            _ = self.dcall(self._op(XD_DEV_ORGQR), [dh, dt, self.matrices[dq].device, self.r(h), self.c(h), self.c(tau), qc])
            return dq
        var q = self.zeros(self.r(h), qc)
        var ph = self.addr(h)
        var pt = self.addr(tau)
        var pq = self.addr(q)
        _ = self.hcall(self._op(XD_ORGQR), [ph, pt, pq], [self.r(h), self.c(h), self.c(tau), qc])
        return q

    def triu(mut self, h: Int, r: Int) raises -> Int:
        """`_triu(h, r)`: the first r rows of h, every word below the
        diagonal zero. On the device when h is resident there (XD_DEV_TRIU,
        lane vdf-linalg2: was the door's host `_lin_triu` on the downloaded
        h); a host h is cut on the host (the CPU column). Data movement."""
        var c = self.c(h)
        if r * c and self.resident and self.on_device(h):
            var out = self.device_output(r, c)
            var dh = self.device(h)
            _ = self.dcall(self._op(XD_DEV_TRIU), [dh, self.matrices[out].device, r, c])
            return out
        var out = self.zeros(r, c)
        if r * c:
            var item = 2 if self.wide else 1  # float32 words a number
            var dst = KIT_F32P(unsafe_from_address=self.addr(out))
            unsafe_memcpy(dest=dst, src=KIT_F32P(unsafe_from_address=self.addr(h)), count=item * r * c)
            for i in range(1, r):  # host-column: one zero fill per row of a host factor (the CPU image's triu)
                var w = min(i, c)
                if w:
                    unsafe_memset_zero(dst.unsafe_offset(item * i * c), item * w)
        return out

    def eigh(mut self, a: Int, uplo: Int, mut v: Int) raises -> Int:
        """`_Kit.eigh(A, uplo)`: (w 1 x n ascending, v n x n columns)."""
        self._single(XD_EIGH)
        var n = self.r(a)
        if n >= 1 and self.dev_eigh and self.on_device(a):
            # lane vdf-linalg6: a device matrix (a training device array the kit adopted) is solved where it lives:
            # XD_DEV_EIGH_TO is XD_EIGH's route (a device copy, the triangle mirrored for uplo 1 / 2, `eigh_into`)
            # with w and v left on the device; the same words as the host operand's XD_EIGH.
            var dw = self.device_output(1, n)
            v = self.device_output(n, n)
            var da = self.device(a)
            _ = self.dcall(XD_DEV_EIGH_TO, [da, self.matrices[dw].device, self.matrices[v].device, n, uplo])
            return dw
        var w = self.zeros(1, n)
        v = self.zeros(n, n)
        # TOMBSTONE: the device-resident x_decomp_dev_eigh branch (dead code: both callers,
        # linalg_ops_decomp `_lin_eigh` and `svd(hermitian=True)`, pass a freshly borrowed host
        # matrix, so `on_device(a)` was never true) deleted 2026-11-09 by f2b6b13bd3; code recoverable
        # at f2b6b13bd3^.
        # Restore: git apply experiments/removed/dead_code_p5_20261109.patch
        var pa = self.addr(a)
        var pw = self.addr(w)
        var pv = self.addr(v)
        _ = self.hcall(XD_EIGH, [pa, pw, pv], [n, uplo])
        return w

    def svd(mut self, a: Int, mut vt: Int) raises -> Int:
        """`_Kit.svd(A)`: (S 1 x n descending, Vt n x n) of a tall A. A resident image leaves both on the device
        (XD_DEV_SVD_TO, lane w890: were brought down, sent up and ordered there by four more operations)."""
        var m = self.r(a)
        var n = self.c(a)
        if m >= n and n >= 1 and (self.dev_svd or (self.wide and self.resident)):
            var ds = self.device_output(1, n)
            vt = self.device_output(n, n)
            var da = self.device(a)
            _ = self.dcall(self._op(XD_DEV_SVD_TO), [da, self.matrices[ds].device, self.matrices[vt].device, m, n])
            return ds
        var s = self.zeros(1, n)
        var v = self.zeros(n, n)
        var pa = self.addr(a)
        var ps = self.addr(s)
        var pv = self.addr(v)
        _ = self.hcall(self._op(XD_SVD), [pa, ps, pv], [m, n])
        if self.wide:
            # (the table's binary64 form answers s in order and V^T, as the device's: x_decomp/wide_ops.mojo `_svd`)
            vt = v
            return s
        # descending, ties to the lower index: the stable ascending order of -s
        var negated = self.ew(OP_SCALE, s, scalar=-1.0)
        var o = self.order(negated)
        var st = self.transpose(s)
        var taken = self.take_rows(st, o)
        var sorted_s = self.transpose(taken)
        var vtt = self.transpose(v)
        vt = self.take_rows(vtt, o)
        return sorted_s

    def orth_diag(mut self, a: Int, mut diag: Int) raises -> Int:
        """`_Kit.orth_diag(A)`: (Q, the passes' R-diagonal products)."""
        self._single(XD_ORTH_DIAG)
        var rows = self.r(a)
        var cols = self.c(a)
        diag = self.zeros(1, cols)
        if rows * cols and self.resident:
            var q = self.device_output(rows, cols)
            var da = self.device(a)
            var pd = self.addr(diag)
            _ = self.call(XD_DEV_ORTH_DIAG, [pd], [da, self.matrices[q].device, rows, cols], List[Float64]())
            return q
        var q = self.copy(a)
        var pq = self.addr(q)
        var pd = self.addr(diag)
        _ = self.hcall(XD_ORTH_DIAG, [pq, pd], [rows, cols])
        return q

    def rank_above(mut self, s: Int, n: Int, rtol: Float64) raises -> Int:
        """How many of the n singular values at s are > 0 and > s[0] * rtol
        (x_decomp/api.mojo `rank_above_run`). Read through a view, so values on the device stay there."""
        if self.wide:
            var values = self.numbers(s)
            var count = 0
            for i in range(n):  # small-loop(the singular values)
                if values[i] > 0.0 and values[i] > values[0] * rtol:
                    count += 1
            return count
        var view = self.reshape(s, self.r(s), self.c(s))
        var ps = self.addr(view)
        return self.call(XD_RANK, [ps], [n], [rtol])

    def eye(mut self, rows: Int, cols: Int) raises -> Int:
        """The identity, made on the kit's column (XD_DEV_EYE, lane w778)."""
        if rows * cols and self.resident:
            var made = self.device_output(rows, cols)
            _ = self.dcall(self._op(XD_DEV_EYE), [self.matrices[made].device, rows, cols])
            return made
        var out = self.zeros(rows, cols)
        if self.wide:
            var one = dw(1.0)
            var doubles = KIT_F32P(unsafe_from_address=self.addr(out)).unsafe_bitcast[UInt64]()
            for i in range(min(rows, cols)):  # host-column: the diagonal, as `tsqr_fill_eye`'s
                doubles[unsafe_offset=i * (cols + 1)] = one
            return out
        tsqr_fill_eye(self.ptr(out), rows, cols)
        return out

    def absmax_signs(mut self, a: Int, by_col: Bool) raises -> Int:
        """lane w530-t13 (linalg.svd's sign rule): the sign of each column (by_col: a 1 x cols matrix) or row (rows
        x 1) of a, that of its largest-|.| entry, ties to the lower index, -1 only when that entry is negative
        (x_decomp/cells.mojo `absmax_sign_cell`, scikit-learn's svd_flip: XD_ABSMAX_SIGN, or XD_DEV_ABSMAX on a
        device matrix)."""
        var rows = self.r(a)
        var cols = self.c(a)
        var out_rows = 1 if by_col else rows
        var out_cols = cols if by_col else 1
        if rows * cols and self.resident:
            var out = self.device_output(out_rows, out_cols)
            var da = self.device(a)
            _ = self.dcall(self._op(XD_DEV_ABSMAX), [da, self.matrices[out].device, rows, cols, Int(by_col)])
            return out
        var out = self.zeros(out_rows, out_cols)
        if rows * cols:
            var pa = self.addr(a)
            var po = self.addr(out)
            _ = self.hcall(self._op(XD_ABSMAX_SIGN), [pa, po], [rows, cols, Int(by_col)])
        return out
    # (LinKit.norm_reduce, the lane's thin XD_NORM call, deleted by audit w530-t13a: its callers take
    # x_decomp/matrix_norm_run.mojo `norm_reduce_into`, the one XD_NORM call with numpy's empty-reduction answers)


def lin_svd_tall_run(mut kit: LinKit, a: Int, full: Bool, rtol: Float64, mut s_out: Int, mut vt_out: Int) raises -> Int:
    """`_svd_tall(k, A, full)`: (U, S, Vt) of a tall A; returns U. `rtol` is
    the module's `_SVD_NULL_RTOL_MODULE`, read by the door's UNPACK.

    Of binary64 numbers (lane S10e; thin only) the null values are those at
    that format's own rounding of the largest, `rtol` being float32's; U is
    the QR's Q at every rank, and zeros beside a null value."""
    var m = kit.r(a)
    var n = kit.c(a)
    var vt = 0
    var s = kit.svd(a, vt)
    s_out = s
    vt_out = vt
    var r = 0
    if n:
        # the numerical rank, counted in Mojo (x_decomp/api.mojo rank_above_run)
        r = kit.rank_above(s, n, 2.220446049250313e-16 if kit.wide else rtol)
    var av = kit.mm(a, vt, tb=True)
    var num = kit.take_cols(av, 0, r) if r < n else av
    var den = kit.take_cols(s, 0, r) if r < n else s
    var ug = kit.ew(OP_DIV, num, den)
    var width = m if full else n
    if kit.wide:
        if full:
            kit._single(XD_SVD)
        if r == 0:
            return kit.zeros(m, n)
        var tau = 0
        var h = kit.geqrf(ug, tau)
        var q = kit.orgqr(h, tau, r)
        var signed = kit.ew(OP_MUL, q, kit.neg_signs(kit.strided(h, r, r + 1, 0)))
        return signed if r == n else kit.hstack2(signed, kit.zeros(m, n - r))
    if r == n and width == n:
        var d = 0
        var qo = kit.orth_diag(ug, d)
        var zero = kit.zeros(1, 1)
        var magnitude = kit.ew(OP_ABS, d)
        var guarded = kit.ew(OP_LE, magnitude, zero)
        if kit.total_word(guarded) == 0:
            var column_signs = kit.neg_signs(d)
            return kit.ew(OP_MUL, qo, column_signs)
    if r == 0:
        return kit.eye(m, width)
    var tau = 0
    var h = kit.geqrf(ug, tau)
    var qc = kit.orgqr(h, tau, width)
    var diagonal = kit.strided(h, r, r + 1, 0)
    var sg = kit.neg_signs(diagonal)
    if width > r:
        var trailing = kit.constant(1.0, 1, width - r)
        sg = kit.hstack2(sg, trailing)
    return kit.ew(OP_MUL, qc, sg)


def lin_svd_hermitian_run(mut kit: LinKit, m: Int, rows: Int, mut s_out: Int, mut vt_out: Int) raises -> Int:
    """`svd(a, hermitian=True)` of the square matrix m: returns U; S and Vt
    through the out words."""
    var v = 0
    var w = kit.eigh(m, 1, v)
    # numpy: argsort(|w|) (ascending) reversed, so equal magnitudes come
    # higher index first: the stable ascending order of -|w| read back
    # to front, on the kit
    var rev = kit.zeros(1, rows)
    var rp = kit.ptr(rev)
    for t in range(rows):  # driver-loop: over the index table n-1 .. 0 (matrix columns)
        rp[unsafe_offset=t] = Float32(rows - 1 - t)
    var wr = kit.take_cols_m(w, rev, rows)
    var wr_abs = kit.ew(OP_ABS, wr)
    var keys = kit.ew(OP_SCALE, wr_abs, scalar=-1.0)
    var o = kit.order_small(keys)
    var o_row = kit.reshape(o, 1, rows)
    var o_neg = kit.ew(OP_SCALE, o_row, scalar=-1.0)
    var order = kit.ew(OP_ADDS, o_neg, scalar=Float64(rows - 1))
    var w_abs = kit.ew(OP_ABS, w)
    s_out = kit.take_cols_m(w_abs, order, rows)
    var u = kit.take_cols_m(v, order, rows)
    var ut = kit.transpose(u)
    var w_ordered = kit.take_cols_m(w, order, rows)
    var w_signs = kit.neg_signs(w_ordered)
    var signs = kit.reshape(w_signs, rows, 1)
    vt_out = kit.ew(OP_MUL, ut, signs)
    return u


# Moved verbatim from bindings/linalg_ops_decomp_run.mojo (lane bindings-inline, 2026-11-22).
# RUN piece of the linalg decompositions (bindings/linalg_ops_decomp.mojo):
# the TSQR route test. Typed Mojo only, no Python import
# (tools/python_free_dirs.sh); moved unchanged (lane rs-decomposition,
# 2026-11-12).

comptime TS_MAX_N = 512


def _lin_tsqr_on(rows: Int, cols: Int) -> Bool:
    """`_tsqr_on(rows, cols)`: tall and at most TS_MAX_N wide."""
    return cols >= 1 and cols <= TS_MAX_N and rows >= cols
