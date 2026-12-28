# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSE WORDS OF AN EIGENPROBLEM THAT IS SOLVED WHOLE (sparse.linalg.eigsh and eigs of a small or nearly full matrix with
sigma, M, Minv or OPinv: spectral/sparse_pencil_run.mojo, spectral/sparse_eigs_run.mojo `eigs_dense`), where the library
computes: `DenseWords` is a matrix as rows x cols float32 words in C order, in device memory of a GPU library and in host
memory of a CPU library, whatever the caller gave. So on a GPU no matrix comes home: a matrix lent on the device is read or
laid out there, a host one goes up once, and between two steps the words stay.

Beside it the three steps that no other file has, each one cell for the host's tasks and the device's threads: the real
system of a complex shift, a complex block's two parts, and the wanted columns of the eigenvectors as (re, im) pairs; and
linalg.eig's own run (decomposition/eig_general_run.mojo, decomposition/qz_run.mojo) with its vectors left where they were
made and its eigenvalues, which the choice of the wanted ones reads, on the host.

CARE: once per call. State: none."""
from max.gpu.host import DeviceBuffer
from core.device_lent import answer_land, answer_words
from core.fn_entry_kit import FnResult, fn_lent, FN_C64, FN_F32
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.sparse_admit import SPARSE_LAYOUT_BIT
from decomposition.eig_general_run import GE_TPB, GeRun, _gid, _grid
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from spectral.krylov_small import field_words, general_run
from spectral.sparse_lent import lent_csr, lent_dense, operand_there
from spectral.sparse_operand import sparse_dense_words
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_fma, tf_mul
from x_decomp.linalg_ops_kit_run import LinKit


# ---------------------------------------------------------------- the words


struct DenseWords[DEVICE: Bool](Movable):
    """A matrix' words on the library's column (module note); a caller's dense array there already is read in place."""
    #: the address of the first word, 0 without a matrix
    var at: Int
    var held: List[Float32]
    var laid: List[DeviceBuffer[DType.float32]]

    def __init__(out self):
        """No matrix."""
        self.at = 0
        self.held = List[Float32]()
        self.laid = List[DeviceBuffer[DType.float32]]()

    def __init__(out self, count: Int) raises:
        """Room for `count` words, written by a run."""
        self.at = 0
        self.held = List[Float32]()
        self.laid = List[DeviceBuffer[DType.float32]]()
        comptime if Self.DEVICE:
            self.laid.append(process_ctx[TD_CTX_SLOT]().enqueue_create_buffer[DType.float32](max(count, 1)))
            self.at = Int(self.laid[0].unsafe_ptr())
        else:
            self.held = List[Float32](unsafe_uninit_length=max(count, 1))
            self.at = Int(self.held.unsafe_ptr())

    def __init__(out self, address: Int, dtype: Int, rows: Int, cols: Int, who: String) raises:
        """The matrix argument at `address`, dense or sparse. Waits on a GPU, unless it lies there dense."""
        self.at = address
        self.held = List[Float32]()
        self.laid = List[DeviceBuffer[DType.float32]]()
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            if operand_there(address, dtype):
                if (dtype & SPARSE_LAYOUT_BIT) == 0:
                    return
                var given = lent_csr(address, dtype, rows, cols, who)
                self.laid.append(lent_dense(given))
                ctx.synchronize()
                _ = given^  # read by the launch the wait ended
            else:
                var words = List[Float32]()  # (a sparse matrix laid out)
                var host = sparse_dense_words(address, dtype, rows, cols, who, words)
                var made = ctx.enqueue_create_buffer[DType.float32](max(rows * cols, 1))
                if rows * cols > 0:
                    ctx.enqueue_copy(dst_buf=made, src_ptr=F32Ptr(unsafe_from_address=host))
                ctx.synchronize()
                _ = len(words)  # read by the copy the wait ended
                self.laid.append(made^)
            self.at = Int(self.laid[0].unsafe_ptr())
        else:
            self.at = sparse_dense_words(address, dtype, rows, cols, who, self.held)

    def __init__(out self, mut kit: LinKit, m: Int) raises:
        """The words of a matrix of the kit, which may close after."""
        comptime if Self.DEVICE:
            self = Self(kit.n(m))
            kit.land(m, self.at)
        else:
            self = Self()
            self.held.extend(fn_lent[DType.float32](kit.addr(m), kit.n(m)))
            self.at = Int(self.held.unsafe_ptr())

    def matrix(self, mut kit: LinKit, rows: Int, cols: Int, first: Int = 0) raises -> Int:
        """rows x cols of the words, from word `first` on, as a matrix of the kit; this value is named after its last read."""
        comptime if Self.DEVICE:
            return kit.lend(self.at + 4 * first, rows, cols)
        else:
            return kit.borrow(self.at + 4 * first, rows, cols)

    def words(self, first: Int = 0) -> F32Ptr:
        """The words for a task or a launch, whose caller names this value after the join or the wait."""
        return F32Ptr(unsafe_from_address=self.at + 4 * first)

    def keep(self):
        """Named after the last read through `at`."""
        pass


# ---------------------------------------------------------------- the cells


@always_inline
def shift_system_cell(a: F32Ptr, m: F32Ptr, weighted: Bool, big: F32Ptr, right: F32Ptr, n: Int, p: Float32, s: Float32,
                      t: Int):
    """Entry t = (i, j) of A and M (without `weighted` the identity, m unread) in the four blocks of [[C, s M], [-s M, C]],
    C = A - p M, and the two of [M; 0]."""
    var i = t // n
    var j = t - i * n
    var mass = Float32(1.0) if i == j else Float32(0.0)
    if weighted:
        mass = m.unsafe_load(t)
    var c = tf_fma(-p, mass, a.unsafe_load(t))
    var turn = tf_mul(s, mass)
    big.unsafe_store(2 * i * n + j, c)
    big.unsafe_store(2 * i * n + n + j, turn)
    big.unsafe_store(2 * (n + i) * n + j, -turn)
    big.unsafe_store(2 * (n + i) * n + n + j, c)
    right.unsafe_store(t, mass)
    right.unsafe_store(n * n + t, Float32(0.0))


@always_inline
def split_cell(v: F32Ptr, x: F32Ptr, y: F32Ptr, width: Int, t: Int):
    """Number t of `width` words a number (2 a complex one's, 1 a real one's) in its two parts."""
    x.unsafe_store(t, v.unsafe_load(width * t))
    y.unsafe_store(t, v.unsafe_load(width * t + 1) if width == 2 else Float32(0.0))


@always_inline
def column_cell(v: F32Ptr, columns: I32Ptr, dst: F32Ptr, n: Int, k: Int, width: Int, t: Int):
    """Pair t = (i, c) of the answer: row i of the column of v, n x n numbers of `width` words, that columns[c] names."""
    var i = t // k
    var from_at = width * (i * n + Int(columns.unsafe_load(t - i * k)))
    dst.unsafe_store(2 * t, v.unsafe_load(from_at))
    dst.unsafe_store(2 * t + 1, v.unsafe_load(from_at + 1) if width == 2 else Float32(0.0))


def shift_system_kernel(a: F32Ptr, m: F32Ptr, weighted: Int32, big: F32Ptr, right: F32Ptr, n: Int64, p: Float32, s: Float32):
    var t = _gid()
    if t < Int(n) * Int(n):
        shift_system_cell(a, m, weighted != 0, big, right, Int(n), p, s, t)


def split_kernel(v: F32Ptr, x: F32Ptr, y: F32Ptr, width: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        split_cell(v, x, y, Int(width), t)


def column_kernel(v: F32Ptr, columns: I32Ptr, dst: F32Ptr, n: Int64, k: Int64, width: Int64):
    var t = _gid()
    if t < Int(n) * Int(k):
        column_cell(v, columns, dst, Int(n), Int(k), Int(width), t)


# ---------------------------------------------------------------- the steps


def shift_system[DEVICE: Bool](a: DenseWords[DEVICE], m: DenseWords[DEVICE], n: Int, p: Float32, s: Float32,
                               big: DenseWords[DEVICE], right: DenseWords[DEVICE]) raises:
    """The real system of the shift p + i s (`shift_system_cell`): 2 n x 2 n words into `big`, 2 n x n into `right`. Waits."""
    var pa = a.words()
    var weighted = m.at != 0
    var pm = m.words() if weighted else pa
    var pb = big.words()
    var pr = right.words()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        ctx.enqueue_function[shift_system_kernel](pa, pm, Int32(1 if weighted else 0), pb, pr, Int64(n), p, s,
                                                  grid_dim=_grid(n * n), block_dim=GE_TPB)
        ctx.synchronize()
    else:

        def row(i: Int) {imm pa, imm pm, imm weighted, imm pb, imm pr, imm n, imm p, imm s}:
            for t in range(i * n, (i + 1) * n):  # this row's entries
                shift_system_cell(pa, pm, weighted, pb, pr, n, p, s, t)

        host_parallelize(row, n, 6 * n * n)


def split_parts[DEVICE: Bool](v: DenseWords[DEVICE], width: Int, n: Int, x: DenseWords[DEVICE], y: DenseWords[DEVICE]) raises:
    """The real and the imaginary parts of the n x n numbers v, of `width` words each. Waits."""
    var pv = v.words()
    var px = x.words()
    var py = y.words()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        ctx.enqueue_function[split_kernel](pv, px, py, Int64(width), Int64(n * n), grid_dim=_grid(n * n), block_dim=GE_TPB)
        ctx.synchronize()
    else:

        def row(i: Int) {imm pv, imm px, imm py, imm width, imm n}:
            for t in range(i * n, (i + 1) * n):  # this row's numbers
                split_cell(pv, px, py, width, t)

        host_parallelize(row, n, 2 * n * n)


def take_columns[DEVICE: Bool](v: DenseWords[DEVICE], width: Int, n: Int, columns: List[Int32], dst: Int, there: Bool) raises:
    """The columns of v that `columns` names, n x k pairs, as the answer at `dst`: device words, published (`there`), or host
    words. Waits."""
    var k = len(columns)
    var pv = v.words()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var index = ctx.enqueue_create_buffer[DType.int32](k)
        ctx.enqueue_copy(dst_buf=index, src_ptr=columns.unsafe_ptr())
        var words = answer_words[DType.float32](ctx, dst, 2 * n * k, there)
        ctx.enqueue_function[column_kernel](pv, index.unsafe_ptr(), words.unsafe_ptr(), Int64(n), Int64(k), Int64(width),
                                            grid_dim=_grid(n * k), block_dim=GE_TPB)
        answer_land(ctx, words, dst, 2 * n * k, there, MEMBER_F32)
        ctx.synchronize()
        _ = index^  # read and written by the launches the wait ended
        _ = words^
    else:
        var pd = F32Ptr(unsafe_from_address=dst)
        var pc = I32Ptr(unsafe_from_address=Int(columns.unsafe_ptr()))

        def row(i: Int) {imm pv, imm pc, imm pd, imm n, imm k, imm width}:
            for t in range(i * k, (i + 1) * k):  # this row's wanted entries
                column_cell(pv, pc, pd, n, k, width, t)

        host_parallelize(row, n, 2 * n * k)
    _ = len(columns)  # read through its address above


# ---------------------------------------------------------------- the eigensolver


struct DenseEigen[DEVICE: Bool](Movable):
    """linalg.eig's answer for the n x n matrix a, or for the pencil (a, b) when b holds one: the n eigenvalues as (re, im)
    pairs on the host and, with `vectors`, the right eigenvectors, a column each of n x n numbers of `width` words, where they
    were made."""
    var w: List[Float32]
    var v: DenseWords[Self.DEVICE]
    var width: Int

    def __init__(out self, n: Int, a: DenseWords[Self.DEVICE], b: DenseWords[Self.DEVICE], vectors: Bool) raises:
        var made = DenseWords[Self.DEVICE](2 * n * n if Self.DEVICE and vectors else 1)
        var run = GeRun()
        run.nb = 1
        run.n = n
        run.a = a.at
        run.b = b.at
        run.eigen = True
        run.schur = True
        run.right = vectors
        run.wantt = vectors
        run.wantz = vectors
        comptime if Self.DEVICE:
            run.there = 3 if b.at != 0 else 1
            run.wholes.append(made.laid[0].copy())
        var names: List[String] = [String("w"), String("vl"), String("vr")]
        var dtypes: List[Int] = [FN_C64, FN_C64, FN_C64]
        var fields = FnResult(names^, dtypes^)
        general_run[Self.DEVICE](run, fields)
        self.w = field_words(fields, String("w"), 2 * n)
        # (when every eigenvalue is real the vectors come as real words)
        self.width = 1 if fields.dtypes[2] == FN_F32 else 2
        comptime if not Self.DEVICE:
            if vectors:
                made.held = field_words(fields, String("vr"), self.width * n * n)
                made.at = Int(made.held.unsafe_ptr())
        self.v = made^
