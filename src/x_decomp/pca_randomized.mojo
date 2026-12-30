# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`PCA(svd_solver='randomized').fit` as ONE native operation (lane
activate-pca-owner, 2026-10-21): scikit-learn's `_pca.py::_fit_truncated`
through `randomized_svd` (Halko et al.), the steps `_expansion_decomp.
_randomized_decompose` / `_rsvd_core` sequenced from Python with the decomp
kit (`_Kit`) as one x_decomp call each.

SAME CALLS, SAME ORDER, SAME OPERANDS. Every step below is the executor or
resident entry the Python kit called for it (`x_decomp_ew`,
`x_decomp_dev_gemm`, `x_decomp_dev_orth`, ...), reached through its typed
body (`*_run`) instead of the Python door, with the same broadcast modes,
float32 scalars, Philox seed and stream, power iterations, rank guard,
zero padding and `svd_flip` sign rule. A matrix lives where the Python kit
kept it: on a GPU binding every elementwise, product, fold, order and move
step runs on the resident device matrices (`RES`), and the small SVD and
the paddings read host words, as before. Host matrices are this kit's own
buffers; the caller's X is read in place and never written.

`RDev` is the resident half (pool, upload/download and the device entries);
`NoRDev` stands in on the host binding, where nothing is resident.
"""
from std.memory import bitcast, unsafe_memcpy

from x_decomp.api import absmax_sign_run, ew_run, gemm_run, move_run, order_f_run, rand_run, svd_run
from x_decomp.cells import F32Ptr, I32Ptr, div0
from core.resident_upload_count import handoff_crossing_note  # audit w1042a: `RKit.copy_out`
from core.csr_host import (
    csr_cov_host, csr_mm_host, csr_segment_css_host, csr_segment_sums_host, csr_transpose_host,
)
from x_decomp.descriptor_schema import RSVD_LANCZOS, RSVD_NORMALIZER_AUTO, RSVD_NORMALIZER_LU, RSVD_NORMALIZER_NONE
from x_decomp.exec_trait import Exec
from x_decomp.lu_rect import LUR_P_NONE, lur_factor_host, lur_split_host
from x_decomp.orth_step_cells import OS_ATTAIN, OrthStep, os_scratch_words
from x_decomp.orth_step_host import orth_step_host
from x_decomp.select_ops import order_small_run

# x_decomp/cells.mojo op codes (`_OP` in _expansion_decomp.py)
comptime _OP_ADD = 0
comptime _OP_SUB = 1
comptime _OP_MUL = 2
comptime _OP_DIV = 3
comptime _OP_SQ = 8
comptime _OP_ABS = 13
comptime _OP_SCALE = 14
comptime _OP_ADDS = 22
comptime _OP_GTS = 23
comptime _OP_SELECT = 35
# x_decomp/moves.mojo move ops (`_MV_*` in _expansion_decomp.py)
comptime _MV_TAKE_ROWS = 0
comptime _MV_TRANSPOSE = 1
comptime _MV_PLACE_COLS = 2
comptime _MV_TAKE_COLS = 4
#: `_Kit._SEL_MAX`: the device reduce's max (a NaN anywhere gives NaN)
comptime _SEL_MAX = 1
#: `_Kit.rand`: device draws from this many values up, host draws below
comptime _RAND_RESIDENT_MIN = 1024
#: the Philox stream and kind `_rsvd_core` draws its test matrix from
comptime _RSVD_STREAM = 30
comptime _RSVD_KIND = 1
#: `orthonormal_completed`'s rounds at most: one completes any basis whose draws are independent
comptime _COMPLETION_ROUNDS = 4
#: `lanczos_range_body`'s restarts at most, a row of the matrix' smaller side (SciPy's maxiter: 10 n)
comptime _LZ_RESTARTS = 10


trait RDev:
    """The resident (device) entries the Python kit reached on a GPU binding."""

    @staticmethod
    def alloc(n: Int) raises -> Int:
        ...

    @staticmethod
    def free(id: Int) raises:
        ...

    @staticmethod
    def upload(id: Int, src: F32Ptr, n: Int) raises:
        ...

    @staticmethod
    def copy(src: Int, dst: Int, n: Int) raises:
        """Pool id src's first n words into pool id dst, device to device (lane vdf-linalg7)."""
        ...

    @staticmethod
    def upload_finite(id: Int, src: F32Ptr, n: Int) raises -> Int:
        """`upload` with the finite test of the uploaded words on the device
        (RSVD_FAST_DEVSCAN, restored 2026-11-09): 0 when every word is
        finite, 1 otherwise."""
        ...

    @staticmethod
    def download(id: Int, dst: F32Ptr, n: Int) raises:
        ...

    @staticmethod
    def ew(
        a: Int, b: Int, c: Int, dst: Int, op: Int, count: Int, d: Int, lb: Int, bm: Int, lc: Int, cm: Int,
        s: Float64,
    ) raises:
        ...

    @staticmethod
    def gemm(a: Int, b: Int, c: Int, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises:
        ...

    @staticmethod
    def colsum(a: Int, dst: Int, n: Int, d: Int) raises:
        ...

    @staticmethod
    def rowsum(a: Int, dst: Int, n: Int, d: Int) raises:
        ...

    @staticmethod
    def move(
        src: Int, idx: Int, dst: Int, op: Int, count: Int, a1: Int, a2: Int, a3: Int, ist: Int, ioff: Int,
        nsrc: Int, ndst: Int, nidx: Int,
    ) raises:
        ...

    @staticmethod
    def rand(dst: Int, count: Int, seed: Int, stream: Int, kind: Int) raises:
        ...

    @staticmethod
    def orth_work_floats(m: Int, l: Int) -> Int:
        """The floats `orth` takes as its `work` matrix; 0: none (`work` is not read)."""
        ...

    @staticmethod
    def orth(a: Int, dst: Int, m: Int, l: Int, work: Int) raises:
        """Enqueued only: `work` stays live past the caller's next wait."""
        ...

    @staticmethod
    def orth_step(v: Int, basis: Int, state: Int, held: Int, scratch: Int, state_words: Int, step: OrthStep) raises:
        """The vector v made the basis' next unit row (x_decomp/orth_step_device.mojo). Enqueued only."""
        ...

    @staticmethod
    def lu_l(a: Int, dst: Int, m: Int, l: Int) raises:
        """dst (m x l, l <= m) = P L of a's LU factorization with partial pivoting; a is left as it is."""
        ...

    @staticmethod
    def absmax(a: Int, dst: Int, n: Int, d: Int, by_col: Bool) raises:
        ...

    @staticmethod
    def has_svd() -> Bool:
        ...

    @staticmethod
    def svd(a: Int, s: F32Ptr, v: F32Ptr, m: Int, n: Int) raises:
        ...

    @staticmethod
    def reduce(a: Int, dst: Int, count: Int, op: Int) raises:
        ...

    @staticmethod
    def order_f(a: Int, skip: Int, dst: Int, cnt: Int, n: Int, neg: Int, has: Int) raises:
        ...

    @staticmethod
    def order_small(a: Int, dst: Int, n: Int) raises:
        ...

    @staticmethod
    def held_words(id: Int) raises -> Int:
        """The exact words a pool id put or taken through the image's member store holds
        (x_decomp/member_store.mojo; a pool buffer's size class is larger), raising for an id the store did not
        make: a resident source's rows are bounded by it, never by the class padding."""
        ...

    # The sparse (CSR) entries (lane sc-sparse-pca-1, 2026-11-28; x_decomp/csr_device.mojo). A CSR array is a
    # pool id holding its raw words (int32 offsets and columns bit for bit, float32 values).
    @staticmethod
    def csr_mm(ptr: Int, idx: Int, val: Int, q: Int, dst: Int, rows: Int, inner: Int, l: Int, nnz: Int) raises:
        """dst (rows x l) = X q, X the CSR in ptr / idx / val, q dense (inner x l)."""
        ...

    @staticmethod
    def csr_transpose(ptr: Int, idx: Int, val: Int, tptr: Int, trow: Int, tval: Int, rows: Int, cols: Int,
                      nnz: Int) raises:
        """The CSC form (tptr / trow / tval) of the rows x cols CSR."""
        ...

    @staticmethod
    def csr_segment_sums(ptr: Int, val: Int, dst: Int, segments: Int, nnz: Int) raises:
        """dst[c] = the stored values' sum of segment c (a CSC column)."""
        ...

    @staticmethod
    def csr_segment_css(ptr: Int, val: Int, mean: Int, dst: Int, segments: Int, rows: Int, nnz: Int) raises:
        """dst[c] = column c's centred sum of squares about mean[c] (`rows` rows, zeros implicit)."""
        ...

    @staticmethod
    def csr_cov(cptr: Int, crow: Int, cval: Int, ptr: Int, idx: Int, val: Int, mean: Int, dst: Int, rows: Int,
                cols: Int, nnz: Int, inv: Float32) raises:
        """dst (cols x cols) = the centred covariance (X - 1 mean)^T (X - 1 mean) * inv of the CSR and its CSC form
        (from centred sums only, core/csr_cells.mojo `csr_cov_cell`)."""
        ...

    @staticmethod
    def cov_eig_into(cov: Int, cols: Int, components: Int, scale: Int, components_out: F32Ptr,
                     explained_out: F32Ptr, ratio_out: F32Ptr, singular_out: F32Ptr) raises -> Float64:
        """The dense covariance solver's eigen-solve and truncation (decomposition/impl/linalg/detail/pca.mojo
        `eig_and_truncate`) of the resident covariance `cov`, its four arrays written; the noise variance."""
        ...


struct NoRDev(RDev):
    """The host binding: no resident entries (a kit with RES False never
    calls these)."""

    @staticmethod
    def alloc(n: Int) raises -> Int:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def free(id: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def upload(id: Int, src: F32Ptr, n: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def copy(src: Int, dst: Int, n: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def upload_finite(id: Int, src: F32Ptr, n: Int) raises -> Int:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def download(id: Int, dst: F32Ptr, n: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def ew(
        a: Int, b: Int, c: Int, dst: Int, op: Int, count: Int, d: Int, lb: Int, bm: Int, lc: Int, cm: Int,
        s: Float64,
    ) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def gemm(a: Int, b: Int, c: Int, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def colsum(a: Int, dst: Int, n: Int, d: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def rowsum(a: Int, dst: Int, n: Int, d: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def move(
        src: Int, idx: Int, dst: Int, op: Int, count: Int, a1: Int, a2: Int, a3: Int, ist: Int, ioff: Int,
        nsrc: Int, ndst: Int, nidx: Int,
    ) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def rand(dst: Int, count: Int, seed: Int, stream: Int, kind: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def orth_work_floats(m: Int, l: Int) -> Int:
        return 0

    @staticmethod
    def orth(a: Int, dst: Int, m: Int, l: Int, work: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def orth_step(v: Int, basis: Int, state: Int, held: Int, scratch: Int, state_words: Int, step: OrthStep) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def lu_l(a: Int, dst: Int, m: Int, l: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def absmax(a: Int, dst: Int, n: Int, d: Int, by_col: Bool) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def has_svd() -> Bool:
        return False

    @staticmethod
    def svd(a: Int, s: F32Ptr, v: F32Ptr, m: Int, n: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def reduce(a: Int, dst: Int, count: Int, op: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def order_f(a: Int, skip: Int, dst: Int, cnt: Int, n: Int, neg: Int, has: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def order_small(a: Int, dst: Int, n: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def held_words(id: Int) raises -> Int:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def csr_mm(ptr: Int, idx: Int, val: Int, q: Int, dst: Int, rows: Int, inner: Int, l: Int, nnz: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def csr_transpose(ptr: Int, idx: Int, val: Int, tptr: Int, trow: Int, tval: Int, rows: Int, cols: Int,
                      nnz: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def csr_segment_sums(ptr: Int, val: Int, dst: Int, segments: Int, nnz: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def csr_segment_css(ptr: Int, val: Int, mean: Int, dst: Int, segments: Int, rows: Int, nnz: Int) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def csr_cov(cptr: Int, crow: Int, cval: Int, ptr: Int, idx: Int, val: Int, mean: Int, dst: Int, rows: Int,
                cols: Int, nnz: Int, inv: Float32) raises:
        raise Error("x_decomp: no resident matrices on the host binding")

    @staticmethod
    def cov_eig_into(cov: Int, cols: Int, components: Int, scale: Int, components_out: F32Ptr,
                     explained_out: F32Ptr, ratio_out: F32Ptr, singular_out: F32Ptr) raises -> Float64:
        raise Error("x_decomp: no resident matrices on the host binding")


struct RKMat(Copyable, Movable):
    """One kit matrix: its host words (`host` an address, 0 when it lives on
    the device) or its device matrix (`dev` a pool id, -1 when on the host)."""

    var host: Int
    var dev: Int
    var rows: Int
    var cols: Int

    def __init__(out self, host: Int, dev: Int, rows: Int, cols: Int):
        self.host = host
        self.dev = dev
        self.rows = rows
        self.cols = cols


struct RKit[E: Exec, D: RDev, RES: Bool](Movable):
    """`_Kit` for randomized PCA: matrices by index; `RES` a GPU binding
    (resident entries), else every step on the executor `E`."""

    var mats: List[RKMat]
    var hosts: List[List[Float32]]
    var allocations: List[Int]
    #: the mats index of this fit's ONE unused broadcast operand (a 0), or -1
    var zero_operand: Int
    #: `orth`'s scratch, a pool id of `orth_work_len` floats made once and reused in stream order by every
    #: orthonormalization of this fit (its launches are queued when `orth` returns), or -1
    var orth_work: Int
    var orth_work_len: Int

    def __init__(out self):
        self.mats = List[RKMat]()
        self.hosts = List[List[Float32]]()
        self.allocations = List[Int]()
        self.zero_operand = -1
        self.orth_work = -1
        self.orth_work_len = 0

    def close(mut self) raises:
        # Views may share a device id, so only the allocation ledger frees.
        for i in range(len(self.allocations) - 1, -1, -1):  # driver-loop: over this fit's device allocations
            Self.D.free(self.allocations[i])
        self.allocations.clear()
        self.orth_work = -1
        self.orth_work_len = 0

    def mark(self) -> Tuple[Int, Int, Int]:
        """The kit's matrices, host words and device allocations so far, for `release`."""
        return (len(self.mats), len(self.hosts), len(self.allocations))

    def release(mut self, to: Tuple[Int, Int, Int]) raises:
        """Everything made since `mark` answered `to` is let go: one step's matrices, none of which a later step reads. A
        matrix older than the mark must not have moved to a device since (`device` it before the mark). A device buffer
        returns to the pool behind the launches that read it, in stream order."""
        while len(self.allocations) > to[2]:  # driver-loop: over one step's device allocations
            Self.D.free(self.allocations.pop())
        while len(self.hosts) > to[1]:  # driver-loop: over its host matrices
            _ = self.hosts.pop()
        while len(self.mats) > to[0]:  # driver-loop: over their records
            _ = self.mats.pop()

    def r(self, a: Int) -> Int:
        return self.mats[a].rows

    def c(self, a: Int) -> Int:
        return self.mats[a].cols

    def add(mut self, host: Int, dev: Int, rows: Int, cols: Int) -> Int:
        self.mats.append(RKMat(host, dev, rows, cols))
        return len(self.mats) - 1

    def _host_words(mut self, n: Int) -> Int:
        # One spare word gives empty matrices a valid address, as _M._one.
        self.hosts.append(List[Float32](length=max(n, 1), fill=Float32(0)))
        return Int(self.hosts[len(self.hosts) - 1].unsafe_ptr())

    def zeros(mut self, rows: Int, cols: Int) -> Int:
        return self.add(self._host_words(rows * cols), -1, rows, cols)

    def device_output(mut self, rows: Int, cols: Int) raises -> Int:
        var handle = Self.D.alloc(max(rows * cols, 1))
        self.allocations.append(handle)
        return self.add(0, handle, rows, cols)

    def host(mut self, a: Int) raises -> Int:
        """`_M.s`: the host words, downloaded once (the matrix moves)."""
        if self.mats[a].host == 0:
            var n = self.mats[a].rows * self.mats[a].cols
            var words = self._host_words(n)
            if n:
                Self.D.download(self.mats[a].dev, F32Ptr(unsafe_from_address=words), n)
            self.mats[a].host = words
            self.mats[a].dev = -1
        return self.mats[a].host

    def ptr(mut self, a: Int) raises -> F32Ptr:
        return F32Ptr(unsafe_from_address=self.host(a))

    def device(mut self, a: Int) raises -> Int:
        """`_Kit._did`: the device id, uploading host words once (it moves)."""
        if self.mats[a].dev < 0:
            var n = self.mats[a].rows * self.mats[a].cols
            var words = self.host(a)
            var handle = Self.D.alloc(max(n, 1))
            self.allocations.append(handle)
            if n:
                Self.D.upload(handle, F32Ptr(unsafe_from_address=words), n)
            self.mats[a].dev = handle
            self.mats[a].host = 0
        return self.mats[a].dev

    def device_tested(mut self, a: Int) raises -> Int32:
        """`device` for a host matrix not yet uploaded, with the finite test of
        the uploaded words on the device (RSVD_FAST_DEVSCAN, restored
        2026-11-09 by lane r1-restore-measured-winners): 0 when every word of
        `a` is finite, 1 otherwise. The upload is the one `device` makes (no
        extra pass over the host words); the words are copied, never
        converted, so no bit changes. A matrix already on the device is not
        re-tested (0)."""
        comptime if not Self.RES:
            raise Error("x_decomp: no resident matrices on the host binding")
        if self.mats[a].dev >= 0:
            return Int32(0)
        var n = self.mats[a].rows * self.mats[a].cols
        var words = self.host(a)
        var handle = Self.D.alloc(max(n, 1))
        self.allocations.append(handle)
        var flagged = 0
        if n:
            flagged = Self.D.upload_finite(handle, F32Ptr(unsafe_from_address=words), n)
        self.mats[a].dev = handle
        self.mats[a].host = 0
        return Int32(1) if flagged != 0 else Int32(0)

    def keep(mut self, a: Int) raises -> Int:
        """A pool id holding `a`'s words that the CALLER now owns (lane
        ne1-a-decomp-resident: IncrementalPCA's running state kept on the
        device between calls): `a`'s own device buffer when this kit
        allocated it (it leaves the ledger, so `close` does not free it),
        else a fresh buffer with its words uploaded (a view's or a borrowed
        buffer, or a host matrix). -1 on a host binding. Data movement only."""
        comptime if Self.RES:
            var dev = self.mats[a].dev
            if dev >= 0:
                for i in range(len(self.allocations)):  # driver-loop: over this kit's device allocations
                    if self.allocations[i] == dev:
                        _ = self.allocations.pop(i)
                        return dev
            var n = self.mats[a].rows * self.mats[a].cols
            var words = self.host(a)
            var handle = Self.D.alloc(max(n, 1))
            if n:
                try:
                    Self.D.upload(handle, F32Ptr(unsafe_from_address=words), n)
                except error:
                    Self.D.free(handle)
                    raise error^
            return handle
        return -1

    def copy_out_to(mut self, a: Int, dst: F32Ptr, dst_id: Int, count: Int) raises:
        """`copy_out` into caller memory (`dst_id` < 0) or into the caller's pool id `dst_id` (lane vdf-linalg7:
        a device result stays on the device; a host matrix goes up once)."""
        if dst_id < 0:
            self.copy_out(a, dst, count)
            return
        if count <= 0:
            return
        if self.mats[a].host == 0:
            Self.D.copy(self.mats[a].dev, dst_id, count)
        else:
            Self.D.upload(dst_id, F32Ptr(unsafe_from_address=self.mats[a].host), count)

    def copy_out(mut self, a: Int, dst: F32Ptr, count: Int) raises:
        """The first `count` words of `a` into caller memory (`_M.out`), or, for a negative `dst` (THE FOLD X WORD of a
        hand-off slot; lane w1042), into that slot, device to device (x_decomp/resident.mojo `dev_download_run`)."""
        if count <= 0:
            return
        if self.mats[a].host == 0:
            Self.D.download(self.mats[a].dev, dst, count)
        else:
            comptime if Self.RES:
                if Int(dst) < 0:  # a matrix a host step made (no output of a member's transform is one): up once, counted
                    handoff_crossing_note()
                    var made = self.device(a)
                    Self.D.download(made, dst, count)
                    return
            unsafe_memcpy(dest=dst, src=F32Ptr(unsafe_from_address=self.mats[a].host), count=count)

    def constant(mut self, value: Float32) -> Int:
        var out = self.zeros(1, 1)
        F32Ptr(unsafe_from_address=self.mats[out].host).unsafe_store(0, value)
        return out

    def indices(mut self, start: Int, stop: Int) -> Int:
        var out = self.zeros(stop - start, 1)
        var p = F32Ptr(unsafe_from_address=self.mats[out].host)
        for i in range(stop - start):  # small-loop(component indices): the move's index operand
            p.unsafe_store(i, Float32(start + i))
        return out

    def broadcast(self, a: Int, b: Int) raises -> Int:
        if self.mats[a].rows == self.mats[b].rows and self.mats[a].cols == self.mats[b].cols:
            return 0
        if self.mats[b].rows == 1 and self.mats[a].cols == self.mats[b].cols:
            return 1
        if self.mats[b].cols == 1 and self.mats[a].rows == self.mats[b].rows:
            return 2
        if self.mats[b].rows == 1 and self.mats[b].cols == 1:
            return 3
        raise Error("x_decomp: randomized PCA has an invalid internal broadcast")

    # Perf (lane perf3-cluster-gp-gate): the typed driver built a fresh
    # 1 x 1 zero for EVERY ew and every matrix transpose, so on a GPU binding
    # each of those steps paid a pool allocation and a synchronizing one-word
    # upload (`dev_upload_run` waits on the queue). The Python kit cached one
    # device zero per binding (`_dev_one`) and transposed with the source's
    # own id as the unused index, so its launches pipelined. Same 0 word,
    # same bits; the host column only saves the small allocations.
    def unused_operand(mut self) -> Int:
        """`_M._one` / `_M._dev_one`: the unused broadcast operand (a 1 x 1
        zero), ONE per fit; on a GPU binding uploaded once."""
        if self.zero_operand < 0:
            self.zero_operand = self.zeros(1, 1)
        return self.zero_operand

    def ew(mut self, op: Int, a: Int, b: Int = -1, c: Int = -1, scalar: Float64 = 0.0) raises -> Int:
        var zero = self.unused_operand()
        var ib = zero if b < 0 else b
        var ic = zero if c < 0 else c
        var bm = 3 if b < 0 else self.broadcast(a, ib)
        var cm = 3 if c < 0 else self.broadcast(a, ic)
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        var lb = self.mats[ib].rows * self.mats[ib].cols
        var lc = self.mats[ic].rows * self.mats[ic].cols
        comptime if Self.RES:
            if rows * cols:
                var out = self.device_output(rows, cols)
                var da = self.device(a)
                var db = self.device(ib)
                var dc = self.device(ic)
                Self.D.ew(da, db, dc, self.mats[out].dev, op, rows * cols, cols, lb, bm, lc, cm, scalar)
                return out
        var out = self.zeros(rows, cols)
        if rows * cols:
            var pa = self.ptr(a)
            var pb = self.ptr(ib)
            var pc = self.ptr(ic)
            ew_run[Self.E](op, pa, pb, lb, bm, pc, lc, cm, self.ptr(out), rows * cols, cols, Float32(scalar))
        return out

    def mm(mut self, a: Int, b: Int, ta: Bool = False, tb: Bool = False) raises -> Int:
        var m = self.mats[a].cols if ta else self.mats[a].rows
        var k = self.mats[a].rows if ta else self.mats[a].cols
        var k2 = self.mats[b].cols if tb else self.mats[b].rows
        var n = self.mats[b].rows if tb else self.mats[b].cols
        if k != k2:
            raise Error("x_decomp: randomized PCA has an invalid internal matrix product")
        comptime if Self.RES:
            if m * n and m * k and k * n:
                var out = self.device_output(m, n)
                var da = self.device(a)
                var db = self.device(b)
                Self.D.gemm(da, db, self.mats[out].dev, m, k, n, ta, tb)
                return out
        var out = self.zeros(m, n)
        if m * n:
            var pa = self.ptr(a)
            var pb = self.ptr(b)
            _ = gemm_run[Self.E](pa, pb, self.ptr(out), m, k, n, ta, tb)
        return out

    def sum(mut self, a: Int, columns: Bool) raises -> Int:
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        var nr = 1 if columns else rows
        var nc = cols if columns else 1
        comptime if Self.RES:
            if rows * cols:
                var out = self.device_output(nr, nc)
                var da = self.device(a)
                if columns:
                    Self.D.colsum(da, self.mats[out].dev, rows, cols)
                else:
                    Self.D.rowsum(da, self.mats[out].dev, rows, cols)
                return out
        var out = self.zeros(nr, nc)
        var pa = self.ptr(a)
        if columns:
            Self.E.colsum(pa, self.ptr(out), rows, cols)
        else:
            Self.E.rowsum(pa, self.ptr(out), rows, cols)
        return out

    def word(mut self, a: Int) raises -> Float64:
        """`_Kit.word(A)`: the first value, one word down."""
        var index = a
        if self.mats[a].dev >= 0 and self.mats[a].rows * self.mats[a].cols > 1:
            index = self.strided_first(a)
        return Float64(self.ptr(index).unsafe_load(0))

    def total(mut self, a: Int) raises -> Float64:
        """`_Kit.total`: rows ascending, then the row sums ascending."""
        var rows = self.sum(a, False)
        var total = self.sum(rows, True)
        return self.word(total)

    def total_matrix(mut self, a: Int) raises -> Int:
        """`_Kit.total` as the Python kit returned it: the 1 x 1 matrix, left
        where it was summed (the same two folds as `total`)."""
        var rows = self.sum(a, False)
        return self.sum(rows, True)

    def move(
        mut self, a: Int, idx: Int, rows: Int, cols: Int, op: Int, count: Int, a1: Int, a2: Int, a3: Int,
        ist: Int, ioff: Int, nsrc: Int, ndst: Int, nidx: Int, resident: Bool,
    ) raises -> Int:
        comptime if Self.RES:
            if rows * cols and resident:
                var out = self.device_output(rows, cols)
                var da = self.device(a)
                var di = self.device(idx)
                Self.D.move(da, di, self.mats[out].dev, op, count, a1, a2, a3, ist, ioff, nsrc, ndst, nidx)
                return out
        var out = self.zeros(rows, cols)
        if rows * cols:
            var pa = self.ptr(a)
            var pi = self.ptr(idx)
            move_run(op, pa, pi, self.ptr(out), count, a1, a2, a3, ist, ioff, nsrc, ndst, nidx)
        return out

    def take_rows(mut self, a: Int, idx: Int) raises -> Int:
        var rows = self.mats[idx].rows * self.mats[idx].cols
        var cols = self.mats[a].cols
        return self.move(a, idx, rows, cols, _MV_TAKE_ROWS, rows * cols, cols, 0, 0, 1, 0,
                         self.mats[a].rows * cols, rows * cols, rows, Self.RES)

    def columns(mut self, a: Int, start: Int, stop: Int) raises -> Int:
        """`_M.cols(start, stop)`: the device gather for a resident matrix,
        else the host copy."""
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        var width = stop - start
        if start < 0 or stop > cols or width < 0:
            raise Error("x_decomp: randomized PCA column range out of bounds")
        if self.mats[a].dev >= 0 and width:
            var idx = self.indices(start, stop)
            return self.move(a, idx, rows, width, _MV_TAKE_COLS, rows * width, width, cols, 0, 0, 0,
                             rows * cols, rows * width, width, True)
        var out = self.zeros(rows, width)
        var src = self.ptr(a)
        var dst = self.ptr(out)
        for r in range(rows):  # small-loop(rows of a host-resident sketch factor): one row copy each
            unsafe_memcpy(dest=dst.unsafe_offset(r * width), src=src.unsafe_offset(r * cols + start), count=width)
        return out

    def transpose(mut self, a: Int) raises -> Int:
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        if rows == 1 or cols == 1:
            # a vector's transpose is the same words (a view)
            return self.add(self.mats[a].host, self.mats[a].dev, cols, rows)
        # the transpose reads no index: the fit's one unused operand (Perf,
        # lane perf3-cluster-gp-gate, at `unused_operand`)
        var one = self.unused_operand()
        return self.move(a, one, cols, rows, _MV_TRANSPOSE, rows * cols, rows, cols, 0, 0, 0,
                         rows * cols, rows * cols, 1, Self.RES)

    def strided_first(mut self, a: Int) raises -> Int:
        """`_Kit.strided(A, 1, 1)`: the first value as a 1 x 1 matrix."""
        var idx = self.constant(Float32(0))
        var n = self.mats[a].rows * self.mats[a].cols
        return self.move(a, idx, 1, 1, _MV_TAKE_COLS, 1, 1, 1, 0, 0, 0, n, 1, 1, Self.RES)

    def order(mut self, a: Int) raises -> Int:
        """`_Kit.order`: the stable ascending order as n x 1 exact floats;
        NaN refused."""
        var n = self.mats[a].rows * self.mats[a].cols
        comptime if Self.RES:
            if n:
                var maximum = self.device_output(1, 1)
                var da = self.device(a)
                Self.D.reduce(da, self.mats[maximum].dev, n, _SEL_MAX)
                var v = self.word(maximum)
                if v != v:
                    raise Error("x_decomp: a NaN has no order (refused)")
                var out = self.device_output(n, 1)
                var count = self.device_output(1, 1)
                Self.D.order_f(da, da, self.mats[out].dev, self.mats[count].dev, n, 0, 0)
                return out
        var out = self.zeros(n, 1)
        if n:
            order_f_run(self.host(a), n, self.host(out))
        return out

    def signs(mut self, a: Int) raises -> Int:
        """`_Kit.neg_signs`: -1 where a < 0, else +1."""
        var negated = self.ew(_OP_SCALE, a, scalar=-1.0)
        var negative = self.constant(Float32(-1.0))
        var positive = self.constant(Float32(1.0))
        return self.ew(_OP_SELECT, negated, negative, positive)

    def copy_host(mut self, a: Int) raises -> Int:
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        var out = self.zeros(rows, cols)
        var src = self.ptr(a)
        unsafe_memcpy(dest=self.ptr(out), src=src, count=rows * cols)
        return out

    def rand(mut self, rows: Int, cols: Int, seed: Int) raises -> Int:
        """`_Kit.rand(rows, cols, seed, 30, 1)`."""
        var count = rows * cols
        comptime if Self.RES:
            if count >= _RAND_RESIDENT_MIN:
                var out = self.device_output(rows, cols)
                Self.D.rand(self.mats[out].dev, count, seed, _RSVD_STREAM, _RSVD_KIND)
                return out
        var out = self.zeros(rows, cols)
        if count:
            rand_run[Self.E](self.ptr(out), count, seed, _RSVD_STREAM, _RSVD_KIND)
        return out

    def orth(mut self, a: Int) raises -> Int:
        """`_Kit.orth`: a copy of a with its columns orthonormalized."""
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        comptime if Self.RES:
            if rows * cols:
                var out = self.device_output(rows, cols)
                var da = self.device(a)
                var need = Self.D.orth_work_floats(rows, cols)
                if need > self.orth_work_len:
                    # the smaller one it replaces stays in the ledger: a queued launch may still read it
                    self.orth_work = Self.D.alloc(need)
                    self.allocations.append(self.orth_work)
                    self.orth_work_len = need
                Self.D.orth(da, self.mats[out].dev, rows, cols, self.orth_work)
                return out
        var out = self.copy_host(a)
        Self.E.orth(self.ptr(out), rows, cols)
        return out

    @always_inline
    def normalized(mut self, a: Int, normalizer: Int) raises -> Int:
        """A power iteration's product as `normalizer` (RSVD_NORMALIZER_*) leaves it."""
        if normalizer == RSVD_NORMALIZER_LU:
            return self.lu_l(a)
        if normalizer == RSVD_NORMALIZER_NONE:
            return a
        return self.orth(a)

    def lu_l(mut self, a: Int) raises -> Int:
        """P L of a's LU factorization with partial pivoting (scikit-learn's `linalg.lu(a, permute_l=True)`), a no wider
        than long: a basis of its range whose entries are at most 1. x_decomp/lu_rect.mojo's cells on both columns."""
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        comptime if Self.RES:
            if rows * cols:
                var out = self.device_output(rows, cols)
                var da = self.device(a)
                Self.D.lu_l(da, self.mats[out].dev, rows, cols)
                return out
        var out = self.zeros(rows, cols)
        if rows * cols:
            var factor = self.zeros(rows, cols)
            var upper = self.zeros(cols, cols)
            var turns = List[Int32](length=cols, fill=Int32(0))  # the row exchanges
            var pa = self.ptr(a)
            var pf = self.ptr(factor)
            var pu = self.ptr(upper)
            var po = self.ptr(out)
            var piv: I32Ptr = turns.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            lur_factor_host(pa, pf, piv, 1, rows, cols)
            lur_split_host(pf, piv, 1, rows, cols, True, LUR_P_NONE, po, pu, pu)  # (no row numbers asked: the last is unread)
            _ = len(turns)  # written and read through its pointer above
        return out

    def absmax_signs(mut self, a: Int, columns: Bool) raises -> Int:
        """`_Kit.absmax_signs`: per column (1 x c) or row (r x 1), -1 where
        the largest-|.| entry is negative, else +1."""
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        var count = cols if columns else rows
        var out: Int
        comptime if Self.RES:
            out = self.device_output(1, count)
        else:
            out = self.zeros(1, count)
        if count and rows * cols:
            comptime if Self.RES:
                var da = self.device(a)
                Self.D.absmax(da, self.mats[out].dev, rows, cols, columns)
            else:
                var pa = self.ptr(a)
                _ = absmax_sign_run[Self.E](pa, self.ptr(out), rows, cols, columns)
        if not columns:
            out = self.transpose(out)
        return self.signs(out)

    def order_small(mut self, a: Int) raises -> Int:
        """`_Kit.order_small`: the stable ascending order (n <= 65536)."""
        var count = self.mats[a].rows * self.mats[a].cols
        var out: Int
        comptime if Self.RES:
            out = self.device_output(count, 1)
        else:
            out = self.zeros(count, 1)
        if count:
            comptime if Self.RES:
                var da = self.device(a)
                Self.D.order_small(da, self.mats[out].dev, count)
            else:
                var pa = self.ptr(a)
                order_small_run(pa, self.ptr(out), count)
        return out

    def tall_svd(mut self, a: Int) raises -> Tuple[Int, Int]:
        """`_Kit.svd` of a tall a: (S 1 x n descending, Vt n x n)."""
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        var s = self.zeros(1, cols)
        var v = self.zeros(cols, cols)
        var ps = self.ptr(s)
        var pv = self.ptr(v)
        var resident_svd = False
        comptime if Self.RES:
            resident_svd = Self.D.has_svd() and rows >= cols and cols >= 1
        if resident_svd:
            var da = self.device(a)
            Self.D.svd(da, ps, pv, rows, cols)
        else:
            svd_run[Self.E](self.ptr(a), ps, pv, rows, cols)
        var negated = self.ew(_OP_SCALE, s, scalar=-1.0)
        var order = self.order(negated)
        var st = self.transpose(s)
        var sorted_s = self.take_rows(st, order)
        s = self.transpose(sorted_s)
        var vt = self.transpose(v)
        vt = self.take_rows(vt, order)
        return (s, vt)

    def thin_svd(mut self, a: Int) raises -> Tuple[Int, Int, Int]:
        """`_thin_svd(k, a, min(a.shape), u_based=True)`."""
        var rows = self.mats[a].rows
        var cols = self.mats[a].cols
        var u: Int
        var s: Int
        var vt: Int
        if cols <= rows:
            var raw = self.tall_svd(a)
            s = raw[0]
            vt = raw[1]
            var av = self.mm(a, vt, tb=True)
            u = self.ew(_OP_DIV, av, s)
        else:
            var at = self.transpose(a)
            var raw = self.tall_svd(at)
            s = raw[0]
            u = self.transpose(raw[1])
            var ua = self.mm(u, a, ta=True)
            var st = self.transpose(s)
            vt = self.ew(_OP_DIV, ua, st)
        var signs = self.absmax_signs(u, True)
        u = self.ew(_OP_MUL, u, signs)
        var signst = self.transpose(signs)
        vt = self.ew(_OP_MUL, vt, signst)
        return (u, s, vt)

    def pad_rows(mut self, a: Int, rows: Int) raises -> Int:
        """`_rsvd_core`'s zero padding: a's host words then zero rows."""
        var old_rows = self.mats[a].rows
        var cols = self.mats[a].cols
        if rows < old_rows:
            raise Error("x_decomp: randomized PCA padding cannot remove rows")
        var out = self.zeros(rows, cols)
        var src = self.ptr(a)
        unsafe_memcpy(dest=self.ptr(out), src=src, count=old_rows * cols)
        return out

    # ---- the sparse (CSR) steps (lane sc-sparse-pca-1, 2026-11-28). A CSR array is a kit matrix of `count x 1`
    # raw words (int32 offsets and columns stored bit for bit, float32 values): uploaded once by `device`, read
    # through an int32 view on the host. The arithmetic is core/csr_cells.mojo's, on either column.

    def csr_mm(mut self, ptr: Int, idx: Int, val: Int, q: Int, rows: Int) raises -> Int:
        """X Q (rows x l) for the CSR X of `rows` rows in kit matrices `ptr`
        (rows + 1 offsets), `idx`, `val` and the dense Q (X's width x l)."""
        var inner = self.mats[q].rows
        var l = self.mats[q].cols
        var nnz = self.mats[val].rows * self.mats[val].cols
        comptime if Self.RES:
            if rows * l:
                var out = self.device_output(rows, l)
                var dp = self.device(ptr)
                var di = self.device(idx)
                var dv = self.device(val)
                var dq = self.device(q)
                Self.D.csr_mm(dp, di, dv, dq, self.mats[out].dev, rows, inner, l, nnz)
                return out
        var out = self.zeros(rows, l)
        if rows * l:
            var pp = I32Ptr(unsafe_from_address=self.host(ptr))
            var pi = I32Ptr(unsafe_from_address=self.host(idx))
            var pv = self.ptr(val)
            var pq = self.ptr(q)
            csr_mm_host(pp, pi, pv, pq, self.ptr(out), rows, l)
        return out

    def csr_transpose(mut self, ptr: Int, idx: Int, val: Int, rows: Int, cols: Int) raises -> Tuple[Int, Int, Int]:
        """The CSC form of the rows x cols CSR: (offsets cols + 1, rows nnz,
        values nnz), each column's entries in ascending row order."""
        var nnz = self.mats[val].rows * self.mats[val].cols
        comptime if Self.RES:
            var tptr = self.device_output(cols + 1, 1)
            var trow = self.device_output(nnz, 1)
            var tval = self.device_output(nnz, 1)
            var dp = self.device(ptr)
            var di = self.device(idx)
            var dv = self.device(val)
            Self.D.csr_transpose(dp, di, dv, self.mats[tptr].dev, self.mats[trow].dev, self.mats[tval].dev,
                                 rows, cols, nnz)
            return (tptr, trow, tval)
        else:
            var tptr = self.zeros(cols + 1, 1)
            var trow = self.zeros(nnz, 1)
            var tval = self.zeros(nnz, 1)
            var pp = I32Ptr(unsafe_from_address=self.host(ptr))
            var pi = I32Ptr(unsafe_from_address=self.host(idx))
            var pv = self.ptr(val)
            var ptp = I32Ptr(unsafe_from_address=self.host(tptr))
            var ptr_rows = I32Ptr(unsafe_from_address=self.host(trow))
            csr_transpose_host(pp, pi, pv, ptp, ptr_rows, self.ptr(tval), rows, cols)
            return (tptr, trow, tval)

    def csr_segment_sums(mut self, ptr: Int, val: Int, segments: Int) raises -> Int:
        """1 x segments: the stored values' sum of each segment (CSC column)."""
        var nnz = self.mats[val].rows * self.mats[val].cols
        comptime if Self.RES:
            var out = self.device_output(1, segments)
            var dp = self.device(ptr)
            var dv = self.device(val)
            Self.D.csr_segment_sums(dp, dv, self.mats[out].dev, segments, nnz)
            return out
        else:
            var out = self.zeros(1, segments)
            csr_segment_sums_host(I32Ptr(unsafe_from_address=self.host(ptr)), self.ptr(val), self.ptr(out), segments)
            return out

    def csr_segment_css(mut self, ptr: Int, val: Int, mean: Int, segments: Int, rows: Int) raises -> Int:
        """1 x segments: each column's centred sum of squares about `mean`
        (1 x segments) over `rows` rows, its zeros implicit."""
        var nnz = self.mats[val].rows * self.mats[val].cols
        comptime if Self.RES:
            var out = self.device_output(1, segments)
            var dp = self.device(ptr)
            var dv = self.device(val)
            var dm = self.device(mean)
            Self.D.csr_segment_css(dp, dv, dm, self.mats[out].dev, segments, rows, nnz)
            return out
        else:
            var out = self.zeros(1, segments)
            csr_segment_css_host(I32Ptr(unsafe_from_address=self.host(ptr)), self.ptr(val), self.ptr(mean),
                                 self.ptr(out), segments, rows)
            return out

    def csr_covariance(mut self, tptr: Int, trow: Int, tval: Int, ptr: Int, idx: Int, val: Int, mean: Int,
                       rows: Int, cols: Int) raises -> Int:
        """cols x cols: the centred covariance of the CSR (kit matrices of its
        CSR and CSC forms; `mean` 1 x cols), core/csr_cells.mojo
        `csr_gram_block_cell` and `csr_cov_cell` on either column."""
        var nnz = self.mats[val].rows * self.mats[val].cols
        var inv = div0(Float32(1), Float32(rows - 1))
        comptime if Self.RES:
            var out = self.device_output(cols, cols)
            var dcp = self.device(tptr)
            var dcr = self.device(trow)
            var dcv = self.device(tval)
            var dp = self.device(ptr)
            var di = self.device(idx)
            var dv = self.device(val)
            var dm = self.device(mean)
            Self.D.csr_cov(dcp, dcr, dcv, dp, di, dv, dm, self.mats[out].dev, rows, cols, nnz, inv)
            return out
        else:
            var out = self.zeros(cols, cols)
            csr_cov_host(I32Ptr(unsafe_from_address=self.host(tptr)), I32Ptr(unsafe_from_address=self.host(trow)),
                         self.ptr(tval), I32Ptr(unsafe_from_address=self.host(ptr)),
                         I32Ptr(unsafe_from_address=self.host(idx)), self.ptr(val), self.ptr(mean), self.ptr(out),
                         rows, cols, inv)
            return out


struct CsrOperand(ImplicitlyCopyable, Movable):
    """The sparse operand of the randomized core (lane sc-sparse-pca-1): the
    n x d CSR X and its CSC form as kit matrices, and `mean` the 1 x d kit
    matrix of the column means for the implicitly centred C = X - 1 mean
    (-1: C = X, uncentred). The dense core takes the empty operand."""

    var rows: Int
    var cols: Int
    var ptr: Int
    var idx: Int
    var val: Int
    var tptr: Int
    var tidx: Int
    var tval: Int
    var mean: Int

    def __init__(out self):
        self.rows = 0
        self.cols = 0
        self.ptr = -1
        self.idx = -1
        self.val = -1
        self.tptr = -1
        self.tidx = -1
        self.tval = -1
        self.mean = -1

    def __init__(out self, rows: Int, cols: Int, ptr: Int, idx: Int, val: Int, tptr: Int, tidx: Int, tval: Int,
                 mean: Int):
        self.rows = rows
        self.cols = cols
        self.ptr = ptr
        self.idx = idx
        self.val = val
        self.tptr = tptr
        self.tidx = tidx
        self.tval = tval
        self.mean = mean


def csr_apply[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], op: CsrOperand, q: Int, transposed: Bool
) raises -> Int:
    """C q (q: d x l, the result n x l) or, `transposed`, C^T q (q: n x l, the
    result d x l), C = X - 1 mean never formed: C q = X q - 1 (mean q) and
    C^T q = X^T q - mean^T (1^T q), X^T q the row product of the CSC form."""
    if transposed:
        var y = kit.csr_mm(op.tptr, op.tidx, op.tval, q, op.cols)
        if op.mean < 0:
            return y
        var sums = kit.sum(q, True)
        var outer = kit.mm(op.mean, sums, ta=True)
        return kit.ew(_OP_SUB, y, outer)
    var y = kit.csr_mm(op.ptr, op.idx, op.val, q, op.rows)
    if op.mean < 0:
        return y
    var shift = kit.mm(op.mean, q)
    return kit.ew(_OP_SUB, y, shift)


def pca_randomized_core[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], original: Int, components: Int, oversamples: Int, iterations: Int, seed: Int
) raises -> Tuple[Int, Int, Int]:
    """`_rsvd_core(k, A, components, oversamples, iterations, 'auto',
    'auto', flip_sign=False, seed)`: (U, S, Vt)."""
    return pca_randomized_core(kit, original, components, oversamples, iterations, seed,
                               kit.r(original) < kit.c(original), RSVD_NORMALIZER_AUTO)


def pca_randomized_core[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], original: Int, components: Int, oversamples: Int, iterations: Int, seed: Int,
    transposed: Bool, normalizer: Int,
) raises -> Tuple[Int, Int, Int]:
    """`_rsvd_core(k, A, components, oversamples, iterations, normalizer,
    transpose, flip_sign=False, seed)` with the orientation given: the
    sketch runs on A^T when `transposed` (the public randomized_svd's
    transpose=True, or 'auto' on a wide A). (U, S, Vt) of A either way."""
    return randomized_core_body[E, D, RES, False](kit, original, CsrOperand(), components, oversamples, iterations,
                                                  seed, transposed, normalizer)


@always_inline
def randomized_range_body[E: Exec, D: RDev, RES: Bool, SPARSE: Bool](
    mut kit: RKit[E, D, RES], a: Int, op: CsrOperand, cols: Int, width: Int, iterations: Int, seed: Int,
    transposed: Bool, normalizer: Int,
) raises -> Int:
    """THE RANGE FINDER (moved unchanged out of `randomized_core_body`, lane w818, so utils.extmath's
    randomized_range_finder runs the lines randomized_svd, PCA and TruncatedSVD run): the test matrix of `width` columns,
    the power iterations, each product orthonormalized (`normalizer` RSVD_NORMALIZER_NONE: scikit-learn's 'none', the
    products as they are; RSVD_NORMALIZER_LU: its 'LU', `RKit.lu_l` of each), and the orthonormal basis of A Q, a column that
    depends on the ones before it 0. `a` the dense kit matrix; SPARSE: A is `op`, transposed or not.

    'auto' IS QR, not scikit-learn's rule ('none' up to 2 iterations, then LU, or QR for arrays on a device): AGENTS.md
    part 2, a default never follows the reference into a less exact or a slower route. In float32 two plain iterations
    lose every direction below (6e-8)^(1/5) = 0.036 of the first, and LU is one round of launches a column where QR is one
    blocked pass. No timing was taken."""
    var q = kit.rand(cols, width, seed)
    for _ in range(max(iterations, 0)):  # driver-loop: over the requested randomized-SVD power iterations
        var aq: Int
        comptime if SPARSE:
            aq = csr_apply(kit, op, q, transposed)
        else:
            aq = kit.mm(a, q)
        q = kit.normalized(aq, normalizer)
        var atq: Int
        comptime if SPARSE:
            atq = csr_apply(kit, op, q, not transposed)
        else:
            atq = kit.mm(a, q, ta=True)
        q = kit.normalized(atq, normalizer)
    var aq: Int
    comptime if SPARSE:
        aq = csr_apply(kit, op, q, transposed)
    else:
        aq = kit.mm(a, q)
    return kit.orth(aq)


def _lz_room[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], vectors: Int, length: Int) raises -> Int:
    """Room for a basis of `vectors` rows, on the kit's column."""
    comptime if RES:
        return kit.device_output(vectors, length)
    else:
        return kit.zeros(vectors, length)


def _lz_put[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], dst: Int, v: Int, offset: Int) raises:
    """The words of v to dst's from `offset` on, in place."""
    var count = kit.r(v) * kit.c(v)
    var total = kit.r(dst) * kit.c(dst)
    var one = kit.unused_operand()
    comptime if RES:
        var source = kit.device(v)
        var index = kit.device(one)
        var place = kit.device(dst)
        D.move(source, index, place, _MV_PLACE_COLS, count, 1, 1, offset, 0, 0, count, total, 1)
    else:
        var source = kit.ptr(v)
        var index = kit.ptr(one)
        var place = kit.ptr(dst)
        move_run(_MV_PLACE_COLS, source, index, place, count, 1, 1, offset, 0, 0, count, total, 1)


@always_inline
def _lz_step[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], v: Int, basis: Int, state: Int, held: Int, scratch: Int, step: OrthStep
) raises:
    """The column v made the basis' next unit row, and `held` too (x_decomp/orth_step_cells.mojo), its length a word of
    `state`: nothing is read on the host."""
    comptime if RES:
        var source = kit.device(v)
        var rows = kit.device(basis)
        var words = kit.device(state)
        var beside = kit.device(held)
        var room = kit.device(scratch)
        D.orth_step(source, rows, words, beside, room, kit.c(state), step)
    else:
        orth_step_host(kit.ptr(v), kit.ptr(basis), kit.ptr(state), kit.ptr(held), kit.ptr(scratch), step)


def _lz_draw[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], basis: Int, vectors: Int, state: Int, held: Int, scratch: Int, seed: Int
) raises:
    """A drawn unit vector orthogonal to the basis' first `vectors` rows (fewer than it is long) as the next one, its
    length `state`'s last word: 0 when the draw lay in their span."""
    var opened = kit.mark()
    var length = kit.c(basis)
    var drawn = kit.rand(length, 1, seed)
    _lz_step(kit, drawn, basis, state, held, scratch, OrthStep(length, vectors, vectors, kit.c(state) - 1, -1, Float32(0)))
    kit.release(opened)


def lanczos_range_body[E: Exec, D: RDev, RES: Bool, SPARSE: Bool](
    mut kit: RKit[E, D, RES], a: Int, op: CsrOperand, rows: Int, cols: Int, components: Int, tolerance: Float64, seed: Int,
    transposed: Bool,
) raises -> Int:
    """THE BASIS OF svd_solver='arpack' (lane w990): the left vectors, rows x ncv, of the implicitly restarted Golub-Kahan-
    Lanczos bidiagonalization of A from a drawn start, whose span holds the `components` = k largest singular triplets to the
    tolerance. `randomized_core_body` takes the small SVD of its product with A, as it does of the randomized basis.

    scipy.sparse.linalg.svds(solver='arpack'), which scikit-learn's 'arpack' calls, runs ARPACK's implicitly restarted
    Lanczos on A^T A. This is that method on A itself, without the squares, to which float32 would lose every singular
    value below 3e-4 of the largest (spectral/sparse_eigs_run.mojo does the same for svds). A V = U B, B upper bidiagonal,
    every new vector orthogonal to all before it. ncv = min(max(2 k + 1, 20), the smaller side), SciPy's rule: a basis as
    long as the smaller side is exact and is not restarted.

    THE RESTART is the standard thick-restart formulation, which in exact arithmetic is ARPACK's implicit restart with exact
    shifts. It follows from the steps' own relations. After ncv of them, with v the vector the next step would have taken and
    e the last unit vector,
      A V = U B,   A^T U = V B^T + beta v e^T.
    With B = P S Q^T this is, for the turned bases U P and V Q,
      A (V Q) = (U P) S,   A^T (U P) = (V Q) S + beta v (e^T P),
    so the first ncv // 2 >= k columns of U P and V Q, and v after the latter, satisfy the same two relations with S's part on
    B's diagonal and beta P[ncv - 1, i], triplet i's coupling to v, in the column after it: the steps go on from there. The
    two bases never hold more than ncv and ncv + 1 vectors.

    THE TEST, ARPACK's with the tol ** 2 that svds hands it for A^T A: the residual beta |P[ncv - 1, i]| of each wanted
    triplet is at most tol^2 s_i, or what float32's rounding leaves, 2^-20 of the largest singular value.
    THE BOUND: 10 restarts a row of the smaller side, eigsh's maxiter, then a refusal in ARPACK's words; a restart is
    ncv - ncv // 2 steps, so there are at most ncv + 10 min(rows, cols) (ncv - ncv // 2) of them.
    THE START is the kit's normal draw of `seed` (scikit-learn's is a uniform one that differs from run to run when
    random_state is None; None is seed 0 here).
    A BREAKDOWN: a vector that vanishes ends an invariant subspace. A left one stays zero (the caller drops it), a right one
    is drawn anew, each from the next seed, so a repeated singular value past it is found too.
    HOST READS: the lengths of a restart's steps, B's words, once after the last of them, and its small SVD. The steps stay
    on the device (x_decomp/orth_step_cells.mojo) and run on past a breakdown, which the read shows: the steps after it, made
    from a zero vector, are made again from the drawn one, one step to the first read after it and twice as many to each
    next, so that a matrix of many breakdowns throws few steps away.
    LAUNCHES a step, on a GPU: the two products with X, and four a side of the matrix, seven for a side longer than 16,384,
    ten past 2,097,152.
    A step's matrices are let go before the next."""
    # what every step reads is made, and on a GPU uploaded, before the first mark (`RKit.release`)
    var zero = kit.unused_operand()
    comptime if RES:
        _ = kit.device(zero)
        comptime if SPARSE:
            var arrays: List[Int] = [op.ptr, op.idx, op.val, op.tptr, op.tidx, op.tval, op.mean]
            for i in range(len(arrays)):  # small-loop(the operand's arrays)
                if arrays[i] >= 0:
                    _ = kit.device(arrays[i])
        else:
            _ = kit.device(a)
    var most = min(rows, cols)
    var square = tolerance * tolerance
    var width = min(most, max(2 * components + 1, 20))
    var left = _lz_room(kit, width, rows)
    var right = _lz_room(kit, min(width + 1, cols), cols)
    var current = _lz_room(kit, cols, 1)
    var scratch = _lz_room(kit, 1, max(os_scratch_words(rows, width), os_scratch_words(cols, width + 1)))
    # the lengths the steps write: B's diagonal, the words beside it, the largest length before each half step and after the
    # last, and a drawn vector's; `said` is what the host has read of them
    var state = _lz_room(kit, 1, 4 * width + 2)
    var said = kit.zeros(1, 4 * width + 2)
    var lengths = kit.ptr(said)
    _lz_draw(kit, right, 0, state, current, scratch, seed)
    var drawn = True
    # B's diagonal, the word beside it (of a kept triplet: its coupling to column `kept`), and how many are kept
    var alphas = List[Float64](length=width, fill=0.0)
    var betas = List[Float64](length=width, fill=0.0)
    var kept = 0
    var scale = 0.0
    var draws = 0
    var restarts = 0
    while True:  # driver-loop: over the restarts, at most _LZ_RESTARTS a row of the smaller side
        var start = kept
        var ahead = width
        while start < width:  # driver-loop: over the reads of the lengths, one unless a right vector vanishes
            var stop = min(start + ahead, width)
            for j in range(start, stop):  # driver-loop: over the Lanczos steps, each made from the one before
                var step = kit.mark()
                var u: Int
                comptime if SPARSE:
                    u = csr_apply(kit, op, current, transposed)
                else:
                    u = kit.mm(a, current)
                _lz_step(kit, u, left, state, u, scratch,
                         OrthStep(rows, j, j, j, 2 * (width + j), Float32(scale) if j == start else Float32(-1)))
                if j + 1 < cols:
                    var w: Int
                    comptime if SPARSE:
                        w = csr_apply(kit, op, u, not transposed)
                    else:
                        w = kit.mm(a, u, ta=True)
                    _lz_step(kit, w, right, state, current, scratch,
                             OrthStep(cols, j + 1, j + 1, width + j, 2 * (width + j) + 1, Float32(-1)))
                kit.release(step)
            kit.copy_out(state, lengths, 4 * width + 2)
            if drawn and lengths.unsafe_load(4 * width + 1) == Float32(0):
                raise Error("RuntimeError: mojolearn: the Lanczos bidiagonalization found no further start vector")
            drawn = False
            ahead *= 2
            for j in range(start, stop):  # small-loop(the lengths read)
                alphas[j] = Float64(lengths.unsafe_load(j))
                betas[j] = 0.0
                if j + 1 < cols:
                    betas[j] = Float64(lengths.unsafe_load(width + j))
                    scale = Float64(lengths.unsafe_load(2 * (width + j) + 2))
                start = j + 1
                if betas[j] == 0.0 and start < width:
                    # an invariant subspace: a drawn vector is the next (none is needed after the last step, whose residual
                    # is zero, nor when the right basis is whole: start is then cols, and width)
                    draws += 1
                    _lz_draw(kit, right, start, state, current, scratch, seed + draws)
                    drawn = True
                    ahead = 1
                    break
        if width == most:
            break
        # (here width < most <= cols: the right basis has its width + 1 rows, and `current` holds the last of them)
        var tested = kit.mark()
        var small = kit.zeros(width, width)
        var words = kit.ptr(small)
        for i in range(width):  # small-loop(the projected matrix)
            words.unsafe_store(i * width + i, Float32(alphas[i]))
            var beside = kept if i < kept else i + 1
            if beside < width:
                words.unsafe_store(i * width + beside, Float32(betas[i]))
        var parts = kit.thin_svd(small)
        var p = kit.ptr(parts[0])
        var s = kit.ptr(parts[1])
        var last = (width - 1) * width  # P's last row
        var beta = betas[width - 1]
        var floor = Float64(OS_ATTAIN) * Float64(s.unsafe_load(0))
        var settled = True
        for i in range(components):  # small-loop(the wanted triplets)
            var rest = beta * abs(Float64(p.unsafe_load(last + i)))
            if not (rest <= max(square * Float64(s.unsafe_load(i)), floor)):
                settled = False
        if settled:
            kit.release(tested)
            break
        if restarts == _LZ_RESTARTS * most:
            raise Error("RuntimeError: ARPACK error -1: No convergence (" + String(restarts) + " iterations): the "
                + "'arpack' solver found fewer than n_components singular vectors; pass a larger tol, or another solver")
        restarts += 1
        kept = width // 2
        var turn_left = kit.zeros(kept, width)
        var turn_right = kit.zeros(kept, width)
        var tl = kit.ptr(turn_left)
        var tr = kit.ptr(turn_right)
        var q = kit.ptr(parts[2])
        for i in range(kept):  # small-loop(the kept triplets)
            # (a value of rounding alone has no left vector: its row is zero, as a breakdown leaves it)
            var value = Float64(s.unsafe_load(i))
            var live = value > floor
            alphas[i] = value if live else 0.0
            betas[i] = beta * Float64(p.unsafe_load(last + i)) if live else 0.0
            for c in range(width):  # small-loop(its part of each basis vector)
                tl.unsafe_store(i * width + c, p.unsafe_load(c * width + i) if live else Float32(0.0))
                tr.unsafe_store(i * width + c, q.unsafe_load(i * width + c))
        var spanned = kit.add(kit.mats[right].host, kit.mats[right].dev, width, cols)
        _lz_put(kit, left, kit.mm(turn_left, left), 0)
        _lz_put(kit, right, kit.mm(turn_right, spanned), 0)
        _lz_put(kit, right, current, kept * cols)
        kit.release(tested)
    var made = kit.transpose(left)
    # (each restart's product adds a rounding to the kept vectors' angles: the span is what the caller needs, so it is
    # orthonormalized once at the end)
    return kit.orth(made) if restarts > 0 else made


def orthonormal_completed[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], basis: Int, seed: Int) raises -> Int:
    """`basis` (no wider than long; its columns orthonormal or 0) with every zero column replaced by a unit vector
    orthogonal to all the others, as the Q of scikit-learn's QR is orthonormal whatever the rank: normal draws, less their
    part in the basis (taken off twice: float32), in the places of the zero columns, orthonormalized. The other columns
    are orthogonal to those already, so they stay, up to their sign. A basis without a zero column is returned after one
    fold of its columns; the completion is one round, and a round more only where a draw was itself dependent."""
    var rows = kit.r(basis)
    var cols = kit.c(basis)
    var q = basis
    for attempt in range(_COMPLETION_ROUNDS):  # driver-loop: over the completion's rounds
        var live = kit.ew(_OP_GTS, kit.sum(kit.ew(_OP_ABS, q), True))
        if Int(kit.total(live)) == cols:
            return q
        var fresh = kit.rand(rows, cols, seed + 1 + attempt)
        for _ in range(2):  # driver-loop: over the two projections
            fresh = kit.ew(_OP_SUB, fresh, kit.mm(q, kit.mm(q, fresh, ta=True)))
        var dead = kit.ew(_OP_ADDS, kit.ew(_OP_SCALE, live, scalar=-1.0), scalar=1.0)
        q = kit.orth(kit.ew(_OP_ADD, q, kit.ew(_OP_MUL, fresh, dead)))
    raise Error("ValueError: the randomized solver's power iterations left float32's range; pass "
                + "power_iteration_normalizer='QR' or 'LU', which rescale every product")


@always_inline
def randomized_core_body[E: Exec, D: RDev, RES: Bool, SPARSE: Bool](
    mut kit: RKit[E, D, RES], original: Int, op: CsrOperand, components: Int, oversamples: Int, iterations: Int,
    seed: Int, transposed: Bool, normalizer: Int,
) raises -> Tuple[Int, Int, Int]:
    """THE ONE BODY of the randomized range finder (lane sc-sparse-pca-1,
    2026-11-28: the dense core's lines, the operand's three products
    chosen at compile time). SPARSE False: A is the dense kit matrix
    `original` (the former `pca_randomized_core` body, the same calls in
    the same order). SPARSE True: A is the implicitly centred CSR `op`
    (`original` unused), each product `csr_apply`; A^T's products swap the
    CSR and CSC forms, so nothing is ever transposed or densified."""
    var a = original
    var rows: Int
    var cols: Int
    comptime if SPARSE:
        rows = op.cols if transposed else op.rows
        cols = op.rows if transposed else op.cols
    else:
        a = kit.transpose(original) if transposed else original
        rows = kit.r(a)
        cols = kit.c(a)
    var width = min(components + oversamples, min(rows, cols))
    if width < components:
        raise Error("randomized PCA: the sketch is narrower than n_components")
    var q: Int
    if normalizer == RSVD_LANCZOS:
        # (the iterations word is the tolerance's bits: x_decomp/descriptor_schema.mojo)
        q = lanczos_range_body[E, D, RES, SPARSE](kit, a, op, rows, cols, components,
                                                  Float64(bitcast[DType.float32](UInt32(iterations))), seed, transposed)
    else:
        q = randomized_range_body[E, D, RES, SPARSE](kit, a, op, cols, width, iterations, seed, transposed, normalizer)
    if normalizer == RSVD_NORMALIZER_NONE:
        # products left as they are round A's small directions away, so a zero column does not say that A lacks one:
        # the basis is completed, as scikit-learn's final QR completes it
        q = orthonormal_completed(kit, q, seed)
    # The orth rank guard leaves a numerically dependent column of the
    # range exactly 0; the small SVD runs on the live columns only and the
    # components past the numerical rank are zero (DEVIATION 5318).
    var absolute = kit.ew(_OP_ABS, q)
    var sums = kit.sum(absolute, True)
    var absolute_sums = kit.ew(_OP_ABS, sums)
    var live = kit.ew(_OP_GTS, absolute_sums)
    var nlive = Int(kit.total(live))
    if nlive == 0:
        raise Error("randomized_svd: M is numerically zero")
    var full = kit.c(q)
    if nlive < full:
        var negated = kit.ew(_OP_SCALE, live, scalar=-1.0)
        var dead = kit.ew(_OP_ADDS, negated, scalar=1.0)
        var order = kit.order_small(dead)
        q = kit.move(q, order, rows, nlive, _MV_TAKE_COLS, rows * nlive, nlive, full, 0, 0, 0,
                     rows * full, rows * nlive, nlive, RES)
    var small: Int
    comptime if SPARSE:
        # Q^T A = (A^T Q)^T
        small = kit.transpose(csr_apply(kit, op, q, not transposed))
    else:
        small = kit.mm(q, a, ta=True)
    var decomposed = kit.thin_svd(small)
    var uh = decomposed[0]
    var s = decomposed[1]
    var vt = decomposed[2]
    if kit.c(s) < full:
        var st = kit.transpose(s)
        st = kit.pad_rows(st, full)
        s = kit.transpose(st)
        vt = kit.pad_rows(vt, full)
        var uht = kit.transpose(uh)
        uht = kit.pad_rows(uht, full)
        uh = kit.transpose(uht)
    var u = kit.mm(q, uh)
    var component_rows = kit.indices(0, components)
    var out_s = kit.columns(s, 0, components)
    if transposed:
        var out_u = kit.take_rows(vt, component_rows)
        out_u = kit.transpose(out_u)
        var out_v = kit.columns(u, 0, components)
        out_v = kit.transpose(out_v)
        return (out_u, out_s, out_v)
    var out_u = kit.columns(u, 0, components)
    var out_v = kit.take_rows(vt, component_rows)
    return (out_u, out_s, out_v)


def rkit_x_nonfinite[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], x: Int, total: Float64) raises -> Int32:
    """X's finite status word (0: every word of kit matrix `x` finite, 1: a
    NaN or an infinity) given `total`, a sum the fit took over X anyway (a
    variance or a centred-square total, or a norm). A non-finite X always
    makes that total NaN, but a FINITE X near the float32 limit can make it
    overflow (infinity, or NaN from infinity minus infinity). So a finite
    total settles it (0, no extra work); only a non-finite total re-tests X
    itself on the device: total(X * 0) is NaN exactly when X holds a NaN or
    an infinity and +-0 otherwise (a product with 0 never overflows), one
    elementwise pass and one total, in the kit's own route. Integration of
    lane a8d (integ/pre-0867-w5): a finite X is never refused as NaN or
    infinity."""
    if total == total and total - total == 0.0:
        return Int32(0)
    return rkit_x_retest(kit, x)


def rkit_x_retest[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], x: Int) raises -> Int32:
    """X's own finite status word, from total(X * 0): NaN exactly when kit
    matrix `x` holds a NaN or an infinity, +-0 otherwise (never overflows)."""
    var zeroed = kit.ew(_OP_SCALE, x, scalar=0.0)
    var t = kit.total(zeroed)
    return Int32(1) if t != t else Int32(0)


def pca_randomized_fit_run[E: Exec, D: RDev, RES: Bool](
    x: F32Ptr, components_out: F32Ptr, mean_out: F32Ptr, variance_out: F32Ptr, ratio_out: F32Ptr,
    singular_out: F32Ptr, rows: Int, cols: Int, components: Int, oversamples: Int, iterations: Int,
    auto_iterations: Bool, seed: Int, finite_word: Int = 0, x_dev: Int = -1,
    normalizer: Int = RSVD_NORMALIZER_AUTO,
) raises -> Float64:
    """`x_dev` (lane vdf-scope-neural6): X's resident pool id (a model-selection fold the decomposition member
    took on the device through the x_decomp store; the caller's, read in place, bounded by its held words), -1:
    the host X at x. The kit borrows it where it uploaded the host X: same operands, same bits (as
    x_decomp/tsvd_owner.mojo `tsvd_randomized_fit_run`).

    `_randomized_decompose(X, components, center=True, ...)` then
    `svd_flip(u_based_decision=False)`: the five public arrays written
    (components x cols, cols, and components each), the noise variance
    returned. `auto_iterations`: scikit-learn's `iterated_power='auto'`.
    `finite_word` (lane a8d-device-x-decomp-manifold): when nonzero, the
    host address of one Int32 that receives X's finite status word (0 =
    every word finite): the total of the centred squares, which the fit
    computes anyway, is computed before the decomposition and its word read
    back (one word down); it is NaN when X holds a NaN or an infinity. A
    non-finite total from a finite X (overflow near the float32 limit) is
    told apart by `rkit_x_nonfinite`, which re-tests X itself only then. A
    flagged X stops the fit (nothing written, 0.0 returned; the door
    refuses). The same calls on the same operands: no bit change."""
    if rows < 2 or cols < 2:
        raise Error("randomized PCA needs at least two rows and two features")
    if components < 1 or components >= min(rows, cols):
        raise Error("svd_solver='randomized' needs n_components < min(n_samples, n_features)")
    if oversamples < 0:
        raise Error("n_oversamples must be nonnegative")
    var power = iterations
    if auto_iterations:
        # scikit-learn's `randomized_svd` default, by the problem's size
        # ratio (not a dimension threshold): more power iterations when few
        # components are asked of a large spectrum.
        power = 7 if Float64(components) < 0.1 * Float64(min(rows, cols)) else 4
    comptime if not RES:
        if x_dev >= 0:
            raise Error("x_decomp: a resident X needs a GPU binding")
    if x_dev >= 0 and D.held_words(x_dev) < rows * cols:
        raise Error("x_decomp: the resident X holds fewer values than the call reads")
    var kit = RKit[E, D, RES]()
    try:
        var original = kit.add(0, x_dev, rows, cols) if x_dev >= 0 else kit.add(Int(x), -1, rows, cols)
        var sums = kit.sum(original, True)
        var mean = kit.ew(_OP_SCALE, sums, scalar=1.0 / Float64(rows))
        var centered = kit.ew(_OP_SUB, original, mean)
        var data_squared = kit.ew(_OP_SQ, centered)
        # Perf (lane perf3-cluster-gp-gate): the two totals stay 1 x 1
        # matrices where they were summed, as `_randomized_decompose` kept
        # them; reading each word down and uploading it again as a constant
        # cost a synchronizing download and upload per total on a GPU
        # binding. The float32 word is the same either way (same bits).
        # Lane a8d: taken before the decomposition; with `finite_word` its
        # word is read once as X's finite test (see the docstring).
        var total = kit.total_matrix(data_squared)
        if finite_word != 0:
            var flagged = rkit_x_nonfinite(kit, original, kit.word(total))
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] = flagged
            if flagged != 0:
                kit.close()
                return 0.0
        total = kit.ew(_OP_SCALE, total, scalar=1.0 / Float64(rows - 1))
        var decomposed = pca_randomized_core(kit, centered, components, oversamples, power, seed, rows < cols, normalizer)
        var u = decomposed[0]
        var s = decomposed[1]
        var vt = decomposed[2]
        var signs = kit.absmax_signs(vt, False)
        vt = kit.ew(_OP_MUL, vt, signs)
        var signst = kit.transpose(signs)
        u = kit.ew(_OP_MUL, u, signst)
        var squared = kit.ew(_OP_SQ, s)
        var variance = kit.ew(_OP_SCALE, squared, scalar=1.0 / Float64(rows - 1))
        var ratio = kit.ew(_OP_DIV, variance, total)
        var explained = kit.total_matrix(variance)
        var noise = kit.ew(_OP_SUB, total, explained)
        noise = kit.ew(_OP_SCALE, noise, scalar=1.0 / Float64(min(rows, cols) - components))
        kit.copy_out(vt, components_out, components * cols)
        kit.copy_out(mean, mean_out, cols)
        kit.copy_out(s, singular_out, components)
        kit.copy_out(variance, variance_out, components)
        kit.copy_out(ratio, ratio_out, components)
        var noise_value = kit.word(noise)
        kit.close()
        return noise_value
    except error:
        kit.close()
        raise error^
