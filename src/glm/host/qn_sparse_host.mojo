# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding; product, not only a check.
"""The host column of the quasi-Newton solver's sparse operand (glm/impl/qn/sparse_x.mojo): X W by rows and X' dZ over
the CSC, both core/csr_host.mojo `csr_mm_host` (`csr_dot_cell` an output, the outputs split across the host's cores),
so the words are the device's. No GPU import."""
from checks.numerics import ftz, identical_mul_add
from core.csr_cells import F32Ptr, I32Ptr
from core.csr_host import csr_mm_host, csr_transpose_host
from core.host_column import host_items
from core.hostptr import read_f32, read_i32
from core.request_words import request_int


def _f32(words: List[Float32]) -> F32Ptr:
    """The list's words for a call that ends before the list does."""
    return F32Ptr(unsafe_from_address=Int(words.unsafe_ptr()))


def _i32(words: List[Int32]) -> I32Ptr:
    return I32Ptr(unsafe_from_address=Int(words.unsafe_ptr()))


struct HostQnSparseX(Movable):
    """A CSR and, for a fit, its CSC (each column's entries in ascending row order)."""

    var rows: Int
    var cols: Int
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var tptr: List[Int32]
    var trow: List[Int32]
    var tval: List[Float32]

    def __init__(out self, block: Int, rows: Int, cols: Int) raises:
        """A copy of the member block at `block` ([indptr, indices, data, nnz], core/member_abi.mojo MEMBER_X_CSR)."""
        var nnz = request_int(block, 3)
        self.rows = rows
        self.cols = cols
        self.ptr = read_i32(request_int(block, 0), rows + 1)
        self.idx = read_i32(request_int(block, 1), nnz) if nnz > 0 else List[Int32]()
        self.val = read_f32(request_int(block, 2), nnz) if nnz > 0 else List[Float32]()
        self.tptr = List[Int32]()
        self.trow = List[Int32]()
        self.tval = List[Float32]()

    def transpose(mut self):
        """The CSC, once a fit."""
        self.tptr = List[Int32](length=self.cols + 1, fill=0)
        self.trow = List[Int32](length=max(len(self.val), 1), fill=0)
        self.tval = List[Float32](length=max(len(self.val), 1), fill=0)
        csr_transpose_host(_i32(self.ptr), _i32(self.idx), _f32(self.val), _i32(self.tptr), _i32(self.trow),
                           _f32(self.tval), self.rows, self.cols)

    def forward(self, w: List[Float32], mut z: List[Float32], classes: Int):
        """z[c + C r]: `QnSparseX.forward`."""
        csr_mm_host(_i32(self.ptr), _i32(self.idx), _f32(self.val), _f32(w), _f32(z), self.rows, classes)

    def gradient(self, dz: List[Float32], mut dst: List[Float32], classes: Int):
        """dst[c + C j]: `QnSparseX.gradient`."""
        csr_mm_host(_i32(self.tptr), _i32(self.trow), _f32(self.tval), _f32(dz), _f32(dst), self.cols, classes)


def host_sparse_add_bias(mut z: List[Float32], w: List[Float32], rows: Int, cols: Int, classes: Int, scale: Float32):
    """`add_bias_kernel` / `add_bias_multi_kernel` (glm/impl/qn): z[c + C r] plus `scale` times class c's bias word, one
    rounding."""
    var zp = _f32(z)
    var bias = _f32(w)
    var at = classes * cols

    def row(r: Int) {imm zp, imm bias, imm at, imm classes, imm scale}:
        for c in range(classes):
            var k = c + classes * r
            zp.unsafe_store(k, ftz(identical_mul_add(scale, bias.unsafe_load(at + c), zp.unsafe_load(k))))

    host_items(row, rows, 2 * rows * classes)


struct HostQnX(Movable):
    """X as a host fit reads it: the dense rows, or the sparse operand with its CSC. Made once a fit and only read
    after, so the machines of a one-vs-rest fit share one (each made its own, the CSC with it)."""

    var dense: List[Float32]
    var sparse: Optional[HostQnSparseX]

    def __init__(out self, address: Int, rows: Int, cols: Int, csr: Bool) raises:
        """`address`: the rows x cols dense words, or a CSR block's (`csr`; QnFitRequest.csr)."""
        self.dense = List[Float32]() if csr else read_f32(address, rows * cols)
        self.sparse = Optional[HostQnSparseX]()
        if csr:
            var held = HostQnSparseX(address, rows, cols)
            held.transpose()
            self.sparse = Optional[HostQnSparseX](held^)


def host_sparse_scores(block: Int, w: List[Float32], rows: Int, cols: Int, classes: Int,
                       intercept: Bool) raises -> List[Float32]:
    """The decision scores of the CSR block at `block`, rows x classes (glm/qn_infer.mojo `qn_scores_sparse`). The
    block's arrays are read where they lie (a query copied all three); one without an entry scores 0 a row."""
    var z = List[Float32](length=max(rows * classes, 1), fill=0)
    if request_int(block, 3) > 0:
        csr_mm_host(I32Ptr(unsafe_from_address=request_int(block, 0)), I32Ptr(unsafe_from_address=request_int(block, 1)),
                    F32Ptr(unsafe_from_address=request_int(block, 2)), _f32(w), _f32(z), rows, classes)
    if intercept:
        host_sparse_add_bias(z, w, rows, cols, classes, Float32(1.0))
    return z^
