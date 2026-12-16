# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CSR fixture and output buffers of checks/native_tests/csr_pca_check.mojo and csr_pca_columns.mojo (lane
sc-sparse-pca-1): a module without `main`, so both checks import it."""
from x_decomp.cells import F32Ptr


struct CsrFixture(Movable):
    """A dense n x d block with about a third of its words nonzero, and its CSR form (row order, zeros dropped)."""
    var n: Int
    var d: Int
    var dense: List[Float32]
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]

    def __init__(out self, n: Int, d: Int, salt: Int):
        self.n = n
        self.d = d
        self.dense = List[Float32](length=n * d, fill=Float32(0))
        self.ptr = List[Int32](length=n + 1, fill=Int32(0))
        self.idx = List[Int32]()
        self.val = List[Float32]()
        var state = UInt32(2463534242 + salt)
        for r in range(n):  # small-loop(fixture rows)
            for c in range(d):
                state ^= state << 13
                state ^= state >> 17
                state ^= state << 5
                if state % 3 == 0:
                    # a column-dependent scale, so the spectrum is spread
                    var v = (Float32(Int(state % 2001)) / Float32(1000.0) - Float32(1.0)) * Float32(1 + c % 4)
                    if v != Float32(0):
                        self.dense[r * d + c] = v
                        self.idx.append(Int32(c))
                        self.val.append(v)
            self.ptr[r + 1] = Int32(len(self.idx))
        if len(self.idx) == 0:
            self.idx.append(Int32(0))
            self.val.append(Float32(0))

    def nnz(self) -> Int:
        return Int(self.ptr[self.n])

    def p(self) -> Int:
        return Int(self.ptr.unsafe_ptr())

    def i(self) -> Int:
        return Int(self.idx.unsafe_ptr())

    def v(self) -> Int:
        return Int(self.val.unsafe_ptr())

    def x(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=Int(self.dense.unsafe_ptr()))


struct CsrOut(Movable):
    var comps: List[Float32]
    var mean: List[Float32]
    var ev: List[Float32]
    var ratio: List[Float32]
    var sing: List[Float32]
    var noise: Float64

    def __init__(out self, k: Int, d: Int):
        self.comps = List[Float32](length=k * d, fill=Float32(0))
        self.mean = List[Float32](length=d, fill=Float32(0))
        self.ev = List[Float32](length=k, fill=Float32(0))
        self.ratio = List[Float32](length=k, fill=Float32(0))
        self.sing = List[Float32](length=k, fill=Float32(0))
        self.noise = 0.0

    def c(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=Int(self.comps.unsafe_ptr()))

    def m(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=Int(self.mean.unsafe_ptr()))

    def e(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=Int(self.ev.unsafe_ptr()))

    def r(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=Int(self.ratio.unsafe_ptr()))

    def s(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=Int(self.sing.unsafe_ptr()))
