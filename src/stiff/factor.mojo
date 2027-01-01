# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FACTORS OF THE ITERATION MATRICES AND THE OPERATORS OF A SPREAD INTEGRATION (lane S11): what the system (stiff/system.mojo) asks of other
parts of the library. A factorization is the linear algebra unit's (decomposition/iteration_factor_run.mojo, through its seam), its structure
given once; a product with L, M or the caller's preconditioner is the linear operators' (operators/), a matrix being the operator of it.

Each factorization fills its float64 words by one launch and is one call; each solve is one. State: none; a handle is closed by the end of
the value that holds it."""
from core.entry_table import EntryRef, entry_ref_call
from decomposition.iteration_factor_words import ITER_BESIDE, ITER_CLOSE, ITER_FACTOR, ITER_OPEN, ITER_SOLVE
from decomposition.seam_iteration_factor import seam_iteration_factor
from operators.device import OperatorDevice
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan
from operators.words import OperatorView, operator_admit, operator_matrix
from core.stiff_ask import StiffMatrix
from stiff.cells import MatrixNumber
from stiff.column import StiffArgs, StiffColumn, StiffWords
from stiff.structure import StiffCsr, StiffLayout
from usermodel.arith import ufp


struct StiffFactor[DEVICE: Bool](Movable):
    """One iteration matrix' structure and its last factorization."""

    var entry: EntryRef
    var handle: Int
    var entries: Int
    var source: Int  # addresses on the column
    var kind: Int
    var values: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], layout: StiffLayout, incomplete: Bool) raises:
        self.entry = EntryRef(seam_iteration_factor(), 0)
        self.entries = Int(layout.ptr[layout.order])
        self.source = col.put_ints(layout.source)
        self.kind = col.put_ints(layout.kind)
        self.values = col.rent_wide(self.entries)
        var at: Array[Int, 2] = [Int(layout.ptr.unsafe_ptr()), Int(layout.idx.unsafe_ptr())]
        var words: Array[Int, 3] = [layout.order, self.entries, 1 if incomplete else 0]
        var none: Array[Float64, 0] = []
        self.handle = entry_ref_call(self.entry, ITER_OPEN, at, words, none)
        _ = len(layout.ptr)  # read through their addresses above
        _ = len(layout.idx)

    def __init__(out self, *, like: Self) raises:
        """One more factorization of `like`'s structure, which has factored: its analysis and its places are not made again. The words on the column
        are the run's, and both have them: a factorization has taken its numbers when it returns, so the next one's stand in their place."""
        self.entry = like.entry
        self.entries = like.entries
        self.source = like.source
        self.kind = like.kind
        self.values = like.values
        var at: Array[Int, 0] = []
        var words: Array[Int, 1] = [like.handle]
        var none: Array[Float64, 0] = []
        self.handle = entry_ref_call(self.entry, ITER_BESIDE, at, words, none)

    def factor(self, mut col: StiffColumn[Self.DEVICE], jacobian: Int, mass: Int, own: Int, a: Float32, b: Float32, c: Float32,
               start: Bool) raises -> Bool:
        """a M - b J, with c M beside it in a complex system: False where it is singular. `own`: a state's entries; `start`: J in the algebraic
        variables' columns alone."""
        col.cells[MatrixNumber](self.entries, 4, StiffArgs(n=own, i0=1 if start else 0, s0=a, s1=b, s2=c),
                                StiffWords(b=jacobian, c=mass, p=self.source, q=self.kind, w=self.values))
        var at: Array[Int, 1] = [self.values]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        return entry_ref_call(self.entry, ITER_FACTOR, at, words, none) == 0

    def solve(self, src: Int, dst: Int) raises:
        var at: Array[Int, 2] = [src, dst]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        _ = entry_ref_call(self.entry, ITER_SOLVE, at, words, none)

    def __deinit__(deinit self):
        try:
            _ = entry_ref_call(self.entry, ITER_CLOSE, List[Int](), [self.handle], List[Float64]())
        except:
            pass


struct StiffOperator[DEVICE: Bool](Movable):
    """An n x n linear operator on the column, for at most `most` vectors at once; its words stand here while it lives."""

    var words: List[UInt32]
    var there: List[OperatorDevice]
    var here: List[OperatorHost]

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], var words: List[UInt32], turned: Bool, most: Int, what: String) raises:
        self.words = words^
        self.there = List[OperatorDevice]()
        self.here = List[OperatorHost]()
        var view = OperatorView(Int(self.words.unsafe_ptr()), len(self.words))
        var plan = OperatorPlan(view, turned, most, "integrate.solve_ivp: " + what)
        comptime if Self.DEVICE:
            self.there.append(OperatorDevice(col.ctx[0], plan^))
        else:
            self.here.append(OperatorHost(plan^))

    def apply(mut self, k: Int, src: Int, dst: Int) raises:
        """The k vectors at dst are the operator times the k at src, another place."""
        comptime if Self.DEVICE:
            self.there[0].apply(k, ufp(src), ufp(dst))
        else:
            self.here[0].apply(k, ufp(src), ufp(dst))


def matrix_words(a: StiffCsr) raises -> List[UInt32]:
    """The operator that a matrix is."""
    var words = operator_matrix(a.n, a.n, a.nnz(), Int(a.ptr.unsafe_ptr()), Int(a.idx.unsafe_ptr()), Int(a.val.unsafe_ptr()))
    _ = len(a.ptr)  # read through their addresses above
    _ = len(a.idx)
    _ = len(a.val)
    return words^


def given_words(a: StiffMatrix, n: Int, what: String) raises -> List[UInt32]:
    """The caller's linear operator, admitted and copied."""
    var view = operator_admit(a.address, a.words, String("integrate.solve_ivp"), what)
    if view.rows != n or view.cols != n:
        raise Error("ValueError: mojolearn.integrate.solve_ivp: " + what + " must have shape (" + String(n) + ", " + String(n)
                    + "), got (" + String(view.rows) + ", " + String(view.cols) + ")")
    var words = List[UInt32](capacity=a.words)
    words.extend(Span(unsafe_ptr=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=a.address), length=a.words))
    return words^
