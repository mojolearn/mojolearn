# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FACTORS OF THE ITERATION MATRICES AND THE OPERATORS OF A SPREAD INTEGRATION (lane S11): what the system (stiff/system.mojo) asks of other
parts of the library. A factorization is the linear algebra unit's (decomposition/iteration_factor_run.mojo, through its seam), its structure
given once; a product with L, M or the caller's preconditioner is the linear operators' (operators/), a matrix being the operator of it, in the run's
word: a float64 run's L and M hold float64 numbers (lane S10d), and its preconditioner float32's, as the iteration does (stiff/system.mojo).

Each factorization fills its float64 words by one launch and is one call; each solve is one. State: none; a handle is closed by the end of
the value that holds it."""
from core.entry_table import EntryRef, entry_ref_call
from decomposition.iteration_factor_words import ITER_BESIDE, ITER_CLOSE, ITER_FACTOR, ITER_OPEN, ITER_SOLVE, ITER_SOLVE_WIDE
from decomposition.seam_iteration_factor import seam_iteration_factor
from operators.device import OperatorDeviceOf
from operators.host_run import OperatorHostOf
from operators.steps import OperatorPlan, op_at
from operators.words import OperatorView, operator_admit, operator_matrix, operator_widened
from core.stiff_ask import StiffMatrix
from stiff.cells import MatrixNumber
from stiff.column import StiffArgsOf, StiffColumn, StiffWords
from stiff.structure import StiffCsr, StiffLayout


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

    def factor[W: DType, //](self, mut col: StiffColumn[Self.DEVICE], jacobian: Int, mass: Int, own: Int, a: Scalar[W], b: Scalar[W], c: Scalar[W],
                             start: Bool) raises -> Bool:
        """a M - b J, with c M beside it in a complex system: False where it is singular. `own`: a state's entries; `start`: J in the algebraic
        variables' columns alone. W: the run's word, J's and M's."""
        col.word_cells[MatrixNumber[W]](self.entries, 4, StiffArgsOf[W](n=own, i0=1 if start else 0, s0=a, s1=b, s2=c),
                                        StiffWords(b=jacobian, c=mass, p=self.source, q=self.kind, w=self.values))
        var at: Array[Int, 1] = [self.values]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        return entry_ref_call(self.entry, ITER_FACTOR, at, words, none) == 0

    def solve[W: DType](self, src: Int, dst: Int) raises:
        var at: Array[Int, 2] = [src, dst]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        _ = entry_ref_call(self.entry, ITER_SOLVE_WIDE if W == DType.uint64 else ITER_SOLVE, at, words, none)

    def __deinit__(deinit self):
        try:
            _ = entry_ref_call(self.entry, ITER_CLOSE, List[Int](), [self.handle], List[Float64]())
        except:
            pass


struct StiffOperator[DEVICE: Bool, W: DType](Movable):
    """An n x n linear operator of numbers W on the column, for at most `most` vectors of words W at once; its words stand here while it lives."""

    var words: List[UInt32]
    var there: List[OperatorDeviceOf[Self.W]]
    var here: List[OperatorHostOf[Self.W]]

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], var words: List[UInt32], turned: Bool, most: Int, what: String) raises:
        self.words = words^
        self.there = List[OperatorDeviceOf[Self.W]]()
        self.here = List[OperatorHostOf[Self.W]]()
        var view = OperatorView(Int(self.words.unsafe_ptr()), len(self.words))
        var plan = OperatorPlan(view, turned, most, "integrate.solve_ivp: " + what)
        comptime if Self.DEVICE:
            self.there.append(OperatorDeviceOf[Self.W](col.ctx[0], plan^))
        else:
            self.here.append(OperatorHostOf[Self.W](plan^))

    def apply(mut self, k: Int, src: Int, dst: Int) raises:
        """The k vectors at dst are the operator times the k at src, another place."""
        comptime if Self.DEVICE:
            self.there[0].apply(k, op_at[Self.W](src), op_at[Self.W](dst))
        else:
            self.here[0].apply(k, op_at[Self.W](src), op_at[Self.W](dst))


def matrix_words(a: StiffCsr) raises -> List[UInt32]:
    """The operator that a matrix is, of float64 numbers where it holds those (`StiffCsr.wide`)."""
    var wide = len(a.wide) > 0
    var words = operator_matrix(a.n, a.n, a.nnz(), Int(a.ptr.unsafe_ptr()), Int(a.idx.unsafe_ptr()),
                                Int(a.wide.unsafe_ptr()) if wide else Int(a.val.unsafe_ptr()), wide)
    _ = len(a.ptr)  # read through their addresses above
    _ = len(a.idx)
    _ = len(a.val)
    _ = len(a.wide)
    return words^


def given_words(a: StiffMatrix, n: Int, what: String, wide: Bool) raises -> List[UInt32]:
    """The caller's linear operator, admitted and copied; `wide`: of float64 numbers, a float32 one's widened (operators/words.mojo
    `operator_widened`)."""
    var view = operator_admit(a.address, a.words, String("integrate.solve_ivp"), what, wide)
    if view.rows != n or view.cols != n:
        raise Error("ValueError: mojolearn.integrate.solve_ivp: " + what + " must have shape (" + String(n) + ", " + String(n)
                    + "), got (" + String(view.rows) + ", " + String(view.cols) + ")")
    if wide and not view.wide:
        return operator_widened(view)
    var words = List[UInt32](capacity=a.words)
    words.extend(Span(unsafe_ptr=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=a.address), length=a.words))
    return words^
