# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPERATORS OF A SPREAD INTEGRATION (lane S11; the factors of its iteration matrices are stiff/iteration_matrix.mojo): a product with L, M or
the caller's preconditioner is the linear operators' (operators/), a matrix being the operator of it. The numbers an operator holds are float32, so a
float64 run takes L and M as matrices and multiplies by their own rows (`StiffRows`, lane S10c). State: none."""
from operators.device import OperatorDevice
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan
from operators.words import OperatorView, operator_admit, operator_matrix
from core.stiff_ask import StiffMatrix
from stiff.cells import MatrixRow
from stiff.column import StiffArgsOf, StiffColumn, StiffWords
from stiff.structure import StiffCsr
from usermodel.arith import ufp


struct StiffRows(Copyable, Movable):
    """An n x n matrix of a float64 run on the column: the addresses of its offsets, columns and float64 numbers."""

    var n: Int
    var offsets: Int
    var columns: Int
    var numbers: Int
    var each: Int  # the entries of a row, about: an item's work

    def __init__[DEVICE: Bool](out self, mut col: StiffColumn[DEVICE], a: StiffCsr) raises:
        self.n = a.n
        self.offsets = col.put_ints(a.ptr)
        self.columns = col.put_ints(a.idx)
        self.numbers = col.put[DType.uint64](a.wide)
        self.each = a.nnz() // max(a.n, 1) + 1

    def apply[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], k: Int, src: Int, dst: Int) raises:
        col.word_cells[MatrixRow](k * self.n, 2 * self.each, StiffArgsOf[DType.uint64](n=self.n),
                                  StiffWords(a=dst, b=src, d=self.numbers, p=self.offsets, q=self.columns))


struct StiffOperator[DEVICE: Bool](Movable):
    """An n x n linear operator on the column, for at most `most` vectors at once; its words stand here while it lives. Or (`rows`) a matrix of a
    float64 run."""

    var words: List[UInt32]
    var there: List[OperatorDevice]
    var here: List[OperatorHost]
    var rows: List[StiffRows]

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], var words: List[UInt32], turned: Bool, most: Int, what: String) raises:
        self.words = words^
        self.there = List[OperatorDevice]()
        self.here = List[OperatorHost]()
        self.rows = List[StiffRows]()
        var view = OperatorView(Int(self.words.unsafe_ptr()), len(self.words))
        var plan = OperatorPlan(view, turned, most, "integrate.solve_ivp: " + what)
        comptime if Self.DEVICE:
            self.there.append(OperatorDevice(col.ctx[0], plan^))
        else:
            self.here.append(OperatorHost(plan^))

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], matrix: StiffCsr) raises:
        """A float64 run's matrix."""
        self.words = List[UInt32]()
        self.there = List[OperatorDevice]()
        self.here = List[OperatorHost]()
        self.rows = List[StiffRows]()
        self.rows.append(StiffRows(col, matrix))

    def apply[W: DType = DType.float32](mut self, mut col: StiffColumn[Self.DEVICE], k: Int, src: Int, dst: Int) raises:
        """The k vectors at dst are the operator times the k at src, another place: vectors of words W."""
        comptime if W == DType.uint64:
            self.rows[0].apply(col, k, src, dst)
        elif Self.DEVICE:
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
