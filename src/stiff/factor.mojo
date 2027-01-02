# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPERATORS OF A SPREAD INTEGRATION (lane S11; the factors of its iteration matrices are stiff/iteration_matrix.mojo): a product with L, M or
the caller's preconditioner is the linear operators' (operators/), a matrix being the operator of it, in the run's word: a float64 run's L and M hold
float64 numbers (lane S10d), and its preconditioner float32's, as the iteration does (stiff/system.mojo). State: none."""
from operators.device import OperatorDeviceOf
from operators.host_run import OperatorHostOf
from operators.steps import OperatorPlan, op_at
from operators.words import OperatorView, operator_admit, operator_matrix, operator_widened
from core.stiff_ask import StiffMatrix
from stiff.column import StiffColumn
from stiff.structure import StiffCsr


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
