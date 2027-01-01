# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL of the numerical derivatives as its column runs it, a leaf: the words of differentiate/words.mojo, the caller's arrays and where the
answers go. Made by differentiate/admit.mojo; read by differentiate/run_host.mojo and run_device.mojo."""
from differentiate.words import DK_ELEMENTS, DK_HESSIAN, DQ_ARGS, DQ_COUNT, DQ_D, DQ_KIND, DQ_PAIRS, DQ_POINTS, DQ_X_WORDS
from optimize.points_asked_plan import PointsPlace

#: what a call answers
comptime JOB_ANSWER = 0   # the derivatives
comptime JOB_CHECK = 1    # and the program's own Jacobian beside them
comptime JOB_PULL = 2     # the gradient of a number whose gradient in the derivatives is given


struct DqArray(Copyable, Movable):
    """An array the caller gave: its address, its numbers and the lent word of core/lent_operand.mojo (bit 0: it lies on the
    device; the recast bit: in float32). A host array holds float64 numbers."""

    var at: Int
    var words: Int
    var lent: Int

    def __init__(out self, at: Int, words: Int, lent: Int):
        self.at = at
        self.words = words
        self.lent = lent


struct DqCall(Movable):
    var job: Int
    var p: List[Int]
    var numbers: List[UInt64]
    var plan: List[Float32]   # the program for the float32 sweeps
    var x: DqArray
    var args: DqArray
    var step: DqArray
    var side: DqArray
    var given: DqArray        # float32
    var own_step: List[Float64]   # the default step and direction, where the caller gave none
    var own_side: List[Float64]
    var work: Int             # the scalar operations of one evaluation of the program
    var evaluations: Int      # those a unit is expected to make
    # the answers' addresses (0: not asked for)
    var df: Int
    var error: Int
    var status: Int
    var nit: Int
    var nfev: Int
    var success: Int
    var given_x: Int
    var exact: Int
    var apart: Int
    var agrees: Int
    var x_bar: Int
    var args_bar: Int
    var there: Bool           # they are device memory
    # a program that calls functions of the library (one place; none for any other), and the public function's name for a refusal
    var asked: List[PointsPlace]
    var where: String
    # lane w1401, JOB_CHECK: the program's own Jacobian by columns (forward sweeps; of a program that calls the library the
    # replay's products J e_j) where False takes it by rows
    var forward: Bool

    def __init__(out self, job: Int, var p: List[Int], var numbers: List[UInt64], var plan: List[Float32], x: DqArray, args: DqArray,
                 step: DqArray, side: DqArray, work: Int, evaluations: Int):
        self.job = job
        self.p = p^
        self.numbers = numbers^
        self.plan = plan^
        self.x = x.copy()
        self.args = args.copy()
        self.step = step.copy()
        self.side = side.copy()
        self.given = DqArray(0, 0, 0)
        self.own_step = [0.5]
        self.own_side = [0.0]
        self.work = work
        self.evaluations = evaluations
        self.df = 0
        self.error = 0
        self.status = 0
        self.nit = 0
        self.nfev = 0
        self.success = 0
        self.given_x = 0
        self.exact = 0
        self.apart = 0
        self.agrees = 0
        self.x_bar = 0
        self.args_bar = 0
        self.there = False
        self.asked = List[PointsPlace]()
        self.where = String("")
        self.forward = False

    def hessian(self) -> Bool:
        return self.p[DQ_KIND] == DK_HESSIAN

    def terms(self) -> Int:
        """The terms of a gradient: one an input, direction and point."""
        return self.p[DQ_D] * self.span()

    def span(self) -> Int:
        return self.p[DQ_PAIRS] * self.p[DQ_POINTS]

    def targets(self, of_args: Bool) -> Int:
        """The numbers of a gradient in x or in args."""
        return self.p[DQ_ARGS] if of_args else self.p[DQ_X_WORDS]

    def each(self, of_args: Bool) -> Int:
        """The terms of one of them."""
        if self.p[DQ_KIND] == DK_ELEMENTS:
            var own = self.p[DQ_X_WORDS] if not of_args else self.p[DQ_ARGS] // max(self.p[DQ_D] - 1, 1)
            return self.p[DQ_COUNT] // max(own, 1)
        return self.span() if of_args else self.p[DQ_PAIRS]

    def ints(self) -> List[Int32]:
        """The call's ints as every body reads them."""
        var words = List[Int32](capacity=len(self.p))
        for k in range(len(self.p)):  # admission: the call's ints
            words.append(Int32(self.p[k]))
        return words^
