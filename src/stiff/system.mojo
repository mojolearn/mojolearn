# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EQUATION OF A SPREAD INTEGRATION AND ITS LINEAR SYSTEMS (lane S11): M y' = F(t, y), F = sign (L y + f(t, y)), over B states of n
components on the column, and the solves with a M - b J and with the complex a M - b J + i c M that an implicit step makes.

WHAT IS HELD: vectors of m = B n words, and with a matrix in hand words of the order of its entries. No n x n array is made by any route.

TWO WAYS TO SOLVE.
  A factorization (`solver` SOLVE_SPARSE): J stands in the places of L and of f's structure, its f part found by one tangent sweep a group
  of columns that share no row (stiff/structure.mojo), and the matrix is factored by the linear algebra unit, its structure analysed once for
  the whole integration. The B states are B diagonal blocks of one matrix, so they share that analysis.
  A Krylov iteration (spectral/krylov.mojo, krylov_short.mojo): the matrix is its product, and J v = L v + (df/dy) v is the tangent of f's
  program at the linearization point, exact, not a difference quotient. Its preconditioner: none, the matrix' diagonal, an incomplete
  factorization of it (both read the places), or the caller's operator.

THE KRYLOV ITERATION'S BOUND. Newton stops where its correction's scaled norm (the root mean square of x / scale, the largest of the
states') is under newton_tol, which is itself the part of the step's error test that may be left unsolved. The iteration runs on S^-1 A S, S the
scale. Its residual r leaves the error A^-1 r, and of a decaying J the inverse of A = a M - b J is no larger than that of a M: with m a number
under M's eigenvalues (`unit`) the error is under |r| / m. So the residual may be STIFF_KRYLOV_PART m newton_tol sqrt(n) in the 2-norm of all
the states together, which bounds each of them alone: an error under that part of Newton's bound a correction (P. N. Brown, A. C. Hindmarsh, SIAM J.
Numer. Anal. 23 (1986) 610: 0.05). A residual below float32's own floor, 1e-6 of the right side, is not asked for. An iteration that ends above
its bound hands over what it has: Newton's test of its own rate judges that, as it judges an old Jacobian. 'cg' needs the matrix itself,
symmetric: it runs unscaled, its bound times the smallest atol.

THE WORD W (lane S10c): float32, or float64 in 64 bits. Of a float64 run every vector, product, tangent, place's number and norm is float64, and a
factorization's two ends are. A Krylov iteration's own basis stays float32, in both: it is asked for a correction of the scaled system, whose numbers
are of the size of 1, its products are made in float64 and rounded once, and it ends at a part of 1e-6 of its right side, which float32 holds. What
it leaves over is in the next residual, which is float64's: of Newton's iteration, whose next correction takes it, and of a system whose solution is
itself the answer (`solve`, `exact`) by correcting it in the same way, iterative refinement (E. Carson, N. J. Higham, SIAM J. Sci. Comput. 40 (2018)
A817, GMRES in a lower precision than the residual). 'cg' has no scaled system, and its right side may be of any size a float64 holds: one that the
solver finds out of float32's range (lane w1472a; spectral/krylov.mojo THE SCALE) is taken times a power of two in float64 before it is narrowed.

STATES AND THEIR DERIVATIVES (`slopes`; integrate.forward_sensitivity): the first `points` vectors are the states y and the next ones dy/dp_k, all
the states' a derivative, whose equation is M S' = J S + dF/dp. Newton's matrix is then the block diagonal one of the states' own matrices, as
simultaneous correctors have it (T. Maly, L. R. Petzold, Appl. Numer. Math. 20 (1996) 57): one factorization, or one preconditioner, for all.
Of the transposed system the vectors are the adjoints of the states and of their derivatives (stiff/adjoint.mojo).

A transposed system (`turned`, the adjoint's, float32): every matrix and product is the transpose, J taken at the state the forward run had at that
time (stiff/path.mojo), and f's product is its program's pullback.

State: none; the value owns the run's column and its memory."""
from core.d64_words import dto_f32
from core.member_dtypes import MEMBER_F32
from core.sparse_admit import SPARSE_LAYOUT_BIT
from core.width_words import ueq, ugt, ule, ult, upos_inf
from operators.words import ON_MATRIX, OperatorView, operator_as_matrix
from pkpd.width_steps import oa, oint, om, omax, omin, onum, oq, os, osqrt
from spectral.krylov import (
    KB_X, KrylovAsk, KrylovCsr, KrylovMatrices, KrylovOps, KrylovWords, OF_A, OF_M, PRE_MATRIX, PRE_NONE, gmres_sizes, gmres_solve,
)
from spectral.krylov_short import SHORT_BICGSTAB, SHORT_CG, short_sizes, short_solve
from core.stiff_ask import (
    SOLVE_BICGSTAB, SOLVE_CG, SOLVE_GMRES, SOLVE_SPARSE, STIFF_PRE_GIVEN, STIFF_PRE_ILU, STIFF_PRE_JACOBI, STIFF_PRE_NONE, StiffAsk,
    StiffMatrix, stiff_word,
)
from stiff.cells import (
    AddedOf, CopiedOf, DiagonalSolve, Diagonals, FilledOf, JacobianGathered, JacobianLinear, LargestBits, Moved, Narrowed, NormFold, NormPart, STIFF_RUN,
    Scaled, Stretched, SystemRow, TangentsGained, Times, Widened, Zero, ZeroOf, stiff_runs,
)
from stiff.column import StiffArgs, StiffArgsOf, StiffColumn, StiffWords, word_bytes
from stiff.factor import StiffOperator, given_words, matrix_words
from stiff.given import stiff_matrix, stiff_matrix_of, stiff_matrix_wide
from stiff.iteration_matrix import StiffFactor
from stiff.path import StiffPathOf
from stiff.program import StiffProgram, program_pointwise
from stiff.structure import (
    StiffCsr, StiffLayout, stiff_groups, stiff_identity, stiff_laid, stiff_least_mass, stiff_places, stiff_turning, stiff_union,
)
from usermodel.arith import word_int
from usermodel.words import UH_SLOTS

#: the part of Newton's bound an iteration's residual may have (module note)
comptime STIFF_KRYLOV_PART = 0.05
comptime STIFF_KRYLOV_LEAST = Float32(1e-6)
#: the basis of a GMRES cycle, and its cycles: the basis is the iteration's memory, in vectors. A preconditioned matrix that is not solved
#: in 120 products is one whose step is better halved
comptime _RESTART = 30
comptime _CYCLES = 4
comptime _MOST_ITERATIONS = 120
#: the corrections of a float64 answer: each leaves a part of about 1e-6 of the one before, times the system's own condition
comptime _CORRECTIONS = 8
#: words the tangents of one sweep of groups may take (1 GiB of float32); more groups go a sweep after another
comptime _SWEEP_WORDS = 268435456
comptime _WHERE = "mojolearn.integrate.solve_ivp"


def matrix_of[W: DType = DType.float32](a: StiffMatrix, n: Int, what: String) raises -> StiffCsr:
    """An argument's entries; a linear operator has them where it is a matrix and no more. W uint64: with its float64 numbers."""
    comptime WIDE = W == DType.uint64
    if not a.acting():
        comptime if WIDE:
            return stiff_matrix_wide(a.address, a.dtype, n, String("integrate.solve_ivp: ") + what)
        else:
            return stiff_matrix(a.address, a.dtype, n, String("integrate.solve_ivp: ") + what)
    var words = given_words(a, n, what, WIDE)
    var view = OperatorView(Int(words.unsafe_ptr()), len(words))
    if view.kind() != ON_MATRIX:
        raise Error("ValueError: " + String(_WHERE) + ": " + what + " is a linear operator, whose entries a factorization and the "
                    + "preconditioners 'jacobi' and 'ilu' need; give it as a matrix, or linear_solver='gmres' with preconditioner=None or M")
    comptime if WIDE:
        var made = stiff_matrix_of(view)
        _ = len(words)  # read through its address above
        return made^
    else:
        var desc = List[Int64]()
        _ = operator_as_matrix(view, desc)
        var made = stiff_matrix(Int(desc.unsafe_ptr()), MEMBER_F32 | SPARSE_LAYOUT_BIT, n, String("integrate.solve_ivp: ") + what)
        _ = len(desc)  # read through their addresses above
        _ = len(words)
        return made^


struct StiffSystem[DEVICE: Bool, W: DType = DType.float32](Movable):
    comptime BYTES = word_bytes[Self.W]()
    comptime Args = StiffArgsOf[Self.W]

    var col: StiffColumn[Self.DEVICE]
    var n: Int
    var B: Int
    var m: Int
    var slopes: Int  # the vectors behind the first `points` are the derivatives of those states, so many each (0: each vector is a state)
    var points: Int  # the states a Jacobian is taken at: B, or those whose derivatives the others are
    var t0: Scalar[Self.W]
    var sign: Scalar[Self.W]
    var turned: Bool
    var path: StiffPathOf[Self.W]  # a transposed system's states
    var fun: List[StiffProgram[Self.DEVICE, Self.W]]  # none or one of each
    var beside: List[StiffProgram[Self.DEVICE, Self.W]]
    var pull: List[StiffProgram[Self.DEVICE, Self.W]]
    var linear: List[StiffOperator[Self.DEVICE, Self.W]]
    var mass: List[StiffOperator[Self.DEVICE, Self.W]]
    var given: List[StiffOperator[Self.DEVICE, DType.float32]]  # (the iteration's own word)
    # the matrices' places (`assembled`)
    var assembled: Bool
    var holds_mass: Bool  # M's entries are known
    var places: StiffCsr  # the union
    var mass_places: StiffCsr
    var own: Int
    var linear_laid: Int  # addresses on the column: L's and M's numbers in the union's places, and J's (own a state)
    var mass_laid: Int
    var jacobian: Int
    var at_row: Int
    var at_group: Int
    var group_of: Int
    var groups: Int
    var sweep: Int
    var diagonal_at: Int
    var diagonals: Int
    var factors: List[StiffFactor[Self.DEVICE]]  # by slot, made when first asked for; `slot_factor` names a slot's
    var slot_factor: List[Int]
    var mass_slot: Int  # M's own matrix, made when a solve with it is first asked for and kept
    var mass_ready: Bool
    # a slot's matrix: a M - b J, c M
    var coefs: List[Scalar[Self.W]]
    var doubles: List[Bool]
    var starts: List[Bool]  # J counts at the algebraic variables alone (stiff/start.mojo THE SYSTEM OF A START)
    var algebraic: Int  # empty rows of M
    var mask: Int  # the address of n words, 1 at the variables without a derivative (0: there is none)
    var masks: List[Float32]  # the same words on the host; none where there is none
    var masked: Int  # m words: a vector's numbers at the algebraic variables alone
    var unit: Scalar[Self.W]  # a number under M's eigenvalues (module note)
    var turning: Scalar[Self.W]  # a bound of the imaginary parts of M^-1 L's eigenvalues, for an exponential method (0: none is known to be there)
    var solver: Int
    var pre: Int
    # words of the run
    var atol: Int
    var atol_least: Scalar[Self.W]
    var rtol: Scalar[Self.W]
    var sums: Int
    var norms: Int
    var mv: Int  # two products and two scaled vectors, 2 m each where a system is complex
    var jv: Int
    var sv: Int
    var bv: Int
    var ones: Int
    # of a float64 run's iteration (module note THE WORD): three vectors of its words, and three of float32, as long as `mv`
    var total: Int
    var ahead: Int
    var rest: Int
    var near: Int
    var wide: Int
    var state: Int  # a transposed system's state at a time, and at the linearization
    var point: Int
    var lin_time: Scalar[Self.W]
    var begun: Int  # `start_room`
    # counts
    var nfev: Int
    var njev: Int
    var nlu: Int

    def __init__(out self, ask: StiffAsk, slots: Int, complex: Bool, stages: Int, turned: Bool, var path: StiffPathOf[Self.W], explicit: Bool) raises:
        """`slots`: the matrices a method keeps at once, beside which M has a slot of its own; `complex`: one of them is; `stages`: the states of one
        evaluation of F, in B; `explicit`: g is the method's (else a part of F)."""
        var one = oint[Self.W](1)
        self.col = StiffColumn[Self.DEVICE]()
        self.n = ask.n
        self.B = ask.B
        self.m = ask.n * ask.B
        self.slopes = ask.slopes
        self.points = ask.points
        self.t0 = stiff_word[Self.W](ask.t0)
        self.sign = ask.sign[Self.W]()
        self.turned = turned
        self.path = path^
        self.fun = List[StiffProgram[Self.DEVICE, Self.W]]()
        self.beside = List[StiffProgram[Self.DEVICE, Self.W]]()
        self.pull = List[StiffProgram[Self.DEVICE, Self.W]]()
        self.linear = List[StiffOperator[Self.DEVICE, Self.W]]()
        self.mass = List[StiffOperator[Self.DEVICE, Self.W]]()
        self.given = List[StiffOperator[Self.DEVICE, DType.float32]]()
        self.solver = ask.solver
        self.pre = ask.pre
        self.assembled = ask.solver == SOLVE_SPARSE or ask.pre == STIFF_PRE_JACOBI or ask.pre == STIFF_PRE_ILU
        self.holds_mass = False
        self.places = StiffCsr(1)
        self.mass_places = StiffCsr(1)
        self.own = 0
        self.linear_laid = 0
        self.mass_laid = 0
        self.jacobian = 0
        self.at_row = 0
        self.at_group = 0
        self.group_of = 0
        self.groups = 0
        self.sweep = 0
        self.diagonal_at = 0
        self.diagonals = 0
        self.factors = List[StiffFactor[Self.DEVICE]]()
        self.mass_slot = slots
        self.mass_ready = False
        self.slot_factor = List[Int](length=slots + 1, fill=-1)
        self.coefs = List[Scalar[Self.W]](length=3 * (slots + 1), fill=oint[Self.W](0))
        self.doubles = List[Bool](length=slots + 1, fill=False)
        self.starts = List[Bool](length=slots + 1, fill=False)
        self.algebraic = 0
        self.mask = 0
        self.masks = List[Float32]()
        self.masked = 0
        self.unit = one
        self.turning = oint[Self.W](0)
        self.rtol = stiff_word[Self.W](ask.rtol)
        var tolerances = ask.words[Self.W](ask.atol)
        self.atol_least = upos_inf[Self.W]()
        for i in range(ask.n):  # admission: the smallest atol
            self.atol_least = omin(self.atol_least, tolerances[i])
        self.nfev = 0
        self.njev = 0
        self.nlu = 0
        self.lin_time = oint[Self.W](0)
        self.begun = 0
        self.wide = 2 * self.m if complex else self.m
        var vectors = 2 * self.B if complex else self.B
        self.atol = self.col.put[Self.W](tolerances)
        var most = max(stages, 2) * self.B
        self.sums = self.col.room[Self.W](most * stiff_runs(self.n))
        self.norms = self.col.room[Self.W](most)
        self.mv = self.col.room[Self.W](max(self.wide, stages * self.m))
        self.jv = self.col.room[Self.W](self.wide)
        self.sv = self.col.room[Self.W](self.wide)
        self.bv = self.col.room[Self.W](self.wide)
        self.ones = 0
        self.total = 0
        self.ahead = 0
        self.rest = 0
        self.near = 0
        var mixed = Self.W == DType.uint64 and ask.solver != SOLVE_SPARSE
        if ask.solver == SOLVE_CG or mixed:
            self.ones = self.col.room[Self.W](self.m)
            self.col.word_cells[FilledOf[Self.W]](self.m, 1, Self.Args(s0=one), StiffWords(a=self.ones))
        if mixed:
            self.total = self.col.room[Self.W](self.wide)
            self.ahead = self.col.room[Self.W](self.wide)
            self.rest = self.col.room[Self.W](self.wide)
            self.near = self.col.rent(3 * self.wide)
        self.state = self.col.room[Self.W](self.m) if turned else 0
        self.point = self.col.room[Self.W](self.m) if turned else 0

        # L and M: their products, and their entries where a matrix is made of them
        var l = StiffCsr(self.n)
        var mass = stiff_identity(self.n) if self.assembled else StiffCsr(1)
        if ask.linear.given():
            var words: List[UInt32]
            if self.assembled or not ask.linear.acting():
                l = matrix_of[Self.W](ask.linear, self.n, String("linear"))
                words = matrix_words(l)
            else:
                words = given_words(ask.linear, self.n, String("linear"), Self.W == DType.uint64)
            self.linear.append(StiffOperator[Self.DEVICE, Self.W](self.col, words^, turned, max(stages * self.B, vectors), String("linear")))
        if ask.mass.given():
            var words: List[UInt32]
            if self.assembled or not ask.mass.acting():
                mass = matrix_of[Self.W](ask.mass, self.n, String("mass"))
                self.holds_mass = True
                self._algebraic(mass)
                self.unit = stiff_word[Self.W](stiff_least_mass(mass))
                words = matrix_words(mass)
            else:
                words = given_words(ask.mass, self.n, String("mass"), Self.W == DType.uint64)
            self.mass.append(StiffOperator[Self.DEVICE, Self.W](self.col, words^, turned, max(stages * self.B, vectors), String("mass")))
            if not self.holds_mass:  # (an operator's entries are not seen: an eighth of its size along the constant vector, as an element matrix')
                self.col.word_cells[FilledOf[Self.W]](self.m, 1, Self.Args(s0=one), StiffWords(a=self.sv))
                var moved = self.mass_of(self.sv, self.B, self.mv)
                self.col.word_cells[FilledOf[Self.W]](self.m, 1, Self.Args(s0=one), StiffWords(a=self.bv))
                var size = self.norm(moved, self.bv, onum[Self.W, 0.125]())
                self.unit = size if ugt(size, oint[Self.W](0)) and ult(size, upos_inf[Self.W]()) else one
        if complex and explicit:  # (an exponential method's: Radau's systems are complex too, and g is a part of its F)
            if self.assembled or not ask.linear.acting():
                self.turning = oq(stiff_word[Self.W](stiff_turning(l)), self.unit)
        if ask.pre == STIFF_PRE_GIVEN:
            self.given.append(StiffOperator[Self.DEVICE, DType.float32](self.col, given_words(ask.given, self.n, String("M"), False), turned, vectors,
                                                                        String("M")))

        # f's program: how many tangents at once its Jacobian's places ask for
        var tangents = ask.slopes * self.points if ask.solver == SOLVE_SPARSE else vectors
        if turned:  # (its products are pullbacks, and the derivatives' tangents those of the pullback's own program)
            tangents = 0
        var seconds = ask.slopes * self.points if turned else 0
        var f = StiffCsr(self.n)
        var group = List[Int32]()
        var both = len(ask.beside) > 0 and not explicit  # (g is a part of F)
        var whole = len(ask.fun) > 0 or both
        if whole and self.assembled:
            var slots_each = word_int(ask.fun[UH_SLOTS]) if len(ask.fun) > 0 else 0
            if both:
                slots_each = max(slots_each, word_int(ask.beside[UH_SLOTS]))
            if ((len(ask.fun) == 0 or program_pointwise(ask.fun, self.n)) and (not both or program_pointwise(ask.beside, self.n))):
                f = stiff_identity(self.n)
                group = List[Int32](length=self.n, fill=Int32(0))
                self.groups = 1
            elif ask.structure.given():
                f = matrix_of(ask.structure, self.n, String("jac_sparsity"))
                group = stiff_groups(f, self.groups)
            else:
                raise Error("ValueError: " + String(_WHERE) + ": this linear_solver and preconditioner place the Jacobian's entries, and the "
                            + "program of fun does not show where they stand: give jac_sparsity, or linear_solver='gmres' with "
                            + "preconditioner=None or M")
            self.sweep = max(1, min(self.groups, _SWEEP_WORDS * 4 // Self.BYTES // max(self.points * slots_each, 1)))
            tangents = max(tangents, self.sweep * self.points)
        var args = ask.args
        if ask.nargs > 0 and not ask.args_there:
            args = self.col.room[Self.W](ask.nargs)
            self.col.take[Self.W](ask.args, False, ask.nargs, args)
        if len(ask.fun) > 0:
            self.fun.append(StiffProgram[Self.DEVICE, Self.W](self.col, ask.plan[Self.W](False), args, ask.nargs, self.n, self.points, stages * self.points,
                                                              tangents))
        if both:
            self.fun.append(StiffProgram[Self.DEVICE, Self.W](self.col, ask.plan[Self.W](True), args, ask.nargs, self.n, self.points, stages * self.points,
                                                              tangents))
        elif len(ask.beside) > 0:
            self.beside.append(StiffProgram[Self.DEVICE, Self.W](self.col, ask.plan[Self.W](True), args, ask.nargs, self.n, self.B, self.B, 0))
        comptime if Self.W == DType.float32:
            if turned and len(ask.fun) > 0:
                self.pull.append(StiffProgram[Self.DEVICE, Self.W](self.col, rebind[List[Scalar[Self.W]]](ask.pull), args, ask.nargs, self.n,
                                                                   self.points, self.B, seconds, True))
            if turned and both:
                self.pull.append(StiffProgram[Self.DEVICE, Self.W](self.col, rebind[List[Scalar[Self.W]]](ask.pull_beside), args, ask.nargs, self.n,
                                                                   self.points, self.B, seconds, True))
        if ask.slopes > 0 and ask.of_args:
            for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
                self.fun[i].seeds = self.n if ask.of_y0 else 0
            for i in range(len(self.pull)):  # small-loop(f's, and g's)
                self.pull[i].seeds = self.n if ask.of_y0 else 0
        if not self.assembled:
            self.col.wait()
            return

        # the union's places, and what stands in them
        self.places = stiff_union(stiff_union(l, mass), f)  # (f has no entry where no program is part of F)
        self.own = self.places.nnz()
        self.linear_laid = self.col.put[Self.W](stiff_laid[Self.W](self.places, l)) if ask.linear.given() else 0
        self.mass_laid = self.col.put[Self.W](stiff_laid[Self.W](self.places, mass))
        self.mass_places = mass^
        self.jacobian = self.col.room[Self.W](self.points * self.own, True)
        if whole:
            var found = stiff_places(self.places, f)
            var row_of = List[Int32](length=max(self.own, 1), fill=Int32(0))
            for r in range(self.n):  # small-loop(one pass over the entries' rows, once an integration)
                for e in range(Int(self.places.ptr[r]), Int(self.places.ptr[r + 1])):
                    row_of[e] = Int32(r)
                    found[e] = group[Int(self.places.idx[e])] if found[e] >= 0 else Int32(-1)
            self.at_row = self.col.put_ints(row_of)
            self.at_group = self.col.put_ints(found)
            self.group_of = self.col.put_ints(group)
        if ask.pre == STIFF_PRE_JACOBI:
            self.diagonal_at = self.col.put_ints(self._diagonal_places())
            self.diagonals = self.col.room[Self.W](2 * self.m)
        self.col.wait()

    def _algebraic(mut self, mass: StiffCsr) raises:
        """The rows of M without a nonzero entry: the algebraic equations of a differential-algebraic system, and the columns without one: its
        algebraic variables. A transposed system's variables are the equations: its mask is the rows'."""
        var known = List[Int32](length=mass.n, fill=Int32(0))  # 1: the variable has a derivative in some equation
        var mask = List[Float32](length=mass.n, fill=Float32(0))
        for r in range(mass.n):  # admission: M's rows
            var empty = True
            for e in range(Int(mass.ptr[r]), Int(mass.ptr[r + 1])):
                if mass.number(e) != 0.0:
                    empty = False
                    known[Int(mass.idx[e])] = Int32(1)
            if empty:
                self.algebraic += 1
                mask[r] = Float32(1)
        var free = 0
        for r in range(mass.n):  # admission: M's columns
            free += 1 if known[r] == Int32(0) else 0
            if not self.turned:
                mask[r] = Float32(1) if known[r] == Int32(0) else Float32(0)
        if free != self.algebraic:
            raise Error("ValueError: " + String(_WHERE) + ": mass has " + String(self.algebraic) + " empty rows and " + String(free)
                        + " empty columns; the algebraic equations of a system M dy/dt = f(t, y) are as many as the variables without a "
                        + "derivative")
        if free > 0:
            var words = List[Scalar[Self.W]](capacity=mass.n)
            for r in range(mass.n):  # admission: the same as words of the run
                words.append(oint[Self.W](1 if mask[r] != Float32(0) else 0))
            self.mask = self.col.put[Self.W](words)
            self.masks = mask^
            self.masked = self.col.room[Self.W](self.m)

    def _diagonal_places(self) -> List[Int32]:
        var at = List[Int32](length=self.n, fill=Int32(-1))
        for r in range(self.n):  # small-loop(one pass over the entries, once an integration)
            for e in range(Int(self.places.ptr[r]), Int(self.places.ptr[r + 1])):
                if Int(self.places.idx[e]) == r:
                    at[r] = Int32(e)
        return at^

    def start_room(mut self) raises -> Int:
        """Four vectors that a start uses (stiff/start.mojo): one rent an integration, however often an adjoint begins again."""
        if self.begun == 0:
            self.begun = self.col.room[Self.W](4 * self.m)
        return self.begun

    def close(mut self) raises:
        """Every launch has ended; the factors go before the column's words."""
        self.col.wait()
        self.factors.clear()
        self.col.close()

    def _signed(mut self, count: Int, dst: Int) raises:
        """dst, `count` numbers, turned where the integration runs back."""
        if ult(self.sign, oint[Self.W](0)):
            self.col.word_cells[CopiedOf[Self.W]](count, 1, Self.Args(s0=oint[Self.W](-1)), StiffWords(a=dst, b=dst))

    def _zero(mut self, count: Int, dst: Int) raises:
        self.col.word_cells[ZeroOf[Self.W]](count, 1, Self.Args(), StiffWords(a=dst))

    # ---------------------------------------------------------------- the equation

    @always_inline
    def clock(self, tl: Scalar[Self.W]) -> Scalar[Self.W]:
        """f's time at tl."""
        return oa(self.t0, om(self.sign, tl))

    def slope(mut self, tl: List[Scalar[Self.W]], y: Int, dst: Int) raises:
        """dst = F at the len(tl) times, B states each, one after another (a transposed system: one time)."""
        var k = self.B * len(tl)
        var wide = self.m * len(tl)
        self.nfev += len(tl)
        if self.turned:
            var t = os(self.path.end, tl[0])
            self.path.state_at(self.col, t, self.state)
            self._turned_product(t, self.state, y, dst, self.slopes > 0)
            return
        var one = oint[Self.W](1)
        var none = oint[Self.W](0)
        var held = len(self.linear) > 0
        if held:
            self.linear[0].apply(k, y, dst)
            self._signed(wide, dst)
        if len(self.fun) > 0:
            var times = List[Scalar[Self.W]](capacity=len(tl))
            for s in range(len(tl)):  # small-loop(the stages)
                times.append(self.clock(tl[s]))
            var table = self.col.table[Self.W](times)
            for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
                if self.slopes > 0:  # (dS/dt = J S + df/dargs, at the states the first vectors hold: one evaluation, its tangents beside it)
                    self.fun[i].evaluate(self.col, table, self.points, y, self.points)
                    var behind = Self.BYTES * self.points * self.n
                    if held or i > 0:
                        self.fun[i].answer[True](self.col, self.points, self.sign, one, dst)
                        self.fun[i].push[True](self.col, y + behind, self.slopes * self.points, self.sign, one, dst + behind, True)
                    else:
                        self.fun[i].answer[False](self.col, self.points, self.sign, none, dst)
                        self.fun[i].push[False](self.col, y + behind, self.slopes * self.points, self.sign, none, dst + behind, True)
                    continue
                self.fun[i].evaluate(self.col, table, self.B, y, k)
                if held or i > 0:
                    self.fun[i].answer[True](self.col, k, self.sign, one, dst)
                else:
                    self.fun[i].answer[False](self.col, k, self.sign, none, dst)
        elif not held:
            self._zero(wide, dst)

    def explicit(mut self, tl: Scalar[Self.W], y: Int, dst: Int) raises:
        """dst = sign g(t, y), or 0 without g."""
        if len(self.beside) == 0:
            self._zero(self.m, dst)
            return
        self.nfev += 1
        var table = self.col.table[Self.W]([self.clock(tl)])
        self.beside[0].evaluate(self.col, table, self.B, y, self.B)
        self.beside[0].answer[False](self.col, self.B, self.sign, oint[Self.W](0), dst)

    def _turned_product(mut self, tl: Scalar[Self.W], state: Int, v: Int, dst: Int, seconds: Bool) raises:
        """dst = sign (L + df/dy)^T v for the B vectors v, each at the state of vector (its number mod `points`), at the forward time tl.
        `seconds`: the states' own vectors also gain sign sum_j d/dy [v_j . (dF/dy S_j + dF/dp_j)], v_j the vector of derivative j and S_j that
        derivative in `state`: the slope of v_j's pullback along S_j, for second derivatives commute. Of a gradient, which is float32's."""
        comptime if Self.W != DType.float32:
            raise Error("RuntimeError: mojolearn core: a transposed system of a float64 integration")
        else:
            var held = len(self.linear) > 0
            if held:
                self.linear[0].apply(self.B, v, dst)
                self._signed(self.m, dst)
            if len(self.pull) > 0:
                var table = self.col.table[Self.W]([self.clock(tl)])
                for i in range(len(self.pull)):  # small-loop(f's, and g's)
                    self.pull[i].evaluate(self.col, table, self.B, state, self.B, False, v, self.points)
                    if held or i > 0:
                        self.pull[i].answer[True](self.col, self.B, self.sign, oint[Self.W](1), dst)
                    else:
                        self.pull[i].answer[False](self.col, self.B, self.sign, oint[Self.W](0), dst)
                    if seconds:
                        self.pull[i].second(self.col, state + Self.BYTES * self.points * self.n, self.slopes * self.points)
                        self.col.cells[TangentsGained](
                            self.points * self.n, 2 * self.slopes,
                            StiffArgs(n=self.n, i0=self.pull[i].slots, i1=self.pull[i].out, i2=0, i3=self.slopes, i4=self.points,
                                      s0=rebind[Float32](self.sign)),
                            StiffWords(a=dst, c=self.pull[i].tangents))
            elif not held:
                self._zero(self.m, dst)

    def mass_of(mut self, v: Int, k: Int, room: Int) raises -> Int:
        """M v for k vectors: where it stands, `room`, or v itself where M is the identity."""
        if len(self.mass) == 0:
            return v
        self.mass[0].apply(k, v, room)
        return room

    # ---------------------------------------------------------------- the Jacobian

    def linearize(mut self, tl: Scalar[Self.W], y: Int) raises:
        """J is the one at (tl, y) from here on (a transposed system: at the forward state there)."""
        self.njev += 1
        var t = tl
        var at = y
        if self.turned:
            t = os(self.path.end, tl)
            self.path.state_at(self.col, t, self.point)
            at = self.point
        self.lin_time = t
        if len(self.fun) > 0 and self.fun[0].most_tangents > 0:
            var table = self.col.table[Self.W]([self.clock(t)])
            for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
                self.fun[i].evaluate(self.col, table, self.points, at, self.points, True)
        if not self.assembled:
            return
        var entries = self.points * self.own
        if self.linear_laid != 0:
            self.col.word_cells[JacobianLinear[Self.W]](entries, 1, Self.Args(n=self.own, s0=self.sign),
                                                        StiffWords(a=self.jacobian, b=self.linear_laid))
        else:
            self._zero(entries, self.jacobian)
        var first = 0
        while first < self.groups:  # driver-loop: over the sweeps of the columns' groups
            var count = min(self.sweep, self.groups - first)
            for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
                self.fun[i].push_groups(self.col, self.group_of, first, count)
                var g = Self.Args(n=self.own, i0=self.fun[i].slots, i1=self.fun[i].out, i2=first, i3=count, i4=self.points, s0=self.sign)
                self.col.word_cells[JacobianGathered[Self.W]](entries, 4, g,
                                                              StiffWords(a=self.jacobian, c=self.fun[i].tangents, p=self.at_row, q=self.at_group))
            first += count
        if self.pre == STIFF_PRE_JACOBI:
            self.col.word_cells[Diagonals[Self.W]](self.m, 2, Self.Args(n=self.n, i0=self.m, i1=self.own, i2=self.points),
                                                   StiffWords(a=self.diagonals, b=self.jacobian, c=self.mass_laid, p=self.diagonal_at))

    def product(mut self, v: Int, k: Int, dst: Int) raises:
        """dst = J v for k vectors (v mod `points`' state; of a transposed system all B)."""
        if self.turned:
            self._turned_product(self.lin_time, self.point, v, dst, False)
            return
        var held = len(self.linear) > 0
        if held:
            self.linear[0].apply(k, v, dst)
            self._signed(k * self.n, dst)
        for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
            if held or i > 0:
                self.fun[i].push[True](self.col, v, k, self.sign, oint[Self.W](1), dst)
            else:
                self.fun[i].push[False](self.col, v, k, self.sign, oint[Self.W](0), dst)
        if len(self.fun) == 0 and not held:
            self._zero(k * self.n, dst)

    def matrix(mut self, slot: Int, a: Scalar[Self.W], b: Scalar[Self.W], c: Scalar[Self.W], complex: Bool, start: Bool = False) raises -> Bool:
        """Slot `slot` is a M - b J, or complex with i c M beside it, J the last `linearize`'s. False: it is singular. A Krylov iteration only
        takes the numbers, and an 'ilu' one factors. `start`: J in the algebraic variables' columns alone."""
        self.nlu += 1
        self.starts[slot] = start
        self.coefs[3 * slot] = a
        self.coefs[3 * slot + 1] = b
        self.coefs[3 * slot + 2] = c
        self.doubles[slot] = complex
        if self.solver != SOLVE_SPARSE and self.pre != STIFF_PRE_ILU:
            return True
        if self.slot_factor[slot] < 0:
            var none = List[Int32]()
            var incomplete = self.solver != SOLVE_SPARSE
            var like = -1  # a slot of this structure, real or complex, that has factored: the analysis is made once an integration
            for k in range(len(self.slot_factor)):  # small-loop(the slots)
                if self.slot_factor[k] >= 0 and self.doubles[k] == complex:
                    like = self.slot_factor[k]
            self.slot_factor[slot] = len(self.factors)
            if like >= 0:
                var beside = StiffFactor[Self.DEVICE](like=self.factors[like])
                self.factors.append(beside^)
            elif self.turned:
                var numbers = List[Int32]()
                var turned = self.places.turned_places(numbers)
                var layout = StiffLayout(turned, self.mass_places.turned(), self.points, complex, numbers, self.masks)
                self.factors.append(StiffFactor[Self.DEVICE](self.col, layout, incomplete))
            else:
                var layout = StiffLayout(self.places, self.mass_places, self.points, complex, none, self.masks)
                self.factors.append(StiffFactor[Self.DEVICE](self.col, layout, incomplete))
        return self.factors[self.slot_factor[slot]].factor(self.col, self.jacobian, self.mass_laid, self.own, a, b, c, start)

    def unmade(self) -> Bool:
        """Whether `matrix` makes nothing: a new step's numbers then cost nothing, and an old matrix is never kept."""
        return self.solver != SOLVE_SPARSE and self.pre != STIFF_PRE_ILU

    def factored(mut self, slot: Int, b: Int, x: Int) raises:
        """x = the slot's factorization solved for b: once, or for states and their derivatives, whose matrices are the states', all the states' a
        derivative at a time."""
        var step = Self.BYTES * self.points * self.n
        for s in range(1 + self.slopes):  # driver-loop: over the derivatives
            self.factors[self.slot_factor[slot]].solve[Self.W](b + s * step, x + s * step)

    def times_matrix(mut self, slot: Int, scale: Int, src: Int, dst: Int) raises:
        """dst = S^-1 (the slot's matrix) S src."""
        var k = 2 * self.B if self.doubles[slot] else self.B
        var wide = k * self.n
        self.col.word_cells[Times[Self.W]](wide, 1, Self.Args(n=self.m), StiffWords(a=self.sv, b=src, c=scale))
        var massed = self.mass_of(self.sv, k, self.mv)
        var b = self.coefs[3 * slot + 1]
        if not ueq(b, oint[Self.W](0)):
            var moved = self.sv
            if self.starts[slot]:  # (never a complex system's)
                moved = self.masked
                self.col.word_cells[Times[Self.W]](wide, 1, Self.Args(n=self.n), StiffWords(a=moved, b=self.sv, c=self.mask))
            self.product(moved, k, self.jv)
            if self.starts[slot] and self.solver == SOLVE_CG:
                # (cg's matrix is symmetric: J in the algebraic rows too. What that leaves out of the other rows a second correction brings,
                # exactly: the algebraic equations do not read the slopes)
                self.col.word_cells[Times[Self.W]](wide, 1, Self.Args(n=self.n), StiffWords(a=self.jv, b=self.jv, c=self.mask))
        else:  # (M alone: 0 times words nothing wrote is no 0)
            self._zero(wide, self.jv)
        self.col.word_cells[SystemRow[Self.W]](
            wide, 6, Self.Args(n=self.m, i0=self.m if self.doubles[slot] else 0, s0=self.coefs[3 * slot], s1=b, s2=self.coefs[3 * slot + 2]),
            StiffWords(a=dst, b=massed, c=self.jv, e=scale))

    def precondition(mut self, slot: Int, scale: Int, src: Int, dst: Int) raises:
        """dst = S^-1 P S src, P near the inverse of the slot's matrix."""
        var wide = 2 * self.m if self.doubles[slot] else self.m
        if self.pre == STIFF_PRE_JACOBI:
            self.col.word_cells[DiagonalSolve[Self.W]](
                wide, 8, Self.Args(n=self.m, i0=self.m if self.doubles[slot] else 0, i1=self.m, i2=self.n if self.starts[slot] else 0,
                                   s0=self.coefs[3 * slot], s1=self.coefs[3 * slot + 1], s2=self.coefs[3 * slot + 2]),
                StiffWords(a=dst, b=src, c=self.diagonals, e=self.mask))
            return
        self.col.word_cells[Times[Self.W]](wide, 1, Self.Args(n=self.m), StiffWords(a=self.sv, b=src, c=scale))
        if self.pre == STIFF_PRE_ILU:
            self.factored(slot, self.sv, dst)
        else:
            comptime if Self.W == DType.uint64:  # (the operator's words are float32, and a preconditioner need be near alone)
                var given = self.near + 4 * self.wide
                var found = given + 4 * self.wide
                self.narrowed(wide, self.sv, given)
                self.given[0].apply(wide // self.n, given, found)
                self.widened(wide, found, dst)
            else:
                self.given[0].apply(wide // self.n, self.sv, dst)
        self.col.word_cells[Times[Self.W]](wide, 1, Self.Args(n=self.m, i0=1), StiffWords(a=dst, b=dst, c=scale))

    def narrowed(mut self, count: Int, src: Int, dst: Int) raises:
        """The float32 numbers at dst = the float64 ones at src. Of a float64 run."""
        self.col.word_cells[Narrowed](count, 1, StiffArgsOf[DType.uint64](), StiffWords(b=src, q=dst))

    def widened(mut self, count: Int, src: Int, dst: Int, scale: Int = 0) raises:
        """The float64 numbers at dst = the float32 ones at src, times the m numbers at `scale` where it is given."""
        self.col.word_cells[Widened](count, 1, StiffArgsOf[DType.uint64](n=self.m, i0=1 if scale != 0 else 0), StiffWords(a=dst, c=scale, p=src))

    def largest_bits(mut self, v: Int, count: Int) raises -> UInt64:
        """The largest of the `count` float64 numbers at v without their signs, as bits. Of a float64 run; two launches and one read."""
        var runs = stiff_runs(count)
        self.col.word_cells[LargestBits](runs, STIFF_RUN, StiffArgsOf[DType.uint64](n=count, i0=STIFF_RUN), StiffWords(a=self.sums, b=v))
        self.col.word_cells[LargestBits](1, runs, StiffArgsOf[DType.uint64](n=runs, i0=runs), StiffWords(a=self.norms, b=self.sums))
        return self.col.home[DType.uint64](self.norms, 1)[0]

    # ---------------------------------------------------------------- norms

    def scale(mut self, y: Int, other: Int, dst: Int) raises:
        """dst = atol + rtol |y|, or the larger of |y| and |other| (0: none)."""
        self.col.word_cells[Scaled[Self.W]](self.m, 2, Self.Args(n=self.n, i0=1 if other != 0 else 0, s0=self.rtol),
                                            StiffWords(a=dst, b=y, c=other, d=self.atol))

    def norm(mut self, v: Int, scale: Int, mult: Scalar[Self.W], stages: Int = 1) raises -> Scalar[Self.W]:
        """The largest over the states of the root mean square of mult v / scale, v of `stages` vectors of m words: infinity where a number is
        not finite. One read."""
        var k = stages * self.B
        self._squares(v, scale, mult, k, self.sums, self.norms)
        var found = self.col.home[Self.W](self.norms, k)
        var most = oint[Self.W](0)
        for b in range(self.B):  # driver-loop: over the states
            var total = oint[Self.W](0)
            for s in range(stages):  # small-loop(the stages)
                total = oa(total, found[s * self.B + b])
            var own = osqrt(oq(total, oint[Self.W](stages * self.n)))
            if not ult(own, upos_inf[Self.W]()):
                return upos_inf[Self.W]()
            most = omax(most, own)
        return most

    def _squares(mut self, v: Int, scale: Int, mult: Scalar[Self.W], k: Int, sums: Int, dst: Int) raises:
        """Of each of the k vectors v the sum of (mult v / scale)^2, into dst. Enqueued."""
        var runs = stiff_runs(self.n)
        self.col.word_cells[NormPart[Self.W]](k * runs, 3 * min(self.n, 1024), Self.Args(n=self.n, i0=runs, i1=self.m, s0=mult),
                                              StiffWords(a=sums, b=v, c=scale))
        self.col.word_cells[NormFold[Self.W]](k, runs, Self.Args(i0=runs), StiffWords(a=dst, b=sums))

    def largest_norm(mut self, v: Int, ones: Int, k: Int) raises -> Scalar[Self.W]:
        """The largest root mean square of the k vectors v, in one launch set and one read. Once a gradient; `ones`: m of them."""
        var sums = self.col.room[Self.W](k * stiff_runs(self.n))
        var norms = self.col.room[Self.W](k)
        self._squares(v, ones, oint[Self.W](1), k, sums, norms)
        var found = self.col.home[Self.W](norms, k)
        var most = oint[Self.W](0)
        for j in range(k):  # small-loop(a number a vector, which the one read brought)
            most = omax(most, found[j])
        return osqrt(oq(most, oint[Self.W](self.n)))


struct StiffOps[DEVICE: Bool, O: KrylovOps & Movable & Deinitable, W: DType = DType.float32](KrylovOps):
    """The ops of `inner` (none for a factorization), whose matrix OF_A is a slot of the system and OF_M its preconditioner: what a
    solver of spectral/ runs on. W: the system's word; the iteration's own is float32."""

    var sys: StiffSystem[Self.DEVICE, Self.W]
    var inner: List[Self.O]
    var slot: Int
    var scale: Int
    var far: Bool  # of a float64 run: the iteration ended because its right side is out of float32's range (`largest`)

    def __init__(out self, var sys: StiffSystem[Self.DEVICE, Self.W], var inner: List[Self.O]):
        self.sys = sys^
        self.inner = inner^
        self.slot = 0
        self.scale = 0
        self.far = False

    def solve(mut self, slot: Int, b: Int, x: Int, scale: Int, bound: Scalar[Self.W], exact: Bool = False) raises -> Bool:
        """x = (the slot's matrix)^-1 b. `scale`: the norm's (m words); `bound`: the scaled norm x is judged by, of which an iteration's
        residual may have STIFF_KRYLOV_PART (module note of this file). `exact`: x is an answer and no correction of one, which a float64 run
        corrects itself (module note THE WORD). False: no answer."""
        if self.sys.solver == SOLVE_SPARSE:
            self.sys.factored(slot, b, x)
            return True
        var wide = 2 * self.sys.m if self.sys.doubles[slot] else self.sys.m
        var plain = self.sys.solver == SOLVE_CG
        self.slot = slot
        self.scale = self.sys.ones if plain else scale
        self.sys.col.word_cells[Times[Self.W]](wide, 1, StiffArgsOf[Self.W](n=self.sys.m, i0=1), StiffWords(a=self.sys.bv, b=b, c=self.scale))
        # (n and not every state's numbers: the whole vector's 2-norm then bounds the root mean square of each state alone)
        var least = om(om(om(onum[Self.W, STIFF_KRYLOV_PART](), bound), self.sys.unit), osqrt(oint[Self.W](self.sys.n)))
        if plain:
            least = om(least, self.sys.atol_least)
        comptime if Self.W == DType.uint64:
            return self._corrected(wide, x, rebind[UInt64](least), bound, exact, scale if plain else self.sys.ones)
        else:
            if not self._iterated(wide, self.sys.bv, rebind[Float32](least)):
                return False
            self.sys.col.word_cells[Times[Self.W]](wide, 1, StiffArgsOf[Self.W](n=self.sys.m), StiffWords(a=x, b=self.inner[0].place(KB_X, 0), c=self.scale))
            return True

    def _iterated(mut self, wide: Int, right: Int, least: Float32) raises -> Bool:
        """KB_X = what the iteration gives for the float32 right side at `right`. False: float32's range was left (the step is halved, as for a
        singular matrix)."""
        self.sys.col.cells[Zero](wide, 1, StiffArgs(), StiffWords(a=self.inner[0].place(KB_X, 0)))
        var plain = self.sys.solver == SOLVE_CG
        var gmres = self.sys.solver == SOLVE_GMRES
        var ask = KrylovAsk(KrylovWords(right, Self.DEVICE), KrylovWords(0), STIFF_KRYLOV_LEAST, least, Float32(0), Float32(0), Float32(0),
                            Float32(0), _CYCLES if gmres else _MOST_ITERATIONS, min(wide, _RESTART),
                            PRE_NONE if self.sys.pre == STIFF_PRE_NONE else PRE_MATRIX, False, False, 0, False, False, False, False)
        try:
            if gmres:
                _ = gmres_solve(self, wide, ask)
            elif plain:
                _ = short_solve[SHORT_CG](self, wide, ask)
            else:
                _ = short_solve[SHORT_BICGSTAB](self, wide, ask)
        except:
            return False
        return True

    def _reached(mut self, wide: Int, b: Int, least: UInt64, x: Int, scale: Int = 0) raises -> Bool:
        """x = what the iteration gives for the float64 right side b, times the m numbers at `scale` (0: none), both float64. False: no answer.
        A b whose float32 norm the solver finds out of range (`largest`; module note THE WORD) is brought to 1 in float64 and narrowed again."""
        self.sys.narrowed(wide, b, self.sys.near)
        if self._iterated(wide, self.sys.near, dto_f32(least)):
            self.sys.widened(wide, self.inner[0].place(KB_X, 0), x, scale)
            return True
        if not self.far:
            return False
        self.far = False
        var exponent = Int(self.sys.largest_bits(wide, b) >> UInt64(52))  # (biased; 2047: a number that is none)
        if exponent == 2047:
            return False
        if exponent == 0:  # (zeros, or subnormal numbers, which are zeros to float32 by any power)
            self.sys.col.word_cells[ZeroOf[Self.W]](wide, 1, StiffArgsOf[Self.W](), StiffWords(a=x))
            return True
        # 2^k with b's largest number 2^k in [1/2, 1) (the iteration's own range: spectral/krylov_cells.mojo), and 2^-k, both normal numbers
        var up = max(2045 - exponent, 1)
        var more = rebind[Scalar[Self.W]](UInt64(up) << UInt64(52))
        var less = rebind[Scalar[Self.W]](UInt64(2046 - up) << UInt64(52))
        self.sys.col.word_cells[Stretched[Self.W]](wide, 1, StiffArgsOf[Self.W](s0=more), StiffWords(a=self.sys.sv, b=b))
        self.sys.narrowed(wide, self.sys.sv, self.sys.near)
        var bound = dto_f32(rebind[UInt64](om(rebind[Scalar[Self.W]](least), more)))
        if not self._iterated(wide, self.sys.near, bound):
            self.far = False
            return False
        self.sys.widened(wide, self.inner[0].place(KB_X, 0), x, scale)
        self.sys.col.word_cells[Stretched[Self.W]](wide, 1, StiffArgsOf[Self.W](s0=less), StiffWords(a=x, b=x))
        return True

    def _corrected(mut self, wide: Int, x: Int, least: UInt64, bound: Scalar[Self.W], exact: Bool, judged: Int) raises -> Bool:
        """`solve` of a float64 run, S^-1 b in `bv`: one iteration, or of an exact answer as many as its corrections need to fall under `bound` in the
        scaled norm, or to stop falling, which is the rounding of their residuals. `judged`: that norm's scale of a vector of the iteration's."""
        var w = StiffArgsOf[Self.W](s0=oint[Self.W](1))
        if not exact:
            return self._reached(wide, self.sys.bv, least, x, self.scale)
        var stages = wide // self.sys.m
        if not self._reached(wide, self.sys.bv, least, self.sys.total):
            return False
        var old = upos_inf[Self.W]()
        for _ in range(_CORRECTIONS):  # driver-loop: over the corrections
            self.sys.times_matrix(self.slot, self.scale, self.sys.total, self.sys.rest)
            self.sys.col.word_cells[Moved[Self.W]](wide, 2, StiffArgsOf[Self.W](s0=oint[Self.W](-1)),
                                                   StiffWords(a=self.sys.rest, b=self.sys.bv, c=self.sys.rest))
            if not self._reached(wide, self.sys.rest, least, self.sys.ahead):
                return False
            var size = self.sys.norm(self.sys.ahead, judged, oint[Self.W](1), stages)
            if not ult(size, upos_inf[Self.W]()):
                return False
            if ugt(om(oint[Self.W](2), size), old):  # (no longer less: the residual is rounding, or the iteration gains nothing on this system)
                if ugt(size, old):
                    return False
                break
            self.sys.col.word_cells[AddedOf[Self.W]](wide, 1, w, StiffWords(a=self.sys.total, b=self.sys.total, c=self.sys.ahead))
            if ule(size, bound):
                break
            old = size
        self.sys.col.word_cells[Times[Self.W]](wide, 1, StiffArgsOf[Self.W](n=self.sys.m), StiffWords(a=x, b=self.sys.total, c=self.scale))
        return True

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        self.inner[0].dot(slot, a, b, count)

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        self.inner[0].product(dst, a, b, m, n, k, op)

    def reserve(mut self, m: Int, n: Int, k: Int) raises:
        self.inner[0].reserve(m, n, k)

    def apply[OF: Int](mut self, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        comptime if OF != OF_A and OF != OF_M:
            raise Error("RuntimeError: mojolearn core: an implicit step's iteration asked for another matrix")
        else:
            var from_ = self.inner[0].place(src, src_at)
            var to = self.inner[0].place(dst, dst_at)
            comptime if Self.W == DType.uint64:  # (`ahead` and `rest` are free while an iteration runs)
                var wide = 2 * self.sys.m if self.sys.doubles[self.slot] else self.sys.m
                self.sys.widened(wide, from_, self.sys.ahead)
                comptime if OF == OF_A:
                    self.sys.times_matrix(self.slot, self.scale, self.sys.ahead, self.sys.rest)
                    self.sys.narrowed(wide, self.sys.rest, to)
                else:  # (into `jv`, a product's own scratch: a start applies M before its norm is read, and `rest` may be its b)
                    self.sys.precondition(self.slot, self.scale, self.sys.ahead, self.sys.jv)
                    self.sys.narrowed(wide, self.sys.jv, to)
            elif OF == OF_A:
                self.sys.times_matrix(self.slot, self.scale, from_, to)
            else:
                self.sys.precondition(self.slot, self.scale, from_, to)

    def cells[CELL: Int, S: Int, T: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int, b_at: Int) raises:
        self.inner[0].cells[CELL, S, T](dst, dst_at, count, a, a_at, b, b_at)

    def step[STEP: Int](mut self, a: Int, b: Int, j: Int) raises:
        self.inner[0].step[STEP](a, b, j)

    def hashed(mut self, dst: Int, count: Int, seed: UInt64) raises:
        self.inner[0].hashed(dst, count, seed)

    def diagonal(mut self, dst: Int) raises:
        self.inner[0].diagonal(dst)

    def read(mut self, mut words: List[Float32]) raises:
        self.inner[0].read(words)

    def said(self, mut words: List[Float32]):
        self.inner[0].said(words)

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        self.inner[0].put(dst, src, count)

    def take(mut self, dst: Int, src: KrylovWords, count: Int) raises:
        self.inner[0].take(dst, src, count)

    def give(mut self, src: Int, count: Int, dst: KrylovWords) raises:
        self.inner[0].give(src, count, dst)

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        self.inner[0].load(dst, words, count)

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        self.inner[0].fetch(src, count, dst)

    def place(self, b: Int, at: Int) -> Int:
        return self.inner[0].place(b, at)

    def largest(mut self, b: Int, count: Int) raises -> Float32:
        comptime if Self.W == DType.uint64:
            # (asked for a right side out of float32's range alone, before the first product: its float64 numbers are still there, `_reached`)
            self.far = True
            raise Error("RuntimeError: mojolearn core: a right side to be scaled before it is narrowed")
        else:
            return self.inner[0].largest(b, count)

    def ldexp(mut self, b: Int, count: Int, k: Int) raises:
        self.inner[0].ldexp(b, count, k)

    def schur(mut self, n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
        self.inner[0].schur(n, h, t, z)

    def reorder(mut self, n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
        self.inner[0].reorder(n, t, z, sort, level)

    def eigen(mut self, n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
        self.inner[0].eigen(n, t, w, v)

    def ritz(mut self, src: Int, d: Int, q: Int, k: Int, largest: Bool, dst: Int, said: Int, said_at: Int, again: Bool) raises:
        self.inner[0].ritz(src, d, q, k, largest, dst, said, said_at, again)

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: KrylovWords) raises:
        self.inner[0].turned(re, im, n, k, dst)


def stiff_krylov_sizes(solver: Int, wide: Int, pre: Int) -> List[Int]:
    """The words of the iteration's buffers for systems of at most `wide` unknowns."""
    var known = PRE_NONE if pre == STIFF_PRE_NONE else PRE_MATRIX
    if solver == SOLVE_GMRES:
        return gmres_sizes(wide, min(wide, _RESTART), known)
    return short_sizes(SHORT_CG if solver == SOLVE_CG else SHORT_BICGSTAB, wide, known)


def stiff_krylov_basis(solver: Int, wide: Int) -> Int:
    """The most rows of a product with the iteration's basis."""
    return min(wide, _RESTART) + 1 if solver == SOLVE_GMRES else 0


def stiff_krylov_matrices(wide: Int, words: List[UInt32]) -> KrylovMatrices:
    """The matrix the ops size themselves by, and never read: the identity of `wide` unknowns (`words`: operator_identity's)."""
    return KrylovMatrices.of(KrylovCsr.operator(wide, wide, Int(words.unsafe_ptr()), len(words)))
