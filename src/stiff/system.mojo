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

STATES AND THEIR DERIVATIVES (`slopes`; integrate.forward_sensitivity): the first `points` vectors are the states y and the next ones dy/dp_k, all
the states' a derivative, whose equation is M S' = J S + dF/dp. Newton's matrix is then the block diagonal one of the states' own matrices, as
simultaneous correctors have it (T. Maly, L. R. Petzold, Appl. Numer. Math. 20 (1996) 57): one factorization, or one preconditioner, for all.
Of the transposed system the vectors are the adjoints of the states and of their derivatives (stiff/adjoint.mojo).

A transposed system (`turned`, the adjoint's): every matrix and product is the transpose, J taken at the state the forward run had at that
time (stiff/path.mojo), and f's product is its program's pullback.

State: none; the value owns the run's column and its memory."""
from core.member_dtypes import MEMBER_F32
from core.pinned_scalar import pk_inf, pk_m, pk_q, pk_sqrt
from core.sparse_admit import SPARSE_LAYOUT_BIT
from operators.words import OperatorView, operator_as_matrix
from spectral.krylov import (
    KB_X, KrylovAsk, KrylovCsr, KrylovMatrices, KrylovOps, KrylovWords, OF_A, OF_M, PRE_MATRIX, PRE_NONE, gmres_sizes, gmres_solve,
)
from spectral.krylov_short import SHORT_BICGSTAB, SHORT_CG, short_sizes, short_solve
from core.stiff_ask import (
    SOLVE_BICGSTAB, SOLVE_CG, SOLVE_GMRES, SOLVE_SPARSE, STIFF_PRE_GIVEN, STIFF_PRE_ILU, STIFF_PRE_JACOBI, STIFF_PRE_NONE, StiffAsk,
    StiffMatrix,
)
from stiff.cells import (
    Copied, DiagonalSolve, Diagonals, Filled, JacobianGathered, JacobianLinear, NormFold, NormPart, Scaled, SystemRow, TangentsGained, Times, Zero,
    stiff_runs,
)
from stiff.column import StiffArgs, StiffColumn, StiffWords
from stiff.factor import StiffFactor, StiffOperator, given_words, matrix_words
from stiff.path import StiffPath
from stiff.program import StiffProgram, program_pointwise
from stiff.structure import (
    StiffCsr, StiffLayout, stiff_groups, stiff_identity, stiff_laid, stiff_least_mass, stiff_matrix, stiff_places, stiff_turning, stiff_union,
)
from usermodel.arith import word_int
from usermodel.words import UH_SLOTS

#: the part of Newton's bound an iteration's residual may have (module note)
comptime STIFF_KRYLOV_PART = Float32(0.05)
comptime STIFF_KRYLOV_LEAST = Float32(1e-6)
#: the basis of a GMRES cycle, and its cycles: the basis is the iteration's memory, in vectors. A preconditioned matrix that is not solved
#: in 120 products is one whose step is better halved
comptime _RESTART = 30
comptime _CYCLES = 4
comptime _MOST_ITERATIONS = 120
#: words the tangents of one sweep of groups may take (1 GiB); more groups go a sweep after another
comptime _SWEEP_WORDS = 268435456
comptime _WHERE = "mojolearn.integrate.solve_ivp"


def matrix_of(a: StiffMatrix, n: Int, what: String) raises -> StiffCsr:
    """An argument's entries; a linear operator has them where it is a matrix and no more."""
    if not a.acting():
        return stiff_matrix(a.address, a.dtype, n, String("integrate.solve_ivp: ") + what)
    var words = given_words(a, n, what)
    var desc = List[Int64]()
    if not operator_as_matrix(OperatorView(Int(words.unsafe_ptr()), len(words)), desc):
        raise Error("ValueError: " + String(_WHERE) + ": " + what + " is a linear operator, whose entries a factorization and the "
                    + "preconditioners 'jacobi' and 'ilu' need; give it as a matrix, or linear_solver='gmres' with preconditioner=None or M")
    var made = stiff_matrix(Int(desc.unsafe_ptr()), MEMBER_F32 | SPARSE_LAYOUT_BIT, n, String("integrate.solve_ivp: ") + what)
    _ = len(desc)  # read through their addresses above
    _ = len(words)
    return made^


struct StiffSystem[DEVICE: Bool](Movable):
    var col: StiffColumn[Self.DEVICE]
    var n: Int
    var B: Int
    var m: Int
    var slopes: Int  # the vectors behind the first `points` are the derivatives of those states, so many each (0: each vector is a state)
    var points: Int  # the states a Jacobian is taken at: B, or those whose derivatives the others are
    var t0: Float32
    var sign: Float32
    var turned: Bool
    var path: StiffPath  # a transposed system's states
    var fun: List[StiffProgram[Self.DEVICE]]  # none or one of each
    var beside: List[StiffProgram[Self.DEVICE]]
    var pull: List[StiffProgram[Self.DEVICE]]
    var linear: List[StiffOperator[Self.DEVICE]]
    var mass: List[StiffOperator[Self.DEVICE]]
    var given: List[StiffOperator[Self.DEVICE]]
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
    var coefs: List[Float32]
    var doubles: List[Bool]
    var starts: List[Bool]  # J counts at the algebraic variables alone (stiff/start.mojo THE SYSTEM OF A START)
    var algebraic: Int  # empty rows of M
    var mask: Int  # the address of n words, 1 at the variables without a derivative (0: there is none)
    var masks: List[Float32]  # the same words on the host; none where there is none
    var masked: Int  # m words: a vector's numbers at the algebraic variables alone
    var unit: Float32  # a number under M's eigenvalues (module note)
    var turning: Float32  # a bound of the imaginary parts of M^-1 L's eigenvalues, for an exponential method (0: none is known to be there)
    var solver: Int
    var pre: Int
    # words of the run
    var atol: Int
    var atol_least: Float32
    var rtol: Float32
    var sums: Int
    var norms: Int
    var mv: Int  # two products and two scaled vectors, 2 m each where a system is complex
    var jv: Int
    var sv: Int
    var bv: Int
    var ones: Int
    var state: Int  # a transposed system's state at a time, and at the linearization
    var point: Int
    var lin_time: Float32
    var begun: Int  # `start_room`
    # counts
    var nfev: Int
    var njev: Int
    var nlu: Int

    def __init__(out self, ask: StiffAsk, slots: Int, complex: Bool, stages: Int, turned: Bool, var path: StiffPath, explicit: Bool) raises:
        """`slots`: the matrices a method keeps at once, beside which M has a slot of its own; `complex`: one of them is; `stages`: the states of one
        evaluation of F, in B; `explicit`: g is the method's (else a part of F)."""
        self.col = StiffColumn[Self.DEVICE]()
        self.n = ask.n
        self.B = ask.B
        self.m = ask.n * ask.B
        self.slopes = ask.slopes
        self.points = ask.points
        self.t0 = Float32(ask.t0)
        self.sign = ask.sign()
        self.turned = turned
        self.path = path^
        self.fun = List[StiffProgram[Self.DEVICE]]()
        self.beside = List[StiffProgram[Self.DEVICE]]()
        self.pull = List[StiffProgram[Self.DEVICE]]()
        self.linear = List[StiffOperator[Self.DEVICE]]()
        self.mass = List[StiffOperator[Self.DEVICE]]()
        self.given = List[StiffOperator[Self.DEVICE]]()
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
        self.coefs = List[Float32](length=3 * (slots + 1), fill=Float32(0))
        self.doubles = List[Bool](length=slots + 1, fill=False)
        self.starts = List[Bool](length=slots + 1, fill=False)
        self.algebraic = 0
        self.mask = 0
        self.masks = List[Float32]()
        self.masked = 0
        self.unit = Float32(1)
        self.turning = Float32(0)
        self.rtol = ask.rtol
        self.atol_least = pk_inf()
        for i in range(ask.n):  # admission: the smallest atol
            self.atol_least = min(self.atol_least, ask.atol[i])
        self.nfev = 0
        self.njev = 0
        self.nlu = 0
        self.lin_time = Float32(0)
        self.begun = 0
        var wide = 2 * self.m if complex else self.m
        var vectors = 2 * self.B if complex else self.B
        self.atol = self.col.put(ask.atol)
        var most = max(stages, 2) * self.B
        self.sums = self.col.rent(most * stiff_runs(self.n))
        self.norms = self.col.rent(most)
        self.mv = self.col.rent(max(wide, stages * self.m))
        self.jv = self.col.rent(wide)
        self.sv = self.col.rent(wide)
        self.bv = self.col.rent(wide)
        self.ones = 0
        if ask.solver == SOLVE_CG:
            self.ones = self.col.rent(self.m)
            self.col.cells[Filled](self.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.ones))
        self.state = self.col.rent(self.m) if turned else 0
        self.point = self.col.rent(self.m) if turned else 0

        # L and M: their products, and their entries where a matrix is made of them
        var l = StiffCsr(self.n)
        if ask.linear.given():
            var words: List[UInt32]
            if self.assembled or not ask.linear.acting():
                l = matrix_of(ask.linear, self.n, String("linear"))
                words = matrix_words(l)
            else:
                words = given_words(ask.linear, self.n, String("linear"))
            self.linear.append(StiffOperator[Self.DEVICE](self.col, words^, turned, max(stages * self.B, vectors), String("linear")))
        var mass = stiff_identity(self.n) if self.assembled else StiffCsr(1)
        if ask.mass.given():
            var words: List[UInt32]
            if self.assembled or not ask.mass.acting():
                mass = matrix_of(ask.mass, self.n, String("mass"))
                self.holds_mass = True
                self._algebraic(mass)
                self.unit = stiff_least_mass(mass)
                words = matrix_words(mass)
            else:
                words = given_words(ask.mass, self.n, String("mass"))
            self.mass.append(StiffOperator[Self.DEVICE](self.col, words^, turned, max(stages * self.B, vectors), String("mass")))
            if not self.holds_mass:  # (an operator's entries are not seen: an eighth of its size along the constant vector, as an element matrix')
                self.col.cells[Filled](self.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.sv))
                var moved = self.mass_of(self.sv, self.B, self.mv)
                self.col.cells[Filled](self.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.bv))
                var size = self.norm(moved, self.bv, Float32(0.125))
                self.unit = size if size > Float32(0) and size < pk_inf() else Float32(1)
        if complex and explicit:  # (an exponential method's: Radau's systems are complex too, and g is a part of its F)
            if self.assembled or not ask.linear.acting():
                self.turning = pk_q(stiff_turning(l), self.unit)
        if ask.pre == STIFF_PRE_GIVEN:
            self.given.append(StiffOperator[Self.DEVICE](self.col, given_words(ask.given, self.n, String("M")), turned, vectors, String("M")))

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
            self.sweep = max(1, min(self.groups, _SWEEP_WORDS // max(self.points * slots_each, 1)))
            tangents = max(tangents, self.sweep * self.points)
        var args = ask.args
        if ask.nargs > 0 and not ask.args_there:
            args = self.col.rent(ask.nargs)
            self.col.take(ask.args, False, ask.nargs, args)
        if len(ask.fun) > 0:
            self.fun.append(StiffProgram[Self.DEVICE](self.col, ask.fun, args, ask.nargs, self.n, self.points, stages * self.points, tangents))
            if turned:
                self.pull.append(StiffProgram[Self.DEVICE](self.col, ask.pull, args, ask.nargs, self.n, self.points, self.B, seconds, True))
        if both:
            self.fun.append(StiffProgram[Self.DEVICE](self.col, ask.beside, args, ask.nargs, self.n, self.points, stages * self.points, tangents))
            if turned:
                self.pull.append(StiffProgram[Self.DEVICE](self.col, ask.pull_beside, args, ask.nargs, self.n, self.points, self.B, seconds, True))
        elif len(ask.beside) > 0:
            self.beside.append(StiffProgram[Self.DEVICE](self.col, ask.beside, args, ask.nargs, self.n, self.B, self.B, 0))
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
        self.linear_laid = self.col.put(stiff_laid(self.places, l)) if ask.linear.given() else 0
        self.mass_laid = self.col.put(stiff_laid(self.places, mass))
        self.mass_places = mass^
        self.jacobian = self.col.rent(self.points * self.own, True)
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
            self.diagonals = self.col.rent(2 * self.m)
        self.col.wait()

    def _algebraic(mut self, mass: StiffCsr) raises:
        """The rows of M without a nonzero entry: the algebraic equations of a differential-algebraic system, and the columns without one: its
        algebraic variables. A transposed system's variables are the equations: its mask is the rows'."""
        var known = List[Int32](length=mass.n, fill=Int32(0))  # 1: the variable has a derivative in some equation
        var mask = List[Float32](length=mass.n, fill=Float32(0))
        for r in range(mass.n):  # admission: M's rows
            var empty = True
            for e in range(Int(mass.ptr[r]), Int(mass.ptr[r + 1])):
                if mass.val[e] != Float32(0):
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
            self.mask = self.col.put(mask)
            self.masks = mask^
            self.masked = self.col.rent(self.m)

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
            self.begun = self.col.rent(4 * self.m)
        return self.begun

    def close(mut self) raises:
        """Every launch has ended; the factors go before the column's words."""
        self.col.wait()
        self.factors.clear()
        self.col.close()

    # ---------------------------------------------------------------- the equation

    @always_inline
    def clock(self, tl: Float32) -> Float32:
        """f's time at tl."""
        return self.t0 + self.sign * tl

    def slope(mut self, tl: List[Float32], y: Int, dst: Int) raises:
        """dst = F at the len(tl) times, B states each, one after another (a transposed system: one time)."""
        var k = self.B * len(tl)
        var wide = self.m * len(tl)
        self.nfev += len(tl)
        if self.turned:
            self.path.state_at(self.col, self.path.end - tl[0], self.state)
            self._turned_product(self.path.end - tl[0], self.state, y, dst, self.slopes > 0)
            return
        var held = len(self.linear) > 0
        if held:
            self.linear[0].apply(k, y, dst)
            if self.sign < Float32(0):
                self.col.cells[Copied](wide, 1, StiffArgs(s0=Float32(-1)), StiffWords(a=dst, b=dst))
        if len(self.fun) > 0:
            var times = List[Float32](capacity=len(tl))
            for s in range(len(tl)):  # small-loop(the stages)
                times.append(self.clock(tl[s]))
            var table = self.col.table(times)
            for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
                if self.slopes > 0:  # (dS/dt = J S + df/dargs, at the states the first vectors hold: one evaluation, its tangents beside it)
                    self.fun[i].evaluate(self.col, table, self.points, y, self.points)
                    var behind = 4 * self.points * self.n
                    if held or i > 0:
                        self.fun[i].answer[True](self.col, self.points, self.sign, Float32(1), dst)
                        self.fun[i].push[True](self.col, y + behind, self.slopes * self.points, self.sign, Float32(1), dst + behind, True)
                    else:
                        self.fun[i].answer[False](self.col, self.points, self.sign, Float32(0), dst)
                        self.fun[i].push[False](self.col, y + behind, self.slopes * self.points, self.sign, Float32(0), dst + behind, True)
                    continue
                self.fun[i].evaluate(self.col, table, self.B, y, k)
                if held or i > 0:
                    self.fun[i].answer[True](self.col, k, self.sign, Float32(1), dst)
                else:
                    self.fun[i].answer[False](self.col, k, self.sign, Float32(0), dst)
        elif not held:
            self.col.cells[Zero](wide, 1, StiffArgs(), StiffWords(a=dst))

    def explicit(mut self, tl: Float32, y: Int, dst: Int) raises:
        """dst = sign g(t, y), or 0 without g."""
        if len(self.beside) == 0:
            self.col.cells[Zero](self.m, 1, StiffArgs(), StiffWords(a=dst))
            return
        self.nfev += 1
        var table = self.col.table([self.clock(tl)])
        self.beside[0].evaluate(self.col, table, self.B, y, self.B)
        self.beside[0].answer[False](self.col, self.B, self.sign, Float32(0), dst)

    def _turned_product(mut self, tl: Float32, state: Int, v: Int, dst: Int, seconds: Bool) raises:
        """dst = sign (L + df/dy)^T v for the B vectors v, each at the state of vector (its number mod `points`), at the forward time tl.
        `seconds`: the states' own vectors also gain sign sum_j d/dy [v_j . (dF/dy S_j + dF/dp_j)], v_j the vector of derivative j and S_j that
        derivative in `state`: the slope of v_j's pullback along S_j, for second derivatives commute."""
        var held = len(self.linear) > 0
        if held:
            self.linear[0].apply(self.B, v, dst)
            if self.sign < Float32(0):
                self.col.cells[Copied](self.m, 1, StiffArgs(s0=Float32(-1)), StiffWords(a=dst, b=dst))
        if len(self.pull) > 0:
            var table = self.col.table([self.clock(tl)])
            for i in range(len(self.pull)):  # small-loop(f's, and g's)
                self.pull[i].evaluate(self.col, table, self.B, state, self.B, False, v, self.points)
                if held or i > 0:
                    self.pull[i].answer[True](self.col, self.B, self.sign, Float32(1), dst)
                else:
                    self.pull[i].answer[False](self.col, self.B, self.sign, Float32(0), dst)
                if seconds:
                    self.pull[i].second(self.col, state + 4 * self.points * self.n, self.slopes * self.points)
                    self.col.cells[TangentsGained](
                        self.points * self.n, 2 * self.slopes,
                        StiffArgs(n=self.n, i0=self.pull[i].slots, i1=self.pull[i].out, i2=0, i3=self.slopes, i4=self.points, s0=self.sign),
                        StiffWords(a=dst, c=self.pull[i].tangents))
        elif not held:
            self.col.cells[Zero](self.m, 1, StiffArgs(), StiffWords(a=dst))

    def mass_of(mut self, v: Int, k: Int, room: Int) raises -> Int:
        """M v for k vectors: where it stands, `room`, or v itself where M is the identity."""
        if len(self.mass) == 0:
            return v
        self.mass[0].apply(k, v, room)
        return room

    # ---------------------------------------------------------------- the Jacobian

    def linearize(mut self, tl: Float32, y: Int) raises:
        """J is the one at (tl, y) from here on (a transposed system: at the forward state there)."""
        self.njev += 1
        var t = tl
        var at = y
        if self.turned:
            t = self.path.end - tl
            self.path.state_at(self.col, t, self.point)
            at = self.point
        self.lin_time = t
        if len(self.fun) > 0 and self.fun[0].most_tangents > 0:
            var table = self.col.table([self.clock(t)])
            for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
                self.fun[i].evaluate(self.col, table, self.points, at, self.points, True)
        if not self.assembled:
            return
        var entries = self.points * self.own
        if self.linear_laid != 0:
            self.col.cells[JacobianLinear](entries, 1, StiffArgs(n=self.own, s0=self.sign), StiffWords(a=self.jacobian, b=self.linear_laid))
        else:
            self.col.cells[Zero](entries, 1, StiffArgs(), StiffWords(a=self.jacobian))
        var first = 0
        while first < self.groups:  # driver-loop: over the sweeps of the columns' groups
            var count = min(self.sweep, self.groups - first)
            for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
                self.fun[i].push_groups(self.col, self.group_of, first, count)
                var g = StiffArgs(n=self.own, i0=self.fun[i].slots, i1=self.fun[i].out, i2=first, i3=count, i4=self.points, s0=self.sign)
                self.col.cells[JacobianGathered](entries, 4, g,
                                                 StiffWords(a=self.jacobian, c=self.fun[i].tangents, p=self.at_row, q=self.at_group))
            first += count
        if self.pre == STIFF_PRE_JACOBI:
            self.col.cells[Diagonals](self.m, 2, StiffArgs(n=self.n, i0=self.m, i1=self.own, i2=self.points),
                                      StiffWords(a=self.diagonals, b=self.jacobian, c=self.mass_laid, p=self.diagonal_at))

    def product(mut self, v: Int, k: Int, dst: Int) raises:
        """dst = J v for k vectors (v mod `points`' state; of a transposed system all B)."""
        if self.turned:
            self._turned_product(self.lin_time, self.point, v, dst, False)
            return
        var held = len(self.linear) > 0
        if held:
            self.linear[0].apply(k, v, dst)
            if self.sign < Float32(0):
                self.col.cells[Copied](k * self.n, 1, StiffArgs(s0=Float32(-1)), StiffWords(a=dst, b=dst))
        for i in range(len(self.fun)):  # small-loop(f, and g where it is a part of F)
            if held or i > 0:
                self.fun[i].push[True](self.col, v, k, self.sign, Float32(1), dst)
            else:
                self.fun[i].push[False](self.col, v, k, self.sign, Float32(0), dst)
        if len(self.fun) == 0 and not held:
            self.col.cells[Zero](k * self.n, 1, StiffArgs(), StiffWords(a=dst))

    def matrix(mut self, slot: Int, a: Float32, b: Float32, c: Float32, complex: Bool, start: Bool = False) raises -> Bool:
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
        var step = 4 * self.points * self.n
        for s in range(1 + self.slopes):  # driver-loop: over the derivatives
            self.factors[self.slot_factor[slot]].solve(b + s * step, x + s * step)

    def times_matrix(mut self, slot: Int, scale: Int, src: Int, dst: Int) raises:
        """dst = S^-1 (the slot's matrix) S src."""
        var k = 2 * self.B if self.doubles[slot] else self.B
        var wide = k * self.n
        self.col.cells[Times](wide, 1, StiffArgs(n=self.m), StiffWords(a=self.sv, b=src, c=scale))
        var massed = self.mass_of(self.sv, k, self.mv)
        var b = self.coefs[3 * slot + 1]
        if b != Float32(0):
            var moved = self.sv
            if self.starts[slot]:  # (never a complex system's)
                moved = self.masked
                self.col.cells[Times](wide, 1, StiffArgs(n=self.n), StiffWords(a=moved, b=self.sv, c=self.mask))
            self.product(moved, k, self.jv)
            if self.starts[slot] and self.solver == SOLVE_CG:
                # (cg's matrix is symmetric: J in the algebraic rows too. What that leaves out of the other rows a second correction brings,
                # exactly: the algebraic equations do not read the slopes)
                self.col.cells[Times](wide, 1, StiffArgs(n=self.n), StiffWords(a=self.jv, b=self.jv, c=self.mask))
        else:  # (M alone: 0 times words nothing wrote is no 0)
            self.col.cells[Zero](wide, 1, StiffArgs(), StiffWords(a=self.jv))
        self.col.cells[SystemRow](
            wide, 6, StiffArgs(n=self.m, i0=self.m if self.doubles[slot] else 0, s0=self.coefs[3 * slot], s1=b, s2=self.coefs[3 * slot + 2]),
            StiffWords(a=dst, b=massed, c=self.jv, e=scale))

    def precondition(mut self, slot: Int, scale: Int, src: Int, dst: Int) raises:
        """dst = S^-1 P S src, P near the inverse of the slot's matrix."""
        var wide = 2 * self.m if self.doubles[slot] else self.m
        if self.pre == STIFF_PRE_JACOBI:
            self.col.cells[DiagonalSolve](
                wide, 8, StiffArgs(n=self.m, i0=self.m if self.doubles[slot] else 0, i1=self.m, i2=self.n if self.starts[slot] else 0,
                                   s0=self.coefs[3 * slot], s1=self.coefs[3 * slot + 1], s2=self.coefs[3 * slot + 2]),
                StiffWords(a=dst, b=src, c=self.diagonals, e=self.mask))
            return
        self.col.cells[Times](wide, 1, StiffArgs(n=self.m), StiffWords(a=self.sv, b=src, c=scale))
        if self.pre == STIFF_PRE_ILU:
            self.factored(slot, self.sv, dst)
        else:
            self.given[0].apply(wide // self.n, self.sv, dst)
        self.col.cells[Times](wide, 1, StiffArgs(n=self.m, i0=1), StiffWords(a=dst, b=dst, c=scale))

    # ---------------------------------------------------------------- norms

    def scale(mut self, y: Int, other: Int, dst: Int) raises:
        """dst = atol + rtol |y|, or the larger of |y| and |other| (0: none)."""
        self.col.cells[Scaled](self.m, 2, StiffArgs(n=self.n, i0=1 if other != 0 else 0, s0=self.rtol),
                               StiffWords(a=dst, b=y, c=other, d=self.atol))

    def norm(mut self, v: Int, scale: Int, mult: Float32, stages: Int = 1) raises -> Float32:
        """The largest over the states of the root mean square of mult v / scale, v of `stages` vectors of m words: infinity where a number is
        not finite. One read."""
        var k = stages * self.B
        self._squares(v, scale, mult, k, self.sums, self.norms)
        var found = self.col.home(self.norms, k)
        var most = Float32(0)
        for b in range(self.B):  # driver-loop: over the states
            var total = Float32(0)
            for s in range(stages):  # small-loop(the stages)
                total = total + found[s * self.B + b]
            var own = pk_sqrt(pk_q(total, Float32(stages * self.n)))
            if not (own < pk_inf()):
                return pk_inf()
            most = max(most, own)
        return most

    def _squares(mut self, v: Int, scale: Int, mult: Float32, k: Int, sums: Int, dst: Int) raises:
        """Of each of the k vectors v the sum of (mult v / scale)^2, into dst. Enqueued."""
        var runs = stiff_runs(self.n)
        self.col.cells[NormPart](k * runs, 3 * min(self.n, 1024), StiffArgs(n=self.n, i0=runs, i1=self.m, s0=mult),
                                 StiffWords(a=sums, b=v, c=scale))
        self.col.cells[NormFold](k, runs, StiffArgs(i0=runs), StiffWords(a=dst, b=sums))

    def largest_norm(mut self, v: Int, ones: Int, k: Int) raises -> Float32:
        """The largest root mean square of the k vectors v, in one launch set and one read. Once a gradient; `ones`: m of them."""
        var sums = self.col.rent(k * stiff_runs(self.n))
        var norms = self.col.rent(k)
        self._squares(v, ones, Float32(1), k, sums, norms)
        var found = self.col.home(norms, k)
        var most = Float32(0)
        for j in range(k):  # small-loop(a number a vector, which the one read brought)
            most = max(most, found[j])
        return pk_sqrt(pk_q(most, Float32(self.n)))


struct StiffOps[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](KrylovOps):
    """The ops of `inner` (none for a factorization), whose matrix OF_A is a slot of the system and OF_M its preconditioner: what a
    solver of spectral/ runs on."""

    var sys: StiffSystem[Self.DEVICE]
    var inner: List[Self.O]
    var slot: Int
    var scale: Int

    def __init__(out self, var sys: StiffSystem[Self.DEVICE], var inner: List[Self.O]):
        self.sys = sys^
        self.inner = inner^
        self.slot = 0
        self.scale = 0

    def solve(mut self, slot: Int, b: Int, x: Int, scale: Int, bound: Float32) raises -> Bool:
        """x = (the slot's matrix)^-1 b. `scale`: the norm's (m words); `bound`: the scaled norm x is judged by, of which an iteration's
        residual may have STIFF_KRYLOV_PART (module note of this file). False: no answer."""
        if self.sys.solver == SOLVE_SPARSE:
            self.sys.factored(slot, b, x)
            return True
        var wide = 2 * self.sys.m if self.sys.doubles[slot] else self.sys.m
        var plain = self.sys.solver == SOLVE_CG
        self.slot = slot
        self.scale = self.sys.ones if plain else scale
        self.sys.col.cells[Times](wide, 1, StiffArgs(n=self.sys.m, i0=1), StiffWords(a=self.sys.bv, b=b, c=self.scale))
        self.sys.col.cells[Zero](wide, 1, StiffArgs(), StiffWords(a=self.inner[0].place(KB_X, 0)))
        # (n and not every state's numbers: the whole vector's 2-norm then bounds the root mean square of each state alone)
        var least = pk_m(pk_m(pk_m(STIFF_KRYLOV_PART, bound), self.sys.unit), pk_sqrt(Float32(self.sys.n)))
        if plain:
            least = pk_m(least, self.sys.atol_least)
        var gmres = self.sys.solver == SOLVE_GMRES
        var ask = KrylovAsk(KrylovWords(self.sys.bv, Self.DEVICE), KrylovWords(0), STIFF_KRYLOV_LEAST, least, Float32(0), Float32(0), Float32(0),
                            Float32(0), _CYCLES if gmres else _MOST_ITERATIONS, min(wide, _RESTART),
                            PRE_NONE if self.sys.pre == STIFF_PRE_NONE else PRE_MATRIX, False, False, 0, False, False, False)
        try:
            if gmres:
                _ = gmres_solve(self, wide, ask)
            elif plain:
                _ = short_solve[SHORT_CG](self, wide, ask)
            else:
                _ = short_solve[SHORT_BICGSTAB](self, wide, ask)
        except:  # (float32's range was left: the step is halved, as for a singular matrix)
            return False
        self.sys.col.cells[Times](wide, 1, StiffArgs(n=self.sys.m), StiffWords(a=x, b=self.inner[0].place(KB_X, 0), c=self.scale))
        return True

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        self.inner[0].dot(slot, a, b, count)

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        self.inner[0].product(dst, a, b, m, n, k, op)

    def reserve(mut self, m: Int, n: Int, k: Int) raises:
        self.inner[0].reserve(m, n, k)

    def apply[OF: Int](mut self, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        var from_ = self.inner[0].place(src, src_at)
        var to = self.inner[0].place(dst, dst_at)
        comptime if OF == OF_A:
            self.sys.times_matrix(self.slot, self.scale, from_, to)
        elif OF == OF_M:
            self.sys.precondition(self.slot, self.scale, from_, to)
        else:
            raise Error("RuntimeError: mojolearn core: an implicit step's iteration asked for another matrix")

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
