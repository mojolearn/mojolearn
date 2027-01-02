# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""R(u) = 0 ON A MESH (lane S12, 2027-01-01): Newton's method over a form given as programs (fem/form_run.mojo), with unknowns held at values, and
the adjoint of the solution.

NEWTON. J d = R, u <- u - s d. The step s is 1, 1/2, 1/4, ... until |R| has fallen by the part 1e-4 s of itself (Armijo's rule on the residual's
2-norm; J. E. Dennis, R. B. Schnabel, Numerical Methods for Unconstrained Optimization and Nonlinear Equations (1983), 6.3). It ends where |R|
is at most max(atol, rtol |R at the start|), or where the step is at most xtol |u|: u has its dtype's digits, and near the solution R is the rounding of u
times J, which no iteration lowers. That last step is taken whole.

WHY NOT optimize.root: its steps (optimize/roots_body.mojo) solve one problem a thread, for a program of the whole unknown vector; here one residual
is an assembly over all threads. The loop above is the only thing written for it: every linear system is the library's.

THE LINEAR SYSTEMS
  'sparse'   the assembled Jacobian, factored by the linear algebra unit (decomposition/iteration_factor_run.mojo): its structure is analysed once a
             call, its numbers made again each step in float64.
  'gmres', 'bicgstab', 'cg', 'minres'   the spectral unit's solvers (spectral/seam_called_solve.mojo) on the product J v, one tangent sweep of the programs a
             point (`FormRunOf.along`): no matrix of the mesh. The preconditioner: 'jacobi', the Jacobian's diagonal; 'ilu', an incomplete factorization
             of it assembled; 'sparse', a complete one, which is of use with a second program whose Jacobian stands for the first's: for Stokes'
             equations the velocity's Laplacian and the pressure's mass matrix, the two diagonal blocks.

HELD UNKNOWNS. With P the projection on the free ones the matrix is P J P + (I - P): the held rows and columns are the identity's, a symmetric J
stays symmetric, and a step is 0 there.

THE ADJOINT. Of a number L of the solution, with g = dL/du: lam = (P J P + I - P)^-T P g; then dL is - lam . dR in everything R is made from, and in the
value an unknown is held at it is g less J^T lam there. It is the gradient of a solution: R(u) = 0 is what it differentiates. A recorded solve that did not
converge has none (fem/rules_fem.mojo reads the call's own success), and solve_vjp's caller hands a solution in.

FLOAT64 (lane S10d). u, R, the form and the factorization's vectors are float64 where dtype asks for it. A Krylov iteration stays float32: its right side is R
over |R|, its products are the float64 form's, rounded, and what its step leaves is the next R, made in float64. So a solve takes a Newton step more for every
six digits or so, and its end is float64's. The adjoint's system (lane w1466) has no Newton step behind it: `_corrected` solves again for what the iteration
left, g less the system's matrix times the sum so far, both float64 (iterative refinement: E. Carson, N. J. Higham, SIAM J. Sci. Comput. 40 (2018) A817), until that is
rounding. linear_rtol is then judged on the float64 residual, and corrections that stop short of rounding are refused in words.

THE SIZE OF A RIGHT SIDE (lane w1472). The iteration brings a b whose float32 squares would vanish or overflow into range itself (spectral/krylov.mojo THE
SCALE), so a float32 call hands it b as it is. `_corrected` keeps a power of two of its own, 2^600 or 2^-600: it is for the float64 squares of this file's
norms of b and of what the corrections leave, which the iteration never sees (it is handed b over |b|).

THE SIZE OF THE MATRIX (lane w1472a). A product shows no size, so a matrix under some 2^-63 (a form whose coefficients are 1e-20) or over 2^64 makes the
squares of the iteration's products vanish or overflow: the iteration breaks down, stands still or is refused, in words or by its info. Then, and only
then, one product of b is measured in float64; where its size over b's is out of the range the solve is made again on the matrix times a power of two, and
M over it, and so are the call's later ones. The lifted product is an instance of its own (`solve_asked`): an ordinary solve runs what it ran.

CARE. Once a call: the analysis, every array. A step: one assembly or one Krylov solve, a few trial residuals, one read each. A Krylov iteration: two
copies of n numbers, one mask and the assembly of a direction; nothing is allocated and nothing waits but the solver's own read.
LIFETIMES: the system outlives the solver's calls of `solve_asked`, which reach it by its address (`FormSystem` is a local of the function that solves, named
after them). No state."""
from std.memory import bitcast
from core.device_lent import LentAnswers, on_device_array
from core.entry_table import EntryRef, entry_ref_call
from core.fn_entry_kit import FN_I64, FN_TEXT, FN_U8, FnIntPtr, FnResult, field_text, fn_lent
from core.fn_f5_shared import F5FloatPtr
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from decomposition.iteration_factor_words import ITER_CLOSE, ITER_FACTOR, ITER_OPEN, ITER_SOLVE, ITER_SOLVE_WIDE
from decomposition.seam_iteration_factor import seam_iteration_factor
from fem.fem_entry import (
    _A_DOFS, _A_GRAD, _A_STATE, _A_VALUES, _F_ATOL, _F_LINEAR_RTOL, _F_RTOL, _F_XTOL, _Q_LINEAR_MAXITER,
    _Q_LINEAR_SOLVER, _Q_MAXITER, _Q_PRECONDITIONER, _Q_PRECONDITIONER_PROGRAM, _arr, _checked, _put, _refused,
)
from fem.form_entry import _plan_of, form_number, form_opened, form_taken, gradients_answered
from fem.form_run import FormMatrix, FormRunOf
from fem.form_words import FG_COMPS, FG_GD, FM_AXPY, FM_DIVIDE, FM_FROM_SINGLE, FM_MASK, FM_TO_SINGLE, FM_TURN_BACK, FP_CELLS
from fem.run import FemPart
from fem.words import FE_BC_MARK, FE_CHECK_NUMBERS, FE_WIDE_SUM
from core.called_words import (
    CALLED_ANSWER, CALLED_BICGSTAB, CALLED_CG, CALLED_GMRES, CALLED_MINRES, CALLED_PRODUCT, CalledAsk,
)
from optimize.stepper_call import stepper_dtype
from spectral.seam_called_solve import seam_called_solve

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST

#: linear_solver (the schema's codes)
comptime SOLVER_SPARSE = 0
comptime SOLVER_GMRES = 1
comptime SOLVER_BICGSTAB = 2
comptime SOLVER_CG = 3
comptime SOLVER_MINRES = 4
#: preconditioner
comptime PRE_NONE = 0
comptime PRE_JACOBI = 1
comptime PRE_ILU = 2
comptime PRE_SPARSE = 3

#: GMRES keeps this many vectors before it starts again
comptime _RESTART = 50
#: the halvings of a step: 2^-12 of a Newton step that lowers nothing is the end of the search
comptime _HALVINGS = 12
#: the corrections of a float64 adjoint, the most: each at least halves what is left, and 2^-50 is below the 1e-15 they end at
comptime _CORRECTIONS = 50
#: 2^600 and 2^-600 as float64 words: a right side whose squares leave float64's range is solved for times one, and its solution taken times the other
comptime _MORE = UInt64(0x6570000000000000)
comptime _LESS = UInt64(0x1A70000000000000)


struct FormFactor(Movable):
    """A matrix' structure and its last factorization, in the linear algebra unit (decomposition/iteration_factor_words.mojo). Closed with this value."""
    var entry: EntryRef
    var handle: Int

    def __init__[W: DType, //](out self, mut form: FormRunOf[W], a: FormMatrix, incomplete: Bool) raises:
        self.entry = EntryRef(seam_iteration_factor(), 0)
        var offsets = form.r.m.run.ints(a.indptr, form.unknowns + 1)
        var columns = form.r.m.run.ints(a.line + a.entries, a.nnz)
        var at: Array[Int, 2] = [Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr())]
        var words: Array[Int, 3] = [form.unknowns, a.nnz, 1 if incomplete else 0]
        var none: Array[Float64, 0] = []
        self.handle = entry_ref_call(self.entry, ITER_OPEN, at, words, none)
        _ = len(offsets)  # read through their addresses above
        _ = len(columns)

    def factor(self, address: Int) raises -> Bool:
        """The 64-bit numbers at `address` factored; False: singular. Waits."""
        var at: Array[Int, 1] = [address]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        return entry_ref_call(self.entry, ITER_FACTOR, at, words, none) == 0

    def solve[W: DType](self, src: Int, dst: Int) raises:
        """Between two vectors of words W on the column."""
        var at: Array[Int, 2] = [src, dst]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        _ = entry_ref_call(self.entry, ITER_SOLVE_WIDE if W == DType.uint64 else ITER_SOLVE, at, words, none)

    def __deinit__(deinit self):
        try:
            _ = entry_ref_call(self.entry, ITER_CLOSE, List[Int](), [self.handle], List[Float64]())
        except:
            pass


struct FormSystem[W: DType](Movable):
    """A form with its held unknowns, the linear solver of its steps and their words in the arena (module note). W: the word of the call's numbers."""
    comptime WIDE = Self.W == DType.uint64

    var form: FormRunOf[Self.W]
    var marks: Int     # at: 1 a held unknown
    var turned: Bool   # the transposed system is solved
    var solver: Int
    var pre: Int
    var second: Bool   # the preconditioner is made from a second program
    var rtol: Float32  # a Krylov solve's
    var maxiter: Int
    var matrix: List[FormMatrix]    # none or one: what is factored
    var factor: List[FormFactor]
    var diagonal: Int
    var v: Int         # the vector that comes in, its free part, what goes out
    var masked: Int
    var image: Int
    var answer: Int    # the last solution
    var single: Int    # of a float64 call: n float32 words, a vector on its way between the iteration and the form
    var right: Int     # and the iteration's right side, likewise
    var scale: Float64  # what that was divided by
    var lift: Float64   # the power of two that the iteration's matrix is taken times: 1, but for one out of its range (`_lift_found`)
    var zeros: Int      # then: n numbers of 0

    def __init__(out self, var form: FormRunOf[Self.W], marks: Int, turned: Bool, q: FnIntPtr, f: F5FloatPtr, who: String) raises:
        self.solver = q[unsafe_offset=_Q_LINEAR_SOLVER]
        self.pre = q[unsafe_offset=_Q_PRECONDITIONER]
        self.second = q[unsafe_offset=_Q_PRECONDITIONER_PROGRAM] != 0
        self.rtol = Float32(f[unsafe_offset=_F_LINEAR_RTOL])
        self.maxiter = q[unsafe_offset=_Q_LINEAR_MAXITER]
        if self.solver == SOLVER_SPARSE and (self.pre != PRE_NONE or self.second):
            raise _refused(who, "linear_solver='sparse' factors the Jacobian itself: preconditioner and preconditioner_program belong to 'gmres', "
                           + "'bicgstab', 'cg' and 'minres'")
        if self.second and self.pre == PRE_NONE:
            raise _refused(who, "preconditioner says how the matrix of preconditioner_program is used: 'sparse', 'ilu' or 'jacobi'")
        self.matrix = List[FormMatrix]()
        self.factor = List[FormFactor]()
        self.marks = marks
        self.turned = turned
        var n = form.unknowns
        self.diagonal = form.r.numbers(n)
        self.v = form.r.numbers(n)
        self.masked = form.r.numbers(n)
        self.image = form.r.numbers(n)
        self.answer = form.r.numbers(n)
        self.single = 0
        self.right = 0
        self.scale = 1.0
        self.lift = 1.0
        self.zeros = 0
        if self.solver != SOLVER_SPARSE:
            comptime if Self.WIDE:
                # (the iteration is float32's: a residual below this part of the right side is its rounding, and Newton's next step takes it)
                self.rtol = max(self.rtol, Float32(1e-6))
                self.single = form.r.m.take_ints(n)
                self.right = form.r.m.take_ints(n)
            form.open_along()
            if turned:
                form.open_back()
        if self.second:
            form.turn_to_beside()
        if self.solver == SOLVER_SPARSE or self.pre >= PRE_ILU:
            self.matrix.append(form.open_matrix(turned))
            self.factor.append(FormFactor(form, self.matrix[0], self.pre == PRE_ILU))
        elif self.pre == PRE_JACOBI:
            form.open_slopes()
        if self.second:
            form.turn_to_beside()
        self.form = form^

    def place(self, at: Int) -> Int:
        """The address of the numbers at `at` on the column, while the arena does not grow."""
        return self.form.r.place(FemPart(FormRunOf[Self.W].EACH * at, 1))

    def linearize(mut self, u: Int) raises:
        """The factorization or the diagonal that the steps at u use; the form stands `evaluate`d at u."""
        if self.solver != SOLVER_SPARSE and self.pre == PRE_NONE:
            return
        if self.second:
            self.form.turn_to_beside()
            self.form.evaluate(u)
        if len(self.matrix) > 0:
            var a = self.matrix[0]
            self.form.matrix(a, self.marks)
            var numbers = 0
            comptime if _DEVICE:
                numbers = Int(self.form.r.m.run.on_u[0].unsafe_ptr()) + 8 * a.stored
            else:
                numbers = Int(self.form.r.m.run.u.unsafe_ptr()) + 8 * a.stored
            if not self.factor[0].factor(numbers):
                raise Error("LinAlgError: mojolearn.fem: " + ("the preconditioner's matrix" if self.solver != SOLVER_SPARSE else "the Jacobian")
                            + " is singular: hold the unknowns that the form leaves free (a pressure's constant, a body's motion) by dofs")
        else:
            self.form.diagonal(self.diagonal, self.marks, -1)  # (0 of a held one: FM_DIVIDE hands the number on)
        if self.second:
            self.form.turn_to_beside()

    def brought(mut self, src: Int, to: Int, by: Float64 = 1.0) raises:
        """The iteration's float32 vector at address `src` as numbers of the call at `to`, of a float64 call times `by`."""
        var n = self.form.unknowns
        comptime if Self.WIDE:
            self.form.bring(src, self.single, n)
            self.form.step[FM_FROM_SINGLE](n, 2 * n, self.single, to, _bits(by))
        else:
            self.form.bring(src, to, n)

    def sent(mut self, at: Int, dst: Int) raises:
        """The numbers at `at` to the iteration's float32 vector at address `dst`."""
        var n = self.form.unknowns
        comptime if Self.WIDE:
            self.form.step[FM_TO_SINGLE](n, 2 * n, at, self.single, _bits(1.0))
            self.form.send(self.single, dst, n)
        else:
            self.form.send(at, dst, n)

    @always_inline
    def times(mut self, x: Int, to: Int) raises:
        """`to` = the held system's matrix times x, numbers of the call, by the programs' sweeps (module note)."""
        var n = self.form.unknowns
        self.form.step[FM_MASK](n, n, x, self.marks, self.masked, 0)
        if self.turned:
            self.form.back(self.masked, to, self.marks, x)
        else:
            self.form.along(self.masked, to, self.marks, x)

    def product[LIFTED: Bool = False](mut self, src: Int, dst: Int) raises:
        """dst = the same matrix times src, the iteration's vectors; LIFTED: times `lift` too, before it is narrowed."""
        self.brought(src, self.v)
        self.times(self.v, self.image)
        comptime if LIFTED:
            self.lifted(self.image, self.lift)
        self.sent(self.image, dst)

    def lifted(mut self, at: Int, by: Float64) raises:
        """The numbers at `at` times a power of two, in place."""
        var n = self.form.unknowns
        self.form.step[FM_AXPY](n, 4 * n, at, self.zeros, at, _bits(by))

    def precondition[LIFTED: Bool = False](mut self, src: Int, dst: Int) raises:
        """dst = M src; LIFTED: over `lift`, as the inverse of the lifted matrix is."""
        comptime if LIFTED:
            if len(self.factor) > 0:
                self.brought(src, self.v)
                self.lifted(self.v, 1.0 / self.lift)
                var single = self.v
                comptime if Self.WIDE:
                    single = self.single
                    self.form.step[FM_TO_SINGLE](self.form.unknowns, 2 * self.form.unknowns, self.v, single, _bits(1.0))
                self.factor[0].solve[DType.float32](self.form.r.place(FemPart(single, 1)), dst)
                return
        if len(self.factor) > 0:
            self.factor[0].solve[DType.float32](src, dst)
            return
        var n = self.form.unknowns
        self.brought(src, self.v)
        comptime if LIFTED:
            self.lifted(self.v, 1.0 / self.lift)
        self.form.step[FM_DIVIDE](n, 4 * n, self.v, self.diagonal, self.image)
        self.sent(self.image, dst)


@always_inline
def _bits(x: Float64) -> Int:
    """A float64's bits as a launch carries them."""
    return Int(bitcast[DType.int64](x))


@always_inline
def _power_over(x: Float64) -> Float64:
    """The power of two that takes a positive x into [1, 2) (the nearest normal one where none does)."""
    var biased = Int((bitcast[DType.uint64](x) >> UInt64(52)) & UInt64(2047))
    return bitcast[DType.float64](UInt64(max(2046 - biased, 1)) << UInt64(52))


def solve_asked[W: DType, LIFTED: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                sink: NativeDescriptorError) abi("C") -> Int:
    """What a Krylov solve asks of the system at the first address (core/called_words.mojo)."""
    try:
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        ref system = MutPointer[FormSystem[W], MutUntrackedOrigin](unsafe_from_address=at[unsafe_offset=0])[]
        if operation == CALLED_PRODUCT:
            system.product[LIFTED](at[unsafe_offset=1], at[unsafe_offset=2])
        elif operation == CALLED_ANSWER:
            system.brought(at[unsafe_offset=1], system.answer, system.scale)
        else:
            system.precondition[LIFTED](at[unsafe_offset=1], at[unsafe_offset=2])
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def _code_of(entry: NativeDescriptorCall) -> Int:
    """The address of a thin C function (core/split_unit.mojo `split_code_of`'s form)."""
    var held = entry
    var code = Pointer(to=held).unsafe_bitcast[Int]()[]
    _ = held
    return code


def system_solved[W: DType, //](mut system: FormSystem[W], b: Int, size: Float64) raises -> Bool:
    """The solution of the system at the last `linearize` for the right side at `b` of the arena, into `system.answer`. False: a Krylov iteration ended above
    its bound (what it reached is there). A system is solved by the solver's calls of `solve_asked`, which reach it by its address: nothing of it is held here
    across them. `size`: |b|, by which a float64 call divides the right side it hands to the iteration. An iteration that fails is made again on the
    matrix times a power of two where the matrix is why (module note THE SIZE OF THE MATRIX)."""
    if system.solver == SOLVER_SPARSE:
        system.factor[0].solve[W](system.place(b), system.place(system.answer))
        return True
    if system.lift != 1.0:  # (an earlier solve of this call found the matrix' size)
        return _iterated[True](system, b, size)
    var refused = String("")
    try:
        if _iterated[False](system, b, size):
            return True
    except problem:
        refused = String(problem)
    if not _lift_found(system, b):
        if refused.byte_length() > 0:
            raise Error(refused)
        return False
    return _iterated[True](system, b, size)


def _lift_found[W: DType, //](mut system: FormSystem[W], b: Int) raises -> Bool:
    """Whether the system's matrix is out of the iteration's range, seen in its product with b; then `system.lift` is the power of two that takes that
    product's size over b's to near 1. Of a solve that failed alone: one product and two reads."""
    var n = system.form.unknowns
    if system.zeros == 0:  # (once a call; the arena's first words are the form's own)
        system.zeros = system.form.r.zero_numbers(n)
    var size = system.form.norms(b, b, -1)[0]
    if not (size > 0.0 and size <= 1.7e308):
        return False
    system.form.step[FM_AXPY](n, 4 * n, b, system.zeros, system.v, _bits(_power_over(size)))
    system.times(system.v, system.image)
    var sizes = system.form.norms(system.image, system.v, -1)
    var ratio = sizes[0] / sizes[1]
    if not (ratio > 0.0 and ratio <= 1.7e308) or (ratio >= 1.1920928955078125e-07 and ratio <= 67108864.0):
        return False  # (spectral/krylov_cells.mojo KRY_LEAST and KRY_MOST: the same range serves the matrix, 2^-23 and 2^26)
    system.lift = _power_over(ratio)
    return True


def _iterated[W: DType, //, LIFTED: Bool](mut system: FormSystem[W], b: Int, size: Float64) raises -> Bool:
    """`system_solved` by the iteration, on the matrix times `system.lift` with LIFTED."""
    var right = system.place(b)
    comptime if W == DType.uint64:
        system.scale = max(size, 1e-300)
        system.form.step[FM_TO_SINGLE](system.form.unknowns, 2 * system.form.unknowns, b, system.right, _bits(1.0 / system.scale))
        right = system.form.r.place(FemPart(system.right, 1))
    var method = CALLED_GMRES
    if system.solver == SOLVER_BICGSTAB:
        method = CALLED_BICGSTAB
    elif system.solver == SOLVER_CG:
        method = CALLED_CG
    elif system.solver == SOLVER_MINRES:
        method = CALLED_MINRES
    var n = system.form.unknowns
    var restart = min(n, _RESTART)
    var cycles = (system.maxiter + restart - 1) // restart if method == CALLED_GMRES else system.maxiter
    var ask = CalledAsk(n, method, right, _code_of(solve_asked[W, LIFTED]), Int(MutPointer(to=system)), system.pre != PRE_NONE, system.rtol, cycles,
                        restart)
    seam_called_solve(ask)
    comptime if LIFTED:
        system.lifted(system.answer, system.lift)  # (x' of lift A x' = b is x over lift)
    return ask.info == 0


def _corrected[W: DType, //](mut system: FormSystem[W], b: Int, rtol: Float64) raises -> Bool:
    """`system_solved` by a Krylov iteration where the solution is itself a float64 call's answer (module note FLOAT64): `system.answer` names it. False: what is left
    of b is above rtol |b|. Raises where that is within rtol and yet not rounding: the corrections stopped because the iteration no longer solves for them,
    and the answer may have no right digit. A round costs one iteration, one product and one read."""
    var n = system.form.unknowns
    var total = system.form.r.zero_numbers(n)
    var ahead = system.form.r.numbers(n)
    var rest = system.form.r.numbers(n)
    var fresh = system.form.r.numbers(n)
    var right = b
    var size = system.form.norms(b, b, -1)[0]
    var again = 1.0  # the power of two that takes the solution back
    if not (size >= 1e-100 and size <= 1e100):
        # a square of it, or of what a correction leaves, may leave float64's range (or b is 0): the system is solved for b times a power of two, which is exact
        var small = size < 1e-100
        again = bitcast[DType.float64](_LESS if small else _MORE)
        right = system.form.r.numbers(n)
        system.form.step[FM_AXPY](n, 4 * n, b, total, right, _bits(bitcast[DType.float64](_MORE if small else _LESS)))
        size = system.form.norms(right, right, -1)[0]
        if not (size <= 1.7e308):
            return False
    var source = right
    var left = size
    var before = size
    var gained = True
    for _ in range(_CORRECTIONS):  # driver-loop: over the corrections, each made from what the last one left and at least halving it
        if left <= 1e-15 * size:
            break
        var solved = system_solved(system, source, left)
        system.form.step[FM_AXPY](n, 4 * n, system.answer, total, ahead, _bits(1.0))
        system.times(ahead, system.image)
        system.form.step[FM_AXPY](n, 4 * n, system.image, right, fresh, _bits(-1.0))
        var now = system.form.norms(fresh, fresh, -1)[0]
        before = left
        gained = now <= 0.5 * before
        if now < before:
            swap(total, ahead)
            left = now
        if not gained or (not solved and left > rtol * size):  # (rounding is left, or the iteration does not solve this system)
            break
        source = fresh
        swap(rest, fresh)
    if not gained and left > 1e-13 * size and left <= rtol * size:
        # (at 1e-13 |b| the answer is that of a matrix 1e-13 away, which is all a factorization gives.) Above it: did the last correction solve its own system,
        # its right side still at `source`? Then the sum's rounding is what is left; else the iteration is too weak for the system
        system.times(system.answer, system.image)
        system.form.step[FM_AXPY](n, 4 * n, system.image, source, fresh, _bits(-1.0))
        if not (system.form.norms(fresh, fresh, -1)[0] <= 0.25 * before):
            raise Error("RuntimeError: mojolearn.fem.solve_vjp: the linear iteration reached linear_rtol and not float64's digits: the system is too ill "
                        + "conditioned for its float32 steps, and the gradient could be wrong in every digit; linear_solver='sparse' or a stronger "
                        + "preconditioner solves it")
    system.answer = total
    if again != 1.0:
        var none = system.form.r.zero_numbers(n)
        system.form.step[FM_AXPY](n, 4 * n, total, none, ahead, _bits(again))
        system.answer = ahead
    return left <= rtol * size


def _answered[W: DType, //](mut system: FormSystem[W], b: Int, rtol: Float64) raises -> Bool:
    """`system_solved` where the solution is an answer and no step of Newton's: to the digits of the call's numbers."""
    comptime if W == DType.uint64:
        if system.solver != SOLVER_SPARSE:
            return _corrected(system, b, rtol)
    return system_solved(system, b, 1.0)


def _held[W: DType, //](mut form: FormRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String, u: Int, mut dofs: FemPart) raises -> Int:
    """dofs and values: where the held unknowns' marks stand; u takes the values there (`u` below 0: none is written)."""
    var n = form.unknowns
    var marks = form.r.zeros(n)
    var given = _arr(a, q, _A_DOFS)
    var there = on_device_array(given)
    if not given.given():
        if _arr(a, q, _A_VALUES).given():
            raise _refused(who, "values are what the unknowns of dofs are held at; dofs is None")
        return marks
    if given.rank() > 1:
        raise _refused(who, "dofs holds the numbers of the unknowns to hold, as fem.locate_dofs answers them")
    var count = given.count()
    dofs = FemPart(form.r.take(given.address, count, there), count)
    var values = _arr(a, q, _A_VALUES)
    var how = 0
    var values_at = 0
    if values.given():
        if values.count() == 1:
            how = 1
        elif values.count() == count and values.rank() <= 1:
            how = 2
        else:
            raise _refused(who, "values is one number, or one for each of the " + String(count) + " unknowns of dofs")
        values_at = form.r.taken(values)
        form.r.step[FE_CHECK_NUMBERS](values.count(), values.count(), values_at)
    var to = u if u >= 0 else form.r.numbers(n)
    form.r.step[FE_BC_MARK](count, 4 * count, dofs.at, values_at, how, marks, to, n)
    _checked(form.r, who)
    return marks


def _second_program[W: DType, //](mut form: FormRunOf[W], a: FnIntPtr, q: FnIntPtr, who: String) raises:
    var handle = q[unsafe_offset=_Q_PRECONDITIONER_PROGRAM]
    if handle == 0:
        return
    if not form.parts[FP_CELLS].asked:
        raise _refused(who, "preconditioner_program stands in the place of program, which is None: a form over facets alone has no cells' Jacobian to precondition")
    var comps = form.spec[FG_COMPS]
    var cols = 1
    var plan = _plan_of[W](handle, who, FP_CELLS, form.spec[FG_GD], comps, form.given_n(), form.args_n, cols)
    form.beside(plan^, comps * cols, cols)


def solve[W: DType](a: FnIntPtr, q: FnIntPtr, f: F5FloatPtr) raises -> Int:
    """fem.solve (module note)."""
    var who = String("solve")
    var opened = form_opened[W](a, q, who)
    var n = opened.unknowns
    var start = _arr(a, q, _A_STATE)
    var u = form_taken(opened, a, q, who, _A_STATE, String("u")) if start.given() else opened.r.zero_numbers(n)
    var dofs = FemPart(0, 0)
    var marks = _held(opened, a, q, who, u, dofs)
    _second_program(opened, a, q, who)
    var system = FormSystem[W](opened^, marks, False, q, f, who)
    var trial = system.form.r.numbers(n)
    var residual = system.form.r.numbers(n)
    var atol = f[unsafe_offset=_F_ATOL]
    var rtol = f[unsafe_offset=_F_RTOL]
    var xtol = f[unsafe_offset=_F_XTOL]
    var most = q[unsafe_offset=_Q_MAXITER]
    system.form.residual(u, residual, marks)
    var norm = system.form.norms(residual, residual, -1)[0]
    _checked(system.form.r, who)
    var bound = max(atol, rtol * norm)
    var made = 0
    var success = False
    var message = String("The residual is within its bound.")
    while True:  # driver-loop: over Newton's steps, each made from the one before
        if not (norm <= 1.7e308):
            message = String("The residual is not finite.")
            break
        if norm <= bound:
            success = True
            break
        if made >= most:
            message = String("The most steps one call takes were made.")
            break
        system.linearize(u)
        var solved = system_solved(system, residual, norm)
        made += 1
        var sizes = system.form.norms(system.answer, u, -1)
        if not (sizes[0] <= 1.7e308):
            message = String("A step is not finite.")
            break
        if solved and sizes[0] <= xtol * sizes[1]:
            _stepped(system.form, system.answer, u, trial, 1.0)
            system.form.residual(trial, residual, marks)
            norm = system.form.norms(residual, residual, -1)[0]
            swap(u, trial)
            success = norm <= 1.7e308
            message = String("The last step is within xtol of the solution.")
            break
        var share = 1.0
        var lowered = False
        for _ in range(_HALVINGS + 1):  # driver-loop: over the halvings of a step
            _stepped(system.form, system.answer, u, trial, share)
            system.form.residual(trial, residual, marks)
            var now = system.form.norms(residual, residual, -1)[0]
            if now <= (1.0 - 1e-4 * share) * norm:
                norm = now
                lowered = True
                break
            share *= 0.5
        if not lowered:
            message = (String("No part of Newton's step lowers the residual.") if solved
                       else String("The linear iteration did not reach linear_rtol, and no part of its step lowers the residual."))
            break
        swap(u, trial)
    _checked(system.form.r, who)
    var names: List[String] = [String("u"), String("residual_norm"), String("nit"), String("success"), String("message")]
    var dtypes: List[Int] = [stepper_dtype[W](), stepper_dtype[W](), FN_I64, FN_U8, FN_TEXT]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(system.form.r.lent)
    _put(system.form.r, fields, answers, 0, [n], FemPart(u, n), stepper_dtype[W]())
    answers.give(fields)
    form_number[W](fields.alloc(1, List[Int]()), norm)
    fields.alloc_ints(2, List[Int](), [made])
    fn_lent[DType.uint8](fields.alloc(3, List[Int]()), 1)[0] = UInt8(1 if success else 0)
    var messages: List[String] = [message^]
    fields.fields.append(field_text(String("message"), messages))
    _ = system.answer  # (the solver's calls reached it by its address)
    return fields.mint()


def _stepped[W: DType, //](mut form: FormRunOf[W], d: Int, u: Int, to: Int, share: Float64) raises:
    """`to` = u - share d."""
    form.step[FM_AXPY](form.unknowns, 4 * form.unknowns, d, u, to, _bits(-share))


def solve_vjp[W: DType](a: FnIntPtr, q: FnIntPtr, f: F5FloatPtr) raises -> Int:
    """The gradient of a number of a solution in what the solution was made from (module note)."""
    var who = String("solve_vjp")
    var opened = form_opened[W](a, q, who)
    var n = opened.unknowns
    var u = form_taken(opened, a, q, who, _A_STATE, String("u"))
    var g = form_taken(opened, a, q, who, _A_GRAD, String("grad"))
    var dofs = FemPart(0, 0)
    var marks = _held(opened, a, q, who, -1, dofs)
    _second_program(opened, a, q, who)
    opened.open_along()
    opened.open_back()
    var system = FormSystem[W](opened^, marks, True, q, f, who)
    var right = system.form.r.numbers(n)
    system.form.evaluate(u)
    _checked(system.form.r, who)
    system.linearize(u)
    system.form.step[FM_MASK](n, n, g, marks, right, 0)
    var solved = _answered(system, right, f[unsafe_offset=_F_LINEAR_RTOL])
    if not solved:
        raise Error("RuntimeError: mojolearn.fem.solve_vjp: the linear iteration did not reach linear_rtol in linear_maxiter products; another preconditioner "
                    + "or linear_solver='sparse' solves it")
    # lam with its sign: R's way back then gives every gradient as it is, and J^T (- lam) in the unknowns
    var back = system.form.r.numbers(n)
    var nothing = system.form.r.zero_numbers(n)
    _stepped(system.form, system.answer, nothing, right, 1.0)
    system.form.step[FM_MASK](n, n, right, marks, system.masked, 0)
    system.form.back(system.masked, back)
    var values = _arr(a, q, _A_VALUES)
    var values_bar = FemPart(0, 0)
    if dofs.count > 0 and values.given():
        var each = system.form.r.numbers(dofs.count)
        # (back is - J^T lam: what reached a held value is g + back)
        _stepped(system.form, back, nothing, system.image, 1.0)
        system.form.step[FM_TURN_BACK](dofs.count, 2 * dofs.count, g, system.image, dofs.at, each)
        values_bar = FemPart(each, dofs.count)
        if values.count() == 1 and dofs.count != 1:
            var words = system.form.r.m.take_words(dofs.count)
            system.form.r.step[FE_WIDE_SUM](dofs.count, dofs.count, each, 1, 1, words)  # (one number a row: the number as a 64-bit one)
            var total = system.form.r.m.take_words(1)
            system.form.r._fold(words, dofs.count, 1, 0, total)
            values_bar = system.form.r.narrow(total, 1)
    var names: List[String] = [String("values"), String("fields"), String("args"), String("points"), String("geometry")]
    var handle = gradients_answered(system.form, a, q, who, names^, values_bar, values)
    _ = system.answer  # (the solver's calls reached it by its address)
    return handle
