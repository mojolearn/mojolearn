# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST OF integrate.continuation AND integrate.bifurcation_point, read and checked once; and the answers as the call makes them.

  addresses  0 y0, 1 args, 2 period, 3 tangent0 (all float64)
  ints       array k's rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9, k = 0 .. 3
             40 fun's handle; 41 parameter; 42 parameter2 (-1: None); 43 kind (CK_*); 44 method (0 arclength, 1 natural); 45 predictor (0 tangent,
             1 secant); 46 direction; 47 max_steps; 48 max_corrections; 49 detect; 50 solver (0 direct, 1 krylov); 51 nev; 52 ode_method;
             53 the caller keeps the answers on the device; 54 whether p_min is given, 55 p_max; 56 gmres_restart; 57 gmres_maxiter; 58 eigs_ncv,
             59 eigs_maxiter (0: None); 60 whether tol_point is given
  floats     0 ds; 1 dsmin; 2 dsmax; 3 p_min; 4 p_max; 5 tol; 6 tol_stability; 7 rtol; 8 atol; 9 tol_point; 10 gmres_rtol

Every array is read where it lies. No state; once a call."""
from std.math import isinf
from continuation.cells import ContinuationCells
from continuation.systems import Settings
from continuation.words import CK_FOLD, CK_HOPF, CK_ORBIT, CT_BEGIN, CT_BEGIN_AT, CT_ROWS_IN, CT_RUN, CT_SQUARES, CtRow, ct_runs
from core.cell_call import CellCall
from core.d64_words import dw
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_F64, FN_I64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_shape_text

comptime CQ_ARRAYS = 4
comptime CA_Y0 = 0
comptime CA_ARGS = 1
comptime CA_PERIOD = 2
comptime CA_TANGENT = 3
comptime CQ_FUN = 40
comptime CQ_PARAMETER = 41
comptime CQ_SECOND = 42
comptime CQ_KIND = 43
comptime CQ_METHOD = 44
comptime CQ_PREDICTOR = 45
comptime CQ_DIRECTION = 46
comptime CQ_STEPS = 47
comptime CQ_CORRECTIONS = 48
comptime CQ_DETECT = 49
comptime CQ_SOLVER = 50
comptime CQ_NEV = 51
comptime CQ_ODE = 52
comptime CQ_THERE = 53
comptime CQ_LOW = 54
comptime CQ_HIGH = 55
comptime CQ_RESTART = 56
comptime CQ_MAXITER = 57
comptime CQ_NCV = 58
comptime CQ_EIGS_MAXITER = 59
comptime CQ_NEAR = 60
comptime CF_DS = 0
comptime CF_LEAST = 1
comptime CF_MOST = 2
comptime CF_LOW = 3
comptime CF_HIGH = 4
comptime CF_TOL = 5
comptime CF_STABLE = 6
comptime CF_RTOL = 7
comptime CF_ATOL = 8
comptime CF_NEAR = 9
comptime CF_GMRES_RTOL = 10

#: the least tolerance of an orbit's integration (integrate.forward_sensitivity's own) and, by it, of its correction
comptime CT_LEAST_RTOL = 1.2e-5
#: the least tolerance of a correction by float32 solves
comptime CT_LEAST_LARGE = 1e-9
#: a found point's place where tol_point is None: so many times tol, by an elimination in float64; and by float32 solves, whose error at a place delta
#: from a fold, where J has an eigenvalue of that size, is 6e-8 / delta of the step: 6e-4 at this one
comptime CT_NEAR_TOLS = 10.0
comptime CT_NEAR_LARGE = 1e-4
#: the distance of 1 from the next float32 number, in which the eigenvalues of a large state are made, and from the next float64 one
comptime CT_EPS = 1.1920928955078125e-07
comptime CT_EPS64 = 2.220446049250313e-16


def ct_refused(where: String, text: String) -> Error:
    return Error("ValueError: " + where + ": " + text)


struct Given(Movable):
    """An array of the request."""
    var x: FnArray
    var there: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int) raises:
        var x = fn_array(a, q, k, 10 * k, 10 * k + 9)
        var there = on_device_array(x)
        self.x = x^
        self.there = there

    def given(self) -> Bool:
        return self.x.given()

    def rows(self, wide: Int, batch: Int, name: String, what: String, where: String) raises -> Bool:
        """Whether the array has a row for each of `batch` problems, each of `wide` numbers; else it is one row for all."""
        var rank = self.x.rank()
        if rank == 1 and self.x.dims[0] == wide:
            return False
        if rank == 2 and self.x.dims[0] == batch and self.x.dims[1] == wide:
            return True
        raise ct_refused(where, name + " holds " + what + ", (" + String(wide) + ",), or a row of them for each branch, (" + String(batch) + ", "
            + String(wide) + "); got shape " + fn_shape_text(self.x.dims))


def _positive(f: FnF64Ptr, slot: Int, name: String, where: String) raises -> Float64:
    var value = f[unsafe_offset=slot]
    if not (value > 0.0) or isinf(value):
        raise ct_refused(where, name + " must be a positive finite number, got " + String(value))
    return value


struct Starts(Movable):
    """Where the problems of a call start, and their settings."""
    var where: String
    var y0: Given
    var args: Given
    var period: Given
    var tangent: Given
    var n: Int
    var k: Int
    var batch: Int
    #: y0 and args have no batch's axis, nor have the answers
    var single: Bool
    var there: Bool
    var kind: Int
    #: the places in args of the parameters that move
    var free: List[Int]

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, var where: String) raises:
        self.y0 = Given(a, q, CA_Y0)
        self.args = Given(a, q, CA_ARGS)
        self.period = Given(a, q, CA_PERIOD)
        self.tangent = Given(a, q, CA_TANGENT)
        self.kind = q[unsafe_offset=CQ_KIND]
        if not self.y0.given():
            raise Error("TypeError: " + where + ": y0 is required")
        if not self.args.given():
            raise Error("TypeError: " + where + ": args is required: the parameter that moves is one of its numbers")
        var rank = self.y0.x.rank()
        if rank < 1 or rank > 2 or self.y0.x.count() < 1:
            raise ct_refused(where, "y0 is one state, (n,), or a state for each branch, (B, n); got shape " + fn_shape_text(self.y0.x.dims))
        var ranked = self.args.x.rank()
        if ranked < 1 or ranked > 2 or self.args.x.count() < 1:
            raise ct_refused(where, "args holds the numbers of fun after t and y, (k,), or a row of them for each branch, (B, k); got shape "
                + fn_shape_text(self.args.x.dims))
        self.n = self.y0.x.dims[rank - 1]
        self.k = self.args.x.dims[ranked - 1]
        self.single = rank == 1 and ranked == 1
        self.batch = 1
        if rank == 2:
            self.batch = self.y0.x.dims[0]
        elif ranked == 2:
            self.batch = self.args.x.dims[0]
        self.there = self.y0.there or self.args.there or self.period.there or self.tangent.there or q[unsafe_offset=CQ_THERE] != 0
        self.free = List[Int]()
        self.free.append(_place(q[unsafe_offset=CQ_PARAMETER], self.k, String("parameter"), where))
        self.where = where^

    def second(mut self, q: FnIntPtr) raises:
        """parameter2, of a curve of folds or of Hopf points."""
        var asked = q[unsafe_offset=CQ_SECOND]
        if self.kind != CK_FOLD and self.kind != CK_HOPF:
            if asked != -1:
                raise ct_refused(self.where, "parameter2 is the second parameter of a curve of folds or of Hopf points; kind 'equilibrium' and "
                    + "'periodic_orbit' move one")
            return
        if asked == -1:
            raise ct_refused(self.where, "kind 'fold' and kind 'hopf' follow the point in two parameters: give parameter2")
        var place = _place(asked, self.k, String("parameter2"), self.where)
        if place == self.free[0]:
            raise ct_refused(self.where, "parameter and parameter2 are the same number of args")
        self.free.append(place)

    def laid[DEVICE: Bool](self, mut call: CellCall[ContinuationCells, DEVICE], p: Int, l: CtRow) raises -> Int:
        """The array of the problems' rows, before their first correction."""
        var state = call.room(self.batch * l.width)
        var full = self.y0.rows(self.n, self.batch, String("y0"), String("the state"), self.where)
        var src = call.given(self.y0.x.address, self.y0.x.count(), self.y0.there)
        call.run[CT_ROWS_IN](self.batch * self.n, 2, self._where_to(call, self.n, full, l.width, l.y), src, 0, 0, state)
        full = self.args.rows(self.k, self.batch, String("args"), String("the numbers of fun"), self.where)
        src = call.given(self.args.x.address, self.args.x.count(), self.args.there)
        call.run[CT_ROWS_IN](self.batch * self.k, 2, self._where_to(call, self.k, full, l.width, l.q), src, 0, 0, state)
        if self.period.given():
            var count = self.period.x.count()
            if count != 1 and count != self.batch:
                raise ct_refused(self.where, "period is one number, or one for each of the " + String(self.batch) + " branches; got shape "
                    + fn_shape_text(self.period.x.dims))
            src = call.given(self.period.x.address, count, self.period.there)
            var to = self._where_to(call, 1, count > 1, l.width, l.y + self.n)
            if self.kind == CK_HOPF:
                call.run[CT_ROWS_IN, 1](self.batch, 8, to, src, 0, 0, state)
            else:
                call.run[CT_ROWS_IN](self.batch, 2, to, src, 0, 0, state)
        if self.tangent.given():
            full = self.tangent.rows(self.n + 1, self.batch, String("tangent0"), String("a direction of the state, then of the parameter"), self.where)
            src = call.given(self.tangent.x.address, self.tangent.x.count(), self.tangent.there)
            call.run[CT_ROWS_IN](self.batch * (self.n + 1), 2, self._where_to(call, self.n + 1, full, l.width, l.t), src, 0, 0, state)
            var runs = ct_runs(l.size)
            var squares = call.room(self.batch * runs)
            call.run[CT_SQUARES](self.batch * runs, 2 * min(l.size, CT_RUN), p, state, 0, 0, squares)
            call.run[CT_BEGIN, 1](self.batch, 32 + runs, p, squares, 0, 0, state)
            call.run[CT_BEGIN_AT, 1](self.batch * l.size, 8, p, 0, 0, 0, state)
        else:
            call.run[CT_BEGIN](self.batch, 32, p, 0, 0, 0, state)
            call.run[CT_BEGIN_AT](self.batch * l.size, 4, p, 0, 0, 0, state)
        return state

    def _where_to[DEVICE: Bool](self, mut call: CellCall[ContinuationCells, DEVICE], wide: Int, full: Bool, width: Int, at: Int) raises -> Int:
        return call.says([UInt64(wide), UInt64(1 if full else 0), UInt64(width), UInt64(at)])

    def shape(self, tail: List[Int]) -> List[Int]:
        """An answer's shape: a branch's own, a batch's axis before it where there is one."""
        var made = List[Int]()
        if not self.single:
            made.append(self.batch)
        made.extend(tail.copy())
        return made^


def _place(asked: Int, k: Int, name: String, where: String) raises -> Int:
    var place = asked + k if asked < 0 else asked
    if place < 0 or place >= k:
        raise ct_refused(where, name + " is a place in args, which holds " + String(k) + " numbers; got " + String(asked))
    return place


def settings_of(q: FnIntPtr, f: FnF64Ptr, kind: Int, n: Int, where: String) raises -> Settings:
    """A branch's settings, of a state of n numbers."""
    var tol = _positive(f, CF_TOL, String("tol"), where)
    var large = q[unsafe_offset=CQ_SOLVER] != 0
    if kind == CK_ORBIT:  # (what an orbit's return, and its derivative, are good to)
        tol = max(tol, 4.0 * max(f[unsafe_offset=CF_RTOL], CT_LEAST_RTOL))
    elif large:
        tol = max(tol, CT_LEAST_LARGE)
    var corrections = q[unsafe_offset=CQ_CORRECTIONS]
    if corrections < 1:
        raise ct_refused(where, "max_corrections must be at least 1, got " + String(corrections))
    var s = Settings(tol, corrections)
    s.near = CT_NEAR_LARGE if large else CT_NEAR_TOLS * tol
    if q[unsafe_offset=CQ_NEAR] != 0:
        s.near = _positive(f, CF_NEAR, String("tol_point"), where)
    s.rounding = Float64(n) * CT_EPS64 + tol  # (continuation/cells_point.mojo STABILITY; of a large state continuation/large.mojo's)
    s.step = _positive(f, CF_DS, String("ds"), where)
    s.least = _positive(f, CF_LEAST, String("dsmin"), where)
    s.most = _positive(f, CF_MOST, String("dsmax"), where)
    if not (s.least <= s.step and s.step <= s.most):
        raise ct_refused(where, "ds must lie between dsmin and dsmax, got " + String(s.least) + ", " + String(s.step) + ", " + String(s.most))
    if q[unsafe_offset=CQ_LOW] != 0:
        s.low = dw(f[unsafe_offset=CF_LOW])
    if q[unsafe_offset=CQ_HIGH] != 0:
        s.high = dw(f[unsafe_offset=CF_HIGH])
    if q[unsafe_offset=CQ_LOW] != 0 and q[unsafe_offset=CQ_HIGH] != 0 and not (f[unsafe_offset=CF_LOW] < f[unsafe_offset=CF_HIGH]):
        raise ct_refused(where, "p_min must be below p_max, got " + String(f[unsafe_offset=CF_LOW]) + " and " + String(f[unsafe_offset=CF_HIGH]))
    s.stable = f[unsafe_offset=CF_STABLE]
    if not (s.stable >= 0.0) or isinf(s.stable):
        raise ct_refused(where, "tol_stability must be a finite number of at least 0, got " + String(s.stable))
    s.stable += tol
    s.points = q[unsafe_offset=CQ_STEPS] + 1
    if s.points < 2:
        raise ct_refused(where, "max_steps must be at least 1, got " + String(s.points - 1))
    s.direction = q[unsafe_offset=CQ_DIRECTION]
    if s.direction != 1 and s.direction != -1:
        raise ct_refused(where, "direction must be 1 or -1, got " + String(s.direction))
    s.natural = q[unsafe_offset=CQ_METHOD] != 0
    s.secant = q[unsafe_offset=CQ_PREDICTOR] != 0
    return s^


struct Answers(Movable):
    """The fields of a call, on the device where it was lent an array there."""
    var fields: FnResult
    var lent: LentAnswers

    def __init__(out self, there: Bool):
        self.fields = FnResult(List[String](), List[Int]())
        self.lent = LentAnswers(there)

    def ask[DEVICE: Bool](mut self, mut call: CellCall[ContinuationCells, DEVICE], var name: String, shape: List[Int], whole: Bool = False) raises -> Int:
        """One more field, float64 numbers or `whole` int64 ones, as an array of the call."""
        var which = self.fields.named(name^, FN_I64 if whole else FN_F64)
        var count = 1
        for k in range(len(shape)):  # small-loop(the field's axes)
            count *= shape[k]
        var dtype = FN_I64 if whole else FN_F64
        var address = self.lent.alloc(self.fields, which, shape)
        return call.asked(address, count, self.lent.there, dtype)

    def end[DEVICE: Bool](mut self, mut call: CellCall[ContinuationCells, DEVICE]) raises:
        """The one wait; the device's words are the RESULT's from here on."""
        call.finish()
        self.lent.give(self.fields)

    def mint(mut self, result: Int) raises:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = self.fields.mint()
