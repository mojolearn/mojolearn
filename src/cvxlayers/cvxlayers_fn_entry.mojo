# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.cvxlayers behind the C interface: the table "mojolearn.cvxlayers.functions.v1" (core/schema/functions/cvxlayers.json).

  1 cone_program               A, b, c, P with the cones z, l, q
  2 quadratic_program          Q, q, A, b, G, h
  3 linear_program             c, A, b, G, h and the weight of |x|^2 / 2
  4 constrained_least_squares  C, d, A, b, G, h
  5 project_polytope           v, A, b, G, h
  6 cone_program_vjp           the gradient of a cone program's solution
  7 project_simplex            a line of numbers onto the simplex of a radius (sparsemax: radius 1)
  8 project_box                a number into its bounds

THE REQUEST (CVX_FN_ADDRESSES, _INTS, _FLOATS). Arrays are float32 but the cones' sizes (int32, host). Array k: address k, its rank int k, its
extents from int 16 + 8 k, its dtype word int 120 + k (the device bit of a lent one among it).

BATCHES. Every array of a program is one problem's or has one more axis, the batch, in front; those without it are every problem's. The answers
have the batch's axis where some array has it. The answers of a call that was lent an array stay on the device, the statuses too: nothing of a
solve is read home but the words by which a large problem's launches are counted (cvxlayers/device.mojo).

Python-free; no state; each function of this file once a call."""
from std.math import isfinite
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_ints, f5_mint, f5_rank_shape, f5_shape_text, f5_words32,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from cvxlayers.device import box_on_device, programs_on_device, simplex_on_device
from cvxlayers.host import box_on_host, programs_on_host, simplex_on_host
from cvxlayers.request import (
    CvArray, CvFields, CvRequest, G_A, G_B, G_C, G_G, G_GS, G_GX, G_GY, G_H, G_P, G_S, G_X, G_Y,
)
from cvxlayers.words import (
    CvShape, FORM_IDENTITY, FORM_MATRIX, FORM_NEAREST, FORM_SQUARES, PW_FORM, PW_GIVEN, PW_JOIN, PW_K, PW_L, PW_M, PW_MAXIT, PW_N, PW_ROWS,
    PW_SA, PW_SB, PW_SC, PW_SG, PW_SGS, PW_SGX, PW_SGY, PW_SH, PW_SP, PW_SS, PW_SX, PW_SY, PW_Z,
)

comptime CVX_FN_ABI = "mojolearn.cvxlayers.functions.v1"
comptime CVX_FN_CONE = 1
comptime CVX_FN_QUADRATIC = 2
comptime CVX_FN_LINEAR = 3
comptime CVX_FN_SQUARES = 4
comptime CVX_FN_POLYTOPE = 5
comptime CVX_FN_VJP = 6
comptime CVX_FN_SIMPLEX = 7
comptime CVX_FN_BOX = 8
comptime CVX_FN_OPERATION_COUNT = 9  # one past the highest code
comptime CVX_FN_OPERATIONS = "1 cone_program -;2 quadratic_program -;3 linear_program -;4 constrained_least_squares -;5 project_polytope -;6 cone_program_vjp -;7 project_simplex -;8 project_box -"
comptime CVX_FN_ADDRESSES = 13
comptime CVX_FN_INTS = 138
comptime CVX_FN_FLOATS = 3

# ---- the request: arrays 0 .. 11 are cvxlayers/request.mojo G_*; project_simplex's v is 0, project_box's v, lower and upper 0, 2 and 3
comptime A_CONES = 12
comptime I_EXTENTS = 16
comptime I_DTYPE = 120
comptime I_Z = 133
comptime I_L = 134         # -1: the rows that are left
comptime I_MAX_ITER = 135
comptime I_DIM = 136
comptime I_NAME = 137      # project_simplex: 1 under the name sparsemax
comptime F_EPS = 0
comptime F_WEIGHT = 1
comptime F_RADIUS = 2

comptime _MOST_ITERATIONS = 1000
comptime _MOST = 2147483647


struct _Reader(Movable):
    """The program's arrays of one call, and the batch they agree on."""
    var a: F5IntPtr
    var q: F5IntPtr
    var where: String
    #: 0: no array has the batch's axis
    var batch: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, var where: String):
        self.a = a
        self.q = q
        self.where = where^
        self.batch = 0

    def shape(self, k: Int) raises -> List[Int]:
        return f5_rank_shape(self.q, k, I_EXTENTS + 8 * k)

    def given(self, k: Int) -> Bool:
        return self.a[unsafe_offset=k] != 0

    def need(self, k: Int, name: String) raises:
        if not self.given(k):
            raise Error("TypeError: " + self.where + ": " + name + " is required")

    def array(self, k: Int) raises -> CvArray:
        """The array as it lies."""
        if not self.given(k):
            return CvArray(0, 0, False)
        return CvArray(self.a[unsafe_offset=k], f5_count(self.shape(k)), on_device(self.q[unsafe_offset=I_DTYPE + k]))

    def core(mut self, k: Int, axes: Int, name: String, form: String) raises -> List[Int]:
        """The array's last `axes` extents; an axis before them is the batch."""
        var shape = self.shape(k)
        if len(shape) != axes and len(shape) != axes + 1:
            raise Error("ValueError: " + self.where + ": " + name + " must be " + form + ", or a batch of them with one axis more in front, got shape "
                        + f5_shape_text(shape))
        if len(shape) == axes:
            return shape^
        if shape[0] < 1:
            raise Error("ValueError: " + self.where + ": " + name + " is a batch of no problems, shape " + f5_shape_text(shape))
        if self.batch != 0 and self.batch != shape[0]:
            raise Error("ValueError: " + self.where + ": " + name + " has a batch of " + String(shape[0]) + " problems where another array has one of "
                        + String(self.batch))
        self.batch = shape[0]
        var rest = List[Int]()
        for i in range(axes):  # small-loop(the array's axes)
            rest.append(shape[i + 1])
        return rest^

    def vector(mut self, k: Int, n: Int, name: String, what: String) raises:
        """An array of n numbers a problem."""
        self.need(k, name)
        var form = "(" + String(n) + ",)" + what
        var shape = self.core(k, 1, name, form)
        if shape[0] != n:
            raise Error("ValueError: " + self.where + ": " + name + " must be " + form + ", got " + String(shape[0]) + " numbers")

    def rows(mut self, k: Int, side: Int, n: Int, name: String, side_name: String) raises -> Int:
        """The rows of a matrix with n columns whose right side is array `side` (negative: it has none); 0 where neither is given."""
        if not self.given(k):
            if side >= 0 and self.given(side):
                raise Error("ValueError: " + self.where + ": " + side_name + " is given without " + name)
            return 0
        var shape = self.core(k, 2, name, String("(rows, ") + String(n) + ")")
        if shape[1] != n:
            raise Error("ValueError: " + self.where + ": " + name + " must have a column for each of the " + String(n) + " variables, got "
                        + String(shape[1]))
        if side >= 0:
            self.vector(side, shape[0], side_name, String(", a number for each row of ") + name)
        return shape[0]

    def step(self, k: Int, axes: Int) raises -> Int:
        """The numbers between two problems of the array: 0 where every problem reads the same one."""
        if not self.given(k):
            return 0
        var shape = self.shape(k)
        var apart = f5_count(shape) // shape[0] if len(shape) == axes + 1 else 0
        return apart

    def answer(self, extents: List[Int]) -> List[Int]:
        """The shape of an answer of `extents` a problem."""
        var shape = List[Int]()
        if self.batch != 0:
            shape.append(self.batch)
        for i in range(len(extents)):  # small-loop(the answer's axes)
            shape.append(extents[i])
        return shape^


def _whole(q: F5IntPtr, k: Int, least: Int, most: Int, name: String, where: String) raises -> Int:
    var v = q[unsafe_offset=k]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def _cones(a: F5IntPtr, q: F5IntPtr, m: Int, where: String, mut sizes: List[Int]) raises -> Tuple[Int, Int]:
    """The rows of the zero cone and of the nonnegative one, and each second-order cone's into `sizes`."""
    var z = _whole(q, I_Z, 0, _MOST, "z", where)
    var used = z
    if a[unsafe_offset=A_CONES] != 0:
        var shape = f5_rank_shape(q, A_CONES, I_EXTENTS + 8 * A_CONES)
        if len(shape) > 1:
            raise Error("ValueError: " + where + ": q must be the rows of each second-order cone, (k,), got shape " + f5_shape_text(shape))
        var words = f5_words32(a[unsafe_offset=A_CONES])
        for i in range(f5_count(shape)):  # small-loop(the cones)
            var size = Int(words[unsafe_offset=i])
            if size < 1:
                raise Error("ValueError: " + where + ": a second-order cone has at least one row, got " + String(size) + " in q")
            sizes.append(size)
            used += size
    var l = q[unsafe_offset=I_L]
    if l < -1:
        raise Error("ValueError: " + where + ": l must be 0 or more, or None, got " + String(l))
    if l == -1:
        l = m - used
    if l < 0 or used + l != m:
        raise Error("ValueError: " + where + ": the cones z, l and q have " + String(used + max(l, 0)) + " rows and A has " + String(m))
    return (z, l)


def _planned(mut r: CvRequest, reader: _Reader, form: Int, rows: Int, join: Bool) raises:
    """The plan's words that every call has, and the arrays of the program."""
    var g = r.g
    r.says(PW_N, g.n)
    r.says(PW_Z, g.z)
    r.says(PW_L, g.l)
    r.says(PW_K, g.k)
    r.says(PW_M, g.m)
    r.says(PW_FORM, form)
    r.says(PW_ROWS, rows)
    r.says(PW_JOIN, 1 if join else 0)
    r.says(PW_SP, reader.step(G_P, 2))
    r.says(PW_SC, reader.step(G_C, 1))
    r.says(PW_SA, reader.step(G_A, 2))
    r.says(PW_SB, reader.step(G_B, 1))
    r.says(PW_SG, reader.step(G_G, 2))
    r.says(PW_SH, reader.step(G_H, 1))
    for k in range(G_H + 1):  # small-loop(the program's arrays)
        r.given[k] = reader.array(k)


def _bounds_of(n: Int, m: Int, reader: _Reader) raises:
    if n < 1:
        raise Error("ValueError: " + reader.where + ": the program has no variable")
    if (n + m) * (n + m) > _MOST:
        raise Error("ValueError: " + reader.where + ": the program's system has more than 2147483647 numbers (" + String(n) + " variables, "
                    + String(m) + " rows)")


def _solve(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, var where: String, result: Int) raises:
    """The five programs."""
    var reader = _Reader(a, q, where^)
    var form = FORM_MATRIX
    var n = 0
    var count = 0  # C's rows
    if operation == CVX_FN_CONE or operation == CVX_FN_LINEAR:
        reader.need(G_C, "c")
        n = reader.core(G_C, 1, "c", "(n,), a number for each variable")[0]
        if operation == CVX_FN_LINEAR or not reader.given(G_P):
            form = FORM_IDENTITY
    elif operation == CVX_FN_QUADRATIC:
        reader.need(G_P, "Q")
        n = reader.core(G_P, 2, "Q", "(n, n)")[1]
    elif operation == CVX_FN_SQUARES:
        reader.need(G_P, "C")
        var shape = reader.core(G_P, 2, "C", "(rows, n)")
        count = shape[0]
        n = shape[1]
        form = FORM_SQUARES
        reader.vector(G_C, count, "d", ", a number for each row of C")
    else:
        reader.need(G_C, "v")
        n = reader.core(G_C, 1, "v", "(n,), a point")[0]
        form = FORM_NEAREST
    if form == FORM_MATRIX:
        var name = String("Q") if operation == CVX_FN_QUADRATIC else String("P")
        var shape = reader.core(G_P, 2, name, "(n, n)")
        if shape[0] != n or shape[1] != n:
            raise Error("ValueError: " + reader.where + ": " + name + " must be (" + String(n) + ", " + String(n) + "), got " + f5_shape_text(shape))
        if operation == CVX_FN_QUADRATIC:
            reader.vector(G_C, n, "q", ", a number for each variable")
    var join = operation == CVX_FN_CONE
    var z: Int
    var l: Int
    var sizes = List[Int]()
    if join:
        reader.need(G_A, "A")
        var m = reader.rows(G_A, G_B, n, "A", "b")
        var split = _cones(a, q, m, reader.where, sizes)
        z = split[0]
        l = split[1]
    else:
        z = reader.rows(G_A, G_B, n, "A", "b")
        l = reader.rows(G_G, G_H, n, "G", "h")
    var m = z + l
    for i in range(len(sizes)):  # small-loop(the cones)
        m += sizes[i]
    _bounds_of(n, m, reader)
    var eps = f[unsafe_offset=F_EPS]
    if not (eps > 0.0) or not (eps <= 0.01):
        raise Error("ValueError: " + reader.where + ": eps must be above 0 and at most 0.01, got " + String(eps))
    var r = CvRequest(CvShape(n, z, l, len(sizes), m), sizes, max(reader.batch, 1))
    _planned(r, reader, form, count, join)
    r.eps = eps
    r.iterations = _whole(q, I_MAX_ITER, 1, _MOST_ITERATIONS, "max_iter", reader.where)
    r.says(PW_MAXIT, r.iterations)
    if operation == CVX_FN_LINEAR:
        r.weight = f[unsafe_offset=F_WEIGHT]
        if not isfinite(r.weight) or r.weight < 0.0:
            raise Error("ValueError: " + reader.where + ": regularization must be 0 or more, got " + String(r.weight))
    elif operation == CVX_FN_POLYTOPE:
        r.weight = 1.0
    var fields = CvFields(r.there())
    r.answers.append(fields.add("x", reader.answer([n])))
    if join:
        r.answers.append(fields.add("y", reader.answer([m])))
        r.answers.append(CvArray(0, 0, False))
        r.answers.append(fields.add("s", reader.answer([m])))
    else:
        r.answers.append(fields.add("nu", reader.answer([z])))
        r.answers.append(fields.add("lam", reader.answer([l])))
        r.answers.append(fields.add("slacks", reader.answer([l])))
    var one = List[Int]()
    r.answers.append(fields.add("objective", reader.answer(one)))
    r.answers.append(fields.add("status", reader.answer(one), True))
    r.answers.append(fields.add("iterations", reader.answer(one), True))
    r.answers.append(fields.add("differentiable", reader.answer(one), True))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        programs_on_host[False](r)
    else:
        programs_on_device[False](r)
    var own = fields.hand()
    f5_mint(own^, result)


def _pull(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """cone_program_vjp."""
    var reader = _Reader(a, q, String("mojolearn.cvxlayers.cone_program_vjp"))
    reader.need(G_A, "A")
    reader.need(G_X, "x")
    var n = reader.core(G_X, 1, "x", "(n,), a solution")[0]
    var m = reader.rows(G_A, -1, n, "A", "")
    reader.vector(G_Y, m, "y", ", a multiplier for each row of A")
    reader.vector(G_S, m, "s", ", a slack for each row of A")
    var given = 0
    if reader.given(G_GX):
        reader.vector(G_GX, n, "grad_x", ", as x")
        given |= 1
    if reader.given(G_GY):
        reader.vector(G_GY, m, "grad_y", ", as y")
        given |= 2
    if reader.given(G_GS):
        reader.vector(G_GS, m, "grad_s", ", as s")
        given |= 4
    if given == 0:
        raise Error("TypeError: " + reader.where + ": one of grad_x, grad_y and grad_s is required")
    var form = FORM_IDENTITY
    if reader.given(G_P):
        var shape = reader.core(G_P, 2, "P", "(n, n)")
        if shape[0] != n or shape[1] != n:
            raise Error("ValueError: " + reader.where + ": P must be (" + String(n) + ", " + String(n) + "), got " + f5_shape_text(shape))
        form = FORM_MATRIX
        given |= 8
    var sizes = List[Int]()
    var split = _cones(a, q, m, reader.where, sizes)
    _bounds_of(n, m, reader)
    var r = CvRequest(CvShape(n, split[0], split[1], len(sizes), m), sizes, max(reader.batch, 1))
    _planned(r, reader, form, 0, True)
    r.says(PW_GIVEN, given)
    r.says(PW_SX, reader.step(G_X, 1))
    r.says(PW_SY, reader.step(G_Y, 1))
    r.says(PW_SS, reader.step(G_S, 1))
    r.says(PW_SGX, reader.step(G_GX, 1))
    r.says(PW_SGY, reader.step(G_GY, 1))
    r.says(PW_SGS, reader.step(G_GS, 1))
    for k in range(G_X, G_GS + 1):  # small-loop(the solution and the gradients)
        r.given[k] = reader.array(k)
    var fields = CvFields(r.there())
    r.answers.append(fields.add("grad_A", reader.answer([m, n])))
    r.answers.append(fields.add("grad_b", reader.answer([m])))
    r.answers.append(fields.add("grad_c", reader.answer([n])))
    if form == FORM_MATRIX:
        r.answers.append(fields.add("grad_P", reader.answer([n, n])))
    else:
        r.answers.append(CvArray(0, 0, False))
    var one = List[Int]()
    r.answers.append(fields.add("status", reader.answer(one), True))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        programs_on_host[True](r)
    else:
        programs_on_device[True](r)
    var own = fields.hand()
    f5_mint(own^, result)


def _simplex(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """project_simplex and sparsemax."""
    var named = q[unsafe_offset=I_NAME] == 1
    var where = String("mojolearn.cvxlayers.sparsemax") if named else String("mojolearn.cvxlayers.project_simplex")
    var reader = _Reader(a, q, where^)
    var name = String("input") if named else String("v")
    reader.need(G_P, name)
    var shape = reader.shape(G_P)
    var rank = len(shape)
    var dim = q[unsafe_offset=I_DIM]
    if rank < 1:
        raise Error("ValueError: " + reader.where + ": " + name + " must have at least one axis")
    if dim < -rank or dim >= rank:
        raise Error("ValueError: " + reader.where + ": dim must be from " + String(-rank) + " to " + String(rank - 1) + ", got " + String(dim))
    if dim < 0:
        dim += rank
    var radius = f[unsafe_offset=F_RADIUS]
    if not isfinite(radius) or not (radius > 0.0):
        raise Error("ValueError: " + reader.where + ": radius must be a number above 0, got " + String(radius))
    if shape[dim] < 1:
        raise Error("ValueError: " + reader.where + ": the axis is empty, shape " + f5_shape_text(shape))
    var step = 1
    for k in range(dim + 1, rank):  # small-loop(the array's axes)
        step *= shape[k]
    var v = reader.array(G_P)
    var fields = CvFields(v.there)
    var x = fields.add("x", shape)
    if v.count > 0:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            simplex_on_host(v, x, step, shape[dim], radius)
        else:
            simplex_on_device(v, x, step, shape[dim], radius)
    var own = fields.hand()
    f5_mint(own^, result)


def _box(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """project_box."""
    var reader = _Reader(a, q, String("mojolearn.cvxlayers.project_box"))
    reader.need(G_P, "v")
    reader.need(G_A, "lower")
    reader.need(G_B, "upper")
    var shape = reader.shape(G_P)
    var v = reader.array(G_P)
    var last = shape[len(shape) - 1] if len(shape) > 0 else 1
    for k in range(2):  # small-loop(the two bounds)
        var bound = reader.shape(G_A + k)
        var count = f5_count(bound)
        var fits = count == 1 or (len(bound) == 1 and count == last) or f5_shape_text(bound) == f5_shape_text(shape)
        if not fits:
            var name = String("lower") if k == 0 else String("upper")
            raise Error("ValueError: " + reader.where + ": " + name + " must be one number, (" + String(last)
                        + ",) for v's last axis, or of v's shape " + f5_shape_text(shape) + ", got " + f5_shape_text(bound))
    var lower = reader.array(G_A)
    var upper = reader.array(G_B)
    var fields = CvFields(v.there or lower.there or upper.there)
    var x = fields.add("x", shape)
    if v.count > 0:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            box_on_host(v, lower, upper, x)
        else:
            box_on_device(v, lower, upper, x)
    var own = fields.hand()
    f5_mint(own^, result)


def cvxlayers_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                          sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.cvxlayers.functions.v1" (module note)."""
    try:
        if na != CVX_FN_ADDRESSES or np != CVX_FN_INTS or nf != CVX_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn cvxlayers entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == CVX_FN_CONE:
            _solve(operation, a, q, f, String("mojolearn.cvxlayers.cone_program"), result)
        elif operation == CVX_FN_QUADRATIC:
            _solve(operation, a, q, f, String("mojolearn.cvxlayers.quadratic_program"), result)
        elif operation == CVX_FN_LINEAR:
            _solve(operation, a, q, f, String("mojolearn.cvxlayers.linear_program"), result)
        elif operation == CVX_FN_SQUARES:
            _solve(operation, a, q, f, String("mojolearn.cvxlayers.constrained_least_squares"), result)
        elif operation == CVX_FN_POLYTOPE:
            _solve(operation, a, q, f, String("mojolearn.cvxlayers.project_polytope"), result)
        elif operation == CVX_FN_VJP:
            _pull(a, q, result)
        elif operation == CVX_FN_SIMPLEX:
            _simplex(a, q, f, result)
        elif operation == CVX_FN_BOX:
            _box(a, q, result)
        else:
            raise Error("RuntimeError: mojolearn cvxlayers entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
