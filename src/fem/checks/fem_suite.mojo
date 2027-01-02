# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of the finite elements on the host (suite bodies only, `run_checks`; the TestSuite entry is
checks/native_tests/fem_check.mojo):

    the elements    of every cell and degree: function a is 1 at node a and 0 at the others; at a point inside, the
                    functions add up to 1 and their gradients to 0, and from degree 2 on the second derivatives with
                    the values of x_i x_j to that product's own
    the rules       the weights add up to the cell's volume; x^3 on the interval, x y on the triangle and x y z on the
                    tetrahedron are integrated exactly by the rule of that degree
    the order       -u'' = pi^2 sin(pi x) on (0, 1) with u = 0 at both ends, P1 on 8 and on 16 intervals, the source
                    interpolated at the vertices: the greatest error at a vertex falls by 4 (order 2) when the cells are
                    halved. The matrix and the vector are the run's own (fem/run.mojo), the constrained system fem.dirichlet_bc's
                    steps; the tridiagonal solve is three lines here.

Light: 24 unknowns at most."""
from std.math import sin
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from core.d64_words import D64_ZERO, dadd, dmul, dv, dw
from core.step_words import StepInt32s
from fem.reference import (
    FE_NODE_WORDS, FK_HEXAHEDRON, FK_INTERVAL, FK_TETRAHEDRON, FK_TRIANGLE, fe_basis, fe_basis_curve, fem_cell_shape, fem_element,
    fem_gauss_count, fem_is_simplex, fem_kind_name, fem_rule,
)
from fem.run import FemMatrix, FemPart, FemRun
from fem.words import FE_SOURCE, FE_STIFFNESS, FM_VERTEX

comptime _PI = 3.141592653589793


def _near(a: Float64, b: Float64, slack: Float64) -> Bool:
    return abs(a - b) <= slack


def _elements() raises:
    for kind in range(FK_HEXAHEDRON + 1):  # small-loop(the cells)
        for degree in range(1, 4 if fem_is_simplex(kind) else 3):  # small-loop(the degrees)
            var el = fem_element(kind, degree)
            var who = fem_kind_name(kind) + " of degree " + String(degree)
            var table = StepInt32s(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(el.nodes.unsafe_ptr())))
            for b in range(el.nb):  # small-loop(the nodes)
                for a in range(el.nb):  # small-loop(the functions)
                    var at = fe_basis(table, FE_NODE_WORDS * a, el.places[3 * b], el.places[3 * b + 1], el.places[3 * b + 2])
                    require(_near(dv(at[0]), 1.0 if a == b else 0.0, 1e-14), who + ": function " + String(a) + " at node " + String(b))
            # a point inside every cell: (1/5, 1/4, 3/10), less the coordinates the cell does not have
            var x = dw(0.2)
            var y = dw(0.25) if el.d > 1 else D64_ZERO
            var z = dw(0.3) if el.d > 2 else D64_ZERO
            var total = 0.0
            var slopes: List[Float64] = [0.0, 0.0, 0.0]
            for a in range(el.nb):  # small-loop(the functions)
                var at = fe_basis(table, FE_NODE_WORDS * a, x, y, z)
                total += dv(at[0])
                for k in range(el.d):  # small-loop(the axes)
                    slopes[k] += dv(at[1 + k])
            require(_near(total, 1.0, 1e-14), who + ": the functions add up to 1")
            for k in range(el.d):  # small-loop(the axes)
                require(_near(slopes[k], 0.0, 1e-13), who + ": the gradients add up to 0")
            if degree > 1:  # x_i x_j is in the space: with its values at the nodes the second derivatives add up to its own
                for pair in range(6):  # small-loop(the pairs of axes: 00, 11, 22, 01, 02, 12)
                    var one = pair if pair < 3 else (0 if pair < 5 else 1)
                    var two = pair if pair < 3 else (1 if pair == 3 else 2)
                    if two >= el.d:
                        continue
                    var curves: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    for a in range(el.nb):  # small-loop(the functions)
                        var at = fe_basis_curve(table, FE_NODE_WORDS * a, x, y, z)
                        for k in range(6):  # small-loop(the pairs)
                            curves[k] += dv(at[k]) * dv(el.places[3 * a + one]) * dv(el.places[3 * a + two])
                    for k in range(6):  # small-loop(the pairs)
                        var own = (2.0 if one == two else 1.0) if k == pair else 0.0
                        require(_near(curves[k], own, 1e-12), who + ": second derivative " + String(k) + " of the product " + String(pair))
            _ = len(el.nodes)  # read through its address above


def _rules() raises:
    var volumes: List[Float64] = [1.0, 0.5, 1.0, 1.0 / 6.0, 1.0]
    for kind in range(FK_HEXAHEDRON + 1):  # small-loop(the cells)
        var shape = fem_cell_shape(kind)
        var rule = fem_rule(shape, fem_gauss_count(shape, 3))
        var total = D64_ZERO
        var product = D64_ZERO
        for q in range(rule.count()):  # small-loop(the rule's points)
            total = dadd(total, rule.weights[q])
            var value = rule.points[3 * q]
            if kind != FK_INTERVAL:
                value = dmul(value, rule.points[3 * q + 1])
            if kind == FK_TETRAHEDRON or kind == FK_HEXAHEDRON:
                value = dmul(value, rule.points[3 * q + 2])
            if kind == FK_INTERVAL:
                value = dmul(value, dmul(value, value))
            product = dadd(product, dmul(rule.weights[q], value))
        require(_near(dv(total), volumes[kind], 1e-14), fem_kind_name(kind) + ": the weights add up to the volume")
        # x^3 on the interval 1/4; x y on the triangle 1/24, on the square 1/4; x y z on the tetrahedron 1/720, on the cube 1/8
        var exact: List[Float64] = [0.25, 1.0 / 24.0, 0.25, 1.0 / 720.0, 0.125]
        require(_near(dv(product), exact[kind], 1e-14), fem_kind_name(kind) + ": a monomial of degree 3 or less is integrated exactly")


def _error(n: Int) raises -> Float64:
    """The greatest error at a vertex of the P1 solution of the module note's problem on n intervals."""
    var el = fem_element(FK_INTERVAL, 1)
    var r = FemRun(el, el, 1, 2)
    var points = List[Float32]()
    var source = List[Float32]()
    var cells = List[Int32]()
    for k in range(n + 1):  # small-loop(the vertices: 17 at most)
        var x = Float64(k) / Float64(n)
        points.append(Float32(x))
        source.append(Float32(_PI * _PI * sin(_PI * x)))
    for k in range(n):  # small-loop(the cells)
        cells.append(Int32(k))
        cells.append(Int32(k + 1))
    var points_at = r.take(Int(points.unsafe_ptr()), n + 1, False)
    var cells_at = r.take(Int(cells.unsafe_ptr()), 2 * n, False)
    _ = len(points)  # read through their addresses above
    _ = len(cells)
    r.mesh(points_at, n + 1, cells_at, n)
    r.tagged_none()
    var a = r.matrix[FE_STIFFNESS]()
    var source_at = r.take(Int(source.unsafe_ptr()), n + 1, False)
    _ = len(source)
    r.coefficient(FM_VERTEX, source_at, 1)
    var b = r.vector[FE_SOURCE]()
    var ends: List[Int32] = [Int32(0), Int32(n)]
    var ends_at = r.put_ints(ends^)
    var held = r.constrained(a, b.at, FemPart(ends_at, 2), 0, 0)
    var offsets = r.m.run.ints(a.indptr, n + 2)
    var columns = r.m.run.ints(a.indices, a.nnz)
    var values = r.m.run.ints(held[0].at, a.nnz)
    var right = r.m.run.ints(held[1].at, n + 1)
    require(a.nnz == 3 * (n + 1) - 2, "the matrix of n intervals stores 3 (n + 1) - 2 entries")
    # the three diagonals, then the elimination
    var low = List[Float64](length=n + 1, fill=0.0)
    var mid = List[Float64](length=n + 1, fill=0.0)
    var high = List[Float64](length=n + 1, fill=0.0)
    var u = List[Float64](length=n + 1, fill=0.0)
    for row in range(n + 1):  # small-loop(the rows)
        u[row] = Float64(bitcast[DType.float32](right[row]))
        for e in range(Int(offsets[row]), Int(offsets[row + 1])):  # small-loop(a row's three entries)
            var value = Float64(bitcast[DType.float32](values[e]))
            var column = Int(columns[e])
            if column == row - 1:
                low[row] = value
            elif column == row:
                mid[row] = value
            else:
                high[row] = value
    for row in range(1, n + 1):  # small-loop(the rows)
        var factor = low[row] / mid[row - 1]
        mid[row] -= factor * high[row - 1]
        u[row] -= factor * u[row - 1]
    u[n] = u[n] / mid[n]
    for back in range(n):  # small-loop(the rows, upward)
        var row = n - 1 - back
        u[row] = (u[row] - high[row] * u[row + 1]) / mid[row]
    var worst = 0.0
    for k in range(n + 1):  # small-loop(the vertices)
        worst = max(worst, abs(u[k] - sin(_PI * Float64(k) / Float64(n))))
    return worst


def _order() raises:
    var coarse = _error(8)
    var fine = _error(16)
    require(coarse > 1e-4 and coarse < 3e-2, "8 intervals: the error is that of a mesh of h = 1/8, got " + String(coarse))
    var ratio = coarse / fine
    require(ratio > 3.4 and ratio < 4.6, "halving the cells divides the error by 4 (order 2), got " + String(ratio))


def run_checks() raises:
    _elements()
    _rules()
    _order()
