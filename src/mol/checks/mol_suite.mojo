# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of the method of lines on the host (suite bodies only, `run_checks`; the TestSuite entry is checks/native_tests/mol_check.mojo):

    the ghosts      of every boundary condition, as the numbers they are made of, by hand
    the stencils    the centred weights of equal and of unequal spacing, and when nodes are equally spaced
    the places      the structure of a second derivative between given values and on a ring; and beside the Jacobian of the program itself

The programs made of them are run by the verify tests (core/schema/verify_lanes.d/pde_lines_s9.json)."""
from autograd.program_literals import ProgramLiterals
from checks.native_tests.testsuite_cases import require
from core.d64_words import D64, D64_ONE, D64_ZERO, dv, dw
from mol.build import MolPrograms, mol_program
from mol.places import MolPlaces
from mol.record import MolGiven
from mol.statement import MolStatement, mol_term
from mol.stencils import MolAxis, MolEnd
from mol.words import END_DIRICHLET, END_NEUMANN, END_OPEN, END_PERIODIC, END_ROBIN, SCHEME_UPWIND3
from usermodel.arith import ufp
from usermodel.eval import um_jacobian_column, um_outputs, um_scratch_words
from usermodel.lower import UmRecord


def _words(values: List[Float64]) -> List[D64]:
    var made = List[D64]()
    for k in range(len(values)):  # small-loop(a few numbers)
        made.append(dw(values[k]))
    return made^


def _same(found: List[D64], wanted: List[Float64], what: String) raises:
    require(len(found) == len(wanted), what + ": " + String(len(found)) + " numbers")
    for k in range(len(wanted)):  # small-loop(a few numbers)
        require(abs(dv(found[k]) - wanted[k]) <= 1e-13, what + ": number " + String(k) + " is " + String(dv(found[k])))


def check_ghosts() raises:
    """One ghost by the parabola through the condition and two nodes. Nodes 1, 2, 3 and the value at 0: the ghost is the value. Nodes 0, 1, 2
    and the slope g outward at 0: u_1 + 2 g. There with du/dn + 2 u = g: u_1 + 2 (g - 2 u_0). Nodes 1/2, 3/2, 5/2 and the value at 0: Lagrange's
    parabola at -1/2, 8/3 g - 2 u_0 + u_1 / 3. Open: the line, 2 u_0 - u_1. At the high end the same numbers, mirrored."""
    var inner = _words([1.0, 2.0, 3.0])
    var given = MolEnd(END_DIRICHLET, dw(0.0), D64_ZERO)
    var far = MolEnd(END_DIRICHLET, dw(4.0), D64_ZERO)
    var a = MolAxis(inner, given, far, 1, 2, "check", "x")
    _same(a.low.c, [0.0, 0.0], "a value on the ghost")
    _same(a.low.g, [1.0], "a value on the ghost, its share")
    _same(a.e, [0.0, 1.0, 2.0, 3.0, 4.0], "the places")
    require(a.uniform and dv(a.step) == 1.0, "equal spacing with the boundaries as ghosts")
    var on = _words([0.0, 1.0, 2.0])
    var b = MolAxis(on, MolEnd(END_NEUMANN, dw(0.0), D64_ZERO), MolEnd(END_ROBIN, dw(2.0), dw(2.0)), 1, 2, "check", "x")
    _same(b.low.c, [0.0, 1.0], "a slope")
    _same(b.low.g, [2.0], "a slope, its share")
    _same(b.high.c, [1.0, -4.0], "a mixed condition at the high end")
    _same(b.high.g, [2.0], "a mixed condition, its share")
    var cells = _words([0.5, 1.5, 2.5])
    var c = MolAxis(cells, given, MolEnd(END_OPEN, dw(2.5), D64_ZERO), 1, 2, "check", "x")
    _same(c.low.c, [-2.0, 1.0 / 3.0], "a value between two nodes")
    _same(c.low.g, [8.0 / 3.0], "a value between two nodes, its share")
    var d = MolAxis(on, MolEnd(END_OPEN, dw(0.0), D64_ZERO), MolEnd(END_OPEN, dw(2.0), D64_ZERO), 1, 1, "check", "x")
    _same(d.low.c, [2.0, -1.0], "an open end")
    _same(d.high.c, [-1.0, 2.0], "an open end, the high one")
    require(not d.low.asks(), "an open end has no value")


def check_stencils() raises:
    """u_xx to order 4 on nodes half a unit apart: (-1, 16, -30, 16, -1) / 12 times 4. u_x at 1 among 0, 1, 2 and at 2 among 1, 2, 4."""
    var period = MolEnd(END_PERIODIC, dw(0.0), D64_ZERO)
    var ring = MolAxis(_words([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]), period, MolEnd(END_PERIODIC, dw(3.0), D64_ZERO), 2, 2, "check", "x")
    _same(ring.centred(2, 2), [-1.0 / 3.0, 16.0 / 3.0, -10.0, 16.0 / 3.0, -1.0 / 3.0], "u_xx to order 4")
    var uneven = MolAxis(_words([1.0, 2.0]), MolEnd(END_DIRICHLET, dw(0.0), D64_ZERO), MolEnd(END_DIRICHLET, dw(4.0), D64_ZERO), 1, 1, "check",
                         "x")
    require(not uneven.uniform, "0, 1, 2, 4 are not equally spaced")
    _same(uneven.centred(1, 1), [-0.5, 0.0, 0.5, -2.0 / 3.0, 0.5, 1.0 / 6.0], "u_x of unequal spacing")


def check_five_uneven_nodes() raises:
    """The derivatives at 0 of the quartic through -2, -1, 0, 1 and 3, by Lagrange's products written out: that of the place -1, for one, is
    z (z + 2) (z - 1) (z - 3) / -8 = (z^4 - 2 z^3 - 5 z^2 + 6 z) / -8, whose slope at 0 is -3/4 and whose second derivative 5/4. The nodes are a period
    of 12, so that no end is near: 0 is the third."""
    var x = _words([-2.0, -1.0, 0.0, 1.0, 3.0])
    var axis = MolAxis(x, MolEnd(END_PERIODIC, dw(-2.0), D64_ZERO), MolEnd(END_PERIODIC, dw(10.0), D64_ZERO), 2, 2, "check", "x")
    require(not axis.uniform, "-2, -1, 0, 1, 3 are not equally spaced")
    var slopes = axis.centred(1, 2)
    var curves = axis.centred(2, 2)
    var slope = List[D64]()
    var curve = List[D64]()
    for k in range(5):  # small-loop(the third node's weights)
        slope.append(slopes[10 + k])
        curve.append(curves[10 + k])
    _same(slope, [1.0 / 10.0, -3.0 / 4.0, 1.0 / 6.0, 1.0 / 2.0, -1.0 / 60.0], "u_x by five uneven places")
    _same(curve, [-1.0 / 15.0, 5.0 / 4.0, -7.0 / 3.0, 7.0 / 6.0, -1.0 / 60.0], "u_xx by five uneven places")


def check_spacing() raises:
    """Steps of 1/10 and 2/10 far from 0 are not equal, though float32 numbers of that size are 1/16 apart. Steps of 8 and 9 units in the last place
    of a float32 number at 1 are, where the nodes are float32 numbers, and are not where they are not."""
    var far = _words([1000000.0, 1000000.1, 1000000.3])
    var open = MolEnd(END_OPEN, dw(0.0), D64_ZERO)
    var a = MolAxis(far, open, open, 1, 1, "check", "x")
    require(not a.uniform, "0.1 and 0.2 apart")
    var fine = _words([1.0, 1.00000095367431640625, 1.00000202655792236328125])
    var b = MolAxis(fine, open, open, 1, 1, "check", "x", True)
    require(b.uniform, "float32 numbers as equal as they can be")
    var c = MolAxis(fine, open, open, 1, 1, "check", "x", False)
    require(not c.uniform, "float64 numbers 8 and 9 apart")


def _axis(mut s: MolStatement, x: List[Float64], low: MolEnd, high: MolEnd):
    s.x.append(_words(x))
    s.single.append(False)
    s.low.append(low)
    s.high.append(high)


def _same_program(count: Int) -> UmRecord:
    """c(t, v) = v, of `count` numbers."""
    var n = Int64(count)
    var words: List[Int64] = [1, 2, 1, 1, 1, n, 0, 1, 12, 1, 1, 0, 1, 1, 2, 1, n]
    var one: List[Float32] = [1.0]
    return UmRecord(words^, one^, List[Float32](), ProgramLiterals(), String("check"))


def _filled(var s: MolStatement, of_flux: Bool, what: String) raises -> Int:
    """The places of the program's Jacobian in u that are not 0, a column at a time by its tangent; every one of them is in the structure."""
    var count = s.nodes()
    var places = MolPlaces(s)
    var programs = MolPrograms()
    var given = MolGiven(_same_program(count))
    if of_flux:
        programs.flux.append(given^)
    else:
        programs.rate.append(given^)
    var ends = List[D64](length=2 * s.axes(), fill=D64_ONE)
    var record = mol_program(s^, programs, ends^)
    var wide = ProgramLiterals()
    var plan = record.lowered(List[Int](), wide)
    var slots = um_scratch_words(ufp(Int(plan.unsafe_ptr())))
    var values = List[Float32](length=slots, fill=Float32(0))
    var tangents = List[Float32](length=slots, fill=Float32(0))
    var x: List[Float32] = [0.0]  # the time, then u
    for k in range(count):  # small-loop(a few nodes)
        x.append(Float32(1 + k * k))
    var rates = List[Float32](length=count, fill=Float32(0))
    um_outputs(ufp(Int(plan.unsafe_ptr())), ufp(Int(values.unsafe_ptr())), ufp(Int(x.unsafe_ptr())), ufp(Int(rates.unsafe_ptr())))
    var filled = 0
    for k in range(count):  # small-loop(as above)
        um_jacobian_column(ufp(Int(plan.unsafe_ptr())), ufp(Int(values.unsafe_ptr())), ufp(Int(tangents.unsafe_ptr())), 1 + k,
                           ufp(Int(rates.unsafe_ptr())))
        for r in range(count):  # small-loop(as above)
            if rates[r] == Float32(0):
                continue
            filled += 1
            var held = False
            for e in range(Int(places.indptr[r]), Int(places.indptr[r + 1])):  # small-loop(a row's entries)
                held = held or Int(places.indices[e]) == k
            require(held, what + ": the rate of node " + String(r) + " moves with node " + String(k) + ", and the structure has no such place")
    _ = len(plan)  # read and written through their addresses above
    _ = len(values)
    _ = len(tangents)
    _ = len(x)
    _ = len(rates)
    return filled


def check_places_are_the_jacobians() raises:
    """The structure beside the program's own derivative. u_xx on four nodes, du/dn + 2 u = 1 at the first and a value beyond the last: the
    condition's coefficient moves the first node's own number, and the structure is the tridiagonal Jacobian, 10 places. The flux u by 'upwind3' at
    a wave speed of 3 on a ring of six: the parts 2 u and -u read two nodes on either side with the weights (2, -10, 9, -2, 1) / 6, 5 a row. u_xy on
    3 by 3 nodes between values: along x the neighbours that are nodes, 1 + 2 + 1, along y two places at every node, 24 in all, inside the structure."""
    var line = MolStatement(String("check"))
    _axis(line, [0.0, 1.0, 2.0, 3.0], MolEnd(END_ROBIN, dw(0.0), dw(2.0)), MolEnd(END_DIRICHLET, dw(4.0), D64_ZERO))
    line.terms.append(mol_term("u_xx", 1, "check"))
    var held = MolPlaces(line).nnz()
    var found = _filled(line^, False, "u_xx with a mixed condition")
    require(held == 10 and found == 10, "u_xx with a mixed condition: " + String(held) + " places and " + String(found) + " entries, not 10")
    var ring = MolStatement(String("check"))
    _axis(ring, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], MolEnd(END_PERIODIC, dw(0.0), D64_ZERO), MolEnd(END_PERIODIC, dw(6.0), D64_ZERO))
    ring.has_flux = True
    ring.scheme = SCHEME_UPWIND3
    ring.speed = 3.0
    ring.flux_terms.append(mol_term("u", 1, "check"))
    held = MolPlaces(ring).nnz()
    found = _filled(ring^, True, "a flux on a ring")
    require(held == 30 and found == 30, "a flux on a ring: " + String(held) + " places and " + String(found) + " entries, not 30")
    var plane = MolStatement(String("check"))
    for _ in range(2):  # small-loop(the axes)
        _axis(plane, [1.0, 2.0, 3.0], MolEnd(END_DIRICHLET, dw(0.0), D64_ZERO), MolEnd(END_DIRICHLET, dw(4.0), D64_ZERO))
    plane.terms.append(mol_term("u_xy", 2, "check"))
    found = _filled(plane^, False, "a mixed derivative")
    require(found == 24, "a mixed derivative: " + String(found) + " entries, not 24")


def check_places() raises:
    """u_xx on three nodes between given values: 2 + 3 + 2 entries; on a ring of four: 3 a row, the first 0, 1 and 3."""
    var s = MolStatement(String("check"))
    s.x.append(_words([1.0, 2.0, 3.0]))
    s.single.append(False)
    s.low.append(MolEnd(END_DIRICHLET, dw(0.0), D64_ZERO))
    s.high.append(MolEnd(END_DIRICHLET, dw(4.0), D64_ZERO))
    s.terms.append(mol_term("u_xx", 1, "check"))
    var line = MolPlaces(s)
    require(line.nnz() == 7 and line.indptr[1] == 2 and line.indptr[2] == 5, "a line between given values")
    var r = MolStatement(String("check"))
    r.x.append(_words([0.0, 1.0, 2.0, 3.0]))
    r.single.append(False)
    r.low.append(MolEnd(END_PERIODIC, dw(0.0), D64_ZERO))
    r.high.append(MolEnd(END_PERIODIC, dw(4.0), D64_ZERO))
    r.terms.append(mol_term("u_xx", 1, "check"))
    var ring = MolPlaces(r)
    require(ring.nnz() == 12 and ring.indices[0] == 0 and ring.indices[1] == 1 and ring.indices[2] == 3, "a ring")


def run_checks() raises:
    check_ghosts()
    check_stencils()
    check_five_uneven_nodes()
    check_spacing()
    check_places()
    check_places_are_the_jacobians()
    print("method of lines: all checks passed")
