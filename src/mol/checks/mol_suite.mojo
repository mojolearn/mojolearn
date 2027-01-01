# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of the method of lines on the host (suite bodies only, `run_checks`; the TestSuite entry is checks/native_tests/mol_check.mojo):

    the ghosts      of every boundary condition, as the numbers they are made of, by hand
    the stencils    the centred weights of equal and of unequal spacing
    the places      the structure of a second derivative between given values and on a ring

The programs made of them are run by the verify tests (core/schema/verify_lanes.d/pde_lines_s9.json)."""
from checks.native_tests.testsuite_cases import require
from core.d64_words import D64, D64_ZERO, dv, dw
from mol.places import MolPlaces
from mol.statement import MolStatement, mol_term
from mol.stencils import MolAxis, MolEnd
from mol.words import END_DIRICHLET, END_NEUMANN, END_OPEN, END_PERIODIC, END_ROBIN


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


def check_places() raises:
    """u_xx on three nodes between given values: 2 + 3 + 2 entries; on a ring of four: 3 a row, the first 0, 1 and 3."""
    var s = MolStatement(String("check"))
    s.x.append(_words([1.0, 2.0, 3.0]))
    s.low.append(MolEnd(END_DIRICHLET, dw(0.0), D64_ZERO))
    s.high.append(MolEnd(END_DIRICHLET, dw(4.0), D64_ZERO))
    s.terms.append(mol_term("u_xx", 1, "check"))
    var line = MolPlaces(s)
    require(line.nnz() == 7 and line.indptr[1] == 2 and line.indptr[2] == 5, "a line between given values")
    var r = MolStatement(String("check"))
    r.x.append(_words([0.0, 1.0, 2.0, 3.0]))
    r.low.append(MolEnd(END_PERIODIC, dw(0.0), D64_ZERO))
    r.high.append(MolEnd(END_PERIODIC, dw(4.0), D64_ZERO))
    r.terms.append(mol_term("u_xx", 1, "check"))
    var ring = MolPlaces(r)
    require(ring.nnz() == 12 and ring.indices[0] == 0 and ring.indices[1] == 1 and ring.indices[2] == 3, "a ring")


def run_checks() raises:
    check_ghosts()
    check_stencils()
    check_places()
    print("method of lines: all checks passed")
