# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BACK THROUGH THE POINTS A MESH MAKES (lane w1484, 2027-01-02): fem.points_vjp, the gradient of a number of the nodes of fem.function_space, or of the new
points of fem.refine, in the points they were made from. Each made point is a sum of shares of vertices: of a cut edge's two ends a half each, of a node inside
an edge, a face or a cell the values of the vertices' functions of degree 1 there (fem/adjoint_cells.mojo FA_MIDDLE, FA_SHARES). The numbers that meet in a
vertex are added in a fixed order, in float64, and rounded once.

WHERE IT RUNS: every step on this library's column; the host reads the flags. CARE: once a call. No state."""
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FnIntPtr, FnResult
from fem.fem_entry import _A_GRAD, _A_MARKED, _Q_DEGREE, _arr, _checked, _open, _put, _refused
from fem.form_words import FA_MIDDLE, FA_OWN_POINT, FA_SHARES
from fem.reference import fem_element, fem_share
from fem.refine_cells import FR_HOLDER, FR_NO_CELL
from fem.run import FemRunOf, fem_sized
from fem.words import FE_CHECK_INDEX, FE_CHECK_NUMBERS, FE_PLACES, FQ_CELLS_N, FQ_D, FQ_DOFMAP, FQ_KIND, FQ_NV, FQ_VERTS_N
from formats.sparse_make_run import _At
from optimize.stepper_call import stepper_dtype


def points_vjp[W: DType](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var who = String("points_vjp")
    var degree = q[unsafe_offset=_Q_DEGREE]
    var cut = _arr(a, q, _A_MARKED)  # (cut_edges: fem/table_entry.mojo)
    var cut_there = on_device_array(cut)
    if cut.given() and degree != 1:
        raise _refused(who, "cut_edges says which edges fem.refine halved; degree is that of fem.function_space's nodes, which has none")
    if cut.given() and (cut.rank() != 2 or cut.dims[1] != 2):
        raise _refused(who, "cut_edges holds a row an edge, the numbers of its two vertices, as fem.refine answers it")
    var r = _open[W](a, q, who, degree, 1)
    var d = r.get(FQ_D)
    var vertices = r.get(FQ_VERTS_N)
    var cells = r.get(FQ_CELLS_N)
    var nv = r.get(FQ_NV)
    var nodes = vertices
    var more = 0  # the entries beside the vertices' own, rows of d numbers
    if cut.given():
        nodes += cut.dims[0]
        more = 2 * cut.dims[0]
    elif degree >= 2:
        r.number()
        nodes = r.nodes()
        more = cells * (r.nb - nv) * nv
    var g = _arr(a, q, _A_GRAD)
    if not g.given() or g.count() != nodes * d:
        raise _refused(who, "grad holds " + String(d) + " numbers for each of the " + String(nodes) + " points, not " + String(g.count() if g.given() else 0)
                       + " in all")
    var count = (vertices + more) * d
    fem_sized(who, 2 * count)
    var g_at = r.taken(g)
    r.step[FE_CHECK_NUMBERS](nodes * d, nodes * d, g_at)
    var values = r.m.take_words(count)
    var rows = r.m.take_ints(count)
    var columns = r.zeros(count)
    r.step[FA_OWN_POINT](vertices, 4 * vertices * d, g_at, values, rows, d)
    var first = vertices * d
    if cut.given():
        var many = cut.dims[0]
        var edges = r.take(cut.address, 2 * many, cut_there)
        r.step[FE_CHECK_INDEX](many, 4 * many, edges, 2, vertices)
        r.step[FA_MIDDLE](many, 16 * many * d, g_at + first, edges, values + first, rows + first, d)
    elif more > 0:
        var el = fem_element(r.get(FQ_KIND), degree)
        var shares = List[UInt64]()
        for v in range(el.nv):  # small-loop(the cell's vertices)
            for k in range(el.nv, el.nb):  # small-loop(the nodes that are none)
                shares.append(fem_share(el, v, k))
        var shares_at = r.put_words(shares^)
        var holder = r.m.take_ints(nodes)  # of every node the least cell that holds it, as fem.function_space answers it
        r.step[FE_PLACES](nodes, nodes, holder, 1, 0, 1, FR_NO_CELL)
        r.step[FR_HOLDER](cells, 2 * cells * r.nb, r.get(FQ_DOFMAP), r.nb, holder)
        r.step[FA_SHARES](cells, 16 * more * d, g_at, holder, values + first, rows + first, shares_at)
    var bar = r.narrow(r._dense(_At(count, rows, columns, values), vertices * d), vertices * d)
    _checked(r, who)
    var names: List[String] = [String("points")]
    var dtypes: List[Int] = [stepper_dtype[W]()]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(r.lent)
    _put(r, fields, answers, 0, _arr(a, q, 0).dims, bar, stepper_dtype[W]())
    answers.give(fields)
    return fields.mint()
