# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REFERENCE CELLS, THEIR LAGRANGE ELEMENTS AND THEIR QUADRATURE RULES (lane w1234, 2026-12-31): what the finite element
steps (fem/cells.mojo) read as tables. Host code, once a call, but for `fe_basis`, which a step runs too.

THE CELLS. interval (2 vertices), triangle (3), quadrilateral (4), tetrahedron (4), hexahedron (8). A simplex has its first
vertex at the origin and vertex k at the k-th unit point; a quadrilateral or hexahedron has vertex v at the corner whose
coordinates are the bits of v (x the lowest), the order of the tensor product. The edges, the faces of a hexahedron and the
facets are numbered as the tables below list them (the common public convention: an edge or facet of a simplex opposite the
vertices it leaves out, the lowest left-out vertex last).

THE ELEMENTS. Lagrange of degree 1 and 2: P1, P2 on the simplices, Q1, Q2 on the others; and P3 on the simplices. A node is a vertex, the
middle of an edge, the middle of a hexahedron's face, or the middle of a quadrilateral or hexahedron, in that order; of P3 a vertex, the
two thirds of an edge (the one near its first vertex first), the middle of a tetrahedron's face, the middle of a triangle. Every basis function
is a product of at most three factors, each a polynomial c0 + c1 t + c2 t^2 in one coordinate t: a barycentric coordinate of
a simplex (coordinate 0 is 1 - x - y - z, coordinate k is the k-th Cartesian one) or a Cartesian one; a coordinate's number plus 4 halves
the factor. So one formula (`fe_basis`) evaluates every function of every element from twelve whole numbers a node, and no step chooses among
formulas:

    P3 vertex a      l_a (3 l_a - 1)(3 l_a - 2) / 2                 P3 edge, near a     l_a (3 l_a - 1) 9 l_b / 2
    P3 face          (3 l_a)(3 l_b)(3 l_c)
    P1 vertex a      l_a                       P2 vertex a    l_a (2 l_a - 1)        P2 edge (a, b)   (2 l_a)(2 l_b)
    Q1, Q2           the product over the axes of the 1-D functions: at 0, at 1, and (Q2) at 1/2:
                     1 - t, t;   (1 - t)(1 - 2t) = 1 - 3t + 2t^2,   t(2t - 1),   4t(1 - t)

THE RULES are Gauss-Legendre's, whose nodes are the quadrature family's (core/special_orth_d64.mojo `sx_nodes_legendre`): n
points a direction on the line, the square and the cube; on a triangle and a tetrahedron the same n points in the collapsed
coordinates (x, y, z) = (u, v (1 - u), w (1 - u)(1 - v)), whose weight (1 - u)^(dim - 1) (1 - v)^(dim - 2) is a polynomial, so the rule
is exact to total degree 2n - 2 on a triangle and 2n - 3 on a tetrahedron (`fem_gauss_count`).

A TABLE ROW (`fem_table`, `fem_facet_table`) is one quadrature point, 64-bit words (core/d64_words.mojo): its weight; the
geometry's functions (the cell's degree 1 element) and their gradients; the element's functions and their gradients; for a
facet's point the facet's two tangents in the cell's reference coordinates. Gradients are three words a function.

Every number here is made by IEEE add, subtract, multiply and divide in a stated order, so the tables are the same words on every
machine. No state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dfrom_int, dmul, dneg, dsub
from core.special_orth_d64 import sx_nodes_legendre
from core.step_words import StepInt32s

comptime FK_INTERVAL = 0
comptime FK_TRIANGLE = 1
comptime FK_QUADRILATERAL = 2
comptime FK_TETRAHEDRON = 3
comptime FK_HEXAHEDRON = 4

#: the whole numbers of one node: three factors of (coordinate, c0, c1, c2)
comptime FE_NODE_WORDS = 12

#: the shapes a rule covers
comptime FS_POINT = 0
comptime FS_LINE = 1
comptime FS_TRIANGLE = 2
comptime FS_SQUARE = 3
comptime FS_TETRAHEDRON = 4
comptime FS_CUBE = 5


def fem_dim(kind: Int) -> Int:
    if kind == FK_INTERVAL:
        return 1
    return 2 if kind == FK_TRIANGLE or kind == FK_QUADRILATERAL else 3


def fem_vertices(kind: Int) -> Int:
    if kind == FK_INTERVAL:
        return 2
    if kind == FK_TRIANGLE:
        return 3
    return 8 if kind == FK_HEXAHEDRON else 4


def fem_is_simplex(kind: Int) -> Bool:
    return kind == FK_INTERVAL or kind == FK_TRIANGLE or kind == FK_TETRAHEDRON


def fem_kind_name(kind: Int) -> String:
    var names: List[String] = [String("interval"), String("triangle"), String("quadrilateral"), String("tetrahedron"),
                               String("hexahedron")]
    return names[kind].copy()


def fem_kind_of(d: Int, nv: Int) -> Int:
    """The cell whose `nv` vertices have `d` coordinates each; -1: none."""
    for kind in range(5):  # small-loop(the cells)
        if fem_dim(kind) == d and fem_vertices(kind) == nv:
            return kind
    return -1


def fem_cell_shape(kind: Int) -> Int:
    var shapes: List[Int] = [FS_LINE, FS_TRIANGLE, FS_SQUARE, FS_TETRAHEDRON, FS_CUBE]
    return shapes[kind]


def fem_facet_shape(kind: Int) -> Int:
    var shapes: List[Int] = [FS_POINT, FS_LINE, FS_LINE, FS_TRIANGLE, FS_SQUARE]
    return shapes[kind]


def fem_gauss_count(shape: Int, degree: Int) -> Int:
    """The Gauss points a direction with which the rule of the shape is exact for polynomials of total degree `degree` (of
    that degree in each variable on a line, a square and a cube)."""
    var p = max(degree, 0)
    if shape == FS_TRIANGLE:
        return (p + 3) // 2
    if shape == FS_TETRAHEDRON:
        return (p + 4) // 2
    return p // 2 + 1


def fem_default_degree(kind: Int, degree: Int, more: Int) -> Int:
    """The degree a form's rule is exact to where the caller names none. On cells whose map is affine every form is integrated
    exactly for coefficients that are numbers, numbers a cell or numbers a vertex. With k the element's degree the products are, in
    total degree on a simplex: mass and robin 2 k and one more for a coefficient by vertices; advection 2 k - 1 and one for each
    of the two; stiffness and elasticity 2 k - 2 and one; source and neumann k and one. On a tensor cell, in each variable: 2 k and
    those same ones. `more`: 1 where that is above 2 k (a simplex) or 2 k + 1 (a tensor cell); fem/fem_entry.mojo
    `_rule_degree`. On a quadrilateral or hexahedron that is no parallelogram det J is a polynomial too (of degree 1 a variable in the
    plane, 2 in space) and J^-1 a quotient: there the rule approximates."""
    return (2 * degree if fem_is_simplex(kind) else 2 * degree + 1) + more


def _edges(kind: Int) -> List[Int]:
    """The local vertices of every edge, two an edge."""
    if kind == FK_INTERVAL:
        var e: List[Int] = [0, 1]
        return e^
    if kind == FK_TRIANGLE:
        var e: List[Int] = [1, 2, 0, 2, 0, 1]
        return e^
    if kind == FK_QUADRILATERAL:
        var e: List[Int] = [0, 1, 0, 2, 1, 3, 2, 3]
        return e^
    if kind == FK_TETRAHEDRON:
        var e: List[Int] = [2, 3, 1, 3, 1, 2, 0, 3, 0, 2, 0, 1]
        return e^
    var e: List[Int] = [0, 1, 0, 2, 0, 4, 1, 3, 1, 5, 2, 3, 2, 6, 3, 7, 4, 5, 4, 6, 5, 7, 6, 7]
    return e^


def _facets(kind: Int) -> List[Int]:
    """The local vertices of every facet. A hexahedron's four are in the order of the tensor product: the first and the last
    are opposite."""
    if kind == FK_INTERVAL:
        var f: List[Int] = [0, 1]
        return f^
    if kind == FK_TRIANGLE:
        var f: List[Int] = [1, 2, 0, 2, 0, 1]
        return f^
    if kind == FK_QUADRILATERAL:
        var f: List[Int] = [0, 1, 0, 2, 1, 3, 2, 3]
        return f^
    if kind == FK_TETRAHEDRON:
        var f: List[Int] = [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2]
        return f^
    var f: List[Int] = [0, 1, 2, 3, 0, 1, 4, 5, 0, 2, 4, 6, 1, 3, 5, 7, 2, 3, 6, 7, 4, 5, 6, 7]
    return f^


def fem_facet_vertices(kind: Int) -> Int:
    var counts: List[Int] = [1, 2, 2, 3, 4]
    return counts[kind]


def _corner(kind: Int, v: Int, axis: Int) -> Int:
    """Coordinate `axis` of local vertex v of the reference cell: 0 or 1."""
    if fem_is_simplex(kind):
        return 1 if v == axis + 1 else 0
    return (v >> axis) & 1


struct FemElement(Movable):
    """A cell with its Lagrange element of one degree (module note)."""
    var kind: Int
    var d: Int
    var nv: Int
    var degree: Int
    var nb: Int        # its nodes
    var ne: Int        # its edges
    var nfc: Int       # its faces that hold a node (a hexahedron's six, at degree 2; a tetrahedron's four, at degree 3)
    var inner: Int     # 1: the cell's middle is a node
    var per: Int       # the nodes inside an edge
    var nf: Int        # its facets
    var nfv: Int       # a facet's vertices
    var nfd: Int       # a facet's nodes
    var nodes: List[Int32]     # FE_NODE_WORDS a node
    var codes: List[Int32]     # three a node: a tensor node's place on each axis (0: at 0, 1: at 1, 2: at 1/2)
    var edges: List[Int32]     # two an edge
    var faces: List[Int32]     # four a face (a triangle's three, then -1)
    var fverts: List[Int32]    # nfv a facet
    var fdofs: List[Int32]     # nfd a facet: the local nodes that lie on it
    var places: List[UInt64]   # three a node: its reference coordinates

    def __init__(out self, kind: Int, degree: Int):
        self.kind = kind
        self.d = fem_dim(kind)
        self.nv = fem_vertices(kind)
        self.degree = degree
        self.nodes = List[Int32]()
        self.codes = List[Int32]()
        self.edges = List[Int32]()
        self.faces = List[Int32]()
        self.fverts = List[Int32]()
        self.fdofs = List[Int32]()
        self.places = List[UInt64]()
        self.nb = 0
        self.ne = 0
        self.nfc = 6 if kind == FK_HEXAHEDRON and degree == 2 else (4 if kind == FK_TETRAHEDRON and degree == 3 else 0)
        self.inner = 1 if degree == 2 and (kind == FK_QUADRILATERAL or kind == FK_HEXAHEDRON) else 0
        if kind == FK_TRIANGLE and degree == 3:
            self.inner = 1
        self.per = degree - 1
        self.nf = 0
        self.nfv = fem_facet_vertices(kind)
        self.nfd = 0

    def node_of(self, cx: Int, cy: Int, cz: Int) -> Int:
        """The node of a quadrilateral or hexahedron at the places (0: at 0, 1: at 1, 2: at 1/2) of the three axes."""
        for a in range(self.nb):  # small-loop(the nodes)
            if Int(self.codes[3 * a]) == cx and Int(self.codes[3 * a + 1]) == cy and Int(self.codes[3 * a + 2]) == cz:
                return a
        return -1


def _factor(mut nodes: List[Int32], coordinate: Int, c0: Int, c1: Int, c2: Int):
    nodes.append(Int32(coordinate))
    nodes.append(Int32(c0))
    nodes.append(Int32(c1))
    nodes.append(Int32(c2))


def fem_element(kind: Int, degree: Int) -> FemElement:
    """The cell `kind` with its Lagrange element of degree 1, 2 or (a simplex) 3 (module note). Once a call."""
    var el = FemElement(kind, degree)
    var edges = _edges(kind)
    var facets = _facets(kind)
    el.ne = len(edges) // 2
    el.nf = len(facets) // el.nfv
    for k in range(len(edges)):  # small-loop(the cell's edges)
        el.edges.append(Int32(edges[k]))
    for k in range(len(facets)):  # small-loop(the cell's facets)
        el.fverts.append(Int32(facets[k]))
    if kind == FK_HEXAHEDRON:
        for k in range(len(facets)):  # small-loop(a hexahedron's faces are its facets)
            el.faces.append(Int32(facets[k]))
    if kind == FK_TETRAHEDRON:
        for f in range(4):  # small-loop(a tetrahedron's faces are its facets)
            for k in range(3):  # small-loop(a face's vertices)
                el.faces.append(Int32(facets[3 * f + k]))
            el.faces.append(Int32(-1))
    # the nodes by what they lie on: vertices, edges, faces, the middle. A node is the mean of its list: a third of an edge has the near end twice
    var supports = List[List[Int]]()
    for v in range(el.nv):  # small-loop(the vertices)
        var one: List[Int] = [v]
        supports.append(one^)
    if degree == 2:
        for e in range(el.ne):  # small-loop(the edges)
            var two: List[Int] = [edges[2 * e], edges[2 * e + 1]]
            supports.append(two^)
        for f in range(el.nfc):  # small-loop(a hexahedron's faces)
            var four: List[Int] = [facets[4 * f], facets[4 * f + 1], facets[4 * f + 2], facets[4 * f + 3]]
            supports.append(four^)
        if el.inner == 1:
            var all = List[Int]()
            for v in range(el.nv):  # small-loop(the vertices)
                all.append(v)
            supports.append(all^)
    elif degree == 3:
        for e in range(el.ne):  # small-loop(the edges)
            var near: List[Int] = [edges[2 * e], edges[2 * e], edges[2 * e + 1]]
            supports.append(near^)
            var far: List[Int] = [edges[2 * e], edges[2 * e + 1], edges[2 * e + 1]]
            supports.append(far^)
        for f in range(el.nfc):  # small-loop(a tetrahedron's faces)
            var three: List[Int] = [facets[3 * f], facets[3 * f + 1], facets[3 * f + 2]]
            supports.append(three^)
        if el.inner == 1:
            var three: List[Int] = [0, 1, 2]
            supports.append(three^)
    el.nb = len(supports)
    var simplex = fem_is_simplex(kind)
    for a in range(el.nb):  # small-loop(the nodes)
        var on = supports[a].copy()
        var code: List[Int] = [0, 0, 0]
        for axis in range(3):  # small-loop(the axes)
            var total = 0
            if axis < el.d:
                for k in range(len(on)):  # small-loop(the vertices the node lies between)
                    total += _corner(kind, on[k], axis)
            el.places.append(ddiv(dfrom_int(total), dfrom_int(len(on))))
            code[axis] = 0 if total == 0 else (1 if total == len(on) else 2)
            el.codes.append(Int32(code[axis]))
        if simplex and degree == 3:
            if len(on) == 1:
                _factor(el.nodes, on[0], 0, 1, 0)
                _factor(el.nodes, on[0], -1, 3, 0)
                _factor(el.nodes, on[0] + 4, -2, 3, 0)
            elif on[0] == on[1] or on[1] == on[2]:
                var near = on[1]  # (the end it has twice)
                _factor(el.nodes, near, 0, -1, 3)
                _factor(el.nodes, (on[2] if on[0] == on[1] else on[0]) + 4, 0, 9, 0)
                _factor(el.nodes, 1, 1, 0, 0)
            else:
                for k in range(3):  # small-loop(the face's vertices)
                    _factor(el.nodes, on[k], 0, 3, 0)
        elif simplex:
            if len(on) == 1:
                _factor(el.nodes, on[0], 0, 1 if degree == 1 else -1, 0 if degree == 1 else 2)
                _factor(el.nodes, 1, 1, 0, 0)
            else:
                _factor(el.nodes, on[0], 0, 2, 0)
                _factor(el.nodes, on[1], 0, 2, 0)
            _factor(el.nodes, 1, 1, 0, 0)
        else:
            for axis in range(3):  # small-loop(the axes)
                if axis >= el.d:
                    _factor(el.nodes, 1, 1, 0, 0)
                elif degree == 1:
                    _factor(el.nodes, axis + 1, 1 if code[axis] == 0 else 0, -1 if code[axis] == 0 else 1, 0)
                elif code[axis] == 0:
                    _factor(el.nodes, axis + 1, 1, -3, 2)
                elif code[axis] == 1:
                    _factor(el.nodes, axis + 1, 0, -1, 2)
                else:
                    _factor(el.nodes, axis + 1, 0, 4, -4)
    # a facet's nodes: those that lie between its vertices alone
    for f in range(el.nf):  # small-loop(the facets)
        var found = 0
        for a in range(el.nb):  # small-loop(the nodes)
            var on = supports[a].copy()
            var inside = True
            for k in range(len(on)):  # small-loop(the node's vertices)
                var held = False
                for j in range(el.nfv):  # small-loop(the facet's vertices)
                    held = held or facets[f * el.nfv + j] == on[k]
                inside = inside and held
            if inside:
                el.fdofs.append(Int32(a))
                found += 1
        el.nfd = found
    return el^


def fem_share(el: FemElement, v: Int, a: Int) -> D64:
    """The value of vertex v's geometry function at node a of the cell: the share of the vertex in the node's coordinates."""
    return fe_share(fem_is_simplex(el.kind), el.d, v, el.places[3 * a], el.places[3 * a + 1], el.places[3 * a + 2])


@always_inline
def fe_share(simplex: Bool, d: Int, v: Int, x0: D64, x1: D64, x2: D64) -> D64:
    """The value of vertex v's function of degree 1 at the reference point (x0, x1, x2) of a cell of d dimensions."""
    if simplex:
        if v == 0:
            return dsub(dsub(dsub(D64_ONE, x0), x1), x2)
        return x0 if v == 1 else (x1 if v == 2 else x2)
    var value = D64_ONE
    for axis in range(d):  # small-loop(the axes)
        var x = x0 if axis == 0 else (x1 if axis == 1 else x2)
        value = dmul(value, x if ((v >> axis) & 1) == 1 else dsub(D64_ONE, x))
    return value


@always_inline
def fe_basis(tab: StepInt32s, at: Int, x0: D64, x1: D64, x2: D64) -> SIMD[DType.uint64, 4]:
    """(value, three gradient words) at the reference point (x0, x1, x2) of the basis function whose twelve numbers stand at
    `at` (module note). One formula for every function of every element."""
    var value = D64_ONE
    var g0 = D64_ZERO
    var g1 = D64_ZERO
    var g2 = D64_ZERO
    for m in range(3):
        var w = at + 4 * m
        var halved = Int(tab.load(w)) >= 4
        var c = Int(tab.load(w)) & 3
        # the coordinate and its gradient: 0 is 1 - x0 - x1 - x2
        var t = dsub(dsub(dsub(D64_ONE, x0), x1), x2)
        var s0 = dneg(D64_ONE)
        var s1 = dneg(D64_ONE)
        var s2 = dneg(D64_ONE)
        if c == 1:
            t = x0
            s0 = D64_ONE
            s1 = D64_ZERO
            s2 = D64_ZERO
        elif c == 2:
            t = x1
            s0 = D64_ZERO
            s1 = D64_ONE
            s2 = D64_ZERO
        elif c == 3:
            t = x2
            s0 = D64_ZERO
            s1 = D64_ZERO
            s2 = D64_ONE
        var c0 = dfrom_int(Int(tab.load(w + 1)))
        var c1 = dfrom_int(Int(tab.load(w + 2)))
        var c2 = dfrom_int(Int(tab.load(w + 3)))
        if halved:
            c0 = dmul(D64_HALF, c0)
            c1 = dmul(D64_HALF, c1)
            c2 = dmul(D64_HALF, c2)
        var c2t = dmul(c2, t)
        var f = dadd(c0, dmul(t, dadd(c1, c2t)))
        var slope = dadd(c1, dmul(D64_TWO, c2t))
        g0 = dadd(dmul(g0, f), dmul(value, dmul(slope, s0)))
        g1 = dadd(dmul(g1, f), dmul(value, dmul(slope, s1)))
        g2 = dadd(dmul(g2, f), dmul(value, dmul(slope, s2)))
        value = dmul(value, f)
    return SIMD[DType.uint64, 4](value, g0, g1, g2)


@always_inline
def fe_basis_curve(tab: StepInt32s, at: Int, x0: D64, x1: D64, x2: D64) -> SIMD[DType.uint64, 8]:
    """The second derivatives (00, 11, 22, 01, 02, 12) in the reference coordinates of the function `fe_basis` evaluates: the product rule taken a factor
    at a time. With v, g, H of the factors before, and f, f', f'' of this one along its coordinate's slope s, H becomes f H + f' (g s^T + s g^T) +
    v f'' s s^T."""
    var value = D64_ONE
    var g: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]
    var h: Array[D64, 6] = [D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO]
    for m in range(3):
        var w = at + 4 * m
        var halved = Int(tab.load(w)) >= 4
        var c = Int(tab.load(w)) & 3
        var t = x0 if c == 1 else (x1 if c == 2 else x2)
        if c == 0:
            t = dsub(dsub(dsub(D64_ONE, x0), x1), x2)
        var s: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]
        for a in range(3):
            s[a] = dneg(D64_ONE) if c == 0 else (D64_ONE if c == a + 1 else D64_ZERO)
        var c0 = dfrom_int(Int(tab.load(w + 1)))
        var c1 = dfrom_int(Int(tab.load(w + 2)))
        var c2 = dfrom_int(Int(tab.load(w + 3)))
        if halved:
            c0 = dmul(D64_HALF, c0)
            c1 = dmul(D64_HALF, c1)
            c2 = dmul(D64_HALF, c2)
        var f = dadd(c0, dmul(t, dadd(c1, dmul(c2, t))))
        var slope = dadd(c1, dmul(D64_TWO, dmul(c2, t)))
        var curve = dmul(D64_TWO, c2)
        for k in range(6):
            var a = k if k < 3 else (0 if k < 5 else 1)
            var b = k if k < 3 else (1 if k == 3 else 2)
            var mixed = dadd(dmul(g[a], s[b]), dmul(s[a], g[b]))
            h[k] = dadd(dadd(dmul(f, h[k]), dmul(slope, mixed)), dmul(dmul(value, curve), dmul(s[a], s[b])))
        for a in range(3):
            g[a] = dadd(dmul(g[a], f), dmul(value, dmul(slope, s[a])))
        value = dmul(value, f)
    return SIMD[DType.uint64, 8](h[0], h[1], h[2], h[3], h[4], h[5], value, D64_ZERO)


# ---------------------------------------------------------------- a table row


@always_inline
def fr_gphi() -> Int:
    return 1


@always_inline
def fr_gd(nv: Int) -> Int:
    return 1 + nv


@always_inline
def fr_phi(nv: Int) -> Int:
    return 1 + 4 * nv


@always_inline
def fr_dphi(nv: Int, nb: Int) -> Int:
    return 1 + 4 * nv + nb


@always_inline
def fr_tangents(nv: Int, nb: Int) -> Int:
    return 1 + 4 * nv + 4 * nb


@always_inline
def fr_words(nv: Int, nb: Int) -> Int:
    """The 64-bit words of one row."""
    return 7 + 4 * nv + 4 * nb


# ---------------------------------------------------------------- the rules


struct FemRule(Movable):
    """Points of a reference shape, three coordinates each, and their weights."""
    var points: List[UInt64]
    var weights: List[UInt64]

    def __init__(out self):
        self.points = List[UInt64]()
        self.weights = List[UInt64]()

    def count(self) -> Int:
        return len(self.weights)

    def add(mut self, x: D64, y: D64, z: D64, weight: D64):
        self.points.append(x)
        self.points.append(y)
        self.points.append(z)
        self.weights.append(weight)


def fem_rule(shape: Int, n: Int) -> FemRule:
    """The rule of n Gauss points a direction on the shape (module note), the first direction outermost."""
    var rule = FemRule()
    if shape == FS_POINT:
        rule.add(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
        return rule^
    var t = List[UInt64]()
    var w = List[UInt64]()
    for k in range(n):  # small-loop(the Gauss points of one direction)
        var pair = sx_nodes_legendre(n, k, D64_HALF)
        t.append(dmul(D64_HALF, dadd(D64_ONE, pair[0])))
        w.append(pair[1])
    var dims = 1 if shape == FS_LINE else (2 if shape == FS_TRIANGLE or shape == FS_SQUARE else 3)
    var collapsed = shape == FS_TRIANGLE or shape == FS_TETRAHEDRON
    for a in range(n):  # small-loop(the first direction)
        for b in range(n if dims > 1 else 1):  # small-loop(the second)
            for c in range(n if dims > 2 else 1):  # small-loop(the third)
                var x = t[a]
                var y = t[b] if dims > 1 else D64_ZERO
                var z = t[c] if dims > 2 else D64_ZERO
                var weight = w[a]
                if dims > 1:
                    weight = dmul(weight, w[b])
                if dims > 2:
                    weight = dmul(weight, w[c])
                if collapsed and dims > 1:
                    var rest = dsub(D64_ONE, x)
                    y = dmul(y, rest)
                    weight = dmul(weight, rest)
                    if dims > 2:
                        var left = dsub(D64_ONE, t[b])
                        z = dmul(z, dmul(rest, left))
                        weight = dmul(weight, dmul(rest, left))
                rule.add(x, y, z, weight)
    return rule^


def _table_of(address: Int) -> StepInt32s:
    return StepInt32s(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address))


def _row(el: FemElement, geo: FemElement, x: D64, y: D64, z: D64, weight: D64, tangents: List[UInt64],
         mut rows: List[UInt64]):
    """One row at a reference point of the cell."""
    rows.append(weight)
    var g = _table_of(Int(geo.nodes.unsafe_ptr()))
    var values = List[UInt64]()
    var slopes = List[UInt64]()
    for v in range(geo.nb):  # small-loop(the geometry's functions)
        var one = fe_basis(g, FE_NODE_WORDS * v, x, y, z)
        values.append(one[0])
        slopes.append(one[1])
        slopes.append(one[2])
        slopes.append(one[3])
    rows.extend(Span(values))
    rows.extend(Span(slopes))
    var e = _table_of(Int(el.nodes.unsafe_ptr()))
    values.clear()
    slopes.clear()
    for a in range(el.nb):  # small-loop(the element's functions)
        var one = fe_basis(e, FE_NODE_WORDS * a, x, y, z)
        values.append(one[0])
        slopes.append(one[1])
        slopes.append(one[2])
        slopes.append(one[3])
    rows.extend(Span(values))
    rows.extend(Span(slopes))
    rows.extend(Span(tangents))
    _ = len(geo.nodes)  # read through their addresses above
    _ = len(el.nodes)


def fem_table(el: FemElement, geo: FemElement, rule: FemRule) -> List[UInt64]:
    """A row a point of the cell's rule."""
    var rows = List[UInt64]()
    var none = List[UInt64](length=6, fill=D64_ZERO)
    for q in range(rule.count()):  # small-loop(the rule's points)
        _row(el, geo, rule.points[3 * q], rule.points[3 * q + 1], rule.points[3 * q + 2], rule.weights[q], none, rows)
    return rows^


def fem_facet_table(el: FemElement, geo: FemElement, rule: FemRule) -> List[UInt64]:
    """A row a point of the facet's rule on every facet of the cell, facet by facet: the point is the facet's first vertex
    plus the rule's coordinates along the edges to its second and third (its tangents)."""
    var rows = List[UInt64]()
    for f in range(el.nf):  # small-loop(the facets)
        var tangents = List[UInt64](length=6, fill=D64_ZERO)
        var points = fem_facet_points(el, f, rule, tangents)
        for q in range(rule.count()):  # small-loop(the rule's points)
            _row(el, geo, points[3 * q], points[3 * q + 1], points[3 * q + 2], rule.weights[q], tangents, rows)
    return rows^


def fem_facet_points(el: FemElement, f: Int, rule: FemRule, mut tangents: List[UInt64]) -> List[UInt64]:
    """The reference points of the facet's rule on facet f of the cell, three numbers each, and its two tangents (`fem_facet_table`)."""
    var first = Int(el.fverts[f * el.nfv])
    for j in range(min(el.nfv - 1, 2)):  # small-loop(the facet's tangents)
        var other = Int(el.fverts[f * el.nfv + 1 + j])
        for axis in range(el.d):  # small-loop(the axes)
            tangents[3 * j + axis] = dfrom_int(_corner(el.kind, other, axis) - _corner(el.kind, first, axis))
    var points = List[UInt64](capacity=3 * rule.count())
    for q in range(rule.count()):  # small-loop(the rule's points)
        for axis in range(3):  # small-loop(the axes)
            var x = D64_ZERO
            if axis < el.d:
                x = dfrom_int(_corner(el.kind, first, axis))
                x = dadd(x, dmul(rule.points[3 * q], tangents[axis]))
                x = dadd(x, dmul(rule.points[3 * q + 1], tangents[3 + axis]))
            points.append(x)
    return points^


# ---------------------------------------------------------------- the tables of a form given as a program


def form_row_words(geo: FemElement, fields: List[Int], kind: Int) -> Int:
    """The words of one row of `form_table` for fields of these degrees."""
    var words = 1 + 4 * geo.nb + 3
    for f in range(len(fields)):  # small-loop(the fields)
        words += 4 * fem_element(kind, fields[f]).nb
    return words


def form_table(geo: FemElement, fields: List[Int], points: List[UInt64], weights: List[UInt64], mut rows: List[UInt64]):
    """A row a point: its weight; the geometry's functions and their reference gradients; each field's (its degree in `fields`); the point's three
    coordinates."""
    var elements = List[FemElement]()
    for f in range(len(fields)):  # small-loop(the fields)
        elements.append(fem_element(geo.kind, fields[f]))
    for q in range(len(weights)):  # small-loop(the rule's points)
        rows.append(weights[q])
        _functions(geo, points[3 * q], points[3 * q + 1], points[3 * q + 2], rows)
        for f in range(len(fields)):  # small-loop(the fields)
            _functions(elements[f], points[3 * q], points[3 * q + 1], points[3 * q + 2], rows)
        for k in range(3):  # small-loop(the coordinates)
            rows.append(points[3 * q + k])


def _functions(el: FemElement, x: D64, y: D64, z: D64, mut rows: List[UInt64]):
    """An element's values at a reference point and, behind them, its gradients."""
    var e = _table_of(Int(el.nodes.unsafe_ptr()))
    var slopes = List[UInt64]()
    for a in range(el.nb):  # small-loop(the element's functions)
        var one = fe_basis(e, FE_NODE_WORDS * a, x, y, z)
        rows.append(one[0])
        slopes.append(one[1])
        slopes.append(one[2])
        slopes.append(one[3])
    rows.extend(Span(slopes))
    _ = len(el.nodes)  # read through its address above


def form_normals(el: FemElement) -> List[UInt64]:
    """Of every facet of the reference cell its outward normal times the measure of its tangents, t1 x t2 (a missing tangent is the unit
    vector across the cell): three whole numbers each, as words."""
    var words = List[UInt64]()
    for f in range(el.nf):  # small-loop(the facets)
        var first = Int(el.fverts[f * el.nfv])
        var t = List[Int](length=6, fill=0)
        for j in range(min(el.nfv - 1, 2)):  # small-loop(the facet's tangents)
            for axis in range(el.d):  # small-loop(the axes)
                t[3 * j + axis] = _corner(el.kind, Int(el.fverts[f * el.nfv + 1 + j]), axis) - _corner(el.kind, first, axis)
        if el.d == 1:
            t[1] = 1  # e_y x e_z = e_x
        if el.d < 3:
            t[5] = 1
        var n: List[Int] = [t[1] * t[5] - t[2] * t[4], t[2] * t[3] - t[0] * t[5], t[0] * t[4] - t[1] * t[3]]
        var out_of = 0  # n . (the facet's first vertex less the mean of the cell's), times the vertices
        for axis in range(el.d):  # small-loop(the axes)
            var total = 0
            for v in range(el.nv):  # small-loop(the vertices)
                total += _corner(el.kind, v, axis)
            out_of += n[axis] * (el.nv * _corner(el.kind, first, axis) - total)
        for axis in range(3):  # small-loop(the axes)
            words.append(dfrom_int(n[axis] if out_of > 0 else -n[axis]))
    return words^


def form_corners(el: FemElement) -> List[UInt64]:
    """The reference coordinates of the cell's vertices, three each."""
    var words = List[UInt64]()
    for v in range(el.nv):  # small-loop(the vertices)
        for axis in range(3):  # small-loop(the axes)
            words.append(dfrom_int(_corner(el.kind, v, axis) if axis < el.d else 0))
    return words^


# ---------------------------------------------------------------- generation and refinement


def fem_grid_cells(kind: Int, left: Bool) -> List[Int]:
    """The cells one box of a grid is cut in: of each, its vertices as corners of the box (the bits of a corner are its steps
    along x, y, z). Two triangles on the diagonal from the first corner to the last (`left`: on the other one); six tetrahedra
    around the diagonal from the first corner to the last, which meet their neighbours' face to face in every box."""
    if kind == FK_INTERVAL:
        var c: List[Int] = [0, 1]
        return c^
    if kind == FK_TRIANGLE:
        if left:
            var c: List[Int] = [0, 1, 2, 1, 3, 2]
            return c^
        var c: List[Int] = [0, 1, 3, 0, 3, 2]
        return c^
    if kind == FK_QUADRILATERAL:
        var c: List[Int] = [0, 1, 2, 3]
        return c^
    if kind == FK_TETRAHEDRON:
        var c: List[Int] = [0, 1, 3, 7, 0, 2, 6, 7, 0, 4, 5, 7, 0, 3, 2, 7, 0, 5, 1, 7, 0, 6, 4, 7]
        return c^
    var c: List[Int] = [0, 1, 2, 3, 4, 5, 6, 7]
    return c^


def fem_children(el: FemElement) -> List[Int]:
    """The cells a cell is cut in by halving its edges, as nodes of its degree 2 element `el`: 2 intervals, 4 triangles or
    quadrilaterals, 8 tetrahedra (the four at the corners and four of the inner octahedron, cut along the line between the
    middles of the edges (0, 2) and (1, 3); `fem_inner_children` for the two other lines) or hexahedra."""
    if el.kind == FK_INTERVAL:
        var c: List[Int] = [0, 2, 2, 1]
        return c^
    if el.kind == FK_TRIANGLE:
        var c: List[Int] = [0, 5, 4, 5, 1, 3, 4, 3, 2, 3, 4, 5]
        return c^
    if el.kind == FK_TETRAHEDRON:
        var c: List[Int] = [0, 9, 8, 7, 9, 1, 6, 5, 8, 6, 2, 4, 7, 5, 4, 3, 9, 8, 7, 5, 9, 8, 6, 5, 8, 7, 5, 4, 8, 6, 5, 4]
        return c^
    var c = List[Int]()
    var deep = 2 if el.d == 3 else 1
    for ck in range(deep):  # small-loop(the halves along z)
        for cj in range(2):  # small-loop(along y)
            for ci in range(2):  # small-loop(along x)
                for v in range(el.nv):  # small-loop(the child's corners)
                    var at: List[Int] = [ci + (v & 1), cj + ((v >> 1) & 1), ck + ((v >> 2) & 1)]
                    var code: List[Int] = [0, 0, 0]
                    for axis in range(el.d):  # small-loop(the axes)
                        code[axis] = 0 if at[axis] == 0 else (2 if at[axis] == 1 else 1)
                    c.append(el.node_of(code[0], code[1], code[2]))
    return c^


def fem_inner_children() -> List[Int]:
    """The inner four of a halved tetrahedron, as `fem_children` lists them, for the octahedron cut along its two other
    diagonals: between the middles of (0, 1) and (2, 3), the nodes 9 and 4, then of (0, 3) and (1, 2), the nodes 7 and 6.
    Around a diagonal the four other middles form a ring, and two neighbours of the ring with the diagonal are a cell. Whatever
    the diagonal, a face of the tetrahedron is cut in the same four triangles, so neighbours always meet face to face."""
    var c: List[Int] = [9, 4, 8, 7, 9, 4, 7, 5, 9, 4, 5, 6, 9, 4, 6, 8, 7, 6, 9, 8, 7, 6, 8, 4, 7, 6, 4, 5, 7, 6, 5, 9]
    return c^


def fem_facet_children(nfv: Int) -> List[Int]:
    """The facets a facet of `nfv` vertices is cut in: of each new vertex two of the facet's own, the same one twice for
    itself, the two ends of an edge for its middle, and the first and the last of four for the middle of the face."""
    if nfv == 1:
        var c: List[Int] = [0, 0]
        return c^
    if nfv == 2:
        var c: List[Int] = [0, 0, 0, 1, 0, 1, 1, 1]
        return c^
    if nfv == 3:
        var c: List[Int] = [0, 0, 0, 1, 0, 2, 0, 1, 1, 1, 1, 2, 0, 2, 1, 2, 2, 2, 0, 1, 1, 2, 0, 2]
        return c^
    var c: List[Int] = [0, 0, 0, 1, 0, 2, 0, 3, 0, 1, 1, 1, 0, 3, 1, 3, 0, 2, 0, 3, 2, 2, 2, 3, 0, 3, 1, 3, 2, 3, 3, 3]
    return c^
