# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MESH FILES AS TEXT (lane S12, 2027-01-01): Gmsh's .msh, versions 2 and 4.1 in ASCII, and the legacy VTK format in ASCII, versions 2 to 5.1, from their
public descriptions (the Gmsh reference manual, the chapter on file formats; the VTK file formats document). `mesh_parsed` makes a `MeshText` of a
file's bytes, `msh_written` and `vtk_written` a file's bytes of a mesh.

WHAT IS KEPT of a file: the cells of the highest dimension, all of one shape; the ones a dimension lower, which mark facets; a number of each (Gmsh's first
physical group, the array `tags` of a VTK file's cell data; 0 where there is none). Cells of degree 2 keep their nodes beyond the corners, which bend
them.

THE ORDER OF A CELL'S NODES. Simplices have one order of corners in all three; a quadrilateral's and a hexahedron's corners go around in the files and by the
bits of the corner here (fem/reference.mojo), so corner 2 and 3 change places, as do 6 and 7. The nodes of degree 2 are found by the edge or face they lie
on: `_MIDDLES` lists for each shape where a file puts the node of each edge, face and cell as they are numbered here.

CARE: the numbers, which are the work, are read and written in parts of the file over the host's cores; what walks them once, block by block, adds
whole numbers. No state."""
from std.builtin.sort import sort
from core.host_column import host_items
from fem.reference import FK_HEXAHEDRON, FK_INTERVAL, FK_QUADRILATERAL, FK_TETRAHEDRON, FK_TRIANGLE, fem_kind_name, fem_vertices
from formats.svmlight import svm_number
from formats.text_parts import io_blank, io_cuts, io_joined, io_line_end, io_single_text, io_text, io_words_of

#: the points or cells one task writes
comptime _WRITTEN = 1 << 13


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.fem.read_mesh: " + text)


def _refused_at(data: List[UInt8], byte: Int, text: String) -> Error:
    """The refusal with the line, counted from 1, on which the byte stands. Read on a refusal's path alone."""
    var line = 1
    for i in range(min(byte, len(data))):  # once a refusal: the line ends before it
        if data[i] == UInt8(10):
            line += 1
    return _refused("line " + String(line) + ": " + text)


def _number_at(data: List[UInt8], start: Int, which: Int) -> Int:
    """The byte at which number `which` (from 0) of those from `start` on begins; the last one's where there are fewer. On a refusal's path alone."""
    var found = start
    var i = start
    for _ in range(which + 1):  # once a refusal: the numbers before it
        while i < len(data) and io_blank(data[i]):  # small-loop(the blanks)
            i += 1
        if i >= len(data):
            break
        found = i
        while i < len(data) and not io_blank(data[i]):  # small-loop(a word)
            i += 1
    return found


struct FileCells(Copyable, Movable):
    """The cells of one dimension: their shape (fem/reference.mojo FK_*; -1: none, or points), their degree, their nodes, a cell after another in the file's order of the
    corners, and a number each."""
    var kind: Int
    var degree: Int
    var per: Int
    var nodes: List[Int]
    var tags: List[Int32]
    var firsts: List[Int]  # of every cell the place of its first node among the numbers of the file's section: what a refusal names a line by

    def __init__(out self):
        self.kind = -1
        self.degree = 1
        self.per = 0
        self.nodes = List[Int]()
        self.tags = List[Int32]()
        self.firsts = List[Int]()

    def count(self) -> Int:
        return len(self.tags)

    def shaped(mut self, kind: Int, degree: Int, per: Int) raises:
        """Cells of this shape follow."""
        if self.kind >= 0 and (self.kind != kind or self.degree != degree):
            raise _refused("the file has " + fem_kind_name(self.kind) + " cells of degree " + String(self.degree) + " and " + fem_kind_name(kind)
                           + " cells of degree " + String(degree) + "; a mesh has cells of one shape")
        self.kind = kind
        self.degree = degree
        self.per = per


struct MeshText(Movable):
    """A file's mesh (module note): `points` three numbers a node; the cells by dimension 0 .. 3."""
    var points: List[Float32]
    var cells: List[FileCells]
    var vtk: Bool

    def __init__(out self, vtk: Bool):
        self.points = List[Float32]()
        self.cells = List[FileCells](length=4, fill=FileCells())
        self.vtk = vtk

    def nodes(self) -> Int:
        return len(self.points) // 3

    def top(self) raises -> Int:
        """The dimension of the cells."""
        for d in range(3, 0, -1):  # small-loop(the dimensions)
            if self.cells[d].count() > 0:
                return d
        raise _refused("the file has no lines, triangles, quadrilaterals, tetrahedra or hexahedra")


# ---------------------------------------------------------------- numbers


def _numbers(data: List[UInt8], start: Int, stop: Int) raises -> List[Float64]:
    """Every number of data[start:stop], in its order: a part of the lines a task."""
    var cuts = io_cuts(data, start, stop)
    var count = len(cuts) - 1
    var parts = List[List[Float64]](length=max(count, 1), fill=List[Float64]())
    var wrong = List[Int](length=max(count, 1), fill=-1)  # the byte of a part's first word that is no number

    def one(t: Int) {mut parts, mut wrong, imm data, imm cuts}:
        var i = cuts[t]
        var end = cuts[t + 1]
        var first = i
        try:
            while i < end:  # native data loop (this part's bytes)
                while i < end and io_blank(data[i]):  # small-loop(the blanks)
                    i += 1
                first = i
                while i < end and not io_blank(data[i]):  # small-loop(a word)
                    i += 1
                if i > first:
                    parts[t].append(svm_number(data, first, i))
        except:
            wrong[t] = first

    host_items(one, count, 8 * (stop - start))
    var total = 0
    for t in range(count):  # driver-loop: over the parts
        if wrong[t] >= 0:
            var last = wrong[t]
            while last < stop and not io_blank(data[last]):  # small-loop(a word)
                last += 1
            var word = io_text(data, wrong[t], last)
            raise _refused_at(data, wrong[t], "'" + word + "' is no number")
        total += len(parts[t])
    var all = List[Float64](capacity=max(total, 1))
    for t in range(count):  # driver-loop: over the parts, in order
        all.extend(Span(parts[t]))
    return all^


struct _Walk(Movable):
    """The numbers of a section, taken one after another. `data`, the file, is read by a refusal alone, for its line."""
    var values: List[Float64]
    var at: Int
    var start: Int  # the section's first byte
    var name: String

    def __init__(out self, var values: List[Float64], start: Int, var name: String):
        self.values = values^
        self.at = 0
        self.start = start
        self.name = name^

    def skip(mut self, data: List[UInt8], count: Int) raises -> Int:
        """`count` numbers are taken: where they begin."""
        if count < 0:
            raise self.wrong(data, self.at - 1, "the section " + self.name + " has a count below 0")
        if self.at + count > len(self.values):
            raise self.wrong(data, len(self.values), "the section " + self.name + " ends before its numbers do")
        self.at += count
        return self.at - count

    def whole(mut self, data: List[UInt8]) raises -> Int:
        var here = self.skip(data, 1)
        return self.whole_at(data, here)

    def whole_at(self, data: List[UInt8], which: Int) raises -> Int:
        """Number `which`, a whole one."""
        var x = self.values[which]
        if not (x >= -2147483648.0 and x <= 2147483647.0) or Float64(Int(x)) != x:
            raise self.wrong(data, which, "the section " + self.name + " has " + String(x) + " where a whole number stands")
        return Int(x)

    def wrong(self, data: List[UInt8], which: Int, text: String) -> Error:
        """The refusal at number `which`."""
        return _refused_at(data, _number_at(data, self.start, min(which, max(len(self.values) - 1, 0))), text)


def _line_with(data: List[UInt8], start: Int, word: String) raises -> Int:
    """The line whose first word is `word`, at or after `start`, where a line begins: its first byte; -1: none."""
    var i = start
    var wanted = word.as_bytes()
    while i < len(data):  # small-loop(a section's lines: one look at each line's first byte)
        var first = i
        while first < len(data) and (data[first] == UInt8(32) or data[first] == UInt8(9)):  # small-loop(the blanks)
            first += 1
        var same = first + len(wanted) <= len(data)
        var k = 0
        while same and k < len(wanted):  # small-loop(a word)
            same = data[first + k] == wanted[k]
            k += 1
        if same and (first + k == len(data) or io_blank(data[first + k])):
            return i
        i = io_line_end(data, i, len(data)) + 1
    return -1


def _section(data: List[UInt8], name: String, needed: Bool) raises -> _Walk:
    """The numbers between $name and $Endname."""
    var head = _line_with(data, 0, "$" + name)
    if head < 0:
        if needed:
            raise _refused("the file has no section $" + name)
        return _Walk(List[Float64](), 0, name.copy())
    var start = min(io_line_end(data, head, len(data)) + 1, len(data))
    var end = _line_with(data, start, "$End" + name)
    if end < 0:
        raise _refused_at(data, head, "the section $" + name + " has no end")
    return _Walk(_numbers(data, start, end), start, "$" + name)


# ---------------------------------------------------------------- Gmsh


struct _Tags(Movable):
    """The places of nodes by the numbers a file gives them."""
    var keys: List[Int]  # number 2^32 + place, ascending

    def __init__(out self, numbers: List[Int]) raises:
        self.keys = List[Int](capacity=max(len(numbers), 1))
        var rising = True
        for k in range(len(numbers)):  # once a file: the keys, and whether they rise already
            rising = rising and (k == 0 or numbers[k] > numbers[k - 1])
            self.keys.append((numbers[k] << 32) | k)
        if not rising:
            var n = len(self.keys)

            def ascending(a: Int, b: Int) {imm n} -> Bool:
                _ = n
                return a < b

            sort(Span(unsafe_ptr=self.keys.unsafe_ptr(), length=n), ascending)
            for k in range(1, n):  # once a file: a number two nodes have would name either
                if (self.keys[k] >> 32) == (self.keys[k - 1] >> 32):
                    raise _refused("two nodes have the number " + String(self.keys[k] >> 32))

    def place(self, number: Int) -> Int:
        """Where node `number` stands; -1: there is none."""
        var n = len(self.keys)
        if n == 0:
            return -1
        var guess = number - (self.keys[0] >> 32)  # (numbers without a gap, as most files have them)
        if guess >= 0 and guess < n and (self.keys[guess] >> 32) == number:
            return self.keys[guess] & 0xFFFFFFFF
        var lo = 0
        var hi = n
        while lo < hi:  # small-loop(the halvings of a search)
            var mid = (lo + hi) // 2
            if (self.keys[mid] >> 32) < number:
                lo = mid + 1
            else:
                hi = mid
        if lo < n and (self.keys[lo] >> 32) == number:
            return self.keys[lo] & 0xFFFFFFFF
        return -1


def _gmsh_shape(code: Int) raises -> List[Int]:
    """Of an element type: its dimension, its shape, its degree, its nodes; an empty list: a type that no cell here has."""
    var none = List[Int]()
    if code == 15:
        return [0, -1, 1, 1]
    if code == 1 or code == 8:
        return [1, FK_INTERVAL, 1 if code == 1 else 2, 2 if code == 1 else 3]
    if code == 2 or code == 9:
        return [2, FK_TRIANGLE, 1 if code == 2 else 2, 3 if code == 2 else 6]
    if code == 3 or code == 10:
        return [2, FK_QUADRILATERAL, 1 if code == 3 else 2, 4 if code == 3 else 9]
    if code == 4 or code == 11:
        return [3, FK_TETRAHEDRON, 1 if code == 4 else 2, 4 if code == 4 else 10]
    if code == 5 or code == 12:
        return [3, FK_HEXAHEDRON, 1 if code == 5 else 2, 8 if code == 5 else 27]
    return none^


def _gmsh_type(data: List[UInt8], mut elements: _Walk) raises -> List[Int]:
    """The shape of the element type that stands next."""
    var code = elements.whole(data)
    var shape = _gmsh_shape(code)
    if len(shape) == 0:
        raise elements.wrong(data, elements.at - 1, "the file has elements of Gmsh's type " + String(code) + "; lines, triangles, quadrilaterals, tetrahedra "
                             + "and hexahedra of order 1 and (with a node in every middle) 2 are read")
    return shape^


def _gmsh_two(data: List[UInt8]) raises -> MeshText:
    """Version 2: a line a node, number x y z; a line an element, number type tags.. nodes."""
    var mesh = MeshText(False)
    var nodes = _section(data, "Nodes", True)
    var n = nodes.whole(data)
    var at = nodes.skip(data, 4 * n)
    var numbers = List[Int](capacity=max(n, 1))
    for k in range(n):  # once a file: the nodes' numbers and places
        numbers.append(nodes.whole_at(data, at + 4 * k))
        for c in range(3):  # small-loop(the coordinates)
            mesh.points.append(Float32(nodes.values[at + 4 * k + 1 + c]))
    var tags = _Tags(numbers)
    var elements = _section(data, "Elements", True)
    for _ in range(elements.whole(data)):  # once a file: an element's numbers, whose count its type and its tags state
        _ = elements.skip(data, 1)
        var shape = _gmsh_type(data, elements)
        var many = elements.whole(data)
        var first = elements.skip(data, many)
        var tag = elements.whole_at(data, first) if many > 0 else 0
        var held = elements.skip(data, shape[3])
        mesh.cells[shape[0]].shaped(shape[1], shape[2], shape[3])
        mesh.cells[shape[0]].tags.append(Int32(tag))
        mesh.cells[shape[0]].firsts.append(held)
        for j in range(shape[3]):  # small-loop(a cell's nodes)
            mesh.cells[shape[0]].nodes.append(elements.whole_at(data, held + j))
    _placed(mesh, tags, data, elements)
    return mesh^


def _gmsh_groups(data: List[UInt8]) raises -> List[List[Int]]:
    """Version 4.1's $Entities: of each dimension 0 .. 3 the entities' numbers and their first physical groups, by turns."""
    var groups = List[List[Int]](length=4, fill=List[Int]())
    var walk = _section(data, "Entities", False)
    if len(walk.values) == 0:
        return groups^
    var counts = List[Int]()
    for _ in range(4):  # small-loop(the dimensions)
        counts.append(walk.whole(data))
    for d in range(4):  # small-loop(the dimensions)
        for _ in range(counts[d]):  # small-loop(the entities of the geometry)
            groups[d].append(walk.whole(data))
            _ = walk.skip(data, 3 if d == 0 else 6)  # where it stands, or its box
            var many = walk.whole(data)
            var first = walk.skip(data, many)
            groups[d].append(walk.whole_at(data, first) if many > 0 else 0)
            if d > 0:
                var beside = walk.whole(data)
                _ = walk.skip(data, beside)  # its boundary
    return groups^


def _gmsh_four(data: List[UInt8]) raises -> MeshText:
    """Version 4.1: nodes and elements in blocks, one an entity of the geometry, whose physical group is its elements'."""
    var mesh = MeshText(False)
    var groups = _gmsh_groups(data)
    var nodes = _section(data, "Nodes", True)
    var blocks = nodes.whole(data)
    _ = nodes.skip(data, 3)
    var numbers = List[Int]()
    for _ in range(blocks):  # small-loop(the blocks)
        var d = nodes.whole(data)
        _ = nodes.skip(data, 1)
        var wide = 3 + (d if nodes.whole(data) != 0 else 0)  # (a parametric node has its parameters behind it)
        var many = nodes.whole(data)
        var first = nodes.skip(data, many)
        var at = nodes.skip(data, many * wide)
        for k in range(many):  # once a file: the nodes' numbers and places
            numbers.append(nodes.whole_at(data, first + k))
            for c in range(3):  # small-loop(the coordinates)
                mesh.points.append(Float32(nodes.values[at + k * wide + c]))
    var tags = _Tags(numbers)
    var elements = _section(data, "Elements", True)
    blocks = elements.whole(data)
    _ = elements.skip(data, 3)
    for _ in range(blocks):  # small-loop(the blocks)
        var d = elements.whole(data)
        var entity = elements.whole(data)
        var shape = _gmsh_type(data, elements)
        var many = elements.whole(data)
        var at = elements.skip(data, many * (1 + shape[3]))
        if many == 0:
            continue
        var tag = 0
        if d >= 0 and d < 4:
            for k in range(len(groups[d]) // 2):  # small-loop(the entities of the geometry)
                if groups[d][2 * k] == entity:
                    tag = groups[d][2 * k + 1]
        mesh.cells[shape[0]].shaped(shape[1], shape[2], shape[3])
        for k in range(many):  # once a file: the elements' nodes
            mesh.cells[shape[0]].tags.append(Int32(tag))
            mesh.cells[shape[0]].firsts.append(at + k * (1 + shape[3]) + 1)
            for j in range(shape[3]):  # small-loop(a cell's nodes)
                mesh.cells[shape[0]].nodes.append(elements.whole_at(data, at + k * (1 + shape[3]) + 1 + j))
    _placed(mesh, tags, data, elements)
    return mesh^


def _placed(mut mesh: MeshText, tags: _Tags, data: List[UInt8], elements: _Walk) raises:
    """The cells' nodes by their places."""
    for d in range(4):  # small-loop(the dimensions)
        var per = mesh.cells[d].per
        var missing = List[Int](length=max(mesh.cells[d].count(), 1), fill=-1)  # a cell's corner whose node is not there
        var nodes = List[Int]()
        swap(nodes, mesh.cells[d].nodes)

        def one(t: Int) {mut nodes, mut missing, imm tags, imm per}:
            for j in range(per):  # small-loop(a cell's nodes)
                var place = tags.place(nodes[t * per + j])
                if place < 0:
                    missing[t] = j
                nodes[t * per + j] = max(place, 0)

        host_items(one, len(missing) if per > 0 else 0, 8 * len(nodes))
        swap(nodes, mesh.cells[d].nodes)
        for t in range(len(missing)):  # once a file: a look at each cell's flag
            if missing[t] >= 0:
                var which = mesh.cells[d].firsts[t] + missing[t]
                raise elements.wrong(data, which, "an element names node " + String(elements.whole_at(data, which)) + ", which the file does not have")


# ---------------------------------------------------------------- VTK


def _vtk_shape(data: List[UInt8], types: _Walk, which: Int) raises -> List[Int]:
    """Of cell `which`'s type: its dimension, its shape, its degree, its nodes."""
    var code = types.whole_at(data, which)
    if code == 1:
        return [0, -1, 1, 1]
    if code == 3 or code == 21:
        return [1, FK_INTERVAL, 1 if code == 3 else 2, 2 if code == 3 else 3]
    if code == 5 or code == 22:
        return [2, FK_TRIANGLE, 1 if code == 5 else 2, 3 if code == 5 else 6]
    if code == 9 or code == 28 or code == 8:
        return [2, FK_QUADRILATERAL, 2 if code == 28 else 1, 9 if code == 28 else 4]
    if code == 10 or code == 24:
        return [3, FK_TETRAHEDRON, 1 if code == 10 else 2, 4 if code == 10 else 10]
    if code == 12 or code == 11:
        return [3, FK_HEXAHEDRON, 1, 8]
    raise types.wrong(data, which, "the file has cells of VTK's type " + String(code) + "; lines (3, 21), triangles (5, 22), quadrilaterals (8, 9, 28), "
                      + "tetrahedra (10, 24) and hexahedra (11, 12) are read")


def _vtk_run(data: List[UInt8], start: Int) raises -> Int:
    """The end of the lines of numbers that begin at `start`: the next line that begins with a letter, or the file's."""
    var i = start
    while i < len(data):  # small-loop(a section's lines: one look at each line's first byte)
        var first = i
        while first < len(data) and (data[first] == UInt8(32) or data[first] == UInt8(9)):  # small-loop(the blanks)
            first += 1
        if first < len(data):
            var c = data[first] | UInt8(32)
            if c >= UInt8(97) and c <= UInt8(122):
                return i
        i = io_line_end(data, i, len(data)) + 1
    return len(data)


def _vtk_after(data: List[UInt8], word: String, start: Int, mut words: List[String]) raises -> Int:
    """The line that begins with `word`, at or after `start`: its words, and where the next begins; -1: there is none."""
    var head = _line_with(data, start, word)
    if head < 0:
        return -1
    var end = io_line_end(data, head, len(data))
    words = io_words_of(data, head, end)
    return min(end + 1, len(data))


def _vtk(data: List[UInt8]) raises -> MeshText:
    """The legacy format's unstructured grid."""
    var mesh = MeshText(True)
    var end = io_line_end(data, 0, len(data))  # the version's line, the title's, then ASCII or BINARY
    end = io_line_end(data, min(end + 1, len(data)), len(data))
    var start = min(end + 1, len(data))
    end = io_line_end(data, start, len(data))
    var kinds = io_words_of(data, start, end)
    if len(kinds) != 1 or kinds[0].upper() != "ASCII":
        raise _refused("the VTK file is not ASCII; write it with ASCII numbers")
    var words = List[String]()
    if _vtk_after(data, "DATASET", end, words) < 0 or len(words) < 2 or words[1].upper() != "UNSTRUCTURED_GRID":
        raise _refused("the VTK file holds no DATASET UNSTRUCTURED_GRID")
    var body = _vtk_after(data, "POINTS", end, words)
    if body < 0:
        raise _refused("the VTK file has no POINTS")
    var said = words.copy()  # the head of the section: POINTS, their count, the numbers' type
    var points = _Walk(_numbers(data, body, _vtk_run(data, body)), body, String("POINTS"))
    for k in range(len(points.values)):  # once a file: the coordinates
        mesh.points.append(Float32(points.values[k]))
    if len(points.values) % 3 != 0 or len(said) < 2 or said[1] != String(len(points.values) // 3):
        raise points.wrong(data, len(points.values), "the section POINTS does not have three numbers for each of the points it states")
    body = _vtk_after(data, "CELLS", end, words)
    if body < 0:
        raise _refused("the VTK file has no CELLS")
    var offsets = List[Int]()  # where each cell's nodes begin among `held`, and the end
    var held: _Walk
    var gap = 0  # the numbers between two cells' nodes: in the older form the count of the next
    var inner = _vtk_after(data, "OFFSETS", body, words)
    if inner >= 0:  # version 5.1: the offsets, then the nodes
        var given = _Walk(_numbers(data, inner, _vtk_run(data, inner)), inner, String("CELLS"))
        for k in range(len(given.values)):  # once a file: the cells' offsets
            offsets.append(given.whole_at(data, k))
        inner = _vtk_after(data, "CONNECTIVITY", inner, words)
        if inner < 0:
            raise _refused_at(data, body, "the section CELLS has no CONNECTIVITY")
        held = _Walk(_numbers(data, inner, _vtk_run(data, inner)), inner, String("CELLS"))
    else:  # a cell's count of nodes, then the nodes
        gap = 1
        held = _Walk(_numbers(data, body, _vtk_run(data, body)), body, String("CELLS"))
        var at = 0
        while at < len(held.values):  # once a file: a cell's numbers, whose count its first states
            offsets.append(at + 1)
            at += 1 + max(held.whole_at(data, at), 0)
        offsets.append(at + 1)
    body = _vtk_after(data, "CELL_TYPES", end, words)
    if body < 0:
        raise _refused("the VTK file has no CELL_TYPES")
    var types = _Walk(_numbers(data, body, _vtk_run(data, body)), body, String("CELL_TYPES"))
    var tags = _Walk(List[Float64](), 0, String("tags"))
    body = _vtk_after(data, "CELL_DATA", end, words)
    while body >= 0:  # small-loop(the arrays of the cells)
        body = _vtk_after(data, "SCALARS", body, words)
        if body >= 0 and len(words) > 1 and words[1] == "tags":
            if _line_with(data, body, "LOOKUP_TABLE") == body:  # (its own line stands between the name and the numbers)
                body = min(io_line_end(data, body, len(data)) + 1, len(data))
            tags = _Walk(_numbers(data, body, _vtk_run(data, body)), body, String("tags"))
            break
    var count = len(types.values)
    if len(offsets) != count + 1 or (len(tags.values) != 0 and len(tags.values) != count):
        raise types.wrong(data, count, "CELLS, CELL_TYPES and the cells' tags do not have one row a cell each")
    for t in range(count):  # once a file: a cell's nodes
        var shape = _vtk_shape(data, types, t)
        var code = types.whole_at(data, t)
        if offsets[t] < 0 or offsets[t] + shape[3] > len(held.values):
            raise held.wrong(data, len(held.values), "the section CELLS ends before its numbers do")
        if offsets[t + 1] - gap - offsets[t] != shape[3]:
            raise held.wrong(data, offsets[t], "cell " + String(t) + " has " + String(offsets[t + 1] - gap - offsets[t]) + " points; its type "
                             + String(code) + " has " + String(shape[3]))
        mesh.cells[shape[0]].shaped(shape[1], shape[2], shape[3])
        mesh.cells[shape[0]].tags.append(Int32(tags.whole_at(data, t) if len(tags.values) > 0 else 0))
        for j in range(shape[3]):  # small-loop(a cell's nodes)
            var from_ = j ^ 1 if (code == 8 or code == 11) and (j & 2) != 0 else j  # (a pixel's corners are in the order of this library)
            var node = held.whole_at(data, offsets[t] + from_)
            if node < 0 or node >= mesh.nodes():
                raise held.wrong(data, offsets[t] + from_, "a cell names point " + String(node) + ", which the file does not have")
            mesh.cells[shape[0]].nodes.append(node)
    return mesh^


def mesh_parsed(data: List[UInt8]) raises -> MeshText:
    """A file's mesh, in the format its first words name."""
    var head = io_words_of(data, 0, io_line_end(data, 0, len(data)))
    if len(head) >= 2 and head[0] == "#" and head[1].lower() == "vtk":
        return _vtk(data)
    var at = _line_with(data, 0, "$MeshFormat")
    if at < 0:
        raise _refused("the file is neither a Gmsh .msh file ($MeshFormat) nor a legacy VTK file (# vtk DataFile)")
    var start = min(io_line_end(data, at, len(data)) + 1, len(data))
    var words = io_words_of(data, start, io_line_end(data, start, len(data)))
    if len(words) < 2 or words[1] != "0":
        raise _refused("the Gmsh file is binary; save it in ASCII (Mesh.Binary = 0)")
    if words[0].startswith("2"):
        return _gmsh_two(data)
    if words[0] == "4.1":
        return _gmsh_four(data)
    raise _refused("the Gmsh file has version " + words[0] + "; 2 and 4.1 are read")


def mesh_corner(kind: Int, v: Int) -> Int:
    """The place among a file's corners of this library's local vertex v."""
    return v ^ 1 if (kind == FK_QUADRILATERAL or kind == FK_HEXAHEDRON) and (v & 2) != 0 else v


def mesh_middles(kind: Int, vtk: Bool) raises -> List[Int]:
    """Of a cell of degree 2 the file's places of its nodes beyond the corners, in this library's order: the edges', the faces', the middle."""
    if kind == FK_INTERVAL:
        return [2]
    if kind == FK_TRIANGLE:
        return [4, 5, 3]
    if kind == FK_QUADRILATERAL:
        return [4, 7, 5, 6, 8]
    if kind == FK_TETRAHEDRON:
        if vtk:
            return [9, 8, 5, 7, 6, 4]
        return [8, 9, 5, 7, 6, 4]
    return [8, 9, 10, 11, 12, 13, 15, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]


# ---------------------------------------------------------------- writing


struct MeshGiven(Movable):
    """What a writer writes: points of d coordinates, cells and facets in this library's order, a number each, and a table of numbers a point and a
    cell (0 columns: none)."""
    var d: Int
    var kind: Int
    var facet_kind: Int
    var points: List[Float32]
    var cells: List[Int32]
    var facets: List[Int32]
    var cell_tags: List[Int32]
    var facet_tags: List[Int32]
    var point_data: List[Float32]
    var point_cols: Int
    var cell_data: List[Float32]
    var cell_cols: Int

    def __init__(out self, d: Int, kind: Int):
        self.d = d
        self.kind = kind
        self.facet_kind = -1  # (a vertex)
        if kind == FK_TRIANGLE or kind == FK_QUADRILATERAL:
            self.facet_kind = FK_INTERVAL
        elif kind != FK_INTERVAL:
            self.facet_kind = FK_TRIANGLE if kind == FK_TETRAHEDRON else FK_QUADRILATERAL
        self.points = List[Float32]()
        self.cells = List[Int32]()
        self.facets = List[Int32]()
        self.cell_tags = List[Int32]()
        self.facet_tags = List[Int32]()
        self.point_data = List[Float32]()
        self.point_cols = 0
        self.cell_data = List[Float32]()
        self.cell_cols = 0

    def rows(self) -> Int:
        return len(self.facet_tags) + len(self.cell_tags)

    def row_kind(self, t: Int) -> Int:
        """The shape of row t: the facets, then the cells."""
        return self.facet_kind if t < len(self.facet_tags) else self.kind

    def row_tag(self, t: Int) -> Int:
        var facets = len(self.facet_tags)
        return Int(self.facet_tags[t]) if t < facets else Int(self.cell_tags[t - facets])

    def row_nodes(self, t: Int, first: Int) -> String:
        """The row's nodes, counted from `first`, in the files' order, a blank before each."""
        var facets = len(self.facet_tags)
        var kind = self.row_kind(t)
        var per = 1 if kind < 0 else fem_vertices(kind)
        var text = String()
        for j in range(per):  # small-loop(a row's nodes)
            var at = mesh_corner(kind, j)
            var node = self.facets[t * per + at] if t < facets else self.cells[(t - facets) * per + at]
            text += " " + String(Int(node) + first)
        return text^


def _lines(mut texts: List[String], count: Int, work: Int, mesh: MeshGiven, which: Int, var head: String):
    """`head` and then rows 0 .. count - 1 of section `which` (`_row`) behind `texts`, the parts over the host's cores."""
    var parts = (count + _WRITTEN - 1) // _WRITTEN
    texts.append(head^)
    var first = len(texts)
    for _ in range(parts):  # small-loop(one text a part)
        texts.append(String())

    def one(p: Int) {mut texts, imm mesh, imm which, imm count, imm first}:
        var text = String()
        for t in range(p * _WRITTEN, min((p + 1) * _WRITTEN, count)):  # this part's rows
            text += _row(mesh, which, t)
        texts[first + p] = text^

    host_items(one, parts, work * count)


comptime _W_MSH_NODE = 0
comptime _W_MSH_ELEMENT = 1
comptime _W_MSH_POINT_DATA = 2
comptime _W_MSH_CELL_DATA = 3
comptime _W_VTK_POINT = 4
comptime _W_VTK_CELL = 5
comptime _W_VTK_TYPE = 6
comptime _W_VTK_TAG = 7
comptime _W_VTK_POINT_DATA = 8
comptime _W_VTK_CELL_DATA = 9


def _numbers_text(values: List[Float32], at: Int, count: Int, room: Int) -> String:
    """`count` numbers from `at` on and zeros up to `room`, a blank before each: the fewest digits that read back as the float32."""
    var text = String()
    for k in range(room):  # small-loop(a row's numbers)
        text += " " + (io_single_text(Float64(values[at + k])) if k < count else String("0"))
    return text^


def _row(mesh: MeshGiven, which: Int, t: Int) -> String:
    """Line t of a section."""
    if which == _W_MSH_NODE:
        return String(t + 1) + _numbers_text(mesh.points, t * mesh.d, mesh.d, 3) + "\n"
    if which == _W_MSH_ELEMENT:
        var codes: List[Int] = [15, 1, 2, 3, 4, 5]
        var tag = String(mesh.row_tag(t))
        return String(t + 1) + " " + String(codes[mesh.row_kind(t) + 1]) + " 2 " + tag + " " + tag + mesh.row_nodes(t, 1) + "\n"
    if which == _W_MSH_POINT_DATA:
        return String(t + 1) + _numbers_text(mesh.point_data, t * mesh.point_cols, mesh.point_cols, mesh.point_cols) + "\n"
    if which == _W_MSH_CELL_DATA:
        return String(len(mesh.facet_tags) + t + 1) + _numbers_text(mesh.cell_data, t * mesh.cell_cols, mesh.cell_cols, mesh.cell_cols) + "\n"
    if which == _W_VTK_POINT:
        return String(_numbers_text(mesh.points, t * mesh.d, mesh.d, 3).strip()) + "\n"
    if which == _W_VTK_CELL:
        var kind = mesh.row_kind(t)
        return String(1 if kind < 0 else fem_vertices(kind)) + mesh.row_nodes(t, 0) + "\n"
    if which == _W_VTK_TYPE:
        var codes: List[Int] = [1, 3, 5, 9, 10, 12]
        return String(codes[mesh.row_kind(t) + 1]) + "\n"
    if which == _W_VTK_TAG:
        return String(mesh.row_tag(t)) + "\n"
    if which == _W_VTK_POINT_DATA:
        return String(_numbers_text(mesh.point_data, t * mesh.point_cols, mesh.point_cols, mesh.point_cols).strip()) + "\n"
    var facets = len(mesh.facet_tags)  # (a facet has no row of the cells' numbers: zeros)
    var cell = t - facets
    return String(_numbers_text(mesh.cell_data, max(cell, 0) * mesh.cell_cols, mesh.cell_cols if cell >= 0 else 0, mesh.cell_cols).strip()) + "\n"


def msh_written(mesh: MeshGiven) -> List[UInt8]:
    """Gmsh's format, version 2.2 in ASCII."""
    var n = len(mesh.points) // mesh.d
    var texts = List[String]()
    _lines(texts, n, 128, mesh, _W_MSH_NODE, "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" + String(n) + "\n")
    _lines(texts, mesh.rows(), 64, mesh, _W_MSH_ELEMENT, "$EndNodes\n$Elements\n" + String(mesh.rows()) + "\n")
    texts.append(String("$EndElements\n"))
    if mesh.point_cols > 0:
        _lines(texts, n, 64, mesh, _W_MSH_POINT_DATA, _data_head("NodeData", "point_data", mesh.point_cols, n))
        texts.append(String("$EndNodeData\n"))
    if mesh.cell_cols > 0:
        var cells = len(mesh.cell_tags)
        _lines(texts, cells, 64, mesh, _W_MSH_CELL_DATA, _data_head("ElementData", "cell_data", mesh.cell_cols, cells))
        texts.append(String("$EndElementData\n"))
    return io_joined(texts)


def _data_head(section: String, name: String, cols: Int, rows: Int) -> String:
    """One name, one time (0), three whole numbers: the step, the columns, the rows."""
    return "$" + section + "\n1\n\"" + name + "\"\n1\n0\n3\n0\n" + String(cols) + "\n" + String(rows) + "\n"


def vtk_written(mesh: MeshGiven) -> List[UInt8]:
    """The legacy VTK format, version 3.0 in ASCII."""
    var n = len(mesh.points) // mesh.d
    var rows = mesh.rows()
    var size = rows + len(mesh.facets) + len(mesh.cells)
    var texts = List[String]()
    _lines(texts, n, 128, mesh, _W_VTK_POINT,
           "# vtk DataFile Version 3.0\nMojolearn mesh\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS " + String(n) + " float\n")
    _lines(texts, rows, 64, mesh, _W_VTK_CELL, "CELLS " + String(rows) + " " + String(size) + "\n")
    _lines(texts, rows, 8, mesh, _W_VTK_TYPE, "CELL_TYPES " + String(rows) + "\n")
    _lines(texts, rows, 8, mesh, _W_VTK_TAG, "CELL_DATA " + String(rows) + "\nSCALARS tags int 1\nLOOKUP_TABLE default\n")
    if mesh.cell_cols > 0:
        _lines(texts, rows, 64, mesh, _W_VTK_CELL_DATA,
               "FIELD FieldData 1\ncell_data " + String(mesh.cell_cols) + " " + String(rows) + " float\n")
    if mesh.point_cols > 0:
        _lines(texts, n, 64, mesh, _W_VTK_POINT_DATA,
               "POINT_DATA " + String(n) + "\nFIELD FieldData 1\npoint_data " + String(mesh.point_cols) + " " + String(n) + " float\n")
    return io_joined(texts)
