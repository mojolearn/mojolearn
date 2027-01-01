# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE THE NUMBERS OF A SPARSE ITERATION MATRIX STAND (lane S11): host code, once an integration, in words of the order of the entries and
never of n^2. The matrices a call gives (L, M, the structure of the program's Jacobian) as one form, a CSR whose columns ascend strictly in
every row; the union of their places; where each entry of the union stands in each of them; and the groups of columns that share no row.

THE GROUPS ARE differentiate.group_columns' (differentiate/sparse_body.mojo `gc_cell`: Curtis, Powell and Reid's greedy rule in the columns'
order), found here from the entries: a column takes the smallest group that no earlier column in one of its rows has. That body holds a set of
m bits a column, n^2 / 32 words, which is what a large system has no room for; the rule and so the groups are the same.

PARALLEL: the passes over rows are split over the cores; the groups and the prefix sums are serial by their definition. State: none."""
from core.host_column import host_items
from core.sparse_coo_csr_impl import sparse_csc_to_csr
from spectral.sparse_lent import lent_home_operand, operand_there
from spectral.sparse_operand import sparse_operand
from pkpd.bodies import FPtr, IPtr, pk_a


struct StiffCsr(Copyable, Movable):
    """A matrix of n rows: `ptr` n + 1 offsets, `idx` the columns, `val` the values."""

    var n: Int
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]

    def __init__(out self, n: Int):
        """No entry."""
        self.n = n
        self.ptr = List[Int32](length=n + 1, fill=Int32(0))
        self.idx = List[Int32]()
        self.val = List[Float32]()

    def nnz(self) -> Int:
        return Int(self.ptr[self.n])

    def turned_places(self, mut places: List[Int32]) raises -> StiffCsr:
        """The transpose's structure, and for each of its entries this one's."""
        var entries = self.nnz()
        var made = StiffCsr(self.n)
        made.idx = List[Int32](length=max(entries, 1), fill=Int32(0))
        made.val = List[Float32](length=max(entries, 1), fill=Float32(0))
        places = List[Int32](length=max(entries, 1), fill=Int32(0))
        if entries == 0:
            return made^
        if sparse_csc_to_csr[True](self.n, self.n, entries, Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()), 0,
                                   Int(made.ptr.unsafe_ptr()), Int(made.idx.unsafe_ptr()), 0, Int(places.unsafe_ptr())) != 0:
            raise Error("ValueError: mojolearn.integrate.solve_ivp: a sparse matrix has an index outside its shape")
        _ = len(self.ptr)  # read and written through their addresses above
        _ = len(self.idx)
        _ = len(made.ptr)
        _ = len(made.idx)
        _ = len(places)
        return made^

    def turned(self) raises -> StiffCsr:
        """The transpose: a row's columns ascend whatever the order inside this one's rows, and equal places keep their order."""
        var entries = self.nnz()
        var made = StiffCsr(self.n)
        if entries == 0:
            return made^
        made.idx = List[Int32](unsafe_uninit_length=entries)
        made.val = List[Float32](unsafe_uninit_length=entries)
        if sparse_csc_to_csr[False](self.n, self.n, entries, Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()),
                                    Int(self.val.unsafe_ptr()), Int(made.ptr.unsafe_ptr()), Int(made.idx.unsafe_ptr()),
                                    Int(made.val.unsafe_ptr()), 0) != 0:
            raise Error("ValueError: mojolearn.integrate.solve_ivp: a sparse matrix has an index outside its shape")
        _ = len(self.ptr)  # read and written through their addresses above
        _ = len(self.idx)
        _ = len(self.val)
        _ = len(made.ptr)
        _ = len(made.idx)
        _ = len(made.val)
        return made^


def _summed(a: StiffCsr) -> StiffCsr:
    """`a`, whose rows' columns ascend, with equal neighbours made one entry, their values added in order."""
    var n = a.n
    var made = StiffCsr(n)

    def count(r: Int) {mut made, imm a}:
        var kept = 0
        for e in range(Int(a.ptr[r]), Int(a.ptr[r + 1])):
            if e == Int(a.ptr[r]) or a.idx[e] != a.idx[e - 1]:
                kept += 1
        made.ptr[r + 1] = Int32(kept)

    host_items(count, n, a.nnz() + n)
    for r in range(n):  # serial by its definition: each offset needs the previous
        made.ptr[r + 1] += made.ptr[r]
    made.idx = List[Int32](length=max(made.nnz(), 1), fill=Int32(0))
    made.val = List[Float32](length=max(made.nnz(), 1), fill=Float32(0))

    def fill(r: Int) {mut made, imm a}:
        var at = Int(made.ptr[r]) - 1
        for e in range(Int(a.ptr[r]), Int(a.ptr[r + 1])):
            if e == Int(a.ptr[r]) or a.idx[e] != a.idx[e - 1]:
                at += 1
                made.idx[at] = a.idx[e]
                made.val[at] = a.val[e]
            else:
                made.val[at] = pk_a(made.val[at], a.val[e])

    host_items(fill, n, a.nnz() + n)
    return made^


def stiff_matrix(address: Int, dtype: Int, n: Int, who: String) raises -> StiffCsr:
    """The n x n matrix argument at `address`, a sparse descriptor or dense float32 numbers; one on the device comes home for it, once, counted
    (spectral/sparse_lent.mojo `lent_home_operand`): the ordering and the places are made of its structure on the host."""
    var at = address
    var kind = dtype
    if operand_there(address, dtype):
        var home = lent_home_operand(address, dtype, n, n)
        at = home.address()
        kind = home.dtype
        var made = _of_operand(at, kind, n, who)
        _ = home^  # read through its address above
        return made^
    return _of_operand(at, kind, n, who)


def _of_operand(address: Int, dtype: Int, n: Int, who: String) raises -> StiffCsr:
    var op = sparse_operand(address, dtype, n, n, who)
    var made = StiffCsr(n)
    var entries = op.csr.entries
    var offsets = op.csr.offset_words()
    var columns = op.csr.column_words()
    var values = op.csr.value_words()
    made.idx = List[Int32](unsafe_uninit_length=max(entries, 1))
    made.val = List[Float32](unsafe_uninit_length=max(entries, 1))

    def row(r: Int) {mut made, imm offsets, imm columns, imm values}:
        made.ptr[r + 1] = offsets.unsafe_load(r + 1)
        for e in range(Int(offsets.unsafe_load(r)), Int(offsets.unsafe_load(r + 1))):
            made.idx[e] = columns.unsafe_load(e)
            made.val[e] = values.unsafe_load(e)

    host_items(row, n, entries + n)
    _ = op^  # read through its addresses above
    var ascends = List[Int32](length=n, fill=Int32(1))

    def check(r: Int) {mut ascends, imm made}:
        for e in range(Int(made.ptr[r]) + 1, Int(made.ptr[r + 1])):
            if made.idx[e] <= made.idx[e - 1]:
                ascends[r] = Int32(0)

    host_items(check, n, entries + n)
    for r in range(n):  # small-loop(one test a row, at admission)
        if ascends[r] == Int32(0):
            return _summed(made.turned()).turned()
    return made^


def stiff_identity(n: Int) -> StiffCsr:
    var made = StiffCsr(n)
    made.idx = List[Int32](length=n, fill=Int32(0))
    made.val = List[Float32](length=n, fill=Float32(1))
    for r in range(n):  # small-loop(the identity's entries, at admission)
        made.ptr[r + 1] = Int32(r + 1)
        made.idx[r] = Int32(r)
    return made^


def stiff_union(a: StiffCsr, b: StiffCsr) -> StiffCsr:
    """Every place either holds, its values 0."""
    var n = a.n
    var made = StiffCsr(n)

    def count(r: Int) {mut made, imm a, imm b}:
        var i = Int(a.ptr[r])
        var j = Int(b.ptr[r])
        var kept = 0
        while i < Int(a.ptr[r + 1]) or j < Int(b.ptr[r + 1]):
            var from_a = i < Int(a.ptr[r + 1]) and (j >= Int(b.ptr[r + 1]) or a.idx[i] <= b.idx[j])
            var from_b = j < Int(b.ptr[r + 1]) and (i >= Int(a.ptr[r + 1]) or b.idx[j] <= a.idx[i])
            i += 1 if from_a else 0
            j += 1 if from_b else 0
            kept += 1
        made.ptr[r + 1] = Int32(kept)

    host_items(count, n, a.nnz() + b.nnz() + n)
    for r in range(n):  # serial by its definition: each offset needs the previous
        made.ptr[r + 1] += made.ptr[r]
    made.idx = List[Int32](length=max(made.nnz(), 1), fill=Int32(0))
    made.val = List[Float32](length=max(made.nnz(), 1), fill=Float32(0))

    def fill(r: Int) {mut made, imm a, imm b}:
        var i = Int(a.ptr[r])
        var j = Int(b.ptr[r])
        for at in range(Int(made.ptr[r]), Int(made.ptr[r + 1])):
            var from_a = i < Int(a.ptr[r + 1]) and (j >= Int(b.ptr[r + 1]) or a.idx[i] <= b.idx[j])
            var from_b = j < Int(b.ptr[r + 1]) and (i >= Int(a.ptr[r + 1]) or b.idx[j] <= a.idx[i])
            made.idx[at] = a.idx[i] if from_a else b.idx[j]
            i += 1 if from_a else 0
            j += 1 if from_b else 0

    host_items(fill, n, a.nnz() + b.nnz() + n)
    return made^


def stiff_places(u: StiffCsr, a: StiffCsr) -> List[Int32]:
    """For each entry of `u` the entry of `a` at its place, -1: none; `a`'s places are among u's."""
    var found = List[Int32](length=max(u.nnz(), 1), fill=Int32(-1))

    def row(r: Int) {mut found, imm u, imm a}:
        var i = Int(a.ptr[r])
        for e in range(Int(u.ptr[r]), Int(u.ptr[r + 1])):
            if i < Int(a.ptr[r + 1]) and a.idx[i] == u.idx[e]:
                found[e] = Int32(i)
                i += 1

    host_items(row, u.n, u.nnz() + a.nnz() + u.n)
    return found^


def stiff_laid(u: StiffCsr, a: StiffCsr) -> List[Float32]:
    """a's values at u's entries, 0 where it has none."""
    var places = stiff_places(u, a)
    var made = List[Float32](length=max(u.nnz(), 1), fill=Float32(0))

    def row(r: Int) {mut made, imm places, imm u, imm a}:
        for e in range(Int(u.ptr[r]), Int(u.ptr[r + 1])):
            if places[e] >= 0:
                made[e] = a.val[Int(places[e])]

    host_items(row, u.n, u.nnz() + u.n)
    return made^


def stiff_groups(s: StiffCsr, mut count: Int) raises -> List[Int32]:
    """Each column's group (module note), and how many there are."""
    var n = s.n
    var by_column = s.turned()
    var group = List[Int32](length=n, fill=Int32(-1))
    var taken = List[Int32](length=n + 1, fill=Int32(-1))  # taken[g] is the last column that met group g
    count = 0
    for j in range(n):  # serial by its definition: each column from the ones before it
        for x in range(Int(by_column.ptr[j]), Int(by_column.ptr[j + 1])):
            var r = Int(by_column.idx[x])
            for e in range(Int(s.ptr[r]), Int(s.ptr[r + 1])):  # the columns of one of its rows
                var g = group[Int(s.idx[e])]
                if g >= 0:
                    taken[Int(g)] = Int32(j)
        var own = 0
        while taken[own] == Int32(j):
            own += 1
        group[j] = Int32(own)
        count = max(count, own + 1)
    return group^


struct StiffLayout(Movable):
    """The CSR arrays of an iteration matrix of B states, or of a complex one's real form of twice the order, and for each entry the number it is
    made of (stiff/cells.mojo `MatrixNumber`): its place among the B states' Jacobian entries, and its kind."""

    var order: Int
    var ptr: List[Int32]
    var idx: List[Int32]
    var source: List[Int32]
    var kind: List[Int32]

    def __init__(out self, u: StiffCsr, m: StiffCsr, B: Int, double: Bool, numbers: List[Int32]) raises:
        """`u`: the union's places; `m`: M's, which the off-diagonal blocks have alone. `numbers`: where each entry of u has its number (a
        transpose's: `turned_places`), empty: where it stands."""
        var n = u.n
        var moved = len(numbers) > 0
        var half = B * n
        var own = u.nnz()
        var beside = m.nnz() if double else 0
        self.order = 2 * half if double else half
        var total = B * (own + beside) * (2 if double else 1)
        if total > 2147483647 or self.order > 2147483646 or B * own > 2147483647:
            raise Error("MemoryError: mojolearn.integrate.solve_ivp: the iteration matrix has more than 2^31 - 1 entries")
        self.ptr = List[Int32](length=self.order + 1, fill=Int32(0))
        self.idx = List[Int32](length=max(total, 1), fill=Int32(0))
        self.source = List[Int32](length=max(total, 1), fill=Int32(0))
        self.kind = List[Int32](length=max(total, 1), fill=Int32(0))
        var places = stiff_places(u, m)
        for row in range(self.order):  # serial by its definition: each offset needs the previous
            var r = row % n
            var wide = Int(u.ptr[r + 1] - u.ptr[r]) + (Int(m.ptr[r + 1] - m.ptr[r]) if double else 0)
            self.ptr[row + 1] = self.ptr[row] + Int32(wide)
        ref ptr = self.ptr
        ref idx = self.idx
        ref source = self.source
        ref kind = self.kind

        def fill(row: Int) {mut idx, mut source, mut kind, imm ptr, imm u, imm places, imm numbers, imm moved, imm n, imm half, imm own,
                            imm double}:
            var low = row >= half
            var at = Int(ptr[row])
            var state = (row - half if low else row) // n
            var r = row % n
            for block in range(2 if double else 1):  # small-loop(the row's blocks, the left one first)
                var diagonal = (block == 1) == low
                var shift = state * n + (half if block == 1 else 0)
                for e in range(Int(u.ptr[r]), Int(u.ptr[r + 1])):
                    if not diagonal and places[e] < 0:
                        continue
                    idx[at] = u.idx[e] + Int32(shift)
                    source[at] = Int32(state * own + (Int(numbers[e]) if moved else e))
                    kind[at] = Int32(0) if diagonal else (Int32(2) if low else Int32(1))
                    at += 1

        host_items(fill, self.order, total + self.order)
