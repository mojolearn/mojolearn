# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE THE NUMBERS OF A SPARSE ITERATION MATRIX STAND (lane S11): host code, once an integration, in words of the order of the entries and
never of n^2. The matrices a call gives (L, M, the structure of the program's Jacobian) as one form, a CSR whose columns ascend strictly in
every row; the union of their places; where each entry of the union stands in each of them; and the groups of columns that share no row.

THE GROUPS ARE differentiate.group_columns' (differentiate/sparse_body.mojo `gc_cell`: Curtis, Powell and Reid's greedy rule in the columns'
order), found here from the entries: a column takes the smallest group that no earlier column in one of its rows has. That body holds a set of
m bits a column, n^2 / 32 words, which is what a large system has no room for; the rule and so the groups are the same.

PARALLEL: the passes over rows are split over the cores; the groups and the prefix sums are serial by their definition. State: none."""
from std.memory import unsafe_memcpy
from core.d64_words import dadd, dfrom_f32, dto_f32, dv, dw
from core.device_lent import lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.host_column import host_items
from core.lent_sparse import HomeSparse
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_coo_triples, sparse_desc_read
from core.sparse_coo_csr_impl import sparse_csc_to_csr
from operators.words import ON_HEAD, OW_HEAD, OperatorView, op_double, op_int, op_words
from spectral.sparse_lent import lent_home_operand, operand_there
from spectral.sparse_operand import sparse_operand
from core.pinned_scalar import pk_a


struct StiffCsr(Copyable, Movable):
    """A matrix of n rows: `ptr` n + 1 offsets, `idx` the columns, `val` the values, or (`wide`, of a float64 run's linear and mass) the values as
    float64 words, `val` then being empty."""

    var n: Int
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var wide: List[UInt64]

    def __init__(out self, n: Int):
        """No entry."""
        self.n = n
        self.ptr = List[Int32](length=n + 1, fill=Int32(0))
        self.idx = List[Int32]()
        self.val = List[Float32]()
        self.wide = List[UInt64]()

    def nnz(self) -> Int:
        return Int(self.ptr[self.n])

    @always_inline
    def word[W: DType](self, e: Int) -> Scalar[W]:
        """Entry e as a word of the run."""
        comptime if W == DType.uint64:
            return rebind[Scalar[W]](self.wide[e] if len(self.wide) > 0 else dfrom_f32(self.val[e]))
        else:
            return rebind[Scalar[W]](self.val[e])

    @always_inline
    def number(self, e: Int) -> Float64:
        """Entry e."""
        return dv(self.word[DType.uint64](e))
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
        if len(self.wide) > 0:  # (the numbers follow their places)
            var places = List[Int32]()
            var moved = self.turned_places(places)
            moved.val.clear()
            moved.wide = _at_places(self.wide, places, entries)
            return moved^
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


def _at_places(numbers: List[UInt64], places: List[Int32], count: Int) -> List[UInt64]:
    """numbers[places[e]] for e < count."""
    var made = List[UInt64](length=max(count, 1), fill=UInt64(0))

    def one(e: Int) {mut made, imm numbers, imm places}:
        made[e] = numbers[Int(places[e])]

    host_items(one, count, count)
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
    if len(a.wide) > 0:
        made.wide = List[UInt64](length=max(made.nnz(), 1), fill=UInt64(0))

        def fill_wide(r: Int) {mut made, imm a}:
            var at = Int(made.ptr[r]) - 1
            for e in range(Int(a.ptr[r]), Int(a.ptr[r + 1])):
                if e == Int(a.ptr[r]) or a.idx[e] != a.idx[e - 1]:
                    at += 1
                    made.idx[at] = a.idx[e]
                    made.wide[at] = a.wide[e]
                else:
                    made.wide[at] = dadd(made.wide[at], a.wide[e])

        host_items(fill_wide, n, a.nnz() + n)
        return made^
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
    (spectral/sparse_lent.mojo `lent_home_operand`): the ordering and the places are made of its structure on the host. A dense float64 one is
    rounded to float32, a number a place."""
    if (dtype & SPARSE_LAYOUT_BIT) == 0 and (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F64:
        var made = stiff_matrix_wide(address, dtype, n, who)
        made.val = _rounded(made.wide)
        made.wide.clear()
        return made^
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
    return _in_order(made^)


def _in_order(var made: StiffCsr) raises -> StiffCsr:
    """`made` with every row's columns ascending and each place once, its numbers added in their order: itself where it is so already."""
    var n = made.n
    var ascends = List[Int32](length=n, fill=Int32(1))

    def check(r: Int) {mut ascends, imm made}:
        for e in range(Int(made.ptr[r]) + 1, Int(made.ptr[r + 1])):
            if made.idx[e] <= made.idx[e - 1]:
                ascends[r] = Int32(0)

    host_items(check, n, made.nnz() + n)
    for r in range(n):  # small-loop(one test a row, at admission)
        if ascends[r] == Int32(0):
            return _summed(made.turned()).turned()
    return made^


def stiff_matrix_wide(address: Int, dtype: Int, n: Int, who: String) raises -> StiffCsr:
    """`stiff_matrix` of a float64 run (`StiffCsr.wide`): the numbers as they were given, float64 or ones that float64 holds exactly."""
    if (dtype & SPARSE_LAYOUT_BIT) == 0:
        var double = (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F64
        if not on_device(dtype):
            if double:
                return _dense_wide[DType.float64](address, n)
            return _dense_wide[DType.float32](address, n)
        if double:
            var words = lent_home[DType.float64](address, n * n)
            var made = _dense_wide[DType.float64](Int(words.unsafe_ptr()), n)
            _ = len(words)  # read through its address above
            return made^
        var words = lent_home(address, n * n)
        var made = _dense_wide[DType.float32](Int(words.unsafe_ptr()), n)
        _ = len(words)  # likewise
        return made^
    var home = HomeSparse()
    var at = home.address_of(address)  # (the caller's own, where nothing of it is on the device)
    var d = sparse_desc_read(at, n, n, who)
    if d.nnz > 0 and d.data == 0:
        raise Error("ValueError: mojolearn." + who + " needs its stored values (data is NULL, a pattern matrix)")
    var places = StiffStored(at, dtype, n, who)
    var made = StiffCsr(n)
    for u in range(places.count):  # serial by its definition: a count by rows
        made.ptr[Int(places.rows[u]) + 1] += Int32(1)
    for r in range(n):  # serial by its definition: each offset needs the previous
        made.ptr[r + 1] += made.ptr[r]
    var free = made.ptr.copy()
    made.idx = List[Int32](length=max(places.count, 1), fill=Int32(0))
    var order = List[Int32](length=max(places.count, 1), fill=Int32(0))
    for u in range(places.count):  # serial by its definition: a stable order by rows
        var r = Int(places.rows[u])
        made.idx[Int(free[r])] = places.cols[u]
        order[Int(free[r])] = Int32(u)
        free[r] += Int32(1)
    if d.data_dtype == MEMBER_F64:
        made.wide = _wide_at[DType.float64](d.data, order, places.count)
    elif d.data_dtype == MEMBER_F32:
        made.wide = _wide_at[DType.float32](d.data, order, places.count)
    elif d.data_dtype == MEMBER_I32:
        made.wide = _wide_at[DType.int32](d.data, order, places.count)
    elif d.data_dtype == MEMBER_I64:
        made.wide = _wide_at[DType.int64](d.data, order, places.count)
    else:
        raise Error("TypeError: mojolearn." + who + " holds real numbers (float32, float64, int32 or int64)")
    _ = len(home.words)  # the parts it brought home are read through the descriptor's addresses above
    return _in_order(made^)


def stiff_matrix_of(a: OperatorView) raises -> StiffCsr:
    """The square matrix that a linear operator of float64 numbers is (its root's kind ON_MATRIX: operators/words.mojo)."""
    var p = op_words(a.address)
    var body = OW_HEAD + ON_HEAD
    var made = StiffCsr(a.rows)
    var entries = op_int(p, body)
    var offsets = body + 1
    var columns = offsets + a.rows + 1
    var numbers = columns + entries
    made.idx = List[Int32](length=max(entries, 1), fill=Int32(0))
    made.wide = List[UInt64](length=max(entries, 1), fill=UInt64(0))

    def row(r: Int) {mut made, imm p, imm offsets, imm columns, imm numbers}:
        made.ptr[r + 1] = Int32(op_int(p, offsets + r + 1))
        for e in range(op_int(p, offsets + r), op_int(p, offsets + r + 1)):
            made.idx[e] = Int32(op_int(p, columns + e))
            made.wide[e] = op_double(p, numbers + 2 * e)

    host_items(row, a.rows, entries + a.rows)
    return _in_order(made^)


def _rounded(numbers: List[UInt64]) -> List[Float32]:
    """The float32 nearest to each."""
    var count = len(numbers)
    var made = List[Float32](length=count, fill=Float32(0))

    def one(e: Int) {mut made, imm numbers}:
        made[e] = dto_f32(numbers[e])

    host_items(one, count, count)
    return made^


def _wide_at[D: DType](address: Int, order: List[Int32], count: Int) -> List[UInt64]:
    """Number order[e] of the array at `address`, as float64 words."""
    var given = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=address)
    var made = List[UInt64](length=max(count, 1), fill=UInt64(0))

    def one(e: Int) {mut made, imm order, imm given}:
        made[e] = dw(Float64(given[unsafe_offset=Int(order[e])]))

    host_items(one, count, count)
    return made^


def _dense_wide[D: DType](address: Int, n: Int) -> StiffCsr:
    """The numbers of the n x n array at `address` that are not 0 (a NaN among them), row by row."""
    var given = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=address)
    var made = StiffCsr(n)

    def count(r: Int) {mut made, imm given, imm n}:
        var kept = 0
        for c in range(n):
            kept += 1 if given[unsafe_offset=r * n + c] != 0 else 0
        made.ptr[r + 1] = Int32(kept)

    host_items(count, n, n * n)
    for r in range(n):  # serial by its definition: each offset needs the previous
        made.ptr[r + 1] += made.ptr[r]
    made.idx = List[Int32](length=max(made.nnz(), 1), fill=Int32(0))
    made.wide = List[UInt64](length=max(made.nnz(), 1), fill=UInt64(0))

    def fill(r: Int) {mut made, imm given, imm n}:
        var at = Int(made.ptr[r])
        for c in range(n):
            var v = given[unsafe_offset=r * n + c]
            if v != 0:
                made.idx[at] = Int32(c)
                made.wide[at] = dw(Float64(v))
                at += 1

    host_items(fill, n, n * n)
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


def stiff_laid[W: DType = DType.float32](u: StiffCsr, a: StiffCsr) -> List[Scalar[W]]:
    """a's values at u's entries, 0 where it has none, as words of the run."""
    var places = stiff_places(u, a)
    var made = List[Scalar[W]](length=max(u.nnz(), 1), fill=Scalar[W](0))  # (0 in either word)

    def row(r: Int) {mut made, imm places, imm u, imm a}:
        for e in range(Int(u.ptr[r]), Int(u.ptr[r + 1])):
            if places[e] >= 0:
                made[e] = a.word[W](Int(places[e]))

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

    def __init__(out self, u: StiffCsr, m: StiffCsr, B: Int, double: Bool, numbers: List[Int32], algebraic: List[Float32]) raises:
        """`u`: the union's places; `m`: M's, which the off-diagonal blocks have alone. `numbers`: where each entry of u has its number (a
        transpose's: `turned_places`), empty: where it stands. `algebraic`: not 0 at the columns that are algebraic variables, whose entries
        are kind 3 and not 0; empty: there is none."""
        var n = u.n
        var moved = len(numbers) > 0
        var half = B * n
        var own = u.nnz()
        var beside = m.nnz() if double else 0
        self.order = 2 * half if double else half
        var total = B * (own + beside) * (2 if double else 1)
        if total > 2147483647 or self.order > 2147483646 or B * own > 2147483647:
            raise Error("MemoryError: mojolearn.integrate.solve_ivp: the iteration matrix has more than 2^31 - 1 entries")
        # (locals, which the closure below captures whole, and then the fields)
        var ptr = List[Int32](length=self.order + 1, fill=Int32(0))
        var idx = List[Int32](length=max(total, 1), fill=Int32(0))
        var source = List[Int32](length=max(total, 1), fill=Int32(0))
        var kind = List[Int32](length=max(total, 1), fill=Int32(0))
        var places = stiff_places(u, m)
        var mixed = len(algebraic) > 0
        for row in range(self.order):  # serial by its definition: each offset needs the previous
            var r = row % n
            var wide = Int(u.ptr[r + 1] - u.ptr[r]) + (Int(m.ptr[r + 1] - m.ptr[r]) if double else 0)
            ptr[row + 1] = ptr[row] + Int32(wide)

        def fill(row: Int) {mut idx, mut source, mut kind, imm ptr, imm u, imm places, imm numbers, imm algebraic, imm moved, imm mixed, imm n,
                            imm half, imm own, imm double}:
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
                    if diagonal and mixed and algebraic[Int(u.idx[e])] != Float32(0):
                        kind[at] = Int32(3)
                    at += 1

        host_items(fill, self.order, total + self.order)
        self.ptr = ptr^
        self.idx = idx^
        self.source = source^
        self.kind = kind^


# ---------------------------------------------------------------- what the numbers say


def stiff_least_mass(m: StiffCsr) -> Float64:
    """A number that no eigenvalue of a symmetric positive definite M is under, or is under by little: the least over the rows of Gershgorin's disc
    (the diagonal less the others' sizes) where every one is above 0, else an eighth of the least diagonal, the bound of a consistent mass
    matrix of linear elements in up to three dimensions (A. J. Wathen, IMA J. Numer. Anal. 7 (1987) 449: 1/2 for simplices, 1/8 for bricks).
    Rows without an entry, the algebraic equations, are left out; 1 where no diagonal is above 0. Once an integration."""
    var own = List[Float64](length=m.n, fill=0.0)  # by row: the diagonal, and the others' sizes
    var others = List[Float64](length=m.n, fill=0.0)

    def row(r: Int) {mut own, mut others, imm m}:
        for e in range(Int(m.ptr[r]), Int(m.ptr[r + 1])):
            if Int(m.idx[e]) == r:
                own[r] += m.number(e)
            else:
                others[r] += abs(m.number(e))

    host_items(row, m.n, m.nnz() + m.n)
    var disc = Float64(0)
    var diagonal = Float64(0)
    var found = False
    for r in range(m.n):  # small-loop(the least of the rows' two numbers, at admission)
        if own[r] == 0.0 and others[r] == 0.0:
            continue
        disc = min(disc, own[r] - others[r]) if found else own[r] - others[r]
        diagonal = min(diagonal, own[r]) if found else own[r]
        found = True
    if disc > 0.0:
        return disc
    return 0.125 * diagonal if diagonal > 0.0 else 1.0


def stiff_turning(a: StiffCsr) raises -> Float64:
    """A bound of the imaginary parts of a's eigenvalues: those of its skew part (a - a^T) / 2 (Bendixson), by its largest row sum of sizes; 0 for a
    symmetric matrix. Once an integration of an exponential method."""
    var b = a.turned()
    var sums = List[Float64](length=a.n, fill=0.0)

    def row(r: Int) {mut sums, imm a, imm b}:  # the row of both, merged
        var i = Int(a.ptr[r])
        var j = Int(b.ptr[r])
        while i < Int(a.ptr[r + 1]) or j < Int(b.ptr[r + 1]):
            var from_a = i < Int(a.ptr[r + 1]) and (j >= Int(b.ptr[r + 1]) or a.idx[i] <= b.idx[j])
            var from_b = j < Int(b.ptr[r + 1]) and (i >= Int(a.ptr[r + 1]) or b.idx[j] <= a.idx[i])
            sums[r] += abs((a.number(i) if from_a else 0.0) - (b.number(j) if from_b else 0.0))
            i += 1 if from_a else 0
            j += 1 if from_b else 0

    host_items(row, a.n, 2 * a.nnz() + a.n)
    var most = Float64(0)
    for r in range(a.n):  # small-loop(the largest of the rows' numbers, at admission)
        most = max(most, sums[r])
    return 0.5 * most


struct StiffStored(Movable):
    """The row and the column of each number a matrix argument stores, in the caller's own order (a CSC's by columns, a COO's as given, a repeated
    place as often as it is there): what a gradient in those numbers is made in. A dense array's are its places: no list."""

    var count: Int
    var dense: Bool
    var rows: List[Int32]
    var cols: List[Int32]

    def __init__(out self, address: Int, dtype: Int, n: Int, who: String) raises:
        self.dense = (dtype & SPARSE_LAYOUT_BIT) == 0
        self.rows = List[Int32]()
        self.cols = List[Int32]()
        self.count = n * n
        if self.dense:
            return
        var d = sparse_desc_read(address, n, n, who)
        d.data = 0  # (the structure alone, which is the host's: the numbers may be on the device)
        var held = sparse_coo_triples(d, who)
        self.count = d.nnz
        self.rows = List[Int32](unsafe_uninit_length=max(d.nnz, 1))
        self.cols = List[Int32](unsafe_uninit_length=max(d.nnz, 1))
        if d.nnz > 0:
            unsafe_memcpy(dest=self.rows.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=held.block[0]), count=d.nnz)
            unsafe_memcpy(dest=self.cols.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=held.block[1]), count=d.nnz)
        _ = held^  # (read through its addresses above)
