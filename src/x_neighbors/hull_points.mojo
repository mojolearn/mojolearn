# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POINTS OF A HULL AND THEIR EXACT SIGNS (lanes w780 and w781, 2026-12-23), for x_neighbors/hull.mojo (the CPU
column's insertion), x_neighbors/hull_dev.mojo (a GPU column's rounds) and x_neighbors/hull_tables.mojo (both columns'
answers).

Whether a point lies outside a facet is the sign of a determinant of differences of coordinates. A float64 (on a device a
float32) value gives it when it is larger than the most its rounding can be; else the coordinates, which are whole numbers
times one power of two, are taken modulo enough primes near 2^31 to hold any such determinant, and the sign is read from its
mixed-radix digits: no rounding at all. Whether several facets lie in general directions is the rank of their normals, by
the same primes: a rank modulo any prime is at most the true one, and the primes together hold every minor, so the greatest
rank found is the true rank (`normal_cell`, `rank_cell`).

THE POINT AT INFINITY AND A POINT ON ITS FACET'S PLANE. A facet with the point at infinity stands upright over a flat side of
the points' own hull. A further point p of that side is on its plane, neither outside nor inside. It is outside when the
facet across the finite ridge sees it, that is, when p lies within the sphere through the ridge's points in that side
(`tie_cell`): so points on one line or face of the outline are joined in their order, and no flat simplex is made of them.

ONE BODY. A cell here is an inlined function of typed pointers: the CPU column calls it on lists, a GPU column in a kernel.
Its arithmetic modulo a prime (`mod_*`) is on 31-bit residues in 64-bit words, which every GPU has; its float64 arithmetic
(`f_*`) is on the numbers' words, the processor's own on the CPU and core/soft_f64.mojo's on a GPU, both correctly rounded
operation by operation, so the bits are the same. No state."""
from std.math import sqrt
from std.memory import bitcast
from checks.numerics import identical_mul64
from core.host_column import host_items
from core.soft_f64 import sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_sqrt, sf64_from_int

comptime HULL_NONE = Int32(-1)
comptime HULL_FEW_TEXT = "RuntimeError: QH6214 qhull input error: not enough points to construct initial simplex (the points span fewer dimensions than they have)"
#: the fixed order in which both columns take the points: core/shuffle_iterator.mojo's permutation of this seed
comptime HULL_ORDER_SEED = UInt32(20251223)
comptime _FRACTION = UInt64(0xFFFFFFFFFFFFF)
comptime _PART = 1024


# ---------------------------------------------------------------- float64 numbers as their words


@always_inline
def f_add[SOFT: Bool](a: UInt64, b: UInt64) -> UInt64:
    comptime if SOFT:
        return sf64_add(a, b)
    else:
        return bitcast[DType.uint64](bitcast[DType.float64](a) + bitcast[DType.float64](b))


@always_inline
def f_sub[SOFT: Bool](a: UInt64, b: UInt64) -> UInt64:
    comptime if SOFT:
        return sf64_sub(a, b)
    else:
        return bitcast[DType.uint64](bitcast[DType.float64](a) - bitcast[DType.float64](b))


@always_inline
def f_mul[SOFT: Bool](a: UInt64, b: UInt64) -> UInt64:
    comptime if SOFT:
        return sf64_mul(a, b)
    else:
        return bitcast[DType.uint64](identical_mul64(bitcast[DType.float64](a), bitcast[DType.float64](b)))


@always_inline
def f_div[SOFT: Bool](a: UInt64, b: UInt64) -> UInt64:
    comptime if SOFT:
        return sf64_div(a, b)
    else:
        return bitcast[DType.uint64](bitcast[DType.float64](a) / bitcast[DType.float64](b))


@always_inline
def f_sqrt[SOFT: Bool](a: UInt64) -> UInt64:
    comptime if SOFT:
        return sf64_sqrt(a)
    else:
        return bitcast[DType.uint64](sqrt(bitcast[DType.float64](a)))


@always_inline
def f_int[SOFT: Bool](a: Int) -> UInt64:
    comptime if SOFT:
        return sf64_from_int(a)
    else:
        return bitcast[DType.uint64](Float64(a))


@always_inline
def f_neg(a: UInt64) -> UInt64:
    return a ^ (UInt64(1) << 63)


@always_inline
def f_size(a: UInt64) -> UInt64:
    """A number that orders as |a| does."""
    return a & ~(UInt64(1) << 63)


# ---------------------------------------------------------------- modulo a prime below 2^31


@always_inline
def mod_mul(a: UInt64, b: UInt64, q: UInt64) -> UInt64:
    return (a * b) % q


@always_inline
def mod_pow(a: UInt64, e_in: UInt64, q: UInt64) -> UInt64:
    var r = UInt64(1)
    var b = a % q
    var e = e_in
    while e > 0:
        if e & 1 != 0:
            r = mod_mul(r, b, q)
        b = mod_mul(b, b, q)
        e >>= 1
    return r


@always_inline
def mod_word(mant: Int64, power: UInt64, q: UInt64) -> UInt64:
    """mant * power modulo q (`power` a residue)."""
    var r = mod_mul(UInt64(mant if mant >= 0 else -mant) % q, power, q)
    return r if mant >= 0 or r == 0 else q - r


@always_inline
def mod_det[o: MutOrigin, //](a: MutPointer[UInt64, o], dim: Int, q: UInt64) -> UInt64:
    """The determinant of the dim x dim residues in `a` (overwritten), by elimination."""
    var det = UInt64(1)
    for k in range(dim):
        var pivot = k
        while pivot < dim and a[pivot * dim + k] == 0:
            pivot += 1
        if pivot == dim:
            return UInt64(0)
        if pivot != k:
            for c in range(k, dim):
                var swapped = a[k * dim + c]
                a[k * dim + c] = a[pivot * dim + c]
                a[pivot * dim + c] = swapped
            det = (q - det) % q
        det = mod_mul(det, a[k * dim + k], q)
        var turn = mod_pow(a[k * dim + k], q - 2, q)
        for r in range(k + 1, dim):
            var scale = mod_mul(a[r * dim + k], turn, q)
            if scale != 0:
                for c in range(k + 1, dim):
                    a[r * dim + c] = (a[r * dim + c] + q - mod_mul(scale, a[k * dim + c], q)) % q
    return det


@always_inline
def mod_rank[o: MutOrigin, //](a: MutPointer[UInt64, o], rows: Int, cols: Int, q: UInt64) -> Int:
    """The rank of the rows x cols residues in `a` (overwritten)."""
    var rank = 0
    for c in range(cols):
        if rank == rows:
            break
        var pivot = rank
        while pivot < rows and a[pivot * cols + c] == 0:
            pivot += 1
        if pivot == rows:
            continue
        for t in range(cols):
            var swapped = a[rank * cols + t]
            a[rank * cols + t] = a[pivot * cols + t]
            a[pivot * cols + t] = swapped
        var turn = mod_pow(a[rank * cols + c], q - 2, q)
        for r in range(rank + 1, rows):
            var scale = mod_mul(a[r * cols + c], turn, q)
            for t in range(c, cols):
                a[r * cols + t] = (a[r * cols + t] + q - mod_mul(scale, a[rank * cols + t], q)) % q
        rank += 1
    return rank


@always_inline
def mod_digit[d: Origin, o: Origin, //](
    residue: UInt64, digits: Pointer[Int64, d], turns: Pointer[UInt64, o], which: Int, count: Int, q: UInt64
) -> Int64:
    """Digit `which` of the number whose residue modulo prime `which` is `residue`: its symmetric mixed-radix form over the
    primes, of which `digits` holds the ones before. The last digit that is not 0 has the number's sign."""
    var t = residue
    for j in range(which):
        var low = digits[j] % Int64(q)
        t = mod_mul((t + q - UInt64(low if low >= 0 else low + Int64(q))) % q, turns[which * count + j], q)
    return Int64(t) if t <= q // 2 else Int64(t) - Int64(q)


def _is_prime(p: Int) -> Bool:
    """Trial division (p odd, below 2^31)."""
    var q = 3
    while q * q <= p:
        if p % q == 0:
            return False
        q += 2
    return True


def _factorial_bits(n: Int) -> Int:
    """An upper bound of log2(n!)."""
    var bits = 0
    for k in range(2, n + 1):
        var b = 0
        while (1 << b) < k:
            b += 1
        bits += b
    return bits


# ---------------------------------------------------------------- the cells of the points


@always_inline
def point_cell[ox: Origin, on: MutOrigin, om: MutOrigin, os: MutOrigin, //, SOFT: Bool](
    points: Pointer[UInt64, ox], i: Int, given: Int, dim: Int, near: MutPointer[UInt64, on], mant: MutPointer[Int64, om],
    shift: MutPointer[Int32, os], mut low: Int, mut high: Int, mut top: Int, mut size: Int,
):
    """Point i about the first point (`near`; a lifted set's last coordinate the square sum), and each given coordinate as
    mant 2^shift, mant odd (0 0 for a 0). `low` and `high` keep the least and the greatest shift, `top` the greatest end of
    a coordinate's bits, `size` the greatest exponent field of `near`."""
    var square = UInt64(0)
    for j in range(given):
        var v = points[i * given + j]
        var c = f_sub[SOFT](v, points[j])
        near[i * dim + j] = c
        square = f_add[SOFT](square, f_mul[SOFT](c, c))
        size = max(size, Int((c >> 52) & UInt64(0x7FF)))
        var m = v & _FRACTION
        var e = Int((v >> 52) & UInt64(0x7FF))
        if e == 0:
            e = 1
        else:
            m |= UInt64(1) << 52
        if m == 0:
            e = 0
        else:
            var step = 32
            while step > 0:  # the zero bits below the lowest set one
                if m & ((UInt64(1) << UInt64(step)) - 1) == 0:
                    m >>= UInt64(step)
                    e += step
                step //= 2
            var width = 1
            step = 32
            while step > 0:
                if (m >> UInt64(width + step - 1)) != 0:
                    width += step
                step //= 2
            low = min(low, e)
            high = max(high, e)
            top = max(top, e + width)
        mant[i * given + j] = -Int64(m) if (v >> 63) != 0 else Int64(m)
        shift[i * given + j] = Int32(e)
    if dim > given:
        near[i * dim + given] = square


@always_inline
def residue_cell[om: Origin, os: Origin, op: Origin, //](
    mant: Pointer[Int64, om], shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int, at: Int, which: Int,
    q: UInt64,
) -> UInt64:
    """A given coordinate modulo prime `which` (`width` powers of two each)."""
    return mod_word(mant[at], powers[which * width + Int(shift[at])], q)


@always_inline
def gap_cell[om: Origin, os: Origin, op: Origin, oa: MutOrigin, //](
    point: Int, foot: Int, dim: Int, n: Int, given: Int, pole: Int, mant: Pointer[Int64, om], shift: Pointer[Int32, os],
    powers: Pointer[UInt64, op], width: Int, which: Int, q: UInt64, a: MutPointer[UInt64, oa], at: Int,
):
    """The row point - foot modulo prime `which`, in the first `dim` coordinates, at a[at ..]; the infinite point (number
    n): its direction."""
    if point == n:
        for c in range(dim):
            a[at + c] = UInt64(0)
        a[at + dim - 1] = UInt64(1) if pole > 0 else q - 1
        return
    var square = UInt64(0)
    for c in range(given):
        var w = residue_cell(mant, shift, powers, width, point * given + c, which, q)
        var b = residue_cell(mant, shift, powers, width, foot * given + c, which, q)
        if dim > given:
            square = (square + mod_mul(w, w, q) + q - mod_mul(b, b, q)) % q
        if c < dim:
            a[at + c] = (w + q - b) % q
    if dim > given:
        a[at + dim - 1] = square


@always_inline
def foot_slot[ov: Origin, //](vert: Pointer[Int32, ov], f: Int, dim: Int, n: Int) -> Int:
    """The place of a facet's first finite corner: 0 or 1."""
    return 1 if Int(vert[f * dim]) == n else 0


@always_inline
def on_plane_cell[ov: Origin, om: Origin, os: Origin, op: Origin, oq: Origin, oa: MutOrigin, //](
    vert: Pointer[Int32, ov], f: Int, x: Int, dim: Int, n: Int, given: Int, pole: Int, mant: Pointer[Int64, om],
    shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int, primes: Pointer[UInt64, oq], count: Int,
    a: MutPointer[UInt64, oa],
) -> Bool:
    """Whether point x is on facet f's plane: its determinant is 0 modulo every prime. One prime answers nearly every point
    that is not. `a`: dim x dim words."""
    var slot = foot_slot(vert, f, dim, n)
    var foot = Int(vert[f * dim + slot])
    for which in range(count):
        var q = primes[which]
        var r = 0
        for t in range(dim + 1):
            if t != slot:
                gap_cell(x if t == dim else Int(vert[f * dim + t]), foot, dim, n, given, pole, mant, shift, powers, width,
                         which, q, a, r * dim)
                r += 1
        if mod_det(a, dim, q) != 0:
            return False
    return True


@always_inline
def tie_cell[
    ov: Origin, of: Origin, om: Origin, os: Origin, op: Origin, oq: Origin, ot: Origin, od: MutOrigin, oa: MutOrigin, //
](
    vert: Pointer[Int32, ov], f: Int, x: Int, first: Pointer[Int32, of], dim: Int, n: Int, given: Int, pole: Int,
    mant: Pointer[Int64, om], shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int,
    primes: Pointer[UInt64, oq], turns: Pointer[UInt64, ot], count: Int, digits: MutPointer[Int64, od],
    a: MutPointer[UInt64, oa],
) -> Bool:
    """Whether point x, on the plane of the facet f that has the point at infinity, is outside it (the module note). With a
    point o of the starting simplex `first` off that plane, the ridge's points and o span a sloping plane; within the
    upright one it cuts where every such plane through the ridge does. x is outside when it is on the other side of it from
    the point at infinity. `digits`: count words; `a`: dim x dim."""
    var slot = foot_slot(vert, f, dim, n)
    var foot = Int(vert[f * dim + slot])
    for k in range(given + 1):  # a corner of the facet, or another point on its plane, gives 0 for the infinite point
        var up = 0
        var side = 0
        for turn in range(2):  # the infinite point, then x
            var sign = 0
            for which in range(count):
                var q = primes[which]
                var r = 0
                for t in range(dim):
                    var w = Int(vert[f * dim + t])
                    if t != slot and w != n:
                        gap_cell(w, foot, dim, n, given, pole, mant, shift, powers, width, which, q, a, r * dim)
                        r += 1
                gap_cell(Int(first[k]), foot, dim, n, given, pole, mant, shift, powers, width, which, q, a, r * dim)
                gap_cell(n if turn == 0 else x, foot, dim, n, given, pole, mant, shift, powers, width, which, q, a,
                         (r + 1) * dim)
                var digit = mod_digit(mod_det(a, dim, q), digits, turns, which, count, q)
                digits[which] = digit
                if digit != 0:
                    sign = 1 if digit > 0 else -1
            if turn == 0:
                up = sign
                if up == 0:
                    break
            else:
                side = sign
        if up != 0:
            return side == -up
    return False


@always_inline
def normal_cell[ov: Origin, om: Origin, os: Origin, op: Origin, oa: MutOrigin, ow: MutOrigin, //](
    vert: Pointer[Int32, ov], f: Int, dim: Int, n: Int, given: Int, pole: Int, mant: Pointer[Int64, om],
    shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int, which: Int, q: UInt64, a: MutPointer[UInt64, oa],
    row: MutPointer[UInt64, ow],
) -> Bool:
    """A multiple of facet f's normal modulo prime `which` in row[0 .. dim) (`vert`: `dim` points a facet; `a`: (dim - 1) x
    dim words, `row`: 2 dim); False when the facet has none modulo this prime."""
    var slot = foot_slot(vert, f, dim, n)
    var foot = Int(vert[f * dim + slot])
    var rows = 0
    for t in range(dim):
        if t != slot:
            gap_cell(Int(vert[f * dim + t]), foot, dim, n, given, pole, mant, shift, powers, width, which, q, a, rows * dim)
            rows += 1
    # to the reduced form: a row per direction, its pivot column in row[dim + r]; one column (`open`) without a pivot
    var open = -1
    var done = 0
    for c in range(dim):
        var pivot = done
        while pivot < rows and a[pivot * dim + c] == 0:
            pivot += 1
        if pivot == rows:
            if open >= 0:
                return False
            open = c
            continue
        var turn = mod_pow(a[pivot * dim + c], q - 2, q)
        for t in range(dim):
            var moved = a[done * dim + t]
            a[done * dim + t] = mod_mul(a[pivot * dim + t], turn, q)
            if pivot != done:
                a[pivot * dim + t] = moved
        for r in range(rows):
            var scale = a[r * dim + c]
            if r != done and scale != 0:
                for t in range(dim):
                    a[r * dim + t] = (a[r * dim + t] + q - mod_mul(scale, a[done * dim + t], q)) % q
        row[dim + done] = UInt64(c)
        done += 1
    row[open] = UInt64(1)
    for r in range(rows):
        row[Int(row[dim + r])] = (q - a[r * dim + open]) % q
    return True


@always_inline
def rank_cell[ow: MutOrigin, oh: MutOrigin, //](
    row: MutPointer[UInt64, ow], held: MutPointer[UInt64, oh], rank: Int, need: Int, dim: Int, q: UInt64
) -> Int:
    """The number of directions with `row` added to the `rank` ones in `held` (need x dim words, each 1 at its own column,
    then those columns)."""
    for r in range(rank):
        var scale = row[Int(held[need * dim + r])]
        if scale != 0:
            for t in range(dim):
                row[t] = (row[t] + q - mod_mul(scale, held[r * dim + t], q)) % q
    var at = 0
    while at < dim and row[at] == 0:
        at += 1
    if at == dim:
        return rank
    if rank + 1 == need:
        return need
    var turn = mod_pow(row[at], q - 2, q)
    for t in range(dim):
        held[rank * dim + t] = mod_mul(row[t], turn, q)
    held[need * dim + rank] = UInt64(at)
    return rank + 1


# ---------------------------------------------------------------- the points


struct HullPoints(Movable):
    """The points in the hull's space (`dim` coordinates: the given ones and, `lifted`, their square sum): float64 words
    about the first point, and exactly, each given coordinate mant * 2^shift of one unit. Point number `n` is the point
    at infinity of a lifted set, up the last axis (`pole` 1) or down it (-1). A GPU column holds the points' own arrays on
    the device and leaves them empty here; the primes' tables, whose size is set by the coordinates' bits and not by the
    number of points, are made on the host for both."""
    var n: Int
    var given: Int
    var dim: Int
    var lifted: Bool
    var pole: Int
    var near: List[UInt64]
    var mant: List[Int64]
    var shift: List[Int32]
    var primes: List[UInt64]
    var count: Int  # the first of them hold any determinant (`exact_sign`), all of them any minor of normals
    var powers: List[UInt64]  # 2^s modulo each prime, s = 0 .. most
    var most: Int
    var turns: List[UInt64]  # the inverse of prime j modulo prime i, at [i * count + j]

    def __init__(out self, n: Int, given: Int, lifted: Bool, pole: Int):
        """Without the points' arrays and the tables."""
        self.n = n
        self.given = given
        self.dim = given + (1 if lifted else 0)
        self.lifted = lifted
        self.pole = pole
        self.near = List[UInt64]()
        self.mant = List[Int64]()
        self.shift = List[Int32]()
        self.primes = List[UInt64]()
        self.powers = List[UInt64]()
        self.turns = List[UInt64]()
        self.count = 0
        self.most = 0

    def __init__(out self, points: List[UInt64], n: Int, given: Int, lifted: Bool, pole: Int):
        """The CPU column's: the points over the host's cores, `_PART` of them an item."""
        self = Self(n, given, lifted, pole)
        var dim = self.dim
        self.near = List[UInt64](length=n * dim, fill=UInt64(0))
        self.mant = List[Int64](length=n * given, fill=Int64(0))
        self.shift = List[Int32](length=n * given, fill=Int32(0))
        var parts = (n + _PART - 1) // _PART
        var lows = List[Int](length=parts, fill=0)
        var highs = List[Int](length=parts, fill=0)
        var tops = List[Int](length=parts, fill=0)
        var px = points.unsafe_ptr()
        var pn = self.near.unsafe_ptr()
        var pm = self.mant.unsafe_ptr()
        var ps = self.shift.unsafe_ptr()
        var pl = lows.unsafe_ptr()
        var ph = highs.unsafe_ptr()
        var pt = tops.unsafe_ptr()

        def split(k: Int) {imm px, imm pn, imm pm, imm ps, imm pl, imm ph, imm pt, imm n, imm given, imm dim}:
            var low = 1 << 20
            var high = 0
            var top = 0
            var size = 0
            for i in range(k * _PART, min(n, (k + 1) * _PART)):  # the part's points
                point_cell[False](px, i, given, dim, pn, pm, ps, low, high, top, size)
            pl[k] = low
            ph[k] = high
            pt[k] = top

        host_items(split, parts, 16 * n * given)
        var low = lows[0]
        var high = highs[0]
        var top = tops[0]
        for k in range(1, parts):  # the parts
            low = min(low, lows[k])
            high = max(high, highs[k])
            top = max(top, tops[k])

        def lower(k: Int) {imm pm, imm ps, imm n, imm given, imm low}:
            for t in range(k * _PART * given, min(n, (k + 1) * _PART) * given):  # the part's coordinates
                if pm[t] != 0:
                    ps[t] -= Int32(low)

        host_items(lower, parts, n * given)
        self.tables(low, high, top)

    def tables(mut self, low: Int, high: Int, top: Int):
        """The primes and their tables, for coordinates whose bits stand from 2^low to below 2^top, the highest shift
        `high`."""
        self.most = max(0, high - low)
        var bits = max(1, top - low) + 1  # a difference of two
        var total = self.given * bits + _factorial_bits(self.dim) + 2
        if self.lifted:
            total += 2 * bits + _factorial_bits(self.given) + 2
        self.count = total // 30 + 1
        var all = max(self.count, (self.dim * (total + 8)) // 30 + 1)
        var p = 2147483647
        while len(self.primes) < all:  # the primes below 2^31, downward (each above 2^30)
            if _is_prime(p):
                self.primes.append(UInt64(p))
            p -= 2
        var width = self.most + 1
        var count = self.count
        self.powers = List[UInt64](length=all * width, fill=UInt64(0))
        self.turns = List[UInt64](length=count * count, fill=UInt64(0))
        var primes = self.primes.unsafe_ptr()
        var powers = self.powers.unsafe_ptr()
        var turns = self.turns.unsafe_ptr()

        def one(i: Int) {imm primes, imm powers, imm turns, imm width, imm count}:
            var q = primes[i]
            var w = UInt64(1)
            for s in range(width):  # prime i's powers of two
                powers[i * width + s] = w
                w = (w + w) % q
            if i < count:
                for j in range(i):  # the inverses of the primes before it
                    turns[i * count + j] = mod_pow(primes[j], q - 2, q)

        host_items(one, all, all * width + 64 * count * count)

    def exact_sign(self, ids: List[Int32], dim: Int) -> Int:
        """The sign of the dim x dim determinant whose rows are ids[r] - ids[0], r = 1 .. dim (the infinite point: its
        direction), in the first `dim` coordinates; ids[0] is finite."""
        var digits = List[Int64](length=self.count, fill=Int64(0))
        var sign = 0
        var a = List[UInt64](length=dim * dim, fill=UInt64(0))
        for which in range(self.count):
            var q = self.primes[which]
            for r in range(dim):
                gap_cell(Int(ids[r + 1]), Int(ids[0]), dim, self.n, self.given, self.pole, self.mant.unsafe_ptr(),
                         self.shift.unsafe_ptr(), self.powers.unsafe_ptr(), self.most + 1, which, q, a.unsafe_ptr(), r * dim)
            var digit = mod_digit(mod_det(a.unsafe_ptr(), dim, q), digits.unsafe_ptr(), self.turns.unsafe_ptr(), which,
                                  self.count, q)
            digits[which] = digit
            if digit != 0:
                sign = 1 if digit > 0 else -1
        return sign

    def tie(self, vert: List[Int32], f: Int, x: Int, first: List[Int32]) -> Bool:
        """`tie_cell` on the CPU column."""
        var digits = List[Int64](length=self.count, fill=Int64(0))
        var a = List[UInt64](length=self.dim * self.dim, fill=UInt64(0))
        return tie_cell(vert.unsafe_ptr(), f, x, first.unsafe_ptr(), self.dim, self.n, self.given, self.pole,
                        self.mant.unsafe_ptr(), self.shift.unsafe_ptr(), self.powers.unsafe_ptr(), self.most + 1,
                        self.primes.unsafe_ptr(), self.turns.unsafe_ptr(), self.count, digits.unsafe_ptr(), a.unsafe_ptr())

    def spans(self, chosen: List[Int32], candidate: Int) -> Bool:
        """The candidate leaves the flat through the chosen points, in the given coordinates."""
        var rows = len(chosen)
        var a = List[UInt64](length=rows * self.given, fill=UInt64(0))
        for which in range(self.count):
            for r in range(rows):
                gap_cell(candidate if r == rows - 1 else Int(chosen[r + 1]), Int(chosen[0]), self.given, self.n, self.given,
                         self.pole, self.mant.unsafe_ptr(), self.shift.unsafe_ptr(), self.powers.unsafe_ptr(),
                         self.most + 1, which, self.primes[which], a.unsafe_ptr(), r * self.given)
            if mod_rank(a.unsafe_ptr(), rows, self.given, self.primes[which]) == rows:
                return True
        return False
