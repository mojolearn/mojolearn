# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POINTS OF A HULL AND THEIR EXACT SIGNS (lanes w780 and w781, 2026-12-23), for x_neighbors/hull.mojo (the CPU
column's insertion and the answers) and x_neighbors/hull_dev.mojo (a GPU column's rounds).

Whether a point lies outside a facet is the sign of a determinant of differences of coordinates. A float64 (on a device a
float32) value gives it when it is larger than the most its rounding can be; else the coordinates, which are whole numbers
times one power of two, are taken modulo enough primes near 2^31 to hold any such determinant, and the sign is read from its
mixed-radix digits (`HullPoints.exact_sign`): no rounding at all. Whether several facets lie in general directions is the
rank of their normals, by the same primes: a rank modulo any prime is at most the true one, and the primes together hold
every minor, so the greatest rank found is the true rank (`HullPoints.normals_rank`).

The arithmetic modulo a prime (`mod_*`) is one body for the host and the device: 31-bit residues in 64-bit words, which every
GPU has. No state."""
from std.memory import bitcast
from checks.numerics import identical_mul64

comptime HULL_NONE = Int32(-1)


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


# ---------------------------------------------------------------- the points


struct HullPoints(Movable):
    """The points in the hull's space (`dim` coordinates: the given ones and, `lifted`, their square sum): in float64
    about the first point, and exactly, each given coordinate mant * 2^shift of one unit. Point number `n` is the point
    at infinity of a lifted set, up the last axis (`pole` 1) or down it (-1)."""
    var n: Int
    var given: Int
    var dim: Int
    var lifted: Bool
    var pole: Int
    var near: List[Float64]
    var mant: List[Int64]
    var shift: List[Int32]
    var primes: List[UInt64]
    var count: Int  # the first of them hold any determinant (`exact_sign`), all of them any minor of normals
    var powers: List[UInt64]  # 2^s modulo each prime, s = 0 .. most
    var most: Int
    var turns: List[UInt64]  # the inverse of prime j modulo prime i, at [i * count + j]

    def __init__(out self, points: List[Float64], n: Int, given: Int, lifted: Bool, pole: Int):
        self.n = n
        self.given = given
        self.dim = given + (1 if lifted else 0)
        self.lifted = lifted
        self.pole = pole
        self.near = List[Float64](capacity=n * self.dim)
        self.mant = List[Int64](capacity=n * given)
        self.shift = List[Int32](capacity=n * given)
        self.primes = List[UInt64]()
        self.powers = List[UInt64]()
        self.turns = List[UInt64]()
        var lowest = 1 << 20
        var bits = 1  # the most bits of a coordinate in the unit 2^lowest
        var top = -(1 << 20)
        for i in range(n):  # one pass over the coordinates, once per hull
            var square = 0.0
            for j in range(given):
                var v = points[i * given + j]
                var c = v - points[j]
                self.near.append(c)
                square += identical_mul64(c, c)
                var word = bitcast[DType.uint64](v)
                var m = Int64(word & UInt64(0xFFFFFFFFFFFFF))
                var e = Int((word >> 52) & UInt64(0x7FF))
                if e == 0:
                    e = 1
                else:
                    m |= Int64(1) << 52
                if m == 0:
                    e = 0
                else:
                    while m & 1 == 0:
                        m >>= 1
                        e += 1
                    lowest = min(lowest, e)
                    var width = 0
                    while (m >> Int64(width)) != 0:
                        width += 1
                    top = max(top, e + width)
                self.mant.append(-m if (word >> 63) != 0 else m)
                self.shift.append(Int32(e))
            if lifted:
                self.near.append(square)
        self.most = 0
        for t in range(n * given):
            if self.mant[t] != 0:
                self.shift[t] -= Int32(lowest)
                self.most = max(self.most, Int(self.shift[t]))
        bits = max(1, top - lowest) + 1  # a difference of two
        var total = given * bits + _factorial_bits(self.dim) + 2
        if lifted:
            total += 2 * bits + _factorial_bits(given) + 2
        self.count = total // 30 + 1
        var all = max(self.count, (self.dim * (total + 8)) // 30 + 1)
        var p = 2147483647
        while len(self.primes) < all:  # the primes below 2^31, downward (each above 2^30)
            if _is_prime(p):
                self.primes.append(UInt64(p))
            p -= 2
        for i in range(all):
            var q = self.primes[i]
            var w = UInt64(1)
            for _ in range(self.most + 1):
                self.powers.append(w)
                w = (w + w) % q
        for i in range(self.count):
            var q = self.primes[i]
            for j in range(self.count):
                self.turns.append(mod_pow(self.primes[j], q - 2, q) if j < i else UInt64(0))

    def residue(self, point: Int, axis: Int, which: Int) -> UInt64:
        """A given coordinate modulo prime `which`."""
        var t = point * self.given + axis
        return mod_word(self.mant[t], self.powers[which * (self.most + 1) + Int(self.shift[t])], self.primes[which])

    def _gap(self, point: Int, foot: Int, dim: Int, which: Int, mut a: List[UInt64], at: Int):
        """The row point - foot modulo prime `which`, in the first `dim` coordinates, at a[at ..]; the infinite point: its
        direction."""
        var q = self.primes[which]
        if point == self.n:
            for c in range(dim):
                a[at + c] = UInt64(0)
            a[at + dim - 1] = UInt64(1) if self.pole > 0 else q - 1
            return
        var square = UInt64(0)
        var base = UInt64(0)
        for c in range(self.given):
            var w = self.residue(point, c, which)
            var b = self.residue(foot, c, which)
            if dim > self.given:
                square = (square + mod_mul(w, w, q)) % q
                base = (base + mod_mul(b, b, q)) % q
            if c < dim:
                a[at + c] = (w + q - b) % q
        if dim > self.given:
            a[at + dim - 1] = (square + q - base) % q

    def exact_sign(self, ids: List[Int32], dim: Int) -> Int:
        """The sign of the dim x dim determinant whose rows are ids[r] - ids[0], r = 1 .. dim (the infinite point: its
        direction), in the first `dim` coordinates; ids[0] is finite."""
        var digits = List[Int64](length=self.count, fill=Int64(0))
        var sign = 0
        var a = List[UInt64](length=dim * dim, fill=UInt64(0))
        for which in range(self.count):
            var q = self.primes[which]
            for r in range(dim):
                self._gap(Int(ids[r + 1]), Int(ids[0]), dim, which, a, r * dim)
            var residue = mod_det(a.unsafe_ptr(), dim, q)
            var digit = mod_digit(residue, digits.unsafe_ptr(), self.turns.unsafe_ptr(), which, self.count, q)
            digits[which] = digit
            if digit != 0:
                sign = 1 if digit > 0 else -1
        return sign

    def _normal(self, vert: List[Int32], f: Int, which: Int, mut a: List[UInt64], mut row: List[UInt64]) -> Bool:
        """A multiple of facet f's normal modulo prime `which` in `row` (`vert`: `dim` points a facet; `a`: scratch of
        (dim - 1) x dim); False when the facet has none modulo this prime."""
        var dim = self.dim
        var q = self.primes[which]
        var foot = Int(vert[f * dim])
        if foot == self.n:
            foot = Int(vert[f * dim + 1])
        var rows = 0
        for t in range(dim):
            var w = Int(vert[f * dim + t])
            if w != foot:
                self._gap(w, foot, dim, which, a, rows * dim)
                rows += 1
        # to the reduced form: a row per direction, one column (`open`) without a pivot
        var open = -1
        var done = 0
        var place = List[Int](capacity=rows)  # each row's pivot column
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
            place.append(c)
            done += 1
        row[open] = UInt64(1)
        for r in range(rows):
            row[place[r]] = (q - a[r * dim + open]) % q
        return True

    def normals_rank(self, vert: List[Int32], facets: List[Int], need: Int) -> Bool:
        """Whether the normals of `facets` (`vert`: `dim` points each) span `need` directions."""
        if len(facets) < need:
            return False
        var dim = self.dim
        var a = List[UInt64](length=(dim - 1) * dim, fill=UInt64(0))
        var row = List[UInt64](length=dim, fill=UInt64(0))
        var held = List[UInt64](length=need * dim, fill=UInt64(0))  # the directions found, each 1 at its own column
        var place = List[Int](length=need, fill=0)
        for which in range(len(self.primes)):
            var q = self.primes[which]
            var rank = 0
            for k in range(len(facets)):
                if not self._normal(vert, facets[k], which, a, row):
                    continue
                for r in range(rank):
                    var scale = row[place[r]]
                    if scale != 0:
                        for t in range(dim):
                            row[t] = (row[t] + q - mod_mul(scale, held[r * dim + t], q)) % q
                var at = 0
                while at < dim and row[at] == 0:
                    at += 1
                if at == dim:
                    continue
                if rank + 1 == need:
                    return True
                var turn = mod_pow(row[at], q - 2, q)
                for t in range(dim):
                    held[rank * dim + t] = mod_mul(row[t], turn, q)
                place[rank] = at
                rank += 1
        return False

    def spans(self, chosen: List[Int32], candidate: Int) -> Bool:
        """The candidate leaves the flat through the chosen points, in the given coordinates."""
        var rows = len(chosen)
        var a = List[UInt64](length=rows * self.given, fill=UInt64(0))
        for which in range(self.count):
            for r in range(rows):
                self._gap(candidate if r == rows - 1 else Int(chosen[r + 1]), Int(chosen[0]), self.given, which, a,
                          r * self.given)
            if mod_rank(a.unsafe_ptr(), rows, self.given, self.primes[which]) == rows:
                return True
        return False
