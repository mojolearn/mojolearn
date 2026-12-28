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
is core/d64_words.mojo's (`dadd`, `dsub`, `dmul`, `ddiv`, `dsqrt` on the numbers' 64-bit words: the binary64 unit on the
CPU, NVIDIA and AMD, core/soft_f64.mojo's whole-number operations on Apple, each the IEEE-754 result of the one operation
and no product fused into a sum), so a sequence of them gives the same words on every column. No function here or in
x_neighbors/hull_tables.mojo or hull_dev.mojo that a kernel reaches holds a float64 value of its own.

WHAT IS COMPUTED, AND HOW EXACTLY (lane w794, 2026-12-23; SciPy's answers are Qhull's, in float64 with its own rounding and
its own handling of ties, so its numbers are met to rounding and its tables where the geometry fixes them).
  * EXACT, in whole numbers modulo primes, on both columns: which side of a facet a point is on (`gap_cell`, `mod_det`,
    `mod_digit`; with a lifted set this is the test of a point against a sphere), a point on a facet's plane
    (`on_plane_cell`, `tie_cell`), whether points span the space (`mod_rank`), whether a hull's vertex is a corner and
    whether two points of a Voronoi diagram share a ridge (`normal_cell`, `rank_cell`). Why it is exact: a float64 is a
    whole number of at most 53 bits times a power of two, so every given coordinate is a whole number of units 2^low
    (`point_cell`), a difference of two has at most `bits` = top - low + 1 bits, and a determinant of `dim` rows of them
    is below dim! 2^(given bits) (a lifted set: times given 2^(2 bits), its last column the difference of two square
    sums); `HullPoints.tables` takes primes above 2^30 whose product is more than twice that, and the mixed-radix digits
    of the residues give the sign with no rounding. Every table of whole numbers in the answers (vertices, simplices,
    neighbors, regions, ridges, the outline) follows from these signs and ranks alone.
    WHY RESIDUES AND NOT THE WORDS OF x_neighbors/csgraph_match.mojo. The matching adds and compares whole numbers of K
    words; a determinant in K words needs a product and an exact division of K words for each of its dim^3 steps, in one
    thread, with K in the hundreds for coordinates of far apart exponents. Modulo a prime a determinant is 64-bit
    arithmetic and each prime is a thread of its own. The two are different operations; neither body is written twice.
  * A FILTER, never an answer: a float test of the same sign (the CPU column in float64, `facet_plane` and `plane_side` of
    x_neighbors/hull.mojo; a GPU column in float32, `_near_sign` of hull_dev.mojo) is taken only when the value is larger
    than a bound of all its rounding, and the exact test decides the rest. The two columns may send different tests to the
    exact one; the signs are the same. The CPU column's bound holds for rows that are first brought to one size by a power
    of two (`unit_shift`): elimination with row pivots is exact to rounding only against the LARGEST row, so three edges of
    sizes 1, 2^-100 and 2^-100 gave a cofactor of the wrong sign well outside the old bound (the product of the rows'
    sizes); the test identity.fn-spatial-convex-hull-mixed-scales is that facet.
  * A FIXED SEQUENCE OF FLOAT64 OPERATIONS (x_neighbors/hull_tables.mojo), each correctly rounded, the same words on every
    column, accurate as elimination with row pivots is (not the correctly rounded value of the exact quantity, which SciPy
    does not give either): `ConvexHull.equations` (`_face`: the cofactors of the facet's edges, taken from the facet's
    points in ascending order and each edge brought to [1, 2) by a power of two; the square root of their square sum; each
    cofactor over it; the offset from the lowest point), `area` (the cofactors' length, the power of two put back, over
    (dim - 1)!, summed SUM_BLOCK facets at a time and then the blocks), `Voronoi.vertices` (`_center`: elimination with
    row pivots on the simplex's points in ascending order, each equation brought to one size by a power of two). Where
    every operation of the sequence is exact the word is the exact value: the tests at tolerance 0. A word that is
    published has one form for a zero and one for a NaN (`dcanon0`).
  * EXACT, THEN ROUNDED: `ConvexHull.volume`. dim! times it is the sum over the facets of the determinant of the facet
    and one corner of the hull (`facet_det_cell`), a whole number of units that the primes of a determinant hold (the hull
    lies in the box of its coordinates). It is summed modulo each prime, its mixed-radix digits are taken, and the digits
    are summed in float64 from the highest (all are 0 or more: no cancellation), so the volume is right to
    2 (primes + 2) units in the last place whatever the points' sizes and whichever point is first. Cones from a point,
    which stood here until lane w794, lose it altogether when the hull is 2^100 times longer than wide.

WHAT A KERNEL HERE ASKS OF A DEVICE. 64-bit whole numbers with `*`, `%`, `//`, shifts and compares (`mod_mul` is a product
below 2^62 and its remainder; every kernel of the product divides 64-bit indices, and the Halton kernel of
randstreams/qmc.mojo takes remainders of UInt64); words of its own in its frame (`Array`, read through a pointer and named
again after the last read through it, as nlme's Apple kernels do); no float64, no 64-bit atomic, no 64-bit `pop_count`."""
from core.d64_words import D64_ZERO, dadd, dcanon0, ddiv, dlt, dmul, dneg, dsub
from core.host_column import host_items

comptime HULL_NONE = Int32(-1)
comptime HULL_FEW_TEXT = "RuntimeError: QH6214 qhull input error: not enough points to construct initial simplex (the points span fewer dimensions than they have)"
#: `HalfspaceIntersection`: Qhull's words for an interior point that is on or beyond a halfspace (qh_sethalfspace)
comptime HULL_OUTSIDE_TEXT = "RuntimeError: QH6023 qhull input error: feasible point is not clearly inside halfspace"
#: the fixed order in which both columns take the points: core/shuffle_iterator.mojo's permutation of this seed
comptime HULL_ORDER_SEED = UInt32(20251223)
comptime _FRACTION = UInt64(0xFFFFFFFFFFFFF)
comptime _PART = 1024


# ---------------------------------------------------------------- powers of two of float64 words
# (the arithmetic itself is core/d64_words.mojo's; the `f_*` operations that stood here until lane w794 chose between the
# processor's float64 and core/soft_f64.mojo by a parameter of their own, which held a float64 in every kernel's reach)


@always_inline
def unit_shift(field: Int) -> Int:
    """The power of two that brings a float64 whose exponent field is `field` into [1, 2) (a subnormal: below 2; the
    largest finite exponent: into [2, 4)); 0 for an infinity or a NaN."""
    return 0 if field == 2047 else max(-1022, 1023 - field)


@always_inline
def pow2_word(k: Int) -> UInt64:
    """2^k as a float64 word, k from -1022 to 1023."""
    return UInt64(1023 + k) << 52


@always_inline
def scale2_cell(x: UInt64, k_in: Int) -> UInt64:
    """x 2^k: in steps of one sign, so nothing leaves float64's range on the way that the product itself does not; exact
    unless the result is subnormal. One product for |k| up to 1000."""
    var v = x
    var k = k_in
    while k != 0:
        var step = max(-1000, min(1000, k))
        v = dmul(v, pow2_word(step))
        k -= step
    return v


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
        while pivot < dim and a[unsafe_offset=pivot * dim + k] == 0:
            pivot += 1
        if pivot == dim:
            return UInt64(0)
        if pivot != k:
            for c in range(k, dim):
                var swapped = a[unsafe_offset=k * dim + c]
                a[unsafe_offset=k * dim + c] = a[unsafe_offset=pivot * dim + c]
                a[unsafe_offset=pivot * dim + c] = swapped
            det = (q - det) % q
        det = mod_mul(det, a[unsafe_offset=k * dim + k], q)
        var turn = mod_pow(a[unsafe_offset=k * dim + k], q - 2, q)
        for r in range(k + 1, dim):
            var scale = mod_mul(a[unsafe_offset=r * dim + k], turn, q)
            if scale != 0:
                for c in range(k + 1, dim):
                    a[unsafe_offset=r * dim + c] = (a[unsafe_offset=r * dim + c] + q - mod_mul(scale, a[unsafe_offset=k * dim + c], q)) % q
    return det


@always_inline
def mod_rank[o: MutOrigin, //](a: MutPointer[UInt64, o], rows: Int, cols: Int, q: UInt64) -> Int:
    """The rank of the rows x cols residues in `a` (overwritten)."""
    var rank = 0
    for c in range(cols):
        if rank == rows:
            break
        var pivot = rank
        while pivot < rows and a[unsafe_offset=pivot * cols + c] == 0:
            pivot += 1
        if pivot == rows:
            continue
        for t in range(cols):
            var swapped = a[unsafe_offset=rank * cols + t]
            a[unsafe_offset=rank * cols + t] = a[unsafe_offset=pivot * cols + t]
            a[unsafe_offset=pivot * cols + t] = swapped
        var turn = mod_pow(a[unsafe_offset=rank * cols + c], q - 2, q)
        for r in range(rank + 1, rows):
            var scale = mod_mul(a[unsafe_offset=r * cols + c], turn, q)
            for t in range(c, cols):
                a[unsafe_offset=r * cols + t] = (a[unsafe_offset=r * cols + t] + q - mod_mul(scale, a[unsafe_offset=rank * cols + t], q)) % q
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
        var low = digits[unsafe_offset=j] % Int64(q)
        t = mod_mul((t + q - UInt64(low if low >= 0 else low + Int64(q))) % q, turns[unsafe_offset=which * count + j], q)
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
def point_cell[ox: Origin, on: MutOrigin, om: MutOrigin, os: MutOrigin, //](
    points: Pointer[UInt64, ox], i: Int, given: Int, dim: Int, near: MutPointer[UInt64, on], mant: MutPointer[Int64, om],
    shift: MutPointer[Int32, os], mut low: Int, mut high: Int, mut top: Int, mut size: Int,
):
    """Point i about the first point (`near`; a lifted set's last coordinate the square sum), and each given coordinate as
    mant 2^shift, mant odd (0 0 for a 0). `low` and `high` keep the least and the greatest shift, `top` the greatest end of
    a coordinate's bits, `size` the greatest exponent field of `near`."""
    var square = UInt64(0)
    for j in range(given):
        var v = points[unsafe_offset=i * given + j]
        var c = dsub(v, points[unsafe_offset=j])
        near[unsafe_offset=i * dim + j] = c
        square = dadd(square, dmul(c, c))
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
        mant[unsafe_offset=i * given + j] = -Int64(m) if (v >> 63) != 0 else Int64(m)
        shift[unsafe_offset=i * given + j] = Int32(e)
    if dim > given:
        near[unsafe_offset=i * dim + given] = square


@always_inline
def residue_cell[om: Origin, os: Origin, op: Origin, //](
    mant: Pointer[Int64, om], shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int, at: Int, which: Int,
    q: UInt64,
) -> UInt64:
    """A given coordinate modulo prime `which` (`width` powers of two each)."""
    return mod_word(mant[unsafe_offset=at], powers[unsafe_offset=which * width + Int(shift[unsafe_offset=at])], q)


@always_inline
def gap_cell[om: Origin, os: Origin, op: Origin, oa: MutOrigin, //](
    point: Int, foot: Int, dim: Int, n: Int, given: Int, pole: Int, mant: Pointer[Int64, om], shift: Pointer[Int32, os],
    powers: Pointer[UInt64, op], width: Int, which: Int, q: UInt64, a: MutPointer[UInt64, oa], at: Int,
):
    """The row point - foot modulo prime `which`, in the first `dim` coordinates, at a[at ..]; the infinite point (number
    n): its direction."""
    if point == n:
        for c in range(dim):
            a[unsafe_offset=at + c] = UInt64(0)
        a[unsafe_offset=at + dim - 1] = UInt64(1) if pole > 0 else q - 1
        return
    var square = UInt64(0)
    for c in range(given):
        var w = residue_cell(mant, shift, powers, width, point * given + c, which, q)
        var b = residue_cell(mant, shift, powers, width, foot * given + c, which, q)
        if dim > given:
            square = (square + mod_mul(w, w, q) + q - mod_mul(b, b, q)) % q
        if c < dim:
            a[unsafe_offset=at + c] = (w + q - b) % q
    if dim > given:
        a[unsafe_offset=at + dim - 1] = square


@always_inline
def foot_slot[ov: Origin, //](vert: Pointer[Int32, ov], f: Int, dim: Int, n: Int) -> Int:
    """The place of a facet's first finite corner: 0 or 1."""
    return 1 if Int(vert[unsafe_offset=f * dim]) == n else 0


@always_inline
def facet_det_cell[ov: Origin, om: Origin, os: Origin, op: Origin, oa: MutOrigin, //](
    vert: Pointer[Int32, ov], f: Int, x: Int, dim: Int, n: Int, given: Int, pole: Int, mant: Pointer[Int64, om],
    shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int, which: Int, q: UInt64,
    a: MutPointer[UInt64, oa],
) -> UInt64:
    """Modulo prime `which`: the determinant whose rows are facet f's corners but its foot, in their order, then point x,
    all less the foot (the test of x against the facet, and dim! times the size of the simplex of the facet and x).
    `a`: dim x dim words."""
    var slot = foot_slot(vert, f, dim, n)
    var foot = Int(vert[unsafe_offset=f * dim + slot])
    var r = 0
    for t in range(dim + 1):
        if t != slot:
            gap_cell(x if t == dim else Int(vert[unsafe_offset=f * dim + t]), foot, dim, n, given, pole, mant, shift, powers, width,
                     which, q, a, r * dim)
            r += 1
    return mod_det(a, dim, q)


@always_inline
def on_plane_cell[ov: Origin, om: Origin, os: Origin, op: Origin, oq: Origin, oa: MutOrigin, //](
    vert: Pointer[Int32, ov], f: Int, x: Int, dim: Int, n: Int, given: Int, pole: Int, mant: Pointer[Int64, om],
    shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int, primes: Pointer[UInt64, oq], count: Int,
    a: MutPointer[UInt64, oa],
) -> Bool:
    """Whether point x is on facet f's plane: its determinant is 0 modulo every prime. One prime answers nearly every point
    that is not. `a`: dim x dim words."""
    var slot = foot_slot(vert, f, dim, n)
    var foot = Int(vert[unsafe_offset=f * dim + slot])
    for which in range(count):
        var q = primes[unsafe_offset=which]
        var r = 0
        for t in range(dim + 1):
            if t != slot:
                gap_cell(x if t == dim else Int(vert[unsafe_offset=f * dim + t]), foot, dim, n, given, pole, mant, shift, powers, width,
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
    var foot = Int(vert[unsafe_offset=f * dim + slot])
    for k in range(given + 1):  # a corner of the facet, or another point on its plane, gives 0 for the infinite point
        var up = 0
        var side = 0
        for turn in range(2):  # the infinite point, then x
            var sign = 0
            for which in range(count):
                var q = primes[unsafe_offset=which]
                var r = 0
                for t in range(dim):
                    var w = Int(vert[unsafe_offset=f * dim + t])
                    if t != slot and w != n:
                        gap_cell(w, foot, dim, n, given, pole, mant, shift, powers, width, which, q, a, r * dim)
                        r += 1
                gap_cell(Int(first[unsafe_offset=k]), foot, dim, n, given, pole, mant, shift, powers, width, which, q, a, r * dim)
                gap_cell(n if turn == 0 else x, foot, dim, n, given, pole, mant, shift, powers, width, which, q, a,
                         (r + 1) * dim)
                var digit = mod_digit(mod_det(a, dim, q), digits, turns, which, count, q)
                digits[unsafe_offset=which] = digit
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
    var foot = Int(vert[unsafe_offset=f * dim + slot])
    var rows = 0
    for t in range(dim):
        if t != slot:
            gap_cell(Int(vert[unsafe_offset=f * dim + t]), foot, dim, n, given, pole, mant, shift, powers, width, which, q, a, rows * dim)
            rows += 1
    # to the reduced form: a row per direction, its pivot column in row[dim + r]; one column (`open`) without a pivot
    var open = -1
    var done = 0
    for c in range(dim):
        var pivot = done
        while pivot < rows and a[unsafe_offset=pivot * dim + c] == 0:
            pivot += 1
        if pivot == rows:
            if open >= 0:
                return False
            open = c
            continue
        var turn = mod_pow(a[unsafe_offset=pivot * dim + c], q - 2, q)
        for t in range(dim):
            var moved = a[unsafe_offset=done * dim + t]
            a[unsafe_offset=done * dim + t] = mod_mul(a[unsafe_offset=pivot * dim + t], turn, q)
            if pivot != done:
                a[unsafe_offset=pivot * dim + t] = moved
        for r in range(rows):
            var scale = a[unsafe_offset=r * dim + c]
            if r != done and scale != 0:
                for t in range(dim):
                    a[unsafe_offset=r * dim + t] = (a[unsafe_offset=r * dim + t] + q - mod_mul(scale, a[unsafe_offset=done * dim + t], q)) % q
        row[unsafe_offset=dim + done] = UInt64(c)
        done += 1
    row[unsafe_offset=open] = UInt64(1)
    for r in range(rows):
        row[unsafe_offset=Int(row[unsafe_offset=dim + r])] = (q - a[unsafe_offset=r * dim + open]) % q
    return True


@always_inline
def rank_cell[ow: MutOrigin, oh: MutOrigin, //](
    row: MutPointer[UInt64, ow], held: MutPointer[UInt64, oh], rank: Int, need: Int, dim: Int, q: UInt64
) -> Int:
    """The number of directions with `row` added to the `rank` ones in `held` (need x dim words, each 1 at its own column,
    then those columns)."""
    for r in range(rank):
        var scale = row[unsafe_offset=Int(held[unsafe_offset=need * dim + r])]
        if scale != 0:
            for t in range(dim):
                row[unsafe_offset=t] = (row[unsafe_offset=t] + q - mod_mul(scale, held[unsafe_offset=r * dim + t], q)) % q
    var at = 0
    while at < dim and row[unsafe_offset=at] == 0:
        at += 1
    if at == dim:
        return rank
    if rank + 1 == need:
        return need
    var turn = mod_pow(row[unsafe_offset=at], q - 2, q)
    for t in range(dim):
        held[unsafe_offset=rank * dim + t] = mod_mul(row[unsafe_offset=t], turn, q)
    held[unsafe_offset=need * dim + rank] = UInt64(at)
    return rank + 1


# ---------------------------------------------------------------- cells of scipy.spatial's other answers (lane w807)


@always_inline
def dual_cell[oh: Origin, od: MutOrigin, //](
    half: Pointer[UInt64, oh], i: Int, d: Int, n: Int, dst: MutPointer[UInt64, od]
) -> Bool:
    """The dual point of halfspace i for `HalfspaceIntersection`: row i of `half` is its normal (d words) and its offset,
    and after the n rows stand the d words of the interior point. The point is normal / -dist with
    dist = offset + normal . interior summed in Qhull's order (qh_sethalfspace), each operation core/d64_words.mojo's, so
    the same words on every column. False when the interior point is not strictly inside the halfspace (dist is not
    below 0) or the dual point is not finite."""
    var row = i * (d + 1)
    var dist = half[unsafe_offset=row + d]
    for c in range(d):
        dist = dadd(dist, dmul(half[unsafe_offset=row + c], half[unsafe_offset=n * (d + 1) + c]))
    var good = dlt(dist, D64_ZERO)
    var under = dneg(dist)
    for c in range(d):
        var w = dcanon0(ddiv(half[unsafe_offset=row + c], under))
        dst[unsafe_offset=i * d + c] = w
        if ((w >> 52) & UInt64(0x7FF)) == UInt64(0x7FF):
            good = False
    return good


@always_inline
def sign_cell[
    oi: Origin, om: Origin, os: Origin, op: Origin, oq: Origin, oa: MutOrigin, od: MutOrigin, //
](
    ids: Pointer[Int32, oi], swap_at: Int, swap_to: Int, d: Int, n: Int, mant: Pointer[Int64, om],
    shift: Pointer[Int32, os], powers: Pointer[UInt64, op], width: Int, primes: Pointer[UInt64, oq], count: Int,
    a: MutPointer[UInt64, oa], digits: MutPointer[UInt64, od],
) -> Int:
    """The exact sign of the d x d determinant whose rows are point r less point 0, r = 1 .. d, in the d given coordinates,
    of the d + 1 points ids[0 .. d] with the one in place `swap_at` replaced by point `swap_to` (swap_at -1: none
    replaced). Residues modulo the `count` primes of a determinant, then the symmetric mixed-radix digits, whose last one
    that is not 0 has the sign (`mod_digit`'s form; the primes' inverses are taken here by `mod_pow`, a table of them is
    not at hand in a step of x_neighbors/hull_tables.mojo). `a`: d x d words; `digits`: count words."""
    var foot = swap_to if swap_at == 0 else Int(ids[unsafe_offset=0])
    var sign = 0
    for which in range(count):
        var q = primes[unsafe_offset=which]
        for r in range(d):
            var w = swap_to if swap_at == r + 1 else Int(ids[unsafe_offset=r + 1])
            gap_cell(w, foot, d, n, d, 1, mant, shift, powers, width, which, q, a, r * d)
        var t = mod_det(a, d, q)
        for j in range(which):
            # the digits before it are kept as residues modulo their own primes, symmetric ones as q_j - |digit|
            var before = digits[unsafe_offset=j]
            var pj = primes[unsafe_offset=j]
            var low = before % q if before <= pj // 2 else (q - (pj - before) % q) % q
            t = mod_mul((t + q - low) % q, mod_pow(pj % q, q - 2, q), q)
        digits[unsafe_offset=which] = t
        if t != 0:
            sign = 1 if t <= q // 2 else -1
    return sign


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
    var low: Int  # a unit of the whole numbers is 2^(low - 1075)
    var turns: List[UInt64]  # the inverse of prime j modulo prime i, at [i * count + j]
    #: how many of the points, the first ones, a hull is made of (n: all). The others are only tested against it
    #: (`tsearch`'s queries: lane w807); the fixed order is the one of `take` points, so the hull is that of them alone.
    var take: Int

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
        self.low = 0
        self.take = n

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
                point_cell(px, i, given, dim, pn, pm, ps, low, high, top, size)
            pl[unsafe_offset=k] = low
            ph[unsafe_offset=k] = high
            pt[unsafe_offset=k] = top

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
                if pm[unsafe_offset=t] != 0:
                    ps[unsafe_offset=t] -= Int32(low)

        host_items(lower, parts, n * given)
        self.tables(low, high, top)

    def tables(mut self, low: Int, high: Int, top: Int):
        """The primes and their tables, for coordinates whose bits stand from 2^low to below 2^top, the highest shift
        `high`."""
        self.most = max(0, high - low)
        self.low = low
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
            var q = primes[unsafe_offset=i]
            var w = UInt64(1)
            for s in range(width):  # prime i's powers of two
                powers[unsafe_offset=i * width + s] = w
                w = (w + w) % q
            if i < count:
                for j in range(i):  # the inverses of the primes before it
                    turns[unsafe_offset=i * count + j] = mod_pow(primes[unsafe_offset=j], q - 2, q)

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
        _ = len(a)  # (read through its address until here: AGENTS.md part 5, a list whose address is taken)
        return sign

    def tie(self, vert: List[Int32], f: Int, x: Int, first: List[Int32]) -> Bool:
        """`tie_cell` on the CPU column."""
        var digits = List[Int64](length=self.count, fill=Int64(0))
        var a = List[UInt64](length=self.dim * self.dim, fill=UInt64(0))
        var outside = tie_cell(
            vert.unsafe_ptr(), f, x, first.unsafe_ptr(), self.dim, self.n, self.given, self.pole, self.mant.unsafe_ptr(),
            self.shift.unsafe_ptr(), self.powers.unsafe_ptr(), self.most + 1, self.primes.unsafe_ptr(),
            self.turns.unsafe_ptr(), self.count, digits.unsafe_ptr(), a.unsafe_ptr())
        _ = len(digits)  # (both written through their addresses until here)
        _ = len(a)
        return outside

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
                _ = len(a)
                return True
        _ = len(a)
        return False
