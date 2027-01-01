# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HULL ON A DEVICE (lane w781, 2026-12-23): the facets x_neighbors/hull.mojo's insertion makes, found in rounds.

THE ROUNDS (Blelloch, Gu, Shun and Sun, "Randomized incremental convex hull is highly parallel", 2020). The points keep the
insertion's fixed order. Every facet carries the points outside it, in that order; the first of them, its KILLER, is the
point whose insertion takes the facet away. Look at a ridge between two facets:
  * neither has a killer: both stand, and they are neighbours in the answer;
  * both have the same one: the ridge lies inside what that point sees, and goes with them;
  * else the point that comes first, p, sees one of the two facets and not the other: the insertion makes the facet through
    the ridge and p, whenever it runs. Nothing else can happen at this ridge before, so the facet can be made at once.
The points outside the new facet are outside one of the two at the ridge (its normal is a sum of theirs with weights of 0 or
more), so its list is the merge of their lists, each point tested against the new plane. The new facet's other ridges wait
for the facet that shares them, made by the same p; a sort by their corners brings the two together. A round does this for
every ridge at once. The rounds are about as many as the longest chain of facets that wait for each other, which grows with
the logarithm of the number of points. So the facets, their corners' places and their neighbours are the insertion's own,
also for points on one plane or sphere, because the same exact signs decide.

THE SIGNS. A test is first made in float32 on differences about a corner of the facet, held as a sum of two float32 words,
with a bound of all its rounding (`_near_sign`); what the bound leaves open is decided in whole numbers modulo primes
(x_neighbors/hull_points.mojo), a thread per test and prime, then a thread per test. A float32 answer is taken only when it
is certain, so no answer depends on the device. A point on the plane of a facet with the point at infinity is decided by the
rule of x_neighbors/hull_points.mojo's note (`tie_cell`), which keeps the lists' property above: within that plane it is
the same hull, one dimension lower.

THE POINTS. The coordinates go up once, as their 64-bit words. The differences from the first point, the whole numbers and
their shifts, the float32 pairs and the fixed order are made on the device, a thread a point (`HullDevPoints`); the host
reads four words back, the range of the coordinates' bits, and makes the primes' tables from them.

WHERE A DETERMINANT STANDS (lane w842). Up to HULL_FRAME_DIM dimensions (a Delaunay triangulation has one more than its
points) in a thread's own memory. Above, in `HullDevPoints.work`, a part of it for each thread of a launch, and a step of
more items than there are parts is as many launches (`HELD`: chosen before the launch). The arithmetic is the same.

WHAT THE KERNELS ASK OF A DEVICE (lane w794; the list and its reasons are in x_neighbors/hull_points.mojo's note): no
float64 value (the points' words go through core/d64_words.mojo), 64-bit whole numbers with `%`, 32-bit `pop_count` and
32-bit atomics only, and a thread's own `Array` read through a pointer and named again after the last read. State: none."""
from std.atomic import Atomic
from std.bit import pop_count
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import dfrom_f32, dmul, dsub, dto_f32
from core.device_lent import lent_words
from core.fold_x_device import fold_x_fill
from core.shuffle_iterator import FeistelBijection
from core.soft_f64 import sf64_from_f32
from core.step_phase import step_count_sync
from core.transfer import transfer_download_list, transfer_upload_list
from x_neighbors.csgraph_dev import DevSorter, dev_longer
from x_neighbors.csgraph_run import (
    CSG_TPB, CSG_LVL_UNSET, _dev_ctx, _dev_scan, _dev_word, _queue_word, _blocks, _gid, _I32P, _U32P, _F32P,
)
from x_neighbors.hull_points import (
    HullPoints, HULL_FEW_TEXT, HULL_ORDER_SEED, HULL_OUTSIDE_TEXT, dual_cell, facet_det_cell, foot_slot, gap_cell,
    mod_digit, mod_rank, point_cell, tie_cell,
)

#: the most dimensions whose determinant stands in a thread's own memory (a kernel's frame is reserved for every thread of
#: a device, so it stays about a kilobyte)
comptime HULL_FRAME_DIM = 8
comptime _CELLS = HULL_FRAME_DIM * HULL_FRAME_DIM
#: the words of `HullDevPoints.work` above that (more only where one test needs more)
comptime HULL_WORK_WORDS = 1 << 22
#: the most dimensions of a float32 test (its expansion holds 2^dim minors)
comptime HULL_NEAR_DIM = 5
comptime _MINORS = 1 << HULL_NEAR_DIM
comptime _NEAR_CELLS = HULL_NEAR_DIM * HULL_NEAR_DIM
#: residues of one launch of exact tests
comptime HULL_EXACT_WORDS = 1 << 22
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
#: the first two facet numbers: one that every point is outside of, and one that none is (the starting facets' parents)
comptime _ALL = 0
comptime _NONE = 1
comptime _REAL = 2


# ---------------------------------------------------------------- the cells


@always_inline
def _is_corner(vert: _I32P, f: Int, dim: Int, x: Int) -> Bool:
    for t in range(dim):
        if Int(vert.unsafe_load(f * dim + t)) == x:
            return True
    return False


@always_inline
def _near_sign(vert: _I32P, f: Int, x: Int, hi: _F32P, lo: _F32P, n: Int, given: Int, dim: Int, pole: Int) -> Int:
    """The sign of the determinant whose rows are the facet's corners but its foot, then x, all less the foot (the last
    coordinate of a lifted set the square of the difference, which changes no determinant), or 2 when rounding could
    decide it. Entry e has the size bound g = |e| + 2^-22 (|a| + |b|) of its two ends, and is wrong by at most
    2 units of g (a unit 2^-24); a square sum by (given + 6) units of the sum of the g^2. Expanded over the minors, the
    whole is wrong by less than 2 dim (given + dim + 8) units of the same sum of products of the g.

    THE BOUND, LINE BY LINE (lane w794; u = 2^-24, and (1 + O(u)) factors are left to the margin named at the end).
    An end. A point's coordinate about the first point is v = (x - x_0)(1 + 2^-53 d) 2^k (the float64 difference; the
    power of two is exact), held as hi = float32(v) and lo = float32(v - hi): v = hi + lo + r with |lo| <= u |hi| and
    |r| <= u |lo| <= 2^-48 |hi|.
    An entry. gap = fl(fl(a - b) + fl(lo_a - lo_b)), a and b the two hi: three roundings, u |a - b| + u |lo_a - lo_b| +
    u |gap|, with |a - b| <= |gap| + 2^-24 (|a| + |b|); what the pairs dropped, 2^-48 (|a| + |b|); what float64 dropped,
    2^-53 (|a| + |b|). Together below 2 u |gap| + 3.1 2^-48 (|a| + |b|), which is below 2 u g = 2 u |gap| +
    2^-45 (|a| + |b|) (2.6 times the second part). The true entry is at most (1 + 2 u) g in size.
    A lifted entry, the sum of `given` squares: 2 |t| 2 u g + (2 u g)^2 for each square of a true entry t, u g^2 for the
    product's rounding, (given - 1) u of the sum for the additions: (given + 4) u of the sum of the g^2; `size`, summed
    in float32, is short of that sum by (given + 1) u of it at most. So (given + 6) u.
    The point at infinity's entry, 1 or -1, is exact.
    A minor of m rows, value[mask] = the sum over its columns of value[rest] e (a sign each): with the minor of m - 1
    rows wrong by k u bound[rest], a term is wrong by k u bound[rest] g (the minor) + E u bound[rest] g (the entry,
    E = 2, or given + 6 in the lifted column) + u bound[rest] g (the product), and the sum of m terms by (m - 1) u of
    the sum of their sizes, in whatever order a device adds them and whether or not it fuses a product into the sum
    (a fused product rounds once less). So k grows by at most given + 6 + m a row: the whole determinant is wrong by
    less than (dim (given + 6) + dim (dim + 1) / 2) u bound[all], and `room` is 2 dim (given + dim + 8) u bound[all]:
    more than twice it, which pays for the (1 + O(u)) factors and for bound[all] itself being summed in float32.
    This is a bound of every product of the expansion, not of an elimination: it holds for rows of any sizes (the test
    identity.fn-spatial-convex-hull-mixed-scales goes through it), and it is never larger than the product of the
    rows' sizes, so that product would be a weaker bound here and not a false one. What makes it false is leaving out a
    part: without the entries' own 2 u g the three points of identity.fn-spatial-convex-hull-float32-pairs pass with
    the wrong sign (the fault arm w794-near-entries-exact).
    Underflow: an end below 2^-126, or a product, can be wrong by 2^-126 outright (a device may flush it to 0); times
    the at most 25 entries and 160 products and a cofactor's size, at most 3072 for 5 dimensions, that is below
    2^-105, and no test is taken with a room of 1e-28 or less. An infinity or a NaN gives a room that no value
    passes."""
    if dim > HULL_NEAR_DIM:
        return 2
    var e = Array[Float32, _NEAR_CELLS](fill=Float32(0))
    var g = Array[Float32, _NEAR_CELLS](fill=Float32(0))
    var slot = foot_slot(vert, f, dim, n)
    var foot = Int(vert.unsafe_load(f * dim + slot))
    var r = 0
    for t in range(dim + 1):
        if t == slot:
            continue
        var w = x if t == dim else Int(vert.unsafe_load(f * dim + t))
        if w == n:
            e[r * dim + dim - 1] = Float32(1) if pole > 0 else Float32(-1)
            g[r * dim + dim - 1] = Float32(1)
        else:
            var square = Float32(0)
            var size = Float32(0)
            for c in range(given):
                var a = hi.unsafe_load(w * given + c)
                var b = hi.unsafe_load(foot * given + c)
                var gap = (a - b) + (lo.unsafe_load(w * given + c) - lo.unsafe_load(foot * given + c))
                var most = abs(gap) + Float32(2.384185791015625e-07) * (abs(a) + abs(b))
                e[r * dim + c] = gap
                g[r * dim + c] = most
                square += gap * gap
                size += most * most
            if dim > given:
                e[r * dim + given] = square
                g[r * dim + given] = size
        r += 1
    var value = Array[Float32, _MINORS](fill=Float32(0))
    var bound = Array[Float32, _MINORS](fill=Float32(0))
    value[0] = Float32(1)
    bound[0] = Float32(1)
    for mask in range(1, 1 << dim):  # the minor of the first rows and the columns of `mask`, by its last row
        var row = Int(pop_count(UInt32(mask))) - 1
        var v = Float32(0)
        var b = Float32(0)
        for c in range(dim):
            if (mask >> c) & 1 == 0:
                continue
            var rest = mask ^ (1 << c)
            var term = value[rest] * e[row * dim + c]
            if Int(pop_count(UInt32(mask >> (c + 1)))) & 1 == 1:
                v -= term
            else:
                v += term
            b += bound[rest] * g[row * dim + c]
        value[mask] = v
        bound[mask] = b
    var all = (1 << dim) - 1
    var room = bound[all] * (Float32(2 * dim * (given + dim + 8)) * Float32(5.9604644775390625e-08))
    if not (room > Float32(1e-28)):  # (an underflow could be as large; a NaN)
        return 2
    if value[all] > room:
        return 1
    if value[all] < -room:
        return -1
    return 2


@always_inline
def _upper(at: _I32P, count: Int, c: Int) -> Int:
    """The facet whose tests hold test c: the last j of `count` with at[j] <= c."""
    var low = 0
    var high = count
    while high - low > 1:
        var middle = (low + high) // 2
        if Int(at.unsafe_load(middle)) <= c:
            low = middle
        else:
            high = middle
    return low


@always_inline
def _lower(pool: _I32P, begin: Int, count: Int, q: Int32) -> Int:
    """How many of the `count` ascending words at `begin` are below q."""
    var low = 0
    var high = count
    while low < high:
        var middle = (low + high) // 2
        if pool.unsafe_load(begin + middle) < q:
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def _killer(start: _I32P, count: _I32P, pool: _I32P, f: Int) -> Int32:
    return pool.unsafe_load(Int(start.unsafe_load(f))) if count.unsafe_load(f) > 0 else CSG_LVL_UNSET


@always_inline
def _ridge_word(vert: _I32P, dim: Int, f: Int, slot: Int, which: Int) -> Int32:
    """Corner `which`, ascending, of the ridge that leaves out the facet's corner at `slot`."""
    for t in range(dim):
        if t == slot:
            continue
        var w = vert.unsafe_load(f * dim + t)
        var below = 0
        for s in range(dim):
            if s != slot and vert.unsafe_load(f * dim + s) < w:
                below += 1
        if below == which:
            return w
    return Int32(-1)


@always_inline
def _same_ridge(vert: _I32P, dim: Int, wait: _I32P, a: Int, b: Int) -> Bool:
    for w in range(dim - 1):
        if _ridge_word(vert, dim, Int(wait.unsafe_load(2 * a)), Int(wait.unsafe_load(2 * a + 1)), w) != _ridge_word(
                vert, dim, Int(wait.unsafe_load(2 * b)), Int(wait.unsafe_load(2 * b + 1)), w):
            return False
    return True


# ---------------------------------------------------------------- the kernels: a round


def hull_ridge_kernel(ridges: Int32, dim: Int32, ridge: _I32P, start: _I32P, count: _I32P, pool: _I32P, nbr: _I32P, make: _I32P):
    """What happens at each ridge (the module note); one that makes a facet has the facet that goes first."""
    var i = _gid()
    if i >= Int(ridges):
        return
    var a = Int(ridge.unsafe_load(4 * i))
    var ka = ridge.unsafe_load(4 * i + 1)
    var b = Int(ridge.unsafe_load(4 * i + 2))
    var kb = ridge.unsafe_load(4 * i + 3)
    var pa = _killer(start, count, pool, a)
    var pb = _killer(start, count, pool, b)
    if pa == pb:
        make.unsafe_store(i, Int32(0))
        if pa == CSG_LVL_UNSET:
            nbr.unsafe_store(a * Int(dim) + Int(ka), Int32(b))
            nbr.unsafe_store(b * Int(dim) + Int(kb), Int32(a))
        return
    make.unsafe_store(i, Int32(1))
    if pb < pa:
        ridge.unsafe_store(4 * i, Int32(b))
        ridge.unsafe_store(4 * i + 1, kb)
        ridge.unsafe_store(4 * i + 2, Int32(a))
        ridge.unsafe_store(4 * i + 3, ka)


def hull_make_kernel(
    ridges: Int32, dim: Int32, base: Int32, ridge: _I32P, make: _I32P, at: _I32P, order: _I32P, start: _I32P, count: _I32P,
    pool: _I32P, vert: _I32P, turn: _I32P, parent: _I32P, tests: _I32P, after: _I32P,
):
    """The new facets: the corners of the one that goes, with its killer in place of the corner the ridge leaves out."""
    var i = _gid()
    if i >= Int(ridges) or make.unsafe_load(i) == 0:
        return
    var j = Int(at.unsafe_load(i))
    var f = Int(base) + j
    var gone = Int(ridge.unsafe_load(4 * i))
    var slot = ridge.unsafe_load(4 * i + 1)
    var stays = Int(ridge.unsafe_load(4 * i + 2))
    var p = order.unsafe_load(Int(_killer(start, count, pool, gone)))
    for t in range(Int(dim)):
        vert.unsafe_store(f * Int(dim) + t, p if t == Int(slot) else vert.unsafe_load(gone * Int(dim) + t))
    # one corner exchanged turns the determinant over, and the corner that went is inside where the killer was outside
    turn.unsafe_store(f, turn.unsafe_load(gone))
    parent.unsafe_store(2 * j, Int32(gone))
    parent.unsafe_store(2 * j + 1, Int32(stays))
    tests.unsafe_store(j, count.unsafe_load(gone) + count.unsafe_load(stays))
    after.unsafe_store(4 * j, Int32(f))
    after.unsafe_store(4 * j + 1, slot)
    after.unsafe_store(4 * j + 2, Int32(stays))
    after.unsafe_store(4 * j + 3, ridge.unsafe_load(4 * i + 3))


def hull_near_kernel(
    total: Int32, made: Int32, base: Int32, n: Int32, given: Int32, dim: Int32, pole: Int32, first: _I32P, parent: _I32P,
    start: _I32P, count: _I32P, pool: _I32P, order: _I32P, vert: _I32P, turn: _I32P, hi: _F32P, lo: _F32P, seen: _I32P,
):
    """Test c: a point of the two parents' lists against the new facet: 1 outside, 0 not (or the second mention of a
    point), 2 open."""
    var c = _gid()
    if c >= Int(total):
        return
    var j = _upper(first, Int(made), c)
    var gone = Int(parent.unsafe_load(2 * j))
    var local = c - Int(first.unsafe_load(j))
    var lead = Int(count.unsafe_load(gone))
    var q: Int32
    if local < lead:
        q = pool.unsafe_load(Int(start.unsafe_load(gone)) + local)
    else:
        q = pool.unsafe_load(Int(start.unsafe_load(Int(parent.unsafe_load(2 * j + 1)))) + local - lead)
        var begin = Int(start.unsafe_load(gone))
        var k = _lower(pool, begin, lead, q)
        if k < lead and pool.unsafe_load(begin + k) == q:
            seen.unsafe_store(c, Int32(0))
            return
    var f = Int(base) + j
    var x = Int(order.unsafe_load(Int(q)))
    if _is_corner(vert, f, Int(dim), x):
        seen.unsafe_store(c, Int32(0))
        return
    var s = _near_sign(vert, f, x, hi, lo, Int(n), Int(given), Int(dim), Int(pole))
    if s == 2:
        seen.unsafe_store(c, Int32(2))
        return
    var outside = s * Int(turn.unsafe_load(f)) * (1 - 2 * foot_slot(vert, f, Int(dim), Int(n)))
    seen.unsafe_store(c, Int32(1) if outside > 0 else Int32(0))


def hull_mark_kernel(total: Int32, seen: _I32P, value: Int32, mark: _I32P):
    var c = _gid()
    if c < Int(total):
        mark.unsafe_store(c, Int32(1) if seen.unsafe_load(c) == value else Int32(0))


def hull_open_kernel(
    total: Int32, made: Int32, base: Int32, first: _I32P, parent: _I32P, start: _I32P, count: _I32P, pool: _I32P,
    order: _I32P, mark: _I32P, at: _I32P, open: _I32P,
):
    """The open tests: the test, its facet and its point."""
    var c = _gid()
    if c >= Int(total) or mark.unsafe_load(c) == 0:
        return
    var j = _upper(first, Int(made), c)
    var gone = Int(parent.unsafe_load(2 * j))
    var local = c - Int(first.unsafe_load(j))
    var lead = Int(count.unsafe_load(gone))
    var from_first = local < lead
    var list = gone if from_first else Int(parent.unsafe_load(2 * j + 1))
    var q = pool.unsafe_load(Int(start.unsafe_load(list)) + (local if from_first else local - lead))
    var k = Int(at.unsafe_load(c))
    open.unsafe_store(3 * k, Int32(c))
    open.unsafe_store(3 * k + 1, base + Int32(j))
    open.unsafe_store(3 * k + 2, order.unsafe_load(Int(q)))


@always_inline
def _part_of(work: _U64P, thread: Int, cells: Int) -> _U64P:
    """A thread's part of the work words, all 0."""
    var a = work.unsafe_offset(thread * cells)
    for k in range(cells):
        a.unsafe_store(k, UInt64(0))
    return a


def hull_residue_kernel[HELD: Bool](
    tests: Int32, begin: Int32, primes_used: Int32, width: Int32, n: Int32, given: Int32, dim: Int32, pole: Int32, open: _I32P,
    vert: _I32P, mant: _I64P, shift: _I32P, primes: _U64P, powers: _U64P, residues: _I64P, work: _U64P,
):
    """One open test modulo one prime (`HullPoints.exact_sign`'s rows)."""
    var t = _gid()
    if t >= Int(tests) * Int(primes_used):
        return
    var i = t // Int(primes_used)
    var which = t - i * Int(primes_used)
    var q = primes.unsafe_load(which)
    var f = Int(open.unsafe_load(3 * (Int(begin) + i) + 1))
    var x = Int(open.unsafe_load(3 * (Int(begin) + i) + 2))
    comptime if HELD:
        var a = Array[UInt64, _CELLS](fill=UInt64(0))
        residues.unsafe_store(t, Int64(facet_det_cell(vert, f, x, Int(dim), Int(n), Int(given), Int(pole), mant, shift,
                                                      powers, Int(width), which, q, a.unsafe_ptr())))
        _ = a[0]  # (the thread's own words, read through the pointer until here)
    else:
        var a = _part_of(work, t, Int(dim) * Int(dim))
        residues.unsafe_store(t, Int64(facet_det_cell(vert, f, x, Int(dim), Int(n), Int(given), Int(pole), mant, shift,
                                                      powers, Int(width), which, q, a)))


def hull_digit_kernel[HELD: Bool](
    tests: Int32, begin: Int32, primes_used: Int32, width: Int32, n: Int32, given: Int32, dim: Int32, pole: Int32, open: _I32P,
    vert: _I32P, turn: _I32P, simplex: _I32P, mant: _I64P, shift: _I32P, primes: _U64P, powers: _U64P, turns: _U64P,
    residues: _I64P, seen: _I32P, work: _U64P,
):
    """An open test's sign from its residues, which its digits replace; a point on the plane of a facet with the point at
    infinity by `tie_cell`."""
    var i = _gid()
    if i >= Int(tests):
        return
    var count = Int(primes_used)
    var digits = residues.unsafe_offset(i * count)
    var sign = 0
    for which in range(count):
        var digit = mod_digit(UInt64(digits.unsafe_load(which)), digits, turns, which, count, primes.unsafe_load(which))
        digits.unsafe_store(which, digit)
        if digit != 0:
            sign = 1 if digit > 0 else -1
    var f = Int(open.unsafe_load(3 * (Int(begin) + i) + 1))
    var outside = sign * Int(turn.unsafe_load(f)) * (1 - 2 * foot_slot(vert, f, Int(dim), Int(n))) > 0
    if sign == 0 and _is_corner(vert, f, Int(dim), Int(n)):
        var x = Int(open.unsafe_load(3 * (Int(begin) + i) + 2))
        comptime if HELD:
            var a = Array[UInt64, _CELLS](fill=UInt64(0))
            outside = tie_cell(vert, f, x, simplex, Int(dim), Int(n), Int(given), Int(pole), mant, shift, powers, Int(width),
                               primes, turns, count, digits, a.unsafe_ptr())
            _ = a[0]  # (the thread's own words, read through the pointer until here)
        else:
            var a = _part_of(work, i, Int(dim) * Int(dim))
            outside = tie_cell(vert, f, x, simplex, Int(dim), Int(n), Int(given), Int(pole), mant, shift, powers, Int(width),
                               primes, turns, count, digits, a)
    seen.unsafe_store(Int(open.unsafe_load(3 * (Int(begin) + i))), Int32(1) if outside else Int32(0))


def hull_turn_kernel(made: Int32, seen: _I32P, turn: _I32P):
    """A starting facet's sign: the corner it leaves out, which its test took with the sign 1, is inside."""
    var f = _gid()
    if f < Int(made):
        turn.unsafe_store(_REAL + f, Int32(-1) if seen.unsafe_load(f) != 0 else Int32(1))


def hull_keep_kernel(
    total: Int32, made: Int32, used: Int32, first: _I32P, parent: _I32P, start: _I32P, count: _I32P, pool: _I32P, seen: _I32P,
    at: _I32P,
):
    """The points outside each new facet, the two parents' kept ones merged in the points' order."""
    var c = _gid()
    if c >= Int(total) or seen.unsafe_load(c) != 1:
        return
    var j = _upper(first, Int(made), c)
    var head = Int(first.unsafe_load(j))
    var gone = Int(parent.unsafe_load(2 * j))
    var stays = Int(parent.unsafe_load(2 * j + 1))
    var lead = Int(count.unsafe_load(gone))
    var local = c - head
    var mine = head
    var other = head + lead
    var q: Int32
    var before: Int
    if local < lead:
        q = pool.unsafe_load(Int(start.unsafe_load(gone)) + local)
        before = _lower(pool, Int(start.unsafe_load(stays)), Int(count.unsafe_load(stays)), q)
    else:
        q = pool.unsafe_load(Int(start.unsafe_load(stays)) + local - lead)
        before = _lower(pool, Int(start.unsafe_load(gone)), lead, q)
        mine = head + lead
        other = head
    var place = Int(at.unsafe_load(head)) + Int(at.unsafe_load(c) - at.unsafe_load(mine)) + Int(
        at.unsafe_load(other + before) - at.unsafe_load(other))
    pool.unsafe_store(Int(used) + place, q)


def hull_list_kernel(made: Int32, base: Int32, used: Int32, first: _I32P, at: _I32P, start: _I32P, count: _I32P):
    var j = _gid()
    if j < Int(made):
        var begin = at.unsafe_load(Int(first.unsafe_load(j)))
        start.unsafe_store(Int(base) + j, used + begin)
        count.unsafe_store(Int(base) + j, at.unsafe_load(Int(first.unsafe_load(j + 1))) - begin)


def hull_wait_kernel(made: Int32, dim: Int32, waiting: Int32, after: _I32P, wait: _I32P):
    """The new facets' other ridges, behind the ones that wait."""
    var j = _gid()
    if j < Int(made):
        var f = after.unsafe_load(4 * j)
        var slot = Int(after.unsafe_load(4 * j + 1))
        var k = Int(waiting) + j * (Int(dim) - 1)
        for t in range(Int(dim)):
            if t != slot:
                wait.unsafe_store(2 * k, f)
                wait.unsafe_store(2 * k + 1, Int32(t))
                k += 1


def hull_wait_key_kernel(waiting: Int32, dim: Int32, which: Int32, vert: _I32P, wait: _I32P, keys: _U32P, vals: _U32P):
    """The sort word of each waiting ridge; the first word sorted (the last corner) numbers them."""
    var i = _gid()
    if i < Int(waiting):
        if which == dim - 2:
            vals.unsafe_store(i, UInt32(i))
        var k = Int(vals.unsafe_load(i))
        keys.unsafe_store(i, UInt32(_ridge_word(vert, Int(dim), Int(wait.unsafe_load(2 * k)),
                                                Int(wait.unsafe_load(2 * k + 1)), Int(which))))


def hull_meet_kernel(waiting: Int32, dim: Int32, vert: _I32P, wait: _I32P, vals: _U32P, pair: _I32P, lone: _I32P):
    """In the sorted order: the first of two equal ridges, and the ones still alone."""
    var i = _gid()
    if i < Int(waiting):
        var k = Int(vals.unsafe_load(i))
        var next = i + 1 < Int(waiting) and _same_ridge(vert, Int(dim), wait, k, Int(vals.unsafe_load(i + 1)))
        var last = i > 0 and _same_ridge(vert, Int(dim), wait, Int(vals.unsafe_load(i - 1)), k)
        pair.unsafe_store(i, Int32(1) if next else Int32(0))
        lone.unsafe_store(i, Int32(0) if next or last else Int32(1))


def hull_join_kernel(
    waiting: Int32, made: Int32, wait: _I32P, vals: _U32P, pair: _I32P, pair_at: _I32P, lone: _I32P, lone_at: _I32P,
    after: _I32P, still: _I32P,
):
    """The ridges whose two facets are both made, behind the new facets' own; the others wait on."""
    var i = _gid()
    if i >= Int(waiting):
        return
    var k = Int(vals.unsafe_load(i))
    if pair.unsafe_load(i) != 0:
        var m = Int(vals.unsafe_load(i + 1))
        var r = Int(made) + Int(pair_at.unsafe_load(i))
        after.unsafe_store(4 * r, wait.unsafe_load(2 * k))
        after.unsafe_store(4 * r + 1, wait.unsafe_load(2 * k + 1))
        after.unsafe_store(4 * r + 2, wait.unsafe_load(2 * m))
        after.unsafe_store(4 * r + 3, wait.unsafe_load(2 * m + 1))
    elif lone.unsafe_load(i) != 0:
        var r = Int(lone_at.unsafe_load(i))
        still.unsafe_store(2 * r, wait.unsafe_load(2 * k))
        still.unsafe_store(2 * r + 1, wait.unsafe_load(2 * k + 1))


def hull_stand_kernel(facets: Int32, count: _I32P, stands: _I32P):
    """A facet that no point is outside of stands."""
    var f = _gid()
    if f < Int(facets):
        stands.unsafe_store(f, Int32(1) if f >= _REAL and count.unsafe_load(f) == 0 else Int32(0))


def hull_answer_kernel(
    facets: Int32, left: Int32, n: Int32, dim: Int32, stands: _I32P, at: _I32P, vert: _I32P, nbr: _I32P, turn: _I32P,
    table: _I32P,
):
    """The standing facets as the table x_neighbors/hull_tables.mojo reads."""
    var f = _gid()
    if f < Int(facets) and stands.unsafe_load(f) != 0:
        var d = Int(dim)
        var r = Int(at.unsafe_load(f))
        for t in range(d):
            table.unsafe_store(r * d + t, vert.unsafe_load(f * d + t))
            table.unsafe_store((Int(left) + r) * d + t, at.unsafe_load(Int(nbr.unsafe_load(f * d + t))))
        table.unsafe_store(Int(left) * d * 2 + r, turn.unsafe_load(f) * Int32(1 - 2 * foot_slot(vert, f, d, Int(n))))


@always_inline
def _full_rank[oa: MutOrigin, //](
    a: MutPointer[UInt64, oa], x: Int, rows: Int, g: Int, n: Int, first: _I32P, mant: _I64P, shift: _I32P, powers: _U64P,
    width: Int, which: Int, q: UInt64,
) -> Bool:
    """Whether point x is off the flat through the `rows` points of `first`, modulo prime `which`."""
    var foot = Int(first.unsafe_load(0))
    for r in range(rows):
        var w = x if r == rows - 1 else Int(first.unsafe_load(r + 1))
        gap_cell(w, foot, g, n, g, 1, mant, shift, powers, width, which, q, a, r * g)
    return mod_rank(a, rows, g, q) == rows


def hull_span_kernel[HELD: Bool](
    points: Int32, begin: Int32, chosen: Int32, primes_used: Int32, width: Int32, n: Int32, given: Int32, order: _I32P,
    first: _I32P, mant: _I64P, shift: _I32P, primes: _U64P, powers: _U64P, least: _I32P, work: _U64P,
):
    """The first point of the order off the flat through the `chosen` ones (`HullPoints.spans`), of `points` from `begin`
    on."""
    var thread = _gid()
    if thread >= Int(points):
        return
    var i = Int(begin) + thread
    var rows = Int(chosen)
    var g = Int(given)
    var x = Int(order.unsafe_load(i))
    for which in range(Int(primes_used)):
        var q = primes.unsafe_load(which)
        var full: Bool
        comptime if HELD:
            var a = Array[UInt64, _CELLS](fill=UInt64(0))
            full = _full_rank(a.unsafe_ptr(), x, rows, g, Int(n), first, mant, shift, powers, Int(width), which, q)
            _ = a[0]  # (the thread's own words, read through the pointer until here)
        else:
            full = _full_rank(_part_of(work, thread, g * g), x, rows, g, Int(n), first, mant, shift, powers, Int(width),
                              which, q)
        if full:
            _ = Atomic.min(least, Int32(i))
            return


# ---------------------------------------------------------------- the points


def hull_split_kernel(
    n: Int32, given: Int32, dim: Int32, points: _U64P, near: _U64P, mant: _I64P, shift: _I32P, bounds: _I32P,
):
    """A point's differences and whole numbers (`point_cell`); the bounds of all."""
    var i = _gid()
    if i >= Int(n):
        return
    var low = 1 << 20
    var high = 0
    var top = 0
    var size = 0
    point_cell(points, i, Int(given), Int(dim), near, mant, shift, low, high, top, size)
    _ = Atomic.min(bounds, Int32(low))
    _ = Atomic.max(bounds.unsafe_offset(1), Int32(high))
    _ = Atomic.max(bounds.unsafe_offset(2), Int32(top))
    _ = Atomic.max(bounds.unsafe_offset(3), Int32(size))


def hull_pair_kernel(
    n: Int32, given: Int32, dim: Int32, low: Int32, scale: UInt64, near: _U64P, mant: _I64P, shift: _I32P, hi: _F32P,
    lo: _F32P,
):
    """A point's shifts from the lowest one, and its differences over a power of two that brings them to 1 at most, each as
    the sum of two float32 words (core/d64_words.mojo's product, difference and conversions: IEEE's, so the same pair on
    every column; NVIDIA and AMD take their binary64 unit for them, Apple the whole-number form)."""
    var i = _gid()
    if i >= Int(n):
        return
    for c in range(Int(given)):
        var t = i * Int(given) + c
        if mant.unsafe_load(t) != 0:
            shift.unsafe_store(t, shift.unsafe_load(t) - low)
        var v = dmul(near.unsafe_load(i * Int(dim) + c), scale)
        var h = dto_f32(v)
        hi.unsafe_store(t, h)
        lo.unsafe_store(t, dto_f32(dsub(v, dfrom_f32(h))))


def hull_dual_kernel(n: Int32, d: Int32, half: _U64P, points: _U64P, flag: _I32P):
    """A halfspace's dual point (`dual_cell`, lane w807); `flag` is set when the interior point is not inside one."""
    var i = _gid()
    if i < Int(n):
        if not dual_cell(half, i, Int(d), Int(n), points):
            flag.unsafe_store(0, Int32(1))


def hull_widen_kernel(count: Int64, single: _F32P, words: _U64P):
    """A float32 number as the word of the float64 number equal to it."""
    var i = _gid()
    if i < Int(count):
        words.unsafe_store(i, sf64_from_f32(single.unsafe_load(i)))


def hull_order_kernel(n: Int32, seed: UInt32, wanted: Int32, one: _I32P, order: _I32P, mark: _I32P):
    """The point in place i of the fixed order, and whether it is taken (`wanted`: only where `one` is not 0)."""
    var i = _gid()
    if i < Int(n):
        var p = FeistelBijection(Int(n), seed)(i)
        order.unsafe_store(i, Int32(p))
        mark.unsafe_store(i, Int32(1) if wanted == 0 or one.unsafe_load(p) != 0 else Int32(0))


def hull_pack_kernel(n: Int32, order: _I32P, mark: _I32P, at: _I32P, packed: _I32P):
    var i = _gid()
    if i < Int(n) and mark.unsafe_load(i) != 0:
        packed.unsafe_store(Int(at.unsafe_load(i)), order.unsafe_load(i))


def hull_unfit_kernel(asked: Int32, n: Int32, d: Int32, points: _U64P, unfit: _I32P):
    """A point to find that is not finite is given the first point's place, and marked (`tsearch_of`'s pass over a host
    list, for points on the device)."""
    var i = _gid()
    if i >= Int(asked):
        return
    var row = (Int(n) + i) * Int(d)
    var finite = True
    for c in range(Int(d)):
        if ((points.unsafe_load(row + c) >> 52) & UInt64(0x7FF)) == UInt64(0x7FF):
            finite = False
    if not finite:
        for c in range(Int(d)):
            points.unsafe_store(row + c, points.unsafe_load(c))
    unfit.unsafe_store(i, Int32(0) if finite else Int32(1))


def hull_unfound_kernel(asked: Int32, unfit: _I32P, found: _I32P):
    """-1 for a point that `hull_unfit_kernel` marked."""
    var i = _gid()
    if i < Int(asked) and unfit.unsafe_load(i) != 0:
        found.unsafe_store(i, Int32(-1))


struct HullPart(Copyable, Movable):
    """`count` float64 numbers of a call: on the device (`there`, the session's words) or in host memory."""
    var address: Int
    var count: Int
    var there: Bool

    def __init__(out self, address: Int, count: Int, there: Bool):
        self.address = address
        self.count = count
        self.there = there

    def into(self, ctx: DeviceContext, dst: DeviceBuffer[DType.uint64], at: Int) raises:
        """The numbers to dst[at ..], device to device or as one upload. The session's queue has drained. Waits."""
        if self.count < 1:
            return
        var src = lent_words[DType.uint64](ctx, self.address, self.count, self.there)
        ctx.enqueue_copy(dst_buf=dst.create_sub_buffer[DType.uint64](at, self.count), src_buf=src)
        ctx.synchronize()
        _ = src^  # read by the copy above


struct HullGiven(Movable):
    """The float64 numbers a hull is made of, as their words, in the order it reads them: a host list, or, for a call lent
    an array on the device, its arrays one after another (`parts`), none of which comes to the host."""
    var host: List[UInt64]
    var parts: List[HullPart]

    def __init__(out self, var host: List[UInt64]):
        self.host = host^
        self.parts = List[HullPart]()

    def __init__(out self, var parts: List[HullPart]):
        self.host = List[UInt64]()
        self.parts = parts^

    def lent(self) -> Bool:
        return len(self.parts) > 0

    def taken(mut self) -> List[UInt64]:
        """The host list, moved out."""
        var got = List[UInt64]()
        swap(got, self.host)
        return got^

    def on(self, ctx: DeviceContext) raises -> DeviceBuffer[DType.uint64]:
        """All of them in one buffer of `ctx`. Waits."""
        if not self.lent():
            return transfer_upload_list[DType.uint64](ctx, self.host, len(self.host), len(self.host))
        var count = 0
        for k in range(len(self.parts)):  # small-loop(the call's arrays: one or two)
            count += self.parts[k].count
        var made = ctx.enqueue_create_buffer[DType.uint64](count)
        var at = 0
        for k in range(len(self.parts)):  # small-loop(as above)
            self.parts[k].into(ctx, made, at)
            at += self.parts[k].count
        return made^


struct HullDevPoints(Movable):
    """The points on the device (the module note) and the primes' tables; `pts` has the sizes."""
    var ctx: DeviceContext
    var pts: HullPoints
    var points: DeviceBuffer[DType.uint64]
    var near: DeviceBuffer[DType.uint64]
    var mant: DeviceBuffer[DType.int64]
    var shift: DeviceBuffer[DType.int32]
    var hi: DeviceBuffer[DType.float32]
    var lo: DeviceBuffer[DType.float32]
    var primes: DeviceBuffer[DType.uint64]
    var powers: DeviceBuffer[DType.uint64]
    var turns: DeviceBuffer[DType.uint64]
    #: the threads' words above HULL_FRAME_DIM dimensions (the module note), and how many; one word, never read, up to it
    var work: DeviceBuffer[DType.uint64]
    var words: Int

    def __init__(
        out self, points: HullGiven, n: Int, given: Int, lifted: Bool, pole: Int, take: Int, dual: Bool
    ) raises:
        """`take`: how many of the points, the first ones, a hull is made of (`HullPoints.take`). `dual` (lane w807):
        `points` holds n halfspaces of given + 1 words and the interior point, and the hull's points are their dual
        points, made here, a thread a halfspace (`dual_cell`); refused in Qhull's words when the point is not inside
        one."""
        var ctx = _dev_ctx()
        var made: DeviceBuffer[DType.uint64]
        if dual:
            var half = points.on(ctx)
            made = ctx.enqueue_create_buffer[DType.uint64](n * given)
            var unset: List[Int32] = [Int32(0)]
            var flag = transfer_upload_list[DType.int32](ctx, unset, 1, 1)
            ctx.enqueue_function[hull_dual_kernel](
                Int32(n), Int32(given), half.unsafe_ptr(), made.unsafe_ptr(), flag.unsafe_ptr(),
                grid_dim=_blocks(n), block_dim=CSG_TPB)
            var outside = _dev_word(ctx, flag, 0)  # (waits)
            _ = half^
            _ = flag^
            if outside != 0:
                raise Error(HULL_OUTSIDE_TEXT)
        else:
            made = points.on(ctx)
        self = Self(ctx^, made^, n, given, lifted, pole, take)

    @staticmethod
    def of_float32(coords: Int, n: Int, given: Int) raises -> Self:
        """The lifted points of n x given float32 `coords` (a host address, or the hand-off word of coordinates on the
        device, which stay there), each widened by a thread."""
        var ctx = _dev_ctx()
        var single = ctx.enqueue_create_buffer[DType.float32](n * given)
        fold_x_fill(ctx, single, coords, n * given)
        var made = ctx.enqueue_create_buffer[DType.uint64](n * given)
        ctx.enqueue_function[hull_widen_kernel](
            Int64(n * given), single.unsafe_ptr(), made.unsafe_ptr(), grid_dim=_blocks(n * given), block_dim=CSG_TPB)
        ctx.synchronize()
        _ = single^
        return Self(ctx^, made^, n, given, True, 1, n)

    def __init__(
        out self, var ctx: DeviceContext, var points: DeviceBuffer[DType.uint64], n: Int, given: Int, lifted: Bool,
        pole: Int, take: Int
    ) raises:
        """Of the points' words on the device."""
        self.pts = HullPoints(n, given, lifted, pole)
        self.pts.take = take
        var dim = self.pts.dim
        self.points = points^
        self.near = ctx.enqueue_create_buffer[DType.uint64](n * dim)
        self.mant = ctx.enqueue_create_buffer[DType.int64](n * given)
        self.shift = ctx.enqueue_create_buffer[DType.int32](n * given)
        self.hi = ctx.enqueue_create_buffer[DType.float32](n * given)
        self.lo = ctx.enqueue_create_buffer[DType.float32](n * given)
        var begin: List[Int32] = [Int32(1 << 20), Int32(0), Int32(0), Int32(0)]
        var bounds = transfer_upload_list[DType.int32](ctx, begin, 4, 4)
        ctx.enqueue_function[hull_split_kernel](
            Int32(n), Int32(given), Int32(dim), self.points.unsafe_ptr(), self.near.unsafe_ptr(), self.mant.unsafe_ptr(),
            self.shift.unsafe_ptr(), bounds.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
        var got = transfer_download_list[DType.int32](ctx, bounds, 4)
        # the differences are below 2^(size - 1022); a size of 2047 is an overflow, whose tests are all exact
        var scale = UInt64(max(1, min(2046, 2045 - Int(got[3]))) if got[3] < 2047 else 1023) << 52
        ctx.enqueue_function[hull_pair_kernel](
            Int32(n), Int32(given), Int32(dim), got[0], scale, self.near.unsafe_ptr(), self.mant.unsafe_ptr(),
            self.shift.unsafe_ptr(), self.hi.unsafe_ptr(), self.lo.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
        self.pts.tables(Int(got[0]), Int(got[1]), Int(got[2]))
        self.primes = transfer_upload_list[DType.uint64](ctx, self.pts.primes, len(self.pts.primes), len(self.pts.primes))
        self.powers = transfer_upload_list[DType.uint64](ctx, self.pts.powers, len(self.pts.powers), len(self.pts.powers))
        self.turns = transfer_upload_list[DType.uint64](ctx, self.pts.turns, len(self.pts.turns), len(self.pts.turns))
        # (an exact test takes a determinant for each prime side by side, an answer's step `scratch_words` an item)
        self.words = 1
        if dim > HULL_FRAME_DIM:
            self.words = max(HULL_WORK_WORDS, max(self.pts.count, 4) * dim * dim)
        self.work = ctx.enqueue_create_buffer[DType.uint64](self.words)
        self.ctx = ctx^

    def together(self, cells: Int) -> Int:
        """How many items of `cells` work words each one launch takes."""
        return max(1, self.words // cells)


def _decide(
    mut dev: HullDevPoints, doubts: Int, mut open: DeviceBuffer[DType.int32], mut simplex: DeviceBuffer[DType.int32],
    mut vert: DeviceBuffer[DType.int32], mut turn: DeviceBuffer[DType.int32], mut seen: DeviceBuffer[DType.int32],
) raises:
    """The `doubts` open tests, exactly; waits."""
    if dev.pts.dim <= HULL_FRAME_DIM:
        _decide_on[True](dev, doubts, open, simplex, vert, turn, seen)
    else:
        _decide_on[False](dev, doubts, open, simplex, vert, turn, seen)


def _decide_on[HELD: Bool](
    mut dev: HullDevPoints, doubts: Int, mut open: DeviceBuffer[DType.int32], mut simplex: DeviceBuffer[DType.int32],
    mut vert: DeviceBuffer[DType.int32], mut turn: DeviceBuffer[DType.int32], mut seen: DeviceBuffer[DType.int32],
) raises:
    var primes_used = dev.pts.count
    var width = dev.pts.most + 1
    var n = dev.pts.n
    var given = dev.pts.given
    var dim = dev.pts.dim
    var pole = Int32(dev.pts.pole)
    var per = max(1, HULL_EXACT_WORDS // primes_used)
    comptime if not HELD:
        per = min(per, dev.together(primes_used * dim * dim))
    var residues = dev.ctx.enqueue_create_buffer[DType.int64](min(per, doubts) * primes_used)
    var begin = 0
    while begin < doubts:  # driver-loop: over the launches of exact tests (a memory bound)
        var some = min(per, doubts - begin)
        dev.ctx.enqueue_function[hull_residue_kernel[HELD]](
            Int32(some), Int32(begin), Int32(primes_used), Int32(width), Int32(n), Int32(given), Int32(dim), pole,
            open.unsafe_ptr(), vert.unsafe_ptr(), dev.mant.unsafe_ptr(), dev.shift.unsafe_ptr(), dev.primes.unsafe_ptr(),
            dev.powers.unsafe_ptr(), residues.unsafe_ptr(), dev.work.unsafe_ptr(), grid_dim=_blocks(some * primes_used),
            block_dim=CSG_TPB)
        dev.ctx.enqueue_function[hull_digit_kernel[HELD]](
            Int32(some), Int32(begin), Int32(primes_used), Int32(width), Int32(n), Int32(given), Int32(dim), pole,
            open.unsafe_ptr(), vert.unsafe_ptr(), turn.unsafe_ptr(), simplex.unsafe_ptr(), dev.mant.unsafe_ptr(),
            dev.shift.unsafe_ptr(), dev.primes.unsafe_ptr(), dev.powers.unsafe_ptr(), dev.turns.unsafe_ptr(),
            residues.unsafe_ptr(), seen.unsafe_ptr(), dev.work.unsafe_ptr(), grid_dim=_blocks(some), block_dim=CSG_TPB)
        begin += some
    dev.ctx.synchronize()
    _ = residues^


# ---------------------------------------------------------------- the driver


struct HullDevFacets(Movable):
    """The standing facets: how many, and their table (x_neighbors/hull_tables.mojo's note)."""
    var count: Int
    var table: DeviceBuffer[DType.int32]

    def __init__(out self, count: Int, var table: DeviceBuffer[DType.int32]):
        self.count = count
        self.table = table^


def hull_device_facets(
    mut dev: HullDevPoints, wanted: Bool, mut one: DeviceBuffer[DType.int32]
) raises -> HullDevFacets:
    """The hull of the points, or (`wanted`) of those whose word in `one` is not 0 (the module note); refused when they do
    not span the space."""
    var ctx = dev.ctx.copy()
    var n = dev.pts.n
    var given = dev.pts.given
    var dim = dev.pts.dim
    var width = dev.pts.most + 1
    var primes_used = dev.pts.count
    var pole = Int32(dev.pts.pole)
    var first = List[Int32]()
    # the points a hull is made of are the first `take` (all of them but for `tsearch`'s queries: lane w807), in the
    # fixed order of that many; `n` stays the number of the point at infinity
    var take = dev.pts.take
    var all_order = ctx.enqueue_create_buffer[DType.int32](take)
    var taken = ctx.enqueue_create_buffer[DType.int32](take)
    ctx.enqueue_function[hull_order_kernel](
        Int32(take), HULL_ORDER_SEED, Int32(1) if wanted else Int32(0), one.unsafe_ptr(), all_order.unsafe_ptr(),
        taken.unsafe_ptr(), grid_dim=_blocks(take), block_dim=CSG_TPB)
    var used = take
    var d_order = all_order.copy()  # (the same buffer)
    if wanted:
        var taken_at = _dev_scan(ctx, taken, take)
        used = _dev_word(ctx, taken_at, take)
        d_order = ctx.enqueue_create_buffer[DType.int32](max(used, 1))
        ctx.enqueue_function[hull_pack_kernel](
            Int32(take), all_order.unsafe_ptr(), taken.unsafe_ptr(), taken_at.unsafe_ptr(), d_order.unsafe_ptr(),
            grid_dim=_blocks(take), block_dim=CSG_TPB)
        ctx.synchronize()
        _ = taken_at^
    if used < given + 1:
        ctx.synchronize()
        _ = all_order^
        _ = taken^
        raise Error(HULL_FEW_TEXT)
    var word = ctx.enqueue_create_buffer[DType.int32](1)
    # the starting simplex: the first points of the order that span the space (a lifted set: and the point at infinity)
    first.append(Int32(_dev_word(ctx, d_order, 0)))
    while len(first) < given + 1:  # driver-loop: over the simplex's corners
        var chosen = transfer_upload_list[DType.int32](ctx, first, len(first), len(first))
        ctx.enqueue_memset(word, CSG_LVL_UNSET)
        if dim <= HULL_FRAME_DIM:
            ctx.enqueue_function[hull_span_kernel[True]](
                Int32(used), Int32(0), Int32(len(first)), Int32(primes_used), Int32(width), Int32(n), Int32(given),
                d_order.unsafe_ptr(), chosen.unsafe_ptr(), dev.mant.unsafe_ptr(), dev.shift.unsafe_ptr(),
                dev.primes.unsafe_ptr(), dev.powers.unsafe_ptr(), word.unsafe_ptr(), dev.work.unsafe_ptr(),
                grid_dim=_blocks(used), block_dim=CSG_TPB)
        else:
            var each = dev.together(given * given)
            for begin in range(0, used, each):  # driver-loop: over the launches the work words take
                var some = min(each, used - begin)
                ctx.enqueue_function[hull_span_kernel[False]](
                    Int32(some), Int32(begin), Int32(len(first)), Int32(primes_used), Int32(width), Int32(n), Int32(given),
                    d_order.unsafe_ptr(), chosen.unsafe_ptr(), dev.mant.unsafe_ptr(), dev.shift.unsafe_ptr(),
                    dev.primes.unsafe_ptr(), dev.powers.unsafe_ptr(), word.unsafe_ptr(), dev.work.unsafe_ptr(),
                    grid_dim=_blocks(some), block_dim=CSG_TPB)
        var found = _dev_word(ctx, word, 0)
        _ = chosen^
        if found == Int(CSG_LVL_UNSET):
            raise Error(HULL_FEW_TEXT)
        first.append(Int32(_dev_word(ctx, d_order, found)))
    if dev.pts.lifted:
        first.append(Int32(n))
    var simplex = transfer_upload_list[DType.int32](ctx, first, dim + 1, dim + 1)
    # its facets: facet f leaves out corner f, which is inside
    var made = dim + 1
    var facets = _REAL + made
    var h_vert = List[Int32](length=facets * dim, fill=Int32(-1))
    var h_turn = List[Int32](length=facets, fill=Int32(1))
    var h_parent = List[Int32](capacity=2 * made)
    var h_ridge = List[Int32]()
    var h_open = List[Int32](capacity=3 * made)  # each against the corner it leaves out
    for f in range(made):  # small-loop(the simplex's facets)
        var at = 0
        for k in range(made):
            if k != f:
                h_vert[(_REAL + f) * dim + at] = first[k]
                at += 1
        h_open.append(Int32(f))
        h_open.append(Int32(_REAL + f))
        h_open.append(first[f])
        h_parent.append(Int32(_ALL))
        h_parent.append(Int32(_NONE))
        for g in range(f + 1, made):  # the ridge that leaves out corners f and g
            h_ridge.append(Int32(_REAL + f))
            h_ridge.append(Int32(g - 1))
            h_ridge.append(Int32(_REAL + g))
            h_ridge.append(Int32(f))
    var cap = max(16, 4 * used)
    var d_vert = ctx.enqueue_create_buffer[DType.int32](cap * dim)
    var d_nbr = ctx.enqueue_create_buffer[DType.int32](cap * dim)
    var d_turn = ctx.enqueue_create_buffer[DType.int32](cap)
    var start = ctx.enqueue_create_buffer[DType.int32](cap)
    var count = ctx.enqueue_create_buffer[DType.int32](cap)
    var pool = ctx.enqueue_create_buffer[DType.int32](cap * 2)
    var up_vert = d_vert.create_sub_buffer[DType.int32](0, facets * dim)
    var up_turn = d_turn.create_sub_buffer[DType.int32](0, facets)
    ctx.enqueue_copy(dst_buf=up_vert, src_ptr=h_vert.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=up_turn, src_ptr=h_turn.unsafe_ptr())
    var parent = transfer_upload_list[DType.int32](ctx, h_parent, 2 * made, 2 * made)
    var ridges = len(h_ridge) // 4
    var ridge = transfer_upload_list[DType.int32](ctx, h_ridge, 4 * ridges, 4 * ridges)  # (waits: the copies above are done)
    _ = len(h_vert)
    _ = len(h_turn)
    _ = up_vert^
    _ = up_turn^
    var starting = transfer_upload_list[DType.int32](ctx, h_open, 3 * made, 3 * made)
    var inside = ctx.enqueue_create_buffer[DType.int32](made)
    _decide(dev, made, starting, simplex, d_vert, d_turn, inside)
    ctx.enqueue_function[hull_turn_kernel](Int32(made), inside.unsafe_ptr(), d_turn.unsafe_ptr(), grid_dim=_blocks(made),
                                           block_dim=CSG_TPB)
    # facet _ALL has every point outside it, facet _NONE none
    ctx.enqueue_function[hull_begin_kernel](Int32(used), start.unsafe_ptr(), count.unsafe_ptr(), pool.unsafe_ptr(),
                                            grid_dim=_blocks(used), block_dim=CSG_TPB)
    var pooled = used
    var tests = ctx.enqueue_create_buffer[DType.int32](max(made, 1))
    ctx.enqueue_memset(tests, Int32(used))
    var base = _REAL
    var wait = ctx.enqueue_create_buffer[DType.int32](2)
    var waiting = 0
    var sorter = DevSorter(ctx, 1024)
    var got = List[Int32](length=2, fill=Int32(0))  # the ridges that met, those that wait
    while True:  # driver-loop: over the rounds (the first gives the starting facets their points)
        # ---- the points outside the facets base .. base + made
        if made > 0:
            var starts = _dev_scan(ctx, tests, made)
            var total = _dev_word(ctx, starts, made)
            var room = max(total, 1)
            var seen = ctx.enqueue_create_buffer[DType.int32](room)
            var mark = ctx.enqueue_create_buffer[DType.int32](room)
            ctx.enqueue_function[hull_near_kernel](
                Int32(total), Int32(made), Int32(base), Int32(n), Int32(given), Int32(dim), pole, starts.unsafe_ptr(),
                parent.unsafe_ptr(), start.unsafe_ptr(), count.unsafe_ptr(), pool.unsafe_ptr(), d_order.unsafe_ptr(),
                d_vert.unsafe_ptr(), d_turn.unsafe_ptr(), dev.hi.unsafe_ptr(), dev.lo.unsafe_ptr(), seen.unsafe_ptr(),
                grid_dim=_blocks(total), block_dim=CSG_TPB)
            ctx.enqueue_function[hull_mark_kernel](Int32(total), seen.unsafe_ptr(), Int32(2), mark.unsafe_ptr(),
                                                   grid_dim=_blocks(total), block_dim=CSG_TPB)
            if total == 0:
                ctx.enqueue_memset(mark, Int32(0))
            var open_at = _dev_scan(ctx, mark, room)
            var doubts = _dev_word(ctx, open_at, room)
            if doubts > 0:
                var open = ctx.enqueue_create_buffer[DType.int32](3 * doubts)
                ctx.enqueue_function[hull_open_kernel](
                    Int32(total), Int32(made), Int32(base), starts.unsafe_ptr(), parent.unsafe_ptr(), start.unsafe_ptr(),
                    count.unsafe_ptr(), pool.unsafe_ptr(), d_order.unsafe_ptr(), mark.unsafe_ptr(), open_at.unsafe_ptr(),
                    open.unsafe_ptr(), grid_dim=_blocks(total), block_dim=CSG_TPB)
                _decide(dev, doubts, open, simplex, d_vert, d_turn, seen)
                _ = open^
            ctx.enqueue_function[hull_mark_kernel](Int32(total), seen.unsafe_ptr(), Int32(1), mark.unsafe_ptr(),
                                                   grid_dim=_blocks(total), block_dim=CSG_TPB)
            var keep_at = _dev_scan(ctx, mark, room)
            var kept = _dev_word(ctx, keep_at, room)
            if pooled + kept > 2147483647:
                raise Error("ValueError: mojolearn: the hull's lists of points pass 2**31 - 1 entries")
            dev_longer(ctx, pool, pooled, pooled + kept)
            ctx.enqueue_function[hull_keep_kernel](
                Int32(total), Int32(made), Int32(pooled), starts.unsafe_ptr(), parent.unsafe_ptr(), start.unsafe_ptr(),
                count.unsafe_ptr(), pool.unsafe_ptr(), seen.unsafe_ptr(), keep_at.unsafe_ptr(), grid_dim=_blocks(total),
                block_dim=CSG_TPB)
            ctx.enqueue_function[hull_list_kernel](
                Int32(made), Int32(base), Int32(pooled), starts.unsafe_ptr(), keep_at.unsafe_ptr(), start.unsafe_ptr(),
                count.unsafe_ptr(), grid_dim=_blocks(made), block_dim=CSG_TPB)
            ctx.synchronize()
            pooled += kept
            _ = starts^
            _ = seen^
            _ = mark^
            _ = open_at^
            _ = keep_at^
        if ridges == 0:
            break
        # ---- what happens at the ridges
        var make = ctx.enqueue_create_buffer[DType.int32](ridges)
        ctx.enqueue_function[hull_ridge_kernel](
            Int32(ridges), Int32(dim), ridge.unsafe_ptr(), start.unsafe_ptr(), count.unsafe_ptr(), pool.unsafe_ptr(),
            d_nbr.unsafe_ptr(), make.unsafe_ptr(), grid_dim=_blocks(ridges), block_dim=CSG_TPB)
        var make_at = _dev_scan(ctx, make, ridges)
        made = _dev_word(ctx, make_at, ridges)
        base = facets
        if made == 0:  # nothing new, so nothing that waits can meet
            _ = make^
            _ = make_at^
            break
        dev_longer(ctx, d_vert, facets * dim, (facets + made) * dim)
        dev_longer(ctx, d_nbr, facets * dim, (facets + made) * dim)
        dev_longer(ctx, d_turn, facets, facets + made)
        dev_longer(ctx, start, facets, facets + made)
        dev_longer(ctx, count, facets, facets + made)
        var others = made * (dim - 1)
        var both = waiting + others
        dev_longer(ctx, wait, 2 * waiting, 2 * both)
        var after = ctx.enqueue_create_buffer[DType.int32](4 * (made + both // 2))
        var next_parent = ctx.enqueue_create_buffer[DType.int32](2 * made)
        var next_tests = ctx.enqueue_create_buffer[DType.int32](made)
        ctx.enqueue_function[hull_make_kernel](
            Int32(ridges), Int32(dim), Int32(base), ridge.unsafe_ptr(), make.unsafe_ptr(), make_at.unsafe_ptr(),
            d_order.unsafe_ptr(), start.unsafe_ptr(), count.unsafe_ptr(), pool.unsafe_ptr(), d_vert.unsafe_ptr(),
            d_turn.unsafe_ptr(), next_parent.unsafe_ptr(), next_tests.unsafe_ptr(), after.unsafe_ptr(),
            grid_dim=_blocks(ridges), block_dim=CSG_TPB)
        facets += made
        # ---- the ridges that wait meet the facets that share them
        ctx.enqueue_function[hull_wait_kernel](Int32(made), Int32(dim), Int32(waiting), after.unsafe_ptr(),
                                               wait.unsafe_ptr(), grid_dim=_blocks(made), block_dim=CSG_TPB)
        var keys = ctx.enqueue_create_buffer[DType.uint32](both)
        var vals = ctx.enqueue_create_buffer[DType.uint32](both)
        for back in range(dim - 1):  # driver-loop: over a ridge's corners, the last one first
            ctx.enqueue_function[hull_wait_key_kernel](
                Int32(both), Int32(dim), Int32(dim - 2 - back), d_vert.unsafe_ptr(), wait.unsafe_ptr(), keys.unsafe_ptr(),
                vals.unsafe_ptr(), grid_dim=_blocks(both), block_dim=CSG_TPB)
            sorter.sort(ctx, both, keys, vals)
        var pair = ctx.enqueue_create_buffer[DType.int32](both)
        var lone = ctx.enqueue_create_buffer[DType.int32](both)
        ctx.enqueue_function[hull_meet_kernel](Int32(both), Int32(dim), d_vert.unsafe_ptr(), wait.unsafe_ptr(),
                                               vals.unsafe_ptr(), pair.unsafe_ptr(), lone.unsafe_ptr(),
                                               grid_dim=_blocks(both), block_dim=CSG_TPB)
        var pair_at = _dev_scan(ctx, pair, both)
        var lone_at = _dev_scan(ctx, lone, both)
        _queue_word(ctx, pair_at, both, got, 0)
        _queue_word(ctx, lone_at, both, got, 1)
        step_count_sync()
        ctx.synchronize()
        var met = Int(got[0])
        var alone = Int(got[1])
        var still = ctx.enqueue_create_buffer[DType.int32](max(2 * alone, 2))
        ctx.enqueue_function[hull_join_kernel](
            Int32(both), Int32(made), wait.unsafe_ptr(), vals.unsafe_ptr(), pair.unsafe_ptr(), pair_at.unsafe_ptr(),
            lone.unsafe_ptr(), lone_at.unsafe_ptr(), after.unsafe_ptr(), still.unsafe_ptr(), grid_dim=_blocks(both),
            block_dim=CSG_TPB)
        ctx.synchronize()
        swap(ridge, after)
        swap(parent, next_parent)
        swap(tests, next_tests)
        swap(wait, still)
        ridges = made + met
        waiting = alone
        _ = make^
        _ = make_at^
        _ = after^
        _ = next_parent^
        _ = next_tests^
        _ = keys^
        _ = vals^
        _ = pair^
        _ = lone^
        _ = pair_at^
        _ = lone_at^
        _ = still^
    _ = len(got)
    if waiting != 0:
        raise Error("RuntimeError: mojolearn: the hull left a ridge with one facet (an internal error; please report it)")
    # ---- the answer
    var stands = ctx.enqueue_create_buffer[DType.int32](facets)
    ctx.enqueue_function[hull_stand_kernel](Int32(facets), count.unsafe_ptr(), stands.unsafe_ptr(),
                                            grid_dim=_blocks(facets), block_dim=CSG_TPB)
    var stand_at = _dev_scan(ctx, stands, facets)
    var left = _dev_word(ctx, stand_at, facets)
    var table = ctx.enqueue_create_buffer[DType.int32](left * (2 * dim + 1))
    ctx.enqueue_function[hull_answer_kernel](
        Int32(facets), Int32(left), Int32(n), Int32(dim), stands.unsafe_ptr(), stand_at.unsafe_ptr(), d_vert.unsafe_ptr(),
        d_nbr.unsafe_ptr(), d_turn.unsafe_ptr(), table.unsafe_ptr(), grid_dim=_blocks(facets), block_dim=CSG_TPB)
    ctx.synchronize()
    _ = all_order^
    _ = taken^
    _ = d_order^
    _ = word^
    _ = simplex^
    _ = starting^
    _ = inside^
    _ = d_vert^
    _ = d_nbr^
    _ = d_turn^
    _ = start^
    _ = count^
    _ = pool^
    _ = parent^
    _ = ridge^
    _ = tests^
    _ = wait^
    _ = sorter^
    _ = stands^
    _ = stand_at^
    return HullDevFacets(left, table^)


def hull_begin_kernel(points: Int32, start: _I32P, count: _I32P, pool: _I32P):
    """Every point outside facet _ALL, none outside facet _NONE."""
    var i = _gid()
    if i == 0:
        start.unsafe_store(_ALL, Int32(0))
        count.unsafe_store(_ALL, points)
        start.unsafe_store(_NONE, Int32(0))
        count.unsafe_store(_NONE, Int32(0))
    if i < Int(points):
        pool.unsafe_store(i, Int32(i))
