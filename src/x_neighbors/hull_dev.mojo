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
is certain, so no answer depends on the device.

LIMIT. The device holds a facet's determinant in a thread's own memory: up to HULL_DEVICE_DIM dimensions (a Delaunay
triangulation has one more than its points). Above that the insertion runs on the CPU and the call says so. State: none."""
from std.atomic import Atomic
from std.bit import pop_count
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_column import host_items
from core.transfer import transfer_download_list, transfer_upload_list
from x_neighbors.csgraph_dev import DevSorter, dev_longer
from x_neighbors.csgraph_run import (
    CSG_TPB, CSG_LVL_UNSET, _dev_ctx, _dev_scan, _dev_word, _blocks, _gid, _fp, _I32P, _U32P, _F32P,
)
from x_neighbors.hull_points import HullPoints, mod_mul, mod_word, mod_det, mod_digit, mod_rank

comptime HULL_DEVICE_DIM = 8
comptime _CELLS = HULL_DEVICE_DIM * HULL_DEVICE_DIM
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
def _foot_slot(vert: _I32P, f: Int, dim: Int, n: Int) -> Int:
    """The place of a facet's first finite corner: 0 or 1."""
    return 1 if Int(vert.unsafe_load(f * dim)) == n else 0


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
    whole is wrong by less than 2 dim (given + dim + 8) units of the same sum of products of the g."""
    if dim > HULL_NEAR_DIM:
        return 2
    var e = Array[Float32, _NEAR_CELLS](fill=Float32(0))
    var g = Array[Float32, _NEAR_CELLS](fill=Float32(0))
    var slot = _foot_slot(vert, f, dim, n)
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
    var outside = s * Int(turn.unsafe_load(f)) * (1 - 2 * _foot_slot(vert, f, Int(dim), Int(n)))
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
def _residue(mant: _I64P, shift: _I32P, powers: _U64P, width: Int, at: Int, which: Int, q: UInt64) -> UInt64:
    return mod_word(mant.unsafe_load(at), powers.unsafe_load(which * width + Int(shift.unsafe_load(at))), q)


def hull_residue_kernel(
    tests: Int32, begin: Int32, primes_used: Int32, width: Int32, n: Int32, given: Int32, dim: Int32, pole: Int32, open: _I32P,
    vert: _I32P, mant: _I64P, shift: _I32P, primes: _U64P, powers: _U64P, residues: _I64P,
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
    var d = Int(dim)
    var slot = _foot_slot(vert, f, d, Int(n))
    var foot = Int(vert.unsafe_load(f * d + slot))
    var a = Array[UInt64, _CELLS](fill=UInt64(0))
    var r = 0
    for k in range(d + 1):
        if k == slot:
            continue
        var w = x if k == d else Int(vert.unsafe_load(f * d + k))
        if w == Int(n):
            a[r * d + d - 1] = UInt64(1) if pole > 0 else q - 1
        else:
            var square = UInt64(0)
            for c in range(Int(given)):
                var near = _residue(mant, shift, powers, Int(width), w * Int(given) + c, which, q)
                var base = _residue(mant, shift, powers, Int(width), foot * Int(given) + c, which, q)
                a[r * d + c] = (near + q - base) % q
                if d > Int(given):
                    square = (square + mod_mul(near, near, q) + q - mod_mul(base, base, q)) % q
            if d > Int(given):
                a[r * d + d - 1] = square
        r += 1
    residues.unsafe_store(t, Int64(mod_det(a.unsafe_ptr(), d, q)))


def hull_digit_kernel(
    tests: Int32, begin: Int32, primes_used: Int32, n: Int32, dim: Int32, open: _I32P, vert: _I32P, turn: _I32P,
    primes: _U64P, turns: _U64P, residues: _I64P, seen: _I32P,
):
    """An open test's sign from its residues, which its digits replace."""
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
    var outside = sign * Int(turn.unsafe_load(f)) * (1 - 2 * _foot_slot(vert, f, Int(dim), Int(n)))
    seen.unsafe_store(Int(open.unsafe_load(3 * (Int(begin) + i))), Int32(1) if outside > 0 else Int32(0))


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
    facets: Int32, dim: Int32, stands: _I32P, at: _I32P, vert: _I32P, nbr: _I32P, corners: _I32P, across: _I32P,
):
    var f = _gid()
    if f < Int(facets) and stands.unsafe_load(f) != 0:
        var r = Int(at.unsafe_load(f)) * Int(dim)
        for t in range(Int(dim)):
            corners.unsafe_store(r + t, vert.unsafe_load(f * Int(dim) + t))
            across.unsafe_store(r + t, at.unsafe_load(Int(nbr.unsafe_load(f * Int(dim) + t))))


def hull_span_kernel(
    points: Int32, chosen: Int32, primes_used: Int32, width: Int32, given: Int32, order: _I32P, first: _I32P, mant: _I64P,
    shift: _I32P, primes: _U64P, powers: _U64P, least: _I32P,
):
    """The first point of the order off the flat through the `chosen` ones (`HullPoints.spans`)."""
    var i = _gid()
    if i >= Int(points):
        return
    var rows = Int(chosen)
    var g = Int(given)
    var foot = Int(first.unsafe_load(0))
    for which in range(Int(primes_used)):
        var q = primes.unsafe_load(which)
        var a = Array[UInt64, _CELLS](fill=UInt64(0))
        for r in range(rows):
            var w = Int(order.unsafe_load(i)) if r == rows - 1 else Int(first.unsafe_load(r + 1))
            for c in range(g):
                a[r * g + c] = (_residue(mant, shift, powers, Int(width), w * g + c, which, q) + q
                                - _residue(mant, shift, powers, Int(width), foot * g + c, which, q)) % q
        if mod_rank(a.unsafe_ptr(), rows, g, q) == rows:
            _ = Atomic.min(least, Int32(i))
            return


# ---------------------------------------------------------------- the driver


def _split_words(pts: HullPoints, mut hi: List[Float32], mut lo: List[Float32]):
    """The given coordinates about the first point, over a power of two that brings them to 1 at most, each as the sum of
    two float32 words. Once per hull, over the host's cores (no GPU of every vendor reads a float64)."""
    var n = pts.n
    var given = pts.given
    var dim = pts.dim
    var most = 0.0
    for t in range(n):
        for c in range(given):
            most = max(most, abs(pts.near[t * dim + c]))
    var scale = 1.0
    if most > 0.0 and most <= Float64.MAX:
        var e = Int((bitcast[DType.uint64](most) >> 52) & UInt64(0x7FF)) - 1022  # most < 2^e
        scale = bitcast[DType.float64](UInt64(max(1, min(2046, 1023 - e))) << 52)
    hi = List[Float32](length=n * given, fill=Float32(0))
    lo = List[Float32](length=n * given, fill=Float32(0))
    var ph = _fp(hi)
    var pl = _fp(lo)

    def one(i: Int) {imm pts, imm given, imm dim, imm scale, imm ph, imm pl}:
        for c in range(given):
            var v = pts.near[i * dim + c] * scale
            var h = Float32(v)
            ph.unsafe_store(i * given + c, h)
            pl.unsafe_store(i * given + c, Float32(v - Float64(h)))

    host_items(one, n, n * given)


def hull_device_facets(
    pts: HullPoints, order: List[Int32], mut first: List[Int32], mut vert: List[Int32], mut nbr: List[Int32]
) raises -> Bool:
    """The hull of the points of `order` (the module note): the starting simplex `first`, and the standing facets' corners
    and neighbours (`dim` each). False: the points do not span the space."""
    var ctx = _dev_ctx()
    var n = pts.n
    var given = pts.given
    var dim = pts.dim
    var used = len(order)
    var width = pts.most + 1
    var primes_used = pts.count
    var pole = Int32(pts.pole)
    first = List[Int32]()
    if used < given + 1:
        return False
    var d_order = transfer_upload_list[DType.int32](ctx, order, used, used)
    var mant = transfer_upload_list[DType.int64](ctx, pts.mant, n * given, n * given)
    var shift = transfer_upload_list[DType.int32](ctx, pts.shift, n * given, n * given)
    var primes = transfer_upload_list[DType.uint64](ctx, pts.primes, primes_used, primes_used)
    var powers = transfer_upload_list[DType.uint64](ctx, pts.powers, primes_used * width, primes_used * width)
    var turns = transfer_upload_list[DType.uint64](ctx, pts.turns, primes_used * primes_used, primes_used * primes_used)
    var word = ctx.enqueue_create_buffer[DType.int32](1)
    # the starting simplex: the first points of the order that span the space (a lifted set: and the point at infinity)
    first.append(order[0])
    while len(first) < given + 1:  # driver-loop: over the simplex's corners
        var chosen = transfer_upload_list[DType.int32](ctx, first, len(first), len(first))
        ctx.enqueue_memset(word, CSG_LVL_UNSET)
        ctx.enqueue_function[hull_span_kernel](
            Int32(used), Int32(len(first)), Int32(primes_used), Int32(width), Int32(given), d_order.unsafe_ptr(),
            chosen.unsafe_ptr(), mant.unsafe_ptr(), shift.unsafe_ptr(), primes.unsafe_ptr(), powers.unsafe_ptr(),
            word.unsafe_ptr(), grid_dim=_blocks(used), block_dim=CSG_TPB)
        var found = _dev_word(ctx, word, 0)
        _ = chosen^
        if found == Int(CSG_LVL_UNSET):
            return False
        first.append(order[found])
    if pts.lifted:
        first.append(Int32(n))
    # its facets: facet f leaves out corner f, which is inside
    var hi = List[Float32]()
    var lo = List[Float32]()
    _split_words(pts, hi, lo)
    var d_hi = transfer_upload_list[DType.float32](ctx, hi, n * given, n * given)
    var d_lo = transfer_upload_list[DType.float32](ctx, lo, n * given, n * given)
    var made = dim + 1
    var facets = _REAL + made
    var h_vert = List[Int32](length=facets * dim, fill=Int32(-1))
    var h_turn = List[Int32](length=facets, fill=Int32(1))
    var h_parent = List[Int32](capacity=2 * made)
    var h_ridge = List[Int32]()
    for f in range(made):  # small-loop(the simplex's facets)
        var ids = List[Int32]()
        var at = 0
        for k in range(made):
            if k != f:
                h_vert[(_REAL + f) * dim + at] = first[k]
                at += 1
        var slot = 1 if Int(h_vert[(_REAL + f) * dim]) == n else 0
        ids.append(h_vert[(_REAL + f) * dim + slot])
        for t in range(dim):
            if t != slot:
                ids.append(h_vert[(_REAL + f) * dim + t])
        ids.append(first[f])
        h_turn[_REAL + f] = Int32(-pts.exact_sign(ids, dim) * (1 - 2 * slot))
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
                d_vert.unsafe_ptr(), d_turn.unsafe_ptr(), d_hi.unsafe_ptr(), d_lo.unsafe_ptr(), seen.unsafe_ptr(),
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
                var per = max(1, HULL_EXACT_WORDS // primes_used)
                var residues = ctx.enqueue_create_buffer[DType.int64](min(per, doubts) * primes_used)
                var begin = 0
                while begin < doubts:  # driver-loop: over the launches of exact tests (a memory bound)
                    var some = min(per, doubts - begin)
                    ctx.enqueue_function[hull_residue_kernel](
                        Int32(some), Int32(begin), Int32(primes_used), Int32(width), Int32(n), Int32(given), Int32(dim),
                        pole, open.unsafe_ptr(), d_vert.unsafe_ptr(), mant.unsafe_ptr(), shift.unsafe_ptr(),
                        primes.unsafe_ptr(), powers.unsafe_ptr(), residues.unsafe_ptr(),
                        grid_dim=_blocks(some * primes_used), block_dim=CSG_TPB)
                    ctx.enqueue_function[hull_digit_kernel](
                        Int32(some), Int32(begin), Int32(primes_used), Int32(n), Int32(dim), open.unsafe_ptr(),
                        d_vert.unsafe_ptr(), d_turn.unsafe_ptr(), primes.unsafe_ptr(), turns.unsafe_ptr(),
                        residues.unsafe_ptr(), seen.unsafe_ptr(), grid_dim=_blocks(some), block_dim=CSG_TPB)
                    begin += some
                ctx.synchronize()
                _ = open^
                _ = residues^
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
        var met = _dev_word(ctx, pair_at, both)
        var alone = _dev_word(ctx, lone_at, both)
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
    if waiting != 0:
        raise Error("RuntimeError: mojolearn: the hull left a ridge with one facet (an internal error; please report it)")
    # ---- the answer
    var stands = ctx.enqueue_create_buffer[DType.int32](facets)
    ctx.enqueue_function[hull_stand_kernel](Int32(facets), count.unsafe_ptr(), stands.unsafe_ptr(),
                                            grid_dim=_blocks(facets), block_dim=CSG_TPB)
    var stand_at = _dev_scan(ctx, stands, facets)
    var left = _dev_word(ctx, stand_at, facets)
    var corners = ctx.enqueue_create_buffer[DType.int32](left * dim)
    var across = ctx.enqueue_create_buffer[DType.int32](left * dim)
    ctx.enqueue_function[hull_answer_kernel](
        Int32(facets), Int32(dim), stands.unsafe_ptr(), stand_at.unsafe_ptr(), d_vert.unsafe_ptr(), d_nbr.unsafe_ptr(),
        corners.unsafe_ptr(), across.unsafe_ptr(), grid_dim=_blocks(facets), block_dim=CSG_TPB)
    vert = transfer_download_list[DType.int32](ctx, corners, left * dim)
    nbr = transfer_download_list[DType.int32](ctx, across, left * dim)
    ctx.synchronize()
    _ = d_order^
    _ = mant^
    _ = shift^
    _ = primes^
    _ = powers^
    _ = turns^
    _ = word^
    _ = d_hi^
    _ = d_lo^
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
    _ = corners^
    _ = across^
    return True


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
