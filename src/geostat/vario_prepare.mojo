# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT vario_estimate AND standard_bins MAKE OF THEIR POINTS BEFORE THE RUN, where a call asks for it (lane w1379): GSTools' mesh_type,
mask, sampling_size, latlon, no_data, trend and normalizer. geostat/host_entry.mojo calls these once a call, and only for a call that gives one
of them; the pairs are then the column's one run, as for any other call.

  a structured mesh   pos holds an axis a row; the points are the axes' product, the first axis the slowest, as the field is laid out
  a sample            the first `size` places of the library's permutation of the points (randstreams/stream.mojo), in the points' order: the law
                      is NumPy's choice without replacement, the numbers are the library's own
  latitude, longitude degrees to the unit sphere's x, y, z. The chord c between two points and their great circle angle t are c = 2 sin(t / 2),
                      which rises with t up to pi: an edge turned into its chord parts the pairs as the angles do
  a normalizer        of GSTools at its parameters' defaults: LogNormal log v; BoxCox and BoxCoxShift v - 1; YeoJohnson and Modulus v; Manly
                      exp(v) - 1

Host memory only; no state."""
from checks.numerics import identical_cos, identical_exp64, identical_log64, identical_mul, identical_sin
from randstreams.stream import rs_permutation_half, rs_permutation_walk, rs_stream

comptime VARIO_LOG_NORMAL = 1
comptime VARIO_BOX_COX = 2
comptime VARIO_YEO_JOHNSON = 3
comptime VARIO_MODULUS = 4
comptime VARIO_MANLY = 5
comptime VARIO_BOX_COX_SHIFT = 6

#: the stream of a sample's draws
comptime _SAMPLE: UInt64 = UInt64(0x7661) << 48
comptime _RADIAN = Float32(0.017453292519943295)  # pi / 180
comptime _PI = Float32(3.1415927410125732)
comptime _MOST_POINTS = 2147483647

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def vario_mesh_points(n: Int, d: Int, who: String) raises -> Int:
    """The points of a structured mesh of d axes of n places each."""
    var count = 1
    for _ in range(d):  # small-loop(the axes)
        if n > 0 and count > _MOST_POINTS // n:
            raise Error("ValueError: " + who + ": a structured mesh of " + String(d) + " axes of " + String(n) + " places has too many points")
        count *= n
    return count


def vario_mesh(axes: List[Float32], n: Int, d: Int, count: Int) -> List[Float32]:
    """The mesh's points, (d, count), from its axes, (d, n)."""
    var pos = List[Float32](length=d * count, fill=Float32(0))
    var stride = count
    for f in range(d):  # small-loop(the axes)
        stride //= max(n, 1)
        for i in range(count):  # PACK: the mesh of a call that gives its axes
            pos[f * count + i] = axes[f * n + (i // stride) % n]
    return pos^


def vario_unmasked(mask: Int, count: Int) -> Int:
    """How many of `count` points the mask at address `mask` keeps (0: no mask)."""
    if mask == 0:
        return count
    var words = _F32P(unsafe_from_address=mask)
    var kept = 0
    for i in range(count):  # admission: the mask
        kept += 1 if words[unsafe_offset=i] == Float32(0) else 0
    return kept


def vario_kept(mask: Int, count: Int, size: Int, seed: Int) -> List[Int]:
    """The places of the points a call reads, ascending: those the mask keeps, and of these `size` drawn (below 0: all)."""
    var kept = List[Int](capacity=count)
    for i in range(count):  # PACK: the mask
        if mask == 0 or _F32P(unsafe_from_address=mask)[unsafe_offset=i] == Float32(0):
            kept.append(i)
    var left = len(kept)
    if size < 0 or size >= left:
        return kept^
    var drawn = List[Bool](length=left, fill=False)
    var stream = rs_stream(UInt64(seed), _SAMPLE)
    var half = rs_permutation_half(UInt64(left))
    for j in range(size):  # PACK: the sample's places
        drawn[Int(rs_permutation_walk(stream, UInt64(left), half, UInt64(j)))] = True
    var sample = List[Int](capacity=size)
    for i in range(left):  # PACK: in the points' order
        if drawn[i]:
            sample.append(kept[i])
    return sample^


def vario_picked(words: List[Float32], rows: Int, count: Int, places: List[Int]) -> List[Float32]:
    """The columns `places` of a (rows, count) array."""
    var m = len(places)
    var picked = List[Float32](length=max(rows * m, 1), fill=Float32(0))
    for f in range(rows):  # small-loop(the dimensions)
        for i in range(m):  # PACK: the points kept
            picked[f * m + i] = words[f * count + places[i]]
    return picked^


def vario_sphere(pos: List[Float32], n: Int) -> List[Float32]:
    """(latitudes, longitudes) in degrees, (2, n), as points of the unit sphere, (3, n)."""
    var xyz = List[Float32](length=max(3 * n, 1), fill=Float32(0))
    for i in range(n):  # PACK: the points of a latlon call
        var lat = identical_mul(pos[i], _RADIAN)
        var lon = identical_mul(pos[n + i], _RADIAN)
        var flat = identical_cos(lat)
        xyz[i] = identical_mul(flat, identical_cos(lon))
        xyz[n + i] = identical_mul(flat, identical_sin(lon))
        xyz[2 * n + i] = identical_sin(lat)
    return xyz^


def vario_chords(angles: List[Float32]) -> List[Float32]:
    """Bin edges given as great circle angles, as chords (module note); past pi, which no pair reaches, they go on rising."""
    var chords = List[Float32](capacity=len(angles))
    for k in range(len(angles)):  # small-loop(the bins' edges)
        var t = angles[k]
        if t > _PI:
            chords.append(Float32(2) + (t - _PI))
        else:
            chords.append(identical_mul(Float32(2), identical_sin(identical_mul(Float32(0.5), t))))
    return chords^


def vario_angle(chord: Float32) -> Float32:
    """The great circle angle of a chord of at most 2 / sqrt 3, a third of the unit sphere's box: 2 asin(chord / 2), by Newton's steps."""
    var x = identical_mul(Float32(0.5), chord)
    var t = x
    for _ in range(6):  # small-loop(Newton's steps: the error squares in each)
        t = t - (identical_sin(t) - x) / identical_cos(t)
    return identical_mul(Float32(2), t)


def vario_present(field: List[Float32], count: Int, no_data: Float64) -> List[Int]:
    """The places whose value is not `no_data`, as numpy.isclose says it."""
    var near = 1.0e-8 + 1.0e-5 * abs(no_data)
    var places = List[Int](capacity=count)
    for i in range(count):  # PACK: the field of a call that names its missing value
        if not (abs(Float64(field[i]) - no_data) <= near):
            places.append(i)
    return places^


def vario_normalized(mut field: List[Float32], count: Int, trend: Float64, kind: Int, who: String) raises:
    """The field less its trend, through the normalizer `kind` (0: none), in place."""
    var positive = kind == VARIO_LOG_NORMAL or kind == VARIO_BOX_COX or kind == VARIO_BOX_COX_SHIFT
    for i in range(count):  # PACK: the field of a call with a trend or a normalizer
        var v = Float64(field[i]) - trend
        if positive and not (v > 0.0):
            raise Error("ValueError: " + who + ": this normalizer takes values above 0, and the field less its trend holds " + String(v))
        if kind == VARIO_LOG_NORMAL:
            v = identical_log64(v)
        elif kind == VARIO_BOX_COX or kind == VARIO_BOX_COX_SHIFT:
            v = v - 1.0
        elif kind == VARIO_MANLY:
            v = identical_exp64(v) - 1.0
        field[i] = Float32(v)
