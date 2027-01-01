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

THE WORDS OF ONE POINT OR ONE EDGE (`mesh_place`, `sphere_words`, `edge_scaled`, `chord_of`, `is_present`, `normal_word`) are float32 and have one body each:
the loops here run them over the CPU library's lists, geostat/vario_prepare_lent.mojo over a GPU library's device words, a thread a word.
No state."""
from std.memory import bitcast
from checks.numerics import identical_cos, identical_sin
from core.pinned_scalar import pk_a, pk_abs, pk_finite, pk_is_nan, pk_log, pk_m, pk_q, pk_s
from core.special_scalar import special_expm1
from randstreams.stream import RandStream, rs_permutation_half, rs_permutation_walk, rs_stream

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

#: what a normalizer does to one value, chosen once a call (`normal_form`)
comptime NORMAL_AS_IS = 0
comptime NORMAL_LOG = 1
comptime NORMAL_LESS_ONE = 2
comptime NORMAL_EXPM1 = 3


@always_inline
def mesh_place(i: Int, n: Int, stride: Int) -> Int:
    """The place on an axis of n of point i of the mesh, `stride` points a step of that axis."""
    return (i // stride) % n


@always_inline
def sphere_words(latitude: Float32, longitude: Float32) -> SIMD[DType.float32, 4]:
    """x, y and z on the unit sphere of a place in degrees (the fourth word is 0)."""
    var lat = pk_m(latitude, _RADIAN)
    var lon = pk_m(longitude, _RADIAN)
    var flat = identical_cos(lat)
    return SIMD[DType.float32, 4](pk_m(flat, identical_cos(lon)), pk_m(flat, identical_sin(lon)), identical_sin(lat), Float32(0))


@always_inline
def edge_scaled(t: Float32, by: Float32) -> Float32:
    """A bin's edge in another unit."""
    return pk_m(t, by)


@always_inline
def chord_of(t: Float32) -> Float32:
    """A bin's edge given as a great circle angle, as a chord; past pi, which no pair reaches, it goes on rising."""
    if t > _PI:
        return pk_a(Float32(2), pk_s(t, _PI))
    return pk_m(Float32(2), identical_sin(pk_m(Float32(0.5), t)))


@always_inline
def mask_keeps(w: Float32) -> Bool:
    """Whether a mask's word keeps its point: 0 of either sign, by the bits (a GPU's compare may take a subnormal for 0)."""
    return (bitcast[DType.uint32](w) & UInt32(0x7FFFFFFF)) == UInt32(0)


@always_inline
def is_present(v: Float32, missing: Float32, near: Float32) -> Bool:
    """Whether a value is not the missing one (`vario_near`); a NaN is kept, for the finite check to refuse."""
    return pk_is_nan(v) or not (pk_abs(pk_s(v, missing)) <= near)


@always_inline
def normal_takes(v: Float32, trend: Float32) -> Bool:
    """Whether a value less the trend is above 0."""
    var x = pk_s(v, trend)
    return not pk_is_nan(x) and x > Float32(0)


@always_inline
def normal_word[FORM: Int](v: Float32, trend: Float32) -> Float32:
    """A value less the trend, through the normalizer's NORMAL_* form."""
    var x = pk_s(v, trend)
    comptime if FORM == NORMAL_LOG:
        return pk_log(x)
    elif FORM == NORMAL_LESS_ONE:
        return pk_s(x, Float32(1))
    elif FORM == NORMAL_EXPM1:
        return special_expm1(x)
    else:
        return x


def normal_form(kind: Int) -> Int:
    """The NORMAL_* form of a VARIO_* normalizer (0: none), at its parameters' defaults."""
    if kind == VARIO_LOG_NORMAL:
        return NORMAL_LOG
    if kind == VARIO_BOX_COX or kind == VARIO_BOX_COX_SHIFT:
        return NORMAL_LESS_ONE
    return NORMAL_EXPM1 if kind == VARIO_MANLY else NORMAL_AS_IS


def normal_positive(kind: Int) -> Bool:
    """Whether a normalizer takes values above 0 only."""
    return kind == VARIO_LOG_NORMAL or kind == VARIO_BOX_COX or kind == VARIO_BOX_COX_SHIFT


def normal_refused(who: String) raises:
    """The refusal of a field with a value a `normal_positive` normalizer does not take."""
    raise Error("ValueError: " + who + ": this normalizer takes values above 0, and the field less its trend holds one that is not")


def vario_sample_stream(seed: Int) -> RandStream:
    """The stream a sample of the points is drawn from."""
    var stream = rs_stream(UInt64(seed), _SAMPLE)
    return stream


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
            pos[f * count + i] = axes[f * n + mesh_place(i, n, stride)]
    return pos^


def vario_unmasked(mask: Int, count: Int) -> Int:
    """How many of `count` points the mask at address `mask` keeps (0: no mask)."""
    if mask == 0:
        return count
    var words = _F32P(unsafe_from_address=mask)
    var kept = 0
    for i in range(count):  # admission: the mask
        kept += 1 if mask_keeps(words[unsafe_offset=i]) else 0
    return kept


def vario_kept(mask: Int, count: Int, size: Int, seed: Int) -> List[Int]:
    """The places of the points a call reads, ascending: those the mask keeps, and of these `size` drawn (below 0: all)."""
    var kept = List[Int](capacity=count)
    for i in range(count):  # PACK: the mask
        if mask == 0 or mask_keeps(_F32P(unsafe_from_address=mask)[unsafe_offset=i]):
            kept.append(i)
    var left = len(kept)
    if size < 0 or size >= left:
        return kept^
    var drawn = List[Bool](length=left, fill=False)
    var stream = vario_sample_stream(seed)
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
        var words = sphere_words(pos[i], pos[n + i])
        xyz[i] = words[0]
        xyz[n + i] = words[1]
        xyz[2 * n + i] = words[2]
    return xyz^


def vario_chords(angles: List[Float32], by: Float32) -> List[Float32]:
    """Bin edges given as great circle angles, which `by` turns into radians, as chords (module note)."""
    var chords = List[Float32](capacity=len(angles))
    for k in range(len(angles)):  # small-loop(the bins' edges)
        chords.append(chord_of(edge_scaled(angles[k], by)))
    return chords^


def vario_angle(chord: Float32) -> Float32:
    """The great circle angle of a chord of at most 2 / sqrt 3, a third of the unit sphere's box: 2 asin(chord / 2), by Newton's steps."""
    var x = pk_m(Float32(0.5), chord)
    var t = x
    for _ in range(6):  # small-loop(Newton's steps: the error squares in each)
        t = pk_s(t, pk_q(pk_s(identical_sin(t), x), identical_cos(t)))
    return pk_m(Float32(2), t)


def vario_near(no_data: Float64) -> Float32:
    """How far from `no_data` a value still counts as it: numpy.isclose's 1e-8 + 1e-5 |no_data|. Of one beyond float32, which no value of
    the field is near: 0."""
    if not pk_finite(Float32(no_data)):
        return Float32(0)
    return Float32(1.0e-8 + 1.0e-5 * abs(no_data))


def vario_present(field: List[Float32], count: Int, no_data: Float64) -> List[Int]:
    """The places whose value is not `no_data`, as numpy.isclose says it."""
    var near = vario_near(no_data)
    var missing = Float32(no_data)
    var places = List[Int](capacity=count)
    for i in range(count):  # PACK: the field of a call that names its missing value
        if is_present(field[i], missing, near):
            places.append(i)
    return places^


def _normalized[FORM: Int](mut field: List[Float32], count: Int, trend: Float32, positive: Bool, who: String) raises:
    for i in range(count):  # PACK: the field of a call with a trend or a normalizer
        if positive and not normal_takes(field[i], trend):
            normal_refused(who)
        field[i] = normal_word[FORM](field[i], trend)


def vario_normalized(mut field: List[Float32], count: Int, trend: Float64, kind: Int, who: String) raises:
    """The field less its trend, through the normalizer `kind` (0: none), in place."""
    var form = normal_form(kind)
    var positive = normal_positive(kind)
    var level = Float32(trend)
    if form == NORMAL_LOG:
        _normalized[NORMAL_LOG](field, count, level, positive, who)
    elif form == NORMAL_LESS_ONE:
        _normalized[NORMAL_LESS_ONE](field, count, level, positive, who)
    elif form == NORMAL_EXPM1:
        _normalized[NORMAL_EXPM1](field, count, level, positive, who)
    else:
        _normalized[NORMAL_AS_IS](field, count, level, positive, who)
