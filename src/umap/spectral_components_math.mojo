# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic of UMAP's multi-component spectral initialization, written
once (AGENTS.md "One body per operation") for the device kernels in
`umap/spectral_init.mojo` and the host column in
`umap/host/spectral_components_host.mojo` (lane sc-ann-1-spectral,
2026-11-27).

WHAT IT RESTATES. umap-learn's `spectral_layout` (`umap/spectral.py`) finds
the connected components of the fuzzy graph first. One component: the
spectral embedding of the whole graph. More than one:
`multi_component_layout` places every component around a meta-embedded
centroid: `n_components <= 2 dim` puts the centroids on `+-e_i`; more
components take `component_layout`, which without the data (our entry
receives only the graph) is a uniform draw in `[0, 10)` per coordinate.
`data_range` is half the smallest positive distance from a centroid to the
others. A component of fewer than `2 dim` points, or of at most `dim + 1`,
is a uniform draw in `[-data_range, data_range)` around its centroid; a
larger one gets its own spectral embedding scaled to `data_range` by its
largest magnitude and shifted to its centroid. When an eigen solve fails
(it raises, or it stops at its bound above umap-learn's own eigsh
tolerance), that component falls back to the uniform draw and the fallback
is counted in `SpectralInitReport` (umap-learn warns "spectral
initialisation failed ... Falling back to random initialisation").

THE BITS. Every float here is formed by `identical_mul` /
`identical_mul_add` / `identical_div` / `identical_sqrt` with `ftz`, every
draw is an integer hash of (seed, stream, index, coordinate), and the
largest magnitude is an integer maximum of magnitude bits: the same words on
every vendor and on the host, in any thread order.
"""

from std.memory import bitcast

from std.sys.compile import is_defined

from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt
from core.spectral_init_notice import umap_init_fallback_words
from x_decomp.cells import rand_cell  # the one seeded normal draw of the starts


comptime SC_SABOTAGE_SOLVE = is_defined["MOJOLEARN_UMAP_SPECTRAL_SABOTAGE_SOLVE"]()
"""NEGATIVE CONTROL (checks only): every eigen solve of the UMAP init is
treated as failed after it ran, on both columns, so the stated fallback is
exercised (`umap/checks/spectral_components_check.mojo`)."""


comptime SC_MAX_RESTARTS = 1000
"""The bound on one spectral solve's Lanczos thick restarts (UMAP init
only). cuVS's `max_iterations = 10 n` allows about `10 n / (ncv - k)`
restarts (590k at a million rows, each `ncv - k` matvecs). An initialization
is a starting point the optimizer moves; the bound caps its cost at
`SC_MAX_RESTARTS (ncv - k)` matvecs over the graph's edges, a cost linear
in the edges, whatever the row count. A solve stopped there is accepted
when its residual meets `SC_ACCEPT_RESIDUAL`, otherwise it falls back."""

comptime SC_ACCEPT_RESIDUAL = Float32(1e-4)
"""umap-learn's own eigsh tolerance (`tol=1e-4`). A solve that stops at
`SC_MAX_RESTARTS` with `||beta_k||` above this is a failed solve."""

comptime SC_STREAM_LAYOUT = UInt32(0x5C1A0001)
"""Hash stream of the uniform layout draws (one per vertex and coordinate)."""

comptime SC_STREAM_META = UInt32(0x5C1A0002)
"""Hash stream of the meta-embedding draws (one per component and coordinate)."""


@always_inline
def sc_mix32(x: UInt32) -> UInt32:
    """A 32-bit integer finalizer (xor-shift multiply). Wrapping integer
    arithmetic only: exact on every vendor."""
    var h = x
    h ^= h >> UInt32(16)
    h = h * UInt32(0x7FEB352D)
    h ^= h >> UInt32(15)
    h = h * UInt32(0x846CA68B)
    h ^= h >> UInt32(16)
    return h


@always_inline
def sc_hash(seed_lo: UInt32, seed_hi: UInt32, stream: UInt32, a: UInt32, b: UInt32) -> UInt32:
    """The draw word for item `a`, coordinate `b` of `stream` under the seed."""
    var h = sc_mix32(seed_lo ^ sc_mix32(seed_hi ^ stream))
    h = sc_mix32(h ^ a)
    return sc_mix32(h ^ (b * UInt32(0x9E3779B9) + UInt32(0x632BE5AB)))


@always_inline
def sc_seed_lo(seed: UInt64) -> UInt32:
    return (seed & UInt64(0xFFFFFFFF)).cast[DType.uint32]()


@always_inline
def sc_seed_hi(seed: UInt64) -> UInt32:
    return (seed >> UInt64(32)).cast[DType.uint32]()


@always_inline
def sc_unit_pm1(h: UInt32) -> Float32:
    """`[-1, 1)` from the top 24 bits: `(m - 2^23) 2^-23`, exact."""
    var m = (h >> UInt32(8)).cast[DType.int32]() - Int32(8388608)
    return m.cast[DType.float32]() * Float32(1.1920928955078125e-07)


@always_inline
def sc_unit_01(h: UInt32) -> Float32:
    """`[0, 1)` from the top 24 bits: `m 2^-24`, exact."""
    var m = (h >> UInt32(8)).cast[DType.int32]()
    return m.cast[DType.float32]() * Float32(5.9604644775390625e-08)


@always_inline
def sc_component_solved(size: Int, dim: Int) -> Bool:
    """umap-learn's rule: a component of fewer than `2 dim` points or of at
    most `dim + 1` takes the uniform draw; the rest get an eigen solve."""
    return size >= 2 * dim and size > dim + 1


@always_inline
def sc_accept(converged: Bool, residual: Float32) -> Bool:
    """A solve is used when it converged at its tolerance or stopped at its
    restart bound within umap-learn's tolerance (a NaN residual fails)."""
    return converged or residual <= SC_ACCEPT_RESIDUAL


@always_inline
def sc_meta_coord(c: Int, d: Int, n_comp: Int, dim: Int, seed_lo: UInt32, seed_hi: UInt32) -> Float32:
    """Coordinate `d` of component `c`'s centroid (`multi_component_layout`:
    `+-e_i` for at most `2 dim` components, else the data-free
    `component_layout`'s uniform `[0, 10)`)."""
    if n_comp <= 2 * dim:
        var half = (n_comp + 1) // 2
        if c < half:
            return Float32(1.0) if d == c else Float32(0.0)
        return Float32(-1.0) if d == c - half else Float32(0.0)
    var u = sc_unit_01(sc_hash(seed_lo, seed_hi, SC_STREAM_META, UInt32(c), UInt32(d)))
    return ftz(identical_mul(u, Float32(10.0)))


@always_inline
def sc_data_range(min_sq: Float32) -> Float32:
    """Half the smallest positive centroid distance; `1` when no other
    centroid is at a positive distance (umap-learn's `min()` of an empty set
    raises there)."""
    if not (min_sq > Float32(0.0)):
        return Float32(1.0)
    return ftz(identical_mul(identical_sqrt(min_sq), Float32(0.5)))


@always_inline
def sc_random_cell(h: UInt32, scale: Float32, center: Float32) -> Float32:
    """A uniform draw in `[center - scale, center + scale)`."""
    return ftz(identical_mul_add(scale, sc_unit_pm1(h), center))


@always_inline
def sc_expansion(data_range: Float32, peak: Float32) -> Float32:
    """`data_range / max |component embedding|`."""
    return identical_div(data_range, peak)


@always_inline
def sc_spectral_cell(v: Float32, expansion: Float32, center: Float32) -> Float32:
    """A component's eigenvector entry scaled to `data_range` and centred."""
    return ftz(identical_mul_add(v, expansion, center))


@always_inline
def sc_mag_bits(v: Float32) -> Int32:
    """The magnitude bits of `v` (non-negative floats order as their bits,
    so an integer maximum is the largest magnitude, order-free)."""
    return (bitcast[DType.uint32](v) & UInt32(0x7FFFFFFF)).cast[DType.int32]()


@always_inline
def sc_nonfinite(v: Float32) -> Bool:
    return ((bitcast[DType.uint32](v) >> UInt32(23)) & UInt32(0xFF)) == UInt32(0xFF)


# ---- THE START'S LAST STEPS (umap-learn's `noisy_scale_coords`, then the box of `simplicial_set_embedding`): a solved
# column, signed and scaled to magnitude 10, takes N(0, 1e-4) noise, so that rows the solve made equal are laid out
# apart, and is then laid into [0, 10] by its least and greatest value. umap-learn scales by the largest coordinate of
# the whole start and not of each column: after the box the two differ by the noise's size alone. Our draws are the
# seeded normal stream every start draws from (x_decomp/cells.mojo `rand_cell`; umap/mani_umap_init_run.mojo holds the
# stream numbers of the other starts), cell i of the row-major start its counter.
comptime SC_STREAM_NOISE = UInt32(92)
"""The spectral start's stream of `rand_cell` (90 'random', 91 'pca', 93 an array with equal rows)."""

comptime SC_NOISE = Float32(1.0e-4)
"""The noise's standard deviation beside a column of magnitude 10 (umap-learn's)."""

comptime SC_SPAN_BIAS = Int32(0x42000000)
"""The bits of 32.0, above every magnitude a noised cell has (10 and at most 5.8 standard deviations): with it both
ends of a column's span are positive words that only grow, so one zeroed block and integer maxima hold them."""


@always_inline
def sc_noise(i: Int, seed_lo: UInt32) -> Float32:
    """The standard normal draw of the start's cell i."""
    return rand_cell(i, seed_lo, SC_STREAM_NOISE, 1)


@always_inline
def sc_noised(v: Float32, scale: Float32, i: Int, seed_lo: UInt32) -> Float32:
    """The start's cell i: the solve's v times its column's signed scale, plus the noise."""
    return ftz(identical_mul_add(SC_NOISE, sc_noise(i, seed_lo), ftz(identical_mul(v, scale))))


@always_inline
def sc_order(v: Float32) -> Int32:
    """An Int32 in the order of the float: the word itself from 0 up, its magnitude bits inverted below."""
    var bits = bitcast[DType.int32](v)
    return bits ^ ((bits >> Int32(31)) & Int32(0x7FFFFFFF))


@always_inline
def sc_low_word(v: Float32) -> Int32:
    """A word whose maximum over a column names its least value (`sc_low`)."""
    return SC_SPAN_BIAS - sc_order(v)


@always_inline
def sc_high_word(v: Float32) -> Int32:
    """A word whose maximum over a column names its greatest value (`sc_high`)."""
    return SC_SPAN_BIAS + sc_order(v)


@always_inline
def _sc_ordered(word: Int32) -> Float32:
    """The float of an `sc_order` word (the inversion is its own inverse)."""
    return bitcast[DType.float32](word ^ ((word >> Int32(31)) & Int32(0x7FFFFFFF)))


@always_inline
def sc_low(word: Int32) -> Float32:
    return _sc_ordered(SC_SPAN_BIAS - word)


@always_inline
def sc_high(word: Int32) -> Float32:
    return _sc_ordered(word - SC_SPAN_BIAS)


@always_inline
def sc_boxed(v: Float32, low: Float32, high: Float32) -> Float32:
    """10 (v - low) / (high - low), 0 in a column of one value (umap/mani_umap_init_run.mojo `umap_boxed_run`, the
    other starts' box, over the matrix kit)."""
    var span = ftz(high - low)
    if not (span > Float32(0.0)):
        return Float32(0.0)
    return ftz(identical_div(ftz(identical_mul(Float32(10.0), ftz(v - low))), span))


@fieldwise_init
struct SpectralInitReport(Movable):
    """What a UMAP spectral initialization did: the row-major embedding
    (canonically signed, each column in [0, 10]) and how it was formed.
    `n_fallback > 0` means at least one eigen solve failed and its rows are
    the uniform draw; `message` then names them, for the caller to raise as
    a warning."""

    var embedding: List[Float32]
    var n_graph_components: Int
    var n_solved: Int
    var n_random_small: Int
    var n_fallback: Int
    var max_restarts_taken: Int
    var message: String


def sc_fallback_message(n_fallback: Int, n_graph_components: Int) -> String:
    """umap-learn's warning text, with the count (umap/spectral_init_notice.mojo: the one text, the door's too)."""
    return umap_init_fallback_words(n_fallback, n_graph_components)
