# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP fit and transform numerics through the UMAP operations table.

Ported from `python/mojolearn/tests/test_umap_surface.py`
(`test_public_layout`, `test_three_dimensions`,
`test_multidimensional_parameter_profiles`, `test_optimizer_controls`) and
`test_umap_transform.py` (`test_unseen_repeat_and_readonly_conversion`
without the float64/read-only conversion, `test_three_dimensions_and_single_query`,
`test_optimizer_controls_and_fitted_parameter_guard` without the guard). The
calls are the ones the public door makes (`bindings/mani_umap_native_door.mojo`):
`umap_fit_call` for default extras with a spectral start (the explicit rates
only when they differ from [1.0, 1.0, 5]), and `umap_transform_call` with the
legacy tail for default rates, the rates tail otherwise. The words are the
public parameters as `umap_parameters_fields` packs them (euclidean is
extras (-1, 2.0, 0.0, 0.0)).

Inputs and options are the originals; the layout pins of the older version are
replaced by version-free properties (see `nearest_kept`); the pixi tasks build
with `MOJOLEARN_NUMERIC_IDENTICAL=1`, so the repeat checks are unconditional here. The public storage, dtype,
input conversion, snapshot, training-shortcut and refit-guard checks stay in
Python.
"""
from std.memory import bitcast
from std.math import isfinite
from core.native_descriptor_abi import NativeDescriptorCall
from umap.neighbors_entry_table_umap import (
    UmapConfigWords,
    umap_fit_call,
    umap_transform_call,
    UMAP_TAIL_LEGACY,
    UMAP_TAIL_RATES,
)
from umap.ops_entry_host import umap_ops_host_v1
from umap.ops_entry_device import umap_ops_device_v1
from std.sys.compile import is_defined
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require


# The column this binary was built for (`-D MOJOLEARN_COLUMN_CPU=1` builds the host column).


comptime UMAP_SURFACE_FIXTURES = 9
comptime _SENTINEL: Float32 = -12345.0


def _f(values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr())


# The layout pins (LAYOUT_BITS, BROADER_LAYOUT_BITS of test_umap_surface.py) were words of an OLDER version's layout;
# AGENTS.md "Identity and bits": nothing is compared with an older version's bits (audit-o1, 2026-12-05: at
# 17abe8ac9f 15 of 16 and 46 of 48 words had moved by a few ulps). They are replaced by version-free properties that
# a real defect still fails: the extent, finiteness, two fits with one seed giving the same words, and the local
# neighbourhoods the reference documents UMAP to keep (umap-learn: n_neighbors balances local structure), at
# bounds with their numerical reason below. Cross-vendor sameness is the release's one verification.


def _dist2(p: List[Float32], i: Int, j: Int, dim: Int) -> Float64:
    var s = Float64(0)
    for c in range(dim):
        var e = Float64(p[i * dim + c]) - Float64(p[j * dim + c])
        s += e * e
    return s


def _order(p: List[Float32], i: Int, n: Int, dim: Int) -> List[Int]:
    """The other points by ascending distance from point i (ties to the lower index)."""
    var o = List[Int]()
    for j in range(n):
        if j != i:
            o.append(j)
    for a in range(1, len(o)):  # insertion sort: n is at most 16
        var v = o[a]
        var b = a - 1
        while b >= 0 and (_dist2(p, i, o[b], dim) > _dist2(p, i, v, dim)
                          or (_dist2(p, i, o[b], dim) == _dist2(p, i, v, dim) and o[b] > v)):
            o[b + 1] = o[b]
            b -= 1
        o[b + 1] = v
    return o^


def nearest_kept(x: List[Float32], d: Int, layout: List[Float32], m: Int, n: Int, k: Int) -> Int:
    """How many points' nearest neighbour in the layout is among their k nearest in the input."""
    var kept = 0
    for i in range(n):
        var near = _order(layout, i, n, m)[0]
        var inside = _order(x, i, n, d)
        for r in range(k):
            if inside[r] == near:
                kept += 1
    return kept


def trustworthiness(x: List[Float32], d: Int, layout: List[Float32], m: Int, n: Int, k: Int) -> Float64:
    """scikit-learn's sklearn.manifold.trustworthiness (euclidean): 1 - 2 / (n k (2n - 3k - 1)) times the sum, over
    each point's k nearest in the layout, of max(0, input rank - k)."""
    var penalty = 0
    for i in range(n):
        var inside = _order(x, i, n, d)
        var near = _order(layout, i, n, m)
        for r in range(k):
            for q in range(n - 1):
                if inside[q] == near[r]:
                    penalty += max(0, q + 1 - k)
    return 1.0 - 2.0 / Float64(n * k * (2 * n - 3 * k - 1)) * Float64(penalty)


def surface_x() -> List[Float32]:
    var x: List[Float32] = [0.0, 1.0, 2.2, 4.0, 6.5, 10.0, 14.5, 20.0]
    return x^


def config(n_neighbors: Int, components: Int, epochs: Int, seed: Int, min_dist: Float64 = 0.1,
           spread: Float64 = 1.0, mix: Float64 = 1.0, rate: Float64 = 1.0, repulsion: Float64 = 1.0,
           negatives: Int = 5) -> UmapConfigWords:
    return UmapConfigWords(n_neighbors, components, epochs, min_dist, spread, mix, 1.0, seed, rate,
        repulsion, negatives, -1, 2.0, 0.0, 0.0)


def fit(entry: NativeDescriptorCall, x: List[Float32], n: Int, d: Int, cfg: UmapConfigWords) raises -> List[Float32]:
    var embedding = List[Float32](length=n * cfg.n_components, fill=_SENTINEL)
    var columns = umap_fit_call(entry, _f(x), _f(embedding), n, d, cfg, not cfg.legacy_rates())
    require(columns == cfg.n_components, "UMAP fit column count")
    _ = x
    return embedding^


def transform(entry: NativeDescriptorCall, x: List[Float32], fitted: List[Float32], queries: List[Float32],
              n: Int, nq: Int, d: Int, cfg: UmapConfigWords) raises -> List[Float32]:
    var dst = List[Float32](length=nq * cfg.n_components, fill=_SENTINEL)
    var tail = UMAP_TAIL_LEGACY if cfg.legacy_rates() else UMAP_TAIL_RATES
    var columns = umap_transform_call(entry, _f(x), _f(fitted), _f(queries), _f(dst), n, nq, d, cfg, tail)
    require(columns == cfg.n_components, "UMAP transform column count")
    _ = x
    _ = fitted
    _ = queries
    return dst^


def finite(values: List[Float32], what: String) raises:
    var bad = 0
    for v in values:
        bad += Int(v == _SENTINEL or not isfinite(v))
    require(bad == 0, what + ": " + String(bad) + " values unwritten or not finite")


def _words_text(layout: List[Float32], count: Int) -> String:
    """The first `count` words as hex, for regenerating a pin from the current column's run."""
    var t = String("")
    for i in range(count):
        t += hex(Int(bitcast[DType.uint32](layout[i]))) + ("" if i == count - 1 else ", ")
    return t


def same_bits(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i].to_bits() != b[i].to_bits():
            return False
    return True


def case_public_layout(entry: NativeDescriptorCall) raises:
    var x = surface_x()
    var cfg = config(3, 2, 4, 19)
    var layout = fit(entry, x, 8, 1, cfg)
    require(len(layout) == 16, "public layout: (8, 2) layout")
    finite(layout, "public layout")
    # Neighbourhoods kept: each point's nearest layout neighbour among its n_neighbors = 3 nearest inputs for at
    # least 6 of the 8 points. The last pinned layout kept 7 of 8 (and 17abe8ac9f's, a few ulps from it, the same);
    # a layout blind to the k-NN graph keeps each with chance 3 / 7, about 3.4 of 8, and 6 or more with chance
    # under 5 %.
    var kept = nearest_kept(x, 1, layout, 2, 8, 3)
    require(kept >= 6, "public layout: " + String(kept) + " of 8 points keep their nearest neighbour among the 3 "
            + "nearest inputs (at least 6); words: " + _words_text(layout, 16))
    var again = fit(entry, x, 8, 1, cfg)
    require(same_bits(layout, again), "public layout: a second fit moved the bits")
    _ = x^


def case_three_dimensions(entry: NativeDescriptorCall) raises:
    var x = List[Float32](length=12, fill=0)
    for i in range(12):
        x[i] = Float32((i + 1) * (i + 1))
    var layout = fit(entry, x, 12, 1, config(3, 3, 4, 19))
    require(len(layout) == 36, "three dimensions: (12, 3) layout")
    finite(layout, "three dimensions")
    _ = x^


def case_profile(entry: NativeDescriptorCall, profile: Int) raises:
    # Exact dyadic inputs: columns i/8, ((7i) % 17)/8, ((i*i + 3) % 19)/8.
    var x = List[Float32](length=48, fill=0)
    for i in range(16):
        x[i * 3] = Float32(i) / 8.0
        x[i * 3 + 1] = Float32((i * 7) % 17) / 8.0
        x[i * 3 + 2] = Float32((i * i + 3) % 19) / 8.0
    var cfg: UmapConfigWords
    if profile == 0:
        cfg = config(4, 2, 12, 0, min_dist=0.0, spread=1.0, mix=1.0)
    elif profile == 1:
        cfg = config(5, 3, 12, 7, min_dist=0.25, spread=1.5, mix=0.5)
    else:
        cfg = config(6, 2, 12, 31, min_dist=0.5, spread=2.0, mix=0.75)
    var tag = "profile " + String(profile)
    var layout = fit(entry, x, 16, 3, cfg)
    require(len(layout) == 16 * cfg.n_components, tag + ": layout extent")
    finite(layout, tag)
    var low = layout[0]
    var high = layout[0]
    for v in layout:
        low = min(low, v)
        high = max(high, v)
    require(high - low > 0.0, tag + ": the layout spans a positive range")
    if cfg.n_components == 3:
        # Trustworthiness at k = n_neighbors = 5 at least 0.75: the last pinned layout of this profile scored 0.902
        # (0.932 at k = 3); a layout blind to the graph scores about 0.5 on 16 points (the penalty of a random
        # neighbour is its mean excess rank), so 0.75 fails it with a margin either side.
        var trust = trustworthiness(x, 3, layout, 3, 16, 5)
        require(trust >= 0.75, tag + ": trustworthiness at k 5 is " + String(trust) + " (at least 0.75); words: "
                + _words_text(layout, 48))
    var again = fit(entry, x, 16, 3, cfg)
    require(same_bits(layout, again), tag + ": a second fit moved the bits")
    _ = x^


def case_optimizer_controls(entry: NativeDescriptorCall) raises:
    var x = surface_x()
    var cfg = config(3, 2, 4, 19)
    var baseline = fit(entry, x, 8, 1, cfg)
    # The explicit default rates (the extended word layout) equal the legacy one.
    var explicit = List[Float32](length=16, fill=_SENTINEL)
    _ = umap_fit_call(entry, _f(x), _f(explicit), 8, 1, cfg, True)
    require(same_bits(baseline, explicit), "optimizer controls: explicit default rates moved the layout")
    for control in range(3):
        var changed = config(3, 2, 4, 19, rate=0.5 if control == 0 else 1.0,
            repulsion=2.0 if control == 1 else 1.0, negatives=0 if control == 2 else 5)
        var tag = "optimizer control " + String(control)
        var layout = fit(entry, x, 8, 1, changed)
        finite(layout, tag)
        require(not same_bits(layout, baseline), tag + ": the control did not change the layout")
        var again = fit(entry, x, 8, 1, changed)
        require(same_bits(layout, again), tag + ": a second fit moved the bits")
    _ = x^
    _ = explicit^


def case_transform_unseen(entry: NativeDescriptorCall) raises:
    var x = surface_x()
    var cfg = config(3, 2, 12, 19)
    var fitted = fit(entry, x, 8, 1, cfg)
    var saved = fitted.copy()
    var queries: List[Float32] = [0.5, 3.0, 17.0]
    var first = transform(entry, x, fitted, queries, 8, 3, 1, cfg)
    var second = transform(entry, x, fitted, queries, 8, 3, 1, cfg)
    finite(first, "unseen transform")
    require(same_bits(first, second), "unseen transform: a repeated transform moved the bits")
    require(same_bits(fitted, saved), "unseen transform: the transform wrote the fitted embedding")
    require(abs(first[0] - first[4]) > 0 or abs(first[1] - first[5]) > 0,
        "unseen transform: the first and last queries land on the same point")
    _ = x^
    _ = queries^


def case_transform_three_dimensions(entry: NativeDescriptorCall) raises:
    var x = List[Float32](length=12, fill=0)
    for i in range(12):
        x[i] = Float32(i)
    var cfg = config(3, 3, 12, 19)
    var fitted = fit(entry, x, 12, 1, cfg)
    var query: List[Float32] = [2.5]
    var result = transform(entry, x, fitted, query, 12, 1, 1, cfg)
    require(len(result) == 3, "three-dimensional single query: (1, 3) result")
    finite(result, "three-dimensional single query")
    _ = x^
    _ = query^


def case_transform_controls(entry: NativeDescriptorCall) raises:
    var x = surface_x()
    var queries: List[Float32] = [0.5, 3.0, 17.0]
    for control in range(3):
        var cfg = config(3, 2, 12, 19, rate=0.5 if control == 0 else 1.0,
            repulsion=2.0 if control == 1 else 1.0, negatives=0 if control == 2 else 5)
        var tag = "transform control " + String(control)
        var fitted = fit(entry, x, 8, 1, cfg)
        var result = transform(entry, x, fitted, queries, 8, 3, 1, cfg)
        finite(result, tag)
        var again = transform(entry, x, fitted, queries, 8, 3, 1, cfg)
        require(same_bits(result, again), tag + ": a repeated transform moved the bits")
    _ = x^
    _ = queries^


def fixture(entry: NativeDescriptorCall, unit: Int) raises:
    if unit == 0:
        case_public_layout(entry)
    elif unit == 1:
        case_three_dimensions(entry)
    elif unit <= 4:
        case_profile(entry, unit - 2)
    elif unit == 5:
        case_optimizer_controls(entry)
    elif unit == 6:
        case_transform_unseen(entry)
    elif unit == 7:
        case_transform_three_dimensions(entry)
    else:
        case_transform_controls(entry)


# ---- The host column (was neighbors_umap_surface_cpu_suite.mojo) ----
# UMAP fit/transform numerics on the CPU column; independent fixtures run across host workers.
def _host_fixture(unit: Int) raises:
    comptime if CPU_COLUMN_BUILD:
        fixture(umap_ops_host_v1, unit)


# ---- The device column (was neighbors_umap_surface_gpu_suite.mojo) ----
# UMAP fit/transform numerics on the device column.
#
# The entries share the metrics image's device context, so the fixtures submit
# in order (as `umap_ops_gpu_suite.mojo` does); the kernels keep their native
# parallelism.
def _device_fixtures_in_order() raises:
    comptime if not CPU_COLUMN_BUILD:
        var failed = 0
        for unit in range(UMAP_SURFACE_FIXTURES):  # one shared device context: the fixtures in order
            try:
                fixture(umap_ops_device_v1, unit)
            except error:
                failed += 1
                print("FAIL neighbors_umap_surface gpu fixture", unit, String(error))
        if failed:
            raise Error("neighbors_umap_surface GPU failed " + String(failed) + " of " + String(UMAP_SURFACE_FIXTURES) + " fixtures")


def test_fixtures() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("fixture", UMAP_SURFACE_FIXTURES, _host_fixture)
    else:
        _device_fixtures_in_order()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
