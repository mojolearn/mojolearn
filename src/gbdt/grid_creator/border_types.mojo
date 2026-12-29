# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The six non-default numeric border types on the device, one definition for
the device and the host column (cpu-gpu-cleanup w2-trees, 2026-10-02).

WHAT MOVED. `train._quantize_training_columns` built the Median, Uniform,
UniformAndQuantiles, MaxLogSum, MinEntropy and GreedyMinEntropy grids on
the host: a serial `TRandom` subsample, a host-thread gather (`_draw_task`)
and `select_borders` per column on host threads (`_dp_task`). They now ride
GreedyLogSum's device pipeline (`gls_borders.mojo`: the Feistel subsample,
the flushed twiddled keys, the segmented sort, `ComputeNanMode`) and differ
only in the per-column search, which runs here, one GPU thread per column
of a chunk, on the sorted keys:

  * Median / Uniform / UniformAndQuantiles: `simple_column`, their
    `GenerateMedianBorders`, `RegularBorder` and uniform values
    (`binarization.mojo` `_median_borders`, `_regular_border`,
    `_uniform_value`) over the sorted keys, every float32 product pinned and
    the uniform step through `portable_divf` (one correctly rounded
    division on every column);
  * GreedyMinEntropy: `gls_column` itself over a score table of
    `-(w * log(w + 1e-8))` (`TGreedyBinarizer<MinEntropy>` is
    `TGreedyBinarizer<MaxSumLog>` with the other penalty, the same heap);
  * MaxLogSum / MinEntropy: `exact_column`, `_exact_best_split`'s E_RLM2
    dynamic program statement for statement, every double operation in soft
    binary64 (`core/soft_f64.mojo`; the Apple GPU has no float64) and the
    penalty read from a table (`border_table_entry`): the DP's penalty
    arguments are differences of integer count sums, so `Penalty(w)` for
    `w` in `[0, sample]` is every value it can ask for.

Every result then goes through `finish_borders` (`SetQuantization`: -0.0
written as +0.0, sorted, de-duplicated). The host column (`gbdt/host/gbdt_oracle.mojo`) calls the
same functions on host memory, so the grids agree by construction.

BITS. The subsample is GreedyLogSum's (the old `TRandom` draw and its NaN
seed into the sample are gone), so the six types' grids move once on the
sampled path; the searches themselves are the old host arithmetic
(`portable_log64` is `sf64_log` statement for statement, and IEEE
add/mul/div are what soft binary64 returns).
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from checks.numerics import ftz, pinned_mul_f32, portable_divf
from core.soft_f64 import (
    sf64_add,
    sf64_from_int,
    sf64_gt,
    sf64_lt,
    sf64_mul,
    sf64_neg,
)
from gbdt.grid_creator.binarization import (
    BORDER_TYPE_GREEDY_LOG_SUM,
    BORDER_TYPE_GREEDY_MIN_ENTROPY,
    BORDER_TYPE_MAX_LOG_SUM,
    BORDER_TYPE_MEDIAN,
    BORDER_TYPE_MIN_ENTROPY,
    BORDER_TYPE_UNIFORM,
    BORDER_TYPE_UNIFORM_AND_QUANTILES,
)
from gbdt.grid_creator.gls_borders_cells import (
    border_key,
    gls_column,
    gls_log_table_entry,
    key_value,
)

from gbdt.grid_creator.border_types_cells import (
    BT_EPS12,
    border_table_entry,
    finish_borders,
    _lower_bound,
    _regular_border,
    _median_borders,
    _uniform_value,
    simple_column,
    _dp_add,
    _dp_lt,
    _pen,
    exact_column,
    _thresholds_to_borders,
    border_type_column,
    exact_i32_words,
)


def border_table_kernel(tab: MutPointer[UInt64, MutAnyOrigin], n: Int32, border_type: Int32):
    """One thread per entry, grid-stride."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while i < Int(n):
        tab[unsafe_offset=i] = border_table_entry(i, Int(border_type))
        i += stride


#: the runs of positions `one_border_best_kernel` searches, one thread each
comptime ONE_BORDER_SLOTS = 4096


def one_border_best_kernel(
    keys: MutPointer[UInt32, MutAnyOrigin], n: Int32, tab: MutPointer[UInt64, MutAnyOrigin],
    cost: MutPointer[UInt64, MutAnyOrigin], place: MutPointer[Int32, MutAnyOrigin],
):
    """`exact_column` at a budget of ONE border over one column, split over the
    column's positions (audit w1090da: a target's grid is this case, and its
    column cannot be split over columns). With two bins the dynamic program has
    no layer: it is the first least of `Penalty(left count) + Penalty(right
    count)` over the places where the sorted value changes, and the left count
    at such a place is its position plus one. Thread `t` leaves its run's least
    cost and the first position that has it, -1 where no value changes."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= ONE_BORDER_SLOTS:
        return
    var rows = Int(n)
    var run = (rows + ONE_BORDER_SLOTS - 1) // ONE_BORDER_SLOTS
    var i = t * run
    var stop = min(rows - 1, i + run)
    var least = UInt64(0)
    var found = Int32(-1)
    while i < stop:
        if key_value(keys[unsafe_offset=i]) != key_value(keys[unsafe_offset=i + 1]):
            var here = _dp_add(tab[unsafe_offset=i + 1], tab[unsafe_offset=rows - i - 1])
            if found < 0 or _dp_lt(here, least):
                least = here
                found = Int32(i)
        i += 1
    cost[unsafe_offset=t] = least
    place[unsafe_offset=t] = found


def one_border_pick_kernel(
    keys: MutPointer[UInt32, MutAnyOrigin], cost: MutPointer[UInt64, MutAnyOrigin],
    place: MutPointer[Int32, MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
):
    """One thread over the runs in order (`exact_column`'s last match: the first
    least cost wins), then its midpoint and `finish_borders`."""
    if Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x) != 0:
        return
    var least = UInt64(0)
    var found = -1
    for t in range(ONE_BORDER_SLOTS):
        var at = Int(place[unsafe_offset=t])
        if at < 0:
            continue
        var here = cost[unsafe_offset=t]
        if found < 0 or _dp_lt(here, least):
            least = here
            found = at
    if found < 0:
        counts[unsafe_offset=0] = Int32(0)
        return
    var below = key_value(keys[unsafe_offset=found])
    var above = key_value(keys[unsafe_offset=found + 1])
    dst[unsafe_offset=0] = ftz(pinned_mul_f32(ftz(below + above), Float32(0.5)))
    counts[unsafe_offset=0] = Int32(finish_borders(dst, 1))


def border_types_columns_kernel(
    border_type: Int32,
    keys: MutPointer[UInt32, MutAnyOrigin],
    sn: Int32,
    n_cols: Int32,
    valid: MutPointer[Int32, MutAnyOrigin],
    budget: MutPointer[Int32, MutAnyOrigin],
    tab: MutPointer[UInt64, MutAnyOrigin],
    h_start: MutPointer[Int32, MutAnyOrigin],
    h_end: MutPointer[Int32, MutAnyOrigin],
    h_split: MutPointer[Int32, MutAnyOrigin],
    h_score: MutPointer[UInt64, MutAnyOrigin],
    heap_cap: Int32,
    f64s: MutPointer[UInt64, MutAnyOrigin],
    f64_stride: Int64,
    i32s: MutPointer[Int32, MutAnyOrigin],
    i32_stride: Int64,
    uniq: MutPointer[Float32, MutAnyOrigin],
    uniq_stride: Int64,
    dst: MutPointer[Float32, MutAnyOrigin],
    out_cap: Int32,
    counts: MutPointer[Int32, MutAnyOrigin],
):
    """One thread per column of the chunk: `border_type_column` over its
    sorted keys' first `valid[c]` entries with `budget[c]` borders. A
    scratch plane the type does not read may be one word (stride 0)."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= Int(n_cols):
        return
    var hc = Int(heap_cap)
    counts[unsafe_offset=c] = Int32(
        border_type_column(
            Int(border_type), keys.unsafe_offset(c * Int(sn)), Int(valid[unsafe_offset=c]), Int(budget[unsafe_offset=c]), tab,
            h_start.unsafe_offset(c * hc), h_end.unsafe_offset(c * hc), h_split.unsafe_offset(c * hc), h_score.unsafe_offset(c * hc),
            f64s.unsafe_offset(c * Int(f64_stride)), i32s.unsafe_offset(c * Int(i32_stride)),
            uniq.unsafe_offset(c * Int(uniq_stride)), dst.unsafe_offset(c * Int(out_cap)),
        )
    )
