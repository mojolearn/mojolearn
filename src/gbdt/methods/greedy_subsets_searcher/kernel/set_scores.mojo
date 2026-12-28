# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DEVICE KERNELS OF THE CATEGORY-SET SPLIT (lane w1070, 2026-12-28): scikit-learn's HistGradientBoosting
`categorical_features` in the bounded search (`kernel/bounded_scores.mojo`; `TSplitConstraints.set_feature`). The rule
and every float statement are `set_split_body.mojo`'s, one body with the host's
`gbdt/host/gbdt_oracle_depthwise.mojo::_set_scan_host`.

Three launches the driver (`greedy_search_helper_depthwise.mojo`) makes, and only for a fit with set columns:

  set_scan_kernel                      one launch a scored round, behind the ordered scan: one 256-thread block a
                                       (scored leaf, set column), a thread a category. It writes the column's best
                                       candidate in that leaf (gain, candidate number), the count of the categories
                                       in the leaf's order and the order itself;
  set_winner_merge_kernel              one launch a scored round, behind the winner fold: one thread a scored leaf
                                       takes its best set column (the lower column on a tie), compares it with the
                                       fold's ordered winner, and when the set wins rewrites the leaf's winner record
                                       and writes the set's words into the leaf's slot of the fit's set plane;
  split_and_make_sequence_sets_kernel  `split_and_make_sequence_kernel` (`kernel/split_points.mojo`) with the set
                                       predicate on a one-hot (set) column, in its place in the split chain.

No launch per category and none per node: the grid of the first is (set columns, scored leaves), at most two leaves a
Lossguide round. Nothing is read back but the set plane, in the round's one wait for the winner records."""
from std.memory import bitcast, stack_allocation
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from checks.numerics import ftz
from gbdt.gpu_data.gpu_structures import CFeature
from gbdt.methods.greedy_subsets_searcher.kernel.bounded_scores import BOUNDED_STATS
from gbdt.methods.greedy_subsets_searcher.kernel.compute_scores import (
    FLOAT32_MAX,
    PART_CONS_WORDS,
    _leafwise_argmax_write,
)
from gbdt.methods.greedy_subsets_searcher.kernel.split_points import (
    SPLIT_BLOCK_SIZE,
    SPLIT_UNROLL,
)
from gbdt.methods.greedy_subsets_searcher.kernel.split_resolve import (
    WINNER_RECORD_WORDS,
    WINNER_STATUS_BIN_OUT_OF_RANGE,
    WINNER_STATUS_DEFINED,
)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import bounded_parent_score
from gbdt.methods.greedy_subsets_searcher.set_split_body import (
    SET_CODES,
    SET_NO_CANDIDATE,
    SET_WORDS,
    set_beats_ordered,
    set_candidate_gain,
    set_category_enters,
    set_category_key,
    set_left_count,
    set_missing_code,
    set_right_count,
    set_route_unseen,
    set_sorts_before,
    set_spare_code,
    set_spare_sum,
    set_support_factor,
)
from gbdt.models.non_symmetric_walk_body import ns_set_goes_right, ns_set_word_index

#: the threads of one scan block: a thread a category code
comptime SET_SCAN_BLOCK = 256
#: the words of one set column's record in the fit's column table: [0] its first histogram cell, [1] its cells, [2] its
#: feature id, [3] its missing word (Int32 bits, `set_split_body.set_missing_code`), [4] the unseen category's code
comptime SET_COL_WORDS = 5
#: the threads of one merge block: a thread a scored leaf
comptime SET_MERGE_BLOCK = 64


@always_inline
def _set_cell[spare: Bool](
    histograms: MutPointer[Float32, MutAnyOrigin], plane_first: Int, c: Int, cells: Int, spare_sum: Float32,
) -> Float32:
    """Code `c`'s sum in one plane of a set column whose cells start at `plane_first`. `spare` (compile time, audit
    w1070a): the fit has a column with a spare code (`set_split_body.set_spare_code`), whose sum is `spare_sum` and
    not a cell; every other fit's instantiation is the one load it was."""
    comptime if spare:
        if c >= cells:
            return spare_sum
    return histograms.unsafe_load(plane_first + c)


def set_scan_kernel[spare: Bool](
    set_cols: MutPointer[UInt32, MutAnyOrigin],
    bin_feature_count_in: Int32,
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    part_id_in: Int32,
    maybe_second_part_id_in: Int32,
    is_root: Int32,
    lambda_l2: Float32,
    rows_bound: Float32,
    support_bound: Float32,
    fixed_scale_ptr: MutPointer[Float32, MutAnyOrigin],
    feature_count_in: Int32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    allowed: MutPointer[UInt8, MutAnyOrigin],
    out_gain: MutPointer[Float32, MutAnyOrigin],
    out_candidate: MutPointer[UInt32, MutAnyOrigin],
    out_count: MutPointer[UInt32, MutAnyOrigin],
    out_order: MutPointer[UInt32, MutAnyOrigin],
):
    """The category-set scan of one (leaf, set column) a block (the module note; grid x the set column, grid y the
    scored leaf, as `compute_optimal_split_bounded_kernel`'s second leaf). Slot `x + y * grid x` of `out_gain` /
    `out_candidate` takes the best candidate's gain and number (the poison record `SET_NO_CANDIDATE` for none: fewer
    than two categories in the order, no candidate with both sides large enough, or a column the leaf's interaction
    groups close), `out_count` the categories in the order, and `out_order[slot * SET_SCAN_BLOCK + place]` the
    category at each place.

    THREE STEPS, a barrier between them. A thread is a category code: (1) it tests whether its category enters and
    forms its key; (2) it counts the categories that sort before its own, which is its place (places are distinct:
    equal keys are ordered by code), and writes its code at that place; (3) thread `i` folds the three sums of the
    prefix of `i + 1` places from zero in place order, then of the suffix of `i + 1` places from the last place
    down, the fold the host makes along its one pass, and keeps the better (the prefix on a tie: it is the
    earlier candidate). The block's argmax is the score kernels' own (`_leafwise_argmax_write`: the larger gain,
    the smaller candidate number on a tie).

    `spare` (compile time, audit w1070a; the driver launches this instantiation only for a fit that has such a
    column): a column of 255 categories and a missing value has a SPARE CODE, the one past its cells
    (`set_split_body.set_spare_code`). Its thread folds the column's cells of each plane from zero in ascending code
    order, takes the leaf's sums less them (`set_spare_sum`) and shares the three words before the first barrier;
    every thread reads them where a candidate holds that code. The other instantiation is the kernel as it was."""
    var this_part_id = Int(part_id_in)
    if Int(block_idx.y) != 0:
        this_part_id = Int(maybe_second_part_id_in)
    var column = Int(block_idx.x)
    var slot = column + Int(block_idx.y) * Int(grid_dim.x)
    var tid = Int(thread_idx.x)

    var col = column * SET_COL_WORDS
    var first = Int(set_cols.unsafe_load(col))
    var cells = Int(set_cols.unsafe_load(col + 1))
    if cells > SET_CODES:
        cells = SET_CODES
    var feature_id = Int(set_cols.unsafe_load(col + 2))

    var bin_feature_count = Int(bin_feature_count_in)
    var leaf_base = this_part_id * BOUNDED_STATS * bin_feature_count
    var rec = this_part_id * PART_CONS_WORDS
    var lower = bitcast[DType.float32](part_cons.unsafe_load(rec))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(rec + 1))
    var allowed_base = Int(part_cons.unsafe_load(rec + 3)) * Int(feature_count_in)
    var open = allowed.unsafe_load(allowed_base + feature_id) != UInt8(0)
    var rows_scale = fixed_scale_ptr.unsafe_load(0)

    var part_weight = part_stats.unsafe_load(this_part_id * BOUNDED_STATS)
    var part_stat = part_stats.unsafe_load(this_part_id * BOUNDED_STATS + 1)
    var part_rows = part_stats.unsafe_load(this_part_id * BOUNDED_STATS + 2)
    var factor = set_support_factor(part_rows, rows_scale, part_weight)

    var s_key = stack_allocation[
        SET_SCAN_BLOCK,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var s_in = stack_allocation[
        SET_SCAN_BLOCK,
        Scalar[DType.uint32],
        address_space = AddressSpace.SHARED,
    ]()
    var s_order = stack_allocation[
        SET_SCAN_BLOCK,
        Scalar[DType.uint32],
        address_space = AddressSpace.SHARED,
    ]()

    # the spare code's three sums (Hessian, S, rows), shared by its thread; read only by the `spare` instantiation
    var s_spare = stack_allocation[
        4,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()

    # ---- (1) which categories enter, and their keys ----
    var my_in = False
    var my_key = Float32(0.0)
    if open and tid < cells:
        var h = histograms.unsafe_load(leaf_base + first + tid)
        if set_category_enters(h, factor, support_bound):
            my_in = True
            my_key = set_category_key(
                histograms.unsafe_load(leaf_base + bin_feature_count + first + tid), h
            )
    var spare_code = -1
    comptime if spare:
        spare_code = set_spare_code(
            bitcast[DType.int32](set_cols.unsafe_load(col + 3)), Int(set_cols.unsafe_load(col + 4)), cells
        )
        if tid == spare_code:
            var cells_weight = Float32(0.0)
            var cells_sum = Float32(0.0)
            var cells_rows = Float32(0.0)
            for j in range(cells):
                cells_weight = ftz(cells_weight + histograms.unsafe_load(leaf_base + first + j))
                cells_sum = ftz(cells_sum + histograms.unsafe_load(leaf_base + bin_feature_count + first + j))
                cells_rows = ftz(cells_rows + histograms.unsafe_load(leaf_base + 2 * bin_feature_count + first + j))
            var spare_h = set_spare_sum(part_weight, cells_weight)
            var spare_s = set_spare_sum(part_stat, cells_sum)
            s_spare[unsafe_offset=0] = spare_h
            s_spare[unsafe_offset=1] = spare_s
            s_spare[unsafe_offset=2] = set_spare_sum(part_rows, cells_rows)
            if open and set_category_enters(spare_h, factor, support_bound):
                my_in = True
                my_key = set_category_key(spare_s, spare_h)
    s_key[unsafe_offset=tid] = my_key
    if my_in:
        s_in[unsafe_offset=tid] = UInt32(1)
    else:
        s_in[unsafe_offset=tid] = UInt32(0)
    barrier()
    var spare_weight = Float32(0.0)
    var spare_stat = Float32(0.0)
    var spare_rows = Float32(0.0)
    comptime if spare:
        if spare_code >= 0:
            spare_weight = s_spare[unsafe_offset=0]
            spare_stat = s_spare[unsafe_offset=1]
            spare_rows = s_spare[unsafe_offset=2]

    # ---- (2) each category's place, by counting ----
    var m = 0
    var place = 0
    for j in range(SET_SCAN_BLOCK):
        if s_in[unsafe_offset=j] != UInt32(0):
            m += 1
            if my_in and set_sorts_before(s_key[unsafe_offset=j], j, my_key, tid):
                place += 1
    if my_in:
        s_order[unsafe_offset=place] = UInt32(tid)
        out_order.unsafe_store(slot * SET_SCAN_BLOCK + place, UInt32(tid))
    barrier()

    # ---- (3) the candidates: thread i the prefix and the suffix of i + 1 places ----
    var best_gain = -FLOAT32_MAX
    var best_candidate = SET_NO_CANDIDATE
    if m >= 2:
        var prefixes = set_left_count(m)
        var suffixes = set_right_count(m)
        var parent_score = bounded_parent_score(
            part_stat, part_weight, lambda_l2, lower, upper, is_root != Int32(0)
        )
        if tid < prefixes:
            var weight_left = Float32(0.0)
            var sum_left = Float32(0.0)
            var rows_left = Float32(0.0)
            for k in range(tid + 1):
                var c = Int(s_order[unsafe_offset=k])
                weight_left = ftz(weight_left + _set_cell[spare](histograms, leaf_base + first, c, cells, spare_weight))
                sum_left = ftz(sum_left + _set_cell[spare](
                    histograms, leaf_base + bin_feature_count + first, c, cells, spare_stat))
                rows_left = ftz(rows_left + _set_cell[spare](
                    histograms, leaf_base + 2 * bin_feature_count + first, c, cells, spare_rows))
            var rejected = False
            var gain = set_candidate_gain(
                weight_left, rows_left, sum_left, part_weight, part_stat, part_rows, rows_scale, rows_bound,
                parent_score, lambda_l2, lower, upper, rejected,
            )
            if not rejected and gain > best_gain:
                best_gain = gain
                best_candidate = UInt32(tid)
        if tid < suffixes:
            var weight_left = Float32(0.0)
            var sum_left = Float32(0.0)
            var rows_left = Float32(0.0)
            for k in range(tid + 1):
                var c = Int(s_order[unsafe_offset=m - 1 - k])
                weight_left = ftz(weight_left + _set_cell[spare](histograms, leaf_base + first, c, cells, spare_weight))
                sum_left = ftz(sum_left + _set_cell[spare](
                    histograms, leaf_base + bin_feature_count + first, c, cells, spare_stat))
                rows_left = ftz(rows_left + _set_cell[spare](
                    histograms, leaf_base + 2 * bin_feature_count + first, c, cells, spare_rows))
            var rejected = False
            var gain = set_candidate_gain(
                weight_left, rows_left, sum_left, part_weight, part_stat, part_rows, rows_scale, rows_bound,
                parent_score, lambda_l2, lower, upper, rejected,
            )
            if not rejected and gain > best_gain:
                best_gain = gain
                best_candidate = UInt32(prefixes + tid)

    _leafwise_argmax_write[SET_SCAN_BLOCK](
        best_gain,
        best_candidate,
        2 * SET_CODES,
        slot,
        out_gain,
        out_candidate,
    )
    if tid == 0:
        out_count.unsafe_store(slot, UInt32(m))


def set_winner_merge_kernel[spare: Bool](
    winner_records: MutPointer[UInt32, MutAnyOrigin],
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    visit_count: Int32,
    set_count: Int32,
    set_cols: MutPointer[UInt32, MutAnyOrigin],
    bin_feature_count_in: Int32,
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    scan_gain: MutPointer[Float32, MutAnyOrigin],
    scan_candidate: MutPointer[UInt32, MutAnyOrigin],
    scan_count: MutPointer[UInt32, MutAnyOrigin],
    scan_order: MutPointer[UInt32, MutAnyOrigin],
    leaf_sets: MutPointer[UInt32, MutAnyOrigin],
):
    """One thread a scored leaf, behind `leaf_winner_fold_kernel` and before the prospect kernel: the leaf's best set
    column among `set_scan_kernel`'s records (the largest gain, the lower column on a tie), then against the fold's
    ordered winner (`set_beats_ordered`: the set on a tie). When the set wins, the leaf's winner record becomes
    [the set column's feature, 0, the gain in the record's sign, DEFINED, the column's first cell] (the cell is read
    by the prospect kernel only for the sums of a signed column, which a set column is not), and the set's
    `SET_WORDS` words go to `leaf_sets[leaf * SET_WORDS ..]`: a bit a category of the winning candidate, then the
    unseen category's bit and a missing category's (`set_route_unseen`), from the rows of the winning set folded in
    the order the scan folded them. A leaf whose ordered winner stands is left as it is; its slot of `leaf_sets` is
    read by nobody (the split reads it only for a leaf whose winner is a set column).

    `spare` (compile time, audit w1070a; `set_scan_kernel`'s): the rows of a winning set that holds its column's spare
    code are the leaf's less the cells', the cells folded as the scan folded them; at most once a leaf."""
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v >= Int(visit_count):
        return
    var n_sets = Int(set_count)
    var best_k = -1
    var best_gain = -FLOAT32_MAX
    for k in range(n_sets):
        var record = v * n_sets + k
        if scan_candidate.unsafe_load(record) == SET_NO_CANDIDATE:
            continue
        var g = scan_gain.unsafe_load(record)
        if g > best_gain:
            best_gain = g
            best_k = k
    if best_k < 0:
        return
    var wrec = v * WINNER_RECORD_WORDS
    var status = winner_records.unsafe_load(wrec + 3)
    if status == WINNER_STATUS_BIN_OUT_OF_RANGE:
        return
    var ordered_gain = -bitcast[DType.float32](winner_records.unsafe_load(wrec + 2))
    if not set_beats_ordered(best_gain, status == WINNER_STATUS_DEFINED, ordered_gain):
        return

    var part = Int(part_ids.unsafe_load(v))
    var scan = v * n_sets + best_k
    var col = best_k * SET_COL_WORDS
    var first = Int(set_cols.unsafe_load(col))
    var feature_id = set_cols.unsafe_load(col + 2)
    var missing_word = bitcast[DType.int32](set_cols.unsafe_load(col + 3))
    var unseen_code = Int(set_cols.unsafe_load(col + 4))
    var m = Int(scan_count.unsafe_load(scan))
    var candidate = Int(scan_candidate.unsafe_load(scan))
    var bin_feature_count = Int(bin_feature_count_in)
    var rows_base = part * BOUNDED_STATS * bin_feature_count + 2 * bin_feature_count + first
    var words = part * SET_WORDS
    for w in range(SET_WORDS):
        leaf_sets.unsafe_store(words + w, UInt32(0))

    var prefixes = set_left_count(m)
    var taken = candidate + 1
    if candidate >= prefixes:
        taken = candidate - prefixes + 1
    var missing = set_missing_code(missing_word)
    var missing_in_set = False
    var rows_left = Float32(0.0)
    var part_rows = part_stats.unsafe_load(part * BOUNDED_STATS + 2)
    var cells = Int(set_cols.unsafe_load(col + 1))
    var spare_rows = Float32(0.0)
    comptime if spare:
        if set_spare_code(missing_word, unseen_code, cells) >= 0:
            var cells_rows = Float32(0.0)
            for j in range(cells):
                cells_rows = ftz(cells_rows + histograms.unsafe_load(rows_base + j))
            spare_rows = set_spare_sum(part_rows, cells_rows)
    for i in range(taken):
        var place = i
        if candidate >= prefixes:
            place = m - 1 - i
        var c = Int(scan_order.unsafe_load(scan * SET_SCAN_BLOCK + place))
        var at = words + (c >> 5)
        leaf_sets.unsafe_store(at, leaf_sets.unsafe_load(at) | (UInt32(1) << UInt32(c & 31)))
        rows_left = ftz(rows_left + _set_cell[spare](histograms, rows_base, c, cells, spare_rows))
        if c == missing:
            missing_in_set = True
    var left_more = rows_left > ftz(part_rows - rows_left)
    if set_route_unseen(missing_word, missing_in_set, left_more) and unseen_code < SET_CODES:
        var at = words + (unseen_code >> 5)
        leaf_sets.unsafe_store(at, leaf_sets.unsafe_load(at) | (UInt32(1) << UInt32(unseen_code & 31)))
    if missing_word < Int32(-1) and left_more and missing >= 0 and missing < SET_CODES:
        var at = words + (missing >> 5)
        leaf_sets.unsafe_store(at, leaf_sets.unsafe_load(at) | (UInt32(1) << UInt32(missing & 31)))

    winner_records.unsafe_store(wrec + 0, feature_id)
    winner_records.unsafe_store(wrec + 1, UInt32(0))
    winner_records.unsafe_store(wrec + 2, bitcast[DType.uint32](-best_gain))
    winner_records.unsafe_store(wrec + 3, WINNER_STATUS_DEFINED)
    winner_records.unsafe_store(wrec + 4, UInt32(first))


def split_and_make_sequence_sets_kernel(
    compressed_index: MutPointer[UInt32, MutAnyOrigin],
    load_indices: MutPointer[UInt32, MutAnyOrigin],
    part_offset: MutPointer[UInt32, MutAnyOrigin],
    part_size: MutPointer[UInt32, MutAnyOrigin],
    leaf_ids: MutPointer[UInt32, MutAnyOrigin],
    split_features: MutPointer[CFeature, MutAnyOrigin],
    split_bins: MutPointer[UInt32, MutAnyOrigin],
    split_flags: MutPointer[UInt8, MutAnyOrigin],
    indices: MutPointer[UInt32, MutAnyOrigin],
    leaf_sets: MutPointer[UInt32, MutAnyOrigin],
):
    """`split_and_make_sequence_kernel` (`kernel/split_points.mojo`, whose notes on the loads hold here word for
    word) for a fit with category-set columns: a leaf split on a one-hot column, which in such a fit is a set
    column, sends LEFT the rows whose category code is in the leaf's set (`leaf_sets[leaf * SET_WORDS ..]`,
    `set_winner_merge_kernel`'s) through the walkers' own predicate; a leaf split on an ordered column as that
    kernel splits it. Same grid, same flags and sequence: the rest of the split chain is unchanged."""
    var leaf_slot = Int(block_idx.y)
    var leaf_id = Int(leaf_ids.unsafe_load(leaf_slot))
    var size = Int((part_size.unsafe_offset(leaf_id)).unsafe_load[invariant=True]())
    var offset = Int((part_offset.unsafe_offset(leaf_id)).unsafe_load[invariant=True]())

    var i = Int(block_idx.x) * SPLIT_BLOCK_SIZE * SPLIT_UNROLL + Int(
        thread_idx.x
    )
    if i >= size:
        return

    var f_offset = Int(split_features[unsafe_offset=leaf_slot].offset)
    var shift = split_features[unsafe_offset=leaf_slot].shift
    var bin_idx = UInt32(split_bins.unsafe_load(leaf_slot))
    var one_hot = split_features[unsafe_offset=leaf_slot].one_hot_feature

    var value = bin_idx << shift
    var mask = split_features[unsafe_offset=leaf_slot].mask << shift

    var stride = SPLIT_UNROLL * SPLIT_BLOCK_SIZE * Int(grid_dim.x)

    while i < size:
        comptime for k in range(SPLIT_UNROLL):
            var at = i + k * SPLIT_BLOCK_SIZE
            if at < size:
                var load_index = Int((load_indices.unsafe_offset(offset + at)).unsafe_load[invariant=True]())
                var feature_val = (
                    (compressed_index.unsafe_offset(f_offset + load_index)).unsafe_load[invariant=True]() & mask
                )
                indices.unsafe_store(offset + at, UInt32(at))
                var goes_right = feature_val > value
                if one_hot:
                    var code = feature_val >> shift
                    goes_right = ns_set_goes_right(
                        code, leaf_sets.unsafe_load(ns_set_word_index(code, leaf_id))
                    )
                split_flags.unsafe_store(
                    offset + at, UInt8(1) if goes_right else UInt8(0)
                )
        i += stride
