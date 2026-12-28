# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Saved-state layout copies preserve every stored float32 bit, including
# NaN payloads. They perform no numerical normalization or validation.
from std.collections import Dict
from core.hotpath_impl import reduce_stat, HP_F64, HP_SUM


def host_archive_mean_f64(source: Int, count: Int) raises -> Float64:
    # Reuse Array.sum's ascending binary64 reduction and sabotage arm.
    return reduce_stat(source, HP_F64, count, HP_SUM).f / Float64(count)


def host_archive_copy_words(source: Int, count: Int, destination: Int):
    var src = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=source)
    var dst = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=destination)
    for i in range(count):
        dst[unsafe_offset=i] = src[unsafe_offset=i]


def host_archive_svc_gather(pair_support: Int, pair_rows: Int, vectors: Int, columns: Int,
                            support: Int, rows: Int, destination: Int) raises:
    var source_indices = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pair_support)
    var result_indices = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=support)
    var positions = Dict[Int, Int]()
    for i in range(pair_rows):
        positions[Int(source_indices[unsafe_offset=i])] = i
    for i in range(rows):
        var at = positions[Int(result_indices[unsafe_offset=i])]
        host_archive_copy_words(vectors + at * columns * 4, columns, destination + i * columns * 4)
