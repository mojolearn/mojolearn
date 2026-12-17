# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Saved-state layout copies preserve every stored float32 bit, including
# NaN payloads. They perform no numerical normalization or validation.
from std.builtin.sort import sort
from std.collections import Dict
from core.hotpath_impl import reduce_stat, HP_F64, HP_SUM


def host_archive_unique_i32(source: Int, stride: Int, count: Int) -> List[Int32]:
    # Alignment-1 loads (lane ARCH2, wave 6): the saved-model reader passes a stored member's words in
    # place, at their raw file offset (core/native_archive_reader.mojo native_archive_knn_plan), which need
    # not be 4-aligned; a plain Int32 load there assumes natural alignment. The old caller read a published
    # Array (always aligned). An alignment-1 scalar load is the same instruction on x86-64 and arm64.
    var labels = List[Int32](capacity=count)
    for i in range(count):
        var value = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=source + i * stride).unsafe_load[alignment=1](0)
        labels.append(value)
    sort(labels)
    var result = List[Int32]()
    for i in range(len(labels)):
        if i == 0 or labels[i] != labels[i - 1]:
            result.append(labels[i])
    return result^


def host_archive_mean_f64(source: Int, count: Int) raises -> Float64:
    # Reuse Array.sum's ascending binary64 reduction and sabotage arm.
    return reduce_stat(source, HP_F64, count, HP_SUM).f / Float64(count)


def host_archive_copy_words(source: Int, count: Int, destination: Int):
    var src = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=source)
    var dst = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=destination)
    for i in range(count):
        dst[i] = src[i]


def host_archive_svc_gather(pair_support: Int, pair_rows: Int, vectors: Int, columns: Int,
                            support: Int, rows: Int, destination: Int) raises:
    var source_indices = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pair_support)
    var result_indices = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=support)
    var positions = Dict[Int, Int]()
    for i in range(pair_rows):
        positions[Int(source_indices[i])] = i
    for i in range(rows):
        var at = positions[Int(result_indices[i])]
        host_archive_copy_words(vectors + at * columns * 4, columns, destination + i * columns * 4)
