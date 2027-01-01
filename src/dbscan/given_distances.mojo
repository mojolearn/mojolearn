# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DBSCAN.predict UNDER A METRIC OF `pairwise_distances` (lane w1289d): the label of a new row from its distances to the
core samples, which spatial/seam_pairwise.mojo formed, as the fit read its own distances as a precomputed matrix.

THE RULE is predict's under every metric (dbscan/labeled_reference_predict.mojo): the label of the nearest core sample within
eps, inclusive, the core sample of the lowest row number on a tie; -1 when none is within eps. The core samples stand in
the order of their row numbers, so the first of equal distances is that one.

`nearest_core_label` is the one body of both columns; the device's launch is dbscan/given_distances_device.mojo. Imports no
device module."""
from core.host_parallel import host_parallelize

comptime GivenF32 = MutPointer[Float32, MutAnyOrigin]
comptime GivenI32 = MutPointer[Int32, MutAnyOrigin]


@always_inline
def nearest_core_label(distances: GivenF32, labels: GivenI32, row: Int, m: Int, eps: Float32) -> Int32:
    """The label of query `row` from its `m` distances, row `row` of `distances`."""
    var answer = Int32(-1)
    var least = eps
    for j in range(m):  # native data loop (one query's distances)
        var distance = distances.unsafe_load(row * m + j)
        if distance < least or (answer == Int32(-1) and distance == least):
            least = distance
            answer = labels.unsafe_load(j)
    return answer


def label_given_host(distances: Int, labels: Int, dst: Int, queries: Int, m: Int, eps: Float64):
    """The labels of `queries` rows (host addresses all), the rows split over the host's cores."""
    var given = GivenF32(unsafe_from_address=distances)
    var held = GivenI32(unsafe_from_address=labels)
    var answers = GivenI32(unsafe_from_address=dst)
    var reach = Float32(eps)

    def one(row: Int) {imm given, imm held, imm answers, imm m, imm reach}:
        answers.unsafe_store(row, nearest_core_label(given, held, row, m, reach))

    host_parallelize(one, queries, queries * m)
