# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cluster/seam_neighbor_tree.mojo IN A SPLIT BUILD (lane w767, 2026-12-23; staged over it by tools/ops/capi_split.py,
overlay "cluster/seam_neighbor_tree.mojo", for the front and every unit): the same name, one call of the cluster unit
(capi/split/unit_cluster.mojo answers SEAM_NEIGHBOR_TREE_KNN_F32 with the direct call). Once per fit or transform that
names a tree (the single form's note). The rows, the queries and the answer are host addresses the caller holds past the
call; the Minkowski power crosses as its 64 bits. Imports no cluster or decomposition module."""
from std.memory import bitcast
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_CLUSTER
from core.seam_ids_u3 import SEAM_NEIGHBOR_TREE_KNN_F32


def seam_neighbor_tree_knn_f32(lle: Bool, kind: Int, leaf_size: Int, rows_address: Int, n: Int, d: Int, code: Int,
                               p: Float64, queries_address: Int, nq: Int, k: Int, others: Bool, distances_address: Int,
                               ids_address: Int) raises:
    var addresses: List[Int] = [rows_address, queries_address, distances_address, ids_address]
    var ints: List[Int] = [1 if lle else 0, kind, leaf_size, n, d, code, Int(bitcast[DType.int64](p)), nq, k,
                           1 if others else 0]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_NEIGHBOR_TREE_KNN_F32, addresses, ints^)
