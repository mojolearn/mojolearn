# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cluster/seam_neighbor_tree.mojo IN A SPLIT BUILD (lane w767, 2026-12-23; staged over it by tools/ops/capi_split.py,
overlay "cluster/seam_neighbor_tree.mojo", for the front and every unit): the same names, one call of the cluster unit
(capi/split/unit_cluster.mojo answers SEAM_NEIGHBOR_TREE with the direct calls). Once per fit or transform that names a
tree, and once when a state with a tree drops it (the single form's note). The state's tree crosses as the address of
the caller's field (cluster/tree_state.mojo `StateTree`, the one type the single form takes and the unit reads; here any
core/kept_tree.mojo `KeptTree`, whose fields this file does not know); the rows, the queries and the answer are address
words the caller holds past the call; the Minkowski power and the radius cross as their 64 bits. Imports no cluster
module."""
from std.memory import bitcast
from core.kept_tree import KeptTree
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_CLUSTER
from core.seam_ids_u3 import SEAM_NEIGHBOR_TREE


def seam_neighbor_tree[K: KeptTree](mut kept: K, lle: Bool, kind: Int, rows_address: Int, n: Int, d: Int, code: Int,
                                    p: Float64, queries_address: Int, nq: Int, k: Int, radius: Float64, others: Bool,
                                    distances_address: Int, ids_address: Int) raises:
    var addresses: List[Int] = [Int(Pointer(to=kept)), rows_address, queries_address, distances_address, ids_address]
    var ints: List[Int] = [1 if lle else 0, kind, n, d, code, Int(bitcast[DType.int64](p)), nq, k,
                           Int(bitcast[DType.int64](radius)), 1 if others else 0]
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_NEIGHBOR_TREE, addresses, ints^)


def seam_neighbor_tree_drop[K: KeptTree](mut kept: K) raises:
    if kept.stands():
        var addresses: List[Int] = [Int(Pointer(to=kept))]
        var ints: List[Int] = [0, 0]  # (kind 0: the drop)
        _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_NEIGHBOR_TREE, addresses, ints^)
