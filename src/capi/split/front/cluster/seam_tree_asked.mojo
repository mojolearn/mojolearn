# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cluster/seam_tree_asked.mojo IN A SPLIT BUILD (lane w1024, 2026-12-28; staged over it by tools/ops/capi_split.py,
overlay "cluster/seam_tree_asked.mojo", for the front and every unit): the same name, one call of the cluster unit
(capi/split/unit_cluster.mojo answers SEAM_TREE_ASKED with the direct call). Once per call of a GPU library's tree function.
The question crosses as the address of the caller's value (cluster/tree_ask.mojo `TreeAsk`, the one type the single form takes
and the unit reads; here any core/asked_tree.mojo `AskedTree`, whose fields this file does not know), which the caller holds
past the call. Imports no cluster module."""
from core.asked_tree import AskedTree
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_CLUSTER
from core.seam_ids_u3 import SEAM_TREE_ASKED


def seam_tree_asked[K: AskedTree](mut ask: K) raises:
    var addresses: List[Int] = [Int(Pointer(to=ask))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_TREE_ASKED, addresses, ints^)
