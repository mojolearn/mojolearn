# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.spatial's TREE FUNCTIONS' TYPED ENTRY (lane w1024, 2026-12-28): the six functions a cKDTree or KDTree object calls
(core/schema/functions/spatial_kdtree.json), whose statements are x_neighbors/graph_fn_entry.mojo's kd-tree part
(`kdtree_answer`), under a table of their own.

WHY A TABLE. A function that reads an array where it lies on the device is told so by the array's dtype word, and these
functions' requests filled every int of the graph functions' (graph_fn_entry.mojo THE REQUEST). The ints of a table are one
count for all of its functions, so four more there would have been packed by every graph function's call; here they are
paid by these six alone. The request is otherwise that file's, slot for slot.

  op  function (scipy.spatial.cKDTree's method)
  0   kdtree_query                     3   kdtree_query_pairs
  1   kdtree_query_ball_point          4   kdtree_count_neighbors
  2   kdtree_query_ball_tree           5   kdtree_sparse_distance_matrix

The answers are the fields of one RESULT (core/result_store.mojo `result_mint`), whose handle is the entry's result word.
CARE: once per call; no state."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from x_neighbors.graph_fn_entry import kdtree_answer

comptime KDTREE_FN_ABI = "mojolearn.spatial.kdtree.v1"
comptime KDTREE_FN_OPERATION_COUNT = 6
comptime KDTREE_FN_ADDRESSES = 12
comptime KDTREE_FN_INTS = 28
comptime KDTREE_FN_FLOATS = 8
#: The operation list GEN reads (code, public name, the float words' parameter).
comptime KDTREE_FN_OPERATIONS = "0 kdtree_query p;1 kdtree_query_ball_point p;2 kdtree_query_ball_tree p;3 kdtree_query_pairs p;4 kdtree_count_neighbors p;5 kdtree_sparse_distance_matrix p"


def kdtree_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != KDTREE_FN_ADDRESSES or np != KDTREE_FN_INTS or nf != KDTREE_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: kd-tree function entry: the request layout differs")
        if operation < 0 or operation >= KDTREE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown kd-tree function " + String(operation))
        kdtree_answer(operation, aa, pp, ff, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
