# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Private transport to the existing x_cluster agglo_entry numerical owner.
# All spans are borrowed for one call; no Python object enters this ABI.
comptime HIERARCHY_CLUSTER_OPERATIONS = 5
comptime HIERARCHY_CLUSTER_FIT = 0
comptime HIERARCHY_CLUSTER_MODE = 1
comptime HIERARCHY_CLUSTER_CAPABILITIES = 2
#: Birch's queries (lane w735), on the x_cluster primitives the k-means queries run (x_cluster/resident.mojo): the
#: label of each row's nearest center (the lowest center on a tie), and the euclidean distances to every center. Their
#: X word may be a fold slot where the fit's may (HIERARCHY_CLUSTER_CAP_FOLD_X).
comptime HIERARCHY_CLUSTER_NEAREST = 3
comptime HIERARCHY_CLUSTER_DISTANCES = 4
comptime HIERARCHY_CLUSTER_CAP_FIT = 1
comptime HIERARCHY_CLUSTER_CAP_DEVICE = 2
#: The fit's X word may be NEGATIVE: a model-selection fold's slot of the x_prep store (core/fold_x_word.mojo),
#: put into the ops' float slot by one device copy (`DeviceOps.put_addr`; lane vdf-scope-cluster8). The identical
#: device image only (the fast image's ward rounds read host words).
comptime HIERARCHY_CLUSTER_CAP_FOLD_X = 4


def hierarchy_cluster_validate_call(operation: Int, na: Int, np: Int, nf: Int,
                                    result: Int) raises:
    if operation < 0 or operation >= HIERARCHY_CLUSTER_OPERATIONS:
        raise Error("hierarchy cluster provider: unknown operation")
    if result == 0:
        raise Error("hierarchy cluster provider: null result")
    if operation == HIERARCHY_CLUSTER_FIT:
        # A: f32 X, f32 connectivity, i32 children, i32 labels, f32 distances,
        #    f64 scalars[2] (connected components, output clusters).
        # I: X count, connectivity count, n, d, linkage, metric, n_edges,
        #    n_merges, edge_mode, cut, use_threshold. F: Minkowski p, threshold.
        if na != 6 or np != 11 or nf != 2:
            raise Error("hierarchy cluster provider: fit requires six buffers, eleven integers and two scalars")
    elif operation == HIERARCHY_CLUSTER_NEAREST or operation == HIERARCHY_CLUSTER_DISTANCES:
        # A: f32 X (n x d), f32 centers (k x d), then NEAREST: i32 the centers' labels (k), i32 labels (n);
        #    DISTANCES: f32 distances (n x k). I: n, k, d.
        if na != (4 if operation == HIERARCHY_CLUSTER_NEAREST else 3) or np != 3 or nf != 0:
            raise Error("hierarchy cluster provider: a center query requires its buffers and three integers")
    elif na != 0 or np != 0 or nf != 0:
        raise Error("hierarchy cluster provider: metadata takes no operands")


def hierarchy_cluster_validate_query(a: List[Int], p: List[Int]) raises:
    """A center query's words, before any buffer is read."""
    if p[0] < 1 or p[1] < 1 or p[2] < 1:
        raise Error("hierarchy cluster provider: a center query needs n, k and d of at least 1")
    for i in range(len(a)):  # small-loop(the query's three or four buffers)
        if a[i] == 0:
            raise Error("hierarchy cluster provider: null query buffer")


def hierarchy_cluster_validate_buffers(a: List[Int], p: List[Int]) raises:
    var n = p[2]
    var d = p[3]
    var edges = p[6]
    var merges = p[7]
    if n < 2 or d < 0 or merges < 0 or merges >= n:
        raise Error("hierarchy cluster provider: invalid tree dimensions")
    # Byte-span overflow guards, not workload routing thresholds. The existing
    # algorithm owns an n*n float32 distance matrix on either execution column.
    if n > (9223372036854775807 // 4) // n or (d > 0 and n > (9223372036854775807 // 4) // d):
        raise Error("hierarchy cluster provider: matrix byte span overflows native size")
    if p[0] != n * d or p[1] < 0 or p[1] > 9223372036854775807 // 4:
        raise Error("hierarchy cluster provider: inconsistent input spans")
    # (the metrics of the public distance functions are the codes 32 .. 96 of x_cluster/bodies.mojo METRIC_PAIR and
    # METRIC_MATCHING, whose distance pass refuses an unknown one; lane w1289c: every one of them was refused here)
    if p[4] < 0 or p[4] > 3 or p[5] < -1 or (p[5] > 5 and (p[5] < 32 or p[5] > 96)):
        raise Error("hierarchy cluster provider: invalid linkage or metric")
    if p[5] == 5 and n != d:
        raise Error("hierarchy cluster provider: precomputed distances must be square")
    if p[8] < 0 or p[8] > 3 or p[9] < 0 or p[9] > n or (p[10] != 0 and p[10] != 1):
        raise Error("hierarchy cluster provider: invalid connectivity or cut mode")
    if edges < 0:
        if edges != -1 or p[1] != 0:
            raise Error("hierarchy cluster provider: unconstrained tree has connectivity storage")
    elif p[8] == 1:
        if edges != n * n or p[1] != edges:
            raise Error("hierarchy cluster provider: invalid dense connectivity span")
    elif p[8] == 3:
        # connectivity='knn' (lane w1289c): `edges` is the neighbors of a row, the graph the entry's own; no words given
        if edges < 1 or edges > n or p[1] != 0:
            raise Error("hierarchy cluster provider: invalid nearest-neighbor connectivity")
    else:
        var width = 3 if p[8] == 2 else 2
        if edges > (9223372036854775807 // 4) // width or p[1] != edges * width:
            raise Error("hierarchy cluster provider: invalid sparse connectivity span")
    if (p[0] > 0 and a[0] == 0) or (p[1] > 0 and a[1] == 0):
        raise Error("hierarchy cluster provider: null input buffer")
    if a[3] == 0 or a[5] == 0 or (merges > 0 and (a[2] == 0 or a[4] == 0)):
        raise Error("hierarchy cluster provider: null output buffer")
