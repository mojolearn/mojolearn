# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Hand-maintained (its generator was deleted 2026-12-03): the (addresses, ints, floats) word counts of each
# operation id of descriptor_schema.mojo, equal to its packed wrapper's _a/_n/_f slots.


def xn_schema(op: Int) raises -> Tuple[Int, Int, Int]:
    if op == 0:
        return (3, 4, 0)
    if op == 1:
        return (3, 3, 0)
    if op == 2:
        return (3, 6, 2)
    if op == 3:
        return (3, 3, 0)
    if op == 4:
        return (2, 2, 0)
    if op == 5:
        return (2, 2, 0)
    if op == 6:
        return (2, 2, 2)
    if op == 7:
        return (3, 4, 0)
    if op == 8:
        return (3, 3, 0)
    if op == 9:
        return (3, 3, 0)
    if op == 10:
        return (2, 1, 0)
    if op == 11:
        return (4, 3, 0)
    if op == 12:
        return (4, 3, 0)
    if op == 13:
        return (5, 2, 0)
    if op == 14:
        return (2, 1, 1)
    if op == 15:
        return (3, 3, 0)
    if op == 16:
        return (4, 4, 0)
    if op == 17:
        return (6, 4, 2)
    if op == 18:
        return (6, 4, 2)
    if op == 19:
        return (5, 4, 0)
    if op == 20:
        return (2, 2, 0)
    if op == 21:
        return (2, 2, 0)
    if op == 22:
        return (2, 2, 0)
    if op == 23:
        return (2, 3, 1)
    if op == 24:
        return (4, 3, 0)
    if op == 25:
        return (3, 1, 0)
    if op == 26:
        return (2, 2, 0)
    if op == 27:
        return (4, 2, 0)
    if op == 28:
        return (3, 1, 1)
    if op == 29:
        return (3, 5, 0)
    if op == 30:
        return (2, 1, 0)
    if op == 31:
        return (3, 1, 0)
    if op == 32:
        return (2, 2, 0)
    if op == 33:
        return (2, 1, 0)
    if op == 34:
        return (3, 2, 1)
    if op == 35:
        return (4, 5, 0)
    if op == 36:
        return (2, 2, 0)
    if op == 37:
        return (2, 3, 0)
    if op == 38:
        return (4, 1, 0)
    if op == 39:
        return (2, 1, 1)
    if op == 40:
        return (3, 2, 0)
    if op == 41:
        return (4, 4, 0)
    if op == 42:
        return (2, 2, 1)
    if op == 43:
        return (3, 1, 0)
    if op == 44:
        return (3, 2, 0)
    if op == 45:
        return (2, 2, 0)
    if op == 46:
        return (4, 3, 1)
    if op == 47:
        return (1, 1, 1)
    if op == 48:
        return (1, 2, 0)  # p2m_iota: the count and (lane w1179) the step, optional: 1
    if op == 49:
        return (2, 2, 0)
    if op == 50:
        return (2, 2, 0)
    if op == 51:
        return (5, 4, 0)
    if op == 52:
        return (6, 4, 0)
    if op == 53:
        return (3, 4, 0)
    if op == 54:
        return (4, 4, 0)
    if op == 55:
        return (5, 6, 1)
    if op == 56:
        return (5, 6, 1)  # int 5: store_history's FitHistory address, optional (lane w530-t11b)
    if op == 57:
        return (4, 5, 2)
    if op == 58:
        return (4, 6, 0)
    if op == 59:
        return (4, 6, 0)
    if op == 60:
        return (3, 2, 0)
    if op == 61:
        return (4, 2, 0)
    if op == 62:
        return (4, 3, 0)
    if op == 63:
        return (6, 6, 3)
    if op == 64:
        return (4, 6, 2)
    if op == 65:
        return (8, 3, 5)
    if op == 66:
        return (6, 3, 3)
    if op == 67:
        return (6, 7, 1)
    if op == 68:
        return (5, 2, 1)
    if op == 69:
        return (3, 3, 2)  # int 2: store_history's FitHistory address, optional (lane w530-t11b)
    if op == 70:
        return (7, 11, 1)  # int 10: store_history's FitHistory address, optional (lane w530-t11b)
    if op == 71:
        return (5, 6, 2)  # int 4: store_history's FitHistory address, int 5: the asymmetric-adjacency word (graph_par.LD_ASYM_*); both optional
    if op == 72:
        return (0, 0, 0)
    if op == 73:
        return (2, 1, 1)
    if op == 74:
        return (3, 1, 0)
    if op == 75:
        return (5, 5, 3)
    if op == 76:
        return (0, 0, 0)
    if op == 77:
        return (2, 3, 0)
    if op == 78:
        return (4, 6, 5)
    if op == 79:
        return (5, 5, 0)
    if op == 80:
        return (5, 5, 0)
    if op == 81:
        return (5, 7, 2)
    if op == 82:
        return (2, 3, 0)
    if op == 83:
        return (1, 1, 0)
    if op == 84:
        return (2, 1, 0)
    if op == 85:
        return (5, 4, 1)
    if op == 86:
        return (3, 6, 1)  # int 4: store_history's FitHistory address, int 5: the asymmetric-adjacency word; both optional
    if op == 87:
        return (5, 8, 1)  # int 6: store_history's FitHistory address, int 7: the asymmetric-adjacency word; both optional
    if op == 88:
        return (6, 4, 1)
    if op == 89:
        return (6, 2, 0)
    if op == 90:
        return (7, 3, 0)
    if op == 91:
        return (1, 2, 0)
    if op == 92:
        return (2, 1, 0)
    if op == 93:
        return (3, 5, 0)
    if op == 94:
        return (4, 6, 0)
    if op == 95:
        return (5, 5, 1)
    if op == 96:
        return (5, 6, 1)
    if op == 97:
        return (8, 14, 4)
    if op == 98:
        return (6, 6, 0)  # int 4: the distances' address (the Gaussian kernel graph), int 5: they are squared; both optional
    if op == 99:
        return (2, 3, 0)
    if op == 100:
        return (8, 13, 0)
    if op == 101:
        return (9, 12, 6)
    if op == 102:
        return (7, 6, 0)
    if op == 103:
        return (5, 5, 0)
    if op == 104:
        return (4, 4, 0)  # pool_cols (lane w735): src, order, starts, res; n, d, k, the statistic
    if op == 105:
        return (4, 2, 0)  # knn_drop_self (lane w1149): the k + 1 numbers and distances, the k kept of each; n, k
    raise Error("x_neighbors native ABI: unknown operation")


def xn_min_ints(op: Int) raises -> Int:
    # nan_cells has an optional third flag; host ignores it as before.
    # The finite status address (lane a8b-device-x-neighbors-rest) is an
    # optional last int of these operations.
    if op == 62 or op == 0 or op == 2 or op == 16 or op == 19 or op == 52 or op == 58 or op == 60 or op == 79 or op == 80 or op == 81:
        return xn_schema(op)[1] - 1
    # store_history's FitHistory address (lane w530-t11b) is an optional last int of PageRank's, Louvain's and
    # Leiden's operations: a caller that keeps no history sends the old word count
    # louvain_csr, leiden and leiden_csr take a second optional int after it (the asymmetric-adjacency word,
    # x_neighbors/graph_par.mojo LD_ASYM_*: a caller that sends none keeps the refusal of an asymmetric adjacency);
    # phenograph_graph two (the distances' address of the Gaussian kernel graph and its squared flag)
    if op == 71 or op == 86 or op == 87 or op == 98:
        return xn_schema(op)[1] - 2
    # (spatial_cooccur's: the coordinates' columns)
    # (p2m_iota's: the step)
    if op == 56 or op == 69 or op == 70 or op == 103 or op == 48:
        return xn_schema(op)[1] - 1
    # spatial_graph's last ints are optional: that the arrays are the column's own memory (lane w779), and the caller's
    # edges with their two addresses
    if op == 97:
        return xn_schema(op)[1] - 4
    return xn_schema(op)[1]
