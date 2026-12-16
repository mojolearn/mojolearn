# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GROUP ORDER of permutation_test_score's permuted targets (lane misc-a, 2026-12-07; core/msel_search_run.mojo
THE TARGETS: MSEL_TARGETS_GROUP_KEY .. GROUP_INVERSE): the rows grouped by their sorted-order group code, stably, the
m + 1 group offsets and each row's position in that order. The Python door makes them with two `group_sort` stages
of one door program (bindings/msel_search_door.mojo `_GroupOrder` :760-795: the codes as keys, then the order as
keys); here they are one stable counting sort and its inverse, the same words for the same codes (a stable sort by
code is unique). Pure: no state, no import beyond std. Serial by nature: a prefix sum and one placement pass, each
once per call over the rows (O(n), the door's program read its words back once too)."""


struct MselGroupOrder(Movable):
    """The group order of `n` rows (module note): `codes` as given, `order` the rows grouped by code (stable),
    `offsets` the m + 1 group starts in `order`, `inverse[row]` the row's position in `order`, `m` the group count."""
    var codes: List[Int32]
    var order: List[Int32]
    var offsets: List[Int32]
    var inverse: List[Int32]
    var m: Int

    def __init__(out self):
        self.codes = List[Int32]()
        self.order = List[Int32]()
        self.offsets = List[Int32]()
        self.inverse = List[Int32]()
        self.m = 0


def msel_group_order(codes: List[Int32], n: Int) raises -> MselGroupOrder:
    """The group order of the first `n` codes (each in 0 .. m - 1: the split member's sorted-order encoder's)."""
    var out = MselGroupOrder()
    if n < 0 or n > len(codes):
        raise Error("RuntimeError: group order invariant: " + String(n) + " rows of " + String(len(codes)) + " codes")
    var m = 0
    for i in range(n):  # driver-loop: over the rows (the group count)
        if Int(codes[i]) < 0:
            raise Error("RuntimeError: group order invariant: a negative group code")
        m = max(m, Int(codes[i]) + 1)
    out.m = m
    out.codes = codes.copy()
    out.offsets = List[Int32](length=m + 1, fill=Int32(0))
    for i in range(n):  # driver-loop: over the rows (each group's size)
        out.offsets[Int(codes[i]) + 1] += 1
    for g in range(m):  # driver-loop: over the groups (the prefix sum)
        out.offsets[g + 1] += out.offsets[g]
    var fill = List[Int32](capacity=max(m, 1))
    for g in range(m):  # driver-loop: over the groups (their write positions)
        fill.append(out.offsets[g])
    out.order = List[Int32](length=max(n, 1), fill=Int32(0))
    out.inverse = List[Int32](length=max(n, 1), fill=Int32(0))
    for i in range(n):  # driver-loop: over the rows (stable placement by code)
        var c = Int(codes[i])
        out.order[Int(fill[c])] = Int32(i)
        fill[c] += 1
    for p in range(n):  # driver-loop: over the order (its inverse)
        out.inverse[Int(out.order[p])] = Int32(p)
    return out^
