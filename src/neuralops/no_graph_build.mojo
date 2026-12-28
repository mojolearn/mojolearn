# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The graph views of one call, built ON THE DEVICE (and by the same bodies on the host column) (lane
nf-neural-ops, 2026-12-01, round 2; before, the host built them by serial counting passes in UNPACK). Integer work
only: every view is the unique sorted answer, so every column writes the same words. No GPU import.

THE EDGE LIST of capacity cap = E + L: slots 0 .. E - 1 are the caller's edges (edge_index as int32 rows
[src (E) | dst (E)]), slots E .. E + L - 1 the added self loops (L = n when the layer adds them, node i at slot
E + i). A caller's self loop is DROPPED when the layer replaces loops (GCN's add_remaining_self_loops, GAT's
remove + add): it keeps its slot and its endpoints, its `drop` word is 1, and its sort key moves it past every
kept edge (row n + its node), so no view row ever lists it.

THE SORT (`g_bitonic_point`): a bitonic network over P = the next power of two >= cap slots of a permutation
(padding -1, which sorts last). One launch per (stage size k, distance j); in a launch, element i with partner
l = i xor j > i owns the pair (i, l) and swaps it when it is out of order for its direction ((i and k) == 0:
ascending). The key of edge e is (row, col, e): the TARGET view's row is dst, col src; the SOURCE view's row is
src, col dst; a dropped loop's row is n + node. No two keys are equal (the edge id breaks every tie), so the sorted
order is unique and the network's schedule cannot reach a word.

THE VIEWS (`g_rowptr_point`, `g_fill_point`): rowptr[r] = the first sorted position whose row is >= r (a binary
search per row, r = 0 .. n), then col and edge id per position. q = [rowptr (n + 1) | col (cap) | eid (cap)].
"""

comptime GIPtr = MutPointer[Int32, MutAnyOrigin]
comptime GFPtr2 = MutPointer[Float32, MutAnyOrigin]

#: The two views.
comptime G_VIEW_TARGET = 0
comptime G_VIEW_SOURCE = 1

#: The self-loop rules (the plan's NO_LOOPS_*).
comptime G_LOOPS_KEEP = 0
comptime G_LOOPS_REMAINING = 1
@always_inline
def g_prep_point(k: Int, ei: GIPtr, edges: GIPtr, drop: GIPtr, e_in: Int, cap: Int, loops: Int):
    """Slot k of the edge list (module docstring)."""
    if k < e_in:
        var s = ei[unsafe_offset=k]
        var d = ei[unsafe_offset=e_in + k]
        edges[unsafe_offset=k] = s
        edges[unsafe_offset=cap + k] = d
        drop[unsafe_offset=k] = Int32(1) if (loops != G_LOOPS_KEEP and s == d) else Int32(0)
    else:
        var i = Int32(k - e_in)
        edges[unsafe_offset=k] = i
        edges[unsafe_offset=cap + k] = i
        drop[unsafe_offset=k] = Int32(0)


@always_inline
def g_perm_init_point(t: Int, perm: GIPtr, cap: Int):
    perm[unsafe_offset=t] = Int32(t) if t < cap else Int32(-1)


@always_inline
def g_row(e: Int, edges: GIPtr, drop: GIPtr, cap: Int, view: Int, n: Int) -> Int:
    """The sort row of edge e in `view` (a dropped loop: n + its node)."""
    if drop[unsafe_offset=e] != 0:
        return n + Int(edges[unsafe_offset=e])
    if view == G_VIEW_TARGET:
        return Int(edges[unsafe_offset=cap + e])
    return Int(edges[unsafe_offset=e])


@always_inline
def g_col(e: Int, edges: GIPtr, cap: Int, view: Int) -> Int:
    if view == G_VIEW_TARGET:
        return Int(edges[unsafe_offset=e])
    return Int(edges[unsafe_offset=cap + e])


@always_inline
def g_less(a: Int, b: Int, edges: GIPtr, drop: GIPtr, cap: Int, view: Int, n: Int) -> Bool:
    """Key(a) < key(b): (row, col, edge id); the padding -1 is greater than every edge."""
    if a < 0:
        return False
    if b < 0:
        return True
    var ra = g_row(a, edges, drop, cap, view, n)
    var rb = g_row(b, edges, drop, cap, view, n)
    if ra != rb:
        return ra < rb
    var ca = g_col(a, edges, cap, view)
    var cb = g_col(b, edges, cap, view)
    if ca != cb:
        return ca < cb
    return a < b


@always_inline
def g_bitonic_point(i: Int, perm: GIPtr, edges: GIPtr, drop: GIPtr, j: Int, k: Int, cap: Int, view: Int, n: Int):
    """One compare-exchange of the bitonic network (module docstring): element i owns the pair (i, i xor j) when
    its partner is above it."""
    var l = i ^ j
    if l <= i:
        return
    var a = Int(perm[unsafe_offset=i])
    var b = Int(perm[unsafe_offset=l])
    var ascending = (i & k) == 0
    var swap: Bool
    if ascending:
        swap = g_less(b, a, edges, drop, cap, view, n)
    else:
        swap = g_less(a, b, edges, drop, cap, view, n)
    if swap:
        perm[unsafe_offset=i] = Int32(b)
        perm[unsafe_offset=l] = Int32(a)


@always_inline
def g_lower_row(r: Int, perm: GIPtr, edges: GIPtr, drop: GIPtr, cap: Int, view: Int, n: Int) -> Int:
    """The first sorted position whose row is >= r (binary search over the cap sorted edges)."""
    var lo = 0
    var hi = cap
    while lo < hi:  # the binary search's halvings
        var mid = (lo + hi) // 2
        if g_row(Int(perm[unsafe_offset=mid]), edges, drop, cap, view, n) < r:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def g_rowptr_point(r: Int, csr: GIPtr, perm: GIPtr, edges: GIPtr, drop: GIPtr, cap: Int, view: Int, n: Int):
    csr[unsafe_offset=r] = Int32(g_lower_row(r, perm, edges, drop, cap, view, n))


@always_inline
def g_fill_point(t: Int, csr: GIPtr, perm: GIPtr, edges: GIPtr, cap: Int, view: Int, n: Int):
    var e = Int(perm[unsafe_offset=t])
    csr[unsafe_offset=n + 1 + t] = Int32(g_col(e, edges, cap, view))
    csr[unsafe_offset=n + 1 + cap + t] = Int32(e)


@always_inline
def g_weight_point(k: Int, w_in: GFPtr2, w: GFPtr2, perm_t: GIPtr, edges: GIPtr, drop: GIPtr, e_in: Int, cap: Int,
                   n: Int, loops: Int, has_weights: Int, fill: Float32):
    """GCN's per-edge weight of slot k: the caller's weight (1 without one); an added loop's is `fill`, or, under
    add_remaining_self_loops with weights, the weight of the node's dropped loop of the LARGEST edge id (the last
    in edge order, PyG's rule): the last sorted position of row n + node in the target view."""
    if k < e_in:
        w[unsafe_offset=k] = w_in[unsafe_offset=k] if has_weights != 0 else Float32(1)
        return
    var node = k - e_in
    var v = fill
    if loops == G_LOOPS_REMAINING and has_weights != 0:
        var last = g_lower_row(n + node + 1, perm_t, edges, drop, cap, G_VIEW_TARGET, n) - 1
        if last >= 0:
            var e = Int(perm_t[unsafe_offset=last])
            if e >= 0 and g_row(e, edges, drop, cap, G_VIEW_TARGET, n) == n + node:
                v = w_in[unsafe_offset=e]
    w[unsafe_offset=k] = v


# ---------------------------------------------------------------- the molecules (chem's graph record)


@always_inline
def m_edges_point(k: Int, begin: GIPtr, end_atoms: GIPtr, ei: GIPtr, bonds: Int):
    """The network's directed edge list as int32 rows [src (2B) | dst (2B)]: bond k forward (begin -> end) at slot
    k, backward at slot B + k."""
    if k < bonds:
        ei[unsafe_offset=k] = begin[unsafe_offset=k]
        ei[unsafe_offset=2 * bonds + k] = end_atoms[unsafe_offset=k]
    else:
        ei[unsafe_offset=k] = end_atoms[unsafe_offset=k - bonds]
        ei[unsafe_offset=2 * bonds + k] = begin[unsafe_offset=k - bonds]


@always_inline
def m_molcsr_point(t: Int, atom_ptr: GIPtr, csr: GIPtr, molecules: Int, atoms: Int):
    """The molecule view [atom_ptr (M + 1) | atom ids (A) | atom ids (A)]."""
    if t <= molecules:
        csr[unsafe_offset=t] = atom_ptr[unsafe_offset=t]
    elif t < molecules + 1 + atoms:
        csr[unsafe_offset=t] = Int32(t - molecules - 1)
    else:
        csr[unsafe_offset=t] = Int32(t - molecules - 1 - atoms)


@always_inline
def m_molof_point(a: Int, atom_ptr: GIPtr, mol_of: GIPtr, molecules: Int):
    """The molecule of atom a: the last m with atom_ptr[m] <= a (a binary search; an empty molecule is skipped)."""
    var lo = 0
    var hi = molecules + 1
    while lo < hi:  # the binary search's halvings: the first m with atom_ptr[m] > a
        var mid = (lo + hi) // 2
        if Int(atom_ptr[unsafe_offset=mid]) <= a:
            lo = mid + 1
        else:
            hi = mid
    mol_of[unsafe_offset=a] = Int32(lo - 1)
