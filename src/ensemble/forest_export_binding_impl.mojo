# SPDX-License-Identifier: Apache-2.0
"""Typed export checks and the leaf copy, moved word for word from
bindings/forest_export_binding.mojo (re-exported there under the same names)."""
from std.memory import unsafe_memcpy


def validate_forest_export_counts(trees: Int, nodes: Int, outputs: Int) raises:
    if trees < 1 or trees >= 2147483647 or nodes < trees or outputs < 1:
        raise Error("invalid fitted forest export counts")
    if nodes > 2147483647 // outputs:
        raise Error("fitted forest export exceeds Int32 indexing bounds")


def validate_forest_export_destinations(offsets: Int, columns: Int,
    thresholds: Int, left: Int, leaves: Int) raises:
    # ABI output arrays all have four-byte scalar storage. Sizes must be
    # checked against the registry before any pointer is written.
    var addresses: List[Int] = [offsets, columns, thresholds, left, leaves]
    for address in addresses:
        if address <= 0 or address % 4 != 0:
            raise Error("invalid fitted forest export destination pointer")


def forest_export_counts_address(dst: List[Int]) raises -> Int:
    """XF_EXPORT_INTO's optional sixth destination (each node's training row count, int32 per node), 0 when the
    caller gave none (every caller before the node counts were kept). Once per export."""
    if len(dst) < 6 or dst[5] == 0:
        return 0
    if dst[5] < 0 or dst[5] % 4 != 0:
        raise Error("invalid fitted forest export destination pointer")
    return dst[5]


def forest_export_tree_covers(units_addr: Int, nodes: Int, left: MutPointer[Int32, MutUntrackedOrigin],
                              counts_addr: Int, base: Int) raises:
    """One tree's node covers of a fit with row weights into the export's sixth array (`counts_addr`, nonzero), in
    place of its row counts: `units_addr` (nonzero) holds the tree's `nodes` int32 words in node order, each LEAF's
    summed row weights in the fit's fixed-point weight units (the integer total its leaf value was divided by; an
    internal node's word is not read); `left` the export's left-child array, already written for this tree at `base`
    (tree-local ids, -1 a leaf, the right child at left + 1). A node's cover is its two children's sum, folded from
    the last node to the first (a child's id is above its parent's: the builders append both children when a node
    splits). Integer sums of the leaves' integer totals: every column gives the same words. One copy and one pass
    over the tree's nodes, once per export of a weighted fit; a fit without row weights never calls it.

    THE WIDTH. The covers are int32 words (the block, the model file's member, the explainer's reads). A fit that
    holds each row once keeps its whole weight below 2^30 units (`choose_scale`), so its root's sum fits. A fit that
    holds a row several times (an ExtraTrees bootstrap with row weights: the draws multiply a row's units) can sum
    past int32 at an internal node although every leaf fits. The fold therefore adds in 64 bits; a tree whose root
    would pass 2147483647 has every LEAF's units halved (shifted right) as many times as its root needs to fit, then
    folded again: the covers stay whole numbers, a node still equals its two children's sum, and only the ratios
    within the tree are read (xtrees/shap.mojo), which the shift keeps to within one unit a leaf in 2^30. A leaf's
    word below zero is a sum that wrapped inside the fit's own int32 leaf total: refused in words, never folded."""
    if nodes <= 0:
        return
    if units_addr <= 0 or units_addr % 4 != 0 or counts_addr <= 0 or base < 0:
        raise Error("invalid fitted forest export destination pointer")
    var units = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=units_addr)
    var covers = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts_addr) + base
    unsafe_memcpy(dest=covers, src=units, count=nodes)
    if _fold_tree_covers(covers, nodes, left, base):
        return
    # the root passed int32 (a bootstrap's repeated heavy rows): the leaves' 64-bit total, the shift that fits it,
    # the shifted leaves, the fold again (it cannot pass now: a sum of floors is at most the floor of the sum)
    var total = 0
    for i in range(nodes):  # driver-loop: over one tree's nodes
        if Int(left[base + i]) < 0:
            total += Int(units[i])
    var shift = 0
    while (total >> shift) > 2147483647:
        shift += 1
    for i in range(nodes):  # driver-loop: over one tree's nodes
        covers[i] = Int32(Int(units[i]) >> shift)
    if not _fold_tree_covers(covers, nodes, left, base):
        raise Error("fitted forest export: a tree's node covers pass int32 after their rescale")


def _fold_tree_covers(covers: MutPointer[Int32, MutUntrackedOrigin], nodes: Int,
                      left: MutPointer[Int32, MutUntrackedOrigin], base: Int) raises -> Bool:
    """`forest_export_tree_covers`'s fold over one tree: `covers` holds each LEAF's units at its node (an internal
    node's word is overwritten with its two children's sum), last node to first, the sums in 64 bits. False when a
    sum passes int32 (the caller rescales the leaves and folds again; the words written so far are overwritten
    then). A leaf below zero and a child that does not follow its parent are refused in words."""
    var i = nodes - 1
    while i >= 0:  # driver-loop: over one tree's nodes, last to first
        var child = Int(left[base + i])
        if child >= 0:
            if child <= i or child + 1 >= nodes:
                raise Error("fitted forest export: a node's children do not follow it")
            var both = Int(covers[child]) + Int(covers[child + 1])
            if both > 2147483647:
                return False
            covers[i] = Int32(both)
        elif covers[i] < 0:
            raise Error("ValueError: mojolearn: a leaf's summed sample weights passed the int32 range of the fit's "
                + "fixed-point weight units (row weights together with a bootstrap that drew heavy rows many "
                + "times): fit without bootstrap, or with weights closer to each other")
        i -= 1
    return True


def copy_forest_export_leaves(values: List[Float32], address: Int,
                              offset: Int) raises:
    """One contiguous tree leaf-vector copy; no Float64/Python scalar detour."""
    if address <= 0 or address % 4 != 0 or offset < 0:
        raise Error("invalid fitted forest leaf export pointer or offset")
    var destination = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    if len(values):
        unsafe_memcpy(dest=destination + offset, src=values.unsafe_ptr(), count=len(values))
