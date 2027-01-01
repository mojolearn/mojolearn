# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed export checks and the leaf copy, moved word for word from
bindings/forest_export_binding.mojo (re-exported there under the same names)."""
from std.memory import unsafe_memcpy, bitcast
from checks.numerics import identical_mul64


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

    THE WIDTH. The covers are int32 words (the block, the model file's member, the explainer's reads), as the fit's
    own sums are. Every fit that comes here chose its weight scale so that a whole tree's units stay below 2^30: a fit
    that holds each row once by `choose_scale`, an ExtraTrees bootstrap, which sums a row as often as it drew it, by
    `choose_scale_drawn` (extratrees/checks/fixed_point.mojo). A root therefore fits. The sum is taken in 64 bits and
    a word outside int32's nonnegative range is refused, so a fit that broke that bound is never answered from."""
    if nodes <= 0:
        return
    if units_addr <= 0 or units_addr % 4 != 0 or counts_addr <= 0 or base < 0:
        raise Error("invalid fitted forest export destination pointer")
    var covers = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts_addr).unsafe_offset(base)
    unsafe_memcpy(dest=covers, src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=units_addr), count=nodes)
    var i = nodes - 1
    while i >= 0:  # driver-loop: over one tree's nodes, last to first
        var child = Int(left[unsafe_offset=base + i])
        var total = Int(covers[unsafe_offset=i])
        if child >= 0:
            if child <= i or child + 1 >= nodes:
                raise Error("fitted forest export: a node's children do not follow it")
            total = Int(covers[unsafe_offset=child]) + Int(covers[unsafe_offset=child + 1])
        if total < 0 or total > 2147483647:
            raise Error("fitted forest export: a node's summed sample weights passed the int32 range")
        covers[unsafe_offset=i] = Int32(total)
        i -= 1


def copy_forest_export_leaves(values: List[Float32], address: Int,
                              offset: Int) raises:
    """One contiguous tree leaf-vector copy; no Float64/Python scalar detour."""
    if address <= 0 or address % 4 != 0 or offset < 0:
        raise Error("invalid fitted forest leaf export pointer or offset")
    var destination = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    if len(values):
        unsafe_memcpy(dest=destination.unsafe_offset(offset), src=values.unsafe_ptr(), count=len(values))


def forest_export_gains_address(dst: List[Int]) raises -> Int:
    """XF_EXPORT_INTO's optional seventh destination (lane w520-s4a): each node's split gain, one soft binary64 word
    (UInt64) a node (ensemble/forest_importance_body.mojo `forest_export_gain`; 0 for a leaf), written in the node loop
    that writes colid; 0 when the caller gave none. Once per export."""
    if len(dst) < 7 or dst[6] == 0:
        return 0
    if dst[6] < 0 or dst[6] % 8 != 0:
        raise Error("invalid fitted forest export destination pointer")
    return dst[6]


def forest_export_moments_address(dst: List[Int]) raises -> Int:
    """XF_EXPORT_INTO's optional eighth destination (lane w520-s4a, tree_): FOREST_NODE_MOMENTS float64 words a node
    (`forest_export_node_moments`), written in the node loop that writes colid; 0 when the caller gave none. (lane
    w702) A regressor fitted on t >= 2 targets writes `forest_moment_words(t)` words a node there
    (`forest_export_target_moments`): the caller sizes the array by the export's outputs."""
    if len(dst) < 8 or dst[7] == 0:
        return 0
    if dst[7] < 0 or dst[7] % 8 != 0:
        raise Error("invalid fitted forest export destination pointer")
    return dst[7]


def forest_export_missing_address(dst: List[Int]) raises -> Int:
    """XF_EXPORT_INTO's optional ninth destination (lane w1101, missing values): one byte a node, the node's missing
    side (1: a missing value goes left; ensemble/missing_side.mojo), written by the export of a fit whose X held a
    NaN and left as the caller filled it by every other export (the caller reads "untouched" as "no missing side
    kept"); 0 when the caller gave none. Once per export."""
    if len(dst) < 9 or dst[8] == 0:
        return 0
    if dst[8] < 0:
        raise Error("invalid fitted forest export destination pointer")
    return dst[8]


def forest_export_missing_sides(address: Int, base: Int, sides: List[UInt8]):
    """One tree's missing sides (`sides`, one byte a node: the fitted tree's `missing_left`) into the export's ninth
    array at node `base`. One copy a tree, once per export of a fit whose X held a NaN."""
    var into = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address).unsafe_offset(base)
    if len(sides) > 0:
        unsafe_memcpy(dest=into, src=sides.unsafe_ptr(), count=len(sides))


#: (lane w520-s4a) the words a node's moments take in the export: [rows, W, sum w y, sum w y^2]
comptime FOREST_NODE_MOMENTS = 4


def forest_export_node_moments(dst: Int, node: Int, rows: Int, leaf: Bool, units: Int, weight_scale: Float32,
                               has_moments: Bool, q: Int64, z: Int64, label_scale: Float32, z_per_unit: Bool = False):
    """Node `node`'s moments into `dst` (lane w520-s4a, tree_ at its first read; ensemble/forest_member_run.mojo
    `_tree_arrays` folds the internal nodes up): its training rows; a LEAF's weight W (its rows, or its fixed-point
    weight units over the fit's weight scale), and for a regression leaf the dequantized label sum q / s and second
    moment z / s^2 (NaN for a leaf whose label overflowed the scale; the product pinned). An internal node's last
    three words 0. One store a word, in the export's node loop: nothing per row."""
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_offset(node * FOREST_NODE_MOMENTS)
    p[unsafe_offset=0] = Float64(rows)
    p[unsafe_offset=1] = 0.0
    p[unsafe_offset=2] = 0.0
    p[unsafe_offset=3] = 0.0
    if not leaf:
        return
    p[unsafe_offset=1] = Float64(units) / Float64(weight_scale) if units >= 0 and weight_scale > Float32(0) else Float64(rows)
    if has_moments:
        _moment_pair_into(p.unsafe_offset(2), q, z, label_scale, weight_scale, z_per_unit)


def forest_export_weight_share(moments_addr: Int, base: Int, nodes: Int, share: Float64):
    """(lane w1385) The weights of one classification tree's `nodes` nodes, written at `base` on by
    `forest_export_node_moments`, times the tree's `weight_share`. A tree whose share is 1 never comes here."""
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=moments_addr).unsafe_offset(base * FOREST_NODE_MOMENTS)
    for i in range(nodes):  # small-loop(one tree's nodes)
        var at = i * FOREST_NODE_MOMENTS + 1
        p[unsafe_offset=at] = identical_mul64(p[unsafe_offset=at], share)


@always_inline
def _moment_pair_into(p: MutPointer[Float64, MutUntrackedOrigin], q: Int64, z: Int64, label_scale: Float32,
                      weight_scale: Float32, z_per_unit: Bool):
    """A leaf's fixed-point label sum q and second moment z as [q / s, z / s^2] at `p` (NaN for a marked second
    moment; every product pinned): one body for a one-target leaf (`forest_export_node_moments`, whose statements
    these were) and each target of a multi-output one (`forest_export_target_moments`)."""
    var s = Float64(label_scale)
    p[unsafe_offset=0] = Float64(q) / s
    var nan_word = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    var zw = identical_mul64(Float64(z), Float64(weight_scale)) if z_per_unit else Float64(z)  # ET: z per unit
    p[unsafe_offset=1] = zw / identical_mul64(s, s) if z != Int64.MIN else nan_word


@always_inline
def forest_moment_words(targets: Int) -> Int:
    """(lane w702) The moment words a node of a fit on `targets` regression targets: [rows, W], then [sum w y,
    sum w y^2] a target; FOREST_NODE_MOMENTS for one target and for every classifier."""
    return FOREST_NODE_MOMENTS + 2 * (targets - 1)


def forest_export_target_moments(dst: Int, node: Int, rows: Int, leaf: Bool, units: Int, weight_scale: Float32,
                                 words: Int, scales: Int, targets: Int, z_per_unit: Bool):
    """(lane w702) `forest_export_node_moments` for a MULTI-OUTPUT regressor's node: `forest_moment_words(targets)`
    float64 words at `dst`: its rows, a leaf's weight, then each target's [label sum, second moment] dequantized at the
    target's own scale. `words` is the address of the node's 2 x targets int64 leaf words, `scales` of the targets'
    float32 label scales. An internal node's words after its rows 0. Never called for a fit on one target."""
    var width = forest_moment_words(targets)
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_offset(node * width)
    p[unsafe_offset=0] = Float64(rows)
    if not leaf:
        for k in range(1, width):  # small-loop(the node's words)
            p[unsafe_offset=k] = 0.0
        return
    p[unsafe_offset=1] = Float64(units) / Float64(weight_scale) if units >= 0 and weight_scale > Float32(0) else Float64(rows)
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=words)
    var s = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=scales)
    for o in range(targets):  # small-loop(the targets)
        _moment_pair_into(p.unsafe_offset(2).unsafe_offset(2 * o), w[unsafe_offset=2 * o], w[unsafe_offset=2 * o + 1], s[unsafe_offset=o], weight_scale, z_per_unit)
