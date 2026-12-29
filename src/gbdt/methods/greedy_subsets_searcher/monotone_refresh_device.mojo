# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device state of LightGBM's 'intermediate' and 'advanced' monotone
methods and its launches (lane w1074, 2026-12-28; audit w1074a): what the
leaf-round instantiations of `fit_non_symmetric_tree` hold beside their
`TConstraintWorkspace` for a fit that asks for one of the two, and no other
fit builds. The rule: `leafwise_score_body.mojo`, "LIGHTGBM'S INTERMEDIATE AND
ADVANCED METHODS"; the kernels: `kernel/monotone_refresh.mojo`; which leaves a
split touches and which entries bound a leaf: `monotone_refresh_plan.mojo`,
the host's answer staged here.

STAGING. Every host list below is written once a round (or once a tree) and
copied to the device behind the round's own launches; the round's waits (the
winners' and the sizes') settle the copy before the list is written again,
the rule of the driver's other staging pairs. Nothing here waits, and the one
thing read back (which bounds moved, 'intermediate') rides the wait the round
takes for its leaf sizes.

UNSAFE OPERATIONS (audit w1074a). The host staging buffers are written and
the device buffers handed to launches through `unsafe_ptr()`, and a
sub-range copy takes its source by `unsafe_origin_cast` and `unsafe_offset`:
the forms `TConstraintWorkspace.stage_new_rows` and every staging pair of the
driver use. `HostBuffer` and `DeviceBuffer` offer no checked store, launch
argument or offset source, so a safe form would be a copy through a `List`
first: one more copy a round, which the rule on unsafe operations does not
buy. None is an address kept in an `Int`, and no pointer is held in a field.
"""
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from gbdt.methods.greedy_subsets_searcher.kernel.monotone_refresh import (
    REFRESH_PAIR_WORDS,
    REFRESH_UNIT_BLOCK,
    REFRESH_UPDATE_WORDS,
    advanced_bin_bounds_kernel,
    refresh_bin_bounds_kernel,
    refresh_install_kernel,
    refresh_update_kernel,
)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    REFRESH_UPDATE_MAX,
)
from gbdt.methods.greedy_subsets_searcher.monotone_refresh_plan import (
    ADVANCED_ENTRY_WORDS,
    TAdvancedPlan,
    TMonotonePlan,
)

#: the most bytes the nodes' boxes may take on the device ('advanced': two
#: a node and feature, two nodes a leaf); a fit past it is refused by name
comptime ADVANCED_EDGES_MAX_BYTES = 1 << 30


struct TRefreshWorkspace(Movable):
    """One fit's state (module note). `advanced`: the method is 'advanced'
    (else 'intermediate')."""

    var advanced: Bool
    var n_features: Int
    var max_leaves: Int
    var plan: TMonotonePlan
    var adv: List[TAdvancedPlan]
    #: per feature: +1, -1 or 0 (these methods take no sign on a one-hot column)
    var sign: List[Int32]
    var one_hot: List[Bool]
    var d_pairs: DeviceBuffer[DType.uint32]
    var h_pairs: HostBuffer[DType.uint32]
    var d_updates: DeviceBuffer[DType.uint32]
    var h_updates: HostBuffer[DType.uint32]
    var h_moved: HostBuffer[DType.uint32]
    #: the leaves the last split listed, and how many of them the device was
    #: asked about ('intermediate')
    var n_updates: Int
    #: the launches the last `split` enqueued (1 or 2), for the driver's
    #: stream bookkeeping
    var launches: Int
    #: one word a node of the tree: the value its split's candidate was
    #: scored with (`kernel/monotone_refresh.mojo`, THE NODE VALUES)
    var d_node_value: DeviceBuffer[DType.uint32]
    # 'advanced': the nodes' boxes (two bytes a node and feature) and the
    # entries of the leaves a launch reads
    var d_edges: DeviceBuffer[DType.uint8]
    var h_edges: HostBuffer[DType.uint8]
    var d_rel_off: DeviceBuffer[DType.uint32]
    var h_rel_off: HostBuffer[DType.uint32]
    var d_rel: DeviceBuffer[DType.uint32]
    var h_rel: HostBuffer[DType.uint32]
    var rel_cap: Int

    def __init__(
        out self,
        ctx: DeviceContext,
        max_leaves: Int,
        n_features: Int,
        advanced: Bool,
        monotone: List[Int32],
        one_hot: List[Bool],
    ) raises:
        var feats = n_features if n_features > 0 else 1
        var leaves = max_leaves if max_leaves > 0 else 1
        var nodes = 2 * leaves
        var sign = List[Int32](length=feats, fill=Int32(0))
        var hot = List[Bool](length=feats, fill=False)
        for f in range(feats):  # driver-loop: over features (signs, once per fit)
            if f < len(one_hot) and one_hot[f]:
                hot[f] = True
            if f < len(monotone) and monotone[f] != Int32(0):
                if hot[f]:
                    # LightGBM's own words for it, under each of its methods
                    # (lightgbm 4.7.0); the host's refusal is this text
                    raise Error(
                        String("The output cannot be monotone with respect to")
                        + " categorical features under monotone_constraints_method"
                        + " 'intermediate' or 'advanced' (LightGBM's methods,"
                        + " and its refusal); feature " + String(f)
                        + " is a one-hot column with a constraint. Use"
                        + " monotone_constraints_method='basic' for it"
                    )
                sign[f] = monotone[f]
        var edge_bytes = 2
        var rel_cap = 1
        var adv = List[TAdvancedPlan]()
        if advanced:
            if nodes * feats * 2 > ADVANCED_EDGES_MAX_BYTES:
                raise Error(
                    String("monotone_constraints_method='advanced' holds four")
                    + " bytes a leaf and feature on the device: "
                    + String(leaves) + " leaves x " + String(feats)
                    + " features is past its 1 GiB; use 'intermediate' or"
                    + " fewer leaves"
                )
            edge_bytes = nodes * feats * 2
            rel_cap = 4 * leaves
            adv.append(TAdvancedPlan(feats, sign, hot))
        self.advanced = advanced
        self.n_features = feats
        self.max_leaves = leaves
        self.plan = TMonotonePlan(sign, hot)
        self.adv = adv^
        self.sign = sign^
        self.one_hot = hot^
        self.d_pairs = ctx.enqueue_create_buffer[DType.uint32](REFRESH_PAIR_WORDS)
        self.h_pairs = ctx.enqueue_create_host_buffer[DType.uint32](REFRESH_PAIR_WORDS)
        self.d_updates = ctx.enqueue_create_buffer[DType.uint32](
            leaves * REFRESH_UPDATE_WORDS
        )
        self.h_updates = ctx.enqueue_create_host_buffer[DType.uint32](
            leaves * REFRESH_UPDATE_WORDS
        )
        self.h_moved = ctx.enqueue_create_host_buffer[DType.uint32](
            leaves * REFRESH_UPDATE_WORDS
        )
        self.n_updates = 0
        self.launches = 0
        self.d_node_value = ctx.enqueue_create_buffer[DType.uint32](nodes)
        self.d_edges = ctx.enqueue_create_buffer[DType.uint8](edge_bytes)
        self.h_edges = ctx.enqueue_create_host_buffer[DType.uint8](edge_bytes)
        self.d_rel_off = ctx.enqueue_create_buffer[DType.uint32](leaves + 1)
        self.h_rel_off = ctx.enqueue_create_host_buffer[DType.uint32](leaves + 1)
        self.d_rel = ctx.enqueue_create_buffer[DType.uint32](
            rel_cap * ADVANCED_ENTRY_WORDS
        )
        self.h_rel = ctx.enqueue_create_host_buffer[DType.uint32](
            rel_cap * ADVANCED_ENTRY_WORDS
        )
        self.rel_cap = rel_cap

    def begin_tree(mut self, ctx: DeviceContext) raises:
        """Back to one leaf: the host's plans, and under 'advanced' the
        root's box on the device (every bin of every feature)."""
        self.plan.begin_tree()
        self.n_updates = 0
        if self.advanced:
            self.adv[0].begin_tree()
            self._stage_edges(ctx, 0)

    def _stage_edges(mut self, ctx: DeviceContext, node: Int) raises:
        """One node's box, host plan to device: 2 x features bytes."""
        var nf = self.n_features
        var he = self.h_edges.unsafe_ptr()
        for f in range(nf):  # driver-loop: over features (one node's box)
            he.unsafe_store(2 * (node * nf + f), UInt8(self.adv[0].low_edge[node * nf + f]))
            he.unsafe_store(2 * (node * nf + f) + 1, UInt8(self.adv[0].high_edge[node * nf + f]))
        ctx.enqueue_copy(
            dst_buf=self.d_edges.create_sub_buffer[DType.uint8](
                2 * node * nf, 2 * nf
            ),
            src_ptr=self.h_edges.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]().unsafe_offset(2 * node * nf),
        )

    def split(
        mut self,
        ctx: DeviceContext,
        part_cons: MutPointer[UInt32, MutAnyOrigin],
        left_id: Int,
        right_id: Int,
        feature: Int,
        bin: Int,
        factor_bits: UInt32,
        row: UInt32,
        leaf_rows: Bool,
    ) raises -> Int:
        """One split of a round, enqueued: the two sides' records
        (`refresh_install_kernel`), then under 'intermediate' the new values
        into the bounds of the leaves next to them (`refresh_update_kernel`,
        one launch over the host's list) with its answers queued home, under
        'advanced' the two new nodes' boxes and, on the host, the entries of
        the leaves the split reaches. Returns the launches enqueued (1 or
        2). `leaf_rows`: the fit draws features per leaf (rsm below 1)."""
        var launches = 1
        var feature_sign = self.sign[feature] if feature < len(self.sign) else Int32(0)
        var feature_hot = feature < len(self.one_hot) and self.one_hot[feature]
        var hp = self.h_pairs.unsafe_ptr()
        hp.unsafe_store(0, UInt32(left_id))
        hp.unsafe_store(1, UInt32(right_id))
        hp.unsafe_store(2, factor_bits)
        hp.unsafe_store(3, row)
        hp.unsafe_store(4, bitcast[DType.uint32](feature_sign))
        hp.unsafe_store(5, UInt32(1) if feature_hot else UInt32(0))
        ctx.enqueue_copy(dst_buf=self.d_pairs, src_ptr=self.h_pairs.unsafe_ptr())
        if leaf_rows:
            ctx.enqueue_function[refresh_install_kernel[True]](
                self.d_pairs.unsafe_ptr(),
                Int32(1),
                part_cons,
                self.d_node_value.unsafe_ptr(),
                grid_dim=(1, 1, 1),
                block_dim=(REFRESH_UNIT_BLOCK, 1, 1),
            )
        else:
            ctx.enqueue_function[refresh_install_kernel[False]](
                self.d_pairs.unsafe_ptr(),
                Int32(1),
                part_cons,
                self.d_node_value.unsafe_ptr(),
                grid_dim=(1, 1, 1),
                block_dim=(REFRESH_UNIT_BLOCK, 1, 1),
            )
        self.plan.split(left_id, feature, bin)
        var n = len(self.plan.target_leaf)
        self.n_updates = 0
        if self.advanced:
            self.adv[0].split(left_id, feature, bin)
            for k in range(n):  # driver-loop: over the leaves the split reaches (the bounded side's entries found again)
                self.adv[0].refresh(
                    self.plan.target_leaf[k],
                    (self.plan.target_flags[k] & REFRESH_UPDATE_MAX) != 0,
                )
            self._stage_edges(ctx, 2 * right_id - 1)
            self._stage_edges(ctx, 2 * right_id)
        elif n > 0:
            if n > self.max_leaves:
                raise Error(
                    String("monotone refresh: ") + String(n)
                    + " leaves listed past the pool's " + String(self.max_leaves)
                )
            var hu = self.h_updates.unsafe_ptr()
            for k in range(n):  # driver-loop: over the leaves next to the split (one record each)
                var u = k * REFRESH_UPDATE_WORDS
                hu.unsafe_store(u, UInt32(self.plan.target_leaf[k]))
                hu.unsafe_store(u + 1, UInt32(left_id))
                hu.unsafe_store(u + 2, UInt32(right_id))
                hu.unsafe_store(u + 3, UInt32(self.plan.target_flags[k]))
                hu.unsafe_store(u + 4, UInt32(0))
            ctx.enqueue_copy(
                dst_buf=self.d_updates.create_sub_buffer[DType.uint32](
                    0, n * REFRESH_UPDATE_WORDS
                ),
                src_ptr=self.h_updates.unsafe_ptr(),
            )
            ctx.enqueue_function[refresh_update_kernel](
                self.d_updates.unsafe_ptr(),
                Int32(n),
                part_cons,
                grid_dim=((n + REFRESH_UNIT_BLOCK - 1) // REFRESH_UNIT_BLOCK, 1, 1),
                block_dim=(REFRESH_UNIT_BLOCK, 1, 1),
            )
            ctx.enqueue_copy(
                dst_ptr=self.h_moved.unsafe_ptr(),
                src_buf=self.d_updates.create_sub_buffer[DType.uint32](
                    0, n * REFRESH_UPDATE_WORDS
                ),
            )
            self.n_updates = n
            launches = 2
        self.launches = launches
        return launches

    def moved(mut self, k: Int) -> Bool:
        """Whether the split's `k`-th listed leaf is scored again: its bound
        moved ('intermediate', read after the round's wait), or always
        ('advanced', whose entries were found again)."""
        if self.advanced:
            return True
        return self.h_moved.unsafe_ptr().unsafe_load(
            k * REFRESH_UPDATE_WORDS + 4
        ) != UInt32(0)

    def _stage_related(mut self, ctx: DeviceContext, leaves: List[Int]) raises:
        """The entries of `leaves`, in that order, to the device
        ('advanced'): `rel_off[k]` is the first entry of the k-th listed leaf
        (where `leaves` is 0 .. n - 1, k is the leaf's id). The buffer
        grows by doubling when a launch's lists outgrow it; no launch is
        queued on the old one then (the round's waits, or the tree's last,
        have passed)."""
        var n = len(leaves)
        var total = 0
        for k in range(n):  # driver-loop: over the listed leaves (their entry counts)
            total += len(self.adv[0].entries[leaves[k]]) // ADVANCED_ENTRY_WORDS
        if total > self.rel_cap:
            var cap = self.rel_cap
            while cap < total:  # driver-loop: doublings of the entry capacity
                cap = 2 * cap
            self.d_rel = ctx.enqueue_create_buffer[DType.uint32](
                cap * ADVANCED_ENTRY_WORDS
            )
            self.h_rel = ctx.enqueue_create_host_buffer[DType.uint32](
                cap * ADVANCED_ENTRY_WORDS
            )
            self.rel_cap = cap
        var ho = self.h_rel_off.unsafe_ptr()
        var hr = self.h_rel.unsafe_ptr()
        var at = 0
        for k in range(n):  # driver-loop: over the listed leaves (their entries)
            ho.unsafe_store(k, UInt32(at // ADVANCED_ENTRY_WORDS))
            var leaf = leaves[k]
            for e in range(len(self.adv[0].entries[leaf])):  # driver-loop: over one leaf's entry words
                hr.unsafe_store(at, UInt32(self.adv[0].entries[leaf][e]))
                at += 1
        ho.unsafe_store(n, UInt32(at // ADVANCED_ENTRY_WORDS))
        ctx.enqueue_copy(
            dst_buf=self.d_rel_off.create_sub_buffer[DType.uint32](0, n + 1),
            src_ptr=self.h_rel_off.unsafe_ptr(),
        )
        if at > 0:
            ctx.enqueue_copy(
                dst_buf=self.d_rel.create_sub_buffer[DType.uint32](0, at),
                src_ptr=self.h_rel.unsafe_ptr(),
            )

    def stage_visit(mut self, ctx: DeviceContext, visit: List[Int]) raises:
        """Before a score launch of 'advanced': the entries of the leaves it
        scores, in the launch's order."""
        if len(visit) > self.max_leaves:
            raise Error("monotone refresh: more leaves scored than the pool holds")
        self._stage_related(ctx, visit)

    def bin_bounds(
        mut self,
        ctx: DeviceContext,
        part_cons: MutPointer[UInt32, MutAnyOrigin],
        bin_leaf: MutPointer[UInt32, MutAnyOrigin],
        bin_bounds: MutPointer[Float32, MutAnyOrigin],
        n_bins: Int,
        n_leaves: Int,
    ) raises:
        """The finished tree's bounds for the leaf walker, in the model's bin
        order (`TConstraintWorkspace.stage_bin_bounds`' launch for these two
        methods): one launch a tree, nothing read back. Under 'advanced' the
        leaves' entries are first replaced by the tree's ordered pairs
        (`TAdvancedPlan.final_pairs`): the search is over."""
        if self.advanced:
            self.adv[0].final_pairs()
            var every = List[Int](capacity=n_leaves)
            for leaf in range(n_leaves):  # driver-loop: over the tree's leaves (each one's id)
                every.append(leaf)
            self._stage_related(ctx, every)
            ctx.enqueue_function[advanced_bin_bounds_kernel](
                part_cons,
                bin_leaf,
                Int32(n_bins),
                self.d_rel_off.unsafe_ptr(),
                self.d_rel.unsafe_ptr(),
                self.d_node_value.unsafe_ptr(),
                bin_bounds,
                grid_dim=((n_bins + REFRESH_UNIT_BLOCK - 1) // REFRESH_UNIT_BLOCK, 1, 1),
                block_dim=(REFRESH_UNIT_BLOCK, 1, 1),
            )
        else:
            ctx.enqueue_function[refresh_bin_bounds_kernel](
                part_cons,
                bin_leaf,
                Int32(n_bins),
                bin_bounds,
                grid_dim=((n_bins + REFRESH_UNIT_BLOCK - 1) // REFRESH_UNIT_BLOCK, 1, 1),
                block_dim=(REFRESH_UNIT_BLOCK, 1, 1),
            )
