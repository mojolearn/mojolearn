# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native metadata for repeated replay of an admitted graph snapshot.
from autograd.program import OpsProgram


@always_inline
def program_node_random(c: Int) -> Bool:
    """THE ONE RULE for a captured node whose last integer is a random key a training replay advances: dropout
    (21), the scans over a captured cell (118, 120) and a checkpointed segment (119), randn_like (242, lane scvi-1),
    gamma_sample and poisson_sample (246, 247, lane scvi-2), dmpnn (301, lane gnn-edge-1: its last integer is its
    dropout counter). Program.fit's prepared replay (PreparedReplayNode below) and the partitioned plan
    (autograd/partition_plan.mojo PartitionPlan.schedule, lane scvi-2) both resolve it once per node when they are
    built (never per step). Compares: a code below 118 takes two, 118..120 three, 121..241 four (each as before lane
    scvi-2); 242 (scvi-1's, this wave) and the codes above it one to three more (merge-wave-4: 301 is tested only
    after 246..247 has failed, so no code up to 247 pays it). Lane onnx-ops-5: bernoulli (248, ints [seed lo, seed
    hi, counter]) joins 246..247's range test (the bound moves from 247 to 248: no code pays a compare more)."""
    return c == 21 or (c >= 118 and (c <= 120 or (c >= 242 and (c == 242 or (c >= 246 and (c <= 248 or c == 301))))))


struct PreparedReplayNode(Movable):
    var ints: List[Int]
    var fs: List[Float32]
    var original_last_int: Int
    #: a node whose last integer is a random key a training replay advances: dropout (21) and, nn-blocks-scan, the
    #: scan over a captured cell (118, autograd/nn_scan.mojo), and (activation-ckpt) a checkpointed segment (119,
    #: autograd/nn_ckpt.mojo; its dropout nodes' masks derive from the key). Resolved here once, so the replay's
    #: per-node test is one flag, as it was one code compare.
    var random: Bool

    def __init__(out self, p: OpsProgram, node: Int):
        self.ints = List[Int](capacity=p.i_at[node + 1] - p.i_at[node])
        self.fs = List[Float32](capacity=p.f_at[node + 1] - p.f_at[node])
        for j in range(p.i_at[node], p.i_at[node + 1]):  # driver-loop: over captured node integer metadata once per operation
            self.ints.append(p.ints[j])
        for j in range(p.f_at[node], p.f_at[node + 1]):  # driver-loop: over captured node float metadata once per operation
            self.fs.append(p.fs[j])
        # Do not validate dropout here: even malformed operation metadata must
        # retain its ordinary selected-node failure position during replay.
        self.original_last_int = self.ints[len(self.ints) - 1] if len(self.ints) != 0 else 0
        # 120: a scan with checkpoint_every (autograd/nn_scan.mojo OPS_SCAN_CKPT), keyed as the scan is
        # scvi-1: 242, randn_like (autograd/special_session.mojo), keyed as a dropout is. The test is regrouped so no
        # older code takes more compares than before (a code below 118 now takes two instead of four).
        # gnn-edge-1: 301, dmpnn (autograd/gnn_edge.mojo), whose last integer is its dropout counter, joins the one rule.
        self.random = program_node_random(p.code[node])


struct PreparedProgramReplay(Movable):
    # This inventory belongs to one admitted program snapshot/replay owner.
    # Training owns it per public fit; an immutable session program may retain
    # it until drop/close. Invalidate on program replacement and never share
    # mutable scratch between concurrent replays. Each conditional component
    # gets its own inventory.
    var nodes: List[PreparedReplayNode]
    var handles: List[Int]
    var values: List[Int]

    def __init__(out self):
        self.nodes = List[PreparedReplayNode]()
        self.handles = List[Int]()
        self.values = List[Int]()

    def __init__(out self, p: OpsProgram):
        self.nodes = List[PreparedReplayNode](capacity=p.n_nodes())
        var max_arguments = 0
        for k in range(p.n_nodes()):  # driver-loop: over captured graph metadata once per operation
            self.nodes.append(PreparedReplayNode(p, k))
            max_arguments = max(max_arguments, p.a_at[k + 1] - p.a_at[k])
        self.handles = List[Int](capacity=max_arguments)
        self.values = List[Int](capacity=p.n_in + p.n_nodes())
