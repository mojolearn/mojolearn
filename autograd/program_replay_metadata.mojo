# SPDX-License-Identifier: Apache-2.0
# Native metadata for repeated replay of an admitted graph snapshot.
from autograd.program import OpsProgram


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
        # gnn-edge-1: 301, dmpnn (autograd/gnn_edge.mojo), whose last integer is its dropout counter. The test is
        # regrouped so a code below 242 takes the compares it took before (a code from 242 one or two more: the
        # wave's own codes, 242..245 and 300..309, which no released program holds).
        var c = p.code[node]
        self.random = c == 21 or (c >= 118 and (c <= 120 or (c >= 242 and (c == 242 or c == 301))))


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
