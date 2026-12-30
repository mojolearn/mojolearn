# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native metadata for repeated replay of an admitted graph snapshot.
#
# RANDOM STREAMS ARE LOGICAL (lane w1133, 2026-12-30). A random operation's stream comes from its ORDER among the
# program's random operations, counted in the order the program created them, and never from its node index. So a node
# that draws nothing (a view, a duplicate, an unused operation) may be added, removed, fused or moved without changing
# one drawn number. One home for the rule: `program_random_orders` (which operation is the j-th to draw) and
# `random_key_advance` (the words step s of a training replay adds to its captured key), read by Program.fit's replay
# (autograd/program_runtime.mojo), the partitioned plan (autograd/partition_plan.mojo) and, for the order alone, a scan's
# cell and a checkpointed segment (autograd/nn_scan.mojo, autograd/nn_ckpt.mojo: they mix their key).
# A REWRITE that removes or reorders a random operation keeps the orders and the count of the program it rewrote
# (autograd/program_optimize.mojo `source_nodes` names each kept node's source); no rewrite does today.
from autograd.program import OpsProgram

#: The distance between two neighbouring streams of one program, in counter words. A captured counter is the user's own
#: and usually small (0, or 0, 1, 2, ... in either direction): with a distance of 1 the counters 1 and 0 of two
#: neighbouring dropouts would meet in one stream, and so would counters 0 and 1 of neighbouring steps. Any two captured
#: counters less than 16 apart never meet, at any step. A counter is 32 bits, so a program of R random operations has
#: 2**28 / R training steps before the draw refuses it.
comptime RANDOM_KEY_SPACING = 16


@always_inline
def random_key_advance(step: Int, count: Int, offset: Int, order: Int) -> Int:
    """What step `step` of a training replay adds to the captured key of the random operation `order`, of a graph whose
    steps hold `count` random operations: the draws are numbered step by step, in creation order. `offset`: the random
    operations of the branches before this one (Program.fit_if), else 0."""
    return (step * count + offset + order) * RANDOM_KEY_SPACING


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
    hi, counter]) joins 246..247's range test (the bound moves from 247 to 248: no code pays a compare more).
    Every one but the scans and the segment (118..120) keeps its seed's low and high words before that last integer."""
    return c == 21 or (c >= 118 and (c <= 120 or (c >= 242 and (c == 242 or (c >= 246 and (c <= 248 or c == 301))))))


def program_random_orders(p: OpsProgram, mut orders: List[Int]) -> Int:
    """Per node of `p`, its order among the program's random operations (0, 1, ... in creation order; -1: it draws
    nothing), appended to `orders`; returns how many there are. Once per plan."""
    var count = 0
    for k in range(p.n_nodes()):  # driver-loop: over captured graph metadata, once per plan
        if program_node_random(p.code[k]):
            orders.append(count)
            count += 1
        else:
            orders.append(-1)
    return count


struct PreparedReplayNode(Movable):
    var ints: List[Int]
    var fs: List[Float32]
    var original_last_int: Int
    #: a node whose last integer is a random key a training replay advances (`program_node_random`): its order among the
    #: program's random operations (`program_random_orders`), -1 for a node that draws nothing. Resolved once, so the
    #: replay's per-node test is one compare of a word.
    var random_order: Int

    def __init__(out self, p: OpsProgram, node: Int, random_order: Int):
        self.ints = List[Int](capacity=p.i_at[node + 1] - p.i_at[node])
        self.fs = List[Float32](capacity=p.f_at[node + 1] - p.f_at[node])
        for j in range(p.i_at[node], p.i_at[node + 1]):  # driver-loop: over captured node integer metadata once per operation
            self.ints.append(p.ints[j])
        for j in range(p.f_at[node], p.f_at[node + 1]):  # driver-loop: over captured node float metadata once per operation
            self.fs.append(p.fs[j])
        # Do not validate dropout here: even malformed operation metadata must
        # retain its ordinary selected-node failure position during replay.
        self.original_last_int = self.ints[len(self.ints) - 1] if len(self.ints) != 0 else 0
        self.random_order = random_order


struct PreparedProgramReplay(Movable):
    # This inventory belongs to one admitted program snapshot/replay owner.
    # Training owns it per public fit; an immutable session program may retain
    # it until drop/close. Invalidate on program replacement and never share
    # mutable scratch between concurrent replays. Each conditional component
    # gets its own inventory.
    var nodes: List[PreparedReplayNode]
    var handles: List[Int]
    var values: List[Int]
    #: how many of the nodes draw (`program_random_orders`)
    var randoms: Int

    def __init__(out self):
        self.nodes = List[PreparedReplayNode]()
        self.handles = List[Int]()
        self.values = List[Int]()
        self.randoms = 0

    def __init__(out self, p: OpsProgram):
        self.nodes = List[PreparedReplayNode](capacity=p.n_nodes())
        var orders = List[Int](capacity=p.n_nodes())
        self.randoms = program_random_orders(p, orders)
        var max_arguments = 0
        for k in range(p.n_nodes()):  # driver-loop: over captured graph metadata once per operation
            self.nodes.append(PreparedReplayNode(p, k, orders[k]))
            max_arguments = max(max_arguments, p.a_at[k + 1] - p.a_at[k])
        self.handles = List[Int](capacity=max_arguments)
        self.values = List[Int](capacity=p.n_in + p.n_nodes())
