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
from autograd.program_random import program_node_random

#: The distance between two neighbouring streams of one program, in counter words. A captured counter is the user's own
#: and usually small (0, or 0, 1, 2, ... in either direction): with a distance of 1 the counters 1 and 0 of two
#: neighbouring dropouts would meet in one stream, and so would counters 0 and 1 of neighbouring steps. Any two captured
#: counters less than 16 apart never meet, at any step.
comptime RANDOM_KEY_SPACING = 16
#: A key is 64 bits. The first 2**28 draws of a replay fill the 32 bits below a Session's count of unseeded scans, which
#: a scan's captured key holds from bit 32 up (core/seed_none.mojo SESSION_DRAW_KEY_SHIFT); the draw number's bits from
#: 28 up go to bit 48 and up, so draw 2**28 of one scan is not draw 0 of the next one captured, for up to 2**16 of them
#: in a Session. A program of R random operations has 2**43 / R training steps before the draw refuses its key.
comptime RANDOM_KEY_LOW_DRAWS = 28
comptime RANDOM_KEY_HIGH_SHIFT = 48


@always_inline
def random_key_advance(step: Int, count: Int, offset: Int, order: Int) -> Int:
    """What step `step` of a training replay adds to the captured key of the random operation `order`, of a graph whose
    steps hold `count` random operations: the draws are numbered step by step, in creation order. `offset`: the random
    operations of the branches before this one (Program.fit_if), else 0. Below draw 2**28 it is 16 times the draw's
    number (the second term is 0). Host integers, once per random operation per step."""
    var draw = step * count + offset + order
    return (draw & ((1 << RANDOM_KEY_LOW_DRAWS) - 1)) * RANDOM_KEY_SPACING + (
        (draw >> RANDOM_KEY_LOW_DRAWS) << RANDOM_KEY_HIGH_SHIFT)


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
    #: the number a refusal names this node by: its place in the program as captured (lane w1176a: another than its place
    #: in this inventory where a graph pass took operations out, `PreparedProgramReplay.name_sources`)
    var source: Int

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
        self.source = node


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

    def name_sources(mut self, source_nodes: List[Int]):
        """This inventory is of a description the graph passes left: each node is named by the captured program's node it
        came from (`source_nodes`, one a node). Once a description."""
        for k in range(len(source_nodes)):  # driver-loop: over a description's nodes, once a description
            self.nodes[k].source = source_nodes[k]
