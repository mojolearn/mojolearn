# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A COLUMN RUNS OF A DIFFERENTIAL-ALGEBRAIC CALL beside the integration itself, a leaf: the arrays of a start and of a
backward pass, by their addresses. Made by dae/dae_entry.mojo; read by dae/run_host.mojo and dae/run_device.mojo. An address is
device memory where its `*_there` says so, or in a GPU library where the note does."""


struct DaeStart(Movable):
    """The starts of B states: y0 and the guess (B, n), and the pairs (B, 2 n) and their states (B, n) to be written, which a GPU
    library holds on the device."""

    var y0: Int
    var y0_there: Bool
    var yp0: Int  # 0: no guess
    var yp0_there: Bool
    var pair: Int
    var first: Int

    def __init__(out self, y0: Int, y0_there: Bool, yp0: Int, yp0_there: Bool, pair: Int, first: Int):
        self.y0 = y0
        self.y0_there = y0_there
        self.yp0 = yp0
        self.yp0_there = yp0_there
        self.pair = pair
        self.first = first


struct DaePull(Movable):
    """The backward pass of a range of states, `first` .. `first + count - 1`: the kept rows of their forward pass, a chunk a call
    of it (a GPU library's: on the device), with the rows each state wrote into it; the given gradient, the answers."""

    var first: Int
    var count: Int
    var chunks: List[Int]
    var counts: List[List[Int32]]
    var whole: List[Int32]  # 1: the state's integration reached its end
    var pair: Int           # every state's; a GPU library's: on the device
    var given: Int          # every state's gradient, (B, n, times)
    var given_there: Bool
    var y_bar: Int          # every state's answers
    var yp_bar: Int
    var args_bar: Int
    var there: Bool         # the answers are device memory

    def __init__(out self, pair: Int, given: Int, given_there: Bool, y_bar: Int, yp_bar: Int, args_bar: Int, there: Bool):
        self.first = 0
        self.count = 0
        self.chunks = List[Int]()
        self.counts = List[List[Int32]]()
        self.whole = List[Int32]()
        self.pair = pair
        self.given = given
        self.given_there = given_there
        self.y_bar = y_bar
        self.yp_bar = yp_bar
        self.args_bar = args_bar
        self.there = there
