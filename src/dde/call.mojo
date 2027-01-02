# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL of the delay equations' solver as its column runs it, a leaf: the ints and floats of dde/words.mojo, the arrays' addresses and
what comes back beside the arrays. Made by dde/dde_entry.mojo; read by dde/run_host.mojo and dde/run_device.mojo."""
from core.device_lent import LentAnswers
from dde.words import DP_COUNT, DP_HITS_ROOM, DP_N, DP_NT, DP_ROOM, dd_layout


struct DdeArray(Copyable, Movable):
    """An array the caller gave: its address (0: none), its words, and whether it lies on the device."""

    var at: Int
    var words: Int
    var there: Bool

    def __init__(out self, at: Int, words: Int, there: Bool):
        self.at = at
        self.words = words
        self.there = there


#: a call in float32, which alone has programs that call the library, and a gradient
comptime DdeCall = DdeCallOf[DType.float32]


struct DdeCallOf[W: DType](Movable):
    """The words, where the caller's arrays and the answers are, and each trajectory's own few numbers. W: the call's word, float32 or a
    binary64 in 64 bits (dde/solve_body.mojo), which the arrays are in too."""

    var p: List[Int]
    var c: List[Scalar[Self.W]]
    var y0: DdeArray
    var args: DdeArray
    var hist: DdeArray
    var given: DdeArray    # the gradient in the states at t_eval
    var ys: Int            # the states at t_eval, (count, n, nt); 0: made for the run alone
    var y0_bar: Int        # the gradients: a row a trajectory
    var args_bar: Int
    var hist_bar: Int
    var there: Bool        # the answers are device memory
    var made: LentAnswers  # their owner; a run adds the field "y" to it where one trajectory's own steps stay there
    var steps_stay: Bool   # and that is asked for
    var cuts: Bool         # one trajectory: its answer has the times it reached alone (a batch's has a column for every time)
    var state: List[Int32]     # DD_*
    var fail: List[Int32]
    var reached: List[Int32]   # the times of t_eval it came to
    var nfev: List[Int32]
    var taken: List[Int32]
    var hits: List[List[Scalar[Self.W]]]    # a trajectory's events, rows of [event, time, state]
    var steps: List[List[Scalar[Self.W]]]   # with no t_eval, its own times (steps + 1) and its states there, (n, steps + 1)

    def __init__(out self, var p: List[Int], var c: List[Scalar[Self.W]], y0: DdeArray, args: DdeArray, hist: DdeArray, there: Bool):
        var count = p[DP_COUNT]
        self.p = p^
        self.c = c^
        self.y0 = y0.copy()
        self.args = args.copy()
        self.hist = hist.copy()
        self.given = DdeArray(0, 0, False)
        self.ys = 0
        self.y0_bar = 0
        self.args_bar = 0
        self.hist_bar = 0
        self.there = there
        self.made = LentAnswers(there)
        self.steps_stay = False
        self.cuts = False
        self.state = List[Int32](length=count, fill=Int32(0))
        self.fail = List[Int32](length=count, fill=Int32(0))
        self.reached = List[Int32](length=count, fill=Int32(0))
        self.nfev = List[Int32](length=count, fill=Int32(0))
        self.taken = List[Int32](length=count, fill=Int32(0))
        self.hits = List[List[Scalar[Self.W]]](length=count, fill=List[Scalar[Self.W]]())
        self.steps = List[List[Scalar[Self.W]]](length=count, fill=List[Scalar[Self.W]]())

    def answer_words(self) -> Int:
        return self.p[DP_COUNT] * self.p[DP_N] * self.p[DP_NT]

    def stepwise(self) -> Bool:
        """The call answers the solver's own steps."""
        return self.p[DP_NT] == 0


def dde_ints(p: List[Int]) -> List[Int32]:
    """The call's ints as every column's bodies read them."""
    var words = List[Int32](capacity=len(p))
    for k in range(len(p)):  # admission: the call's ints
        words.append(Int32(p[k]))
    return words^


def dde_longer(p: List[Int], rows: Bool, hits: Bool) -> List[Int]:
    """The ints of a workspace whose history buffer (`rows`) or events' part (`hits`), or both, is twice as long."""
    var q = p.copy()
    if rows:
        q[DP_ROOM] = 2 * q[DP_ROOM]
    if hits:
        q[DP_HITS_ROOM] = 2 * q[DP_HITS_ROOM]
    dd_layout(q)
    return q^
