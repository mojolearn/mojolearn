# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LENT ARRAYS OF ONE scipy.optimize CALL (lane w922, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2, the
recipe's steps 2 and 4), a leaf: which arrays of a request lie on the device, and where in a run's one input block their
words go.

The searches, root finders and tools of the table "mojolearn.optimize.search.v1" read their call from ONE block of float32
words (optimize/search_run.mojo `a`: the settings, the starts, the programs), built on the host. An array the schema marks
"device_read" and a session lent is not read here: its place in the block is kept, and the run copies its words there, device
to device, on the session's queue before the first launch (`SearchRun.lend`). A host array goes into the block as it did.

CARE: one bit test an array a call. A call that was lent nothing holds three empty lists (no allocation). No state."""
from optimize.words import OPT_LENT_WORDS, OW_BOUND

#: the dtype word of array k is int I_DTYPE + k of the table "mojolearn.optimize.functions.v1" and int S_DTYPE + k of
#: "mojolearn.optimize.search.v1" (words none of the marking functions uses for anything else)
comptime I_DTYPE = 56
comptime S_DTYPE = 64
#: args given as a tensor that stays on the device (lane w1318; the schema's "device_value": core/function_call.mojo A VALUE LENT
#: ON THE DEVICE): its dtype word, in the place of an array 6 or 7 that no function with args has, and its count of numbers
comptime I_ARGS_THERE = 62
comptime I_ARGS_COUNT = 61
comptime S_ARGS_THERE = 71
comptime S_ARGS_COUNT = 70


struct LentParts(Copyable, Movable):
    """The lent arrays of one block: each one's first word there, its device address and its word count."""

    var at: List[Int]
    var address: List[Int]
    var count: List[Int]
    var room: Int  # the words of the lent arrays that the host's list does not hold

    def __init__(out self):
        self.at = List[Int]()
        self.address = List[Int]()
        self.count = List[Int]()
        self.room = 0

    @always_inline
    def any(self) -> Bool:
        return len(self.at) > 0

    def over(mut self, at: Int, address: Int, count: Int):
        """The array's words go over the ones the block has from `at` on (a program's args, constants of its plan)."""
        self.at.append(at)
        self.address.append(address)
        self.count.append(count)

    def behind(mut self, block: List[Float32], address: Int, count: Int) -> Int:
        """`count` words that lie at device `address`, behind the block's and every array already behind it (`room`); where
        they start. The host makes none of them. The block may go on: what it holds from here stands `room` words
        further on than in the list, and whoever sends it up says so (optimize/device.mojo `_up_bound`)."""
        var at = len(block) + self.room
        self.over(at, address, count)
        self.room += count
        return at

    def hold(mut self, mut block: List[Float32], address: Int, count: Int, last: Bool = False) -> Int:
        """`count` words of the block kept for the array at device `address`; where they start. `last`: nothing follows
        them, so the host makes none of them."""
        var first = len(block)
        self.at.append(first)
        self.address.append(address)
        self.count.append(count)
        if last:
            self.room = count
        else:
            block.resize(first + count, Float32(0))
        return first

    def whole(self, words: List[Float32]) -> List[Float32]:
        """`words`, a list that does not hold the arrays put behind it (`behind`: a bound program's args), with the places
        of those arrays made, zeros the run writes over (`onto`): the list as long as the block it stands for. Once per
        program of a call that was lent its args."""
        var made = List[Float32](capacity=len(words) + self.room)
        var taken = 0
        for k in range(len(self.at)):  # small-loop(args_0 and args_1, in the order of their places)
            while len(made) < self.at[k]:  # admission: the host's words before the array
                made.append(words[taken])
                taken += 1
            made.resize(self.at[k] + self.count[k], Float32(0))
        for e in range(taken, len(words)):  # admission: the host's words behind the last one
            made.append(words[e])
        return made^

    def onto(self, base: Int, mut parts: LentParts):
        """These arrays as arrays of the block `parts` is of, in which the words their places count from start at `base`."""
        for k in range(len(self.at)):  # small-loop(args_0 and args_1)
            parts.over(base + self.at[k], self.address[k], self.count[k])


def opt_bound_words(mut ints: List[Int], bound: LentParts):
    """The ints of a table operation behind its lent word (optimize/words.mojo OW_BOUND): the program's args that lie on
    the device, each its place in the plan, its address and its count; zeros where there is none."""
    for k in range((OPT_LENT_WORDS - OW_BOUND) // 3):  # small-loop(args_0 and args_1)
        var held = k < len(bound.at)
        ints.append(bound.at[k] if held else 0)
        ints.append(bound.address[k] if held else 0)
        ints.append(bound.count[k] if held else 0)
